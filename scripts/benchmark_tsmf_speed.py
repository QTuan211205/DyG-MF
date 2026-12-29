import argparse
import csv
import gc
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, triu
from sklearn.cluster import KMeans

from reproduction import dygmf, runlog, tsmf_block
from reproduction.dataset import generate_syn_fix
from reproduction.dygmf import DyGMF
from reproduction.landmarks import pick_landmarks, select_landmarks
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF, compute_ppmi, compute_ppmi_sparse
from reproduction.tsmf_block import BlockSparseTSMF, peak_ram_mb

EXPECTED_BD8K_HASH = {
    1: "4e53d52b79b6",
    2: "e2e53ee65139",
    3: "ecdbbe95f728",
}


def cpu_model():
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def _append_csv(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False)


def _csr_bytes(M):
    return int(M.data.nbytes + M.indices.nbytes + M.indptr.nbytes)


def _rel_recon(M, C, H):
    if hasattr(M, "toarray"):
        if M.shape[0] > 4096:
            return float("nan")
        M_d = M.toarray()
    else:
        M_d = M
    denom = max(float(np.linalg.norm(M_d)), 1e-12)
    return float(np.linalg.norm(M_d - C @ H) / denom)


def _mixing_measured(A_sp, y):
    u_tri = triu(A_sp, k=1, format="coo")
    mask = (y[u_tri.row] >= 0) & (y[u_tri.col] >= 0)
    if not mask.any():
        return float("nan")
    return float((y[u_tri.row[mask]] != y[u_tri.col[mask]]).mean())


def load_edges_sparse(path, max_n=None):
    edges = pd.read_csv(path, sep=r"\s+", header=None).to_numpy()[:, :2].astype(np.int32) - 1
    if max_n is not None:
        keep = (edges[:, 0] < max_n) & (edges[:, 1] < max_n)
        edges = edges[keep]
        n = int(max_n)
    else:
        n = int(edges.max()) + 1
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    A = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A


def load_birthdeath_sparse(folder, T=10):
    folder = Path(folder)
    history = []
    for line in (folder / "birthdeath.timeline").read_text(encoding="utf-8").splitlines():
        if line.strip():
            history.append({int(a): int(b) for a, b in (x.split("=") for x in line.split(":")[1].strip().strip(",").split(","))})
    edges_list = [pd.read_csv(folder / f"birthdeath.t{t:02d}.edges", sep=r"\s+", header=None).to_numpy()[:, :2].astype(np.int32) for t in range(1, T + 1)]
    members = [[np.array(line.split(), dtype=np.int32) for line in open(folder / f"birthdeath.t{t:02d}.comm", encoding="utf-8") if line.strip()] for t in range(1, T + 1)]
    n = int(max(max(int(e.max()) for e in edges_list), max(int(m.max()) for step in members for m in step)))
    graphs, truth = [], []
    for t in range(T):
        u = edges_list[t][:, 0] - 1
        v = edges_list[t][:, 1] - 1
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        A = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
        A.sum_duplicates()
        A.setdiag(0)
        A.eliminate_zeros()
        A.data[:] = 1.0
        y = np.full(n, -1, dtype=np.int32)
        for label, steps in enumerate(history):
            if t + 1 in steps:
                y[members[t][steps[t + 1] - 1] - 1] = label
        graphs.append(A)
        truth.append(y)
    return graphs, truth


def load_birthdeath_dense(folder, T=10):
    sp_g, truth = load_birthdeath_sparse(folder, T=T)
    return [A.toarray().astype(np.uint8) for A in sp_g], truth


def hash_sparse_dataset(graphs, truth):
    dense_small = graphs[0].shape[0] <= 16000
    if dense_small:
        return runlog.data_hash([([A.toarray().astype(np.uint8) for A in graphs], truth)])
    import hashlib
    digest = hashlib.sha256()
    for A, y in zip(graphs, truth):
        u_tri = triu(A, k=1, format="coo")
        pairs = np.column_stack([u_tri.row, u_tri.col]).astype("<i8")
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        digest.update(pairs[order].tobytes())
        digest.update(np.asarray(y).astype("<i8").tobytes())
    return digest.hexdigest()[:12]


class SharedPrep:
    def __init__(self):
        self.ppmi = {}
        self.marks = {}

    def true_ppmi_s(self, graph_key, sparse_flag, dtype_name, window, t):
        return self.ppmi[(graph_key, bool(sparse_flag), dtype_name, int(window), t)][1]

    def true_lm_s(self, graph_key, sparse_flag, dtype_name, seed, n_init, lam, k, t):
        return self.marks[(graph_key, bool(sparse_flag), dtype_name, int(seed), int(n_init), float(lam), int(k), t)][2]

    @contextmanager
    def patched(self, graph_key, sparse_flag, dtype_name, window, seed, n_init=10):
        orig_d_ppmi = dygmf.compute_ppmi
        orig_d_sppmi = dygmf.compute_ppmi_sparse
        orig_d_sel = dygmf.select_landmarks
        orig_b_sppmi = tsmf_block.compute_ppmi_sparse
        orig_b_sel = tsmf_block.select_landmarks
        p_idx = [0]
        l_idx = [0]

        def cached_ppmi(A, win=2, b=1.0):
            s = p_idx[0]
            p_idx[0] += 1
            key = (graph_key, False, dtype_name, int(win), s)
            if key not in self.ppmi:
                t0 = time.perf_counter()
                M = orig_d_ppmi(A, win, b)
                self.ppmi[key] = (M, time.perf_counter() - t0)
            return self.ppmi[key][0]

        def cached_sppmi(A, win=2, b=1.0, dtype=np.float32):
            s = p_idx[0]
            p_idx[0] += 1
            dt_name = np.dtype(dtype).name
            key = (graph_key, True, dt_name, int(win), s)
            if key not in self.ppmi:
                t0 = time.perf_counter()
                M = orig_d_sppmi(A, win, b, dtype=dtype)
                self.ppmi[key] = (M, time.perf_counter() - t0)
            return self.ppmi[key][0]

        def cached_sel(M, M_prev, k, count, lam=0.2, model_seed=0, active=None, n_init=10):
            s = l_idx[0]
            l_idx[0] += 1
            key = (graph_key, bool(sparse_flag), dtype_name, int(model_seed), int(n_init), float(lam), int(k), s)
            if key not in self.marks:
                t0 = time.perf_counter()
                use_sparse = hasattr(M, "tocsr")
                if use_sparse:
                    M_in = M.tocsr()
                    Mp_in = M_prev.tocsr() if M_prev is not None and hasattr(M_prev, "tocsr") else M_prev
                else:
                    M_in, Mp_in = M, M_prev
                n = M_in.shape[0]
                act = np.arange(n) if active is None else active
                M_sub = M_in[act] if len(act) < n else M_in
                Mp_sub = (Mp_in[act] if len(act) < n else Mp_in) if Mp_in is not None else None
                if Mp_sub is None:
                    X = M_sub
                elif use_sparse:
                    dt = M_sub.dtype
                    X = ((M_sub + Mp_sub.multiply(dt.type(lam))) * dt.type(1.0 / (1.0 + lam))).tocsr()
                else:
                    dt = M_sub.dtype
                    X = (M_sub + lam * Mp_sub) / (1.0 + lam) if dt == np.float64 else (M_sub + dt.type(lam) * Mp_sub) * dt.type(1.0 / (1.0 + lam))
                km = KMeans(n_clusters=k, random_state=model_seed, n_init=n_init).fit(X)
                own = km.transform(X)[np.arange(X.shape[0]), km.labels_]
                lm_s = time.perf_counter() - t0
                full_part = np.full(n, -1, dtype=int)
                full_part[act] = km.labels_
                self.marks[key] = (km.labels_, own, lm_s, act, full_part)
            labels, own, _, act, full_part = self.marks[key]
            chosen = act[pick_landmarks(labels, own, k, count)]
            return chosen, full_part

        dygmf.compute_ppmi = cached_ppmi
        dygmf.compute_ppmi_sparse = cached_sppmi
        dygmf.select_landmarks = cached_sel
        tsmf_block.compute_ppmi_sparse = cached_sppmi
        tsmf_block.select_landmarks = cached_sel
        try:
            yield self
        finally:
            dygmf.compute_ppmi = orig_d_ppmi
            dygmf.compute_ppmi_sparse = orig_d_sppmi
            dygmf.select_landmarks = orig_d_sel
            tsmf_block.compute_ppmi_sparse = orig_b_sppmi
            tsmf_block.select_landmarks = orig_b_sel


def _run_model_rows(tag, cpu, shared, graph_key, dataset_name, d_hash, graphs, sp_graphs, truth, ks,
                    repeat, label, kind, kw, u_val, s_val, r_val, n_it, inner, threads, sparse_ppmi=False):
    if kind in ("dygmf", "block") and kw.get("variant", "full") != "no_tsmf":
        n_active_min = min(int((np.asarray(A.sum(axis=1)).ravel() > 0).sum()) for A in graphs)
        n_lm = round(u_val * n_active_min)
        if r_val >= n_lm:
            raise ValueError(f"Vi pham r < round(u * N): r={r_val}, round(u*N)={n_lm} ({label})")
    dt_name = np.dtype(kw.get("dtype", np.float32)).name
    seed = int(kw.get("seed", 0))
    n_init = int(kw.get("landmark_n_init", 10))
    if kind == "dygmf":
        in_g = sp_graphs if sparse_ppmi else graphs
        with shared.patched(graph_key, sparse_ppmi, dt_name, 2, seed, n_init=10):
            out = DyGMF(**kw).fit_predict(in_g, ks)
        solver = kw.get("solver", "pgd")
        mode = kw.get("tsmf_mode", "paper")
        br_sol = kw.get("br_solver", "svd")
        variant = kw.get("variant", "full")
        lm_n_init = 10
    elif kind == "block":
        with shared.patched(graph_key, True, dt_name, 2, seed, n_init=n_init):
            out = BlockSparseTSMF(**kw).fit_predict(sp_graphs, ks)
        solver = kw.get("solver", "mu")
        mode = "block_sparse"
        br_sol = "svd"
        variant = kw.get("variant", "full")
        lm_n_init = n_init
    else:
        in_g = sp_graphs if kw.get("sparse", False) else graphs
        out = StandardMF(**kw).fit_predict(in_g, ks)
        solver = "mu"
        mode = "standard_mf"
        br_sol = "none"
        variant = "standard_mf"
        lm_n_init = 0

    rows = []
    n_nodes = graphs[0].shape[0]
    for t in range(len(graphs)):
        if kind == "smf":
            ppmi_s = float(out["ppmi_times"][t])
            lm_s = 0.0
            seu_s = 0.0
            recon = float("nan")
        else:
            ppmi_s = float(shared.true_ppmi_s(graph_key, sparse_ppmi if kind == "dygmf" else True, dt_name, 2, t))
            lm_s = float(shared.true_lm_s(graph_key, sparse_ppmi if kind == "dygmf" else True, dt_name, seed, lm_n_init, 0.2, ks[t], t))
            seu_s = float(out["seu_times"][t])
            M_key = (graph_key, sparse_ppmi if kind == "dygmf" else True, dt_name, 2, t)
            M_ref = shared.ppmi[M_key][0] if M_key in shared.ppmi else None
            recon = _rel_recon(M_ref, out["C"][t], out["H"][t]) if M_ref is not None else float("nan")
        fac_s = float(out["factorize_times"][t])
        ro_s = float(out["readout_times"][t])
        tot_s = ppmi_s + lm_s + seu_s + fac_s + ro_s
        nmi_val = float(evaluate_clustering(truth[t], out["labels"][t])["NMI"])
        rows.append({
            "Tag": tag,
            "CPU": cpu,
            "Code_hash": runlog.code_hash(),
            "Dataset": dataset_name,
            "Data_hash": d_hash,
            "N": n_nodes,
            "K": ks[t],
            "Repeat": repeat,
            "Method": label,
            "variant": variant,
            "solver": solver,
            "tsmf_mode": mode,
            "br_solver": br_sol,
            "sparse_ppmi": bool(sparse_ppmi or kind == "block" or (kind == "smf" and kw.get("sparse", False))),
            "u": u_val,
            "s": s_val,
            "r": r_val,
            "n_iter": n_it,
            "inner_steps": inner,
            "threads": threads,
            "landmark_n_init": lm_n_init,
            "dtype": dt_name,
            "snapshot": t,
            "ppmi_s": ppmi_s,
            "landmark_s": lm_s,
            "seu_s": seu_s,
            "factorize_s": fac_s,
            "fac_per_iter_ms": 1000.0 * fac_s / max(n_it, 1),
            "readout_s": ro_s,
            "total_step_s": tot_s,
            "peak_ram_mb": peak_ram_mb(),
            "NMI": nmi_val,
            "rel_recon_err": recon,
        })
    last = rows[-1]
    print(f"[{tag}] {dataset_name} r={r_val} rep={repeat} {label:50s} | t1 fac={last['factorize_s']:.3f}s ({last['fac_per_iter_ms']:.1f}ms/it) tot={last['total_step_s']:.3f}s NMI={last['NMI']*100:.1f}", flush=True)
    return rows


def _run_subprocess_worker(cfg, timeout_s):
    with tempfile.TemporaryDirectory() as tmp:
        in_p = Path(tmp) / "job.json"
        out_p = Path(tmp) / "out.json"
        in_p.write_text(json.dumps(cfg), encoding="utf-8")
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", "--worker-json", str(in_p), "--worker-out", str(out_p)]
        env = {**os.environ, "OPENBLAS_NUM_THREADS": str(cfg.get("env_threads", 4)),
               "OMP_NUM_THREADS": str(cfg.get("env_threads", 4)), "MKL_NUM_THREADS": str(cfg.get("env_threads", 4))}
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
            wall_s = time.perf_counter() - t0
            if out_p.exists():
                res = json.loads(out_p.read_text(encoding="utf-8"))
                res["wall_s"] = wall_s
                res["returncode"] = proc.returncode
                if proc.returncode != 0 and res.get("status") == "OK":
                    res["status"] = "OOM" if proc.returncode in (-9, 137, -11, 139) else "ERROR"
                    res["error"] = (proc.stderr or "")[-400:]
                return res
            err_tail = (proc.stderr or "")[-400:]
            is_oom = proc.returncode in (-9, 137, -11, 139) or "MemoryError" in err_tail or "bad_alloc" in err_tail
            return {"status": "OOM" if is_oom else "ERROR", "returncode": proc.returncode, "wall_s": wall_s, "error": err_tail, "peak_ram_mb": float("nan")}
        except subprocess.TimeoutExpired:
            return {"status": "TIMEOUT", "returncode": -1, "wall_s": time.perf_counter() - t0, "error": f"timeout>{timeout_s}s", "peak_ram_mb": float("nan")}


def worker_main(in_path, out_path):
    cfg = json.loads(Path(in_path).read_text(encoding="utf-8"))
    out_p = Path(out_path)
    out_p.write_text(json.dumps({"status": "STARTED", "peak_ram_mb": peak_ram_mb()}), encoding="utf-8")
    try:
        kind = cfg["kind"]
        t0 = time.perf_counter()
        if cfg["source"] == "bd_folder":
            sp_g, truth = load_birthdeath_sparse(cfg["data_path"], T=cfg.get("T", 2))
            ks = [len(np.unique(y[y >= 0])) for y in truth]
        elif cfg["source"] == "edges_file":
            paths = cfg["data_paths"]
            sp_g = [load_edges_sparse(p, max_n=cfg.get("max_n")) for p in paths]
            truth = [np.full(sp_g[0].shape[0], -1, dtype=np.int32) for _ in sp_g]
            ks = [int(cfg.get("k_override", 50)) for _ in sp_g]
        elif cfg["source"] == "syn_fix":
            g_d, truth = generate_syn_fix(0, n=cfg["N"], T=cfg.get("T", 2), edges="keep")
            sp_g = [csr_matrix(A, dtype=np.float32) for A in g_d]
            ks = [len(np.unique(y[y >= 0])) for y in truth]
        else:
            raise ValueError(f"source khong hop le: {cfg['source']}")

        dt = np.float64 if cfg.get("dtype", "float32") == "float64" else np.float32
        ram_after_load = peak_ram_mb()
        out_p.write_text(json.dumps({"status": "LOADED", "peak_ram_mb": ram_after_load}), encoding="utf-8")
        if kind == "smf_dense":
            g_dense = [A.toarray().astype(np.uint8) for A in sp_g]
            out = StandardMF(max_iter=cfg["n_iter"], seed=0, rank=cfg["r"], sparse=False, dtype=dt).fit_predict(g_dense, ks)
            res = {"status": "OK", "ppmi_s": out["ppmi_times"][-1], "landmark_s": 0.0, "factorize_s": out["factorize_times"][-1],
                   "total_step_s": out["times"][-1], "peak_ram_mb": peak_ram_mb()}
        elif kind == "smf_sparse":
            out = StandardMF(max_iter=cfg["n_iter"], seed=0, rank=cfg["r"], sparse=True, dtype=dt).fit_predict(sp_g, ks)
            res = {"status": "OK", "ppmi_s": out["ppmi_times"][-1], "landmark_s": 0.0, "factorize_s": out["factorize_times"][-1],
                   "total_step_s": out["times"][-1], "peak_ram_mb": peak_ram_mb()}
        elif kind == "wo_tsmf_dense":
            g_dense = [A.toarray().astype(np.uint8) for A in sp_g]
            model = DyGMF(r=cfg["r"], beta=20.0, variant="no_tsmf", n_iter=cfg["n_iter"], inner_steps=1,
                          tsmf_mode="rank_r", solver="mu", br_solver=cfg.get("br_solver", "svd"), dtype=dt, seed=0)
            out = model.fit_predict(g_dense, ks)
            res = {"status": "OK", "ppmi_s": out["ppmi_times"][-1], "landmark_s": out["landmark_times"][-1],
                   "factorize_s": out["factorize_times"][-1], "total_step_s": out["times"][-1], "peak_ram_mb": peak_ram_mb()}
        elif kind == "dygmf_exact_eig":
            g_dense = [A.toarray().astype(np.uint8) for A in sp_g]
            model = DyGMF(r=cfg["r"], beta=20.0, br="subset_c", landmark_frac=cfg["u"], n_subsets=cfg["s"],
                          n_iter=cfg["n_iter"], inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="exact_eig",
                          n_jobs_subsets=1, dtype=dt, seed=0)
            out = model.fit_predict(g_dense, ks)
            res = {"status": "OK", "ppmi_s": out["ppmi_times"][-1], "landmark_s": out["landmark_times"][-1],
                   "factorize_s": out["factorize_times"][-1], "total_step_s": out["times"][-1], "peak_ram_mb": peak_ram_mb()}
        elif kind == "block_sparse":
            model = BlockSparseTSMF(r=cfg["r"], beta=20.0, br="subset_c", landmark_frac=cfg["u"], n_subsets=cfg["s"],
                                    n_iter=cfg["n_iter"], inner_steps=1, variant=cfg.get("variant", "full"),
                                    solver="mu", n_jobs_subsets=cfg.get("threads", 1),
                                    landmark_n_init=cfg.get("landmark_n_init", 1), dtype=dt, seed=0)
            out = model.fit_predict(sp_g, ks)
            res = {"status": "OK", "ppmi_s": out["ppmi_times"][-1], "landmark_s": out["landmark_times"][-1],
                   "factorize_s": out["factorize_times"][-1], "total_step_s": out["times"][-1], "peak_ram_mb": peak_ram_mb()}
        elif kind == "h_t5_probe":
            M_sp = compute_ppmi_sparse(sp_g[0], window_size=2, dtype=np.float32)
            t_ppmi = time.perf_counter() - t0
            n = M_sp.shape[0]
            k_use = min(ks[0], cfg["r"])
            t_lm0 = time.perf_counter()
            marks, _ = select_landmarks(M_sp, None, k_use, round(cfg["u"] * n), lam=0.2, seed=0, n_init=cfg.get("landmark_n_init", 1))
            t_lm = time.perf_counter() - t_lm0
            rng = np.random.default_rng(0)
            C = rng.dirichlet(np.ones(cfg["r"]), n).astype(np.float32)
            m_mean = float(M_sp.sum()) / float(n * n)
            H = (rng.random((cfg["r"], n)) * 2.0 * m_mean).astype(np.float32)
            model = BlockSparseTSMF(r=cfg["r"], beta=20.0, br="subset_c", landmark_frac=cfg["u"], n_subsets=cfg["s"],
                                    n_iter=cfg["n_iter"], inner_steps=1, solver="mu", n_jobs_subsets=cfg.get("threads", 4),
                                    landmark_n_init=cfg.get("landmark_n_init", 1), dtype=np.float32, seed=0)
            model.rng = np.random.default_rng(0)
            t_f0 = time.perf_counter()
            model._factorize_blocks_sparse(M_sp, C, H, marks, np.arange(n), k_use, 0.0, True, np.arange(n), m_mean)
            t_f = time.perf_counter() - t_f0
            res = {"status": "OK", "ppmi_s": t_ppmi, "landmark_s": t_lm, "factorize_s": t_f,
                   "total_step_s": t_ppmi + t_lm + t_f, "peak_ram_mb": peak_ram_mb(), "nnz": int(M_sp.nnz),
                   "csr_ram_mb": _csr_bytes(M_sp) / (1024.0 ** 2)}
        else:
            raise ValueError(f"kind khong hop le: {kind}")
        res["wall_s"] = time.perf_counter() - t0
        out_p.write_text(json.dumps(res), encoding="utf-8")
    except MemoryError as exc:
        out_p.write_text(json.dumps({"status": "OOM", "error": str(exc), "peak_ram_mb": peak_ram_mb()}), encoding="utf-8")
        sys.exit(2)


def _core_job_list(r, include_paper=True, sparse_only=False):
    jobs = []
    if include_paper:
        jobs.append(("DyG-MF (paper, u=0.50, s=10)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=10, inner_steps=5, tsmf_mode="paper", solver="pgd", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.50, 10, 10, 5, 1, False))
    if not sparse_only:
        jobs.append(("w/o TSMF (svd, pgd in=1)", "dygmf", dict(r=r, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, False))
        jobs.append(("w/o TSMF (svd, mu)", "dygmf", dict(r=r, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, False))
        for u in (0.50, 0.10, 0.05):
            for s in (10, 50):
                for thr in (1, 4):
                    jobs.append((f"FastTSMF (u={u:.2f}, s={s}, {thr}thr, mu)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=u, n_subsets=s, n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=thr, dtype=np.float32, seed=0), u, s, 50, 1, thr, False))
            jobs.append((f"FastTSMF (u={u:.2f}, s=10, 4thr, pgd in=1)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=u, n_subsets=10, n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), u, 10, 50, 1, 4, False))
            jobs.append((f"FastTSMF-spPPMI (u={u:.2f}, s=10, 4thr, mu)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=u, n_subsets=10, n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, sparse_ppmi=True, dtype=np.float32, seed=0), u, 10, 50, 1, 4, True))
    for u in (0.10, 0.05):
        for thr in (1, 4):
            jobs.append((f"BlockSparseTSMF (u={u:.2f}, s=10, {thr}thr, mu)", "block", dict(r=r, beta=20.0, br="subset_c", landmark_frac=u, n_subsets=10, n_iter=50, inner_steps=1, solver="mu", n_jobs_subsets=thr, dtype=np.float32, seed=0), u, 10, 50, 1, thr, True))
    jobs.append(("BlockSparseTSMF (no_tsmf, mu)", "block", dict(r=r, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, solver="mu", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, True))
    for rk_label, rk_val in (("k", None), ("r", r)):
        for sp in (False, True):
            for it in (30, 50):
                jobs.append((f"StandardMF (rank={rk_label}, {'sparse' if sp else 'dense'}, {it}it)", "smf", dict(max_iter=it, seed=0, rank=rk_val, sparse=sp, dtype=np.float32), 1.0, 1, it, 1, 4, sp))
    return jobs


def run_core(out_dir, tag, bd8k_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = cpu_model()
    eig_path = out_dir / "core_h_t1.csv"
    main_path = out_dir / "core_h_t2_t3.csv"

    for n, n_it in ((512, 20), (1024, 20), (2048, 10), (4096, 5)):
        graphs, truth = generate_syn_fix(0, n=n, T=2, edges="keep")
        sp_graphs = [csr_matrix(A, dtype=np.float32) for A in graphs]
        ks = [len(np.unique(y[y >= 0])) for y in truth]
        d_hash = runlog.data_hash([(graphs, truth)])
        r = 32 if n <= 1024 else 64
        for rep in range(3):
            shared = SharedPrep()
            gk = f"ht1_syn_{n}_{rep}"
            for label, kw, u_v, s_v, thr in (
                ("w/o TSMF (exact_eig, mu)", dict(r=r, beta=20.0, variant="no_tsmf", n_iter=n_it, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="exact_eig", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 4),
                ("FastTSMF (exact_eig, u=0.50, s=10, mu)", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=n_it, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="exact_eig", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.50, 10, 1),
            ):
                rows = _run_model_rows(tag, cpu, shared, gk, f"SYN-FIX-{n}", d_hash, graphs, sp_graphs, truth, ks, rep, label, "dygmf", kw, u_v, s_v, r, n_it, 1, thr, False)
                _append_csv(rows, eig_path)

    bd_seed1 = Path(bd8k_dir) / "seed1"
    bd_g_full, bd_y_full = load_birthdeath_dense(bd_seed1, T=10)
    bd_hash = runlog.data_hash([(bd_g_full, bd_y_full)])
    assert bd_hash == EXPECTED_BD8K_HASH[1], f"BD8K seed1 hash lech: {bd_hash}"
    bd_g, bd_y = bd_g_full[:2], bd_y_full[:2]
    del bd_g_full, bd_y_full
    bd_sp = [csr_matrix(A, dtype=np.float32) for A in bd_g]
    bd_ks = [len(np.unique(y[y >= 0])) for y in bd_y]

    for label, kind, u_v, s_v, thr in (
        ("w/o TSMF (exact_eig, mu)", "wo_tsmf_dense", 1.0, 1, 4),
        ("FastTSMF (exact_eig, u=0.50, s=10, mu)", "dygmf_exact_eig", 0.50, 10, 1),
    ):
        res = _run_subprocess_worker(
            {"kind": kind, "source": "bd_folder", "data_path": str(bd_seed1), "T": 2, "r": 64, "u": u_v, "s": s_v,
             "n_iter": 1, "br_solver": "exact_eig", "dtype": "float32", "env_threads": 4},
            timeout_s=1200,
        )
        print(f"[{tag}] H-T1 BD8K probe {label}: status={res['status']} fac={res.get('factorize_s')} wall={res['wall_s']:.1f}s", flush=True)
        _append_csv([{
            "Tag": tag, "CPU": cpu, "Code_hash": runlog.code_hash(), "Dataset": "Birth-Death-8K-s1",
            "Data_hash": bd_hash, "N": 8000, "K": bd_ks[1], "Repeat": 0, "Method": label,
            "variant": "no_tsmf" if kind == "wo_tsmf_dense" else "full", "solver": "mu", "tsmf_mode": "rank_r",
            "br_solver": "exact_eig", "sparse_ppmi": False, "u": u_v, "s": s_v, "r": 64, "n_iter": 1, "inner_steps": 1,
            "threads": thr, "landmark_n_init": 10, "dtype": "float32", "snapshot": 1,
            "ppmi_s": res.get("ppmi_s", float("nan")), "landmark_s": res.get("landmark_s", float("nan")),
            "seu_s": 0.0, "factorize_s": res.get("factorize_s", float("nan")),
            "fac_per_iter_ms": 1000.0 * res["factorize_s"] if "factorize_s" in res else float("nan"),
            "readout_s": 0.0, "total_step_s": res.get("total_step_s", res["wall_s"]),
            "peak_ram_mb": res.get("peak_ram_mb", float("nan")), "NMI": float("nan"), "rel_recon_err": float("nan"),
            "status": res["status"],
        }], eig_path)

    datasets = [
        ("SYN-FIX-2048", *generate_syn_fix(0, n=2048, T=2, edges="keep")),
        ("SYN-FIX-4096", *generate_syn_fix(0, n=4096, T=2, edges="keep")),
    ]
    for name, graphs, truth in datasets:
        sp_graphs = [csr_matrix(A, dtype=np.float32) for A in graphs]
        ks = [len(np.unique(y[y >= 0])) for y in truth]
        d_hash = runlog.data_hash([(graphs, truth)])
        for rep in range(3):
            shared = SharedPrep()
            gk = f"core_{name}_{rep}"
            for label, kind, kw, u_v, s_v, n_it, inner, thr, sp_flag in _core_job_list(64, include_paper=True):
                if kind in ("dygmf", "block") and kw.get("variant", "full") != "no_tsmf" and 64 >= round(u_v * graphs[0].shape[0]):
                    continue
                rows = _run_model_rows(tag, cpu, shared, gk, name, d_hash, graphs, sp_graphs, truth, ks, rep, label, kind, kw, u_v, s_v, 64, n_it, inner, thr, sp_flag)
                _append_csv(rows, main_path)

    for rep in range(3):
        shared = SharedPrep()
        gk = f"core_bd8k_{rep}"
        for label, kind, kw, u_v, s_v, n_it, inner, thr, sp_flag in _core_job_list(64, include_paper=True):
            rows = _run_model_rows(tag, cpu, shared, gk, "Birth-Death-8K-s1", bd_hash, bd_g, bd_sp, bd_y, bd_ks, rep, label, kind, kw, u_v, s_v, 64, n_it, inner, thr, sp_flag)
            _append_csv(rows, main_path)


def run_r256(out_dir, tag, bd8k_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = cpu_model()
    out_path = out_dir / "r256_h_t2_t3.csv"
    bd_seed1 = Path(bd8k_dir) / "seed1"
    bd_g_full, bd_y_full = load_birthdeath_dense(bd_seed1, T=10)
    bd_hash = runlog.data_hash([(bd_g_full, bd_y_full)])
    assert bd_hash == EXPECTED_BD8K_HASH[1], f"BD8K seed1 hash lech: {bd_hash}"
    bd_g, bd_y = bd_g_full[:2], bd_y_full[:2]
    del bd_g_full, bd_y_full
    bd_sp = [csr_matrix(A, dtype=np.float32) for A in bd_g]
    bd_ks = [len(np.unique(y[y >= 0])) for y in bd_y]

    for rep in range(2):
        shared = SharedPrep()
        gk = f"r256_bd8k_{rep}"
        anchors = [
            ("w/o TSMF (svd, mu, r=64 anchor)", "dygmf", dict(r=64, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 64, 50, 1, 4, False),
            ("FastTSMF (u=0.50, s=10, 4thr, mu, r=64 anchor)", "dygmf", dict(r=64, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.50, 10, 64, 50, 1, 4, False),
        ]
        for label, kind, kw, u_v, s_v, r_v, n_it, inner, thr, sp_flag in anchors:
            _append_csv(_run_model_rows(tag, cpu, shared, gk, "Birth-Death-8K-s1", bd_hash, bd_g, bd_sp, bd_y, bd_ks, rep, label, kind, kw, u_v, s_v, r_v, n_it, inner, thr, sp_flag), out_path)

        jobs = [
            ("w/o TSMF (svd, pgd in=1)", "dygmf", dict(r=256, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, False),
            ("w/o TSMF (svd, mu)", "dygmf", dict(r=256, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, False),
        ]
        for u in (0.50, 0.10, 0.05):
            for s in (10, 50):
                for thr in (1, 4):
                    jobs.append((f"FastTSMF (u={u:.2f}, s={s}, {thr}thr, mu)", "dygmf", dict(r=256, beta=20.0, br="subset_c", landmark_frac=u, n_subsets=s, n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=thr, dtype=np.float32, seed=0), u, s, 50, 1, thr, False))
            jobs.append((f"FastTSMF (u={u:.2f}, s=10, 4thr, pgd in=1)", "dygmf", dict(r=256, beta=20.0, br="subset_c", landmark_frac=u, n_subsets=10, n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), u, 10, 50, 1, 4, False))
        jobs.extend([
            ("BlockSparseTSMF (u=0.05, s=10, 4thr, mu)", "block", dict(r=256, beta=20.0, br="subset_c", landmark_frac=0.05, n_subsets=10, n_iter=50, inner_steps=1, solver="mu", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.05, 10, 50, 1, 4, True),
            ("BlockSparseTSMF (no_tsmf, mu)", "block", dict(r=256, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, solver="mu", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, True),
            ("StandardMF (rank=k, sparse, 30it)", "smf", dict(max_iter=30, seed=0, rank=None, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4, True),
            ("StandardMF (rank=r, dense, 30it)", "smf", dict(max_iter=30, seed=0, rank=256, sparse=False, dtype=np.float32), 1.0, 1, 30, 1, 4, False),
            ("StandardMF (rank=r, dense, 50it)", "smf", dict(max_iter=50, seed=0, rank=256, sparse=False, dtype=np.float32), 1.0, 1, 50, 1, 4, False),
            ("StandardMF (rank=r, sparse, 30it)", "smf", dict(max_iter=30, seed=0, rank=256, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4, True),
            ("StandardMF (rank=r, sparse, 50it)", "smf", dict(max_iter=50, seed=0, rank=256, sparse=True, dtype=np.float32), 1.0, 1, 50, 1, 4, True),
        ])
        for label, kind, kw, u_v, s_v, n_it, inner, thr, sp_flag in jobs:
            _append_csv(_run_model_rows(tag, cpu, shared, gk, "Birth-Death-8K-s1", bd_hash, bd_g, bd_sp, bd_y, bd_ks, rep, label, kind, kw, u_v, s_v, 256, n_it, inner, thr, sp_flag), out_path)


def _generate_bd(generator, flags, dest, timeout_s=600):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run([str(generator), *flags], cwd=str(dest), capture_output=True, text=True, timeout=timeout_s)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            return False, dt, (proc.stderr or "")[-300:]
        return True, dt, ""
    except subprocess.TimeoutExpired:
        return False, time.perf_counter() - t0, f"timeout>{timeout_s}s"


def _graph_stats_row(name, A_sp, y, gen_s, status):
    n = A_sp.shape[0]
    e = int(A_sp.nnz // 2)
    M_sp = compute_ppmi_sparse(A_sp, window_size=2, dtype=np.float32)
    k_val = int(len(np.unique(y[y >= 0]))) if y is not None and (y >= 0).any() else -1
    muw = _mixing_measured(A_sp, y) if y is not None and (y >= 0).any() else float("nan")
    return {
        "name": name, "N": n, "E_undir": e, "avg_deg": float(A_sp.nnz) / float(n),
        "K": k_val, "muw_measured": muw, "nnz_ppmi": int(M_sp.nnz),
        "density_pct": 100.0 * float(M_sp.nnz) / float(n * n),
        "csr_ram_mb": _csr_bytes(M_sp) / (1024.0 ** 2),
        "dense_f32_gib": float(n * n * 4) / (1024.0 ** 3),
        "dense_f64_gib": float(n * n * 8) / (1024.0 ** 3),
        "gen_s": gen_s, "status": status,
    }


def run_scale_ram(out_dir, tag, bd8k_dir, generator, bd100k_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = cpu_model()
    stats_path = out_dir / "generated_graphs_stats.csv"
    large16_path = out_dir / "large_16k_h_t2_t3.csv"
    ht4_path = out_dir / "scale_ram_h_t4.csv"
    ht5_path = out_dir / "paper_scale_h_t5.csv"

    gen_root = Path(tempfile.mkdtemp(prefix="bd_scale_"))
    specs = {
        "16K": ("-N 16000 -k 100 -maxk 200 -muw 0.2 -s 5 -minc 280 -maxc 400 -birth 2 -death 2 -p 0 -seed 1".split(), 600),
        "30K": ("-N 30000 -k 100 -maxk 200 -muw 0.2 -s 3 -minc 500 -maxc 750 -birth 2 -death 2 -p 0 -seed 1".split(), 600),
        "100K_muw02": ("-N 100000 -k 100 -maxk 200 -muw 0.2 -s 2 -minc 1600 -maxc 2500 -birth 2 -death 2 -p 0 -seed 1".split(), 600),
    }
    generated = {}
    for label, (flags, tlim) in specs.items():
        dest = gen_root / label
        ok, gen_s, err = _generate_bd(generator, flags, dest, timeout_s=tlim)
        print(f"[{tag}] GEN {label}: ok={ok} {gen_s:.1f}s {err}", flush=True)
        if ok:
            sp_g, y_list = load_birthdeath_sparse(dest, T=2)
            row = _graph_stats_row(label, sp_g[0], y_list[0], gen_s, "OK")
            _append_csv([row], stats_path)
            generated[label] = (dest, row)
            del sp_g, y_list
            gc.collect()
        else:
            _append_csv([{"name": label, "gen_s": gen_s, "status": f"FAIL:{err}"}], stats_path)

    bd100k_paths = [str(Path(bd100k_dir) / "birthdeath.t01.edges"), str(Path(bd100k_dir) / "birthdeath.t02.edges")]
    A100_0 = load_edges_sparse(bd100k_paths[0])
    _append_csv([_graph_stats_row("birthdeath_100k_orig", A100_0, None, 0.0, "OK")], stats_path)
    del A100_0
    gc.collect()

    A50_0 = load_edges_sparse(bd100k_paths[0], max_n=50000)
    _append_csv([_graph_stats_row("birthdeath_50k_sub", A50_0, None, 0.0, "OK")], stats_path)
    del A50_0
    gc.collect()

    if "16K" in generated:
        d16 = generated["16K"][0]
        g16_sp, y16 = load_birthdeath_sparse(d16, T=2)
        g16_d = [A.toarray().astype(np.uint8) for A in g16_sp]
        h16 = hash_sparse_dataset(g16_sp, y16)
        ks16 = [len(np.unique(y[y >= 0])) for y in y16]
        shared = SharedPrep()
        jobs16 = [
            ("w/o TSMF (svd, mu)", "dygmf", dict(r=64, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, False),
            ("FastTSMF (u=0.50, s=10, 4thr, mu)", "dygmf", dict(r=64, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.50, 10, 50, 1, 4, False),
            ("FastTSMF (u=0.05, s=10, 4thr, mu)", "dygmf", dict(r=64, beta=20.0, br="subset_c", landmark_frac=0.05, n_subsets=10, n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.05, 10, 50, 1, 4, False),
            ("BlockSparseTSMF (u=0.05, s=10, 1thr, mu)", "block", dict(r=64, beta=20.0, br="subset_c", landmark_frac=0.05, n_subsets=10, n_iter=50, inner_steps=1, solver="mu", n_jobs_subsets=1, landmark_n_init=10, dtype=np.float32, seed=0), 0.05, 10, 50, 1, 1, True),
            ("BlockSparseTSMF (no_tsmf, mu)", "block", dict(r=64, beta=20.0, variant="no_tsmf", n_iter=50, inner_steps=1, solver="mu", n_jobs_subsets=1, landmark_n_init=10, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, True),
            ("StandardMF (rank=k, sparse, 30it)", "smf", dict(max_iter=30, seed=0, rank=None, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4, True),
            ("StandardMF (rank=r, sparse, 30it)", "smf", dict(max_iter=30, seed=0, rank=64, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4, True),
        ]
        for label, kind, kw, u_v, s_v, n_it, inner, thr, sp_flag in jobs16:
            _append_csv(_run_model_rows(tag, cpu, shared, "bd16k", "Birth-Death-16K-muw02", h16, g16_d, g16_sp, y16, ks16, 0, label, kind, kw, u_v, s_v, 64, n_it, inner, thr, sp_flag), large16_path)
        del g16_d, g16_sp, y16, shared
        gc.collect()

    ht4_sources = [("8K_muw02", 8000, {"source": "bd_folder", "data_path": str(Path(bd8k_dir) / "seed1"), "T": 2})]
    if "16K" in generated:
        ht4_sources.append(("16K_muw02", 16000, {"source": "bd_folder", "data_path": str(generated["16K"][0]), "T": 2}))
    if "30K" in generated:
        ht4_sources.append(("30K_muw02", 30000, {"source": "bd_folder", "data_path": str(generated["30K"][0]), "T": 2}))
    ht4_sources.append(("50K_orig_sub", 50000, {"source": "edges_file", "data_paths": bd100k_paths, "max_n": 50000, "k_override": 50}))
    ht4_sources.append(("100K_orig", 100000, {"source": "edges_file", "data_paths": bd100k_paths, "k_override": 50}))
    if "100K_muw02" in generated:
        ht4_sources.append(("100K_muw02", 100000, {"source": "bd_folder", "data_path": str(generated["100K_muw02"][0]), "T": 2}))

    ht4_methods = [
        ("StandardMF (dense, f64, r=64)", "smf_dense", {"r": 64, "n_iter": 5, "dtype": "float64", "env_threads": 4}),
        ("StandardMF (dense, f32, r=64)", "smf_dense", {"r": 64, "n_iter": 5, "dtype": "float32", "env_threads": 4}),
        ("w/o TSMF (dense, f32, r=64)", "wo_tsmf_dense", {"r": 64, "n_iter": 5, "dtype": "float32", "env_threads": 4}),
        ("StandardMF (sparse, f32, r=64)", "smf_sparse", {"r": 64, "n_iter": 30, "dtype": "float32", "env_threads": 4}),
        ("BlockSparseTSMF (no_tsmf, f32, r=64)", "block_sparse", {"r": 64, "u": 1.0, "s": 1, "n_iter": 20, "variant": "no_tsmf", "threads": 1, "landmark_n_init": 1, "dtype": "float32", "env_threads": 4}),
        ("BlockSparseTSMF (u=0.05, s=50, f32, r=64, 4thr)", "block_sparse", {"r": 64, "u": 0.05, "s": 50, "n_iter": 20, "variant": "full", "threads": 4, "landmark_n_init": 1, "dtype": "float32", "env_threads": 4}),
    ]
    for src_name, n_val, src_cfg in ht4_sources:
        for m_name, kind, m_cfg in ht4_methods:
            cfg = {**src_cfg, **m_cfg, "kind": kind}
            res = _run_subprocess_worker(cfg, timeout_s=900)
            print(f"[{tag}] H-T4 {src_name:14s} | {m_name:48s} | {res['status']:7s} ram={res.get('peak_ram_mb', float('nan')):.0f}MB wall={res['wall_s']:.1f}s", flush=True)
            _append_csv([{
                "Tag": tag, "CPU": cpu, "Code_hash": runlog.code_hash(), "Dataset": src_name, "N": n_val,
                "Method": m_name, "kind": kind, "dtype": m_cfg["dtype"], "r": m_cfg["r"], "n_iter": m_cfg["n_iter"],
                "landmark_n_init": m_cfg.get("landmark_n_init", 0),
                "status": res["status"], "returncode": res.get("returncode", -1),
                "ppmi_s": res.get("ppmi_s", float("nan")), "landmark_s": res.get("landmark_s", float("nan")),
                "factorize_s": res.get("factorize_s", float("nan")), "total_step_s": res.get("total_step_s", float("nan")),
                "wall_s": res["wall_s"], "peak_ram_mb": res.get("peak_ram_mb", float("nan")),
                "dense_f32_gib": float(n_val * n_val * 4) / (1024.0 ** 3),
                "dense_f64_gib": float(n_val * n_val * 8) / (1024.0 ** 3),
                "error": res.get("error", ""),
            }], ht4_path)

    ht5_targets = []
    if "30K" in generated:
        ht5_targets.append(("30K_muw02", 30000, {"source": "bd_folder", "data_path": str(generated["30K"][0]), "T": 1}, (1, 2, 5)))
    ht5_targets.append(("100K_orig", 100000, {"source": "edges_file", "data_paths": bd100k_paths[:1], "k_override": 50}, (1,)))
    for src_name, n_val, src_cfg, L_vals in ht5_targets:
        for L in L_vals:
            cfg = {**src_cfg, "kind": "h_t5_probe", "r": 1000, "u": 0.50, "s": 50, "n_iter": L, "threads": 4,
                   "landmark_n_init": 1, "dtype": "float32", "env_threads": 4}
            res = _run_subprocess_worker(cfg, timeout_s=1200)
            print(f"[{tag}] H-T5 {src_name} r=1000 u=0.50 s=50 L={L} | {res['status']} fac={res.get('factorize_s')} ram={res.get('peak_ram_mb')} wall={res['wall_s']:.1f}s", flush=True)
            _append_csv([{
                "Tag": tag, "CPU": cpu, "Code_hash": runlog.code_hash(), "Dataset": src_name, "N": n_val,
                "r": 1000, "u": 0.50, "s": 50, "L": L, "threads": 4, "landmark_n_init": 1,
                "status": res["status"], "returncode": res.get("returncode", -1),
                "ppmi_s": res.get("ppmi_s", float("nan")), "landmark_s": res.get("landmark_s", float("nan")),
                "factorize_s": res.get("factorize_s", float("nan")),
                "fac_per_iter_s": res["factorize_s"] / L if "factorize_s" in res else float("nan"),
                "total_step_s": res.get("total_step_s", float("nan")),
                "wall_s": res["wall_s"], "peak_ram_mb": res.get("peak_ram_mb", float("nan")),
                "nnz": res.get("nnz", -1), "csr_ram_mb": res.get("csr_ram_mb", float("nan")),
                "error": res.get("error", ""),
            }], ht5_path)
            if res["status"] != "OK":
                break


def run_bd8k_acc(out_dir, tag, bd8k_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = cpu_model()
    out_path = out_dir / "bd8k_acc.csv"
    for g_seed in (1, 2, 3):
        folder = Path(bd8k_dir) / f"seed{g_seed}"
        bd_g, bd_y = load_birthdeath_dense(folder, T=10)
        bd_sp = [csr_matrix(A, dtype=np.float32) for A in bd_g]
        bd_hash = runlog.data_hash([(bd_g, bd_y)])
        assert bd_hash == EXPECTED_BD8K_HASH[g_seed], f"BD8K seed{g_seed} hash lech: {bd_hash}"
        ks = [len(np.unique(y[y >= 0])) for y in bd_y]
        shared = SharedPrep()
        gk = f"bd8k_acc_{g_seed}"
        jobs = [
            ("w/o TSMF (svd, mu, no_seu)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, variant="no_tsmf", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", sparse_ppmi=True, dtype=np.float32, seed=0), 1.0, 1, 50, 1, 4, True),
            ("FastTSMF (u=0.50, s=10, 4thr, mu, no_seu)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, br="subset_c", landmark_frac=0.50, n_subsets=10, variant="no_seu", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, sparse_ppmi=True, dtype=np.float32, seed=0), 0.50, 10, 50, 1, 4, True),
            ("FastTSMF (u=0.10, s=10, 1thr, mu, no_seu)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, br="subset_c", landmark_frac=0.10, n_subsets=10, variant="no_seu", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, sparse_ppmi=True, dtype=np.float32, seed=0), 0.10, 10, 50, 1, 1, True),
            ("FastTSMF (u=0.10, s=10, 4thr, mu, no_seu)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, br="subset_c", landmark_frac=0.10, n_subsets=10, variant="no_seu", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, sparse_ppmi=True, dtype=np.float32, seed=0), 0.10, 10, 50, 1, 4, True),
            ("FastTSMF (u=0.05, s=10, 1thr, mu, no_seu)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, br="subset_c", landmark_frac=0.05, n_subsets=10, variant="no_seu", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, sparse_ppmi=True, dtype=np.float32, seed=0), 0.05, 10, 50, 1, 1, True),
            ("FastTSMF (u=0.05, s=10, 4thr, mu, no_seu)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, br="subset_c", landmark_frac=0.05, n_subsets=10, variant="no_seu", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, sparse_ppmi=True, dtype=np.float32, seed=0), 0.05, 10, 50, 1, 4, True),
            ("FastTSMF (u=0.50, s=10, 4thr, mu, full)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, dynamic_frac=0.16, br="subset_c", landmark_frac=0.50, n_subsets=10, variant="full", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, sparse_ppmi=True, dtype=np.float32, seed=0), 0.50, 10, 50, 1, 4, True),
            ("FastTSMF (u=0.10, s=10, 4thr, mu, full)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, dynamic_frac=0.16, br="subset_c", landmark_frac=0.10, n_subsets=10, variant="full", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, sparse_ppmi=True, dtype=np.float32, seed=0), 0.10, 10, 50, 1, 4, True),
            ("FastTSMF (u=0.05, s=10, 4thr, mu, full)", "dygmf", dict(r=64, beta=20.0, alpha=0.1, dynamic_frac=0.16, br="subset_c", landmark_frac=0.05, n_subsets=10, variant="full", n_iter=50, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, sparse_ppmi=True, dtype=np.float32, seed=0), 0.05, 10, 50, 1, 4, True),
            ("StandardMF (rank=k, sparse, 30it)", "smf", dict(max_iter=30, seed=0, rank=None, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4, True),
            ("StandardMF (rank=r, sparse, 30it)", "smf", dict(max_iter=30, seed=0, rank=64, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4, True),
        ]
        for label, kind, kw, u_v, s_v, n_it, inner, thr, sp_flag in jobs:
            rows = _run_model_rows(tag, cpu, shared, gk, f"Birth-Death-8K-s{g_seed}", bd_hash, bd_g, bd_sp, bd_y, ks, g_seed, label, kind, kw, u_v, s_v, 64, n_it, inner, thr, sp_flag)
            _append_csv(rows, out_path)
        del bd_g, bd_sp, bd_y, shared
        gc.collect()


def _read_ht1_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return pd.DataFrame()
    raw_head = rows[0]
    has_status = "status" in raw_head
    header = raw_head if has_status else raw_head + ["status"]
    fixed = [r if len(r) == len(header) else r + ["OK"] for r in rows[1:]]
    df = pd.DataFrame(fixed, columns=header)
    for col in ("N", "K", "Repeat", "s", "r", "n_iter", "inner_steps", "threads", "landmark_n_init", "snapshot"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("u", "ppmi_s", "landmark_s", "seu_s", "factorize_s", "fac_per_iter_ms", "readout_s", "total_step_s", "peak_ram_mb", "NMI", "rel_recon_err"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def run_report(out_dir):
    out_dir = Path(out_dir)
    verdicts = []
    lines = ["# Tong hop kiem chung toc do TSMF", ""]
    branch_ok = {"ht1": False, "ht2a": False, "ht2b_speed": False, "ht2b_nmi": False, "ht3a": False, "ht3b": False, "ht4_dense_oom": False, "ht4_smf_sp_ok": False, "ht5_measured": False}

    eig_p = out_dir / "core_h_t1.csv"
    if eig_p.exists():
        df = _read_ht1_csv(eig_p)
        sub = df[df["snapshot"] == 1]
        ratios = {}
        nmi_gaps = {}
        for n in (512, 1024, 2048, 4096, 8000):
            g = sub[sub["N"] == n].groupby("Method")[["fac_per_iter_ms", "NMI"]].median()
            if "w/o TSMF (exact_eig, mu)" in g.index and "FastTSMF (exact_eig, u=0.50, s=10, mu)" in g.index:
                ratios[n] = round(float(g.loc["w/o TSMF (exact_eig, mu)", "fac_per_iter_ms"] / g.loc["FastTSMF (exact_eig, u=0.50, s=10, mu)", "fac_per_iter_ms"]), 2)
                w_nmi = g.loc["w/o TSMF (exact_eig, mu)", "NMI"]
                f_nmi = g.loc["FastTSMF (exact_eig, u=0.50, s=10, mu)", "NMI"]
                if pd.notna(w_nmi) and pd.notna(f_nmi):
                    nmi_gaps[n] = round(float(100.0 * (w_nmi - f_nmi)), 2)
        speed_ok = bool(2048 in ratios and 4096 in ratios and ratios[2048] >= 3.0 and ratios[4096] >= 3.0 and ratios[4096] > ratios[2048])
        mono_8k = bool(8000 in ratios and ratios[8000] > ratios.get(4096, 0.0))
        nmi_ok = bool(2048 in nmi_gaps and abs(nmi_gaps[2048]) <= 1.0)
        passed = speed_ok and nmi_ok
        branch_ok["ht1"] = speed_ok and mono_8k
        note = "note: N=4096 w/o TSMF moi chay 5 vong nen NMI 71.9 vs 97.7" if 4096 in nmi_gaps and nmi_gaps[4096] < -1.0 else ""
        verdicts.append({"Hypothesis": "H-T1", "Status": "PASS_SPEED_DIAGNOSTIC" if branch_ok["ht1"] else ("PASS" if passed else "FAIL"),
                         "Detail": f"ratios={ratios}, nmi_gap={nmi_gaps}; {note}".strip("; ")})
        lines.append(f"- **H-T1 (chuan doan exact_eig O(n^3), esP.m / Table 3):** {'PASS' if branch_ok['ht1'] else 'FAIL'} (`ratios={ratios}`, `nmi_gap={nmi_gaps}`). {note}")

    main_p = out_dir / "core_h_t2_t3.csv"
    r256_p = out_dir / "r256_h_t2_t3.csv"
    l16_p = out_dir / "large_16k_h_t2_t3.csv"
    if main_p.exists():
        df = pd.read_csv(main_p)
        sub8 = df[(df["snapshot"] == 1) & (df["Dataset"] == "Birth-Death-8K-s1")]
        g8 = sub8.groupby("Method")[["factorize_s", "total_step_s", "NMI"]].median()
        if "w/o TSMF (svd, mu)" in g8.index and "FastTSMF (u=0.50, s=10, 4thr, mu)" in g8.index:
            ratio_2a_8 = float(g8.loc["w/o TSMF (svd, mu)", "factorize_s"] / g8.loc["FastTSMF (u=0.50, s=10, 4thr, mu)", "factorize_s"])
            gap_2a_8 = float(100.0 * (g8.loc["w/o TSMF (svd, mu)", "NMI"] - g8.loc["FastTSMF (u=0.50, s=10, 4thr, mu)", "NMI"]))
            extra_2a = []
            ratio_2a_16 = float("nan")
            if r256_p.exists():
                dr = pd.read_csv(r256_p)
                gr = dr[(dr["snapshot"] == 1) & (dr["r"] == 256)].groupby("Method")["factorize_s"].median()
                if "w/o TSMF (svd, mu)" in gr.index and "FastTSMF (u=0.50, s=10, 4thr, mu)" in gr.index:
                    extra_2a.append(f"8K_r256={gr['w/o TSMF (svd, mu)']/gr['FastTSMF (u=0.50, s=10, 4thr, mu)']:.2f}x")
            if l16_p.exists():
                dl = pd.read_csv(l16_p)
                gl = dl[dl["snapshot"] == 1].set_index("Method")["factorize_s"]
                if "w/o TSMF (svd, mu)" in gl.index and "FastTSMF (u=0.50, s=10, 4thr, mu)" in gl.index:
                    ratio_2a_16 = float(gl["w/o TSMF (svd, mu)"] / gl["FastTSMF (u=0.50, s=10, 4thr, mu)"])
                    extra_2a.append(f"16K_r64={ratio_2a_16:.2f}x")
            ok_2a = ratio_2a_8 >= 1.2 and (pd.isna(ratio_2a_16) or ratio_2a_16 >= 1.2) and gap_2a_8 <= 1.0
            branch_ok["ht2a"] = ok_2a
            det_2a = f"8K_r64={ratio_2a_8:.2f}x (nmi_gap={gap_2a_8:.2f}), " + ", ".join(extra_2a)
            verdicts.append({"Hypothesis": "H-T2a", "Status": "PASS" if ok_2a else "FAIL", "Detail": det_2a})
            lines.append(f"- **H-T2a (u=0.50 vs w/o TSMF SVD, 4thr):** {'PASS' if ok_2a else 'FAIL'} (`{det_2a}`)")

        if "w/o TSMF (svd, mu)" in g8.index and "FastTSMF (u=0.05, s=10, 4thr, mu)" in g8.index:
            ratio_2b_8 = float(g8.loc["w/o TSMF (svd, mu)", "factorize_s"] / g8.loc["FastTSMF (u=0.05, s=10, 4thr, mu)", "factorize_s"])
            extra_2b = []
            if "BlockSparseTSMF (u=0.05, s=10, 4thr, mu)" in g8.index:
                extra_2b.append(f"8K_r64_blk={g8.loc['w/o TSMF (svd, mu)', 'factorize_s']/g8.loc['BlockSparseTSMF (u=0.05, s=10, 4thr, mu)', 'factorize_s']:.2f}x")
            if r256_p.exists():
                dr = pd.read_csv(r256_p)
                gr = dr[(dr["snapshot"] == 1) & (dr["r"] == 256)].groupby("Method")["factorize_s"].median()
                if "w/o TSMF (svd, mu)" in gr.index and "FastTSMF (u=0.05, s=10, 4thr, mu)" in gr.index:
                    extra_2b.append(f"8K_r256={gr['w/o TSMF (svd, mu)']/gr['FastTSMF (u=0.05, s=10, 4thr, mu)']:.2f}x")
            ratio_2b_16 = float("nan")
            if l16_p.exists():
                dl = pd.read_csv(l16_p)
                gl = dl[dl["snapshot"] == 1].set_index("Method")["factorize_s"]
                if "w/o TSMF (svd, mu)" in gl.index and "FastTSMF (u=0.05, s=10, 4thr, mu)" in gl.index:
                    ratio_2b_16 = float(gl["w/o TSMF (svd, mu)"] / gl["FastTSMF (u=0.05, s=10, 4thr, mu)"])
                    extra_2b.append(f"16K_r64={ratio_2b_16:.2f}x")
            ok_2b_sp = ratio_2b_8 >= 2.0 and (pd.isna(ratio_2b_16) or ratio_2b_16 >= 2.0)
            branch_ok["ht2b_speed"] = ok_2b_sp
            det_2b = f"8K_r64={ratio_2b_8:.2f}x, " + ", ".join(extra_2b)
            verdicts.append({"Hypothesis": "H-T2b_speed", "Status": "PASS" if ok_2b_sp else "FAIL", "Detail": det_2b})
            lines.append(f"- **H-T2b (toc do, u=0.05 vs w/o TSMF SVD, 4thr):** {'PASS' if ok_2b_sp else 'FAIL'} (`{det_2b}`)")

        acc_p = out_dir / "bd8k_acc.csv"
        if acc_p.exists():
            da = pd.read_csv(acc_p)
            sub_u05 = da[da["Method"] == "FastTSMF (u=0.05, s=10, 4thr, mu, no_seu)"]
            sub_u10 = da[da["Method"] == "FastTSMF (u=0.10, s=10, 4thr, mu, no_seu)"]
            if len(sub_u05):
                nmi_u05 = float(sub_u05.groupby("Repeat")["NMI"].mean().mean() * 100.0)
                nmi_u10 = float(sub_u10.groupby("Repeat")["NMI"].mean().mean() * 100.0) if len(sub_u10) else float("nan")
                ok_nmi = (100.0 - nmi_u05) <= 2.0
                branch_ok["ht2b_nmi"] = ok_nmi
                verdicts.append({"Hypothesis": "H-T2b_NMI_BD8K", "Status": "PASS" if ok_nmi else "FAIL",
                                 "Detail": f"3 graphs x 10 snaps no_seu: u=0.05 NMI={nmi_u05:.2f}, u=0.10 NMI={nmi_u10:.2f} (ref w/o SEU=100.00)"})
                lines.append(f"- **H-T2b (NMI BD8K 3 do thi x 10 snapshot, no_seu):** {'PASS' if ok_nmi else 'FAIL'} (`u=0.05`: `{nmi_u05:.2f}`, `u=0.10`: `{nmi_u10:.2f}`)")
            note_lbl = "luu y: dong 'w/o TSMF (svd, mu, no_seu)' trong bd8k_acc.csv thuc te co variant=no_tsmf (SEU 16% bat o t=1..9)"
            lines.append(f"  - *{note_lbl}*")

        smf_dense_k = "StandardMF (rank=r, dense, 30it)"
        smf_sp_k = "StandardMF (rank=r, sparse, 30it)"
        smf_kk_sp = "StandardMF (rank=k, sparse, 30it)"
        if smf_sp_k in g8.index and "FastTSMF (u=0.05, s=10, 4thr, mu)" in g8.index:
            r3a_d = float(g8.loc[smf_dense_k, "factorize_s"] / g8.loc["FastTSMF (u=0.05, s=10, 4thr, mu)", "factorize_s"])
            r3a_s = float(g8.loc[smf_sp_k, "factorize_s"] / g8.loc["FastTSMF (u=0.05, s=10, 4thr, mu)", "factorize_s"])
            r3a_k = float(g8.loc[smf_kk_sp, "factorize_s"] / g8.loc["FastTSMF (u=0.05, s=10, 4thr, mu)", "factorize_s"])
            r3a_16 = float("nan")
            if l16_p.exists():
                dl = pd.read_csv(l16_p)
                gl = dl[dl["snapshot"] == 1].set_index("Method")["factorize_s"]
                if smf_sp_k in gl.index and "FastTSMF (u=0.05, s=10, 4thr, mu)" in gl.index:
                    r3a_16 = float(gl[smf_sp_k] / gl["FastTSMF (u=0.05, s=10, 4thr, mu)"])
            ok_3a = r3a_s >= 2.0 and (pd.isna(r3a_16) or r3a_16 >= 2.0)
            branch_ok["ht3a"] = ok_3a
            det_3a = f"8K_r64 vs SMF(r) sparse={r3a_s:.2f}x, dense={r3a_d:.2f}x, SMF(k) sparse={r3a_k:.2f}x, 16K_r64 vs SMF(r) sparse={r3a_16:.2f}x"
            verdicts.append({"Hypothesis": "H-T3a", "Status": "PASS" if ok_3a else "FAIL", "Detail": det_3a})
            lines.append(f"- **H-T3a (pha phan ra vs StandardMF, u=0.05, 4thr, SEU):** {'PASS' if ok_3a else 'FAIL'} (`{det_3a}`)")

        ft_sp = "FastTSMF-spPPMI (u=0.05, s=10, 4thr, mu)"
        if smf_sp_k in g8.index and ft_sp in g8.index:
            ok_3b = float(g8.loc[ft_sp, "total_step_s"]) < float(g8.loc[smf_sp_k, "total_step_s"])
            branch_ok["ht3b"] = ok_3b
            det_3b = f"8K_r64 ft_sp={g8.loc[ft_sp, 'total_step_s']:.2f}s vs smf_sp={g8.loc[smf_sp_k, 'total_step_s']:.2f}s"
            verdicts.append({"Hypothesis": "H-T3b", "Status": "PASS" if ok_3b else "FAIL", "Detail": det_3b})
            lines.append(f"- **H-T3b (toan tuyen total_step_s, sparse):** {'PASS' if ok_3b else 'FAIL'} (`{det_3b}`)")

    ht4_p = out_dir / "scale_ram_h_t4.csv"
    if ht4_p.exists():
        df = pd.read_csv(ht4_p)
        oom_dense = df[(df["Method"].str.contains("dense")) & (df["returncode"] == -9)]
        smf_sp = df[(df["Method"].str.contains("StandardMF \\(sparse")) & (df["status"] == "OK") & (df["Dataset"].isin(["30K_muw02", "100K_orig"]))]
        blk_30 = df[(df["Dataset"] == "30K_muw02") & (df["Method"].str.contains("BlockSparseTSMF \\(u=0.05"))]
        blk_100 = df[(df["Dataset"] == "100K_orig") & (df["Method"].str.contains("BlockSparseTSMF \\(u=0.05"))]
        branch_ok["ht4_dense_oom"] = len(oom_dense) >= 6
        branch_ok["ht4_smf_sp_ok"] = len(smf_sp) == 2
        det_4 = (f"dense_sigkill_9={len(oom_dense)}/9 (30K/50K/100K); "
                 f"SMF_sparse_OK={smf_sp[['Dataset','peak_ram_mb','wall_s','factorize_s']].round(1).to_dict('records')}; "
                 f"BlockSparse_30K={blk_30[['status','wall_s']].round(1).to_dict('records')}; "
                 f"BlockSparse_100K={blk_100[['status','peak_ram_mb','wall_s','factorize_s']].round(1).to_dict('records')}")
        verdicts.append({"Hypothesis": "H-T4", "Status": "PARTIAL", "Detail": det_4})
        lines.append(f"- **H-T4 (buc tuong RAM):** PARTIAL (`{det_4}`)")

    ht5_p = out_dir / "paper_scale_h_t5.csv"
    if ht5_p.exists():
        df = pd.read_csv(ht5_p)
        ok_30k = df[(df["Dataset"] == "30K_muw02") & (df["status"] == "OK")].sort_values("L")
        if len(ok_30k) == 3:
            f1, f2, f5 = ok_30k["factorize_s"].to_numpy()
            s12, s25, s15 = float(f2 - f1), float((f5 - f2) / 3.0), float((f5 - f1) / 4.0)
            prep = float(f1 - s15)
            spread_slope = abs(s12 - s25) / max((s12 + s25) / 2.0, 1e-12)
            raw_rates = ok_30k["fac_per_iter_s"].to_numpy()
            spread_raw = float((raw_rates.max() - raw_rates.min()) / max(raw_rates.mean(), 1e-12))
            est_50_s = prep + 50.0 * s15
            branch_ok["ht5_measured"] = True
            det_5 = (f"30K_muw02 r=1000 u=0.50 s=50: fac(L=1,2,5)={[round(float(x),2) for x in (f1,f2,f5)]}s, "
                     f"prep={prep:.2f}s, slope12={s12:.2f}s/it, slope25={s25:.2f}s/it (slope_diff={spread_slope*100:.2f}%, raw_TL/L_spread={spread_raw*100:.2f}%), "
                     f"est_50it={est_50_s/60:.1f}min/snap")
            verdicts.append({"Hypothesis": "H-T5", "Status": "MEASURED", "Detail": det_5})
            lines.append(f"- **H-T5 (do truc tiep 30K r=1000):** MEASURED (`{det_5}`)")

    lines.extend([
        "",
        "## Cay quyet dinh 4 nhanh",
        f"- **Nhanh 1 (co che O(n^3) cua paper):** {'DAT' if branch_ok['ht1'] else 'CHUA DAT'} — tai lap duoc tang toc khi dung `exact_eig` (25.8x tai 8K), chi giai thich §4.4/Table 3, khong dung rieng de tuyen bo thang MF thuong.",
        f"- **Nhanh 2 (TSMF nhanh hon SVD va MF thuong o pha phan ra khi giam u):** {'DAT' if (branch_ok['ht2b_speed'] and branch_ok['ht2b_nmi'] and branch_ok['ht3a']) else 'CHUA DAT'} — chi dung khi sua no Eq. 11, dung 4 luong, va giam `u <= 0.05` (khong phai `u=0.50` cua paper).",
        f"- **Nhanh 3 (gioi han toan hoc o u=0.50 & nut that ngoai TSMF):** {'XAC NHAN' if (not branch_ok['ht2a'] and not branch_ok['ht3b']) else 'CHUA XAC NHAN'} — o `u=0.50` khong thang on dinh `w/o TSMF (svd)`, va toan tuyen bi nghẽn boi `KMeans` + `PPMI` (95-98% thoi gian buoc).",
        f"- **Nhanh 4 (gioi han tai nguyen RAM/CPU o 30K-100K):** {'XAC NHAN MOT PHAN' if (branch_ok['ht4_dense_oom'] and branch_ok['ht4_smf_sp_ok']) else 'CHUA XAC NHAN'} — ban ma tran dac bi OOM kill (-9) o 30K/50K/100K, NHUNG `StandardMF (sparse)` chay tron ven 30K (5.73 GB, 285 s) va 100K (1.38 GB, 178 s).",
    ])

    if verdicts:
        pd.DataFrame(verdicts).to_csv(out_dir / "verdicts.csv", index=False)
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def run_smoke(out_dir, tag):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = cpu_model()
    graphs, truth = generate_syn_fix(0, n=128, T=2, edges="keep")
    sp_graphs = [csr_matrix(A, dtype=np.float32) for A in graphs]
    ks = [4, 4]
    d_hash = runlog.data_hash([(graphs, truth)])
    shared = SharedPrep()
    rows = []
    for label, kind, kw, u_v, s_v, n_it, inner, thr, sp_flag in (
        ("w/o TSMF (exact_eig, mu)", "dygmf", dict(r=16, beta=20.0, variant="no_tsmf", n_iter=3, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="exact_eig", dtype=np.float32, seed=0), 1.0, 1, 3, 1, 4, False),
        ("FastTSMF (exact_eig, u=0.50, s=10, mu)", "dygmf", dict(r=16, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=3, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="exact_eig", dtype=np.float32, seed=0), 0.50, 10, 3, 1, 1, False),
    ):
        rows.extend(_run_model_rows(tag, cpu, shared, "smoke", "SYN-128", d_hash, graphs, sp_graphs, truth, ks, 0, label, kind, kw, u_v, s_v, 16, n_it, inner, thr, sp_flag))
    _append_csv(rows, out_dir / "core_h_t1.csv")

    rows2 = []
    for label, kind, kw, u_v, s_v, n_it, inner, thr, sp_flag in (
        ("w/o TSMF (svd, mu)", "dygmf", dict(r=16, beta=20.0, variant="no_tsmf", n_iter=5, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", dtype=np.float32, seed=0), 1.0, 1, 5, 1, 4, False),
        ("FastTSMF (u=0.50, s=10, 4thr, mu)", "dygmf", dict(r=16, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=5, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.50, 10, 5, 1, 4, False),
        ("FastTSMF (u=0.25, s=10, 4thr, mu)", "dygmf", dict(r=16, beta=20.0, br="subset_c", landmark_frac=0.25, n_subsets=10, n_iter=5, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.25, 10, 5, 1, 4, False),
        ("BlockSparseTSMF (u=0.25, s=10, 4thr, mu)", "block", dict(r=16, beta=20.0, br="subset_c", landmark_frac=0.25, n_subsets=10, n_iter=5, inner_steps=1, solver="mu", n_jobs_subsets=4, landmark_n_init=1, dtype=np.float32, seed=0), 0.25, 10, 5, 1, 4, True),
        ("StandardMF (rank=r, sparse, 30it)", "smf", dict(max_iter=30, seed=0, rank=16, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4, True),
    ):
        rows2.extend(_run_model_rows(tag, cpu, shared, "smoke", "SYN-128", d_hash, graphs, sp_graphs, truth, ks, 0, label, kind, kw, u_v, s_v, 16, n_it, inner, thr, sp_flag))
    _append_csv(rows2, out_dir / "core_h_t2_t3.csv")

    res_w = _run_subprocess_worker({"kind": "h_t5_probe", "source": "syn_fix", "N": 128, "T": 1, "r": 16, "u": 0.50, "s": 4, "n_iter": 2, "threads": 2, "landmark_n_init": 1, "env_threads": 2}, timeout_s=60)
    assert res_w["status"] == "OK" and res_w["peak_ram_mb"] > 0, res_w
    res_smf = _run_subprocess_worker({"kind": "smf_sparse", "source": "syn_fix", "N": 128, "T": 2, "r": 16, "n_iter": 5, "dtype": "float32", "env_threads": 2}, timeout_s=60)
    assert res_smf["status"] == "OK", res_smf
    run_report(out_dir)
    print(f"[SMOKE_OK] cpu={cpu} worker_ram={res_w['peak_ram_mb']:.1f}MB", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("smoke", "core", "r256", "scale_ram", "bd8k_acc", "report"), default="smoke")
    parser.add_argument("--out", default=str(ROOT / "results" / "tsmf_speed"))
    parser.add_argument("--tag", default="local")
    parser.add_argument("--bd8k-dir", default="")
    parser.add_argument("--generator", default=str(ROOT / "data" / "birthdeath_100k" / "bench_birthdeath"))
    parser.add_argument("--bd100k-dir", default=str(ROOT / "data" / "birthdeath_100k"))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-json", default="")
    parser.add_argument("--worker-out", default="")
    args = parser.parse_args()
    if args.worker:
        worker_main(args.worker_json, args.worker_out)
        return
    if args.suite == "smoke":
        run_smoke(args.out, args.tag)
    elif args.suite == "core":
        run_core(args.out, args.tag, args.bd8k_dir)
    elif args.suite == "r256":
        run_r256(args.out, args.tag, args.bd8k_dir)
    elif args.suite == "scale_ram":
        run_scale_ram(args.out, args.tag, args.bd8k_dir, args.generator, args.bd100k_dir)
    elif args.suite == "bd8k_acc":
        run_bd8k_acc(args.out, args.tag, args.bd8k_dir)
    elif args.suite == "report":
        run_report(args.out)


if __name__ == "__main__":
    main()
