import argparse
import os
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from reproduction.dataset import generate_syn_fix, load_birthdeath
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF, compute_ppmi, compute_ppmi_sparse
from reproduction.tsmf_block import BlockSparseTSMF, peak_ram_mb

OUT = ROOT / "results" / "tsmf_speed"


def _rel_recon(M, C, H):
    M_d = M.toarray() if hasattr(M, "toarray") else M
    denom = max(float(np.linalg.norm(M_d)), 1e-12)
    return float(np.linalg.norm(M_d - C @ H) / denom)


def _profile_birthdeath_100k_t01():
    edges_path = ROOT / "data" / "birthdeath_100k" / "birthdeath.t01.edges"
    t0 = time.perf_counter()
    edges = pd.read_csv(edges_path, sep=r"\s+", header=None).to_numpy()
    u = edges[:, 0].astype(np.int32) - 1
    v = edges[:, 1].astype(np.int32) - 1
    n = int(max(u.max(), v.max())) + 1
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    A = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    load_s = time.perf_counter() - t0
    deg = np.asarray(A.sum(axis=1)).ravel()
    t1 = time.perf_counter()
    M_sp = compute_ppmi_sparse(A, window_size=2, dtype=np.float32)
    ppmi_sparse_s = time.perf_counter() - t1
    csr_ram_mb = (M_sp.data.nbytes + M_sp.indices.nbytes + M_sp.indptr.nbytes) / (1024.0 ** 2)
    row = {
        "Dataset": "birthdeath_100k_t01",
        "N": n,
        "E_undir": int(A.nnz // 2),
        "avg_deg": float(deg.mean()),
        "load_s": load_s,
        "ppmi_sparse_s": ppmi_sparse_s,
        "nnz": int(M_sp.nnz),
        "density_pct": 100.0 * float(M_sp.nnz) / float(n * n),
        "csr_ram_mb": csr_ram_mb,
        "dense_f32_gib": float(n * n * 4) / (1024.0 ** 3),
        "dense_f64_gib": float(n * n * 8) / (1024.0 ** 3),
        "peak_ram_mb": peak_ram_mb(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(OUT / "birthdeath_100k_t01_profile.csv", index=False)
    print(f"[BD100K] N={n} E={row['E_undir']} deg={row['avg_deg']:.2f} load={load_s:.2f}s ppmi_sp={ppmi_sparse_s:.2f}s nnz={row['nnz']} csr={csr_ram_mb:.1f}MB", flush=True)


def run_baseline():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    bd_graphs, bd_truth = load_birthdeath()
    cases = [
        ("SYN-FIX-512", *generate_syn_fix(0, n=512, T=2, edges="keep"), 50),
        ("SYN-FIX-1024", *generate_syn_fix(0, n=1024, T=2, edges="keep"), 50),
        ("SYN-FIX-2048", *generate_syn_fix(0, n=2048, T=2, edges="keep"), 50),
        ("SYN-FIX-4096", *generate_syn_fix(0, n=4096, T=2, edges="keep"), 10),
        ("Birth-Death-2394", bd_graphs[:2], bd_truth[:2], 50),
    ]
    for name, graphs, truth, n_iter in cases:
        n = len(graphs[0])
        ks = [len(np.unique(y[y >= 0])) for y in truth]
        t_sp0 = time.perf_counter()
        _ = compute_ppmi_sparse(graphs[0], dtype=np.float32)
        sp_s0 = time.perf_counter() - t_sp0
        t_sp1 = time.perf_counter()
        _ = compute_ppmi_sparse(graphs[1], dtype=np.float32)
        sp_s1 = time.perf_counter() - t_sp1
        sp_times = [sp_s0, sp_s1]
        configs = [
            ("DyG-MF (s=1)", lambda: DyGMF(r=32, beta=20.0, alpha=0.1, br="subset_c", n_subsets=1, n_iter=n_iter, dtype=np.float64, seed=0), 1),
            ("DyG-MF (s=10)", lambda: DyGMF(r=32, beta=20.0, alpha=0.1, br="subset_c", n_subsets=10, n_iter=n_iter, dtype=np.float64, seed=0), 10),
            ("w/o TSMF", lambda: DyGMF(r=32, beta=20.0, alpha=0.1, variant="no_tsmf", n_iter=n_iter, dtype=np.float64, seed=0), 1),
            ("StandardMF", lambda: StandardMF(max_iter=30, seed=0), 1),
        ]
        for label, builder, s_val in configs:
            if name == "Birth-Death-2394" and label == "DyG-MF (s=1)":
                continue
            model = builder()
            out = model.fit_predict(graphs, ks)
            for t in range(len(graphs)):
                nmi_val = evaluate_clustering(truth[t], out["labels"][t])["NMI"]
                if label == "StandardMF":
                    ppmi_s = out["ppmi_times"][t]
                    lm_s = seu_s = lm_fac = sub_prep = sub_iter = 0.0
                    fac_s = out["factorize_times"][t]
                    ro_s = out["readout_times"][t]
                else:
                    ppmi_s = out["ppmi_times"][t]
                    lm_s = out["landmark_times"][t]
                    seu_s = out["seu_times"][t]
                    fac_s = out["factorize_times"][t]
                    ro_s = out["readout_times"][t]
                    lp = out["factorize_profiles"][t]
                    lm_fac = lp.get("landmark_mf_s", 0.0)
                    sub_prep = lp.get("subset_prep_s", 0.0)
                    sub_iter = lp.get("subset_iter_s", 0.0)
                total_s = out["times"][t]
                accounted = 100.0 * (ppmi_s + lm_s + seu_s + fac_s + ro_s) / max(total_s, 1e-12)
                rows.append({
                    "Dataset": name,
                    "N": n,
                    "Method": label,
                    "n_subsets": s_val,
                    "r": ks[t] if label == "StandardMF" else 32,
                    "n_iter": 30 if label == "StandardMF" else n_iter,
                    "threads": 4,
                    "snapshot": t,
                    "ppmi_s": ppmi_s,
                    "ppmi_sparse_s": sp_times[t],
                    "landmarks_s": lm_s,
                    "seu_s": seu_s,
                    "landmark_mf_s": lm_fac,
                    "subset_prep_s": sub_prep,
                    "subset_iter_s": sub_iter,
                    "factorize_s": fac_s,
                    "readout_s": ro_s,
                    "total_step_s": total_s,
                    "accounted_pct": accounted,
                    "NMI": nmi_val,
                    "peak_ram_mb": peak_ram_mb(),
                })
            print(f"[BASE] {name} {label} t1: tot={rows[-1]['total_step_s']:.3f}s fac={rows[-1]['factorize_s']:.3f}s acc={rows[-1]['accounted_pct']:.1f}%", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "baseline_profile.csv", index=False)
    min_acc = min(r["accounted_pct"] for r in rows)
    print(f"[BASE] min_accounted_pct={min_acc:.2f}%", flush=True)
    _profile_birthdeath_100k_t01()


def run_probe():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, r in ((1024, 32), (2048, 64), (4096, 64)):
        graphs, truth = generate_syn_fix(0, n=n, T=2, edges="keep")
        sp_graphs = [csr_matrix(A, dtype=np.float32) for A in graphs]
        ks = [4, 4]
        M_ref = [compute_ppmi(A).astype(np.float32) for A in graphs]
        n_it_main = 50
        n_it_paper4k = 10 if n == 4096 else 50
        n_it_eig = 20 if n == 1024 else (10 if n == 2048 else 5)

        jobs = [
            ("DyG-MF (paper, u=0.50, s=10)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=n_it_paper4k, inner_steps=5, tsmf_mode="paper", solver="pgd", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.50, 10, n_it_paper4k, 5, 1),
            ("w/o TSMF (svd, pgd in=1)", "dygmf", dict(r=r, beta=20.0, variant="no_tsmf", n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, n_it_main, 1, 4),
            ("w/o TSMF (svd, mu)", "dygmf", dict(r=r, beta=20.0, variant="no_tsmf", n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, n_it_main, 1, 4),
            ("w/o TSMF (exact_eig, mu)", "dygmf", dict(r=r, beta=20.0, variant="no_tsmf", n_iter=n_it_eig, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="exact_eig", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, n_it_eig, 1, 4),
            ("FastTSMF (exact_eig, u=0.50, s=10, mu)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=n_it_eig, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="exact_eig", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.50, 10, n_it_eig, 1, 1),
            ("FastTSMF (rank_r, u=0.50, s=10, 1thr, pgd in=1)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.50, 10, n_it_main, 1, 1),
            ("FastTSMF (rank_r, u=0.50, s=10, 4thr, pgd in=1)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.50, 10, n_it_main, 1, 4),
            ("FastTSMF (rank_r, u=0.50, s=10, 1thr, mu)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.50, 10, n_it_main, 1, 1),
            ("FastTSMF (rank_r, u=0.50, s=10, 4thr, mu)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.50, n_subsets=10, n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.50, 10, n_it_main, 1, 4),
            ("FastTSMF (rank_r, u=0.05, s=10, 1thr, pgd in=1)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.05, n_subsets=10, n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.05, 10, n_it_main, 1, 1),
            ("FastTSMF (rank_r, u=0.05, s=10, 4thr, pgd in=1)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.05, n_subsets=10, n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="pgd", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.05, 10, n_it_main, 1, 4),
            ("FastTSMF (rank_r, u=0.05, s=10, 1thr, mu)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.05, n_subsets=10, n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.05, 10, n_it_main, 1, 1),
            ("FastTSMF (rank_r, u=0.05, s=10, 4thr, mu)", "dygmf", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.05, n_subsets=10, n_iter=n_it_main, inner_steps=1, tsmf_mode="rank_r", solver="mu", br_solver="svd", n_jobs_subsets=4, dtype=np.float32, seed=0), 0.05, 10, n_it_main, 1, 4),
            ("StandardMF (rank=k, dense)", "smf", dict(max_iter=30, seed=0, rank=None, sparse=False, dtype=np.float32), 1.0, 1, 30, 1, 4),
            ("StandardMF (rank=k, sparse)", "smf", dict(max_iter=30, seed=0, rank=None, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4),
            ("StandardMF (rank=r, dense)", "smf", dict(max_iter=30, seed=0, rank=r, sparse=False, dtype=np.float32), 1.0, 1, 30, 1, 4),
            ("StandardMF (rank=r, sparse)", "smf", dict(max_iter=30, seed=0, rank=r, sparse=True, dtype=np.float32), 1.0, 1, 30, 1, 4),
            ("BlockSparseTSMF (u=0.05, s=10, 1thr, mu)", "block", dict(r=r, beta=20.0, br="subset_c", landmark_frac=0.05, n_subsets=10, n_iter=n_it_main, inner_steps=1, solver="mu", n_jobs_subsets=1, dtype=np.float32, seed=0), 0.05, 10, n_it_main, 1, 1),
            ("BlockSparseTSMF (no_tsmf, mu)", "block", dict(r=r, beta=20.0, variant="no_tsmf", n_iter=n_it_main, inner_steps=1, solver="mu", n_jobs_subsets=1, dtype=np.float32, seed=0), 1.0, 1, n_it_main, 1, 4),
        ]
        for label, kind, kw, u_val, s_val, n_it, inner, threads in jobs:
            if kind == "dygmf":
                out = DyGMF(**kw).fit_predict(graphs, ks)
                solver, mode, br_sol = kw["solver"], kw["tsmf_mode"], kw["br_solver"]
            elif kind == "block":
                out = BlockSparseTSMF(**kw).fit_predict(sp_graphs, ks)
                solver, mode, br_sol = kw["solver"], "block_sparse", "svd"
            else:
                in_g = sp_graphs if kw["sparse"] else graphs
                out = StandardMF(**kw).fit_predict(in_g, ks)
                solver, mode, br_sol = "mu", "standard_mf", "none"
            for t in range(2):
                nmi_val = evaluate_clustering(truth[t], out["labels"][t])["NMI"]
                recon = _rel_recon(M_ref[t], out["C"][t], out["H"][t]) if kind != "smf" else float("nan")
                rows.append({
                    "N": n,
                    "Method": label,
                    "solver": solver,
                    "tsmf_mode": mode,
                    "br_solver": br_sol,
                    "u": u_val,
                    "s": s_val,
                    "r": r if kind != "smf" or kw["rank"] is not None else ks[t],
                    "n_iter": n_it,
                    "inner_steps": inner,
                    "threads": threads,
                    "snapshot": t,
                    "ppmi_s": out["ppmi_times"][t],
                    "landmark_s": out["landmark_times"][t] if kind != "smf" else 0.0,
                    "seu_s": out["seu_times"][t] if kind != "smf" else 0.0,
                    "factorize_s": out["factorize_times"][t],
                    "readout_s": out["readout_times"][t],
                    "total_step_s": out["times"][t],
                    "peak_ram_mb": peak_ram_mb(),
                    "NMI": nmi_val,
                    "rel_recon_err": recon,
                })
            print(f"[PROBE] N={n} {label:48s} | t1 fac={rows[-1]['factorize_s']:.3f}s tot={rows[-1]['total_step_s']:.3f}s NMI={rows[-1]['NMI']*100:.1f}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "local_probe.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "probe", "all"), default="all")
    mode = parser.parse_args().mode
    if mode in ("baseline", "all"):
        run_baseline()
    if mode in ("probe", "all"):
        run_probe()


if __name__ == "__main__":
    main()
