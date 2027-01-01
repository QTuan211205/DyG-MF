import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans

from reproduction import dygmf, landmarks
from reproduction.dataset import generate_syn_fix, generate_syn_var
from reproduction.dygmf import DyGMF
from reproduction.metrics import compute_modularity, evaluate_clustering
from reproduction.models import StandardMF, compute_ppmi
from reproduction.real_dataset import choose_r
from reproduction.runlog import data_hash

SYN_METHODS = {
    "DyG-MF": {},
    "DyG-MF (mu=20%)": {"dynamic_frac": 0.20},
    "w/o TSMF": {"variant": "no_tsmf"},
    "w/o BR": {"variant": "no_br"},
    "w/o SEU": {"variant": "no_seu"},
    "MF thuong": None,
}
DUBLIN_METHODS = {
    "DyG-MF": {},
    "w/o TSMF": {"variant": "no_tsmf"},
    "w/o BR": {"variant": "no_br"},
    "w/o SEU": {"variant": "no_seu"},
    "MF thuong": None,
}
SLUGS = {
    "DyG-MF": "full",
    "DyG-MF (mu=20%)": "full_mu20",
    "w/o TSMF": "no_tsmf",
    "w/o BR": "no_br",
    "w/o SEU": "no_seu",
    "MF thuong": "standard_mf",
    "DYNMOGA": "dynmoga",
}
PHASE2_SYN = {
    "DyG-MF (mu=16%)": ("full_mu16", {"dynamic_frac": 0.16}),
    "DyG-MF (mu=20%)": ("full_mu20", {"dynamic_frac": 0.20}),
    "w/o TSMF": ("no_tsmf", {"variant": "no_tsmf"}),
    "w/o BR": ("no_br", {"variant": "no_br"}),
    "w/o SEU": ("no_seu", {"variant": "no_seu"}),
    "MF thuong": ("standard_mf", None),
    "DyG-MF (mu=25%)": ("full_mu25", {"dynamic_frac": 0.25}),
    "DyG-MF (mu=30%)": ("full_mu30", {"dynamic_frac": 0.30}),
    "DyG-MF (mu=40%)": ("full_mu40", {"dynamic_frac": 0.40}),
    "DyG-MF (mu=50%)": ("full_mu50", {"dynamic_frac": 0.50}),
}
PHASE2_START = {"r": 32, "beta": 20.0, "alpha": 0.1, "dynamic_frac": 0.16, "br": "subset_c", "lam": 0.2}
TUNE_SEEDS = (100, 101, 102)
TIE = 0.005
BR_GRID = [(b, "subset_c") for b in (0.0, 0.1, 1.0, 5.0, 20.0, 100.0)] + [(20.0, "subset"), (20.0, "full")]
TUNE_STEPS = [
    ("S1", ("r",), [(8,), (16,), (32,)], "full"),
    ("S2", ("beta", "br"), BR_GRID, "full"),
    ("S3", ("lam",), [(0.0,), (0.2,), (0.5,), (0.8,)], "full"),
    ("S4", ("dynamic_frac",), [(0.16,), (0.20,)], "full"),
    ("S5", ("alpha",), [(0.0,), (0.01,), (0.1,), (1.0,), (10.0,)], "no_seu"),
]
DUBLIN_BASE = dict(beta=20.0, alpha=0.1, dynamic_frac=0.16, n_subsets=10, br="subset_c", dtype=np.float32)


class SparseKMeans(KMeans):
    def fit(self, X, *args, **kwargs):
        return super().fit(csr_matrix(X), *args, **kwargs)

    def transform(self, X):
        return super().transform(csr_matrix(X))


def ppmi_on_active(A, window=2, dtype=np.float32):
    active = np.where(A.any(axis=1))[0]
    M = np.zeros(A.shape, dtype)
    if len(active):
        M[np.ix_(active, active)] = compute_ppmi(A[np.ix_(active, active)].astype(np.float64), window)
    return M


class SharedPreparation:
    def __init__(self):
        self.ppmi, self.marks, self.seconds = {}, {}, {}
        self.computed = 0.0

    def _once(self, store, key, function):
        if key not in store:
            start = time.perf_counter()
            store[key] = function()
            self.seconds[key] = time.perf_counter() - start
            self.computed += self.seconds[key]
        return store[key]

    @contextmanager
    def patched(self, graphs, seed):
        original = dygmf.compute_ppmi, dygmf.select_landmarks, landmarks.KMeans
        select, calls = original[1], {"ppmi": 0, "marks": 0}

        def shared_ppmi(A, window=2, *args):
            t, calls["ppmi"] = calls["ppmi"], calls["ppmi"] + 1
            return self._once(self.ppmi, ("ppmi", t), lambda: ppmi_on_active(graphs[t], window, np.float32))

        def shared_marks(M, M_prev, k, count, lam, model_seed, active):
            t, calls["marks"] = calls["marks"], calls["marks"] + 1
            half = round(0.5 * len(active))
            marks, part = self._once(
                self.marks,
                ("marks", seed, lam, t),
                lambda: select(M, M_prev, k, half, lam, model_seed, active),
            )
            if count == half:
                return marks, part
            if count == len(active):
                return active, part
            raise ValueError(f"so landmark khong ho tro: {count}")

        dygmf.compute_ppmi, dygmf.select_landmarks, landmarks.KMeans = shared_ppmi, shared_marks, SparseKMeans
        try:
            yield self
        finally:
            dygmf.compute_ppmi, dygmf.select_landmarks, landmarks.KMeans = original

    def cost(self, seed, lam, t):
        return self.seconds[("ppmi", t)] + self.seconds[("marks", seed, lam, t)]


def load_syn_exported(syn_dir, prefix, seed, dtype=np.float64):
    syn_dir = Path(syn_dir)
    edges = pd.read_csv(syn_dir / f"{prefix}_s{seed}_edges.csv")
    truth_df = pd.read_csv(syn_dir / f"{prefix}_s{seed}_truth.csv").sort_values("node")
    n = len(truth_df)
    t_cols = [c for c in truth_df.columns if c.startswith("t")]
    graphs, truth = [], []
    for t, col in enumerate(t_cols):
        e = edges[edges["t"] == t]
        A = np.zeros((n, n), dtype=dtype)
        if len(e):
            u, v = e["u"].to_numpy(), e["v"].to_numpy()
            A[u, v] = A[v, u] = 1.0
        np.fill_diagonal(A, 0.0)
        graphs.append(A)
        truth.append(truth_df[col].to_numpy(dtype=int))
    return graphs, truth


def load_dublin_weighted(data_dir, labels_csv=None):
    data_dir = Path(data_dir)
    nodes_df = pd.read_csv(data_dir / "nodes.csv")
    snap_df = pd.read_csv(data_dir / "snap_edges.csv")
    n = len(nodes_df)
    T = int(snap_df["t"].max()) + 1
    static_labels = None
    if labels_csv is not None:
        ldf = pd.read_csv(labels_csv).sort_values("node")
        static_labels = ldf["label"].to_numpy(dtype=int)
    graphs, truth = [], []
    for t in range(T):
        e = snap_df[snap_df["t"] == t]
        A = np.zeros((n, n), dtype=np.float32)
        if len(e):
            u = e["u"].to_numpy()
            v = e["v"].to_numpy()
            w = e["w"].to_numpy(dtype=np.float32)
            A[u, v] = w
            A[v, u] = w
        np.fill_diagonal(A, 0.0)
        graphs.append(A)
        if static_labels is not None:
            truth.append(np.where(A.any(axis=1), static_labels, -1))
    return graphs, truth


def _write_pred_csv(path, pred_list):
    n = len(pred_list[0])
    df = pd.DataFrame({"node": np.arange(n, dtype=int)})
    for t, lbl in enumerate(pred_list):
        df[f"t{t}"] = np.asarray(lbl, dtype=int)
    df.to_csv(path, index=False)


def _read_pred_csv(path):
    df = pd.read_csv(path).sort_values("node")
    t_cols = [c for c in df.columns if c.startswith("t")]
    return [df[c].to_numpy(dtype=int) for c in t_cols]


def _score_snapshot(A, y, labels, seconds=np.nan):
    metrics = evaluate_clustering(y, labels)
    return {
        **metrics,
        "Modularity": compute_modularity(A.astype(np.float64), labels),
        "Time_s": float(seconds) if seconds is not None else np.nan,
    }


def _weighted_modularity_sparse(A_sp, labels):
    two_m = float(A_sp.sum())
    if two_m == 0.0:
        return 0.0
    deg = np.asarray(A_sp.sum(axis=1)).ravel()
    total = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        e_in = float(A_sp[idx][:, idx].sum())
        d_in = float(deg[idx].sum())
        total += e_in / two_m - (d_in / two_m) ** 2
    return float(total)


def diagnose_dublin(data_dir, labels_csv, out_path, landmark_frac=0.5):
    data_dir = Path(data_dir)
    graphs, truth = load_dublin_weighted(data_dir, labels_csv)
    agg_df = pd.read_csv(data_dir / "agg_edges.csv")
    n = len(graphs[0])
    au, av, aw = agg_df["u"].to_numpy(), agg_df["v"].to_numpy(), agg_df["w"].to_numpy(dtype=np.float64)
    A_agg = csr_matrix((np.concatenate([aw, aw]), (np.concatenate([au, av]), np.concatenate([av, au]))), shape=(n, n))
    static_labels = pd.read_csv(labels_csv).sort_values("node")["label"].to_numpy(dtype=int)

    ks = [int(len(np.unique(y[y >= 0]))) for y in truth]
    active_masks = [A.any(axis=1) for A in graphs]
    active_counts = [int(m.sum()) for m in active_masks]
    landmarks_counts = [round(landmark_frac * a) for a in active_counts]
    new_share = [float((a & ~p).sum() / max(a.sum(), 1)) for p, a in zip(active_masks, active_masks[1:])]
    r_val = int(choose_r(ks))
    min_lm = int(min(landmarks_counts))
    r_ok = bool(r_val < min_lm)

    q_agg = _weighted_modularity_sparse(A_agg, static_labels)
    q_snaps = []
    cc_nmi = []
    for A, y in zip(graphs, truth):
        active = np.where(y >= 0)[0]
        A_act = csr_matrix(A[np.ix_(active, active)], dtype=np.float64)
        q_snaps.append(_weighted_modularity_sparse(A_act, y[active]))
        cc_part = connected_components(A_act, directed=False)[1]
        cc_nmi.append(float(evaluate_clustering(y[active], cc_part)["NMI"]))

    info = {
        "N": int(n),
        "T": int(len(graphs)),
        "K_total": int(len(np.unique(static_labels))),
        "k_per_snapshot": ks,
        "max_k": int(max(ks)),
        "r_choose_r": r_val,
        "active": active_counts,
        "min_landmarks": min_lm,
        "r_below_landmarks": r_ok,
        "new_share": new_share,
        "Q_gold_agg": q_agg,
        "Q_gold_snaps": q_snaps,
        "Q_gold_mean": float(np.mean(q_snaps)),
        "cc_nmi_snaps": cc_nmi,
        "cc_nmi_mean": float(np.mean(cc_nmi)),
        "gate_status": "PASS" if r_ok else "STOP_R_NOT_BELOW_LANDMARKS",
        "data_hash": data_hash([(graphs, truth)]),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(info, indent=2))
    return info


def pick_value(means, default, smallest=False, margin=TIE):
    best = max(means.values())
    band = [v for v, score in means.items() if score >= best - margin - 1e-12]
    if default in band:
        return default
    return min(band) if smallest else max(band, key=means.get)


def _tune_graphs(seeds):
    sets = {}
    for seed in seeds:
        sets["SYN-FIX", seed] = generate_syn_fix(seed, level="newman", n=128, T=10, edges="regen")
        sets["SYN-VAR", seed] = generate_syn_var(seed, n=256, level="newman", edges="regen")
    return sets


def tune_syn(out_dir, seeds=TUNE_SEEDS, steps=TUNE_STEPS, reference_r=64):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sets, config, rows = _tune_graphs(seeds), dict(PHASE2_START), []

    def measure(step, change, variant, datasets, selectable=True):
        params, scores = {**config, **change}, []
        for (name, seed), (graphs, truth) in sets.items():
            if name not in datasets:
                continue
            start = time.perf_counter()
            labels = DyGMF(**params, n_subsets=1, dtype=np.float64, seed=seed, variant=variant).fit_predict(
                graphs, [len(np.unique(y)) for y in truth])["labels"]
            seconds = time.perf_counter() - start
            metrics = pd.DataFrame([evaluate_clustering(y, p) for y, p in zip(truth, labels)]).mean()
            scores.append(metrics["NMI"])
            rows.append({"Step": step, "Dataset": name, "Seed": seed, "Variant": variant, "Selectable": selectable, **params,
                         "NMI": metrics["NMI"], "NF1": metrics["NF1"], "ARI": metrics["ARI"], "Time_s": seconds})
        pd.DataFrame(rows).to_csv(out_dir / "syn_tuning.csv", index=False)
        print(f"{step} {variant} {change} {'+'.join(datasets)}: NMI {100 * np.mean(scores):.2f}", flush=True)
        return float(np.mean(scores))

    for step, names, grid, variant in steps:
        means = {value: measure(step, dict(zip(names, value)), variant, ("SYN-FIX", "SYN-VAR")) for value in grid}
        if step == "S1" and reference_r:
            measure(step, {"r": reference_r}, variant, ("SYN-VAR",), selectable=False)
        chosen = pick_value(means, tuple(config[n] for n in names), smallest=step == "S1")
        config.update(zip(names, chosen))
        print(f"[KHOA] {step}: {dict(zip(names, chosen))}", flush=True)
    (out_dir / "config_syn_regen.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    return config


def run_syn(data_dir, out_dir, seeds=(0, 1, 2, 3, 4), methods=None, config_path=None, table=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = Path(config_path) if config_path else ROOT / "results" / "config.json"
    locked = json.loads(cfg_file.read_text(encoding="utf-8"))
    table = table or {m: (SLUGS[m], spec) for m, spec in SYN_METHODS.items()}
    chosen = [m for m in table if not methods or m in methods]
    rows = []
    for prefix, dname in (("syn_fix", "SYN-FIX"), ("syn_var", "SYN-VAR")):
        for method in chosen:
            slug, spec = table[method]
            for seed in seeds:
                graphs, truth = load_syn_exported(data_dir, prefix, seed, dtype=np.float64)
                ks = [int(len(np.unique(y[y >= 0]))) for y in truth]
                start = time.perf_counter()
                if spec is None:
                    result = StandardMF(seed=seed).fit_predict(graphs, ks)
                else:
                    params = {**locked, "n_subsets": 1, "dtype": np.float64, "seed": seed, **spec}
                    result = DyGMF(**params).fit_predict(graphs, ks)
                elapsed = time.perf_counter() - start
                pred_list = result["labels"]
                _write_pred_csv(out_dir / f"pred_{prefix}_{slug}_s{seed}.csv", pred_list)
                for t, (A, y, pred, sec) in enumerate(zip(graphs, truth, pred_list, result["times"])):
                    sc = _score_snapshot(A, y, pred, sec)
                    rows.append({
                        "Dataset": dname,
                        "Method": method,
                        "Seed": int(seed),
                        "Snapshot": int(t),
                        "r": locked["r"] if spec is not None else np.nan,
                        **sc,
                    })
                mean_nmi = np.mean([r["NMI"] for r in rows[-len(graphs):]]) * 100
                print(f"{dname} {method} s{seed}: NMI {mean_nmi:.2f} | {elapsed:.2f}s", flush=True)
                pd.DataFrame(rows).to_csv(out_dir / "syn_scores.csv", index=False)
    return pd.DataFrame(rows)


def run_dublin(data_dir, labels_csv, out_dir, methods, seeds, r_override=None, overrides=None, tag=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    graphs, truth = load_dublin_weighted(data_dir, labels_csv)
    ks = [int(len(np.unique(y[y >= 0]))) for y in truth]
    r_val = int(r_override) if r_override is not None else int(choose_r(ks))
    params = {**DUBLIN_BASE, "r": r_val, **(overrides or {})}
    suffix = f"_{tag}" if tag else ""
    shared = SharedPreparation()
    rows = []
    for seed in seeds:
        for method in methods:
            spec = DUBLIN_METHODS[method]
            slug = SLUGS[method] + suffix
            settings = {}
            start, state, prepared = time.perf_counter(), [0], []
            original = dygmf.read_clusters

            def logged(C, k, *args):
                labels, t = original(C, k, *args), state[0]
                prepared.append(shared.computed)
                y_t = truth[t]
                nmi = evaluate_clustering(y_t[y_t >= 0], labels)["NMI"]
                print(f"Dublin11K {method}{suffix} s{seed} t{t + 1}: NMI {100 * nmi:.2f} | {time.perf_counter() - start:.1f}s", flush=True)
                state[0] += 1
                return labels

            before = shared.computed
            if spec is None:
                result = StandardMF(seed=seed, dtype=np.float32).fit_predict(graphs, ks)
                step_times = result["times"]
            else:
                model = DyGMF(**{**params, "seed": seed, **spec})
                if tag:
                    settings = {"Tag": tag, "beta": model.beta, "br": model.br, "lam": model.lam, "mu": model.dynamic_frac, "alpha": model.alpha}
                dygmf.read_clusters = logged
                try:
                    with shared.patched(graphs, seed):
                        result = model.fit_predict(graphs, ks)
                finally:
                    dygmf.read_clusters = original
                spent = np.diff([before, *prepared])
                step_times = [tot - extra + shared.cost(seed, model.lam, t) for t, (tot, extra) in enumerate(zip(result["times"], spent))]

            pred_list = result["labels"]
            _write_pred_csv(out_dir / f"pred_dublin_{slug}_s{seed}.csv", pred_list)
            for t, (A, y, pred, sec) in enumerate(zip(graphs, truth, pred_list, step_times)):
                sc = _score_snapshot(A, y, pred, sec)
                rows.append({
                    "Dataset": "Dublin 11K",
                    "Method": method,
                    "Seed": int(seed),
                    "Snapshot": int(t),
                    "r": r_val if spec is not None else np.nan,
                    **settings,
                    **sc,
                })
            pd.DataFrame(rows).to_csv(out_dir / f"dublin_{slug}_s{seed}_scores.csv", index=False)
            pd.DataFrame(rows).to_csv(out_dir / f"dublin_scores{suffix}.csv", index=False)
    return pd.DataFrame(rows)


def _pair_wins(df, dname, m_a, m_b, delta=0.5):
    sub = df[df["Dataset"] == dname].groupby(["Method", "Seed"])["NMI"].mean() * 100
    seeds = sorted(set(sub.loc[m_a].index) & set(sub.loc[m_b].index))
    diffs = [float(sub.loc[(m_a, s)] - sub.loc[(m_b, s)]) for s in seeds]
    wins = sum(d >= delta for d in diffs)
    abs_lt = all(abs(d) < delta for d in diffs)
    return seeds, diffs, wins, abs_lt


def score_all(syn_data, dublin_data, dublin_labels, python_dir, matlab_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    python_dir = Path(python_dir)
    matlab_dir = Path(matlab_dir) if matlab_dir else None
    rows = []

    syn_times = {}
    syn_scores_file = python_dir / "syn_scores.csv"
    if syn_scores_file.exists():
        sdf = pd.read_csv(syn_scores_file)
        for d, m, s, t, sec in sdf[["Dataset", "Method", "Seed", "Snapshot", "Time_s"]].itertuples(index=False):
            syn_times[(d, m, int(s), int(t))] = float(sec)
    if matlab_dir and (matlab_dir / "dynmoga_syn_times.csv").exists():
        mdf = pd.read_csv(matlab_dir / "dynmoga_syn_times.csv")
        for _, r in mdf.iterrows():
            if str(r["Status"]) == "OK":
                for t in range(10):
                    syn_times[(r["Dataset"], "DYNMOGA", int(r["Seed"]), t)] = float(r["Step_s"])

    for prefix, dname in (("syn_fix", "SYN-FIX"), ("syn_var", "SYN-VAR")):
        for seed in range(5):
            edge_f = Path(syn_data) / f"{prefix}_s{seed}_edges.csv"
            if not edge_f.exists():
                continue
            graphs, truth = load_syn_exported(syn_data, prefix, seed, dtype=np.float64)
            for method, slug in SLUGS.items():
                candidates = [python_dir / f"pred_{prefix}_{slug}_s{seed}.csv"]
                if method == "DYNMOGA" and matlab_dir:
                    candidates = [matlab_dir / f"pred_{prefix}_s{seed}.csv"]
                pred_file = next((p for p in candidates if p.exists()), None)
                if pred_file is None:
                    continue
                preds = _read_pred_csv(pred_file)
                for t, (A, y, pred) in enumerate(zip(graphs, truth, preds)):
                    sec = syn_times.get((dname, method, seed, t), np.nan)
                    rows.append({"Dataset": dname, "Method": method, "Seed": seed, "Snapshot": t, **_score_snapshot(A, y, pred, sec)})

    dub_times = {}
    for sf in python_dir.glob("dublin_*_scores.csv"):
        ddf = pd.read_csv(sf)
        for m, s, t, sec in ddf[["Method", "Seed", "Snapshot", "Time_s"]].itertuples(index=False):
            dub_times[(m, int(s), int(t))] = float(sec)
    if matlab_dir and (matlab_dir / "dublin_dynmoga_times.csv").exists():
        dtf = pd.read_csv(matlab_dir / "dublin_dynmoga_times.csv")
        if len(dtf) and str(dtf.iloc[0]["Status"]).startswith("OK"):
            for t in range(5):
                dub_times[("DYNMOGA", 0, t)] = float(dtf.iloc[0]["Step_s"])

    if dublin_data and dublin_labels and Path(dublin_labels).exists():
        d_graphs, d_truth = load_dublin_weighted(dublin_data, dublin_labels)
        for method, slug in SLUGS.items():
            if method == "DyG-MF (mu=20%)":
                continue
            if method == "DYNMOGA":
                p = matlab_dir / "dublin_dynmoga_pred.csv" if matlab_dir else None
                if p is not None and p.exists():
                    preds = _read_pred_csv(p)
                    for t, (A, y, pred) in enumerate(zip(d_graphs, d_truth, preds)):
                        rows.append({"Dataset": "Dublin 11K", "Method": method, "Seed": 0, "Snapshot": t,
                                     **_score_snapshot(A, y, pred, dub_times.get((method, 0, t), np.nan))})
            else:
                for p in sorted(python_dir.glob(f"pred_dublin_{slug}_s*.csv")):
                    seed = int(p.stem.rsplit("_s", 1)[1])
                    preds = _read_pred_csv(p)
                    for t, (A, y, pred) in enumerate(zip(d_graphs, d_truth, preds)):
                        rows.append({"Dataset": "Dublin 11K", "Method": method, "Seed": seed, "Snapshot": t,
                                     **_score_snapshot(A, y, pred, dub_times.get((method, seed, t), np.nan))})
        for t, (A, y) in enumerate(zip(d_graphs, d_truth)):
            active = np.where(y >= 0)[0]
            A_act = csr_matrix(A[np.ix_(active, active)], dtype=np.float64)
            cc_lbl = np.full(len(y), -1)
            cc_lbl[active] = connected_components(A_act, directed=False)[1]
            rows.append({"Dataset": "Dublin 11K", "Method": "Thanh phan lien thong", "Seed": 0, "Snapshot": t,
                         **_score_snapshot(A, y, cc_lbl, np.nan)})

    scores_df = pd.DataFrame(rows)
    scores_df.to_csv(out_dir / "all_scores.csv", index=False)

    verdicts = []
    if len(scores_df):
        if {"SYN-FIX", "SYN-VAR"} <= set(scores_df["Dataset"]):
            m_present = set(scores_df[scores_df["Dataset"] == "SYN-FIX"]["Method"])
            if {"w/o SEU", "DyG-MF"} <= m_present:
                f_s, f_d, f_w, _ = _pair_wins(scores_df, "SYN-FIX", "w/o SEU", "DyG-MF", 0.5)
                v_s, v_d, v_w, _ = _pair_wins(scores_df, "SYN-VAR", "w/o SEU", "DyG-MF", 0.5)
                ok = f_w >= 4 and v_w >= 4 and len(f_s) >= 5 and len(v_s) >= 5
                verdicts.append(("H-R1", "PASS" if ok else "FAIL",
                                 f"SYN-FIX w/o SEU>DyG-MF {f_w}/{len(f_s)} mean={np.mean(f_d):+.2f}; "
                                 f"SYN-VAR {v_w}/{len(v_s)} mean={np.mean(v_d):+.2f}"))
            if {"DyG-MF", "w/o BR"} <= m_present:
                f_s, f_d, f_w, f_lt = _pair_wins(scores_df, "SYN-FIX", "DyG-MF", "w/o BR", 0.5)
                v_s, v_d, v_w, v_lt = _pair_wins(scores_df, "SYN-VAR", "DyG-MF", "w/o BR", 0.5)
                ok = (f_lt or f_w < 4) and (v_lt or v_w < 4)
                verdicts.append(("H-R2", "PASS" if ok else "FAIL",
                                 f"SYN-FIX DyG-MF-w/o BR mean={np.mean(f_d):+.2f} wins={f_w}/{len(f_s)}; "
                                 f"SYN-VAR mean={np.mean(v_d):+.2f} wins={v_w}/{len(v_s)}"))
            for base in ("MF thuong", "DYNMOGA"):
                if base in m_present and "DyG-MF" in m_present:
                    parts = []
                    for ds in ("SYN-FIX", "SYN-VAR"):
                        s_l, d_l, w_l, _ = _pair_wins(scores_df, ds, "DyG-MF", base, 0.5)
                        parts.append(f"{ds} DyG-MF-{base} mean={np.mean(d_l):+.2f} wins={w_l}/{len(s_l)}")
                    verdicts.append((f"H-R3_{SLUGS[base]}", "REPORTED", "; ".join(parts)))

        if "Dublin 11K" in set(scores_df["Dataset"]):
            dub_sub = scores_df[scores_df["Dataset"] == "Dublin 11K"]
            if "Thanh phan lien thong" in set(dub_sub["Method"]):
                cc_mean = float(dub_sub[dub_sub["Method"] == "Thanh phan lien thong"]["NMI"].mean() * 100)
                verdicts.append(("H-R4_CC", "PASS" if cc_mean < 85.0 else "FAIL", f"NMI(CC, DYNMOGA)={cc_mean:.2f}"))

    if matlab_dir and (matlab_dir / "esp_probe_labels.csv").exists():
        ep = pd.read_csv(matlab_dir / "esp_probe_labels.csv")
        ep_rows = []
        for (sd, mode), grp in ep.groupby(["Seed", "Mode"]):
            m = evaluate_clustering(grp["Truth"].to_numpy(), grp["Pred"].to_numpy())
            ep_rows.append({"Seed": int(sd), "Mode": mode, **m})
        ep_df = pd.DataFrame(ep_rows)
        ep_df.to_csv(out_dir / "esp_probe_scores.csv", index=False)
        if {"init_p_true", "init_p_rand"} <= set(ep_df["Mode"]):
            t_map = ep_df[ep_df["Mode"] == "init_p_true"].set_index("Seed")["NMI"] * 100
            r_map = ep_df[ep_df["Mode"] == "init_p_rand"].set_index("Seed")["NMI"] * 100
            common = sorted(set(t_map.index) & set(r_map.index))
            diffs = [float(t_map[s] - r_map[s]) for s in common]
            ok = len(common) >= 3 and all(d >= 5.0 for d in diffs)
            verdicts.append(("H-R5", "PASS" if ok else "FAIL", f"diffs={[round(d, 2) for d in diffs]}"))

    vdf = pd.DataFrame(verdicts, columns=["Hypothesis", "Status", "Detail"])
    vdf.to_csv(out_dir / "verdicts.csv", index=False)

    lines = ["# Tong hop reproduce p-code (SYN regen & Dublin 11K DYNMOGA)", ""]
    if len(scores_df):
        for ds in ("SYN-FIX", "SYN-VAR", "Dublin 11K"):
            sub = scores_df[scores_df["Dataset"] == ds]
            if not len(sub):
                continue
            by_seed = sub.groupby(["Method", "Seed"])[["NMI", "NF1", "ARI", "Modularity"]].mean()
            by_seed[["NMI", "NF1", "ARI"]] *= 100
            mean_t = by_seed.groupby("Method").mean().round(2)
            step = sub[sub["Snapshot"] > 0].groupby("Method")["Time_s"].mean().round(3)
            mean_t["Step_s"] = step
            lines += [f"## {ds}", "", mean_t.to_markdown(), ""]
    if len(vdf):
        lines += ["## Verdicts (H-R1..H-R5)", "", vdf.to_markdown(index=False), ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return scores_df, vdf


def best_dublin_tag(table, seed=0):
    runs = table[(table["Method"] == "DyG-MF") & (table["Seed"] == seed)]
    return runs.groupby("Tag")["NMI"].mean().idxmax()


def score_phase2(syn_dir, dublin_dir, phase1_scores, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(phase1_scores)
    verdicts, lines = [], ["# Giai doan 2: tune SYN regen va do nhay Dublin 11K", ""]
    metrics = ["NMI", "NF1", "ARI"]

    def summary(table, keys):
        by_seed = table.groupby([*keys, "Seed"])[[*metrics, "Modularity"]].mean()
        by_seed[metrics] *= 100
        mean = by_seed.groupby(level=list(range(len(keys)))).mean().round(2)
        mean["Step_s"] = table[table["Snapshot"] > 0].groupby(keys)["Time_s"].mean().round(3)
        return mean

    if syn_dir:
        syn = pd.read_csv(Path(syn_dir) / "syn_scores.csv")
        config = json.loads((Path(syn_dir) / "config_syn_regen.json").read_text(encoding="utf-8"))
        main_method = f"DyG-MF (mu={round(100 * config['dynamic_frac'])}%)"
        syn.to_csv(out_dir / "syn_scores.csv", index=False)
        lines += [f"Cau hinh SYN da khoa: `{json.dumps(config)}`", ""]
        ok, parts = True, []
        for name in ("SYN-FIX", "SYN-VAR"):
            lines += [f"## {name}", "", summary(syn[syn["Dataset"] == name], ["Method"]).to_markdown(), ""]
            seeds, diffs, wins, _ = _pair_wins(syn, name, "w/o SEU", main_method, 10.0)
            ok = ok and wins >= 4 and len(seeds) >= 5
            parts.append(f"{name} w/o SEU-{main_method} {wins}/{len(seeds)} mean={np.mean(diffs):+.2f}")
        verdicts.append(("H-P2-1", "PASS" if ok else "FAIL", "; ".join(parts)))

    if dublin_dir:
        runs = pd.concat([pd.read_csv(f) for f in sorted(Path(dublin_dir).glob("dublin_scores_*.csv"))], ignore_index=True)
        runs.to_csv(out_dir / "dublin_scores.csv", index=False)
        means = runs.groupby(["Method", "Tag", "Seed"])["NMI"].mean() * 100
        ref = old[old["Dataset"] == "Dublin 11K"].groupby(["Method", "Seed"])["NMI"].mean() * 100
        table = summary(runs, ["Method", "Tag", "Seed"])
        table["Delta_GD1"] = [round(float(means[key] - ref[key[0], key[2]]), 2) for key in table.index]
        lines += ["## Dublin 11K (Delta_GD1: so voi Giai doan 1 cung method, cung seed)", "", table.to_markdown(), ""]
        first = means.xs(0, level="Seed")
        full = first.loc["DyG-MF"]
        base, no_seu = ref["DyG-MF", 0], ref["w/o SEU", 0]
        lines += [f"Cau hinh DyG-MF tot nhat o seed 0: `{best_dublin_tag(runs)}`", ""]
        wide = [tag for tag in ("mu30", "mu40") if tag in full.index]
        if len(wide) == 2:
            top = full[wide].max()
            verdicts.append(("H-P2-2", "PASS" if top - base >= 3.0 and top < no_seu else "FAIL",
                             f"max(mu30, mu40)={top:.2f}, GD1={base:.2f}, w/o SEU={no_seu:.2f}"))
        others = full[[tag for tag in full.index if not tag.startswith("mu")]] - base
        if len(others) == 7:
            verdicts.append(("H-P2-3", "PASS" if (others.abs() < 1.5).all() else "FAIL",
                             "; ".join(f"{tag} {diff:+.2f}" for tag, diff in others.items())))

    vdf = pd.DataFrame(verdicts, columns=["Hypothesis", "Status", "Detail"])
    vdf.to_csv(out_dir / "verdicts.csv", index=False)
    lines += ["## Gia thuyet", "", vdf.to_markdown(index=False), ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return vdf


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--diagnose-dublin", action="store_true")
    mode.add_argument("--syn", action="store_true")
    mode.add_argument("--dublin", action="store_true")
    mode.add_argument("--score-all", action="store_true")
    mode.add_argument("--syn-tune", action="store_true")
    mode.add_argument("--score-phase2", action="store_true")
    parser.add_argument("--data")
    parser.add_argument("--labels")
    parser.add_argument("--syn-data")
    parser.add_argument("--dublin-data")
    parser.add_argument("--dublin-labels")
    parser.add_argument("--python-dir")
    parser.add_argument("--matlab-dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--r", type=int)
    parser.add_argument("--config")
    parser.add_argument("--beta", type=float)
    parser.add_argument("--br", choices=("subset", "subset_c", "full"))
    parser.add_argument("--lam", type=float)
    parser.add_argument("--dynamic-frac", type=float)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--tag")
    parser.add_argument("--phase1-scores", default=str(ROOT / "results" / "reproduce_pcode" / "all_scores.csv"))
    args = parser.parse_args()

    if args.diagnose_dublin:
        info = diagnose_dublin(args.data, args.labels, args.out)
        sys.exit(0 if info["r_below_landmarks"] else 2)
    if args.syn:
        run_syn(args.data, args.out, seeds=args.seeds or (0, 1, 2, 3, 4), methods=args.methods, config_path=args.config)
    elif args.dublin:
        chosen = args.methods or list(DUBLIN_METHODS)
        overrides = {name: getattr(args, name) for name in ("beta", "br", "lam", "dynamic_frac", "alpha") if getattr(args, name) is not None}
        if overrides and not args.tag:
            parser.error("can --tag khi doi tham so")
        run_dublin(args.data, args.labels, args.out, chosen, args.seeds or [0, 1, 2], r_override=args.r, overrides=overrides, tag=args.tag)
    elif args.syn_tune:
        tune_syn(args.out)
        run_syn(args.data, args.out, config_path=Path(args.out) / "config_syn_regen.json", table=PHASE2_SYN)
    elif args.score_phase2:
        score_phase2(args.syn_data, args.dublin_data, args.phase1_scores, args.out)
    elif args.score_all:
        score_all(args.syn_data, args.dublin_data, args.dublin_labels, args.python_dir, args.matlab_dir, args.out)


if __name__ == "__main__":
    main()
