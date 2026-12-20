"""
Du lieu trung gian cua tung buoc DyG-MF cho scripts/visualize_steps.py.

Chay DyGMF.fit_predict binh thuong, roi tinh lai PPMI, landmark va diem SEU bang chinh cac ham cua reproduction.
File nay chep logic cua fit_predict (prepare() va phan chon SEU): neu sua fit_predict, chay
tests/test_visualize_steps.py::test_recompute_matches_model.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import linear_sum_assignment

from reproduction import improve, run_experiments
from reproduction.dygmf import DyGMF, biclustering
from reproduction.landmarks import dynamic_scores, select_landmarks, top_dynamic
from reproduction.models import compute_ppmi

DATASETS = {"syn_fix": "SYN-FIX", "syn_var": "SYN-VAR", "birthdeath": run_experiments.BIRTH}
SCORE_VARIANTS = ("full", "prev_seu", "norm_seu")


def _method_params():
    merged = {}
    for table in (run_experiments.METHODS, improve.SYN_METHODS):
        for name, params in table.items():
            if params is None:  # "MF thuong" khong co cac buoc cua DyG-MF
                continue
            if name in merged and merged[name] != params:
                raise ValueError(f"phuong phap {name!r} co tham so khac nhau o hai bang")
            merged[name] = params
    return merged


METHOD_PARAMS = _method_params()


@dataclass
class Trace:
    dataset: str
    method: str
    graphs: list
    truth: list
    ks: list
    active: list
    model: DyGMF
    out: dict
    M: list
    landmarks: list
    partitions: list
    scores: list


def load_dataset(key, seed):
    return run_experiments.DATASETS[DATASETS[key]](seed)


def build_model(key, method, seed, config, **overrides):
    if method not in METHOD_PARAMS:
        raise KeyError(f"khong co phuong phap {method!r}; ten hop le: {', '.join(METHOD_PARAMS)}")
    params = {**run_experiments.params_for(config, DATASETS[key]), **METHOD_PARAMS[method], **overrides}
    return DyGMF(seed=seed, **params)


def recompute(model, graphs, ks):
    """Nhu prepare(t) va nhanh chon SEU theo diem trong DyGMF.fit_predict."""
    active = [np.where(A.sum(axis=1) > 0)[0] for A in graphs]
    M, landmarks, partitions = [], [], []
    for t, A in enumerate(graphs):
        M.append(compute_ppmi(A.astype(np.float64), model.window).astype(model.dtype, copy=False))
        marks, part = select_landmarks(M[t], M[t - 1] if t else None, ks[t], round(model.landmark_frac * len(active[t])),
                                       model.lam, model.seed, active[t])
        landmarks.append(marks)
        partitions.append(part)
    scores = [None] * len(graphs)
    if model.variant in SCORE_VARIANTS:
        source = graphs if model.seu_space == "adj" else M
        parts = dict(enumerate(partitions))
        for t in range(1, len(graphs)):
            scores[t] = dynamic_scores(source, parts, t, model.seu_window, model.seu_structure,
                                       normalize=model.variant == "norm_seu")
    return M, landmarks, partitions, scores


def selected_from_scores(scores, active, frac):
    return active[top_dynamic(scores[active], frac)]


def moved_nodes(truth, active, t):
    """Nut doi cum o t: nhan khac t-1, ca hai nhan >= 0, nut co canh o t. Khong tinh nut moi xuat hien."""
    prev, cur = np.asarray(truth[t - 1]), np.asarray(truth[t])
    moved = np.where((prev != cur) & (prev >= 0) & (cur >= 0))[0]
    return np.intersect1d(moved, active[t])


def missed_nodes(truth, active, dynamic, t):
    return np.setdiff1d(moved_nodes(truth, active, t), dynamic[t])


def default_snapshot(truth, active, dynamic):
    """Snapshot t >= 1 co nhieu nut doi cum bi bo sot nhat; hoa lay t nho nhat; khong co thi t = 1."""
    counts = [len(missed_nodes(truth, active, dynamic, t)) for t in range(1, len(truth))]
    if not counts or max(counts) == 0:
        return 1, "khong co nut doi cum bi bo sot o snapshot nao, lay t = 1"
    t = 1 + int(np.argmax(counts))
    return t, f"t = {t} co nhieu nut doi cum bi bo sot nhat: {counts[t - 1]} nut"


UNMATCHED = -2  # cum du doan khong ghep duoc voi cum that nao


def matched_labels(y_true, y_pred):
    """
    Doi nhan du doan sang nhan that da ghep bang Hungarian (tren cac nut co nhan that). Cum du doan khong ghep duoc
    thanh UNMATCHED; nut co nhan du doan -1 giu -1.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    known = np.where(y_true >= 0)[0]
    out = np.where(y_pred < 0, -1, UNMATCHED)
    if len(known) == 0:
        return out
    true_ids, t_idx = np.unique(y_true[known], return_inverse=True)
    pred_ids, p_idx = np.unique(y_pred[known], return_inverse=True)
    table = np.zeros((len(pred_ids), len(true_ids)), int)
    np.add.at(table, (p_idx, t_idx), 1)
    rows, cols = linear_sum_assignment(-table)
    for p, c in zip(pred_ids[rows], true_ids[cols]):
        out[y_pred == p] = c
    return out


def wrong_nodes(y_true, y_pred):
    """Cac nut co nhan that ma nhan du doan, sau khi ghep bang Hungarian, khac nhan that."""
    y_true = np.asarray(y_true)
    known = np.where(y_true >= 0)[0]
    return known[matched_labels(y_true, y_pred)[known] != y_true[known]]


def traced_nodes(trace, t, limit=3):
    """Toi da `limit` nut doi cum o t ma SEU bo sot, uu tien nut bi gan sai nhan o t."""
    missed = missed_nodes(trace.truth, trace.active, trace.out["dynamic"], t)
    wrong = np.isin(missed, wrong_nodes(trace.truth[t], trace.out["labels"][t]))
    return np.concatenate([missed[wrong], missed[~wrong]])[:limit]


def br_value(C, active, k):
    """Tr(F^T L F) = sum(C * X) tren toan bo C cua cac nut co canh (model tinh theo tung tap con)."""
    sub = C[active]
    return float((sub * biclustering(sub, k)[0]).sum())


def landmark_reconstruction(trace, t):
    U = trace.out["landmarks"][t]
    C, H = trace.out["C"][t], trace.out["H"][t]
    M00 = trace.M[t][np.ix_(U, U)]
    approx = C[U] @ H[:, U]
    return M00, approx, float(np.linalg.norm(M00 - approx) / max(np.linalg.norm(M00), 1e-12))


def run_trace(graphs, truth, model, dataset="", method=""):
    ks = run_experiments.cluster_counts(truth)
    out = model.fit_predict(graphs, ks, truth)
    M, landmarks, partitions, scores = recompute(model, graphs, ks)
    active = [np.where(A.sum(axis=1) > 0)[0] for A in graphs]
    return Trace(dataset, method, graphs, truth, ks, active, model, out, M, landmarks, partitions, scores)
