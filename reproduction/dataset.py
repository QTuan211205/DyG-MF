"""Sinh do thi dong SYN-FIX va SYN-VAR theo Appendix C cua paper."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# (bac trong cum, bac ngoai cum) mong doi. Paper khong ghi bac nen day la lua chon cua nhom.
NEWMAN_DEGREE = (13.0, 3.0)


def _sample_graph(labels, rng, level):
    n = len(labels)
    same = labels[:, None] == labels[None, :]
    sizes = same.sum(axis=1)
    if level == "newman":
        d_in, d_out = NEWMAN_DEGREE
        # Cum co the khac kich thuoc: chia theo co cum de bac mong doi khong doi.
        p_in = np.minimum(d_in / (sizes - 1), 1.0)
        p_out = d_out / (n - sizes)
        prob = np.where(same, p_in[:, None], (p_out[:, None] + p_out[None, :]) / 2)
        upper = np.triu(rng.random((n, n)) < prob, 1)
        A = upper | upper.T
    elif level == "gen_syn2":
        # Dung hanh vi cua matlab/Baselines/DYNMOGA/gen_syn2.m voi z=3, avgDegree=16: W = W + W'.
        size = n // 4
        p_out = 3.0 / (n * 0.75)
        p_in = (16 / 2 - p_out * 3 * size) / (size - 1)
        W = rng.random((n, n)) <= np.where(same, p_in, p_out)
        A = W | W.T
    else:
        raise ValueError(f"level khong hop le: {level}")
    A = A.astype(np.float64)
    np.fill_diagonal(A, 0.0)
    return A


def keep_static_edges(graphs, truth):
    """Bien the: canh giua hai nut khong doi cum duoc giu nguyen tu snapshot truoc, chi boc lai canh cua nut doi cum."""
    out = [graphs[0]]
    for t in range(1, len(graphs)):
        moved = truth[t] != truth[t - 1]
        out.append(np.where(moved[:, None] | moved[None, :], graphs[t], out[-1]))
    return out


def _apply_edges(graphs, truth, edges):
    if edges not in ("regen", "keep"):
        raise ValueError(f"edges khong hop le: {edges}")
    return keep_static_edges(graphs, truth) if edges == "keep" else graphs


def generate_syn_fix(seed, level="newman", n=128, T=10, edges="regen", moves=1):
    """4 cum co dinh; tu snapshot 2, moi cum chuyen 3 * moves nut, moves nut sang moi cum khac."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(4), n // 4)
    graphs, truth = [], []
    for t in range(T):
        if t > 0:
            moved = labels.copy()
            for c in range(4):
                nodes = rng.choice(np.where(labels == c)[0], 3 * moves, replace=False)
                moved[nodes] = (c + np.repeat(np.arange(1, 4), moves)) % 4
            labels = moved
        graphs.append(_sample_graph(labels, rng, level))
        truth.append(labels.copy())
    return _apply_edges(graphs, truth, edges), truth


def generate_syn_var(seed, n=256, level="newman", edges="regen"):
    """
    4 cum goc; o snapshot 2-5, lay n/32 nut tu moi cum goc tao mot cum moi.
    Snapshot 6-10 la ban sao dao nguoc cua 5-1 -> so cum 4,5,6,7,8,8,7,6,5,4.
    """
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(4), n // 4)
    graphs, truth = [], []
    for t in range(5):
        if t > 0:
            labels = labels.copy()
            for c in range(4):
                labels[rng.choice(np.where(labels == c)[0], n // 32, replace=False)] = 3 + t
        graphs.append(_sample_graph(labels, rng, level))
        truth.append(labels.copy())
    graphs = _apply_edges(graphs, truth, edges)  # truoc khi dao nguoc, de snapshot 6-10 van la ban sao cua 5-1
    return graphs + [g.copy() for g in graphs[::-1]], truth + [y.copy() for y in truth[::-1]]


@lru_cache(maxsize=1)
def load_birthdeath(folder=Path(__file__).resolve().parents[1] / "data" / "samples"):
    """
    Tap con Birth-Death do scripts/prepare_birthdeath.py cua Tuan trich ra: 2394 nut, 10 snapshot, canh co san trong du lieu.
    Nhan -1: nut khong ton tai hoac khong thuoc cong dong duoc chon o thoi diem do (bo qua khi cham diem).
    """
    edges = pd.read_csv(Path(folder) / "birthdeath_sample_edges.csv")
    labels = pd.read_csv(Path(folder) / "birthdeath_sample_labels.csv").sort_values("node")
    graphs, truth = [], []
    for t, column in enumerate(c for c in labels.columns if c.startswith("t")):
        e = edges[edges["t"] == t]
        A = np.zeros((len(labels), len(labels)))
        A[e["u"], e["v"]] = A[e["v"], e["u"]] = 1.0
        np.fill_diagonal(A, 0.0)
        graphs.append(A)
        truth.append(labels[column].to_numpy(dtype=int))
    return graphs, truth


def internal_external_degree(A, labels):
    """Bac trung binh trong cum va ngoai cum."""
    same = labels[:, None] == labels[None, :]
    return float((A * same).sum(axis=1).mean()), float((A * ~same).sum(axis=1).mean())
