"""
Hinh PNG cho tung buoc cua DyG-MF (bo A) va hinh theo dau nut bi SEU bo sot (bo B), ve tu mot Trace (steps_trace.py).
Moi ham tra ve matplotlib Figure, hoac raise Skip(ly do) khi buoc do khong co trong phuong phap.
Mau phan loai: 8 o mac dinh da kiem dinh cua skill dataviz, gan co dinh theo nhan, khong lap lai.
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from reproduction import run_experiments
from reproduction.metrics import evaluate_clustering
from scripts import steps_trace as st

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, LIGHT, INK, INK2 = "#BDBDBD", "#E7E7E7", "#191919", "#666666"
OVERFLOW = "#7F7F7F"  # nhan thu 9 tro di: khong sinh them mau
NODE_LINK_MAX = 300
CMAP = "Blues"
EDGE_NOTES = {"giu canh cua nut khong doi cum": "giữ cạnh", "sinh lai moi canh o moi snapshot": "sinh lại cạnh"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": "#C2C2C2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": "white"})


class Skip(Exception):
    """Hinh khong ap dung cho phuong phap nay; str(e) la ly do."""


# ---------- tien ich chung ----------

def label_colors(truth):
    """Mau co dinh cho moi nhan >= 0 xuat hien o bat ky snapshot nao (theo thu tu nhan); -1 mau xam."""
    ids = sorted({int(v) for y in truth for v in np.unique(y) if v >= 0})
    colors = {i: (PALETTE[j] if j < len(PALETTE) else OVERFLOW) for j, i in enumerate(ids)}
    colors[-1] = GRAY
    return colors  # nhan khong co trong bang (vd. cum khong ghep duoc) lay OVERFLOW qua _colors_for


def _colors_for(labels, colors):
    return [colors.get(int(v), OVERFLOW) for v in labels]


def _layout(trace):
    if getattr(trace, "_layout", None) is None:
        trace._layout = shared_layout(trace.graphs)
    return trace._layout


def shared_layout(graphs, seed=0):
    union = (sum(np.asarray(A) > 0 for A in graphs) > 0).astype(float)
    pos = nx.spring_layout(nx.from_numpy_array(union), seed=seed)
    return np.array([pos[i] for i in range(len(union))])


def _draw_graph(ax, A, pos, node_colors, ring=None, size=None, ring_color=INK):
    n = len(A)
    size = size or (40 if n <= 150 else 18)
    u, v = np.nonzero(np.triu(A, 1))
    ax.add_collection(LineCollection(np.stack([pos[u], pos[v]], axis=1), colors="#9E9E9E", linewidths=0.4, alpha=0.25, zorder=1))
    ax.scatter(pos[:, 0], pos[:, 1], s=size, c=node_colors, edgecolors="white", linewidths=0.5, zorder=2)
    if ring is not None and len(ring):
        ax.scatter(pos[ring, 0], pos[ring, 1], s=size * 3.2, facecolors="none", edgecolors=ring_color, linewidths=1.4, zorder=3)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_aspect("equal")
    for side in ax.spines.values():
        side.set_visible(False)


def _order(y):
    """Thu tu nut theo nhan (nhan -1 cuoi cung), on dinh."""
    y = np.asarray(y)
    key = np.where(y < 0, y.max() + 1, y)
    return np.argsort(key, kind="stable")


def _block_lines(ax, y_sorted, horizontal=True, vertical=True):
    cuts = np.where(np.diff(y_sorted) != 0)[0] + 0.5
    for c in cuts:
        if horizontal:
            ax.axhline(c, color=INK2, lw=0.4, alpha=0.6)
        if vertical:
            ax.axvline(c, color=INK2, lw=0.4, alpha=0.6)


def _heatmap(ax, X, title, vmin=0.0, vmax=None, cbar_label=None):
    im = ax.imshow(X, cmap=CMAP, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    ax.set_title(title)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    if cbar_label:
        cb.set_label(cbar_label, color=INK2)
    return im


def _cluster_legend(ax, ids, colors, extra=(), loc="upper left", title=None, below=False):
    """below=True: chu thich nam duoi truc, khong de len nut cua do thi."""
    handles = [Patch(color=colors[i], label=f"cụm {i}") for i in ids if i >= 0][:8]
    handles += list(extra)
    where = {"loc": "upper center", "bbox_to_anchor": (0.5, 0.0), "ncol": 4} if below else {"loc": loc}
    ax.legend(handles=handles, fontsize=7, frameon=False, title=title, title_fontsize=7, **where)


def _ring_handle(label):
    return Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=INK, markersize=8, label=label)


def _mu(trace):
    return "μ không dùng (cập nhật mọi nút)" if trace.model.variant == "no_seu" else f"μ = {trace.model.dynamic_frac:.0%}"


def footer(trace, t):
    edges = run_experiments.DATA_NOTES.get(trace.dataset, (None, None))[1]
    note = EDGE_NOTES.get(edges, "dữ liệu cố định") if trace.dataset else ""
    parts = [trace.dataset, trace.method, _mu(trace), note, f"seed {trace.model.seed}", f"t = {t}",
             "một lần chạy, không phải bằng chứng"]
    return " · ".join(p for p in parts if p)


def _finish(fig, text):
    top = 1.0
    if fig._suptitle is not None:  # chua cho tieu de chinh: tight_layout khong tinh no, tieu de de len tieu de truc
        lines = fig._suptitle.get_text().count("\n") + 1
        top = 1 - (0.22 * lines + 0.12) / fig.get_figheight()
    fig.tight_layout(rect=(0, 0.03, 1, top))
    # dong chan nam duoi moi thu (ke ca chu thich dat duoi truc); luu voi bbox_inches="tight" thi khung tu gian ra
    renderer = fig.canvas.get_renderer()
    low = min([0.03] + [fig.transFigure.inverted().transform(ax.get_tightbbox(renderer))[0, 1] for ax in fig.axes])
    fig.text(0.01, low - 0.01, text, fontsize=7, color=INK2, ha="left", va="top")
    return fig


def _node_link(trace):
    return len(trace.truth[0]) <= NODE_LINK_MAX


def _recall_series(trace):
    """Recall theo snapshot 1..T-1; NaN khi khong co nut doi cum, de duong bi dut thay vi noi qua cho khong co so."""
    xs, ys = [], []
    for s in range(1, len(trace.truth)):
        moved = st.moved_nodes(trace.truth, trace.active, s)
        xs.append(s)
        ys.append(100 * np.isin(moved, trace.out["dynamic"][s]).mean() if len(moved) else np.nan)
    return xs, ys


def _nmi_series(trace):
    return [100 * evaluate_clustering(y, p)["NMI"] for y, p in zip(trace.truth, trace.out["labels"])]


def _components(C, thr=1e-6):
    """So thanh phan lien thong cua do thi hai phia nut-feature, nhu read_clusters."""
    n, r = C.shape
    rows, cols = np.where(C > thr)
    graph = coo_matrix((np.ones(len(rows)), (rows, n + cols)), shape=(n + r, n + r))
    labels = connected_components(graph, directed=False)[1][:n]
    return len(np.unique(labels))


# ---------- bo A ----------

def fig_input(trace, t):
    T, colors = len(trace.graphs), label_colors(trace.truth)
    steps = [s for s in (t - 1, t, t + 1) if 0 <= s < T]
    fig, axes = plt.subplots(1, len(steps), figsize=(4.2 * len(steps), 4.4), squeeze=False)
    order = _order(trace.truth[t])
    for ax, s in zip(axes[0], steps):
        moved = st.moved_nodes(trace.truth, trace.active, s) if s > 0 else np.array([], int)
        tag = " (t)" if s == t else (" (t-1)" if s < t else " (t+1)")
        if _node_link(trace):
            _draw_graph(ax, trace.graphs[s], _layout(trace), _colors_for(trace.truth[s], colors), ring=moved)
            ax.set_title(f"Snapshot {s}{tag}: {len(moved)} nút đổi cụm")
        else:
            A = np.asarray(trace.graphs[s])[np.ix_(order, order)]
            ax.imshow(A, cmap="Greys", interpolation="nearest", aspect="auto", vmin=0, vmax=1)
            _block_lines(ax, np.asarray(trace.truth[t])[order])
            ax.set_title(f"Ma trận kề snapshot {s}{tag}\n{len(moved)} nút đổi cụm; nút sắp theo nhãn thật ở t")
    if _node_link(trace):
        ids = sorted({int(v) for s in steps for v in np.unique(trace.truth[s])})
        _cluster_legend(axes[0][0], ids, colors, [Patch(color=GRAY, label="không có nhãn")] * (-1 in ids)
                        + [_ring_handle("đổi cụm so với snapshot trước")], below=True)
    fig.suptitle("Bước 0 · Đầu vào: chuỗi snapshot, màu = nhãn thật" if _node_link(trace)
                 else "Bước 0 · Đầu vào: ma trận kề, đường mảnh là ranh giới giữa các cụm thật ở t")
    return _finish(fig, footer(trace, t))


def fig_ppmi(trace, t):
    order = _order(trace.truth[t])
    y_sorted = np.asarray(trace.truth[t])[order]
    A = np.asarray(trace.graphs[t], dtype=float)[np.ix_(order, order)]
    M = np.asarray(trace.M[t], dtype=float)[np.ix_(order, order)]
    vmax = float(np.percentile(M[M > 0], 99)) if (M > 0).any() else 1.0
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].imshow(A, cmap="Greys", vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    axes[0].set_title(f"Ma trận kề $W_t$ ({int(A.sum() / 2)} cạnh)")
    _heatmap(axes[1], M, f"PPMI $M_t$ (window = {trace.model.window})", vmax=vmax, cbar_label="PPMI (thang cắt ở phân vị 99)")
    for ax in axes:
        _block_lines(ax, y_sorted)
        ax.set_xlabel("nút (sắp theo nhãn thật ở t)")
    fig.suptitle("Bước 1 · PPMI: đường mảnh là ranh giới giữa các cụm thật")
    return _finish(fig, footer(trace, t))


def fig_landmarks(trace, t):
    U, part, truth = trace.landmarks[t], trace.partitions[t], np.asarray(trace.truth[t])
    act = trace.active[t]
    ids = [i for i in np.unique(truth[act]) if i >= 0]
    counts_all = [int((truth[act] == i).sum()) for i in ids]
    counts_U = [int((truth[U] == i).sum()) for i in ids]
    note = "w/o TSMF: toàn bộ nút là landmark" if trace.model.variant == "no_tsmf" else \
        f"{len(U)} landmark = {trace.model.landmark_frac:.0%} số nút có cạnh"
    node_link = _node_link(trace)
    fig, axes = plt.subplots(1, 2 if node_link else 1, figsize=(10.5 if node_link else 6, 4.6), squeeze=False)
    axes = axes[0]
    if node_link:
        k_ids = sorted(int(v) for v in np.unique(part) if v >= 0)
        k_colors = {i: PALETTE[j] if j < len(PALETTE) else OVERFLOW for j, i in enumerate(k_ids)}
        k_colors[-1] = GRAY
        pos, A = _layout(trace), trace.graphs[t]
        _draw_graph(axes[0], A, pos, [LIGHT] * len(A), size=14)
        axes[0].scatter(pos[U, 0], pos[U, 1], s=46, c=_colors_for(part[U], k_colors), edgecolors=INK, linewidths=0.6, zorder=4)
        axes[0].set_title("Landmark (chấm viền đen), màu = cụm K-means (Eq. 6-7)")
        axes[0].legend(handles=[Patch(color=k_colors[i], label=f"cụm K-means {i}") for i in k_ids[:8]],
                       loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7, frameon=False)
    ax = axes[-1]
    x = np.arange(len(ids))
    ax.bar(x, counts_all, color=LIGHT, width=0.7, label="số nút của cụm thật")
    ax.bar(x, counts_U, color=PALETTE[0], width=0.45, label="số landmark trong cụm")
    ax.set_xticks(x, [str(i) for i in ids] if len(ids) <= 20 else [""] * len(ids))
    ax.set_xlabel("cụm thật ở t"), ax.set_ylabel("số nút")
    ax.set_title(note)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Bước 2 · Chọn landmark")
    return _finish(fig, footer(trace, t))


def _skip_reason_seu(trace):
    return {"no_seu": "w/o SEU cập nhật mọi nút, không có điểm SEU",
            "random_seu": "SEU ngẫu nhiên không có điểm để vẽ",
            "oracle_seu": "SEU biết trước đáp án dùng nhãn thật, không có điểm để vẽ"}.get(
        trace.model.variant, f"variant {trace.model.variant} không có điểm SEU")


def fig_seu(trace, t, highlight=None):
    if trace.scores[t] is None:
        raise Skip(_skip_reason_seu(trace))
    act = trace.active[t]
    scores = trace.scores[t][act]
    order = np.argsort(-scores, kind="stable")
    nodes = act[order]
    moved_t = st.moved_nodes(trace.truth, trace.active, t)
    moved_next = st.moved_nodes(trace.truth, trace.active, t + 1) if t + 1 < len(trace.truth) else np.array([], int)
    color = np.where(np.isin(nodes, moved_t), PALETTE[0], np.where(np.isin(nodes, moved_next), PALETTE[1], GRAY))
    budget = math.ceil(trace.model.dynamic_frac * len(act))
    missed = st.missed_nodes(trace.truth, trace.active, trace.out["dynamic"], t)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    ax.bar(np.arange(len(nodes)), scores[order], width=1.0, color=color, linewidth=0)
    ax.axvline(budget - 0.5, color=INK, lw=1, ls="--")
    ax.text(budget, ax.get_ylim()[1] * 0.95, f" ngân sách {trace.model.dynamic_frac:.0%} = {budget} nút", fontsize=8, va="top")
    if highlight is not None and len(highlight):
        rank = {int(v): i for i, v in enumerate(nodes)}
        xs = [rank[int(v)] for v in highlight if int(v) in rank]
        ys = [scores[order][x] for x in xs]
        ax.scatter(xs, np.array(ys) + ax.get_ylim()[1] * 0.04, marker="v", s=40, color=INK, zorder=5)
        for x, y, v in zip(xs, ys, highlight):
            ax.annotate(f"nút {int(v)}", (x, y), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xlabel("nút có cạnh, sắp theo điểm giảm dần"), ax.set_ylabel("điểm Eq. 14")
    ax.set_title(f"Điểm chọn nút động ở t ({trace.method}): bỏ sót {len(missed)}/{len(moved_t)} nút đổi cụm")
    ax.legend(handles=[Patch(color=PALETTE[0], label="đổi cụm ở t"), Patch(color=PALETTE[1], label="sẽ đổi cụm ở t+1"),
                       Patch(color=GRAY, label="không đổi")], fontsize=7, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    xs, ys = _recall_series(trace)
    axes[1].plot(xs, ys, marker="o", color=PALETTE[0], lw=2, ms=5)
    if t in xs:
        axes[1].scatter([t], [ys[xs.index(t)]], s=90, facecolors="none", edgecolors=INK, zorder=5)
    axes[1].set_ylim(-3, 103), axes[1].set_xlabel("snapshot"), axes[1].set_ylabel("recall (%)")
    axes[1].set_title("Tỉ lệ nút đổi cụm được chọn\n(không tính nút mới xuất hiện; để trống khi không có nút đổi cụm)")
    axes[1].grid(axis="y", color=LIGHT, lw=0.6)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Bước 3 · SEU: chọn nút được cập nhật")
    return _finish(fig, footer(trace, t))


def fig_tsmf(trace, t):
    act = trace.active[t]
    order = act[_order(np.asarray(trace.truth[t])[act])]
    C0, C1 = trace.out["C"][t - 1][order], trace.out["C"][t][order]
    vmax = float(max(C0.max(), C1.max()))
    change = np.linalg.norm(C1 - C0, axis=1)
    dyn = np.isin(order, trace.out["dynamic"][t])
    M00, approx, err = st.landmark_reconstruction(trace, t)
    U = trace.out["landmarks"][t]
    u_order = _order(np.asarray(trace.truth[t])[U])
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.6])
    ax0, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    _heatmap(ax0, C0, "C ở t-1 (hàng = nút, sắp theo nhãn thật ở t)", vmax=vmax)
    _heatmap(ax1, C1, "C ở t", vmax=vmax)
    for ax in (ax0, ax1):
        _block_lines(ax, np.asarray(trace.truth[t])[order], vertical=False)
        ax.set_xlabel("feature (r = %d)" % C0.shape[1])
    ax2.barh(np.arange(len(order)), change, height=1.0, color=np.where(dyn, PALETTE[0], GRAY), linewidth=0)
    ax2.set_ylim(len(order) - 0.5, -0.5)
    ax2.set_title(r"$\|C_t - C_{t-1}\|$ từng hàng")
    ax2.legend(handles=[Patch(color=PALETTE[0], label="nút được cập nhật"), Patch(color=GRAY, label="nút giữ nguyên")],
               fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1)
    ax2.set_yticks([]), ax2.spines[["top", "right"]].set_visible(False)
    vm = float(max(M00.max(), approx.max()))
    ax3, ax4 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    _heatmap(ax3, M00[np.ix_(u_order, u_order)], f"Khối landmark M00 ({len(U)} landmark)", vmax=vm)
    _heatmap(ax4, approx[np.ix_(u_order, u_order)], f"Φ Ψ = C[U] H[:, U], sai số tương đối {err:.2f}", vmax=vm)
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis("off")
    ax5.text(0, 0.9, f"Nút được cập nhật ở t: {int(dyn.sum())}/{len(order)}\n"
                     f"Hàng của nút khác giữ nguyên C ở t-1.\n\nTSMF: phân rã khối landmark,\n"
                     f"rồi $C^i = P^i \\Phi$, $H^i = \\Psi Q^i$\ncho từng tập con ({trace.model.n_subsets} tập con).",
             fontsize=8, va="top", color=INK)
    fig.suptitle("Bước 4 · TSMF: cập nhật embedding")
    return _finish(fig, footer(trace, t))


def fig_br(trace, t):
    act = trace.active[t]
    C = trace.out["C"][t]
    k = trace.ks[t]
    value = st.br_value(C, act, k)
    comps = _components(C[act])
    status = "BR tắt (β = 0)" if trace.model.beta == 0 else f"β = {trace.model.beta:g}, BR trên {trace.model.br}"
    title = (f"Tr(FᵀLF) = {value:.3f} (tính trên toàn bộ C; model tính theo từng tập con) · {status}\n"
             f"Số thành phần liên thông của đồ thị hai phía: {comps} (k = {k})")
    truth = np.asarray(trace.truth[t])
    order = act[_order(truth[act])]
    fig, ax = plt.subplots(figsize=(9, 6))
    if _node_link(trace):
        colors = label_colors(trace.truth)
        r = C.shape[1]
        yn = np.linspace(1, 0, len(order))
        yf = np.linspace(1, 0, r)
        rows, cols = np.where(C[order] > 1e-6)
        w = C[order][rows, cols]
        segs = np.stack([np.c_[np.zeros_like(rows, float), yn[rows]], np.c_[np.ones_like(cols, float), yf[cols]]], axis=1)
        ax.add_collection(LineCollection(segs, colors=INK2, linewidths=0.3 + 1.2 * w, alpha=np.clip(0.08 + 0.6 * w, 0, 1)))
        ax.scatter(np.zeros(len(order)), yn, s=14, c=_colors_for(truth[order], colors), zorder=3)
        ax.scatter(np.ones(r), yf, s=30, c=GRAY, edgecolors=INK2, linewidths=0.4, zorder=3)
        ax.text(0, 1.04, "nút (sắp theo nhãn thật)", ha="center", fontsize=8)
        ax.text(1, 1.04, f"feature (r = {r})", ha="center", fontsize=8)
        ax.set_xlim(-0.15, 1.15), ax.set_ylim(-0.05, 1.08)
        ax.axis("off")
        _cluster_legend(ax, sorted(int(v) for v in np.unique(truth[act]) if v >= 0), colors, below=True)
    else:
        _heatmap(ax, C[order], "", vmax=float(C[order].max()))
        _block_lines(ax, truth[order], vertical=False)
        ax.set_xlabel("feature"), ax.set_ylabel("nút (sắp theo nhãn thật)")
    ax.set_title(title, fontsize=9)
    fig.suptitle("Bước 5 · BR (bi-clustering regularization)")
    return _finish(fig, footer(trace, t))


def fig_readout(trace, t):
    truth, labels = np.asarray(trace.truth[t]), np.asarray(trace.out["labels"][t])
    mapped = st.matched_labels(truth, labels)
    wrong = st.wrong_nodes(truth, labels)
    colors = label_colors(trace.truth)
    nmi = _nmi_series(trace)
    node_link = _node_link(trace)
    ncols = 4 if node_link else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.4))
    if node_link:
        pos = _layout(trace)
        _draw_graph(axes[0], trace.graphs[t], pos, _colors_for(truth, colors))
        axes[0].set_title("Nhãn thật ở t")
        _draw_graph(axes[1], trace.graphs[t], pos, _colors_for(mapped, colors), ring=wrong)
        axes[1].set_title(f"Nhãn dự đoán (đã ghép): {len(wrong)} nút sai")
        extra = [_ring_handle("gán sai nhãn")]
        if (mapped == st.UNMATCHED).any():
            extra.append(Patch(color=OVERFLOW, label="cụm không ghép được"))
        _cluster_legend(axes[1], sorted(int(v) for v in np.unique(truth) if v >= 0), colors, extra, below=True)
    ax_cm, ax_nmi = axes[-2], axes[-1]
    known = truth >= 0
    t_ids = sorted(int(v) for v in np.unique(truth[known]))
    p_ids = sorted(int(v) for v in np.unique(mapped[known]))
    cm = np.array([[int(((truth == a) & (mapped == b)).sum()) for b in p_ids] for a in t_ids])
    ax_cm.imshow(cm, cmap=CMAP, aspect="auto")
    if cm.size <= 144:
        for (i, j), v in np.ndenumerate(cm):
            if v:
                ax_cm.text(j, i, str(v), ha="center", va="center", fontsize=7, color="white" if v > cm.max() / 2 else INK)
    ax_cm.set_xticks(range(len(p_ids)), ["x" if b == st.UNMATCHED else str(b) for b in p_ids])
    ax_cm.set_yticks(range(len(t_ids)), [str(a) for a in t_ids])
    ax_cm.set_xlabel("cụm dự đoán (đã ghép; x = không ghép được)"), ax_cm.set_ylabel("cụm thật")
    ax_cm.set_title("Confusion matrix ở t")
    ax_nmi.plot(range(len(nmi)), nmi, marker="o", color=PALETTE[0], lw=2, ms=5)
    ax_nmi.scatter([t], [nmi[t]], s=90, facecolors="none", edgecolors=INK, zorder=5)
    ax_nmi.set_ylim(-3, 103), ax_nmi.set_xlabel("snapshot"), ax_nmi.set_ylabel("NMI (%)")
    ax_nmi.set_title(f"NMI theo snapshot (t = {t}: {nmi[t]:.1f})")
    ax_nmi.grid(axis="y", color=LIGHT, lw=0.6)
    ax_nmi.spines[["top", "right"]].set_visible(False)
    title = "Bước 6 · Đọc cụm từ C"
    if trace.dataset == run_experiments.BIRTH:
        title += ("\nGiữa các cộng đồng có nhãn không có cạnh nào, nên tách theo thành phần liên thông "
                  "đã đủ đúng nhãn")
    fig.suptitle(title)
    return _finish(fig, footer(trace, t))


FIGURES_A = {"A0_input": fig_input, "A1_ppmi": fig_ppmi, "A2_landmarks": fig_landmarks, "A3_seu": fig_seu,
             "A4_tsmf": fig_tsmf, "A5_br": fig_br, "A6_readout": fig_readout}


def fig_summary(trace, results_dir):
    results_dir = Path(results_dir)
    ds, method = trace.dataset, trace.method
    sources = [("exp3_ablation_seu.csv", "theo snapshot, trung bình seed và snapshot")]
    sources.append(("improve_birthdeath.csv" if ds == run_experiments.BIRTH else "improve_syn.csv", "trung bình seed"))
    for name, how in sources:
        path = results_dir / name
        if not path.exists():
            continue
        data = pd.read_csv(path)
        data = data[data["Dataset"] == ds]
        if method not in set(data["Method"]):
            continue
        means = (100 * data.groupby("Method")["NMI"].mean()).sort_values()
        seeds = sorted(int(s) for s in data["Seed"].unique())
        seed_text = f"seed {seeds[0]}-{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1)) else f"seed {seeds}"
        fig, ax = plt.subplots(figsize=(8, 0.35 * len(means) + 1.6))
        ax.barh(range(len(means)), means.values, color=[PALETTE[0] if m == method else GRAY for m in means.index], height=0.7)
        for i, v in enumerate(means.values):
            ax.text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=7, color=INK)
        ax.set_yticks(range(len(means)), means.index)
        ax.set_xlim(0, 108), ax.set_xlabel("NMI (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{ds}: NMI của {method} (xanh) cạnh các phương pháp khác\nNguồn: results/{name}, {seed_text}, {how}")
        fig.suptitle("Tổng hợp từ các CSV có sẵn (không chạy lại)")
        return _finish(fig, f"{ds} · {method} · số liệu nhiều seed từ CSV, không phải từ lần chạy này")
    raise Skip(f"không có {method} cho {ds} trong exp3_ablation_seu.csv hay improve_*.csv")


# ---------- bo B ----------

def _footer_b(trace, compare, t):
    text = footer(trace, t) + f" · so với {compare.method}"
    if trace.method == "DyG-MF":
        text += " · Eq. 14 đúng công thức paper"
    return text


def _need_nodes(nodes):
    if nodes is None or len(nodes) == 0:
        raise Skip("khong co nut bi bo sot o t")


def fig_seu_trace(trace, compare, t, nodes):
    _need_nodes(nodes)
    fig = fig_seu(trace, t, highlight=nodes)
    fig.texts[-1].set_text(_footer_b(trace, compare, t))
    fig.suptitle(f"B1 · Nút đổi cụm bị SEU bỏ sót ở t: {', '.join(str(int(v)) for v in nodes)}")
    return fig


def fig_embedding_trace(trace, compare, t, nodes):
    _need_nodes(nodes)
    fig, axes = plt.subplots(len(nodes), 2, figsize=(11, 2.4 * len(nodes) + 0.8), squeeze=False, sharey=True)
    for row, v in enumerate(nodes):
        v = int(v)
        for col, tr in enumerate((trace, compare)):
            ax = axes[row][col]
            prev, cur = tr.out["C"][t - 1][v], tr.out["C"][t][v]
            x = np.arange(len(cur))
            ax.bar(x - 0.2, prev, width=0.4, color=GRAY, label="C ở t-1")
            ax.bar(x + 0.2, cur, width=0.4, color=PALETTE[0], label="C ở t")
            pred = st.matched_labels(tr.truth[t], tr.out["labels"][t])[v]
            updated = "được cập nhật" if v in set(tr.out["dynamic"][t].tolist()) else "không được cập nhật"
            ax.set_title(f"{tr.method} · nút {v}: cụm thật {tr.truth[t - 1][v]} → {tr.truth[t][v]}, "
                         f"dự đoán {'x' if pred == st.UNMATCHED else pred} ({updated})", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            if row == len(nodes) - 1:
                ax.set_xlabel("feature")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("B2 · Hàng C của các nút bị bỏ sót, trước và sau snapshot t")
    return _finish(fig, _footer_b(trace, compare, t))


def fig_readout_trace(trace, compare, t, nodes):
    _need_nodes(nodes)
    truth = np.asarray(trace.truth[t])
    colors = label_colors(trace.truth)
    if _node_link(trace):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
        pos = _layout(trace)
        panels = [("Nhãn thật ở t", truth), (trace.method, st.matched_labels(truth, trace.out["labels"][t])),
                  (compare.method, st.matched_labels(truth, compare.out["labels"][t]))]
        for ax, (name, y) in zip(axes, panels):
            _draw_graph(ax, trace.graphs[t], pos, _colors_for(y, colors), ring=np.asarray(nodes))
            for v in nodes:
                ax.annotate(str(int(v)), pos[int(v)], xytext=(6, 6), textcoords="offset points", fontsize=7)
            ax.set_title(name)
        _cluster_legend(axes[0], sorted(int(v) for v in np.unique(truth) if v >= 0), colors, [_ring_handle("nút theo dấu")], below=True)
    else:
        fig, ax = plt.subplots(figsize=(9, 0.4 * len(nodes) + 1.5))
        ax.axis("off")
        rows = [[str(int(v)), str(trace.truth[t - 1][v]), str(truth[v]),
                 str(st.matched_labels(truth, trace.out["labels"][t])[v]),
                 str(st.matched_labels(truth, compare.out["labels"][t])[v])] for v in nodes]
        table = ax.table(cellText=rows, colLabels=["nút", "nhãn thật t-1", "nhãn thật t", trace.method, compare.method],
                         loc="center", cellLoc="left")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
    fig.suptitle("B3 · Nhãn ở t của các nút bị bỏ sót (nhãn dự đoán đã ghép với nhãn thật)")
    return _finish(fig, _footer_b(trace, compare, t))


def fig_errors(trace, compare, t, nodes):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for tr, color in ((trace, PALETTE[0]), (compare, PALETTE[1])):
        x = range(len(tr.truth))
        axes[0].plot(x, _nmi_series(tr), marker="o", lw=2, ms=4, color=color, label=tr.method)
        axes[1].plot(x, [len(st.wrong_nodes(y, p)) for y, p in zip(tr.truth, tr.out["labels"])], marker="o", lw=2, ms=4,
                     color=color, label=tr.method)
    axes[0].set_ylim(-3, 103), axes[0].set_ylabel("NMI (%)"), axes[0].set_title("NMI theo snapshot")
    axes[1].set_ylabel("số nút"), axes[1].set_title("Số nút gán sai nhãn (sau khi ghép)")
    for ax in axes:
        ax.axvline(t, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel("snapshot")
        ax.grid(axis="y", color=LIGHT, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("B4 · Lỗi theo thời gian của hai phương pháp")
    return _finish(fig, _footer_b(trace, compare, t))


FIGURES_B = {"B1_seu_trace": fig_seu_trace, "B2_embedding_trace": fig_embedding_trace,
             "B3_readout_trace": fig_readout_trace, "B4_errors": fig_errors}
