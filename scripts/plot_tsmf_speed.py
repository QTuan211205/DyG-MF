import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

DATA_DIR = ROOT / "results" / "tsmf_speed"
FIG_DIR = ROOT / "results" / "figures" / "tsmf_speed"

C_RED = "#C81E1E"
C_TEAL = "#0F766E"
C_NAVY = "#1E3A5F"
C_AMBER = "#B45309"
C_SLATE = "#64748B"
C_TEXT = "#0F172A"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"
C_BORDER = "#CBD5E1"
C_BG = "#FFFFFF"


def _setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": C_BORDER,
        "axes.linewidth": 0.9,
        "axes.facecolor": C_BG,
        "figure.facecolor": C_BG,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.facecolor": C_BG,
        "legend.edgecolor": C_BORDER,
        "legend.fontsize": 8.6,
    })


def _read_ht1(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0] if "status" in rows[0] else rows[0] + ["status"]
    fixed = [r if len(r) == len(header) else r + ["OK"] for r in rows[1:]]
    df = pd.DataFrame(fixed, columns=header)
    for col in ("N", "snapshot", "n_iter"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("factorize_s", "fac_per_iter_ms", "total_step_s"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def plot_fig1_scaling():
    c1 = _read_ht1(DATA_DIR / "core_h_t1.csv")
    c2 = pd.read_csv(DATA_DIR / "core_h_t2_t3.csv")
    l16 = pd.read_csv(DATA_DIR / "large_16k_h_t2_t3.csv")

    c2_t1 = c2[(c2["snapshot"] == 1) & (c2["Dataset"].isin(["SYN-FIX-2048", "SYN-FIX-4096", "Birth-Death-8K-s1"]))]
    l16_t1 = l16[l16["snapshot"] == 1]
    both = pd.concat([c2_t1, l16_t1], ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), layout="constrained")

    series_fac = [
        ("DyG-MF (paper, u=0.50, 10→50it*)", "DyG-MF (paper, u=0.50, s=10)", C_RED, "-", "o", True, 5.0),
        ("w/o TSMF (svd, mu, 50it)", "w/o TSMF (svd, mu)", C_NAVY, "--", "s", False, 1.0),
        ("FastTSMF (u=0.50, 4thr, mu, 50it)", "FastTSMF (u=0.50, s=10, 4thr, mu)", C_SLATE, "-.", "^", False, 1.0),
        ("FastTSMF (u=0.05, 4thr, mu, 50it)", "FastTSMF (u=0.05, s=10, 4thr, mu)", C_TEAL, "-", "D", False, 1.0),
        ("StandardMF (rank=r, sparse, 30it)", "StandardMF (rank=r, sparse, 30it)", C_AMBER, ":", "o", False, 1.0),
    ]

    eig_w = c1[(c1["snapshot"] == 1) & (c1["Method"] == "w/o TSMF (exact_eig, mu)")].groupby("N")["fac_per_iter_ms"].median() * 50.0 / 1000.0
    eig_w = eig_w[eig_w.index >= 2048]
    ax1.plot(eig_w.index, eig_w.values, color="#7F1D1D", linestyle=":", marker="X", markersize=7.5, linewidth=1.8,
             label="w/o TSMF (exact_eig, quy đổi 50it*)")

    for label, key, color, ls, mk, hollow, scale in series_fac:
        g = both[both["Method"] == key].groupby("N")["factorize_s"].median().sort_index()
        ax1.plot(g.index, g.values * scale, color=color, linestyle=ls, marker=mk,
                 markersize=6.5, linewidth=2.0,
                 markerfacecolor=C_BG if hollow else color, markeredgewidth=1.6, label=label)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_xticks([2048, 4096, 8000, 16000])
    ax1.set_xticklabels(["2K\n(SYN)", "4K\n(SYN)", "8K\n(BD)", "16K\n(BD)"])
    ax1.set_ylim(0.3, 1.2e4)
    ax1.set_title("A. Chỉ riêng pha phân rã (factorize_s)")
    ax1.set_xlabel("Số nút N (thang log)")
    ax1.set_ylabel("Thời gian pha phân rã (giây, log)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=7.6)

    series_tot = [
        ("DyG-MF (paper, u=0.50, 10it)", "DyG-MF (paper, u=0.50, s=10)", C_RED, "-", "o", True),
        ("BlockSparseTSMF (u=0.05, 4thr)", "BlockSparseTSMF (u=0.05, s=10, 4thr, mu)", C_NAVY, "--", "s", False),
        ("FastTSMF-spPPMI (u=0.05, 4thr)", "FastTSMF-spPPMI (u=0.05, s=10, 4thr, mu)", C_SLATE, "-.", "^", False),
        ("FastTSMF (u=0.05, 4thr, mu)", "FastTSMF (u=0.05, s=10, 4thr, mu)", C_TEAL, "-", "D", False),
        ("StandardMF (rank=r, sparse, 30it)", "StandardMF (rank=r, sparse, 30it)", C_AMBER, ":", "o", False),
    ]
    for label, key, color, ls, mk, hollow in series_tot:
        g = both[both["Method"] == key].groupby("N")["total_step_s"].median().sort_index()
        if len(g):
            ax2.plot(g.index, g.values, color=color, linestyle=ls, marker=mk,
                     markersize=6.5, linewidth=2.0,
                     markerfacecolor=C_BG if hollow else color, markeredgewidth=1.6, label=label)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.xaxis.set_minor_locator(mticker.NullLocator())
    ax2.set_xticks([2048, 4096, 8000, 16000])
    ax2.set_xticklabels(["2K\n(SYN)", "4K\n(SYN)", "8K\n(BD)", "16K\n(BD)"])
    ax2.set_title("B. Toàn bộ 1 bước (total_step_s)")
    ax2.set_xlabel("Số nút N (thang log)")
    ax2.set_ylabel("Tổng thời gian 1 bước (giây, log)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=7.6)

    fig.suptitle("Tốc độ mở rộng theo N (r = 64, t = 1, trung vị Kaggle CPU 4 vCPU)", fontsize=13, fontweight="bold", color=C_TEXT)
    fig.text(0.5, -0.02, "*DyG-MF (paper) và exact_eig ở Panel A quy đổi tuyến tính từ số vòng thực chạy lên 50 vòng; 2K–4K là SYN-FIX (K=4), 8K–16K là Birth-Death muw=0,2 (K=39–47).",
             ha="center", fontsize=8.3, color=C_MUTED)
    fig.savefig(FIG_DIR / "fig1_scaling_loglog.png", dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


def plot_fig2_ram_wall():
    ht4 = pd.read_csv(DATA_DIR / "scale_ram_h_t4.csv")
    ht5 = pd.read_csv(DATA_DIR / "paper_scale_h_t5.csv")

    ds_order = ["8K_muw02", "16K_muw02", "30K_muw02", "100K_orig"]
    x_pos = np.array([0, 1, 2, 3.2], dtype=float)
    x_labels = ["8K\n(muw=0,2)", "16K\n(muw=0,2)", "30K\n(muw=0,2)", "100K\n(bd_100k, trộn≈0)"]
    sub = ht4[ht4["Dataset"].isin(ds_order)].copy()

    fig, ax = plt.subplots(figsize=(9.8, 5.4), layout="constrained")

    ax.axhline(30.0, color=C_RED, linestyle="--", linewidth=1.6, zorder=1)
    ax.text(0.02, 31.2, "Trần RAM Kaggle CPU: 30 GB", color=C_RED, fontsize=9, fontweight="bold")

    specs = [
        ("StandardMF (dense, f64, r=64)", "StandardMF đặc (f64, r=64)", C_RED, "-", "o", True),
        ("StandardMF (dense, f32, r=64)", "StandardMF đặc (f32, r=64)", "#991B1B", "--", "v", False),
        ("w/o TSMF (dense, f32, r=64)", "w/o TSMF đặc (f32, r=64)", C_SLATE, "-.", "^", False),
        ("StandardMF (sparse, f32, r=64)", "StandardMF thưa (f32, r=64)", C_AMBER, ":", "o", False),
        ("BlockSparseTSMF (u=0.05, s=50, f32, r=64, 4thr)", "BlockSparseTSMF (u=0,05, s=50, r=64)", C_TEAL, "-", "D", False),
    ]

    for key, label, color, ls, mk, hollow in specs:
        xs_ok, ys_ok = [], []
        xs_oom, ys_oom = [], []
        for idx, ds in enumerate(ds_order):
            row = sub[(sub["Dataset"] == ds) & (sub["Method"] == key)]
            if row.empty:
                continue
            r0 = row.iloc[0]
            if r0["status"] == "OK":
                xs_ok.append(x_pos[idx])
                ys_ok.append(float(r0["peak_ram_mb"]) / 1024.0)
            elif r0["returncode"] == -9:
                xs_oom.append(x_pos[idx])
                ys_oom.append(30.0)
        if xs_ok:
            ax.plot(xs_ok, ys_ok, color=color, linestyle=ls, marker=mk, markersize=7.0, linewidth=2.1,
                    markerfacecolor=C_BG if hollow else color, markeredgewidth=1.6, label=label, zorder=3)
        if xs_oom:
            jitter = {"StandardMF (dense, f64, r=64)": -0.07, "StandardMF (dense, f32, r=64)": 0.0, "w/o TSMF (dense, f32, r=64)": 0.07}[key]
            ax.scatter(np.array(xs_oom) + jitter, np.array(ys_oom) + 1.0, marker="X", s=85, color=color, zorder=4)

    ax.scatter([], [], marker="X", s=75, color=C_RED, label="Bị Linux OOM killer (SIGKILL -9)")

    ax.annotate("TIMEOUT >900s\n(16K w/o TSMF đặc;\n30K BlockSparse)", xy=(2.0, 2.2), xytext=(1.42, 7.6),
                fontsize=7.7, color=C_MUTED, ha="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor=C_BORDER, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9))

    ht5_30 = ht5[(ht5["Dataset"] == "30K_muw02") & (ht5["L"] == 5)].iloc[0]
    ht5_100 = ht5[(ht5["Dataset"] == "100K_orig") & (ht5["L"] == 1)].iloc[0]
    ax.scatter([x_pos[2], x_pos[3]], [ht5_30["peak_ram_mb"] / 1024.0, ht5_100["peak_ram_mb"] / 1024.0],
               marker="*", s=160, color=C_NAVY, zorder=5, label="H-T5 BlockSparseTSMF (r=1.000, u=0,50)")
    ax.annotate(f"5,70 GB\n(r=1.000)", xy=(x_pos[2], ht5_30["peak_ram_mb"] / 1024.0), xytext=(x_pos[2] + 0.14, 7.4),
                fontsize=8.0, color=C_NAVY, fontweight="bold")
    ax.annotate(f"11,63 GB\n(r=1.000)", xy=(x_pos[3], ht5_100["peak_ram_mb"] / 1024.0), xytext=(x_pos[3] - 0.16, 14.3),
                fontsize=8.0, color=C_NAVY, fontweight="bold", ha="center")
    ax.annotate("5,73 GB", xy=(x_pos[2], 5.73), xytext=(x_pos[2] - 0.34, 3.0), fontsize=7.7, color=C_AMBER, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=C_BG, edgecolor="none", alpha=0.9))
    ax.annotate("1,38 GB", xy=(x_pos[3], 1.38), xytext=(x_pos[3] - 0.28, 0.35), fontsize=7.6, color=C_AMBER, fontweight="bold")
    ax.annotate("2,02 GB", xy=(x_pos[3], 2.02), xytext=(x_pos[3] - 0.28, 3.2), fontsize=7.6, color=C_TEAL, fontweight="bold")
    ax.annotate("14,71 GB", xy=(x_pos[1], 14.71), xytext=(x_pos[1] - 0.15, 16.6), fontsize=7.8, color=C_RED, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(-0.6, 35.5)
    ax.set_xlim(-0.35, 3.55)
    ax.set_ylabel("Đỉnh bộ nhớ RSS thực đo — VmHWM (GB)")
    ax.set_xlabel("Quy mô đồ thị (số nút N)")
    ax.set_title("Bức tường RAM ở 30K–100K nút: MF đặc OOM, nhưng MF thưa vẫn chạy được", fontsize=12.5, fontweight="bold", color=C_TEXT)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.87), fontsize=7.8, ncol=1)
    fig.text(0.5, -0.02, "Mốc 50K cắt theo id < 50.000 bị loại khỏi đường vì bậc TB chỉ 1,02 (xem generated_graphs_stats.csv). Các điểm OOM không nối đường.",
             ha="center", fontsize=8.1, color=C_MUTED)
    fig.savefig(FIG_DIR / "fig2_ram_wall.png", dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


def plot_fig3_breakdown_8k():
    c2 = pd.read_csv(DATA_DIR / "core_h_t2_t3.csv")
    sub = c2[(c2["Dataset"] == "Birth-Death-8K-s1") & (c2["snapshot"] == 1)]
    med = sub.groupby("Method")[["ppmi_s", "landmark_s", "seu_s", "factorize_s", "readout_s", "total_step_s"]].median()

    order = [
        ("StandardMF (rank=r, sparse, 30it)", "StandardMF\n(rank=64, thưa, 30it)"),
        ("FastTSMF (u=0.05, s=10, 4thr, mu)", "FastTSMF\n(u=0,05, 4thr, PPMI đặc)"),
        ("w/o TSMF (svd, mu)", "w/o TSMF\n(svd, mu, PPMI đặc)"),
        ("BlockSparseTSMF (u=0.05, s=10, 4thr, mu)", "BlockSparseTSMF\n(u=0,05, 4thr, PPMI thưa)"),
        ("DyG-MF (paper, u=0.50, s=10)", "DyG-MF gốc\n(paper, u=0,50, 10it)"),
    ]
    labels = [disp for _, disp in order]
    keys = [k for k, _ in order]
    mat = med.loc[keys, ["ppmi_s", "landmark_s", "seu_s", "factorize_s", "readout_s"]].to_numpy()
    totals = mat.sum(axis=1)
    pct = 100.0 * mat / totals[:, None]

    fig, ax = plt.subplots(figsize=(10.6, 4.9), layout="constrained")
    y = np.arange(len(order))
    stages = [
        ("PPMI", C_AMBER, ""),
        ("KMeans landmark", C_NAVY, "//"),
        ("SEU", C_SLATE, ""),
        ("Factorize", C_TEAL, ""),
        ("Readout", "#94A3B8", ""),
    ]
    left = np.zeros(len(order))
    for j, (st_name, color, hatch) in enumerate(stages):
        vals = pct[:, j]
        ax.barh(y, vals, left=left, height=0.58, color=color, edgecolor=C_BG, linewidth=0.9, hatch=hatch, label=st_name)
        for i in range(len(order)):
            if vals[i] >= 12.0:
                kw_box = {"bbox": dict(boxstyle="round,pad=0.18", facecolor=C_NAVY, edgecolor="none", alpha=0.94)} if st_name == "KMeans landmark" else {}
                ax.text(left[i] + vals[i] / 2.0, y[i], f"{vals[i]:.1f}%\n({mat[i, j]:.1f}s)",
                        ha="center", va="center", color=C_BG, fontsize=8.0, fontweight="bold", **kw_box)
        left += vals

    for i, tot in enumerate(totals):
        ax.text(101.3, y[i], f"Tổng: {tot:.1f}s\n(fac: {mat[i, 3]:.2f}s)", va="center", ha="left", fontsize=8.2, color=C_TEXT, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.set_xlim(0, 121)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Tỷ trọng thời gian từng công đoạn (% tổng 1 bước)")
    ax.set_title("Phân rã 1 bước trên Birth-Death 8K (r = 64, t = 1, trung vị 3 lặp Kaggle CPU)", fontsize=12.2, fontweight="bold", color=C_TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=5, fontsize=8.6)
    fig.savefig(FIG_DIR / "fig3_stage_breakdown_8k.png", dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


def plot_fig4_pareto_bd8k():
    da = pd.read_csv(DATA_DIR / "bd8k_acc.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), layout="constrained")

    pts = [
        ("FastTSMF (u=0.05, s=10, 4thr, mu, no_seu)", "FastTSMF u=0,05 (no_seu, 4thr)", C_TEAL, "D", False, (4, -18)),
        ("FastTSMF (u=0.10, s=10, 4thr, mu, no_seu)", "FastTSMF u=0,10 (no_seu, 4thr)", "#0D9488", "s", False, (8, -4)),
        ("FastTSMF (u=0.50, s=10, 4thr, mu, no_seu)", "FastTSMF u=0,50 (no_seu, 4thr)", C_SLATE, "^", False, (-18, -16)),
        ("FastTSMF (u=0.05, s=10, 4thr, mu, full)", "FastTSMF u=0,05 (SEU 16%, 4thr)", C_RED, "o", True, (-14, -26)),
        ("FastTSMF (u=0.10, s=10, 4thr, mu, full)", "FastTSMF u=0,10 (SEU 16%, 4thr)", "#991B1B", "v", True, (9, 2)),
        ("FastTSMF (u=0.50, s=10, 4thr, mu, full)", "FastTSMF u=0,50 (SEU 16%, 4thr)", "#7F1D1D", "^", True, (-24, 34)),
        ("w/o TSMF (svd, mu, no_seu)", "w/o TSMF (thực tế bật SEU 16%*)", C_NAVY, "P", False, (9, -12)),
        ("StandardMF (rank=k, sparse, 30it)", "StandardMF (rank=k, thưa)", C_AMBER, "o", False, (-20, -17)),
        ("StandardMF (rank=r, sparse, 30it)", "StandardMF (rank=r, thưa)", "#D97706", "s", True, (-24, -17)),
    ]

    for key, label, color, mk, hollow, (dx, dy) in pts:
        g = da[da["Method"] == key]
        by_seed_nmi = g.groupby("Repeat")["NMI"].mean() * 100.0
        by_seed_fac = g[g["snapshot"] > 0].groupby("Repeat")["factorize_s"].mean()
        xm, ym = float(by_seed_fac.mean()), float(by_seed_nmi.mean())
        yerr = [[ym - float(by_seed_nmi.min())], [float(by_seed_nmi.max()) - ym]]
        ax1.errorbar([xm], [ym], yerr=yerr, fmt=mk, color=color, markersize=7.8,
                     markerfacecolor=C_BG if hollow else color, markeredgewidth=1.6,
                     elinewidth=1.3, capsize=3, zorder=4)
        short = label.split(" (")[0]
        if key == "w/o TSMF (svd, mu, no_seu)":
            short = "w/o TSMF\n(SEU 16%*)"
        elif key == "StandardMF (rank=k, sparse, 30it)":
            short = "SMF (k=39)"
        elif key == "StandardMF (rank=r, sparse, 30it)":
            short = "SMF (r=64)"
        elif "no_seu" in key and "u=0.05" in key:
            short = "u=0,05 no_seu"
        elif "no_seu" in key and "u=0.10" in key:
            short = "u=0,10 no_seu"
        elif "no_seu" in key and "u=0.50" in key:
            short = "u=0,50 no_seu"
        elif "full" in key and "u=0.05" in key:
            short = "u=0,05 SEU"
        elif "full" in key and "u=0.10" in key:
            short = "u=0,10 SEU"
        elif "full" in key and "u=0.50" in key:
            short = "u=0,50 SEU"
        ax1.annotate(short, xy=(xm, ym), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.7, color=color, fontweight="bold")

    ax1.set_xscale("log")
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_xticks([1.5, 2, 3, 4, 6, 10, 15])
    ax1.set_xticklabels(["1,5", "2", "3", "4", "6", "10", "15"])
    ax1.set_xlim(1.25, 19.5)
    ax1.set_ylim(86.5, 101.6)
    ax1.set_xlabel("Thời gian pha phân rã TB t=2..10 (giây, log)")
    ax1.set_ylabel("NMI trung bình 10 snapshot (%, thanh = min–max 3 đồ thị)")
    ax1.set_title("A. Đánh đổi tốc độ phân rã vs NMI")

    traj = [
        ("StandardMF (rank=r, sparse, 30it)", "StandardMF (rank=64, thưa)", C_AMBER, ":", "o", True),
        ("FastTSMF (u=0.05, s=10, 4thr, mu, no_seu)", "FastTSMF u=0,05 (no_seu, 4thr)", C_TEAL, "-", "D", False),
        ("FastTSMF (u=0.50, s=10, 4thr, mu, no_seu)", "FastTSMF u=0,50 (no_seu, 4thr)", C_SLATE, "-.", "^", False),
        ("FastTSMF (u=0.50, s=10, 4thr, mu, full)", "FastTSMF u=0,50 (SEU 16%)", C_RED, "-", "o", True),
        ("FastTSMF (u=0.05, s=10, 4thr, mu, full)", "FastTSMF u=0,05 (SEU 16%)", "#991B1B", "--", "v", False),
        ("w/o TSMF (svd, mu, no_seu)", "w/o TSMF (thực tế bật SEU 16%*)", C_NAVY, "--", "P", False),
    ]
    snaps = np.arange(1, 11)
    for key, label, color, ls, mk, hollow in traj:
        yvals = (da[da["Method"] == key].groupby("snapshot")["NMI"].mean() * 100.0).sort_index().to_numpy()
        ax2.plot(snaps, yvals, color=color, linestyle=ls, marker=mk, markersize=5.8, linewidth=2.0,
                 markerfacecolor=C_BG if hollow else color, markeredgewidth=1.4, label=label)

    ax2.set_xticks(snaps)
    ax2.set_ylim(75.0, 101.8)
    ax2.set_xlabel("Snapshot t")
    ax2.set_ylabel("NMI trung bình 3 đồ thị (%)")
    ax2.set_title("B. Diễn biến NMI qua 10 snapshot")
    ax2.legend(loc="lower left", fontsize=7.9)

    fig.suptitle("Birth-Death 8K (3 đồ thị seed 1–3, r = 64, Kaggle NB4): giảm u không làm tụt NMI, chỉ SEU Eq. 14 mới làm tụt",
                 fontsize=12.0, fontweight="bold", color=C_TEXT)
    fig.text(0.5, -0.02, "*Trong bd8k_acc.csv, dòng đặt tên 'w/o TSMF (svd, mu, no_seu)' có cột variant='no_tsmf' nên thực tế bật SEU μ=16% ở t=2..10 (không phải no_seu).",
             ha="center", fontsize=8.1, color=C_MUTED)
    fig.savefig(FIG_DIR / "fig4_pareto_bd8k.png", dpi=300, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


def main():
    _setup_rc()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_scaling()
    plot_fig2_ram_wall()
    plot_fig3_breakdown_8k()
    plot_fig4_pareto_bd8k()
    for p in sorted(FIG_DIR.glob("*.png")):
        print("WROTE", p.as_posix(), p.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
