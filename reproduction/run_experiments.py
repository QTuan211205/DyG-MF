"""
Chay toan bo thuc nghiem tai hien DyG-MF:

  Thuc nghiem 1: Reproduce DyG-MF tren 2 do thi dong co nhan that: SYN-FIX va Birth-Death.
  Thuc nghiem 2: Temporal Separated MF (DyG-MF) vs MF thuong (Standard MF, Eq.1-2) va
                 MF + lam tron thoi gian (Eq.4 = "w/o TSMF" trong bai bao); do thoi gian theo kich thuoc.
  Thuc nghiem 3: Ablation Selective Embedding Updating (va w/o BR).
  Thuc nghiem 4: Flickr (mang thuc, khong co nhan -> modularity), neu co Datasets/flickr_sample.csv.

Moi ket qua la trung binh +- do lech chuan tren nhieu seed (mac dinh 5, giong bai bao).
Chay:  python reproduction/run_experiments.py [--seeds 5] [--skip-flickr] [--skip-scalability]
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import sys
import time
import argparse
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reproduction.dataset import generate_syn_fix, load_birthdeath_sample, load_flickr
from reproduction.models import DyGMF, MFClustering, compute_ppmi
from reproduction.metrics import compute_modularity

BETA = 1.0  # chon bang grid search tren snapshot dau tien (xem bao cao)

# Ten phuong phap -> ham tao mo hinh (k = so cum, s = seed, kw = tham so rieng cua bo du lieu)
METHODS = {
    "Standard MF": lambda k, s, kw: MFClustering(k, alpha=0.0, seed=s),
    "MF + temporal smoothing (w/o TSMF)": lambda k, s, kw: MFClustering(k, alpha=1.0, seed=s),
    "DyG-MF": lambda k, s, kw: DyGMF(k, beta=BETA, seed=s, **kw),
    "DyG-MF w/o BR": lambda k, s, kw: DyGMF(k, use_br=False, seed=s, **kw),
    "DyG-MF (Eq.14 nguyen ban)": lambda k, s, kw: DyGMF(k, beta=BETA, normalize_score=False, seed=s, **kw),
    "DyG-MF (mu=30%)": lambda k, s, kw: DyGMF(k, beta=BETA, mu=0.30, seed=s, **kw),
    "DyG-MF w/o SEU": lambda k, s, kw: DyGMF(k, beta=BETA, selective_updating=False, alpha=1.0, seed=s, **kw),
    "DyG-MF w/o SEU (alpha=0)": lambda k, s, kw: DyGMF(k, beta=BETA, selective_updating=False, alpha=0.0, seed=s, **kw),
    "DyG-MF + SEU oracle (chan doan)": lambda k, s, kw: DyGMF(k, beta=BETA, oracle_dynamic=True, seed=s, **kw),
}
EXP2_METHODS = ["Standard MF", "MF + temporal smoothing (w/o TSMF)", "DyG-MF"]
EXP3_METHODS = ["DyG-MF", "DyG-MF (Eq.14 nguyen ban)", "DyG-MF (mu=30%)", "DyG-MF w/o SEU",
                "DyG-MF w/o SEU (alpha=0)", "DyG-MF + SEU oracle (chan doan)", "DyG-MF w/o BR"]

# So lieu bai bao (Table 2, NMI/NF1 x100) de doi chieu
PAPER = {
    ("SYN-FIX", "DyG-MF"): (100.0, 100.0),
    ("SYN-FIX", "DyG-MF w/o SEU"): (99.8, 99.8),
    ("SYN-FIX", "DyG-MF w/o BR"): (99.0, 99.5),
    ("SYN-FIX", "MF + temporal smoothing (w/o TSMF)"): (100.0, 100.0),
    ("Birth-Death", "DyG-MF"): (99.9, 90.2),
    ("Birth-Death", "DyG-MF w/o SEU"): (98.9, 88.2),
    ("Birth-Death", "DyG-MF w/o BR"): (97.3, 78.2),
    ("Birth-Death", "MF + temporal smoothing (w/o TSMF)"): (99.9, 90.3),
}


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Chay
# ---------------------------------------------------------------------------
def get_dataset(name, seed):
    """Tra ve graphs, ground_truth, k_per_step, tham so rieng cua DyG-MF."""
    if name == "SYN-FIX":
        g, y = generate_syn_fix(T=10, n=128, z=3, nb_change=1, avg_degree=16, seed=seed)
        return g, y, 4, {"n_subsets": 1}           # bai bao: s = 1 cho SYN-FIX/VAR
    if name == "Birth-Death":
        g, y, k = load_birthdeath_sample()
        return g, y, k, {"n_subsets": 10}
    raise ValueError(name)


def run_dataset(name, seeds, methods):
    rows = []
    cache = {}
    for seed in seeds:
        # SYN-FIX: moi seed sinh mot do thi moi; Birth-Death: du lieu co dinh, chi doi seed mo hinh
        data_seed = seed if name == "SYN-FIX" else 0
        if data_seed not in cache:
            g, y, k, kw = get_dataset(name, data_seed)
            cache = {data_seed: (g, y, k, kw, [compute_ppmi(A) for A in g])}
        g, y, k, kw, P = cache[data_seed]
        for meth in methods:
            model = METHODS[meth](max(np.atleast_1d(k)), seed, kw)
            t0 = time.time()
            res = model.fit_predict(g, y, k_per_step=k, ppmi=P)
            log(f"  [{name}] seed={seed} {meth:36s} NMI={res['mean_nmi']:.3f} NF1={res['mean_nf1']:.3f} "
                f"time/step={res['mean_time']:.3f}s ({time.time() - t0:.1f}s)")
            for s in res["step_results"]:
                rows.append({"Dataset": name, "Method": meth, "Seed": seed, "Snapshot": s["step"],
                             "NMI": s["nmi"], "NF1": s["nf1"], "ARI": s["ari"], "F1": s["f1"],
                             "Time_s": s["time"]})
    return rows


def summarize(df, keys):
    agg = df.groupby(keys + ["Seed"])[["NMI", "NF1", "ARI", "Time_s"]].mean().reset_index()
    out = agg.groupby(keys)[["NMI", "NF1", "ARI", "Time_s"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def run_scalability(sizes=(256, 512, 1024, 2048), T=4, seed=0):
    rows = []
    for n in sizes:
        g, y = generate_syn_fix(T=T, n=n, z=3, nb_change=max(1, n // 128), avg_degree=16, seed=seed)
        P = [compute_ppmi(A) for A in g]
        kw = {"n_subsets": max(1, n // 256)}
        for meth in ["Standard MF", "DyG-MF", "DyG-MF w/o SEU (alpha=0)"]:
            res = METHODS[meth](4, seed, kw).fit_predict(g, y, ppmi=P)
            # bo snapshot dau (DyG-MF luon cap nhat toan bo o t=0)
            rows.append({"Nodes": n, "Method": meth, "NMI": res["mean_nmi"],
                         "Time_per_step_s(t>=1)": float(np.mean(res["times"][1:])),
                         "Time_t0_s": float(res["times"][0])})
            log(f"  [scalability] n={n:5d} {meth:28s} NMI={res['mean_nmi']:.3f} "
                f"time/step(t>=1)={rows[-1]['Time_per_step_s(t>=1)']:.3f}s")
    return pd.DataFrame(rows)


def run_flickr(seeds, k=5, max_nodes=1000):
    g = load_flickr("flickr_sample.csv", max_nodes=max_nodes, num_snapshots=5, cumulative=True)
    P = [compute_ppmi(A) for A in g]
    log(f"  [Flickr] {g[0].shape[0]} nut, so canh theo snapshot: {[int(A.sum() // 2) for A in g]}")
    rows = []
    for seed in seeds:
        for meth in ["Standard MF", "MF + temporal smoothing (w/o TSMF)", "DyG-MF", "DyG-MF w/o SEU"]:
            res = METHODS[meth](k, seed, {"n_subsets": 4}).fit_predict(g, None, ppmi=P)
            q = [compute_modularity(A, p) for A, p in zip(g, res["predictions"])]
            rows.append({"Method": meth, "Seed": seed, "Modularity": float(np.mean(q)),
                         "Time_s": res["mean_time"]})
            log(f"  [Flickr] seed={seed} {meth:36s} Q={np.mean(q):.4f} time/step={res['mean_time']:.3f}s")
    df = pd.DataFrame(rows)
    out = df.groupby("Method", sort=False)[["Modularity", "Time_s"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.reset_index()
    try:  # moc tham chieu: Louvain tren tung snapshot (k tu do)
        import networkx as nx
        qs = []
        for A in g:
            comms = nx.community.louvain_communities(nx.from_numpy_array(A), seed=0)
            lab = np.zeros(A.shape[0], int)
            for i, c in enumerate(comms):
                lab[list(c)] = i
            qs.append(compute_modularity(A, lab))
        out.attrs["Louvain_Q"] = float(np.mean(qs))
        log(f"  [Flickr] Louvain (tham chieu) Q={np.mean(qs):.4f}")
    except ImportError:
        pass
    return out


# ---------------------------------------------------------------------------
# Bao cao (moi nhan xet duoc tinh tu so lieu)
# ---------------------------------------------------------------------------
def pm(m, s, d=3):
    return f"{m:.{d}f} ± {0.0 if np.isnan(s) else s:.{d}f}"


def cmp_word(a_m, a_s, b_m, b_s):
    """So sanh a voi b: 'tuong duong' neu chenh lech nho hon do lech chuan lon hon."""
    tol = max(np.nan_to_num(a_s), np.nan_to_num(b_s), 1e-3)
    if abs(a_m - b_m) <= tol:
        return "tương đương"
    return "cao hơn" if a_m > b_m else "thấp hơn"


def get(summary, ds, meth, col):
    r = summary[(summary["Dataset"] == ds) & (summary["Method"] == meth)]
    return float(r[col + "_mean"].iloc[0]), float(r[col + "_std"].iloc[0])


def method_table(summary, ds, methods, with_paper=True):
    lines = ["| Phương pháp | NMI | NF1 | ARI | Thời gian/bước (s) |" + (" Bài báo NMI/NF1 |" if with_paper else ""),
             "|---|---|---|---|---|" + ("---|" if with_paper else "")]
    for meth in methods:
        nmi, nf1, ari, tm = (get(summary, ds, meth, c) for c in ("NMI", "NF1", "ARI", "Time_s"))
        paper = PAPER.get((ds, meth))
        ptxt = f" {paper[0]:.1f} / {paper[1]:.1f} |" if paper else " – |"
        lines.append(f"| {meth} | {pm(*nmi)} | {pm(*nf1)} | {pm(*ari)} | {pm(*tm)} |" + (ptxt if with_paper else ""))
    return "\n".join(lines)


def write_report(path, summary, per_step, scal, flickr, seeds):
    ds_list = list(per_step["Dataset"].unique())
    L = []
    L.append("# Báo cáo tái hiện DyG-MF\n")
    L.append("**Bài báo:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25, arXiv:2502.06117)  ")
    L.append("**Code gốc:** https://github.com/Clearloveyuan/DyG-MF  ")
    L.append(f"**Thời điểm chạy:** {time.strftime('%Y-%m-%d %H:%M:%S')}, {len(seeds)} seed ({', '.join(map(str, seeds))}); "
             "mọi số liệu là trung bình ± độ lệch chuẩn theo seed. NMI/NF1 ở thang 0–1 (bài báo dùng thang 0–100).\n")

    L.append("## 0. Dữ liệu và thiết lập\n")
    L.append("- **SYN-FIX**: port từng bước của `Baselines/DYNMOGA/gen_syn2.m` (128 nút, 4 cụm, 10 snapshot, z=3, "
             "bậc trung bình 16, mỗi bước 3 nút/cụm đổi cụm). Mỗi seed sinh một đồ thị mới.")
    L.append("- **Birth-Death**: tập con của bộ Birth-Death trong `Dirth-Death/` (bộ gốc 100K nút) do `prepare_birthdeath.py` "
             "trích ra: 3 cặp cộng đồng chết→sinh + 4 cộng đồng ổn định, 2394 nút, 10 snapshot. Nút không tồn tại "
             "hoặc không thuộc cộng đồng được chọn ở thời điểm t được bỏ qua khi tính NMI/NF1. Bài báo dùng bản 30K nút, "
             "nên số liệu không so trực tiếp được.")
    L.append("- DyG-MF: |U| = 50% số nút, μ = 16%, λ = 0.2 (theo bài báo); s = 1 với SYN-FIX (theo bài báo), s = 10 với "
             f"Birth-Death; β = {BETA} (trọng số tương đối, chọn bằng grid search trên snapshot đầu tiên); r = số cụm.")
    L.append("- Thời gian/bước không tính bước tính PPMI (dùng chung cho mọi phương pháp).\n")

    L.append("## 1. Tái hiện DyG-MF trên 2 bộ dữ liệu động\n")
    for ds in ds_list:
        nmi = get(summary, ds, "DyG-MF", "NMI"); nf1 = get(summary, ds, "DyG-MF", "NF1")
        paper = PAPER.get((ds, "DyG-MF"))
        L.append(f"**{ds}**: DyG-MF đạt NMI = {pm(*nmi)}, NF1 = {pm(*nf1)}"
                 + (f" (bài báo: {paper[0]:.1f} / {paper[1]:.1f})." if paper else "."))
        ps = per_step[(per_step["Dataset"] == ds) & (per_step["Method"] == "DyG-MF")]
        ps = ps.groupby("Snapshot")[["NMI", "NF1"]].agg(["mean", "std"])
        L.append("\n| Snapshot | " + " | ".join(str(t) for t in ps.index) + " |")
        L.append("|---|" + "---|" * len(ps) + "")
        L.append("| NMI | " + " | ".join(f"{m:.2f}" for m in ps[("NMI", "mean")]) + " |")
        L.append("| NF1 | " + " | ".join(f"{m:.2f}" for m in ps[("NF1", "mean")]) + " |\n")
    concl = []
    for ds in ds_list:
        nmi = get(summary, ds, "DyG-MF", "NMI")[0]
        ps = per_step[(per_step["Dataset"] == ds) & (per_step["Method"] == "DyG-MF")].groupby("Snapshot")["NMI"].mean()
        first, last = ps.iloc[0], ps.iloc[len(ps) // 2:].mean()
        txt = f"{ds}: NMI trung bình {nmi:.3f} " + ("(gần mức bài báo)" if nmi >= 0.97 else "(thấp hơn mức ≈1.0 của bài báo)")
        txt += (f", NMI giảm từ {first:.2f} ở t=0 xuống trung bình {last:.2f} ở nửa sau chuỗi thời gian → lỗi tích lũy qua các bước"
                if first - last > 0.05 else f", NMI ổn định theo thời gian (t=0: {first:.2f}, nửa sau: {last:.2f})")
        concl.append(txt + ".")
    L.append("**Kết luận thực nghiệm 1:** " + " ".join(concl) + " Thực nghiệm 3 phân tích vai trò của SEU.\n")

    L.append("## 2. Temporal Separated MF (DyG-MF) vs MF thường\n")
    L.append("- *Standard MF*: Eq.(1)–(2), phân rã toàn bộ ma trận PMI n×n ở từng snapshot, không dùng thông tin thời gian.")
    L.append("- *MF + temporal smoothing*: Eq.(4), chính là biến thể **w/o TSMF** trong ablation của bài báo.\n")
    for ds in ds_list:
        L.append(f"### {ds}\n")
        L.append(method_table(summary, ds, EXP2_METHODS) + "\n")
        d = get(summary, ds, "DyG-MF", "NMI"); s = get(summary, ds, "Standard MF", "NMI")
        w = get(summary, ds, "MF + temporal smoothing (w/o TSMF)", "NMI")
        td = get(summary, ds, "DyG-MF", "Time_s")[0]; tsm = get(summary, ds, "Standard MF", "Time_s")[0]
        L.append(f"- NMI của DyG-MF **{cmp_word(*d, *s)}** Standard MF ({d[0]:.3f} vs {s[0]:.3f}) và "
                 f"**{cmp_word(*d, *w)}** MF + temporal smoothing ({w[0]:.3f}).")
        L.append(f"- Thời gian/bước: DyG-MF {td:.3f}s, Standard MF {tsm:.3f}s → DyG-MF "
                 + (f"nhanh hơn {tsm / td:.1f} lần." if td < tsm else f"chậm hơn {td / tsm:.1f} lần.") + "\n")
    if scal is not None and len(scal):
        L.append("### Thời gian theo kích thước đồ thị (SYN-FIX, T = 4, seed 0, bỏ snapshot đầu)\n")
        piv = scal.pivot(index="Nodes", columns="Method", values="Time_per_step_s(t>=1)")
        L.append("| Số nút | " + " | ".join(piv.columns) + " |")
        L.append("|---|" + "---|" * len(piv.columns))
        for n, r in piv.iterrows():
            L.append(f"| {n} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |")
        last = piv.iloc[-1]
        L.append(f"\nỞ {piv.index[-1]} nút, DyG-MF mất {last['DyG-MF']:.3f}s/bước, Standard MF mất {last['Standard MF']:.3f}s/bước. "
                 "Với ma trận đặc lưu được trong RAM, MF toàn phần chỉ tốn O(n²r) mỗi vòng lặp, nên lợi thế của việc tách ma trận "
                 "chỉ thể hiện khi không thể giữ toàn bộ ma trận n×n (như Flickr/Youtube hàng triệu nút trong bài báo).\n")

    L.append("## 3. Ablation: Selective Embedding Updating (SEU)\n")
    for ds in ds_list:
        L.append(f"### {ds}\n")
        L.append(method_table(summary, ds, EXP3_METHODS) + "\n")
        full = get(summary, ds, "DyG-MF", "NMI"); nos = get(summary, ds, "DyG-MF w/o SEU", "NMI")
        nos0 = get(summary, ds, "DyG-MF w/o SEU (alpha=0)", "NMI"); orc = get(summary, ds, "DyG-MF + SEU oracle (chan doan)", "NMI")
        raw = get(summary, ds, "DyG-MF (Eq.14 nguyen ban)", "NMI"); m30 = get(summary, ds, "DyG-MF (mu=30%)", "NMI")
        t_full = get(summary, ds, "DyG-MF", "Time_s")[0]; t_nos = get(summary, ds, "DyG-MF w/o SEU (alpha=0)", "Time_s")[0]
        L.append(f"- Tốc độ: SEU nhanh hơn cập nhật toàn bộ **{t_nos / t_full:.1f} lần** ({t_full:.3f}s so với {t_nos:.3f}s mỗi bước).")
        L.append(f"- Chất lượng: DyG-MF (có SEU) có NMI **{cmp_word(*full, *nos0)}** bản w/o SEU, α = 0 ({full[0]:.3f} vs {nos0[0]:.3f}) "
                 f"và **{cmp_word(*full, *nos)}** bản w/o SEU, α = 1 ({nos[0]:.3f}).")
        L.append(f"- Với tập nút động lý tưởng (oracle, dùng nhãn thật, chỉ để chẩn đoán) NMI = {orc[0]:.3f}, nên phần cập nhật "
                 "nút động hoạt động đúng; chất lượng phụ thuộc vào việc Eq.(14) chọn đúng nút thay đổi.")
        L.append(f"- Eq.(14) nguyên bản (không chuẩn hóa 2 số hạng): NMI = {raw[0]:.3f}; tăng μ lên 30%: NMI = {m30[0]:.3f}.\n")
    concl = []
    for ds in ds_list:
        full = get(summary, ds, "DyG-MF", "NMI"); nos0 = get(summary, ds, "DyG-MF w/o SEU (alpha=0)", "NMI")
        orc = get(summary, ds, "DyG-MF + SEU oracle (chan doan)", "NMI")
        w = cmp_word(*full, *nos0)
        if w == "thấp hơn" and orc[0] - full[0] > 0.02:
            concl.append(f"Trên {ds}, SEU làm giảm NMI ({full[0]:.3f} so với {nos0[0]:.3f} khi cập nhật toàn bộ) trong khi bản oracle "
                         f"đạt {orc[0]:.3f}: Eq.(14) bỏ sót một phần các nút thực sự đổi cộng đồng, các nút này giữ embedding cũ "
                         "và lỗi tích lũy theo thời gian.")
        else:
            concl.append(f"Trên {ds}, NMI của bản có SEU {w} bản cập nhật toàn bộ ({full[0]:.3f} so với {nos0[0]:.3f}).")
    L.append("**Kết luận thực nghiệm 3:** " + " ".join(concl) + " Bài báo báo cáo w/o SEU chỉ kém bản đầy đủ 0.2–1 điểm NMI.\n")

    if flickr is not None and len(flickr):
        L.append("## 4. Flickr (mạng thực, không có nhãn → modularity Q)\n")
        L.append("| Phương pháp | Modularity Q | Thời gian/bước (s) |\n|---|---|---|")
        for _, r in flickr.iterrows():
            L.append(f"| {r['Method']} | {pm(r['Modularity_mean'], r['Modularity_std'], 4)} | {pm(r['Time_s_mean'], r['Time_s_std'])} |")
        if "Louvain_Q" in flickr.attrs:
            L.append(f"| *Tham chiếu: Louvain (networkx)* | {flickr.attrs['Louvain_Q']:.4f} | – |")
        L.append("\nTập con 1000 nút hoạt động nhiều nhất của `flickr_sample.csv`, 5 snapshot tích lũy, k = 5. Bài báo đánh giá Flickr "
                 "bằng NMI với nhãn sinh từ DYNMOGA, nên không so trực tiếp được.\n")

    L.append("## 5. Khác biệt so với bài báo / code gốc\n")
    for item in [
        "r = số cụm (giống code gốc `dyesP.m`, `Whole` có số cột bằng số cụm) thay vì r = 1000 như bài báo ghi.",
        "Số tâm landmark ϱ = số cụm (bài báo dùng elbow method). Eq.(7) được thay bằng nghiệm đúng của Eq.(6): "
        "tâm = trung bình của (m_t + λ m_{t−1})/(1+λ); bài báo in (1+λ) ở tử số, nhiều khả năng là lỗi in.",
        "Eq.(14): hai số hạng (khoảng cách hàng kề và khoảng cách tâm PMI) được chuẩn hóa theo trung bình trước khi cộng; "
        "bản nguyên gốc có trong ablation.",
        "β là trọng số tương đối (β = 20 của bài báo gắn với thang đo riêng của code gốc); bài báo không cho giá trị α.",
        "Nhãn cụm lấy bằng k-means trên hàng của C đã chuẩn hóa (như code gốc), bài báo mô tả argmax.",
        "NF1 được cài theo định nghĩa của Rossetti et al. (2016), không dùng thư viện `nf1`.",
        "Birth-Death là tập con 2394 nút, không phải bản 30K/100K của bài báo.",
    ]:
        L.append(f"- {item}")
    L.append("\n## 6. Chạy lại\n\n```\npython prepare_birthdeath.py          # tạo Datasets/birthdeath_sample_*.csv\n"
             "python reproduction/run_experiments.py --seeds 5\n```\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main(seeds=(0, 1, 2, 3, 4), results_dir=None, skip_flickr=False, skip_scalability=False):
    results_dir = results_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    seeds = list(seeds)
    t_start = time.time()

    rows = []
    for ds in ["SYN-FIX", "Birth-Death"]:
        log("=" * 70 + f"\nDATASET: {ds}\n" + "=" * 70)
        try:
            rows += run_dataset(ds, seeds, list(METHODS))
        except FileNotFoundError as e:
            log(f"  [BO QUA] {e}")
    per_step = pd.DataFrame(rows)
    per_step.to_csv(os.path.join(results_dir, "all_runs.csv"), index=False)
    summary = summarize(per_step, ["Dataset", "Method"])

    exp1 = per_step[per_step["Method"] == "DyG-MF"].groupby(["Dataset", "Snapshot"])[["NMI", "NF1", "ARI", "Time_s"]] \
        .agg(["mean", "std"])
    exp1.columns = [f"{a}_{b}" for a, b in exp1.columns]
    exp1.reset_index().to_csv(os.path.join(results_dir, "exp1_reproduce.csv"), index=False)
    summary[summary["Method"].isin(EXP2_METHODS)].to_csv(os.path.join(results_dir, "exp2_mf_comparison.csv"), index=False)
    summary[summary["Method"].isin(EXP3_METHODS)].to_csv(os.path.join(results_dir, "exp3_ablation_seu.csv"), index=False)

    scal = None
    if not skip_scalability:
        log("=" * 70 + "\nTHOI GIAN THEO KICH THUOC DO THI\n" + "=" * 70)
        scal = run_scalability()
        scal.to_csv(os.path.join(results_dir, "exp2_scalability.csv"), index=False)

    flickr = None
    if not skip_flickr:
        log("=" * 70 + "\nFLICKR\n" + "=" * 70)
        try:
            flickr = run_flickr(seeds[:3])
            flickr.to_csv(os.path.join(results_dir, "exp4_flickr.csv"), index=False)
        except FileNotFoundError as e:
            log(f"  [BO QUA] {e}")

    write_report(os.path.join(results_dir, "summary_report.md"), summary, per_step, scal, flickr, seeds)
    log(f"\n[HOAN TAT] Ket qua luu tai {results_dir} (tong thoi gian {time.time() - t_start:.0f}s)")
    return summary, per_step, scal, flickr


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--skip-flickr", action="store_true")
    ap.add_argument("--skip-scalability", action="store_true")
    a = ap.parse_args()
    main(seeds=range(a.seeds), skip_flickr=a.skip_flickr, skip_scalability=a.skip_scalability)
