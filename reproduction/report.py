"""Sinh results/summary_report.md. Moi con so deu doc tu CSV; chi bang cua paper la nhap tay (Table 2)."""
import json
from pathlib import Path

import pandas as pd

# arXiv:2502.06117, Table 2 (NMI, NF1), thang 0-100.
PAPER = {
    "SYN-FIX": {"DyG-MF": (100, 100), "w/o TSMF": (100, 100), "w/o BR": (99.0, 99.5), "w/o SEU": (99.8, 99.8)},
    "SYN-VAR": {"DyG-MF": (100, 100), "w/o TSMF": (100, 100), "w/o BR": (88.9, 71.8), "w/o SEU": (96.5, 94.8)},
    # Paper dung ban 30 nghin nut, o day la tap con 2394 nut.
    "Birth-Death": {"DyG-MF": (99.9, 90.2), "w/o TSMF": (99.9, 90.3), "w/o BR": (97.3, 78.2), "w/o SEU": (98.9, 88.2)},
}
CHOICES = [
    ("Bac cua SYN", "Paper khong ghi", "13 canh trong cum + 3 canh ngoai cum; them muc kho hon theo gen_syn2.m"),
    ("Canh giua cac snapshot", "Paper khong ghi; chi noi di chuyen nut", "Giu canh cua nut khong doi cum; bao cao ca ban sinh lai toan bo nhu gen_syn2.m"),
    ("Ti le nut dong", "Tot nhat trong khoang 16-20%, dung 16%", "16%, kem dong 20%; SYN-FIX can 18.75%, SYN-VAR can 25% de Eq. 14 du cho (H2)"),
    ("So cum", "Elbow", "Dung so cum that cho moi phuong phap"),
    ("Cong thuc tam Eq. 7", "He so khong khop Eq. 6", "Dung nghiem dung cua Eq. 6"),
    ("Cua so PMI", "Sec. 3 ung voi 1, dyesP.m goi 2", "Dung 2; do nhay voi 1 o muc 4"),
    ("r, beta", "r=1000, beta=20 (do thi 30 nghin nut)", "Chon tren seed validation 100-102; gen_syn2 va Birth-Death chon beta rieng"),
    ("alpha", "Paper khong ghi", "Chon tren seed validation 100-102"),
    ("BR", "Tung tap con (Eq. 13); khong dinh nghia ro S^i", "Do thi nut-landmark P^i cua tung tap con, giong dyesP.m; landmark khong co BR"),
    ("So tap con s", "1 cho SYN, 50 cho do thi lon", "1 cho SYN, 10 cho Birth-Death"),
    ("Nut khong co canh", "Paper khong ghi", "Khong tinh vao landmark va ngan sach nut dong, giu embedding cu"),
]


def _per_seed(df, keys):
    """Trung binh theo snapshot cho tung seed, roi trung binh +/- do lech chuan giua cac seed (thang 0-100)."""
    metrics = [c for c in ("NMI", "NF1", "ARI", "MacroF1", "Recall") if c in df]
    g = df.groupby(keys + ["Seed"], sort=False)[metrics].mean().groupby(level=list(range(len(keys))), sort=False)
    mean, std = g.mean() * 100, g.std() * 100
    return mean, std


def _fmt(mean, std):
    return mean.map("{:.1f}".format) + " +/- " + std.map("{:.1f}".format)


def _table(df):
    return df.to_markdown(index=False, disable_numparse=True)


def _method_table(df, dataset, methods):
    mean, std = _per_seed(df[df["Dataset"] == dataset], ["Method"])
    rows = []
    for m in methods:
        if m not in mean.index:
            continue
        paper = PAPER.get(dataset, {}).get(m)
        rows.append({"Phuong phap": m, "NMI paper": f"{paper[0]}" if paper else "-",
                     **{c: f"{mean.loc[m, c]:.1f} +/- {std.loc[m, c]:.1f}" for c in ("NMI", "NF1", "ARI", "MacroF1")}})
    return _table(pd.DataFrame(rows).rename(columns={"MacroF1": "Macro-F1 (Hungarian)"}))


def write_report(results):
    results = Path(results)
    read = lambda name: pd.read_csv(results / f"{name}.csv")
    ours, base, recall = read("exp3_ablation_seu"), read("exp2_mf_comparison"), read("exp3_seu_recall")
    scaling, sens, tuning = read("exp2_scaling"), read("exp3_sensitivity"), read("tuning")
    tsmf = read("exp2_tsmf_only")
    config = json.loads((results / "config.json").read_text(encoding="utf-8"))
    everything = pd.concat([ours, base], ignore_index=True)
    datasets = list(dict.fromkeys(ours["Dataset"]))
    L = ["# BAO CAO KET QUA CAI DAT LAI DyG-MF", "",
         "**Bai bao:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117)", "",
         f"**Cau hinh da khoa:** r={config['r']}, beta={config['beta']:g}, alpha={config['alpha']:g}, nut dong {config['dynamic_frac']:.0%}; "
         f"beta={config['beta_hard']:g} cho gen_syn2, beta={config['beta_birth']:g} cho Birth-Death. Chon tren seed validation 100-102 "
         "(Birth-Death: snapshot dau tien). Ket qua duoi day la seed test 0-4, thang 0-100, trung binh +/- do lech chuan giua cac seed.", "",
         "Ban gop hai cach cai dat cua nhom: BR theo tung tap con va du lieu Birth-Death lay tu ban cua Tuan. "
         "`DyG-MF` dung dung 16% nut dong nhu paper; `DyG-MF (mu=20%)` la dau tren cua khoang 16-20% paper cho la tot nhat. "
         "Cach sinh canh SYN (giu canh cua nut khong doi cum) duoc chon SAU khi thay ket qua tren validation, roi xac nhan tren seed 200-209 "
         "(`results/hypotheses/report.md`); ban sinh lai toan bo canh duoc bao cao song song.", ""]

    L += ["## 1. Reproduce va so sanh voi MF thuong", ""]
    for d in datasets:
        L += [f"### {d}", "", _method_table(everything, d, ["DyG-MF", "DyG-MF (mu=20%)", "w/o SEU", "MF thuong", "Spectral"]), ""]
    L += ["- `Spectral`: chay tung snapshot, cho biet do kho cua du lieu.", ""]

    L += ["### NMI cua DyG-MF theo snapshot", ""]
    curve = ours[ours["Method"] == "DyG-MF"].groupby(["Dataset", "Snapshot"], sort=False)["NMI"].mean().unstack() * 100
    L += [_table(curve.map("{:.1f}".format).reset_index()), ""]

    L += ["## 2. Thoi gian theo so nut", "",
          "Giay moi buoc tu snapshot thu hai (trung vi 3 lan do, T=3). `s`: so tap con cua TSMF.", ""]
    step = scaling.pivot(index="Method", columns="N", values="Step_s").loc[list(dict.fromkeys(scaling["Method"]))]
    nmi = scaling.pivot(index="Method", columns="N", values="NMI").loc[step.index] * 100
    L += [_table(pd.DataFrame({"Phuong phap": step.index, **{f"N={n}": [f"{a:.3f}s (NMI {b:.0f})" for a, b in zip(step[n], nmi[n])] for n in step}})), ""]

    L += ["### TSMF rieng so voi MF toan ma tran", "",
          "Cung ham muc tieu va cach giai, tat SEU, BR va lam muot; chi khac buoc chia khoi. NMI tren seed test:", ""]
    mean, std = _per_seed(tsmf, ["Dataset", "Method"])
    quality = _fmt(mean["NMI"], std["NMI"]).unstack(sort=False)
    L += [_table(quality.reset_index()), ""]
    speed_file = results / "hypotheses" / "speed.csv"
    if speed_file.exists():
        step = pd.read_csv(speed_file).groupby(["N", "landmark_frac"])["Time_s"].median().unstack().map("{:.3f}".format)
        step.columns = ["MF toan ma tran" if c == 1 else f"TSMF, landmark {c:.0%}" for c in step.columns]
        L += ["Giay phan ra mot snapshot (trung vi 5 lan, 10 vong lap, 1 luong, tu H7):", "", _table(step.reset_index()), ""]

    L += ["## 3. Ablation", ""]
    order = list(dict.fromkeys(ours["Method"]))
    for d in datasets:
        L += [f"### {d}", "", _method_table(ours, d, order), ""]
    L += ["`SEU biet truoc dap an` dung nhan that de chon nut, chi de chan doan can tren.", "",
          "`SEU so voi t-1` la bien the cua nhom, khong phai Eq. 14: diem = do dich tam cum so voi snapshot truoc, "
          "khong dung nhan. Duoc chon tren seed validation cua SYN sau khi thay Eq. 14 kem; dua vao K-means tren PPMI.", "",
          "`Eq. 14 chuan hoa` (cach cua Tuan) chia moi so hang cho trung binh cua no truoc khi cong. "
          "`BR tren toan bo C` la cach tinh BR truoc khi gop.", "",
          "### SEU co tim dung nut doi cum khong?", ""]
    mean, std = _per_seed(recall, ["Dataset", "Method"])
    L += [_table(_fmt(mean["Recall"], std["Recall"]).rename("Recall (%)").reset_index()), ""]

    L += ["## 4. Do nhay", "", "Khong dung de chon cau hinh.", ""]
    mean, std = _per_seed(sens, ["Dataset", "Setting"])
    L += [_table(pd.DataFrame({c: _fmt(mean[c], std[c]) for c in ("NMI", "NF1", "Recall")}).reset_index()), ""]
    full = tuning[(tuning["variant"] == "full") & (tuning["Dataset"] == "SYN-FIX + SYN-VAR")]["Validation_NMI"]
    L += [f"Tren validation, NMI cua {len(full)} cau hinh (r, beta) nam trong khoang {full.min() * 100:.1f} - {full.max() * 100:.1f}.", ""]

    for name, title in (("SYN-FIX (gen_syn2)", "gen_syn2 (w/o SEU)"), ("Birth-Death", "Birth-Death (snapshot dau tien)")):
        grid = tuning[tuning["Dataset"] == name]
        grid = pd.DataFrame({"beta": grid["beta"].map("{:g}".format), "NMI validation": (grid["Validation_NMI"] * 100).map("{:.1f}".format)})
        L += [f"### beta cho {title}", "", _table(grid), ""]
    for key, name in (("beta_hard", "gen_syn2"), ("beta_birth", "Birth-Death")):
        if config[key] == 0:
            L += [f"beta duoc chon cho {name} la 0, nen o do `DyG-MF` va `w/o BR` la mot.", ""]

    L += ["## 5. Cho paper khong ro va lua chon cua nhom", "", _table(pd.DataFrame(CHOICES, columns=["Cho", "Paper", "Lua chon"])), ""]
    L += ["## 6. Gioi han", "",
          "- Birth-Death la tap con 2394 nut; chua chay Green day du, arXiv, Dublin, Wikipedia, Flickr, Youtube, nen khong ket luan gi ve cac bo nay.",
          "- NF1 theo cai dat cua thu vien cdlib (Rossetti), khong lam tron F1 ve hai chu so.",
          "- Khong chay duoc ma MATLAB cua tac gia de doi chieu truc tiep.",
          "- `dyesP.m` (ban goc 2023) khong cai Eq. 14: khong co so hang vi tri, va them vao tap nut dong cac nut co `realde ~= 0` "
          "xep hang ngoai 30. `realde` khong co tai lieu; co the la nut doi cum that, nhung chua xac nhan duoc.", ""]
    (results / "summary_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write_report(Path(__file__).resolve().parents[1] / "results")
