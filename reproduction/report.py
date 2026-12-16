"""Sinh results/summary_report.md. Moi con so deu doc tu CSV; chi bang cua paper la nhap tay (Table 2)."""
import json
from pathlib import Path

import pandas as pd

# arXiv:2502.06117, Table 2 (NMI, NF1), thang 0-100.
PAPER = {
    "SYN-FIX": {"DyG-MF": (100, 100), "w/o TSMF": (100, 100), "w/o BR": (99.0, 99.5), "w/o SEU": (99.8, 99.8)},
    "SYN-VAR": {"DyG-MF": (100, 100), "w/o TSMF": (100, 100), "w/o BR": (88.9, 71.8), "w/o SEU": (96.5, 94.8)},
}
CHOICES = [
    ("Bac cua SYN", "Paper khong ghi", "13 canh trong cum + 3 canh ngoai cum; them muc kho hon theo gen_syn2.m"),
    ("Canh giua cac snapshot", "Paper khong ghi", "Sinh lai toan bo canh moi snapshot, nhu gen_syn2.m"),
    ("So cum", "Elbow", "Dung so cum that cho moi phuong phap"),
    ("Cong thuc tam Eq. 7", "He so khong khop Eq. 6", "Dung nghiem dung cua Eq. 6"),
    ("Cua so PMI", "Sec. 3 ung voi 1, dyesP.m goi 2", "Dung 2; do nhay voi 1 o muc 4"),
    ("r, beta", "r=1000, beta=20 (do thi 30 nghin nut)", "Chon tren seed validation 100-102"),
    ("alpha", "Paper khong ghi", "Chon tren seed validation 100-102"),
    ("BR o buoc landmark", "Eq. 15 khong co BR", "Ap dung BR cho ca landmark"),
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
    tsmf, tsmf_time = read("exp2_tsmf_only"), read("exp2_tsmf_only_scaling")
    ours = pd.concat([ours, read("exp3_prev_seu")], ignore_index=True)
    recall = pd.concat([recall, read("exp3_prev_seu_recall")], ignore_index=True).sort_values("Dataset", kind="stable", key=lambda s: s.map({d: i for i, d in enumerate(dict.fromkeys(s))}))
    config = json.loads((results / "config.json").read_text(encoding="utf-8"))
    everything = pd.concat([ours, base], ignore_index=True)
    datasets = list(dict.fromkeys(ours["Dataset"]))
    L = ["# BAO CAO KET QUA CAI DAT LAI DyG-MF", "",
         "**Bai bao:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25 / arXiv:2502.06117)", "",
         f"**Cau hinh da khoa:** r={config['r']}, beta={config['beta']:g}, alpha={config['alpha']:g} "
         "(chon tren seed validation 100-102). Ket qua duoi day la seed test 0-4, thang 0-100, trung binh +/- do lech chuan giua cac seed.", ""]

    L += ["## 1. Reproduce va so sanh voi MF thuong", ""]
    for d in datasets:
        L += [f"### {d}", "", _method_table(everything, d, ["DyG-MF", "w/o SEU", "MF thuong", "Spectral"]), ""]
    L += ["- `Spectral`: chay tung snapshot, cho biet do kho cua du lieu.", ""]

    L += ["### NMI cua DyG-MF theo snapshot", ""]
    curve = ours[ours["Method"] == "DyG-MF"].groupby(["Dataset", "Snapshot"], sort=False)["NMI"].mean().unstack() * 100
    L += [_table(curve.map("{:.1f}".format).reset_index()), ""]

    L += ["## 2. Thoi gian theo so nut", "",
          "Giay moi buoc tu snapshot thu hai (mot lan chay, T=3). `s`: so tap con cua TSMF.", ""]
    step = scaling.pivot(index="Method", columns="N", values="Step_s").loc[list(dict.fromkeys(scaling["Method"]))]
    nmi = scaling.pivot(index="Method", columns="N", values="NMI").loc[step.index] * 100
    L += [_table(pd.DataFrame({"Phuong phap": step.index, **{f"N={n}": [f"{a:.3f}s (NMI {b:.0f})" for a, b in zip(step[n], nmi[n])] for n in step}})), ""]

    L += ["### TSMF rieng so voi MF toan ma tran", "",
          "Cung ham muc tieu va cach giai, tat SEU, BR va lam muot; chi khac buoc chia khoi. NMI tren seed test:", ""]
    mean, std = _per_seed(tsmf, ["Dataset", "Method"])
    quality = _fmt(mean["NMI"], std["NMI"]).unstack(sort=False)
    step = tsmf_time.pivot(index="Method", columns="N", values="Step_s").loc[list(dict.fromkeys(tsmf_time["Method"]))]
    L += [_table(quality.reset_index()), "", "Giay moi buoc (mot lan chay, SYN-FIX, T=3):", "",
          _table(step.map("{:.3f}".format).rename(columns=lambda n: f"N={n}").reset_index().rename(columns={"Method": "Phuong phap"})), ""]

    L += ["## 3. Ablation", ""]
    order = ["DyG-MF", "w/o TSMF", "w/o BR", "w/o SEU", "SEU ngau nhien", "SEU so voi t-1", "SEU biet truoc dap an"]
    for d in datasets:
        L += [f"### {d}", "", _method_table(ours, d, order), ""]
    L += ["`SEU biet truoc dap an` dung nhan that de chon nut, chi de chan doan can tren.", "",
          "`SEU so voi t-1` la bien the cua nhom, khong phai Eq. 14: diem = do dich tam cum so voi snapshot truoc, "
          "khong dung nhan. Duoc chon tren seed validation sau khi thay Eq. 14 kem; dua vao K-means tren PPMI.", "",
          "### SEU co tim dung nut doi cum khong?", ""]
    mean, std = _per_seed(recall, ["Dataset", "Method"])
    L += [_table(_fmt(mean["Recall"], std["Recall"]).rename("Recall (%)").reset_index()), ""]

    L += ["## 4. Do nhay", "", "Khong dung de chon cau hinh. Dong `Giu canh...` duoc them sau khi thay SEU kem tren validation.", ""]
    mean, std = _per_seed(sens, ["Dataset", "Setting"])
    L += [_table(pd.DataFrame({c: _fmt(mean[c], std[c]) for c in ("NMI", "NF1", "Recall")}).reset_index()), ""]
    full = tuning[tuning["Variant"] == "full"]["Validation_NMI"]
    L += [f"Tren validation, NMI cua {len(full)} cau hinh (r, beta) nam trong khoang {full.min() * 100:.1f} - {full.max() * 100:.1f}.", ""]

    beta = read("diagnostic_beta").groupby(["Dataset", "beta"], sort=False)[["NMI_first", "NMI"]].mean() * 100
    beta = beta.map("{:.1f}".format).rename(columns={"NMI_first": "NMI snapshot 0", "NMI": "NMI trung binh"}).reset_index()
    beta["beta"] = beta["beta"].map("{:g}".format)
    L += ["### beta khi du lieu nhieu hon (seed validation, ban w/o SEU)", "", _table(beta), "",
          "beta duoc chon tren muc de, noi cac gia tri gan nhu ngang nhau; bang nay chay sau khi da khoa cau hinh.", ""]

    L += ["## 5. Cho paper khong ro va lua chon cua nhom", "", _table(pd.DataFrame(CHOICES, columns=["Cho", "Paper", "Lua chon"])), ""]
    L += ["## 6. Gioi han", "",
          "- Chua chay tren Green, arXiv, Dublin, Wikipedia, Flickr, Youtube day du, nen khong ket luan gi ve cac bo nay.",
          "- NF1 theo cai dat cua thu vien cdlib (Rossetti), khong lam tron F1 ve hai chu so.",
          "- Khong chay duoc ma MATLAB cua tac gia de doi chieu truc tiep.",
          "- `dyesP.m` (ban goc 2023) khong cai Eq. 14: khong co so hang vi tri, va them vao tap nut dong cac nut co `realde ~= 0` "
          "xep hang ngoai 30. `realde` khong co tai lieu; co the la nut doi cum that, nhung chua xac nhan duoc.", ""]
    (results / "summary_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write_report(Path(__file__).resolve().parents[1] / "results")
