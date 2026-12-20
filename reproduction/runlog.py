"""
Nhat ky ket qua: results/runs.csv, moi dong la mot version x dataset x phuong phap. Chi ghi them, khong sua dong cu.

Tham so la gia tri THUC SU co tac dung trong lan chay (vi du alpha = 0 khi co SEU, beta = 0 khi tat BR), doc tu chinh mo hinh da dung.
Data_hash tinh tu canh va nhan cua moi do thi: hai dong cung hash la cung du lieu, du ten dataset giong hay khac.
Mo ta tung version: docs/versions.md.
"""
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs.csv"
SAMPLE_INFO = ROOT / "data" / "samples" / "birthdeath_sample_info.json"
COLUMNS = ["Version", "Date", "Commit", "Code_hash", "Where",
           "Dataset", "Source", "Split", "Data_seeds", "N", "T", "K", "Edges", "Data_hash",
           "Method", "Variant", "r", "beta", "BR", "alpha", "lam", "mu", "landmark_frac", "n_subsets", "ppmi_window",
           "n_iter", "inner_steps", "dtype", "Model_seeds",
           "NMI_mean", "NMI_std", "NF1_mean", "NF1_std", "ARI_mean", "Step_s", "Note"]


def data_hash(datasets):
    """datasets: list (graphs, truth). Khong phu thuoc kieu so cua ma tran ke."""
    digest = hashlib.sha256()
    for graphs, truth in datasets:
        for A, y in zip(graphs, truth):
            digest.update(np.argwhere(np.triu(A)).astype("<i8").tobytes())
            digest.update(np.asarray(y).astype("<i8").tobytes())
    return digest.hexdigest()[:12]


def describe_data(datasets, name, source, split, seeds):
    """Phan mo ta du lieu cua mot dong; so nut, so cum, so canh tinh tu chinh do thi."""
    ks = [len(np.unique(y[y >= 0])) for _, truth in datasets for y in truth]
    edges = [np.count_nonzero(A) / 2 for graphs, _ in datasets for A in graphs]
    return {"Dataset": name, "Source": source, "Split": split, "Data_seeds": seeds, "N": len(datasets[0][0][0]), "T": len(datasets[0][0]),
            "K": str(min(ks)) if min(ks) == max(ks) else f"{min(ks)}-{max(ks)}", "Edges": round(float(np.mean(edges))), "Data_hash": data_hash(datasets)}


# Tuy chon khong co cot rieng; gia tri khac ban theo paper duoc ghi vao cot Variant.
OPTIONS = {"seu_space": "adj", "seu_window": (-1, 0, 1), "seu_structure": True, "init": "dense", "readout": "spectral"}
EQ14_OPTIONS = {"seu_space", "seu_window", "seu_structure"}


def describe_model(model):
    """Tham so co tac dung cua mot DyGMF."""
    full_update = model.variant == "no_seu"
    beta = float(model.beta)
    ignored = EQ14_OPTIONS if model.variant in ("no_seu", "random_seu", "oracle_seu") else set()
    if model.variant == "prev_seu":  # ten bien the da noi ro cua so va so hang; ma tran dung tinh tam cum thi van doi duoc
        ignored = {"seu_window", "seu_structure"}
    changed = [f"{name}={getattr(model, name)}" for name, default in OPTIONS.items()
               if name not in ignored and getattr(model, name, default) != default]
    return {"Variant": "; ".join([model.variant, *changed]), "r": model.r, "beta": beta, "BR": getattr(model, "br", "full") if beta else "tat",
            "alpha": float(model.alpha) if full_update else 0.0, "lam": model.lam,
            "mu": 1.0 if full_update else "theo dap an" if model.variant == "oracle_seu" else model.dynamic_frac,
            "landmark_frac": model.landmark_frac, "n_subsets": model.n_subsets, "ppmi_window": model.window, "n_iter": model.n_iter,
            "inner_steps": model.inner_steps, "dtype": np.dtype(getattr(model, "dtype", np.float64)).name}


def summarize(table):
    """Diem (thang 0-100) cua mot phuong phap: trung binh snapshot cho tung seed, roi trung binh va do lech chuan giua cac seed."""
    by_seed = table.groupby("Seed")[[c for c in ("NMI", "NF1", "ARI") if c in table]].mean() * 100
    out = {"Model_seeds": " ".join(map(str, by_seed.index))}
    for metric in by_seed:
        out[f"{metric}_mean"] = round(float(by_seed[metric].mean()), 2)
        if metric != "ARI" and len(by_seed) > 1:
            out[f"{metric}_std"] = round(float(by_seed[metric].std()), 2)
    later = table.loc[table["Snapshot"] > 0, "Time_s"].dropna()
    if len(later):
        out["Step_s"] = round(float(later.mean()), 3)
    return out


def code_hash(folder=ROOT / "reproduction"):
    """Hash cac file .py, khong phu thuoc kieu xuong dong; nhan ra code da sua ma chua commit."""
    digest = hashlib.sha256()
    for path in sorted(Path(folder).glob("*.py")):
        digest.update(path.name.encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def file_hash(path):
    """SHA-256 day du cua mot file sau khi doi CRLF thanh LF: may Windows (git autocrlf) va Kaggle (LF) cho cung hash."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def environment():
    """Ngay, commit (co dau + neu code chua commit), hash code va noi chay."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit = git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain", "--", "reproduction", "data/samples") else "")
    except (OSError, subprocess.CalledProcessError):
        commit = "khong ro"
    return {"Date": datetime.now().strftime("%Y-%m-%d %H:%M"), "Commit": commit, "Code_hash": code_hash(),
            "Where": "Kaggle" if os.path.exists("/kaggle") else "may local"}


def birthdeath_split(path=SAMPLE_INFO):
    """Cach cat mau, do scripts/prepare_birthdeath.py ghi lai canh file mau; khong doan neu thieu file."""
    if not Path(path).exists():
        return "khong ro cach cat (thieu birthdeath_sample_info.json)"
    info = json.loads(Path(path).read_text(encoding="utf-8"))
    return f"cat {info['n_pairs']} cap chet-sinh + {info['n_stable']} cum on dinh, seed cat {info['seed']}"


def append(rows, path=RUNS):
    """Ghi them vao cuoi file; tu choi cot la hoac file co cot khac, de khong lam lech cac dong cu."""
    unknown = {k for row in rows for k in row} - set(COLUMNS)
    if unknown:
        raise ValueError(f"cot khong co trong runs.csv: {sorted(unknown)}")
    path = Path(path)
    new = not path.exists()
    if not new:
        with open(path, encoding="utf-8", newline="") as f:
            if next(csv.reader(f)) != COLUMNS:
                raise ValueError(f"{path} co cac cot khac voi COLUMNS")
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, restval="", lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    # In hash de dan vao notebook Kaggle truoc khi chay: python reproduction/runlog.py FILE...
    import sys
    for name in sys.argv[1:]:
        print(file_hash(name), name)
