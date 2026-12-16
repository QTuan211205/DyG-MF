"""
Sinh kaggle_dygmf_reproduction.ipynb TU CHINH ma nguon trong reproduction/
(metrics.py, models.py, dataset.py, run_experiments.py), de notebook va code local khong bao gio lech nhau.

Chay lai moi khi sua code:  python make_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = ["metrics.py", "models.py", "dataset.py", "run_experiments.py"]


def module_source(name):
    lines = open(os.path.join(ROOT, "reproduction", name), encoding="utf-8").read().splitlines(keepends=True)
    out, skip_main = [], False
    for ln in lines:
        if ln.startswith("from reproduction.") or ln.startswith("sys.path.append("):
            continue  # trong notebook moi ham da nam trong cung namespace
        if ln.startswith('if __name__ == "__main__":'):
            skip_main = True
        if not skip_main:
            out.append(ln)
    return "".join(out).rstrip() + "\n"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [md("""
# DyG-MF: tái hiện và đánh giá trên đồ thị động
**Bài báo:** *Revisiting Dynamic Graph Clustering via Matrix Factorization* (WWW '25, arXiv:2502.06117) ·
**Code gốc:** https://github.com/Clearloveyuan/DyG-MF

Mục tiêu:
1. **Reproduce** DyG-MF trên 2 đồ thị động có nhãn thật: **SYN-FIX** (port của `gen_syn2.m`) và **Birth-Death** (tập con của bộ dữ liệu trong bài báo).
2. **So sánh Temporal Separated MF (DyG-MF) với MF thường** (Eq.1–2) và MF + làm trơn thời gian (Eq.4 = *w/o TSMF*).
3. **Ablation Selective Embedding Updating (SEU)**, cộng thêm *w/o BR*.
4. Flickr (mạng thực, không nhãn) → modularity.

**Dữ liệu cần upload lên Kaggle (Add Data):** `birthdeath_sample_edges.csv`, `birthdeath_sample_labels.csv`
(tạo bằng `python prepare_birthdeath.py`) và `flickr_sample.csv`. Notebook tự tìm trong `/kaggle/input`.
Bộ nào thiếu file sẽ được bỏ qua kèm thông báo; notebook không tự tạo dữ liệu giả.

> Notebook này được sinh tự động bởi `make_notebook.py` từ thư mục `reproduction/`. Đừng sửa tay, hãy sửa code gốc rồi sinh lại.
"""),
         md("## 1. Độ đo (NMI, NF1, ARI, F1, modularity)"),
         code(module_source("metrics.py")),
         md("## 2. Mô hình: Standard MF, MF + temporal smoothing, DyG-MF (TSMF + BR + SEU)"),
         code(module_source("models.py")),
         md("## 3. Dữ liệu: SYN-FIX, Birth-Death, Flickr"),
         code(module_source("dataset.py")),
         md("## 4. Thực nghiệm và sinh báo cáo"),
         code(module_source("run_experiments.py")),
         md("## 5. Chạy toàn bộ (5 seed, khoảng 30–40 phút trên CPU)"),
         code("""
summary, per_step, scal, flickr = main(seeds=range(5), results_dir="results")
display(summary.round(4))
"""),
         md("## 6. Báo cáo"),
         code("""
from IPython.display import Markdown
Markdown(open("results/summary_report.md", encoding="utf-8").read())
""")]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}

with open(os.path.join(ROOT, "kaggle_dygmf_reproduction.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Da sinh kaggle_dygmf_reproduction.ipynb tu reproduction/*.py")
