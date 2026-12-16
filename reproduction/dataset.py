"""
Bo du lieu do thi dong dung cho thuc nghiem DyG-MF.

- SYN-FIX   : port 1-1 tu Baselines/DYNMOGA/gen_syn2.m (Newman benchmark, Kim & Han 2009).
- Birth-Death: tap con cua bo Birth-Death (Greene et al.) co san trong thu muc Dirth-Death/,
               da duoc trich bang prepare_birthdeath.py (giu nguyen cac su kien sinh/chet cong dong).
- Flickr    : mang ban be Flickr (Mislove et al. 2008), khong co nhan that -> chi do modularity.
"""
import os
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Tim file du lieu (chay local hoac tren Kaggle)
# ---------------------------------------------------------------------------
def find_data_file(file_name, extra_dirs=()):
    """Tim file theo ten trong thu muc hien tai, Datasets/, cac thu muc them vao va /kaggle/input."""
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    candidates = [file_name,
                  os.path.join("Datasets", file_name),
                  os.path.join(here, "..", "Datasets", file_name)]
    candidates += [os.path.join(d, file_name) for d in extra_dirs]
    for p in candidates:
        if os.path.exists(p):
            return os.path.abspath(p)
    if os.path.exists("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            if file_name in files:
                return os.path.join(root, file_name)
    return None


# ---------------------------------------------------------------------------
# SYN-FIX (port cua gen_syn2.m)
# ---------------------------------------------------------------------------
def generate_syn_fix(T=10, n=128, z=3, nb_change=1, avg_degree=16, seed=42):
    """
    Port tung buoc cua Baselines/DYNMOGA/gen_syn2.m.

    - 4 cum co dinh, moi cum n/4 nut.
    - Moi snapshot sinh lai do thi: moi cap (i, j) duoc thu HAI lan (ma tran ngau nhien day du,
      sau do W = W + W'), nen bac trung binh ~= avg_degree va so canh ra ngoai cum ~= z.
      (Ban Python cu chi thu tam giac tren -> bac trung binh chi con ~avg_degree/2.)
    - Tu t >= 2: tron thu tu nut trong moi cum, roi 3 * nb_change nut moi cum chuyen sang
      cum khac (dich vong 1, 2, 3 cum) - dung nhu gen_syn2.m.

    Luu y: bo sinh so ngau nhien khac MATLAB nen do thi khong trung tung canh voi ban .m,
    nhung phan phoi xac suat giong het.

    Tra ve: graphs (list T ma tran n x n), ground_truth (list T mang nhan 0..3)
    """
    rng = np.random.default_rng(seed)
    K = 4
    cs = n // K
    p_out = z / (n * 3.0 / 4.0)
    p_in = (avg_degree / 2.0 - p_out * 3.0 * cs) / (cs - 1.0)
    if p_in < p_out:
        raise ValueError("p_in < p_out: tham so z/avg_degree khong hop le")

    def block_graph():
        W = rng.random((n, n))
        A = (W <= p_out).astype(np.float64)
        for i in range(K):
            sl = slice(i * cs, (i + 1) * cs)
            A[sl, sl] = (W[sl, sl] <= p_in)
        A = ((A + A.T) > 0).astype(np.float64)
        np.fill_diagonal(A, 0.0)
        return A

    cc = np.arange(n).reshape(K, cs).T.copy()  # cot i = danh sach nut cua cum i
    graphs, ground_truth = [], []
    for t in range(T):
        A_block = block_graph()
        if t > 0:
            for i in range(K):
                cc[:, i] = cc[rng.permutation(cs), i]
            s = 0
            for shift in (1, 2, 3):  # cc(i:i+nb-1,[2 3 4 1]) = cc(i:i+nb-1,[1 2 3 4]) ...
                rows = slice(s, s + nb_change)
                cc[rows, :] = np.roll(cc[rows, :], shift, axis=1)
                s += nb_change
        order = np.concatenate([cc[:, i] for i in range(K)])
        A = np.empty_like(A_block)
        A[np.ix_(order, order)] = A_block  # W([cc...],:) = W; W(:,[cc...]) = W
        labels = np.empty(n, dtype=int)
        for i in range(K):
            labels[cc[:, i]] = i
        graphs.append(A)
        ground_truth.append(labels)
    return graphs, ground_truth


# ---------------------------------------------------------------------------
# Birth-Death (tap con da trich san)
# ---------------------------------------------------------------------------
def load_birthdeath_sample(edges_file="birthdeath_sample_edges.csv",
                           labels_file="birthdeath_sample_labels.csv"):
    """
    Doc tap con Birth-Death do prepare_birthdeath.py tao ra.

    Tra ve graphs, ground_truth, k_per_step:
      - ground_truth[t][u] = -1 neu nut u khong ton tai / khong thuoc cong dong duoc chon o
        thoi diem t (bi bo qua khi tinh NMI/NF1).
      - k_per_step[t] = so cong dong that o thoi diem t (thay doi do sinh/chet cong dong).
    """
    ep = find_data_file(edges_file)
    lp = find_data_file(labels_file)
    if ep is None or lp is None:
        raise FileNotFoundError(
            f"Khong tim thay {edges_file} / {labels_file}. Hay chay prepare_birthdeath.py truoc "
            "(hoac upload 2 file nay len Kaggle input).")
    edges = pd.read_csv(ep)
    labels = pd.read_csv(lp)
    n = len(labels)
    time_cols = [c for c in labels.columns if c.startswith("t")]
    graphs, ground_truth, k_per_step = [], [], []
    for ti, col in enumerate(time_cols):
        sub = edges[edges["t"] == ti]
        A = np.zeros((n, n), dtype=np.float64)
        A[sub["u"].values, sub["v"].values] = 1.0
        A[sub["v"].values, sub["u"].values] = 1.0
        np.fill_diagonal(A, 0.0)
        y = labels.sort_values("node")[col].values.astype(int)
        graphs.append(A)
        ground_truth.append(y)
        k_per_step.append(int(len(np.unique(y[y >= 0]))))
    return graphs, ground_truth, k_per_step


# ---------------------------------------------------------------------------
# Flickr (mang thuc, khong co nhan)
# ---------------------------------------------------------------------------
def load_flickr(file_name="flickr_sample.csv", max_nodes=1000, num_snapshots=5, cumulative=True):
    """
    Doc flickr_sample.csv (source,target,weight,time) va chia thanh num_snapshots snapshot
    co so canh moi bang nhau theo thoi gian.

    cumulative=True: snapshot t gom moi quan he ban be da khai bao den het khoang t
    (Flickr la mang "tang truong", quan he khong mat di). Neu chi lay canh moi trong tung
    khoang, phan lon nut bi co lap trong moi snapshot.

    Khong co fallback du lieu gia: neu khong tim thay file thi bao loi.
    """
    path = find_data_file(file_name)
    if path is None:
        raise FileNotFoundError(f"Khong tim thay {file_name} (Datasets/ hoac /kaggle/input).")
    df = pd.read_csv(path)
    df = df[df["source"] != df["target"]]
    active = pd.concat([df["source"], df["target"]]).value_counts().head(max_nodes).index
    df = df[df["source"].isin(active) & df["target"].isin(active)]
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    nodes = np.unique(np.concatenate([df["source"].values, df["target"].values]))
    idx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    u_all = df["source"].map(idx).values
    v_all = df["target"].map(idx).values
    bounds = np.linspace(0, len(df), num_snapshots + 1).astype(int)
    graphs = []
    for t in range(num_snapshots):
        lo = 0 if cumulative else bounds[t]
        hi = bounds[t + 1]
        A = np.zeros((n, n), dtype=np.float64)
        A[u_all[lo:hi], v_all[lo:hi]] = 1.0
        A[v_all[lo:hi], u_all[lo:hi]] = 1.0
        np.fill_diagonal(A, 0.0)
        graphs.append(A)
    return graphs
