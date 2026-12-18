"""Doc mang Flickr mau (data/samples/flickr_sample.csv) thanh cac snapshot cong don theo thoi gian. Khong co nhan that."""
import numpy as np
import pandas as pd


def load_flickr(path, max_nodes=1000, num_snapshots=5):
    """
    Lay max_nodes nut co nhieu canh nhat. Flickr chi them canh, va phan lon canh cua file mau mang timestamp
    cua lan crawl dau, nen snapshot 1 = lan crawl dau, cac snapshot sau cong don canh moi theo phan vi thoi gian.
    """
    df = pd.read_csv(path)
    active = pd.concat([df["source"], df["target"]]).value_counts().head(max_nodes).index
    df = df[df["source"].isin(active) & df["target"].isin(active)]
    nodes = np.unique(df[["source", "target"]].to_numpy())
    u, v = np.searchsorted(nodes, df["source"]), np.searchsorted(nodes, df["target"])
    times = df["time"].to_numpy()
    later = np.sort(times[times > times.min()])
    cuts = [times.min()] + [later[int(np.ceil(k * len(later) / (num_snapshots - 1))) - 1] for k in range(1, num_snapshots)]
    graphs = []
    for cut in cuts:
        keep = times <= cut
        A = np.zeros((len(nodes), len(nodes)))
        A[u[keep], v[keep]] = A[v[keep], u[keep]] = 1.0
        np.fill_diagonal(A, 0.0)
        graphs.append(A)
    return graphs
