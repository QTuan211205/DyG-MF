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


# ---------------------------------------------------------------------------
# Du lieu thuc co nhan Louvain va mau "cum lien ke" (plan docs/superpowers/plans/2026-12-18-real-datasets.md).
# Moi quy tac o day duoc chot truoc khi chay mo hinh; khong chinh theo diem.

import gzip

import networkx as nx


def load_wiki_elec(path, last_year=2008):
    """Canh nguoi bau -> ung vien cua wikiElec.ElecBs3. Bo phieu tu bau va cac luot co nam sai (sau last_year)."""
    rows, candidate = [], None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            part = line.rstrip("\n").split("\t")
            if part[0] == "U":
                candidate = int(part[1])
            elif part[0] == "V":
                rows.append((int(part[2]), candidate, part[3]))
    edges = pd.DataFrame(rows, columns=["u", "v", "time"])
    time = pd.to_datetime(edges.pop("time"), errors="coerce")
    keep = time.notna() & (time.dt.year <= last_year) & (edges["u"] != edges["v"])
    edges = edges[keep].reset_index(drop=True)
    edges["t"] = (time[keep].reset_index(drop=True) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    return edges


def aggregate_graph(edges):
    """Do thi gop moi thoi diem: vo huong, khong trong so, bo khuyen va canh lap."""
    G = nx.Graph()
    G.add_edges_from((u, v) for u, v in zip(edges["u"], edges["v"]) if u != v)
    return G


def louvain_labels(G, max_size=1000, resolutions=(1.0, 1.5, 2.0, 3.0), seed=0):
    """
    Nhan tinh = Louvain tren do thi gop (thay DYNMOGA cua paper, cung toi da modularity).
    Tang resolution den khi khong cum nao qua max_size; o muc cuoi van qua thi loai cum do khoi viec lay mau.
    Tra ve (nhan theo nut, resolution da dung, tap nhan bi loai).
    """
    for resolution in resolutions:
        communities = sorted(nx.community.louvain_communities(G, resolution=resolution, seed=seed), key=lambda c: (-len(c), min(c)))
        if max(map(len, communities)) <= max_size:
            break
    labels = {v: c for c, members in enumerate(communities) for v in members}
    return labels, resolution, {c for c, members in enumerate(communities) if len(members) > max_size}


def inter_ratio(G, labels, nodes=None):
    """Ti le canh noi hai cum khac nhau, tren do thi con sinh boi nodes (mac dinh toan do thi)."""
    H = G if nodes is None else G.subgraph(nodes)
    if H.number_of_edges() == 0:
        return 0.0
    return sum(labels[u] != labels[v] for u, v in H.edges()) / H.number_of_edges()


def jaccard(a, b):
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / len(a | b)


def sample_adjacent_communities(G, labels, seed, low=3500, high=4500, excluded=()):
    """
    Mau A2: bat dau tu mot cum ngau nhien trong thanh phan lien thong lon nhat, moi lan them cum co nhieu canh noi
    nhat sang phan da chon (hoa: cum nho hon, roi thu tu ngau nhien theo seed), chi xet cum co it nhat 1 canh noi. Dung khi cum
    tiep theo lam vuot high hoac het cum ke. Tra ve cac nut da chon (sap xep); mau duoi low la khong hop le.
    """
    excluded = set(excluded)
    members = {}
    for v, c in labels.items():
        members.setdefault(c, []).append(v)
    giant = max(nx.connected_components(G), key=len)
    starts = sorted({labels[v] for v in giant} - excluded)
    rng = np.random.default_rng(seed)
    chosen = {starts[rng.integers(len(starts))]}
    # Pha hoa ngau nhien theo seed: pha hoa bang nhan keo moi seed ve cung mot vung.
    priority = dict(zip(sorted(members), rng.permutation(len(members))))
    size = len(members[next(iter(chosen))])
    links = {}
    for c in chosen:
        for v in members[c]:
            for w in G[v]:
                links[labels[w]] = links.get(labels[w], 0) + 1
    while True:
        options = [c for c, n in links.items() if n > 0 and c not in chosen and c not in excluded]
        if not options:
            break
        best = min(options, key=lambda c: (-links[c], len(members[c]), priority[c]))
        if size + len(members[best]) > high:
            break
        chosen.add(best)
        size += len(members[best])
        for v in members[best]:
            for w in G[v]:
                links[labels[w]] = links.get(labels[w], 0) + 1
    return np.sort(np.array([v for c in chosen for v in members[c]]))


def _greedy_distinct(pool, n):
    """Bac 2 va 3: mau dau co ti le canh giua cum cao nhat, moi mau sau co Jaccard lon nhat voi cac mau da nhan nho nhat; bo mau trung het."""
    pool = sorted(pool, key=lambda s: (-s["ratio"], s["seed"]))
    taken = []
    while pool and len(taken) < n:
        if not taken:
            pick = pool[0]
        else:
            worst = [max(jaccard(s["nodes"], t["nodes"]) for t in taken) for s in pool]
            order = sorted(range(len(pool)), key=lambda i: (worst[i], pool[i]["seed"]))
            if worst[order[0]] >= 1.0:
                break
            pick = pool[order[0]]
        taken.append(pick)
        pool = [s for s in pool if s is not pick]
    return taken


def choose_samples(G, labels, excluded, seeds=range(20), n=3, low=3500, high=4500, min_ratio=0.8, max_jaccard=0.7):
    """
    Chon n mau theo ba bac (plan, phan "Chon 3 mau"). Tra ve (danh sach mang nut, bac da dung, thong tin moi seed).
    Bac 1: ti le canh giua cum >= min_ratio * ti le toan do thi va Jaccard <= max_jaccard, xet seed theo thu tu.
    Bac 2: bo gioi han Jaccard. Bac 3: bo ca nguong ti le. Bac 2 va 3 khong nhan mau trung het.
    """
    full = inter_ratio(G, labels)
    info = []
    for seed in seeds:
        nodes = sample_adjacent_communities(G, labels, seed, low, high, excluded)
        info.append({"seed": seed, "nodes": nodes, "size": len(nodes), "ratio": inter_ratio(G, labels, nodes),
                     "valid": low <= len(nodes) <= high})
    valid = [s for s in info if s["valid"]]
    strong = [s for s in valid if s["ratio"] >= min_ratio * full]
    taken = []
    for s in strong:
        if all(jaccard(s["nodes"], t["nodes"]) <= max_jaccard for t in taken):
            taken.append(s)
        if len(taken) == n:
            return [s["nodes"] for s in taken], 1, info
    taken = _greedy_distinct(strong, n)
    if len(taken) == n:
        return [s["nodes"] for s in taken], 2, info
    return [s["nodes"] for s in _greedy_distinct(valid, n)], 3, info


def time_cuts(times, T=5):
    """T-1 moc thoi gian: phan vi deu tren danh sach canh (tinh ca canh lap), dung chung cho moi mau."""
    return np.quantile(np.asarray(times), np.arange(1, T) / T)


def cut_snapshots(edges, nodes, labels, cuts):
    """
    Snapshot khong cong don: canh co thoi diem t thuoc doan searchsorted(cuts, t, 'right'). Chi giu canh trong mau,
    bo khuyen, gop canh lap, doi xung. Nhan that: nhan tinh cua nut, -1 neu nut khong co canh o snapshot do.
    """
    nodes = np.asarray(nodes)
    index = pd.Series(np.arange(len(nodes)), index=nodes)
    inside = edges["u"].isin(index.index) & edges["v"].isin(index.index) & (edges["u"] != edges["v"])
    e = edges[inside]
    step = np.searchsorted(np.asarray(cuts), e["t"].to_numpy(), side="right")
    u, v = index[e["u"]].to_numpy(), index[e["v"]].to_numpy()
    static = np.array([labels[x] for x in nodes])
    graphs, truth = [], []
    for t in range(len(cuts) + 1):
        A = np.zeros((len(nodes), len(nodes)), np.uint8)
        A[u[step == t], v[step == t]] = A[v[step == t], u[step == t]] = 1
        graphs.append(A)
        truth.append(np.where(A.any(axis=1), static, -1))
    return graphs, truth


def structure_stats(graphs, truth):
    """Kiem tra truoc khi chay mo hinh: nut co canh, ti le nut moi moi buoc, bac trung binh, ti le canh giua cum."""
    active = [A.any(axis=1) for A in graphs]
    stats = {"active": [int(a.sum()) for a in active],
             "new_share": [float((a & ~p).sum() / a.sum()) for p, a in zip(active, active[1:])],
             "mean_degree": [float(A.sum() / max(a.sum(), 1)) for A, a in zip(graphs, active)],
             "inter_ratio": []}
    for A, y in zip(graphs, truth):
        u, v = np.nonzero(np.triu(A))
        stats["inter_ratio"].append(float((y[u] != y[v]).mean()) if len(u) else 0.0)
    stats["k"] = [int(len(np.unique(y[y >= 0]))) for y in truth]
    return stats


def choose_r(ks, floor=32):
    """r = max(floor, luy thua 2 nho nhat >= k lon nhat)."""
    return max(floor, 1 << int(np.ceil(np.log2(max(ks)))))
