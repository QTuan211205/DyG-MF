import numpy as np
import pandas as pd


def load_flickr(path, max_nodes=1000, num_snapshots=5):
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


import gzip

import networkx as nx


def load_wiki_elec(path, last_year=2008):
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
    G = nx.Graph()
    G.add_edges_from((u, v) for u, v in zip(edges["u"], edges["v"]) if u != v)
    return G


def louvain_labels(G, max_size=1000, resolutions=(1.0, 1.5, 2.0, 3.0), seed=0):
    for resolution in resolutions:
        communities = sorted(nx.community.louvain_communities(G, resolution=resolution, seed=seed), key=lambda c: (-len(c), min(c)))
        if max(map(len, communities)) <= max_size:
            break
    labels = {v: c for c, members in enumerate(communities) for v in members}
    return labels, resolution, {c for c, members in enumerate(communities) if len(members) > max_size}


def inter_ratio(G, labels, nodes=None):
    H = G if nodes is None else G.subgraph(nodes)
    if H.number_of_edges() == 0:
        return 0.0
    return sum(labels[u] != labels[v] for u, v in H.edges()) / H.number_of_edges()


def jaccard(a, b):
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / len(a | b)


def sample_adjacent_communities(G, labels, seed, low=3500, high=4500, excluded=()):
    excluded = set(excluded)
    members = {}
    for v, c in labels.items():
        members.setdefault(c, []).append(v)
    giant = max(nx.connected_components(G), key=len)
    starts = sorted({labels[v] for v in giant} - excluded)
    rng = np.random.default_rng(seed)
    chosen = {starts[rng.integers(len(starts))]}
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
    return np.quantile(np.asarray(times), np.arange(1, T) / T)


def cut_snapshots(edges, nodes, labels, cuts):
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
    return max(floor, 1 << int(np.ceil(np.log2(max(ks)))))


def load_dublin(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text or text.startswith(("%", "#")):
                continue
            parts = text.replace(",", " ").split()
            u, v = int(parts[0]), int(parts[1])
            t = int(float(parts[2])) if len(parts) == 3 else int(float(parts[3]))
            if u != v:
                rows.append((u, v, t))
    return pd.DataFrame(rows, columns=["u", "v", "t"], dtype=np.int64)


def select_dublin_days(edges, n_days=5):
    days = pd.to_datetime(edges["t"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    counts = []
    for day, group in edges.groupby(days, sort=True):
        node_count = len(np.unique(group[["u", "v"]].to_numpy()))
        counts.append((day, node_count, group.reset_index(drop=True)))
    counts.sort(key=lambda item: (-item[1], item[0]))
    return [(day, group) for day, _, group in counts[:n_days]]


def cut_overlapping_snapshots(edges, nodes, labels, T=5, width=0.40, step=0.15, weighted=False):
    nodes = np.asarray(nodes)
    index = pd.Series(np.arange(len(nodes)), index=nodes)
    inside = edges["u"].isin(index.index) & edges["v"].isin(index.index) & (edges["u"] != edges["v"])
    e = edges[inside]
    t_vals = e["t"].to_numpy()
    u_all, v_all = index[e["u"]].to_numpy(), index[e["v"]].to_numpy()
    static = np.array([labels[x] for x in nodes])
    graphs, truth, windows = [], [], []
    for s in range(T):
        lo = float(np.quantile(t_vals, s * step))
        hi = float(np.quantile(t_vals, min(1.0, s * step + width)))
        keep = (t_vals >= lo) & (t_vals <= hi)
        if weighted:
            A = np.zeros((len(nodes), len(nodes)), np.float32)
            np.add.at(A, (u_all[keep], v_all[keep]), 1.0)
            np.add.at(A, (v_all[keep], u_all[keep]), 1.0)
            np.fill_diagonal(A, 0.0)
        else:
            A = np.zeros((len(nodes), len(nodes)), np.uint8)
            A[u_all[keep], v_all[keep]] = A[v_all[keep], u_all[keep]] = 1
        graphs.append(A)
        truth.append(np.where(A.any(axis=1), static, -1))
        windows.append((lo, hi))
    return graphs, truth, windows
