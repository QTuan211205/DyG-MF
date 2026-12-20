"""
Tim nguyen nhan NMI thap tren du lieu thuc (findings E7). Chi dung nhan, cau truc do thi, Louvain va MF thuong;
khong chinh tham so nao cua DyG-MF theo ket qua nay.

    python scripts/diagnose_real_nmi.py --wiki-elec data/real/wiki_elec_full --jodie data/real/raw/jodie_wikipedia.csv --out results/real/diagnose_nmi

Voi moi bo du lieu:
  1. Nhan trong tung snapshot: so cum co mat, ti le cum lon nhat, entropy.
  2. Tran cau truc: modularity cua nhan vang tren snapshot; NMI(Louvain rieng tung snapshot, nhan vang); NMI(MF thuong, nhan vang).
     Hai cach cat: roi (dang dung) va cong don (snapshot t = moi canh <= t).
  3. Do nhay cua cach chuan hoa NMI (arithmetic, geometric, min, max) tren ket qua MF thuong.
  4. Nhan gan voi giai doan: ti le nut hoat dong cua moi snapshot thuoc tung cum lon.
  5. Do on dinh cua nhan vang tren do thi gop: Louvain seed khac, label propagation, greedy modularity (cham nhat, lam cuoi).
JODIE: nhan = Louvain resolution 1,0 seed 0 tren do thi gop, 5 snapshot theo phan vi thoi gian, nhu wiki-Elec.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score as nmi

from reproduction.models import StandardMF

T = 5


def load_wiki_elec(folder):
    folder = Path(folder)
    edges = pd.read_csv(folder / "edges.csv")
    return edges, pd.read_csv(folder / "nodes.csv")["label"].to_numpy()


def load_jodie(path):
    """User -> trang; trang duoc danh so sau user. Snapshot theo phan vi thoi gian tren moi luot (tinh ca luot lap)."""
    df = pd.read_csv(path, usecols=[0, 1, 2], header=0, names=["user", "item", "time"])
    u = df["user"].to_numpy()
    v = df["item"].to_numpy() + u.max() + 1
    cuts = np.quantile(df["time"].to_numpy(), np.arange(1, T) / T)
    edges = pd.DataFrame({"t": np.searchsorted(cuts, df["time"].to_numpy(), side="right"), "u": u, "v": v})
    G = graph_of(edges)
    labels = louvain(G)
    static = np.full(v.max() + 1, -1)
    for node, c in labels.items():
        static[node] = c
    return edges, static, {"interactions": int(len(df)), "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
                           "users": int(u.max() + 1), "items": int(df["item"].max() + 1), "cuts": cuts.tolist(),
                           "louvain_sizes": sorted(pd.Series(labels).value_counts().tolist(), reverse=True)[:20],
                           "louvain_communities": int(len(set(labels.values())))}


def graph_of(edges):
    G = nx.Graph()
    G.add_edges_from(zip(edges["u"].to_numpy(), edges["v"].to_numpy()))
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    return G


def louvain(G, seed=0, resolution=1.0):
    return {v: c for c, m in enumerate(nx.community.louvain_communities(G, resolution=resolution, seed=seed)) for v in m}


def label_stats(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    H = float(-(p * np.log2(p)).sum())
    return {"labels": int(len(counts)), "largest_share": float(p.max()), "entropy_bits": H, "effective_k": float(2 ** H)}


def modularity(G, nodes, label_of):
    groups = {}
    for v in nodes:
        groups.setdefault(label_of[v], set()).add(v)
    return float(nx.community.modularity(G, groups.values()))


def mf_labels(G, nodes, k, seed):
    """MF thuong tren ma tran dac chi gom cac nut co canh o snapshot nay."""
    index = {v: i for i, v in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for a, b in G.edges():
        A[index[a], index[b]] = A[index[b], index[a]] = 1.0
    return np.asarray(StandardMF(seed=seed).fit_predict([A], [k])["labels"][0])


def snapshot_checks(G, static, seed):
    nodes = np.array(sorted(G.nodes()))
    y = static[nodes]
    k = int(len(np.unique(y)))
    lv = louvain(G)
    pred_lv = np.array([lv[v] for v in nodes])
    pred_mf = mf_labels(G, nodes, k, seed)
    return {"active": int(len(nodes)), "edges": G.number_of_edges(), "k": k, **label_stats(y),
            "Q_gold": modularity(G, nodes, {v: static[v] for v in nodes}),
            "Q_louvain": modularity(G, nodes, lv), "louvain_k": int(len(set(pred_lv))),
            "NMI_louvain": float(nmi(y, pred_lv)),
            "Q_mf": modularity(G, nodes, dict(zip(nodes, pred_mf))),
            "NMI_mf": float(nmi(y, pred_mf)),
            "NMI_mf_by_norm": {m: float(nmi(y, pred_mf, average_method=m)) for m in ("arithmetic", "geometric", "min", "max")}}


def diagnose(name, edges, static, seed, out):
    edges = edges[static[edges["u"]] >= 0]
    report, start = {}, time.perf_counter()
    active = [np.unique(edges.loc[edges["t"] == t, ["u", "v"]].to_numpy()) for t in range(T)]
    seen = np.zeros(len(static), bool)
    report["new_share"] = []
    for a in active:
        report["new_share"].append(float((~seen[a]).mean()))
        seen[a] = True
    big = [int(c) for c in pd.Series(static[static >= 0]).value_counts().index[:4]]
    report["share_of_active_by_community"] = [{str(c): float((static[a] == c).mean()) for c in big} for a in active]
    print(name, "ti le nut moi", np.round(report["new_share"], 3).tolist())
    print(name, "ti le nut hoat dong theo 4 cum lon nhat\n", pd.DataFrame(report["share_of_active_by_community"]).round(3).to_string(), flush=True)

    for scheme, cumulative in (("disjoint", False), ("cumulative", True)):
        rows = []
        for t in range(T):
            G = graph_of(edges[edges["t"] <= t] if cumulative else edges[edges["t"] == t])
            rows.append(snapshot_checks(G, static, seed))
            print(name, scheme, f"t{t}", {k: round(v, 3) for k, v in rows[-1].items() if not isinstance(v, dict)},
                  f"{time.perf_counter() - start:.0f}s", flush=True)
        report[scheme] = rows
        Path(out, f"{name}.json").write_text(json.dumps(report, indent=1))

    G_all = graph_of(edges)
    report["gold_stability"] = gold_stability(G_all, static)
    Path(out, f"{name}.json").write_text(json.dumps(report, indent=1))
    print(name, "on dinh nhan", json.dumps(report["gold_stability"]), f"{time.perf_counter() - start:.0f}s", flush=True)
    report["gold_stability"].update(greedy_check(G_all, static))
    Path(out, f"{name}.json").write_text(json.dumps(report, indent=1))
    print(name, "greedy modularity", report["gold_stability"]["NMI_gold_vs_greedy_modularity"],
          f"{time.perf_counter() - start:.0f}s", flush=True)


def gold_stability(G, static, seeds=range(1, 5)):
    """
    NMI giua nhan vang va phan hoach khac tren do thi gop. Moi seed chay Louvain dung MOT lan
    (ban dau goi louvain() cho tung nut: 7K nut x 4 seed, chay hang gio; tests/test_diagnose_real_nmi.py).
    """
    nodes = np.array(sorted(G.nodes()))
    gold = static[nodes]
    stab = {"gold": label_stats(gold), "Q_gold": modularity(G, nodes, {v: static[v] for v in nodes}), "NMI_gold_vs_louvain_seed": []}
    for s in seeds:
        part = louvain(G, seed=s)
        stab["NMI_gold_vs_louvain_seed"].append(float(nmi(gold, np.array([part[v] for v in nodes]))))
    lpa = {v: c for c, m in enumerate(nx.community.asyn_lpa_communities(G, seed=0)) for v in m}
    stab["NMI_gold_vs_label_propagation"] = float(nmi(gold, np.array([lpa[v] for v in nodes])))
    stab["Q_label_propagation"] = modularity(G, nodes, lpa)
    return stab


def greedy_check(G, static):
    """Greedy modularity (cham nhat, chay sau cung)."""
    nodes = np.array(sorted(G.nodes()))
    greedy = {v: c for c, m in enumerate(nx.community.greedy_modularity_communities(G)) for v in m}
    return {"NMI_gold_vs_greedy_modularity": float(nmi(static[nodes], np.array([greedy[v] for v in nodes]))),
            "Q_greedy_modularity": modularity(G, nodes, greedy)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wiki-elec")
    parser.add_argument("--jodie")
    parser.add_argument("--out", default=str(ROOT / "results" / "real" / "diagnose_nmi"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.jodie:
        edges, static, info = load_jodie(args.jodie)
        print("jodie", json.dumps(info), flush=True)
        Path(args.out, "jodie_data.json").write_text(json.dumps(info, indent=1))
        diagnose("jodie", edges, static, args.seed, args.out)
    if args.wiki_elec:
        edges, static = load_wiki_elec(args.wiki_elec)
        diagnose("wiki_elec", edges, static, args.seed, args.out)


if __name__ == "__main__":
    main()
