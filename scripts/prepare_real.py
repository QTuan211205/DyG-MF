"""
Buoc 2 cua plan docs/superpowers/plans/2026-12-18-real-datasets.md: nhan Louvain, chon 3 mau "cum lien ke",
cat 5 snapshot va kiem tra cau truc, truoc khi chay bat ky mo hinh nao. Chay tren may (do thi thua).

    python scripts/prepare_real.py --out data/real/wiki_elec            # 3 mau A2 (da bo, xem findings E4)
    python scripts/prepare_real.py --full --out data/real/wiki_elec_full  # toan do thi, Louvain resolution 1,0
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from reproduction import real_dataset as rd

RAW = ROOT / "data" / "real" / "raw" / "wikiElec.ElecBs3.txt.gz"
T = 5
LANDMARK_FRAC = 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=str(RAW))
    parser.add_argument("--out", default=str(ROOT / "data" / "real" / "wiki_elec"))
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.full:
        return prepare_full(args.raw, out)

    edges = rd.load_wiki_elec(args.raw)
    G = rd.aggregate_graph(edges)
    labels, resolution, excluded = rd.louvain_labels(G)
    sizes = np.bincount(list(labels.values()))
    samples, tier, info = rd.choose_samples(G, labels, excluded, seeds=range(20), n=3)
    cuts = rd.time_cuts(edges["t"], T)

    summary = {
        "source": Path(args.raw).name, "interactions": len(edges), "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
        "louvain": {"resolution": resolution, "communities": len(sizes), "largest": int(sizes.max()),
                    "excluded": sorted(int(c) for c in excluded)},
        "inter_ratio_full": rd.inter_ratio(G, labels),
        "cuts": [str(pd.Timestamp(c, unit="s")) for c in cuts],
        "tier": tier,
        "seeds": [{k: (float(v) if isinstance(v, float) else v) for k, v in s.items() if k != "nodes"} for s in info],
        "samples": [],
    }
    pd.DataFrame({"node": list(labels), "label": list(labels.values())}).to_csv(out / "labels.csv", index=False)
    all_ks, all_active = [], []
    for i, nodes in enumerate(samples):
        graphs, truth = rd.cut_snapshots(edges, nodes, labels, cuts)
        stats = rd.structure_stats(graphs, truth)
        all_ks += stats["k"]
        all_active += stats["active"]
        seed = next(s["seed"] for s in info if np.array_equal(s["nodes"], nodes))
        summary["samples"].append({"seed": seed, "size": len(nodes), "inter_ratio": rd.inter_ratio(G, labels, nodes), **stats,
                                   "jaccard": [rd.jaccard(nodes, other) for other in samples]})
        # Luu canh theo snapshot (chi so trong mau) de notebook doc lai dung do thi nay.
        rows = [(t, u, v) for t, A in enumerate(graphs) for u, v in zip(*np.nonzero(np.triu(A)))]
        pd.DataFrame(rows, columns=["t", "u", "v"]).to_csv(out / f"sample{i}_edges.csv", index=False)
        pd.DataFrame({"node": nodes, "label": [labels[v] for v in nodes]}).to_csv(out / f"sample{i}_nodes.csv", index=False)

    r = rd.choose_r(all_ks)
    landmarks = [round(LANDMARK_FRAC * a) for a in all_active]
    summary["r"] = r
    summary["r_below_landmarks"] = bool(r < min(landmarks))
    summary["min_landmarks"] = min(landmarks)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "seeds"}, indent=1, ensure_ascii=False))


def prepare_full(raw, out):
    """
    Toan do thi (chot 2026-12-18, truoc khi co diem mo hinh): nhan Louvain modularity chuan (resolution 1,0, khong tran
    co cum), 5 snapshot khong cong don theo phan vi thoi gian. Ghi edges.csv (t,u,v theo chi so nut), nodes.csv, summary.json.
    """
    edges = rd.load_wiki_elec(raw)
    G = rd.aggregate_graph(edges)
    labels, resolution, excluded = rd.louvain_labels(G, max_size=np.inf, resolutions=(1.0,))
    nodes = np.array(sorted(G.nodes()))
    cuts = rd.time_cuts(edges["t"], T)
    graphs, truth = rd.cut_snapshots(edges, nodes, labels, cuts)
    stats = rd.structure_stats(graphs, truth)
    r = rd.choose_r(stats["k"])
    landmarks = [round(LANDMARK_FRAC * a) for a in stats["active"]]
    sizes = np.bincount(list(labels.values()))
    summary = {"source": Path(raw).name, "interactions": len(edges), "nodes": len(nodes), "edges": G.number_of_edges(),
               "louvain": {"resolution": resolution, "communities": len(sizes), "sizes": sorted(map(int, sizes), reverse=True)},
               "inter_ratio_full": rd.inter_ratio(G, labels), "cuts": [str(pd.Timestamp(c, unit="s")) for c in cuts],
               **stats, "r": r, "min_landmarks": min(landmarks), "r_below_landmarks": bool(r < min(landmarks))}
    rows = [(t, u, v) for t, A in enumerate(graphs) for u, v in zip(*np.nonzero(np.triu(A)))]
    pd.DataFrame(rows, columns=["t", "u", "v"]).to_csv(out / "edges.csv", index=False)
    pd.DataFrame({"node": nodes, "label": [labels[v] for v in nodes]}).to_csv(out / "nodes.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "louvain"}, indent=1), "\nlouvain:", summary["louvain"]["communities"],
          "cum, lon nhat", summary["louvain"]["sizes"][:6])


if __name__ == "__main__":
    main()
