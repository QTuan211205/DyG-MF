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
DUBLIN_RAW = ROOT / "data" / "real" / "raw" / "dublin" / "ia-contacts_dublin.edges"
T = 5
LANDMARK_FRAC = 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw")
    parser.add_argument("--out")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--dublin", action="store_true")
    parser.add_argument("--days", type=int, default=5)
    args = parser.parse_args()
    if args.dublin:
        raw = args.raw or str(DUBLIN_RAW)
        out = Path(args.out or ROOT / "data" / "real" / "dublin_days")
        out.mkdir(parents=True, exist_ok=True)
        return prepare_dublin(raw, out, n_days=args.days)
    raw = args.raw or str(RAW)
    out = Path(args.out or ROOT / "data" / "real" / "wiki_elec")
    out.mkdir(parents=True, exist_ok=True)
    if args.full:
        return prepare_full(raw, out)

    edges = rd.load_wiki_elec(raw)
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


def _write_snapshots(folder, nodes, labels, graphs, truth, extra):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [(t, int(u), int(v)) for t, A in enumerate(graphs) for u, v in zip(*np.nonzero(np.triu(A)))]
    pd.DataFrame(rows, columns=["t", "u", "v"]).to_csv(folder / "edges.csv", index=False)
    pd.DataFrame({"node": nodes, "label": [labels[int(v)] for v in nodes]}).to_csv(folder / "nodes.csv", index=False)
    stats = rd.structure_stats(graphs, truth)
    landmarks = [round(LANDMARK_FRAC * a) for a in stats["active"]]
    info = {**extra, **stats, "min_landmarks": min(landmarks)}
    (folder / "summary.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return stats, landmarks


def _prepare_one_day(raw, out, day, sub):
    G = rd.aggregate_graph(sub)
    labels, resolution, _ = rd.louvain_labels(G, max_size=np.inf, resolutions=(1.0,))
    nodes = np.array(sorted(G.nodes()))
    sizes = np.bincount(list(labels.values()))
    cuts = rd.time_cuts(sub["t"].to_numpy(), T)
    disjoint_graphs, disjoint_truth = rd.cut_snapshots(sub, nodes, labels, cuts)
    overlap_graphs, overlap_truth, windows = rd.cut_overlapping_snapshots(sub, nodes, labels, T=T)
    base = {
        "source": Path(raw).name, "day": day, "interactions": int(len(sub)), "nodes": len(nodes),
        "edges": G.number_of_edges(), "inter_ratio_full": rd.inter_ratio(G, labels),
        "louvain": {"resolution": resolution, "communities": len(sizes), "sizes": sorted(map(int, sizes), reverse=True)},
    }
    d_stats, d_marks = _write_snapshots(
        out / day / "disjoint", nodes, labels, disjoint_graphs, disjoint_truth,
        {**base, "mode": "disjoint", "cuts": [str(pd.Timestamp(c, unit="s", tz="UTC")) for c in cuts]},
    )
    o_stats, o_marks = _write_snapshots(
        out / day / "overlap", nodes, labels, overlap_graphs, overlap_truth,
        {**base, "mode": "overlap", "width": 0.40, "step": 0.15,
         "windows": [[str(pd.Timestamp(lo, unit="s", tz="UTC")), str(pd.Timestamp(hi, unit="s", tz="UTC"))] for lo, hi in windows]},
    )
    day_summary = {"day": day, "nodes": len(nodes), "edges": G.number_of_edges(),
                   "communities": len(sizes), "disjoint": d_stats, "overlap": o_stats}
    return day_summary, d_stats["k"] + o_stats["k"], d_marks + o_marks


def prepare_dublin(raw, out, n_days=5):
    edges = rd.load_dublin(raw)
    selected = rd.select_dublin_days(edges, n_days)
    all_ks, all_landmarks, day_summaries = [], [], []
    for day, sub in selected:
        day_summary, ks, marks = _prepare_one_day(raw, out, day, sub)
        all_ks += ks
        all_landmarks += marks
        day_summaries.append(day_summary)
    r = rd.choose_r(all_ks, floor=16)
    summary = {
        "source": Path(raw).name, "days": [d["day"] for d in day_summaries],
        "r": r, "max_k": int(max(all_ks)), "min_landmarks": int(min(all_landmarks)),
        "r_below_landmarks": bool(r < min(all_landmarks)), "details": day_summaries,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=1))
    return summary


if __name__ == "__main__":
    main()
