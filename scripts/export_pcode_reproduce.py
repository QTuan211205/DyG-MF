import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from reproduction.dataset import generate_syn_fix, generate_syn_var
from reproduction.real_dataset import load_dublin
from reproduction.runlog import data_hash, file_hash

DAY = 86400
T_DUBLIN = 5
WIDTH = 0.40
STEP = 0.15


def _write_syn_dataset(out_dir, prefix, generator, seeds, meta_extra):
    out_dir.mkdir(parents=True, exist_ok=True)
    all_sets = []
    for seed in seeds:
        graphs, truth = generator(seed)
        all_sets.append((graphs, truth))
        rows = []
        for t, A in enumerate(graphs):
            u, v = np.nonzero(np.triu(A, 1))
            rows.extend((t, int(a), int(b)) for a, b in zip(u, v))
        pd.DataFrame(rows, columns=["t", "u", "v"]).to_csv(out_dir / f"{prefix}_s{seed}_edges.csv", index=False)
        truth_df = pd.DataFrame({"node": np.arange(len(truth[0]), dtype=int)})
        for t, y in enumerate(truth):
            truth_df[f"t{t}"] = np.asarray(y, dtype=int)
        truth_df.to_csv(out_dir / f"{prefix}_s{seed}_truth.csv", index=False)
    return {
        **meta_extra,
        "seeds": list(seeds),
        "data_hash": data_hash(all_sets),
        "N": int(len(all_sets[0][0][0])),
        "T": int(len(all_sets[0][0])),
        "avg_edges_per_snap": float(np.mean([np.count_nonzero(A) / 2 for graphs, _ in all_sets for A in graphs])),
    }


def export_syn(out_dir, seeds=(0, 1, 2, 3, 4)):
    out_dir = Path(out_dir)
    fix_meta = _write_syn_dataset(
        out_dir,
        "syn_fix",
        lambda s: generate_syn_fix(s, level="newman", n=128, T=10, edges="regen"),
        seeds,
        {"name": "SYN-FIX", "level": "newman", "edges": "regen", "k_range": [4, 4]},
    )
    var_meta = _write_syn_dataset(
        out_dir,
        "syn_var",
        lambda s: generate_syn_var(s, n=256, level="newman", edges="regen"),
        seeds,
        {"name": "SYN-VAR", "level": "newman", "edges": "regen", "k_range": [4, 8]},
    )
    meta = {"syn_fix": fix_meta, "syn_var": var_meta}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return meta


def _resolve_dublin_raw():
    direct = ROOT / "data" / "real" / "raw" / "dublin" / "ia-contacts_dublin.edges"
    if direct.exists():
        return direct
    archive_path = ROOT / "data" / "real" / "raw" / "ia-contacts_dublin.zip"
    if not archive_path.exists():
        raise FileNotFoundError(f"Missing raw Dublin file: {direct} and {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".edges"))
        return Path(archive.extract(name, archive_path.parent / "dublin_raw"))


def export_dublin_weighted(out_dir, raw_path=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_file = Path(raw_path) if raw_path is not None else _resolve_dublin_raw()
    raw = load_dublin(raw_file)
    static_nodes = np.unique(raw[["u", "v"]].to_numpy())
    static_nodes.sort()
    n = len(static_nodes)
    u = np.searchsorted(static_nodes, raw["u"].to_numpy())
    v = np.searchsorted(static_nodes, raw["v"].to_numpy())
    u_min = np.minimum(u, v)
    v_max = np.maximum(u, v)

    agg_df = (
        pd.DataFrame({"u": u_min, "v": v_max})
        .groupby(["u", "v"], as_index=False)
        .size()
        .rename(columns={"size": "w"})
    )
    agg_path = out_dir / "agg_edges.csv"
    agg_df.to_csv(agg_path, index=False)

    rank = raw["t"].groupby(raw["t"] // DAY).rank(pct=True).to_numpy()
    snap_parts = []
    active_counts = []
    active_masks = []
    for s in range(T_DUBLIN):
        keep = (rank >= s * STEP) & (rank <= s * STEP + WIDTH)
        part = (
            pd.DataFrame({"u": u_min[keep], "v": v_max[keep]})
            .groupby(["u", "v"], as_index=False)
            .size()
            .rename(columns={"size": "w"})
        )
        part.insert(0, "t", s)
        snap_parts.append(part)
        mask = np.zeros(n, dtype=bool)
        if len(part):
            mask[part["u"].to_numpy()] = True
            mask[part["v"].to_numpy()] = True
        active_masks.append(mask)
        active_counts.append(int(mask.sum()))

    snap_df = pd.concat(snap_parts, ignore_index=True)
    snap_path = out_dir / "snap_edges.csv"
    snap_df.to_csv(snap_path, index=False)
    nodes_path = out_dir / "nodes.csv"
    pd.DataFrame({"node": static_nodes.astype(np.int64)}).to_csv(nodes_path, index=False)

    au = agg_df["u"].to_numpy()
    av = agg_df["v"].to_numpy()
    aw = agg_df["w"].to_numpy(dtype=np.float64)
    A_agg = csr_matrix((np.concatenate([aw, aw]), (np.concatenate([au, av]), np.concatenate([av, au]))), shape=(n, n))
    n_cc, cc_labels = connected_components(A_agg, directed=False)
    cc_sizes = np.bincount(cc_labels)
    new_share = [float((a & ~p).sum() / max(a.sum(), 1)) for p, a in zip(active_masks, active_masks[1:])]

    meta = {
        "source": raw_file.name,
        "N": int(n),
        "T": int(T_DUBLIN),
        "width": WIDTH,
        "step": STEP,
        "day_seconds": DAY,
        "weighted": True,
        "interactions": int(len(raw)),
        "agg_unique_edges": int(len(agg_df)),
        "agg_weight_sum": int(agg_df["w"].sum()),
        "snap_unique_edges_total": int(len(snap_df)),
        "snap_weight_sum_total": int(snap_df["w"].sum()),
        "n_connected_components": int(n_cc),
        "largest_cc": int(cc_sizes.max()),
        "active": active_counts,
        "new_share": new_share,
        "agg_edges_hash": file_hash(agg_path),
        "snap_edges_hash": file_hash(snap_path),
        "nodes_hash": file_hash(nodes_path),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return meta


def main():
    base = ROOT / "data" / "pcode_reproduce"
    syn_meta = export_syn(base / "syn")
    dublin_meta = export_dublin_weighted(base / "dublin_11k_weighted")
    print(json.dumps({"syn": syn_meta, "dublin_11k_weighted": dublin_meta}, indent=2))


if __name__ == "__main__":
    main()
