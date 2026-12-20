"""
Ve PNG cho tung buoc cua DyG-MF (bo A) va hinh theo dau nut bi SEU bo sot (bo B) tu mot lan chay that.

    python scripts/visualize_steps.py --dataset syn_fix
    python scripts/visualize_steps.py --dataset all --method "DyG-MF" --compare "w/o SEU"
    python scripts/visualize_steps.py --dataset syn_var --method "PPMI, bo t+1" --t 5 --seed 1

Ra: results/figures/steps/<dataset>/<method>[__vs__<compare>]/ gom A*.png, B*.png va meta.json.
Tham so lay tu results/config.json va bang phuong phap cua run_experiments/improve (steps_trace.METHOD_PARAMS).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# OpenBLAS mac dinh dung moi nhan (22 tren may nay): Birth-Death cham 3,4 lan so voi 4 luong. Dat truoc khi import numpy.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import matplotlib.pyplot as plt
import numpy as np

from scripts import steps_figures, steps_trace


def slug(name):
    """Ten thu muc an toan tren Windows; them _p khi ten goc co '+' de 'bo t+1' khong trung 'bo t 1'."""
    s = re.sub(r"_+", "_", re.sub(r"[^a-z0-9]", "_", name.lower())).strip("_")
    return s + "_p" if "+" in name else s


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, type):
        return value.__name__
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def model_params(model):
    """Thuoc tinh cau hinh cua model; bo trang thai (rng, C, H...) va thuoc tinh rieng."""
    state = (np.ndarray, list, dict, np.random.Generator)
    return {k: _jsonable(v) for k, v in vars(model).items() if not k.startswith("_") and not isinstance(v, state)}


def commit_id():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _render(name, draw, folder, skipped):
    try:
        fig = draw()
    except steps_figures.Skip as e:
        skipped[name] = str(e)
        print(f"  bo {name}: {e}")
        return
    _save(fig, folder / f"{name}.png")


def run_one(key, args, config):
    graphs, truth = steps_trace.load_dataset(key, args.seed)
    T = len(graphs)
    if args.t is not None and not 1 <= args.t < T:
        print(f"Loi: --t phai trong [1, {T - 1}] cho {key} (t = 0 chua co SEU va chua co C_(t-1)).")
        return 2
    start = time.perf_counter()
    model = steps_trace.build_model(key, args.method, args.seed, config)
    dataset = steps_trace.DATASETS[key]
    trace = steps_trace.run_trace(graphs, truth, model, dataset, args.method)
    compare = None
    if args.compare:
        other = steps_trace.build_model(key, args.compare, args.seed, config)
        compare = steps_trace.run_trace(graphs, truth, other, dataset, args.compare)
    run_seconds = time.perf_counter() - start

    if args.t is None:
        t, reason = steps_trace.default_snapshot(trace.truth, trace.active, trace.out["dynamic"])
    else:
        t, reason = args.t, "chon bang --t"
    print(f"[{key}] {args.method}{' vs ' + args.compare if args.compare else ''}, seed {args.seed}: t = {t} ({reason})")

    name = slug(args.method) + (f"__vs__{slug(args.compare)}" if args.compare else "")
    folder = Path(args.out) / key / name
    folder.mkdir(parents=True, exist_ok=True)
    skipped = {}
    for fig_name, draw in steps_figures.FIGURES_A.items():
        _render(fig_name, lambda: draw(trace, t), folder, skipped)
    _render("A7_summary", lambda: steps_figures.fig_summary(trace, args.results), folder, skipped)
    nodes = steps_trace.traced_nodes(trace, t)
    if compare is not None:
        for fig_name, draw in steps_figures.FIGURES_B.items():
            _render(fig_name, lambda: draw(trace, compare, t, nodes), folder, skipped)

    meta = {"dataset": dataset, "method": args.method, "compare": args.compare, "seed": args.seed, "t": int(t),
            "t_reason": reason, "params": model_params(model), "traced_nodes": [int(v) for v in nodes],
            "commit": commit_id(), "run_seconds": round(run_seconds, 2), "skipped": skipped}
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  da ghi {folder}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=[*steps_trace.DATASETS, "all"])
    parser.add_argument("--method", default="DyG-MF")
    parser.add_argument("--compare")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--t", type=int)
    parser.add_argument("--out", default=str(ROOT / "results" / "figures" / "steps"))
    parser.add_argument("--results", default=str(ROOT / "results"), help="thu muc CSV cho hinh A7")
    args = parser.parse_args(argv)

    for method in filter(None, (args.method, args.compare)):
        if method not in steps_trace.METHOD_PARAMS:
            print(f"Loi: khong co phuong phap {method!r}. Ten hop le: {', '.join(steps_trace.METHOD_PARAMS)}")
            return 2
    if args.t is not None and args.t < 1:
        print("Loi: --t phai >= 1 (t = 0 chua co SEU va chua co C_(t-1)).")
        return 2
    config = json.loads((ROOT / "results" / "config.json").read_text(encoding="utf-8"))
    keys = list(steps_trace.DATASETS) if args.dataset == "all" else [args.dataset]
    for key in keys:
        code = run_one(key, args, config)
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
