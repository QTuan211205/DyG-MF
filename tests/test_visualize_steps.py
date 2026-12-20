import json
import re
from pathlib import Path

import numpy as np
import pytest

from reproduction.dataset import generate_syn_fix
from reproduction.dygmf import DyGMF
import matplotlib.pyplot as plt

from scripts import steps_figures, steps_trace, visualize_steps

ROOT = Path(__file__).resolve().parents[1]
DRIFT_METHODS = ["DyG-MF", "Eq. 14 chuan hoa", "SEU so voi t-1", "Eq. 14 tren PPMI", "PPMI, bo t+1", "DyG-MF, gon", "w/o TSMF"]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def small_graph():
    """SYN-FIX 64 nut, 4 snapshot, giu canh; 6 nut khong co canh o snapshot 0 de di qua nhanh `active`."""
    graphs, truth = generate_syn_fix(0, n=64, T=4, edges="keep")
    graphs = [A.copy() for A in graphs]
    graphs[0][:6] = 0
    graphs[0][:, :6] = 0
    truth = [np.where(A.any(axis=1), y, -1) for A, y in zip(graphs, truth)]
    return graphs, truth


@pytest.mark.parametrize("method", DRIFT_METHODS)
def test_recompute_matches_model(method):
    """
    Test nay ton tai vi scripts/steps_trace.py chep logic cua DyGMF.fit_predict (prepare() va phan chon SEU).
    Fail nghia la model da doi: sua steps_trace.py cho khop, khong sua test cho qua.
    """
    graphs, truth = small_graph()
    model = DyGMF(seed=0, r=16, n_iter=2, n_subsets=2, **steps_trace.METHOD_PARAMS[method])
    tr = steps_trace.run_trace(graphs, truth, model)
    for t in range(len(graphs)):
        assert np.array_equal(tr.landmarks[t], tr.out["landmarks"][t])
        if t > 0 and tr.scores[t] is not None:
            chosen = steps_trace.selected_from_scores(tr.scores[t], tr.active[t], model.dynamic_frac)
            assert np.array_equal(chosen, tr.out["dynamic"][t])
    if model.variant in steps_trace.SCORE_VARIANTS:
        assert all(s is not None for s in tr.scores[1:])


def test_method_params_cover_both_tables_without_mf():
    assert "MF thuong" not in steps_trace.METHOD_PARAMS
    assert {"DyG-MF", "w/o SEU", "PPMI, bo t+1", "SEU so voi t-1", "w/o BR"} <= set(steps_trace.METHOD_PARAMS)


def test_moved_nodes_ignore_unlabeled_and_isolated():
    truth = [np.array([0, 0, 1, -1, 1]), np.array([1, 0, 1, 0, -1])]
    active = [np.arange(5), np.array([0, 1, 2, 3])]
    assert steps_trace.moved_nodes(truth, active, 1).tolist() == [0]


def test_default_snapshot_picks_most_missed_then_earliest():
    truth = [np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])]
    active = [np.arange(4)] * 4
    dynamic = [np.arange(4), np.array([0, 1, 2]), np.array([0, 1]), np.array([0, 1])]
    t, reason = steps_trace.default_snapshot(truth, active, dynamic)
    assert t == 2 and "2" in reason


def test_default_snapshot_without_misses_is_one():
    truth = [np.array([0, 1])] * 3
    assert steps_trace.default_snapshot(truth, [np.arange(2)] * 3, [np.arange(2)] * 3)[0] == 1


def test_wrong_nodes_uses_best_matching():
    assert steps_trace.wrong_nodes(np.array([0, 0, 1, 1, -1]), np.array([5, 5, 9, 5, 9])).tolist() == [3]


def test_reconstruction_error_is_relative():
    graphs, truth = small_graph()
    tr = steps_trace.run_trace(graphs, truth, DyGMF(seed=0, r=16, n_iter=2))
    M00, approx, err = steps_trace.landmark_reconstruction(tr, 1)
    assert M00.shape == approx.shape == (len(tr.out["landmarks"][1]),) * 2 and 0 <= err


def test_unknown_method_lists_valid_names():
    with pytest.raises(KeyError, match="DyG-MF"):
        steps_trace.build_model("syn_fix", "khong co", 0, {"r": 16})


@pytest.fixture(scope="module")
def traces():
    graphs, truth = small_graph()

    def run(method):
        model = DyGMF(seed=0, r=16, n_iter=2, **steps_trace.METHOD_PARAMS[method])
        return steps_trace.run_trace(graphs, truth, model, "SYN-FIX", method)

    return {m: run(m) for m in ("DyG-MF", "w/o SEU", "w/o BR", "w/o TSMF")}


@pytest.mark.parametrize("name", list(steps_figures.FIGURES_A))
def test_every_a_figure_renders(traces, name):
    fig = steps_figures.FIGURES_A[name](traces["DyG-MF"], 1)
    assert fig.axes


def test_seu_skipped_without_seu(traces):
    with pytest.raises(steps_figures.Skip):
        steps_figures.fig_seu(traces["w/o SEU"], 1)


@pytest.mark.parametrize("method", ["w/o BR", "w/o TSMF"])
def test_br_and_landmarks_render_for_ablations(traces, method):
    assert steps_figures.fig_br(traces[method], 1).axes
    assert steps_figures.fig_landmarks(traces[method], 1).axes


def test_label_colors_stable_across_snapshots():
    truth = [np.array([0, 1, -1]), np.array([0, 7, 1])]
    colors = steps_figures.label_colors(truth)
    assert set(colors) == {-1, 0, 1, 7} and len(set(colors.values())) == 4


def test_large_graph_uses_heatmap(traces, monkeypatch):
    monkeypatch.setattr(steps_figures, "NODE_LINK_MAX", 10)
    for name in ("A0_input", "A2_landmarks", "A5_br", "A6_readout"):
        assert steps_figures.FIGURES_A[name](traces["DyG-MF"], 1).axes


@pytest.mark.parametrize("name", list(steps_figures.FIGURES_B))
def test_every_b_figure_renders(traces, name):
    tr, cmp = traces["DyG-MF"], traces["w/o SEU"]
    assert steps_figures.FIGURES_B[name](tr, cmp, 1, np.array([0, 1])).axes


def test_b_without_traced_nodes_only_errors(traces):
    tr, cmp, empty = traces["DyG-MF"], traces["w/o SEU"], np.array([], dtype=int)
    with pytest.raises(steps_figures.Skip):
        steps_figures.FIGURES_B["B1_seu_trace"](tr, cmp, 1, empty)
    assert steps_figures.FIGURES_B["B4_errors"](tr, cmp, 1, empty).axes


def test_readout_trace_table_for_large_graph(traces, monkeypatch):
    monkeypatch.setattr(steps_figures, "NODE_LINK_MAX", 10)
    tr, cmp = traces["DyG-MF"], traces["w/o SEU"]
    assert steps_figures.FIGURES_B["B3_readout_trace"](tr, cmp, 1, np.array([0, 1])).axes


def test_summary_reads_existing_csv(traces):
    assert steps_figures.fig_summary(traces["DyG-MF"], ROOT / "results").axes


def test_summary_skips_unknown_method(traces, tmp_path):
    with pytest.raises(steps_figures.Skip):
        steps_figures.fig_summary(traces["DyG-MF"], tmp_path)


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(steps_trace, "load_dataset", lambda key, seed: small_graph())
    build = steps_trace.build_model
    monkeypatch.setattr(steps_trace, "build_model", lambda *a, **k: build(*a, **{**k, "r": 16, "n_iter": 2}))


def test_smoke_writes_pngs_and_meta(fast, tmp_path):
    assert visualize_steps.main(["--dataset", "syn_fix", "--method", "w/o SEU", "--out", str(tmp_path)]) == 0
    folder = tmp_path / "syn_fix" / "w_o_seu"
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert "A3_seu" in meta["skipped"] and not (folder / "A3_seu.png").exists()
    assert (folder / "A0_input.png").exists() and meta["seed"] == 0 and meta["t"] >= 1


def test_compare_adds_b_figures(fast, tmp_path):
    assert visualize_steps.main(["--dataset", "syn_fix", "--compare", "w/o SEU", "--out", str(tmp_path)]) == 0
    folder = tmp_path / "syn_fix" / "dyg_mf__vs__w_o_seu"
    assert (folder / "B4_errors.png").exists()


def test_last_snapshot_renders(fast, tmp_path):
    assert visualize_steps.main(["--dataset", "syn_fix", "--t", "3", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "syn_fix" / "dyg_mf" / "A0_input.png").exists()


def test_t_zero_rejected(fast, tmp_path, capsys):
    assert visualize_steps.main(["--dataset", "syn_fix", "--t", "0", "--out", str(tmp_path)]) == 2
    assert not any(tmp_path.rglob("*.png"))


def test_unknown_method_rejected(fast, tmp_path, capsys):
    assert visualize_steps.main(["--dataset", "syn_fix", "--method", "khong co", "--out", str(tmp_path)]) == 2
    assert "DyG-MF" in capsys.readouterr().out


def test_slug_is_safe_and_unique():
    names = list(steps_trace.METHOD_PARAMS)
    slugs = [visualize_steps.slug(n) for n in names]
    assert len(set(slugs)) == len(names)
    assert all(re.fullmatch(r"[a-z0-9_]+", s) for s in slugs)
    assert visualize_steps.slug("PPMI, bo t+1") == "ppmi_bo_t_1_p"
