import numpy as np
import pandas as pd

from reproduction import dygmf, landmarks
from reproduction.dataset import generate_syn_fix
from reproduction.dygmf import DyGMF
from reproduction.models import compute_ppmi
from scripts import run_dublin_full as runner


def small_graphs():
    graphs, truth = generate_syn_fix(100, T=3, edges="keep")
    graphs = [A.astype(np.uint8) for A in graphs]
    graphs[0][:8] = 0
    graphs[0][:, :8] = 0
    return graphs, [np.where(A.any(axis=1), y, -1) for A, y in zip(graphs, truth)]


def test_ppmi_on_active_matches_full_matrix():
    A = small_graphs()[0][0]
    np.testing.assert_allclose(runner.ppmi_on_active(A), compute_ppmi(A.astype(np.float64)), atol=1e-5)


def test_shared_preparation_keeps_model_output():
    graphs, truth = small_graphs()
    ks = [len(np.unique(y[y >= 0])) for y in truth]
    original = dygmf.compute_ppmi, dygmf.select_landmarks, landmarks.KMeans
    shared = runner.SharedPreparation()
    for name in ("DyG-MF", "w/o SEU", "w/o TSMF", "PPMI, bo t+1"):
        options = {**runner.PARAMS, "r": 8, "n_subsets": 2, "n_iter": 5, **runner.METHODS[name]}
        plain = DyGMF(**options).fit_predict(graphs, ks)
        with shared.patched(graphs, 0.0, 0):
            fast = DyGMF(**options).fit_predict(graphs, ks)
        for key in ("landmarks", "dynamic", "labels"):
            for a, b in zip(plain[key], fast[key]):
                np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(plain["C"][-1], fast["C"][-1], atol=1e-3)
    assert (dygmf.compute_ppmi, dygmf.select_landmarks, landmarks.KMeans) == original
    assert len(shared.ppmi) == len(shared.marks) == 3


def test_cut_each_day_keeps_days_apart_and_overlaps_windows():
    day = runner.DAY
    raw = pd.DataFrame({"u": [0, 0, 1, 1, 2] * 2, "v": [1, 2, 2, 0, 1] * 2, "t": [*range(5), *range(day, day + 5)]})
    raw.loc[5:, ["u", "v"]] += 3
    graphs, truth = runner.cut_each_day(raw, np.arange(6), np.array([0, 0, 0, 1, 1, 1]))
    assert len(graphs) == runner.T
    for A, y in zip(graphs, truth):
        assert not A[:3, 3:].any()
        assert A[:3].any() and A[3:].any()
        np.testing.assert_array_equal(y >= 0, A.any(axis=1))


def test_run_saves_scores_and_stops_on_time(tmp_path):
    graphs, truth = small_graphs()
    params = {**runner.PARAMS, "r": 8, "n_subsets": 2, "n_iter": 2}
    table = runner.run(graphs, truth, tmp_path, [0], 1.0, params)
    saved = pd.read_csv(tmp_path / "scores.csv")
    assert len(saved) == len(table)
    assert set(saved["Method"]) == {*runner.METHODS, runner.KMEANS_ROW, *runner.ORACLE_ROWS}
    assert (saved.loc[saved["Method"].isin(runner.METHODS), "Time_s"] > 0).all()
    stopped = runner.run(graphs, truth, tmp_path, [0], 0.0, params)
    assert set(stopped["Method"]) == set(runner.ORACLE_ROWS)


def test_plan_runs_noisy_core_of_first_seed_first():
    jobs = runner.plan([0, 1])
    assert jobs[:len(runner.CORE)] == [(0.30, 0, m) for m in runner.CORE]
    assert len(jobs) == len(set(jobs)) == 2 * 2 * len(runner.METHODS)


def test_done_jobs_reads_finished_methods(tmp_path):
    rows = [{"Noise": 0.3, "Seed": 1, "Method": "DyG-MF"}, {"Noise": 0.0, "Seed": 0, "Method": "Louvain"},
            {"Noise": 0.3, "Seed": 1, "Method": runner.KMEANS_ROW}]
    pd.DataFrame(rows).to_csv(tmp_path / "old.csv", index=False)
    assert runner.done_jobs(tmp_path / "old.csv") == {(0.30, 1, "DyG-MF")}
    assert runner.done_jobs(None) == set()


def test_run_skips_done_jobs_and_other_noise(tmp_path):
    graphs, truth = small_graphs()
    params = {**runner.PARAMS, "r": 8, "n_subsets": 2, "n_iter": 2}
    done = {(0.0, 0, m) for m in runner.METHODS if m != "MF thuong"}
    table = runner.run(graphs, truth, tmp_path, [0], 1.0, params, (0.0,), done)
    models = table[table["Method"].isin(runner.METHODS)]
    assert set(models["Method"]) == {"MF thuong"}
    assert set(table["Noise"]) == {0.0}
