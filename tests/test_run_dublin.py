import numpy as np
import pandas as pd

from reproduction import dygmf
from reproduction.dataset import generate_syn_fix
from scripts import run_dublin as runner


def small_graph_with_isolated():
    graphs, truth = generate_syn_fix(100, T=3, edges="keep")
    graphs = [A.astype(np.uint8) for A in graphs]
    graphs[0][:8] = 0
    graphs[0][:, :8] = 0
    truth = [np.where(A.any(axis=1), y, -1) for A, y in zip(graphs, truth)]
    return graphs, truth


def test_run_dublin_ablation_and_noise(tmp_path, monkeypatch):
    graphs, truth = small_graph_with_isolated()
    monkeypatch.setattr(runner, "load", lambda folder: (graphs, truth))
    monkeypatch.setattr(runner, "PARAMS", {**runner.PARAMS, "r": 8})
    original = dygmf.read_clusters
    runner.run_suite(
        tmp_path, tmp_path / "out", task="all", days=["2009-07-15"],
        modes=["disjoint"], methods=["DyG-MF", "w/o BR", "MF thuong"],
        noise_levels=[0.0, 0.3], seeds=[0],
    )
    assert dygmf.read_clusters is original
    ablation = pd.read_csv(tmp_path / "out" / "ablation.csv")
    noise = pd.read_csv(tmp_path / "out" / "noise.csv")
    assert set(ablation["Method"]) == {"DyG-MF", "w/o BR", runner.KMEANS_ROW, "MF thuong"}
    assert set(noise["Noise"]) == {0.0, 0.3}
    assert list(ablation["Method"]).count(runner.KMEANS_ROW) == 3
    assert (ablation["Active"].iloc[0] == len(graphs[0]) - 8)
    assert (noise[noise["Noise"] == 0.3]["Active"].iloc[0] == len(graphs[0]) - 8)
