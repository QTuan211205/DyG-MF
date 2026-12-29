import numpy as np
import pandas as pd
import pytest

from reproduction import dygmf
from reproduction.dataset import generate_syn_fix
from scripts import run_birthdeath_8k as runner


@pytest.mark.parametrize("method", list(runner.METHODS))
def test_every_method_runs_and_writes_its_scores(method, tmp_path, monkeypatch, capsys):
    graphs, truth = generate_syn_fix(100, T=3, edges="keep")
    monkeypatch.setattr(runner, "load", lambda folder: ([A.astype(np.uint8) for A in graphs], truth))
    monkeypatch.setattr(runner, "PARAMS", {**runner.PARAMS, "r": 16, "n_subsets": 2})
    original = dygmf.read_clusters
    runner.run("khong dung", method, tmp_path)
    table = pd.read_csv(tmp_path / f"{runner.FILES[method]}.csv")
    main = table[table["Method"] == method]
    assert list(main["Snapshot"]) == [0, 1, 2] and main["NMI"].iloc[0] > 0.9
    assert dygmf.read_clusters is original
    if method != "MF thuong":
        assert capsys.readouterr().out.count("NMI ") >= 3
    if method == "w/o BR":
        assert list(table["Method"]).count(runner.KMEANS_ROW) == 3


def test_noise_flag_writes_noise_file_and_keeps_isolated_nodes(tmp_path, monkeypatch):
    graphs, truth = generate_syn_fix(100, T=3, edges="keep")
    graphs = [A.astype(np.uint8) for A in graphs]
    graphs[0][:10] = 0
    graphs[0][:, :10] = 0
    truth = [np.where(A.any(axis=1), y, -1) for A, y in zip(graphs, truth)]
    monkeypatch.setattr(runner, "load", lambda folder: (graphs, truth))
    monkeypatch.setattr(runner, "PARAMS", {**runner.PARAMS, "r": 16, "n_subsets": 2})
    runner.run("khong dung", "w/o BR", tmp_path, noise=0.3, noise_seed=7)
    table = pd.read_csv(tmp_path / "no_br_noise30.csv")
    assert (table["Noise"] == 0.3).all()
    assert list(table["Method"]).count(runner.KMEANS_ROW) == 3
    data = np.load(tmp_path / "no_br_noise30_labels.npz")
    assert (data["labels"][0, :10] == -1).all()
