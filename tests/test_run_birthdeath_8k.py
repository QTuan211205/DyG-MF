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
    assert list(table["Snapshot"]) == [0, 1, 2] and table["NMI"].iloc[0] > 0.9
    assert dygmf.read_clusters is original
    if method != "MF thuong":
        assert capsys.readouterr().out.count("NMI ") >= 3
