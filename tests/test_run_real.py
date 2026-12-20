import numpy as np
import pandas as pd
import pytest

from reproduction import dygmf
from reproduction.dataset import generate_syn_fix
from scripts import run_real as runner


def small_dynamic_graph():
    """SYN-FIX nho, them nut moi o snapshot sau de co ca nut moi lan nut da gap."""
    graphs, truth = generate_syn_fix(100, T=3, edges="keep")
    graphs = [A.astype(np.uint8) for A in graphs]
    graphs[0][:10] = 0
    graphs[0][:, :10] = 0
    truth = [np.where(A.any(axis=1), y, -1) for A, y in zip(graphs, truth)]
    return graphs, truth


@pytest.mark.parametrize("method", list(runner.METHODS))
def test_every_method_runs_and_writes_scores(method, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "load", lambda folder: small_dynamic_graph())
    monkeypatch.setattr(runner, "PARAMS", {**runner.PARAMS, "n_subsets": 2})
    monkeypatch.setattr(runner, "choose_r", lambda ks: 16)
    original = dygmf.read_clusters
    table = runner.run("khong dung", method, 1, tmp_path)
    saved = pd.read_csv(tmp_path / f"{runner.FILES[method]}_s1.csv")
    assert len(saved) == len(table)
    main = saved[saved["Method"] == method]
    assert list(main["Snapshot"]) == [0, 1, 2] and (saved["Seed"] == 1).all()
    assert main["NMI"].max() > 0.9 and main["Modularity"].notna().all()
    assert main["New"].iloc[1] == 10 and main["NMI_new"].notna().iloc[1] and main["NMI_seen"].notna().iloc[1]
    assert dygmf.read_clusters is original
    if method == "w/o BR":
        assert list(saved["Method"]).count(runner.KMEANS_ROW) == 3
    if method not in ("MF thuong", "w/o SEU"):
        assert main["New_selected"].between(0, 1).iloc[1]
    if method != "MF thuong":
        assert capsys.readouterr().out.count("NMI ") >= 3


def test_load_reads_edges_and_marks_inactive_nodes(tmp_path):
    pd.DataFrame({"t": [0, 1], "u": [0, 1], "v": [1, 2]}).to_csv(tmp_path / "edges.csv", index=False)
    pd.DataFrame({"node": [10, 11, 12], "label": [0, 0, 1]}).to_csv(tmp_path / "nodes.csv", index=False)
    graphs, truth = runner.load(tmp_path)
    assert len(graphs) == 2 and np.array_equal(graphs[0], graphs[0].T)
    assert truth[0].tolist() == [0, 0, -1] and truth[1].tolist() == [-1, 0, 1]
