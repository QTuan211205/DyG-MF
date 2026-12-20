"""Test hoi quy cho cac bug da biet cua scripts/diagnose_real_nmi.py (AGENTS.md, muc "Bug da biet")."""
import networkx as nx
import numpy as np
import pandas as pd

from scripts import diagnose_real_nmi as diag


def ring_of_cliques(n_cliques=6, size=8):
    G = nx.Graph()
    for c in range(n_cliques):
        nodes = range(c * size, (c + 1) * size)
        G.add_edges_from((a, b) for a in nodes for b in nodes if a < b)
        G.add_edge(c * size, ((c + 1) % n_cliques) * size + 1)
    return G, np.arange(n_cliques * size) // size


def test_gold_stability_runs_louvain_once_per_seed(monkeypatch):
    """Bug 2026-12-19: louvain() duoc goi cho tung nut, chay hang gio tren 7K nut."""
    G, static = ring_of_cliques()
    calls = []
    original = diag.louvain

    def counted(G, seed=0, resolution=1.0):
        calls.append(seed)
        return original(G, seed=seed, resolution=resolution)

    monkeypatch.setattr(diag, "louvain", counted)
    stab = diag.gold_stability(G, static, seeds=range(1, 5))
    assert calls == [1, 2, 3, 4]
    assert all(score > 0.99 for score in stab["NMI_gold_vs_louvain_seed"])


def test_snapshot_checks_find_clean_communities():
    G, static = ring_of_cliques()
    row = diag.snapshot_checks(G, static, seed=0)
    assert row["k"] == 6 and row["NMI_louvain"] > 0.99 and row["Q_gold"] > 0.7
    assert row["largest_share"] == 1 / 6


def test_label_tied_to_time_gives_low_entropy_snapshot():
    """Hien tuong E7: mot cum chiem gan het nut hoat dong thi so cum hieu dung gan 1."""
    stats = diag.label_stats(np.array([0] * 95 + [1] * 5))
    assert stats["largest_share"] == 0.95 and stats["effective_k"] < 1.5


def test_jodie_pages_are_numbered_after_users(tmp_path):
    """User va trang trong file JODIE cung bat dau tu 0; phai doi so trang de hai phia khong trung nut."""
    path = tmp_path / "jodie.csv"
    pd.DataFrame({"user_id": [0, 1, 2, 0], "item_id": [0, 0, 1, 1], "timestamp": [0.0, 1.0, 2.0, 3.0],
                  "state_label": 0, "f": 0.0}).to_csv(path, index=False)
    edges, static, info = diag.load_jodie(path)
    assert info["users"] == 3 and info["items"] == 2 and info["nodes"] == 5
    assert set(edges["v"]) == {3, 4} and edges["t"].tolist() == [0, 1, 3, 4]
