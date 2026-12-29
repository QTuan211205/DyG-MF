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
    stats = diag.label_stats(np.array([0] * 95 + [1] * 5))
    assert stats["largest_share"] == 0.95 and stats["effective_k"] < 1.5


def test_jodie_pages_are_numbered_after_users(tmp_path):
    path = tmp_path / "jodie.csv"
    pd.DataFrame({"user_id": [0, 1, 2, 0], "item_id": [0, 0, 1, 1], "timestamp": [0.0, 1.0, 2.0, 3.0],
                  "state_label": 0, "f": 0.0}).to_csv(path, index=False)
    edges, static, info = diag.load_jodie(path)
    assert info["users"] == 3 and info["items"] == 2 and info["nodes"] == 5
    assert set(edges["v"]) == {3, 4} and edges["t"].tolist() == [0, 1, 3, 4]


def test_load_dublin_full_and_disjoint_only_diagnose(tmp_path):
    lines = []
    t0 = 1240913000
    for day in range(2):
        base = day * 10
        for i in range(6):
            for j in range(i + 1, 6):
                lines.append(f"{base + i} {base + j} {t0 + day * 86400 + i * 10 + j}")
    path = tmp_path / "dublin.edges"
    path.write_text("\n".join(lines), encoding="utf-8")
    edges, static, info = diag.load_dublin_full(path)
    assert info["nodes"] == 12 and info["connected_components"] == 2 and info["largest_cc"] == 6
    out = tmp_path / "out"
    out.mkdir()
    diag.diagnose("dublin_full", edges, static, seed=0, out=out, schemes=(("disjoint", False),))
    saved = pd.read_json(out / "dublin_full.json", typ="series")
    assert "disjoint" in saved and "cumulative" not in saved
