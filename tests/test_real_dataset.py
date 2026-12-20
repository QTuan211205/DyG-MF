import gzip

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from reproduction import real_dataset as rd


def ring_of_cliques(n_cliques, size, isolated=0):
    """Cac clique noi vong bang mot canh; them vai clique rieng le khong noi voi phan con lai."""
    G = nx.Graph()
    for c in range(n_cliques + isolated):
        nodes = range(c * size, (c + 1) * size)
        G.add_edges_from((a, b) for a in nodes for b in nodes if a < b)
        if c < n_cliques:
            G.add_edge(c * size, ((c + 1) % n_cliques) * size + 1)
    return G


def clique_labels(G, size):
    return {v: v // size for v in G}


def test_load_wiki_elec_drops_self_votes_and_bad_years(tmp_path):
    text = ("E\t1\nT\t2005-01-01 00:00:00\nU\t1\tcand\nN\t2\tnom\n"
            "V\t1\t3\t2005-01-01 10:00:00\ta\nV\t1\t1\t2005-01-01 11:00:00\tself\nV\t-1\t4\t2061-01-01 00:00:00\tbad\n")
    path = tmp_path / "elec.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)
    edges = rd.load_wiki_elec(path)
    assert list(edges.columns) == ["u", "v", "t"]
    assert edges[["u", "v"]].values.tolist() == [[3, 1]]


def test_aggregate_graph_merges_repeats_and_drops_self_loops():
    edges = pd.DataFrame({"u": [1, 2, 1, 3], "v": [2, 1, 1, 4], "t": [0, 5, 6, 7]})
    G = rd.aggregate_graph(edges)
    assert sorted(map(sorted, G.edges())) == [[1, 2], [3, 4]]


def test_louvain_finds_cliques():
    G = ring_of_cliques(6, 8)
    labels, resolution, excluded = rd.louvain_labels(G, max_size=100)
    assert resolution == 1.0 and not excluded
    assert len(set(labels.values())) == 6


def test_louvain_raises_resolution_until_no_community_is_too_big():
    labels, resolution, excluded = rd.louvain_labels(nx.complete_graph(30), max_size=10)
    assert resolution > 1.0 and not excluded
    assert max(np.bincount(list(labels.values()))) <= 10


def test_louvain_excludes_communities_still_too_big_at_the_last_resolution(monkeypatch):
    monkeypatch.setattr(rd.nx.community, "louvain_communities", lambda G, resolution, seed: [set(range(30)), {30, 31}])
    G = nx.complete_graph(32)
    labels, resolution, excluded = rd.louvain_labels(G, max_size=10)
    assert resolution == 3.0 and excluded == {labels[0]} and labels[30] not in excluded


def test_sample_keeps_whole_communities_starts_in_giant_component_and_stays_under_cap():
    G = ring_of_cliques(10, 10, isolated=5)
    labels = clique_labels(G, 10)
    for seed in range(10):
        nodes = rd.sample_adjacent_communities(G, labels, seed, low=30, high=55)
        picked = {labels[v] for v in nodes}
        assert all(c < 10 for c in picked)
        assert len(nodes) == 10 * len(picked) <= 55 and len(nodes) == 50
        assert np.array_equal(nodes, rd.sample_adjacent_communities(G, labels, seed, low=30, high=55))


def test_sample_stops_when_no_adjacent_community_is_left():
    G = ring_of_cliques(3, 10)
    labels = clique_labels(G, 10)
    assert len(rd.sample_adjacent_communities(G, labels, 0, low=50, high=100)) == 30


def test_inter_ratio_counts_edges_between_communities():
    G = ring_of_cliques(4, 5)
    labels = clique_labels(G, 5)
    assert rd.inter_ratio(G, labels) == pytest.approx(4 / (4 * 10 + 4))
    assert rd.inter_ratio(G, labels, nodes=range(5)) == 0.0


def test_choose_samples_tier_one_limits_overlap():
    G = ring_of_cliques(30, 10)
    labels = clique_labels(G, 10)
    samples, tier, info = rd.choose_samples(G, labels, set(), seeds=range(20), low=50, high=60, min_ratio=0.0)
    assert tier == 1 and len(samples) == 3
    for i in range(3):
        for j in range(i):
            assert rd.jaccard(samples[i], samples[j]) <= 0.7


def test_choose_samples_falls_back_without_duplicates():
    # Moi mau lay 9/10 cum: hai mau khac nhau co Jaccard 0,8, khong qua duoc bac 1; bac 2 khong nhan mau trung het.
    G = ring_of_cliques(10, 10)
    labels = clique_labels(G, 10)
    samples, tier, info = rd.choose_samples(G, labels, set(), seeds=range(20), low=90, high=90, min_ratio=0.0)
    assert tier == 2 and len(samples) == 3
    for i in range(3):
        for j in range(i):
            assert rd.jaccard(samples[i], samples[j]) < 1.0


def test_time_cuts_and_snapshots_are_clean():
    edges = pd.DataFrame({"u": [0, 1, 0, 2, 3, 0, 1], "v": [1, 0, 1, 3, 2, 3, 2], "t": [1, 2, 3, 10, 11, 20, 21]})
    cuts = rd.time_cuts(edges["t"], T=3)
    assert len(cuts) == 2
    labels = {0: 0, 1: 0, 2: 1, 3: 1}
    graphs, truth = rd.cut_snapshots(edges, np.array([0, 1, 2, 3]), labels, cuts)
    assert len(graphs) == 3
    for A in graphs:
        assert A.dtype == np.uint8 and set(np.unique(A)) <= {0, 1}
        assert np.array_equal(A, A.T) and not A.diagonal().any()
    # Nut khong co canh o snapshot do co nhan -1.
    for A, y in zip(graphs, truth):
        active = A.any(axis=1)
        assert (y[~active] == -1).all() and (y[active] >= 0).all()
    assert graphs[0][0, 1] == 1 and graphs[0][2, 3] == 0


def test_cut_snapshots_keeps_only_edges_inside_the_sample():
    edges = pd.DataFrame({"u": [0, 0], "v": [1, 9], "t": [1, 2]})
    graphs, truth = rd.cut_snapshots(edges, np.array([0, 1]), {0: 0, 1: 0, 9: 1}, np.array([]))
    assert graphs[0].shape == (2, 2) and graphs[0].sum() == 2


def test_structure_stats_reports_new_nodes():
    A0 = np.zeros((4, 4), np.uint8); A0[0, 1] = A0[1, 0] = 1
    A1 = np.zeros((4, 4), np.uint8); A1[0, 2] = A1[2, 0] = 1; A1[1, 3] = A1[3, 1] = 1
    truth = [np.array([0, 0, -1, -1]), np.array([0, 0, 1, 1])]
    stats = rd.structure_stats([A0, A1], truth)
    assert stats["active"] == [2, 4] and stats["new_share"] == [0.5]


@pytest.mark.parametrize("k, r", [(4, 32), (32, 32), (33, 64), (39, 64), (100, 128)])
def test_choose_r_has_a_floor_of_32(k, r):
    assert rd.choose_r([k, 2]) == r
