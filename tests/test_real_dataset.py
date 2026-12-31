import gzip

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from reproduction import real_dataset as rd


def ring_of_cliques(n_cliques, size, isolated=0):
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


def test_load_dublin_reads_three_and_four_columns_and_skips_comments(tmp_path):
    path = tmp_path / "dublin.edges"
    path.write_text("% header\n# comment\n\n1,2,100\n2 3 1 200\n3 3 300\n", encoding="utf-8")
    edges = rd.load_dublin(path)
    assert list(edges.columns) == ["u", "v", "t"]
    assert edges.values.tolist() == [[1, 2, 100], [2, 3, 200]]


def test_select_dublin_days_picks_largest_days_deterministically():
    t_day1 = 1240913000
    t_day2 = t_day1 + 86400
    t_day3 = t_day2 + 86400
    edges = pd.DataFrame({
        "u": [0, 1, 2, 10, 11, 12, 13, 20, 21],
        "v": [1, 2, 0, 11, 12, 13, 10, 21, 22],
        "t": [t_day1, t_day1 + 1, t_day1 + 2, t_day2, t_day2 + 1, t_day2 + 2, t_day2 + 3, t_day3, t_day3 + 1],
    })
    picked = rd.select_dublin_days(edges, n_days=2)
    assert len(picked) == 2
    assert picked[0][0] == pd.Timestamp(t_day2, unit="s", tz="UTC").strftime("%Y-%m-%d")
    assert picked[1][0] == pd.Timestamp(t_day1, unit="s", tz="UTC").strftime("%Y-%m-%d")


def test_cut_overlapping_snapshots_shares_more_nodes_than_disjoint():
    rows = [(i, i + 1, i * 10) for i in range(10)]
    edges = pd.DataFrame(rows, columns=["u", "v", "t"])
    nodes = np.arange(11)
    labels = {int(v): int(v % 2) for v in nodes}
    cuts = rd.time_cuts(edges["t"], T=5)
    d_graphs, d_truth = rd.cut_snapshots(edges, nodes, labels, cuts)
    o_graphs, o_truth, windows = rd.cut_overlapping_snapshots(edges, nodes, labels, T=5, width=0.40, step=0.15)
    assert len(o_graphs) == 5 and len(windows) == 5
    for A, y in zip(o_graphs, o_truth):
        assert A.dtype == np.uint8 and np.array_equal(A, A.T) and not A.diagonal().any()
        active = A.any(axis=1)
        assert (y[~active] == -1).all() and (y[active] >= 0).all()
    d_new = np.mean(rd.structure_stats(d_graphs, d_truth)["new_share"])
    o_new = np.mean(rd.structure_stats(o_graphs, o_truth)["new_share"])
    assert o_new < d_new


def test_cut_overlapping_snapshots_weighted_accumulates_interactions():
    edges = pd.DataFrame({
        "u": [0, 1, 0, 1, 2],
        "v": [1, 0, 1, 2, 3],
        "t": [0, 1, 2, 3, 4],
    })
    nodes = np.arange(4)
    labels = {0: 0, 1: 0, 2: 1, 3: 1}
    bin_graphs, _ = rd.cut_overlapping_snapshots(edges, nodes, labels, T=1, width=1.0, step=1.0)[:2]
    wt_graphs, wt_truth, _ = rd.cut_overlapping_snapshots(edges, nodes, labels, T=1, width=1.0, step=1.0, weighted=True)
    A_bin, A_wt = bin_graphs[0], wt_graphs[0]
    assert A_bin.dtype == np.uint8 and A_bin[0, 1] == 1 and A_bin[1, 0] == 1
    assert A_wt.dtype == np.float32
    assert np.array_equal(A_wt, A_wt.T) and not A_wt.diagonal().any()
    assert A_wt[0, 1] == 3.0 and A_wt[1, 0] == 3.0
    assert A_wt[1, 2] == 1.0 and A_wt[2, 3] == 1.0
    assert A_wt.sum() == 10.0
    assert (wt_truth[0] >= 0).all()


def test_run_dublin_full_cut_each_day_weighted_accumulates_interactions():
    from scripts.run_dublin_full import cut_each_day
    raw = pd.DataFrame({
        "u": [10, 20, 10, 20],
        "v": [20, 10, 20, 30],
        "t": [100, 101, 102, 103],
    })
    static_nodes = np.array([10, 20, 30])
    labels = np.array([0, 0, 1])
    g_bin, _ = cut_each_day(raw, static_nodes, labels, weighted=False)
    g_wt, _ = cut_each_day(raw, static_nodes, labels, weighted=True)
    assert g_bin[1].dtype == np.uint8 and g_bin[1][0, 1] == 1
    assert g_wt[1].dtype == np.float32
    assert np.array_equal(g_wt[1], g_wt[1].T) and not g_wt[1].diagonal().any()
    assert g_wt[1][0, 1] == 2.0 and g_wt[1][1, 0] == 2.0
    assert g_wt[4][0, 1] == 1.0 and g_wt[4][1, 2] == 1.0
    raw_same_day = pd.DataFrame({
        "u": [10, 20, 10, 20],
        "v": [20, 10, 20, 30],
        "t": [100, 100, 100, 100],
    })
    g_same, _ = cut_each_day(raw_same_day, static_nodes, labels, weighted=True)
    assert g_same[2][0, 1] == 3.0 and g_same[2][1, 0] == 3.0 and g_same[2][1, 2] == 1.0
