import json

import numpy as np
import pandas as pd
import pytest

from reproduction.dataset import generate_syn_fix, generate_syn_var
from reproduction.runlog import data_hash
from scripts import export_pcode_reproduce as exp
from scripts import run_pcode_reproduce as rpr


def test_export_syn_roundtrip_matches_generator_and_hash(tmp_path):
    meta = exp.export_syn(tmp_path, seeds=(0,))
    fix_g, fix_y = generate_syn_fix(0, level="newman", n=128, T=10, edges="regen")
    var_g, var_y = generate_syn_var(0, n=256, level="newman", edges="regen")
    loaded_fix_g, loaded_fix_y = rpr.load_syn_exported(tmp_path, "syn_fix", 0)
    loaded_var_g, loaded_var_y = rpr.load_syn_exported(tmp_path, "syn_var", 0)
    assert meta["syn_fix"]["data_hash"] == data_hash([(fix_g, fix_y)])
    assert meta["syn_var"]["data_hash"] == data_hash([(var_g, var_y)])
    for A1, A2, y1, y2 in zip(fix_g, loaded_fix_g, fix_y, loaded_fix_y):
        assert np.array_equal(A1, A2) and np.array_equal(y1, y2)
    for A1, A2, y1, y2 in zip(var_g, loaded_var_g, var_y, loaded_var_y):
        assert np.array_equal(A1, A2) and np.array_equal(y1, y2)


def _make_tiny_dublin(folder, n=40, k=4):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"node": np.arange(n)}).to_csv(folder / "nodes.csv", index=False)
    agg_rows = []
    snap_rows = []
    rng = np.random.default_rng(0)
    for u in range(n):
        cu = u % k
        for v in range(u + 1, n):
            cv = v % k
            if cu == cv or rng.random() < 0.05:
                agg_rows.append((u, v, 2 if cu == cv else 1))
                for t in range(2):
                    snap_rows.append((t, u, v, 2 if cu == cv else 1))
    pd.DataFrame(agg_rows, columns=["u", "v", "w"]).to_csv(folder / "agg_edges.csv", index=False)
    pd.DataFrame(snap_rows, columns=["t", "u", "v", "w"]).to_csv(folder / "snap_edges.csv", index=False)
    lbl_path = folder / "labels.csv"
    pd.DataFrame({"node": np.arange(n), "label": np.arange(n) % k}).to_csv(lbl_path, index=False)
    return lbl_path


def test_diagnose_dublin_reports_r_below_landmarks(tmp_path):
    dub_dir = tmp_path / "dub"
    lbl_path = _make_tiny_dublin(dub_dir, n=40, k=4)
    info = rpr.diagnose_dublin(dub_dir, lbl_path, tmp_path / "diag.json")
    assert info["N"] == 40 and info["T"] == 2 and info["K_total"] == 4
    assert info["r_choose_r"] == 32 and info["min_landmarks"] == 20
    assert info["r_below_landmarks"] is False
    assert info["gate_status"] == "STOP_R_NOT_BELOW_LANDMARKS"
    assert json.loads((tmp_path / "diag.json").read_text(encoding="utf-8"))["gate_status"] == info["gate_status"]


def test_score_all_computes_verdicts_on_mock_outputs(tmp_path):
    syn_dir = tmp_path / "syn"
    exp.export_syn(syn_dir, seeds=(0, 1, 2, 3, 4))
    py_dir = tmp_path / "py"
    mt_dir = tmp_path / "mt"
    py_dir.mkdir()
    mt_dir.mkdir()

    for prefix in ("syn_fix", "syn_var"):
        for seed in range(5):
            _, truth = rpr.load_syn_exported(syn_dir, prefix, seed)
            noisy = [y.copy() for y in truth]
            noisy[0][: len(noisy[0]) // 4] = (noisy[0][: len(noisy[0]) // 4] + 1) % 4
            rpr._write_pred_csv(py_dir / f"pred_{prefix}_no_seu_s{seed}.csv", truth)
            rpr._write_pred_csv(py_dir / f"pred_{prefix}_full_s{seed}.csv", noisy)
            rpr._write_pred_csv(py_dir / f"pred_{prefix}_no_br_s{seed}.csv", noisy)
            rpr._write_pred_csv(py_dir / f"pred_{prefix}_standard_mf_s{seed}.csv", truth)
            rpr._write_pred_csv(mt_dir / f"pred_{prefix}_s{seed}.csv", noisy)

    ep_rows = []
    for sd in (1, 2, 3):
        for node in range(16):
            tr = node // 4
            ep_rows.append({"Seed": sd, "Mode": "init_p_true", "Node": node, "Truth": tr, "Pred": tr})
            ep_rows.append({"Seed": sd, "Mode": "init_p_rand", "Node": node, "Truth": tr, "Pred": node % 4})
    pd.DataFrame(ep_rows).to_csv(mt_dir / "esp_probe_labels.csv", index=False)

    _, vdf = rpr.score_all(syn_dir, None, None, py_dir, mt_dir, tmp_path / "out")
    status = dict(zip(vdf["Hypothesis"], vdf["Status"]))
    assert status["H-R1"] == "PASS"
    assert status["H-R2"] == "PASS"
    assert status["H-R5"] == "PASS"
    assert "H-R3_standard_mf" in status and "H-R3_dynmoga" in status
    assert (tmp_path / "out" / "summary.md").exists()


def test_pick_value_tie_rules():
    means = {(8,): 0.700, (16,): 0.703, (32,): 0.704}
    assert rpr.pick_value(means, (32,), smallest=True) == (32,)
    assert rpr.pick_value({**means, (32,): 0.60}, (32,), smallest=True) == (8,)
    assert rpr.pick_value({**means, (32,): 0.60}, (32,)) == (16,)
    assert rpr.pick_value({(0.16,): 0.70, (0.20,): 0.705}, (0.16,)) == (0.16,)
    assert rpr.pick_value({(0.16,): 0.70, (0.20,): 0.7051}, (0.16,)) == (0.20,)


def test_tune_syn_reports_r64_but_never_selects_it(tmp_path, monkeypatch):
    def fake_scores(seeds):
        graphs, truth = [np.ones((4, 4))], [np.arange(4)]
        return {("SYN-FIX", 100): (graphs, truth), ("SYN-VAR", 100): (graphs, truth)}

    class FakeModel:
        def __init__(self, r, **_):
            self.r = r

        def fit_predict(self, graphs, ks):
            good = self.r == 64
            return {"labels": [np.arange(4) if good else np.array([0, 0, 1, 1])]}

    monkeypatch.setattr(rpr, "_tune_graphs", fake_scores)
    monkeypatch.setattr(rpr, "DyGMF", FakeModel)
    config = rpr.tune_syn(tmp_path, seeds=(100,))
    table = pd.read_csv(tmp_path / "syn_tuning.csv")
    reference = table[table["r"] == 64]
    assert config == rpr.PHASE2_START
    assert set(reference["Dataset"]) == {"SYN-VAR"} and not reference["Selectable"].any()
    assert json.loads((tmp_path / "config_syn_regen.json").read_text(encoding="utf-8")) == config


def test_landmark_cache_separates_lam(tmp_path):
    lbl_path = _make_tiny_dublin(tmp_path / "dub", n=40, k=4)
    graphs, _ = rpr.load_dublin_weighted(tmp_path / "dub", lbl_path)
    shared = rpr.SharedPreparation()
    for lam in (0.0, 0.5):
        with shared.patched(graphs, 0):
            rpr.DyGMF(r=8, lam=lam, n_iter=1, dtype=np.float32).fit_predict(graphs, [4, 4])
        assert shared.cost(0, lam, 1) > 0
    assert {key for key in shared.marks} == {("marks", 0, lam, t) for lam in (0.0, 0.5) for t in (0, 1)}


def test_run_dublin_override_zero_and_tag(tmp_path):
    lbl_path = _make_tiny_dublin(tmp_path / "dub", n=40, k=4)
    out = tmp_path / "out"
    for tag, lam in (("lam0", 0.0), ("lam05", 0.5)):
        rpr.run_dublin(tmp_path / "dub", lbl_path, out, ["DyG-MF"], [0], r_override=8, overrides={"lam": lam, "n_iter": 2, "n_subsets": 2}, tag=tag)
        table = pd.read_csv(out / f"dublin_scores_{tag}.csv")
        assert set(table["lam"]) == {lam} and set(table["Tag"]) == {tag}
        assert (out / f"pred_dublin_full_{tag}_s0.csv").exists()


def test_score_phase2_verdicts_and_best_tag(tmp_path):
    syn_dir, dub_dir = tmp_path / "syn", tmp_path / "dub"
    syn_dir.mkdir()
    dub_dir.mkdir()

    def row(dataset, method, seed, nmi, **extra):
        return {"Dataset": dataset, "Method": method, "Seed": seed, "Snapshot": 1, "NMI": nmi, "NF1": nmi, "ARI": nmi, "Modularity": 0.5, "Time_s": 1.0, **extra}

    config = {**rpr.PHASE2_START, "dynamic_frac": 0.20}
    (syn_dir / "config_syn_regen.json").write_text(json.dumps(config), encoding="utf-8")
    pd.DataFrame([row(d, m, s, nmi) for d in ("SYN-FIX", "SYN-VAR") for s in range(5)
                  for m, nmi in (("w/o SEU", 0.99), ("DyG-MF (mu=16%)", 0.95), ("DyG-MF (mu=20%)", 0.80))]).to_csv(syn_dir / "syn_scores.csv", index=False)
    pd.DataFrame([row("Dublin 11K", m, 0, nmi) for m, nmi in (("DyG-MF", 0.757), ("w/o SEU", 0.875))]).to_csv(tmp_path / "old.csv", index=False)
    tags = {"r773": 0.75, "r1536": 0.76, "lam0": 0.757, "lam05": 0.757, "beta01": 0.757, "beta100": 0.757, "brsubset": 0.757, "mu20": 0.77, "mu30": 0.80, "mu40": 0.84}
    for tag, nmi in tags.items():
        pd.DataFrame([row("Dublin 11K", "DyG-MF", 0, nmi, Tag=tag)]).to_csv(dub_dir / f"dublin_scores_{tag}.csv", index=False)
    pd.DataFrame([row("Dublin 11K", "w/o SEU", 0, 0.9, Tag="alpha0")]).to_csv(dub_dir / "dublin_scores_alpha0.csv", index=False)
    verdicts = rpr.score_phase2(syn_dir, dub_dir, tmp_path / "old.csv", tmp_path / "out")
    assert dict(zip(verdicts["Hypothesis"], verdicts["Status"])) == {"H-P2-1": "PASS", "H-P2-2": "PASS", "H-P2-3": "PASS"}
    assert "`mu40`" in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")


def test_dublin_override_without_tag_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["run", "--dublin", "--out", str(tmp_path), "--lam", "0"])
    with pytest.raises(SystemExit):
        rpr.main()
