import json

import numpy as np
import pandas as pd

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
