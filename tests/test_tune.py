import json

import pandas as pd

from reproduction import tune
from reproduction.dataset import generate_syn_fix


def _table(scores, **info):
    return pd.DataFrame([{"Setup": "chon r", "Method": "DyG-MF", "Dataset": "SYN-FIX", "r": r, "NMI": v, **info} for r, v in scores.items()])


def test_pick_r_prefers_the_smaller_one_within_the_margin():
    assert tune.pick_r(_table({16: 0.900, 32: 0.904, 48: 0.902})) == 16
    assert tune.pick_r(_table({16: 0.900, 32: 0.910, 48: 0.912})) == 32


def test_pick_r_stays_below_the_number_of_landmarks():
    assert tune.pick_r(_table({32: 0.80, 64: 0.90, 128: 0.95})) == 32


def test_pick_r_ignores_other_methods_setups_and_datasets():
    other = [_table({48: 1.0}, Method="w/o SEU"), _table({48: 1.0}, Setup="tat BR"), _table({48: 1.0}, Dataset="SYN-FIX (gen_syn2)")]
    assert tune.pick_r(pd.concat([_table({32: 0.9, 48: 0.8}), *other])) == 32


def test_tune_keeps_the_paper_values(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "R_GRID", (8,))
    monkeypatch.setattr(tune, "VALIDATION_SEEDS", (100,))
    datasets = {name: lambda s: generate_syn_fix(s, T=2, edges="keep") for name in tune.MAIN}
    config = tune.tune(datasets, tmp_path, n_jobs=1)
    assert config == json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert (config["r"], config["beta"], config["br"], config["dynamic_frac"]) == (8, 20.0, "subset_c", 0.16)
    assert len(pd.read_csv(tmp_path / "tuning.csv")) == 2 * 4 * 2
