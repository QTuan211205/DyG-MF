import pandas as pd

from reproduction import improve


def _table(gains, seeds=10):
    return pd.DataFrame([{"Dataset": d, "Method": m, "Seed": s, "Noise": 0.0, "NMI": 0.8 + (g if m == "moi" else 0)}
                         for d, g in gains.items() for m in ("moi", "cu") for s in range(seeds)])


def test_a_claim_must_hold_on_every_dataset():
    claims = (("H", "moi", "cu", ("a", "b")),)
    assert improve.check(_table({"a": 0.1, "b": 0.1}), claims)[1] == {"H": True}
    assert improve.check(_table({"a": 0.1, "b": 0.0}), claims)[1] == {"H": False}


def test_claims_use_known_methods_datasets_and_fresh_seeds():
    for part, (datasets, _, methods, seeds) in improve.PARTS.items():
        assert not set(seeds) & set((*range(5), 100, 101, 102, *range(200, 210)))
        for _, better, base, where in improve.CLAIMS[part]:
            assert {better, base} <= set(methods) and set(where) <= set(datasets)
    assert not set(improve.SYN_SEEDS) & set(improve.READOUT_SEEDS)


def test_wide_table_keeps_each_score_under_its_own_label():
    table = _table({"b": 0.1, "a": 0.2})
    shown = improve.wide(table, "NMI", ("moi", "cu"), ("b", "a"))
    assert list(shown.index) == ["moi", "cu"] and list(shown.columns) == ["b", "a"]
    assert shown.round(3).to_numpy().tolist() == [[0.9, 1.0], [0.8, 0.8]]
