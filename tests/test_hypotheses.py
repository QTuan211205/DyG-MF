import numpy as np
import pandas as pd
import pytest

from reproduction.dataset import generate_syn_fix, generate_syn_var
from reproduction.hypotheses import _budget_rule, needed, pick_beta, seu_settings, step_recall, wins


def test_needed_counts_moves_at_t_and_next():
    _, truth = generate_syn_fix(0)
    for t in range(1, 10):
        now = set(np.where(truth[t] != truth[t - 1])[0])
        later = set(np.where(truth[t + 1] != truth[t])[0]) if t < 9 else set()
        assert needed(truth, t) == len(now | later) <= 24
    assert needed(truth, 9) == 12


def test_step_recall_skips_steps_without_moves():
    _, truth = generate_syn_var(0)
    rows = step_recall([np.arange(256)] * 10, truth)
    assert [r["t"] for r in rows] == [1, 2, 3, 4, 6, 7, 8, 9] and all(r["recall"] == 1 for r in rows)
    assert step_recall([np.array([], dtype=int)] * 10, truth)[0]["recall"] == 0


def test_wins_is_paired_and_ties_do_not_count():
    df = pd.DataFrame({"V": list("aaabbb"), "Seed": [1, 2, 3, 3, 2, 1], "NMI": [0.9, 0.5, 0.7, 0.7, 0.6, 0.1]})
    assert wins(df, {"V": "a"}, {"V": "b"}) == 1
    with pytest.raises(ValueError):
        wins(df[:5], {"V": "a"}, {"V": "b"})


def test_pick_beta_prefers_smaller_on_ties():
    assert pick_beta(pd.DataFrame({"beta": [20, 1, 0], "NMI": [0.9, 0.9, 0.5]})) == 1.0


def test_budget_rule_accepts_and_rejects():
    good = pd.DataFrame({"need": [24, 24, 12], "budget": [24, 21, 21], "recall": [1.0, 0.9, 1.0]})
    assert _budget_rule(good)[0]
    assert not _budget_rule(good.assign(recall=[0.99, 0.9, 1.0]))[0]  # du cho ma van sot
    assert not _budget_rule(good.assign(recall=[1.0, 1.0, 1.0]))[0]  # thieu cho ma khong sot


def test_settings_are_unique():
    assert len(seu_settings()) == len(set(seu_settings()))
