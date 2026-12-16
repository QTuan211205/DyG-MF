from reproduction.run_experiments import HARD, params_for


def test_only_the_hard_level_uses_its_own_beta():
    config = {"r": 32, "beta": 20.0, "alpha": 1.0, "dynamic_frac": 0.2, "beta_hard": 0.0}
    assert params_for(config, "SYN-FIX") == {"r": 32, "beta": 20.0, "alpha": 1.0, "dynamic_frac": 0.2}
    assert params_for(config, HARD)["beta"] == 0.0 and "beta_hard" not in params_for(config, HARD)
