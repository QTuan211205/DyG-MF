import numpy as np

from reproduction.run_experiments import BIRTH, HARD, HARD_REGEN, METHODS, cluster_counts, params_for, seu_recall

CONFIG = {"r": 32, "beta": 20.0, "alpha": 1.0, "dynamic_frac": 0.16, "beta_hard": 0.0, "beta_birth": 1.0}


def test_each_dataset_gets_its_own_beta():
    assert params_for(CONFIG, "SYN-FIX") == {"r": 32, "beta": 20.0, "alpha": 1.0, "dynamic_frac": 0.16}
    assert params_for(CONFIG, HARD)["beta"] == params_for(CONFIG, HARD_REGEN)["beta"] == 0.0
    assert params_for(CONFIG, BIRTH)["beta"] == 1.0 and params_for(CONFIG, BIRTH)["n_subsets"] == 10


def test_main_method_is_the_paper_setting():
    assert METHODS["DyG-MF"] == {}


def test_unlabeled_nodes_are_ignored():
    truth = [np.array([0, 0, 1, -1]), np.array([0, 1, -1, 1])]
    assert cluster_counts(truth) == [2, 2]
    # Nut 1 doi cum, nut 3 moi co nhan, nut 2 mat nhan nen khong tinh.
    assert seu_recall([None, np.array([1])], truth) == 0.5
