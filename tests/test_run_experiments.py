import numpy as np

from reproduction.run_experiments import BIRTH, HARD, METHODS, cluster_counts, params_for, seu_recall

CONFIG = {"r": 32, "beta": 20.0, "alpha": 0.1, "dynamic_frac": 0.16, "br": "subset_c"}


def test_every_dataset_uses_the_same_parameters():
    assert params_for(CONFIG, "SYN-FIX") == params_for(CONFIG, HARD) == CONFIG
    assert params_for(CONFIG, BIRTH) == {**CONFIG, "n_subsets": 10}


def test_main_method_is_the_paper_setting():
    assert METHODS["DyG-MF"] == {}


def test_unlabeled_nodes_are_ignored():
    truth = [np.array([0, 0, 1, -1]), np.array([0, 1, -1, 1])]
    assert cluster_counts(truth) == [2, 2]
    # Nut 1 doi cum, nut 3 moi co nhan, nut 2 mat nhan nen khong tinh.
    assert seu_recall([None, np.array([1])], truth) == 0.5
