import csv
import hashlib

import numpy as np
import pandas as pd
import pytest

from reproduction import run_experiments, runlog
from reproduction.dataset import generate_syn_fix
from reproduction.dygmf import DyGMF


def test_file_hash_ignores_crlf(tmp_path):
    """Bug 2026-12-19: git autocrlf tren may doi LF thanh CRLF, nen hash so voi ban Kaggle (LF) lech du noi dung giong nhau."""
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert runlog.file_hash(lf) == runlog.file_hash(crlf)
    assert runlog.file_hash(lf) == hashlib.sha256(b"a = 1\nb = 2\n").hexdigest()


def test_data_hash_identifies_the_graphs_not_the_dtype():
    graphs, truth = generate_syn_fix(0, T=2)
    same = runlog.data_hash([([A.astype(np.uint8) for A in graphs], truth)])
    other = [y.copy() for y in truth]
    other[1][0] += 1
    assert runlog.data_hash([(graphs, truth)]) == same
    assert len({same, runlog.data_hash([(graphs, other)]), runlog.data_hash([generate_syn_fix(1, T=2)])}) == 3


def test_describe_model_reports_the_parameters_that_take_effect():
    full = runlog.describe_model(DyGMF(beta=20.0, alpha=0.1, dynamic_frac=0.16))
    assert (full["beta"], full["alpha"], full["mu"], full["BR"]) == (20.0, 0.0, 0.16, "subset")
    no_seu = runlog.describe_model(DyGMF(beta=20.0, alpha=0.1, variant="no_seu"))
    assert (no_seu["alpha"], no_seu["mu"]) == (0.1, 1.0)
    no_br = runlog.describe_model(DyGMF(beta=20.0, variant="no_br"))
    assert (no_br["beta"], no_br["BR"]) == (0.0, "tat")
    assert runlog.describe_model(DyGMF(variant="no_tsmf"))["landmark_frac"] == 1.0


def test_describe_model_shows_options_that_differ_from_the_paper():
    assert runlog.describe_model(DyGMF())["Variant"] == "full"
    changed = runlog.describe_model(DyGMF(seu_space="ppmi", seu_window=(-1, 0), init="compact"))["Variant"]
    assert changed == "full; seu_space=ppmi; seu_window=(-1, 0); init=compact"
    assert runlog.describe_model(DyGMF(variant="oracle_seu", seu_space="ppmi"))["Variant"] == "oracle_seu"
    assert runlog.describe_model(DyGMF(variant="prev_seu"))["Variant"] == "prev_seu"
    assert runlog.describe_model(DyGMF(variant="prev_seu", seu_space="ppmi", readout="kmeans"))["Variant"] == "prev_seu; seu_space=ppmi; readout=kmeans"


def test_append_never_changes_existing_rows_and_rejects_other_columns(tmp_path):
    path = tmp_path / "runs.csv"
    runlog.append([{"Version": "a", "Note": "x, y"}], path)
    before = path.read_bytes()
    runlog.append([{"Version": "b"}], path)
    assert path.read_bytes().startswith(before)
    assert [row["Version"] for row in csv.DictReader(path.open(encoding="utf-8"))] == ["a", "b"]
    with pytest.raises(ValueError):
        runlog.append([{"Khong co": 1}], path)
    path.write_text("cot khac\n", encoding="utf-8")
    with pytest.raises(ValueError):
        runlog.append([{"Version": "c"}], path)


def test_birthdeath_split_is_read_from_the_sample_not_guessed(tmp_path):
    assert "seed cat 0" in runlog.birthdeath_split()
    assert "khong ro" in runlog.birthdeath_split(tmp_path / "missing.json")


def test_every_dataset_has_a_source_note():
    assert set(run_experiments.DATA_NOTES) == set(run_experiments.DATASETS)


def test_log_run_writes_one_row_per_dataset_and_method(tmp_path):
    config = {"r": 32, "beta": 0.1, "alpha": 0.1, "dynamic_frac": 0.16, "br": "subset_c"}
    rows = [{"Dataset": "SYN-FIX", "Method": m, "Seed": s, "Snapshot": t, "NMI": 0.5 + 0.1 * s, "NF1": 0.5, "ARI": 0.5, "Time_s": 1.0 + t}
            for m in ("DyG-MF", "w/o SEU", "MF thuong") for s in (0, 1) for t in (0, 1)]
    table = pd.DataFrame(rows)
    path = tmp_path / "runs.csv"
    run_experiments.log_run(config, table[table.Method != "MF thuong"], table[table.Method == "MF thuong"], "thu", "ghi chu", path)
    out = pd.read_csv(path)
    assert list(out["Method"]) == ["DyG-MF", "w/o SEU", "MF thuong"] and set(out["Version"]) == {"thu"}
    first = out.iloc[0]
    assert (first["NMI_mean"], first["Step_s"], first["mu"], first["N"]) == (55.0, 2.0, 0.16, 128)
    assert "giu canh" in first["Split"]
