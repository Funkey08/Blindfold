import json

import pandas as pd

from blindfold.cli import main
from tests.conftest import TOY_ROWS


def write_toy_csv(path):
    df = pd.DataFrame(TOY_ROWS, columns=["row", "patient", "a", "b", "split"])
    df["y"] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    df.to_csv(path, index=False)
    return path


def build_toy(tmp_path):
    csv = write_toy_csv(tmp_path / "toy.csv")
    store = tmp_path / "toy.rl"
    code = main([
        "build", "csv", str(csv), "--id", "row", "--entity", "patient", "--label", "y",
        "--split-column", "split", "--out", str(store),
    ])
    assert code == 0
    return store


def test_build_csv_then_audit_reports_direct_and_transitive_leaks(tmp_path, capsys):
    store = build_toy(tmp_path)
    capsys.readouterr()
    assert main(["audit", "--store", str(store)]) == 0
    out = capsys.readouterr().out
    assert "leaking" in out and "4 of 6 test rows" in out
    assert "transitive" in out


def test_audit_json_is_machine_readable(tmp_path, capsys):
    store = build_toy(tmp_path)
    capsys.readouterr()
    main(["audit", "--store", str(store), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["leaking"] == 4 and report["transitive"] == 1


def test_audit_can_fail_when_leaks_exist(tmp_path):
    store = build_toy(tmp_path)
    assert main(["audit", "--store", str(store), "--fail-on-leak"]) == 1


def test_explain_prints_the_path(tmp_path, capsys):
    store = build_toy(tmp_path)
    capsys.readouterr()
    assert main(["explain", "r7", "--store", str(store)]) == 0
    out = capsys.readouterr().out
    assert "row r7 (test) -> patient P5 -> row r8 (test)" in out
    assert "row r9 (train)" in out


def test_fix_writes_a_split_and_verifies_it_on_a_copy(tmp_path, capsys):
    store = build_toy(tmp_path)
    before = store.read_bytes()
    out_csv = tmp_path / "split.csv"
    capsys.readouterr()
    assert main(["fix", "--store", str(store), "--out", str(out_csv), "--test-size", "0.4"]) == 0
    assert "0 test rows can reach the training set" in capsys.readouterr().out
    assert set(pd.read_csv(out_csv)["split"]) <= {"train", "test"}
    assert store.read_bytes() == before


def test_fix_creates_the_output_directory(tmp_path):
    store = build_toy(tmp_path)
    out_csv = tmp_path / "nested" / "split.csv"
    assert main(["fix", "--store", str(store), "--out", str(out_csv)]) == 0
    assert out_csv.exists()


def test_a_missing_store_explains_how_to_build_one(tmp_path, capsys):
    assert main(["audit", "--store", str(tmp_path / "missing.rl")]) == 2
    assert "blindfold build" in capsys.readouterr().err


def test_build_diabetes_uses_an_already_downloaded_csv(tmp_path, capsys):
    from tests.test_diabetes import HEADER, ROWS

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "diabetic_data.csv").write_text("\r\n".join([HEADER, *ROWS]) + "\r\n")
    store = tmp_path / "diabetes.rl"
    assert main(["build", "diabetes", "--raw", str(raw), "--out", str(store)]) == 0
    assert store.exists()


MEMO = ["--id", "row", "--entity", "group", "--label", "y"]
FAST = ["--max-iter", "40", "--learning-rate", "0.3"]


def build_memo(tmp_path):
    from tests.test_evaluate import memorizable

    df, _ = memorizable(big_groups=10, singletons=100)
    csv = tmp_path / "memo.csv"
    df.to_csv(csv, index=False)
    store = tmp_path / "memo.rl"
    assert main(["build", "csv", str(csv), *MEMO, "--out", str(store)]) == 0
    return csv, store


def test_evaluate_csv_writes_a_results_file(tmp_path, capsys):
    csv, store = build_memo(tmp_path)
    out = tmp_path / "results" / "memo.json"
    capsys.readouterr()
    code = main([
        "evaluate", "csv", str(csv), *MEMO, "--store", str(store),
        "--seeds", "2", "--out", str(out), *FAST,
    ])
    assert code == 0
    report = json.loads(out.read_text())
    assert report["seeds"] == 2
    assert report["dataset"] == "memo"
    assert report["model"]["params"]["max_iter"] == 40
    printed = capsys.readouterr().out
    assert "random row split" in printed and "leak-free split" in printed


def test_evaluate_refuses_a_store_built_from_other_data(tmp_path, capsys):
    csv, _ = build_memo(tmp_path)
    toy_store = build_toy(tmp_path)
    code = main([
        "evaluate", "csv", str(csv), *MEMO, "--store", str(toy_store),
        "--out", str(tmp_path / "x.json"), *FAST,
    ])
    assert code == 2
    assert "different data" in capsys.readouterr().err
