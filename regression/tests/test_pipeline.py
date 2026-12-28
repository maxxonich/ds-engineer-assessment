"""Tests run on synthetic data with the same structure, so they don't need the CSVs."""
import json
import logging
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import pytest

from features import SELECTED, build_features, candidate_features
from models import cross_validate, make_model, rmse, split_holdout
from tune import N_TRIALS, on_bounds, space
from validation import ContractError, domain_violations, leakage_check, validate, validate_target

ROOT = Path(__file__).resolve().parents[1]


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    data = {str(i): rng.uniform(0, 15, n) for i in range(53)}
    k = rng.integers(0, 100, n)
    sign = rng.choice([-1, 1], n)
    data["6"] = sign * np.sqrt(k)
    data["7"] = rng.random(n)
    data["8"] = (sign > 0).astype(int)
    df = pd.DataFrame(data)
    df["target"] = k + df["7"]
    return df


def test_selected_features():
    df = synthetic(50)
    X = build_features(df)
    assert list(X.columns) == SELECTED
    np.testing.assert_allclose(X["sq_6"] + X["7"], df["target"])


def test_candidates_never_contain_target():
    C = candidate_features(synthetic(20))
    assert "target" not in C.columns and "sq_target" not in C.columns
    assert C.columns.is_unique


def test_fast_path_matches_candidate_pool():
    df = synthetic(20)
    pd.testing.assert_frame_equal(build_features(df, ["sq_6", "7"]), candidate_features(df)[["sq_6", "7"]],
                                  check_dtype=False)
    assert list(build_features(df, ["abs_6", "7"]).columns) == ["abs_6", "7"]


def test_missing_column_is_reported():
    with pytest.raises(KeyError, match="6"):
        build_features(synthetic(5).drop(columns="6"))


def test_holdout_split_is_disjoint_and_repeatable():
    df = synthetic(200)
    dev, hold = split_holdout(df)
    assert not set(dev.index) & set(hold.index)
    assert len(dev) + len(hold) == len(df)
    assert split_holdout(df)[1].index.equals(hold.index)


def test_formula_is_exact():
    df = synthetic(100)
    pred = make_model("formula").fit(build_features(df)).predict(build_features(df))
    assert rmse(df["target"], pred) < 1e-9


def test_out_of_fold_predictions_cover_every_row():
    df = synthetic(300)
    scores, oof = cross_validate("formula", build_features(df), df["target"])
    assert len(scores) == 5
    np.testing.assert_allclose(oof, df["target"])


def test_unknown_model():
    with pytest.raises(ValueError):
        make_model("nope")


def test_cv_seed_changes_the_folds():
    df = synthetic(300)
    X, y = build_features(df), df["target"]
    a, b = (cross_validate("ridge", X, y, cv_seed=s)[0] for s in (1, 2))
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(a, cross_validate("ridge", X, y, cv_seed=1)[0])


# --- input contract ---------------------------------------------------------

def test_clean_input_passes_silently(caplog):
    with caplog.at_level(logging.WARNING):
        rates = validate(synthetic(200).drop(columns="target"))
    assert set(rates.values()) == {0.0}
    assert not caplog.records


def _set(column, value):
    def change(df):
        df[column] = df[column].astype(object if isinstance(value, str) else float)
        df.loc[df.index[0], column] = value
        return df
    return change


@pytest.mark.parametrize("break_it, message", [
    (lambda df: df.drop(columns="30"), "missing columns"),
    (lambda df: df.iloc[:0], "no rows"),
    (lambda df: pd.concat([df, df[["7"]]], axis=1), "duplicated"),
    (_set("7", "abc"), "non-numeric"),
    (_set("6", np.nan), "NaN or infinite"),
    (_set("7", np.inf), "NaN or infinite"),
])
def test_broken_input_is_an_error(break_it, message):
    with pytest.raises(ContractError, match=message):
        validate(break_it(synthetic(20)))


@pytest.mark.parametrize("column, value, rule", [
    ("6", 1.3, "integer"),
    ("6", np.sqrt(100), "integer"),
    ("7", 1.2, "col7"),
    ("7", -0.1, "col7"),
])
def test_domain_violation_is_a_warning(column, value, rule, caplog):
    df = _set(column, value)(synthetic(100))
    with caplog.at_level(logging.WARNING):
        rates = validate(df)
    assert next(v for k, v in rates.items() if rule in k) == pytest.approx(0.01)
    assert "domain rule broken" in caplog.text


def test_column_8_must_match_the_sign_of_column_6():
    df = synthetic(100)
    df.loc[0, "6"], df.loc[0, "8"] = 0.0, 1  # zero has no sign, both values of column 8 are fine
    assert domain_violations(df)["col8 matches the sign of col6"] == 0
    df["8"] = 1 - df["8"]
    assert domain_violations(df)["col8 matches the sign of col6"] == pytest.approx((df["6"] != 0).mean())


def test_target_is_checked():
    with pytest.raises(ContractError, match="no target"):
        validate_target(synthetic(5).drop(columns="target"))
    with pytest.raises(ContractError, match="finite"):
        validate_target(_set("target", np.nan)(synthetic(5)))


def test_leakage_check():
    df = synthetic(500)
    assert leakage_check(df) == {"floor_target_equals_col6_sq": 1.0, "flagged": True}
    df["target"] = np.random.default_rng(0).permutation(df["target"])
    assert not leakage_check(df)["flagged"]


# --- tuning -----------------------------------------------------------------

@pytest.mark.parametrize("name", list(N_TRIALS))
def test_search_space_builds_a_model(name):
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
    make_model(name, space(name, trial))


def test_on_bounds():
    study = optuna.create_study()
    study.enqueue_trial({"a": 1, "b": 5})
    study.optimize(lambda t: t.suggest_int("a", 1, 9) + t.suggest_int("b", 1, 9), n_trials=1)
    assert on_bounds(study) == {"a": 1}


# --- command line -----------------------------------------------------------

def run(*args, check=True):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=check, capture_output=True, text=True)


@pytest.fixture
def files(tmp_path):
    synthetic(1500, seed=1).to_csv(tmp_path / "train.csv", index=False)
    synthetic(200, seed=2).drop(columns="target").to_csv(tmp_path / "new.csv", index=False)
    return tmp_path


def train(d, algorithm, *extra, check=True):
    return run("train.py", "--train", d / "train.csv", "--model-out", d / "m.joblib", "--metrics", d / "m.json",
               "--algorithm", algorithm, "--no-cv", *extra, check=check)


def predict(d, *extra, check=True):
    return run("predict.py", "--input", d / "new.csv", "--model", d / "m.joblib", "--output", d / "p.csv", *extra, check=check)


@pytest.mark.parametrize("algorithm, limit", [("formula", 1e-9), ("lightgbm_linear", 0.5), ("catboost", 3.0)])
def test_train_then_predict_from_the_terminal(files, algorithm, limit):
    log = train(files, algorithm).stderr
    assert "possible target leakage" in log
    predict(files)

    truth = synthetic(200, seed=2)["target"]
    preds = pd.read_csv(files / "p.csv")
    assert list(preds.columns) == ["target"] and len(preds) == len(truth)
    assert rmse(truth, preds["target"]) < limit
    assert rmse(truth, pd.read_csv(files / "p_exact.csv")["target"]) < 1e-9
    assert json.loads((files / "m.json").read_text())["algorithm"] == algorithm


def test_bundle_metadata(files):
    train(files, "formula")
    meta = joblib.load(files / "m.joblib")["metadata"]
    assert meta["train_rows"] == 1500 and len(meta["train_sha256"]) == 64
    assert meta["libraries"]["numpy"] == np.__version__
    assert list(meta["schema"]) == [str(i) for i in range(53)]


def test_leakage_can_stop_training(files):
    out = train(files, "formula", "--fail-on-leakage", check=False)
    assert out.returncode != 0 and "possible target leakage" in out.stderr
    assert not (files / "m.joblib").exists()


def test_predict_rejects_broken_input(files):
    train(files, "formula")
    df = pd.read_csv(files / "new.csv")
    df.loc[0, "7"] = np.nan
    df.to_csv(files / "new.csv", index=False)
    out = predict(files, check=False)
    assert out.returncode != 0 and "input rejected" in out.stderr
    assert not (files / "p.csv").exists()


def test_strict_mode_rejects_domain_violations(files):
    train(files, "formula")
    df = pd.read_csv(files / "new.csv")
    df.loc[0, "7"] = 3.0
    df.to_csv(files / "new.csv", index=False)
    assert "domain rule broken" in predict(files).stderr
    assert predict(files, "--strict", check=False).returncode != 0
