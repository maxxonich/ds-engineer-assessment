"""Train the final model and save it to disk.

    python train.py --train data/train.csv --model-out model.joblib

By default this trains the model chosen in analysis.ipynb with the tuned
parameters from best_params.json. It reports 5-fold CV on the development
part and RMSE on the holdout, then refits on all rows.
Use --algorithm to train any of the other models, including "formula".
"""
import argparse
import hashlib
import json
import logging
import platform
from datetime import UTC, datetime
from importlib.metadata import version

import joblib
import pandas as pd

from features import SELECTED, build_features
from models import cross_validate, load_best_params, make_model, rmse, split_holdout
from validation import FEATURES, leakage_check, validate, validate_target

log = logging.getLogger("train")

ALGORITHMS = ["lightgbm_linear", "lightgbm", "xgboost", "catboost", "random_forest",
              "extra_trees", "mlp", "ridge", "formula"]
LIBRARIES = ["numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "catboost"]


def file_sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def describe_run(train_path, df: pd.DataFrame) -> dict:
    """What is needed to tell later which data and libraries produced a model file."""
    return {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "libraries": {lib: version(lib) for lib in LIBRARIES},
        "train_sha256": file_sha256(train_path),
        "train_rows": len(df),
        "schema": {c: str(df[c].dtype) for c in FEATURES},
    }


def main() -> None:
    best = load_best_params()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--model-out", default="model.joblib")
    p.add_argument("--metrics", default="metrics.json")
    p.add_argument("--algorithm", choices=ALGORITHMS, default=best.get("final_model", "lightgbm_linear"))
    p.add_argument("--no-cv", action="store_true", help="skip cross-validation")
    p.add_argument("--fail-on-leakage", action="store_true", help="stop when the leakage check is positive")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    df = pd.read_csv(args.train)
    violations = validate(df)
    validate_target(df)
    leakage = leakage_check(df)
    if leakage["flagged"]:
        message = (f"possible target leakage: floor(target) == col6^2 in "
                   f"{leakage['floor_target_equals_col6_sq']:.1%} of training rows. "
                   "Confirm where columns 6 and 7 come from before using this model.")
        if args.fail_on_leakage:
            raise SystemExit(message)
        log.warning(message)

    dev, hold = split_holdout(df)
    X_dev, X_hold, X_all = (build_features(d) for d in (dev, hold, df))
    params = best.get("params", {}).get(args.algorithm)

    metrics = {"algorithm": args.algorithm, "features": SELECTED, "params": params}
    if not args.no_cv:
        log.info("5-fold CV of %s on %d rows", args.algorithm, len(dev))
        scores, _ = cross_validate(args.algorithm, X_dev, dev["target"], params)
        metrics["cv_rmse_mean"] = float(scores.mean())
        metrics["cv_rmse_std"] = float(scores.std())

    model = make_model(args.algorithm, params).fit(X_dev, dev["target"])
    metrics["holdout_rmse"] = rmse(hold["target"], model.predict(X_hold))
    metrics["domain_violations"] = violations
    metrics["leakage"] = leakage

    log.info("refitting on all %d rows", len(df))
    model = make_model(args.algorithm, params).fit(X_all, df["target"])
    joblib.dump({"model": model, "features": SELECTED, "algorithm": args.algorithm,
                 "metadata": describe_run(args.train, df), "metrics": metrics}, args.model_out)

    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
