"""Predict targets for a CSV file with a model saved by train.py.

    python predict.py --input data/hidden_test.csv --model model.joblib --output predictions.csv

Writes two files with one column, "target", in the row order of the input:
predictions.csv from the trained model and predictions_exact.csv from the
formula col6^2 + col7 (--no-exact skips it).

The model file is a pickle, so only load files you trained yourself.
"""
import argparse
import logging
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import build_features
from models import make_model, rmse
from validation import ContractError, validate

log = logging.getLogger("predict")


def warn_on_version_change(metadata: dict) -> None:
    for lib, trained in metadata["libraries"].items():
        if version(lib) != trained:
            log.warning("model was trained with %s %s, running %s", lib, trained, version(lib))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/hidden_test.csv")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--output", default="predictions.csv")
    p.add_argument("--no-exact", action="store_true", help="do not write the formula predictions")
    p.add_argument("--strict", action="store_true", help="also stop when a domain rule is broken")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    bundle = joblib.load(args.model)
    warn_on_version_change(bundle["metadata"])
    df = pd.read_csv(args.input)
    try:
        broken = {rule: rate for rule, rate in validate(df).items() if rate > 0}
    except ContractError as e:
        raise SystemExit(f"input rejected: {e}") from e
    if broken and args.strict:
        raise SystemExit(f"input rejected, domain rules broken (share of rows): {broken}")

    X = build_features(df, bundle["features"])
    preds = np.asarray(bundle["model"].predict(X))
    pd.DataFrame({"target": preds}).to_csv(args.output, index=False)
    log.info("%s: wrote %d predictions to %s", bundle["algorithm"], len(preds), args.output)

    if not args.no_exact:
        exact = make_model("formula").fit(X).predict(build_features(df))
        path = Path(args.output)
        path = path.with_name(path.stem + "_exact" + path.suffix)
        pd.DataFrame({"target": exact}).to_csv(path, index=False)
        log.info("formula: wrote %d predictions to %s", len(exact), path)
        log.info("model against formula: RMSE %.2e, max %.2e", rmse(exact, preds), np.abs(exact - preds).max())


if __name__ == "__main__":
    main()
