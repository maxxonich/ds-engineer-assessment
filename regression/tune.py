"""Tune the four boosting models with Optuna and write best_params.json.

    python tune.py

Objective: 3-fold CV RMSE on the development part. The holdout is not read by
any trial. Trials are kept in optuna_studies.db, so a second run only adds what
is missing; delete the file to start from scratch. tuning_trials.csv is the
readable export that analysis.ipynb plots.
"""
import argparse
import json
import logging

import optuna
import pandas as pd

from features import build_features
from models import DEFAULTS, PARAMS_FILE, cross_validate, split_holdout

log = logging.getLogger("tune")

N_TRIALS = {"lightgbm": 20, "lightgbm_linear": 30, "xgboost": 25, "catboost": 20}
FIXED = {"lightgbm_linear": {"linear_tree": True}}


def space(name: str, t) -> dict:
    """Search space of one model."""
    if name in ("lightgbm", "lightgbm_linear"):
        p = dict(n_estimators=t.suggest_int("n_estimators", 300, 1500, step=100),
                 learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                 num_leaves=t.suggest_int("num_leaves", 7, 95, log=True),
                 min_child_samples=t.suggest_int("min_child_samples", 3, 100, log=True),
                 reg_lambda=t.suggest_float("reg_lambda", 1e-8, 10, log=True))
        if name == "lightgbm_linear":
            p["linear_lambda"] = t.suggest_float("linear_lambda", 1e-8, 1, log=True)
        return {**p, **FIXED.get(name, {})}
    if name == "xgboost":
        return dict(n_estimators=t.suggest_int("n_estimators", 300, 3000, step=100),
                    learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    max_depth=t.suggest_int("max_depth", 3, 10),
                    min_child_weight=t.suggest_float("min_child_weight", 0.5, 50, log=True),
                    subsample=t.suggest_float("subsample", 0.6, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-8, 10, log=True),
                    max_bin=t.suggest_categorical("max_bin", [256, 512, 1024]))
    if name == "catboost":
        return dict(iterations=t.suggest_int("iterations", 1000, 4000, step=500),
                    learning_rate=t.suggest_float("learning_rate", 0.02, 0.3, log=True),
                    depth=t.suggest_int("depth", 4, 8),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1e-3, 10, log=True),
                    border_count=t.suggest_categorical("border_count", [128, 254]))
    raise ValueError(f"no search space for {name!r}")


def on_bounds(study) -> dict:
    """Numeric parameters whose best value lies exactly on an edge of the search range."""
    trial = study.best_trial
    return {k: trial.params[k] for k, d in trial.distributions.items()
            if hasattr(d, "low") and trial.params[k] in (d.low, d.high)}


def tune(name: str, X, y, storage: str, n_trials: int):
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42),
                                storage=storage, study_name=name, load_if_exists=True)
    if not study.trials:  # start near the defaults; parameters missing from DEFAULTS are sampled
        study.enqueue_trial({k: v for k, v in DEFAULTS[name].items() if k not in FIXED.get(name, {})})
    done = sum(t.state.name == "COMPLETE" for t in study.trials)
    log.info("%s: %d trials stored, %d to run", name, done, max(0, n_trials - done))
    study.optimize(lambda t: cross_validate(name, X, y, space(name, t), n_splits=3)[0].mean(),
                   n_trials=max(0, n_trials - done))
    return study


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--storage", default="sqlite:///optuna_studies.db")
    p.add_argument("--params-out", default=str(PARAMS_FILE))
    p.add_argument("--trials-out", default="tuning_trials.csv")
    p.add_argument("--trials", type=int, help="trials per model (default: 20 to 30, see N_TRIALS)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    dev, _ = split_holdout(pd.read_csv(args.train))
    X, y = build_features(dev), dev["target"]

    params, summary, history = {}, {}, []
    for name, n in N_TRIALS.items():
        study = tune(name, X, y, args.storage, args.trials or n)
        params[name] = {**study.best_params, **FIXED.get(name, {})}
        trials = [t for t in study.trials if t.value is not None]
        summary[name] = {"trials": len(trials), "first_trial_cv_rmse": trials[0].value,
                         "best_cv_rmse": study.best_value, "on_search_bound": on_bounds(study)}
        history += [{"model": name, "trial": t.number, "cv_rmse": t.value, **t.params} for t in trials]
        log.info("%s: %s", name, summary[name])

    final = min(summary, key=lambda m: summary[m]["best_cv_rmse"])
    with open(args.params_out, "w") as f:
        json.dump({"final_model": final, "params": params, "tuning": summary}, f, indent=2)
        f.write("\n")
    pd.DataFrame(history).to_csv(args.trials_out, index=False)
    log.info("lowest tuned CV RMSE: %s", final)


if __name__ == "__main__":
    main()
