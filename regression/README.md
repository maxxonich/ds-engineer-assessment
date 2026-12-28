# Task 2: regression on tabular data

Predict `target` from 53 anonymous columns. Metric: RMSE.

## In short

- **Finding:** `target = col6² + col7`, exactly. The other 51 columns add nothing.
- **Submitted:** `predictions.csv` from LightGBM with linear trees, because the task asks for an advanced ML model. CV RMSE 1.1e-4, holdout 1.4e-4, against 29 for predicting the mean.
- **More accurate:** the formula (`predictions_exact.csv`), and also a plain ridge on `col6²` and `col7`. If the two columns are legitimate, the formula is what should ship.
- **Risk:** columns 6 and 7 look derived from the target. If they are not available at prediction time, nothing here beats the mean.

## Results

CV is 5-fold on the development part (72,000 rows). The holdout has 18,000 rows. Only the models needed for the conclusion are scored on it.

| model | features | CV RMSE | holdout RMSE |
|---|---|---|---|
| predict the mean | none | 28.9 | 29.1 |
| ridge | 53 raw | 28.9 | 29.1 |
| MLP | 53 raw | 7.7e-1 | |
| random forest | 53 raw | 3.8e-1 | |
| LightGBM | 53 raw | 1.1e-2 | |
| XGBoost | 53 raw | 1.1e-2 | |
| CatBoost | 53 raw | 3.0e-3 | 2.4e-3 |
| MLP | `6²`, `7` | 2.6e-2 | |
| extra trees | `6²`, `7` | 4.2e-3 | |
| LightGBM, tuned | `6²`, `7` | 2.6e-3 | |
| XGBoost, tuned | `6²`, `7` | 2.0e-3 | |
| random forest | `6²`, `7` | 1.2e-3 | |
| CatBoost, tuned | `6²`, `7` | 1.2e-3 | |
| **LightGBM with linear trees, tuned (`predictions.csv`)** | `6²`, `7` | **1.1e-4** | **1.4e-4** |
| ridge | `6²`, `7` | 5.0e-8 | 4.0e-8 |
| **formula (`predictions_exact.csv`)** | `6²`, `7` | **6.6e-15** | **6.6e-15** |

The error of the submitted model is known only roughly. Over 25 folds with five other shufflings it ranges from 4e-5 to 2.6e-4, because a few badly fitted leaves dominate the RMSE. The worst of those folds is still more than four times better than CatBoost's best.

## Which one to ship

| situation | ship |
|---|---|
| columns 6 and 7 exist before the prediction is needed | the formula: exact, no training |
| the same, but the coefficients may drift | ridge on `col6²` and `col7`, refitted regularly |
| the columns are measured with noise | a strongly regularised booster tuned on noisy data, or the Bayes estimate if the noise level is known (notebook, 3.1) |
| only column 6 is available | `col6² + 0.5`, RMSE about 0.29 |
| column 6 is not available | no model |

The submitted model is the best choice in none of these rows. It is there because the assignment requires an advanced model.

## Setup

Python 3.12.

```bash
cd regression
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On macOS LightGBM and XGBoost need OpenMP (`brew install libomp`).

Put `train.csv` and `hidden_test.csv` into `regression/data/` (they are not in git, `train.csv` is about 75 MB).

## Run

```bash
python train.py      # model.joblib, metrics.json
python predict.py    # predictions.csv, predictions_exact.csv
python tune.py       # optional: best_params.json, tuning_trials.csv
```

- `train.py` runs 5-fold CV, scores the holdout, and refits on all rows. `--algorithm` trains another model from the table on the two selected features, for example `catboost`, `ridge` or `formula`.
- `predict.py` writes one `target` column per file, in the row order of the input, and logs how far the model is from the formula.
- `tune.py` runs Optuna on the development part. Trials are stored in `optuna_studies.db` (not in git), and a second run only adds missing ones.

Tests use synthetic data and don't need the CSV files:

```bash
pip install pytest
pytest -q
```

## The notebook

`analysis.ipynb` is saved with its outputs.

- **Part 1, EDA:** data quality, distributions, correlations and mutual information, the formula step by step, leakage investigation.
- **Part 2, modelling:** baselines, advanced models, feature engineering and selection, tuning, cross-validation with repeated seeds, model choice, holdout, SHAP and partial dependence, residual analysis.
- **Part 3:** noisy inputs, prediction intervals, model cost.

To run it again (about 20 minutes on a busy laptop):

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 analysis.ipynb
```

## How the formula was found

1. Pearson and Spearman correlation with the target are at most 0.012 for every column.
2. Mutual information is about 4.6 for column `6` and about 0.01 for the rest, so the dependence is strong but not monotonic.
3. The target against column `6` is a parabola. Fitting `a·col6² + b` gives a = 1, b = 0.5, with a flat residual of width 1.
4. The remainder `target - col6²` has correlation 1.0 with column `7`.
5. A greedy search over five transforms of every column picks the same two terms with coefficients 1 and 1.

## Leakage

`col6²` equals the integer part of the target in every row and `col7` is the fractional part. The rows themselves are clean: no duplicates, no overlap with the hidden test, no signal in row order, no train/test shift (adversarial AUC 0.50).

Both columns are in the hidden test, so using them is valid here. On a real project I would not deploy before the data owner has answered:

1. Which system writes the two columns, and is the target one of its inputs?
2. Are they written before the prediction is needed?
3. Is the formula a known business definition?
4. Are the values corrected later?

`train.py` warns when `floor(target) == col6²` in at least 99% of the training rows, and stops with `--fail-on-leakage`. It does warn on this dataset.

## Input checks

`validation.py` runs in both scripts.

- **Error, nothing is written:** a missing or duplicated column, no rows, and text, NaN or infinite values in columns 6, 7 or 8.
- **Warning with the share of rows:** `col6²` is not an integer in 0..99, `col7` is outside [0, 1], or `col8` does not match the sign of `col6`. `predict.py --strict` turns these into errors.

All three rules hold in every row of the training data and the hidden test. The model file also stores library versions, the SHA-256 of the training file and the input schema. `predict.py` warns if the installed versions differ.

## Monitoring

Three signals would be enough. First, the share of rows breaking each domain rule, which is 0 today, so any sustained non-zero rate means the upstream columns have changed; this works without labels and I would alert on it first. Second, drift in the distribution of `col6²`, `col7` and the predictions, compared weekly with the training data. Third, once true values arrive, the largest `|target - (col6² + col7)|` as well as the RMSE, since a broken formula shows up there immediately. The other 51 columns are not used and don't need drift alerts. If a rule starts failing, stop and ask the owner of the data before retraining: a new fit would hide the change.

## Known limits

- The feature pool was written after the formula was known, so the selection step is not independent evidence for it.
- `6` and `6_x_7` also beat the random noise columns. They are dropped by a hand-set floor (at least 0.001 RMSE when shuffled), and adding them back does not improve CV.
- Two of the tuned boosters (LightGBM with constant leaves and XGBoost) improve beyond the edge of their search range, by 14% and 2%. The ranking does not change.
- The holdout was also scored in earlier drafts of the notebook, and `train.py` scores it on every run. No choice is based on it.

## Files

- `analysis.ipynb`: the analysis
- `features.py`, `models.py`: features, model definitions, split, cross-validation
- `validation.py`: input checks and the leakage check
- `tune.py`, `train.py`, `predict.py`: command line scripts
- `best_params.json`, `tuning_trials.csv`: output of `tune.py`
- `predictions.csv`, `predictions_exact.csv`: predictions for `hidden_test.csv`
- `tests/`, `requirements.txt`
