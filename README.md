# DS Engineer test task

Three tasks, one folder each.

| folder | task | details |
|---|---|---|
| [`islands/`](islands) | count islands in an M x N grid | [README](islands/README.md) |
| [`regression/`](regression) | tabular regression, RMSE | [README](regression/README.md), [notebook](regression/analysis.ipynb) |
| [`mnist/`](mnist) | `DigitClassifier` with cnn / rf / rand models | [README](mnist/README.md) |

## Results in short

- **islands**: iterative DFS in O(M*N), plus a streaming union-find version that keeps one row in memory. The [README](islands/README.md) has measured time and peak memory for both. Cells connect through shared sides only, as the sample outputs require.
- **regression**: the target is exactly `col6² + col7`, and both columns look derived from it. `predictions.csv` comes from the best advanced model, LightGBM with linear trees (holdout RMSE 1.4e-4, predicting the mean gives 29.1). The exact formula is more accurate and its output is in `predictions_exact.csv`; which one should ship depends on where columns 6 and 7 come from.
- **mnist**: `DigitClassificationInterface` owns input validation and scaling, so all three models see the same pixels. A model without trained weights raises instead of guessing. Training is not implemented, as the task asks.

## Checks

Python 3.12. `regression/` and `mnist/` have their own requirements; `islands/` needs only the standard library (and pytest for its tests).

```bash
make test
make lint
```

GitHub Actions runs the linter and the tests of each folder on every push.

The datasets (`regression/data/*.csv`) are not in git.
