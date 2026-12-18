# Leakage-safe hyperparameter tuning

The local script `tune_regression_models.py` tunes the Decision Tree, Random Forest, and SVR models used in the regression comparison. It uses the same `Level` target, predictor exclusions, session-aware 80/20 train/test split, seed, and preprocessing policy as the earlier comparison. It expects the CSV's `Level` and `SessionID` columns.

## How tuning is protected from leakage

The test partition is formed from whole sessions and is not supplied to either search. `GroupKFold` creates validation folds from training sessions only. Imputation, IQR caps, robust scaling, and one-hot category levels are all inside each scikit-learn pipeline, so they are learned anew from each CV training fold. The final tuned pipeline is refit on the complete training partition, then evaluated once on the held-out test sessions. Search selection uses CV RMSE, never test metrics.

The script reports before/after MAE, RMSE, and R² on the same test rows. It also records the best CV train RMSE and validation RMSE; a large train/validation gap suggests overfitting. Compare CV results and test results, not just the best training score. MAE and RMSE are in the original `Level` units; lower is better. Higher R² is better and may be negative.

## Search methods and hyperparameters

| Model | Search | Tuned hyperparameters | Purpose |
|---|---|---|---|
| Decision Tree | `GridSearchCV` | `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features` | Tests a compact, explicit set of complexity controls. Depth and leaf-size constraints reduce overfitting. |
| Random Forest | `RandomizedSearchCV` | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `bootstrap` | Samples a broad space at lower cost than an exhaustive grid. Tree size and feature sampling affect accuracy, variance, and runtime. |
| SVR (linear kernel) | `RandomizedSearchCV` | `C`, `epsilon`, `loss` | `C` controls regularization, `epsilon` sets the insensitive error tube, and `loss` changes the penalty shape. Linear SVR is selected for computational practicality at this dataset size. The target is standardized inside each training fold and predictions are converted back to `Level` units. |

Grid search is exhaustive over the supplied Decision Tree grid. Random search draws the configured number of combinations for the other models; increase `--rf-iterations` and `--svr-iterations` for a broader search if runtime permits. Neither method guarantees a globally optimal model; the ranges should be expanded if the best choice is at a boundary.

## Run locally

From the project folder:

```powershell
python -m pip install -r requirements.txt
python tune_regression_models.py "C:\Users\BELINDA MISENU\Downloads\An Urban Multi-Operator QoE-Aware Dataset for Cell\An Urban Multi-Operator QoE-Aware Dataset for Cell\raw_dataset.csv"
```

Optional runtime controls:

```powershell
python tune_regression_models.py "C:\path\to\raw_dataset.csv" --cv-folds 5 --rf-iterations 30 --svr-iterations 30
```

## Output files

- `tuning_results/before_after_test_metrics.csv`: baseline and tuned test metrics.
- `tuning_results/best_search_results.csv`: best parameters, CV RMSE, training-CV RMSE gap, and runtime.
- `tuning_results/*_cv_results.csv`: candidate parameters and train/validation CV scores for diagnosing overfitting.
- `tuning_results/tuned_test_predictions.csv`: held-out actual values and tuned predictions for residual analysis.

`Level` is the project's provisional target; the CSV does not define its precise measurement standard. Also note that this SVR is linear-kernel SVR, consistent with the earlier comparison. Exact RBF SVR can be very expensive for about 25,000 training examples and requires a separate runtime-informed design.
