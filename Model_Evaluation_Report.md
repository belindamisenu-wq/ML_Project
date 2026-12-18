# Held-out evaluation of trained signal-strength regressors

All values below are calculated from the saved predictions on the same 7,724-record held-out set, containing five complete measurement sessions. `Level` is treated as the target. Its measurement definition and units are not documented in the CSV, so errors are reported in `Level` units.

## Results

| Model | Stage | MAE | MSE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| Random Forest | Baseline | **6.2477** | **67.1942** | **8.1972** | **0.4250** |
| Random Forest | Tuned | 6.3005 | 67.5402 | 8.2183 | 0.4220 |
| SVR (linear kernel) | Baseline | 7.2004 | 89.2383 | 9.4466 | 0.2363 |
| Linear Regression | Baseline | 7.2667 | 90.1939 | 9.4970 | 0.2281 |
| SVR (linear kernel) | Tuned | 7.4239 | 92.3933 | 9.6121 | 0.2093 |
| Decision Tree | Tuned | 7.3225 | 99.5310 | 9.9765 | 0.1482 |
| KNN | Baseline | 7.8080 | 104.1794 | 10.2068 | 0.1084 |
| Decision Tree | Baseline | 8.3566 | 130.5601 | 11.4263 | -0.1173 |

## Meaning of the metrics

- **MAE** is the average absolute prediction error. It is directly interpretable in target units and treats errors linearly, so it is less dominated by a small number of large errors.
- **MSE** is the average squared prediction error. It gives larger errors disproportionate weight and is expressed in squared target units.
- **RMSE** is the square root of MSE. It returns to target units while still penalizing large errors more than MAE.
- **R²** compares the model against predicting the test-set mean. A value of 0.425 means the baseline Random Forest explained about 42.5% of the test-set target variation under this split. Negative R² means the model performed worse than the test-set mean predictor.

## Interpretation

The **baseline Random Forest is the empirical winner**: it has the lowest MAE, MSE, and RMSE and the highest R² among the eight evaluated versions. Hyperparameter selection improved the Decision Tree but did not improve the held-out Random Forest or SVR. The small Random Forest and SVR searches chose their parameters using grouped CV RMSE, but their test errors rose slightly; therefore, retain the baseline Random Forest for this evaluation rather than adopting tuned parameters based on CV alone.

The Decision Tree shows a substantial generalization gap in the tuning CV results: mean best-candidate training RMSE was 5.055 versus 9.971 validation RMSE, a 4.915 gap. The tuned Random Forest also had a 4.121 gap (4.196 training versus 8.317 validation). These are signs of overfitting within the CV training folds. The tuned SVR gap was smaller at 1.192 (8.783 versus 9.975). The baseline Decision Tree's negative test R² is evidence of poor generalization on this split; it is consistent with overfitting, though its own baseline train score was not recorded.

Linear Regression and linear-kernel SVR have lower test R² than Random Forest. Their simpler linear functions may underfit nonlinear spatial and cell effects, but test metrics alone do not prove underfitting. The SVR's smaller CV train-validation gap suggests a more modest fit/generalization difference in the tuned search.

The baseline Random Forest remains the best choice among the models evaluated, but R² of 0.425 means considerable variation remains unexplained. This is one grouped holdout of five sessions, not a guarantee of performance on new routes, operators, or time periods. Repeated grouped cross-validation or a route/time-based external holdout would provide a more stable estimate. No statistical significance claim is made from this single split.

## Figures and reproducible calculations

The local script `evaluate_saved_models.py` recomputes all four metrics from the prediction files and creates:

- `evaluation_results/metric_comparison.png`: four metric panels for all model versions.
- `evaluation_results/best_model_actual_vs_predicted.png`: observed versus predicted target for the winner.
- `evaluation_results/residual_comparison.png`: held-out residual distributions.
- `evaluation_results/all_model_metrics.csv`: full comparison table.
- `evaluation_results/tuning_cv_diagnostics.csv`: train-validation RMSE gaps for tuned candidates.
