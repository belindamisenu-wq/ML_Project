# Held-out prediction analysis: baseline Random Forest

This analysis uses the saved baseline Random Forest predictions for 7,724 records in five held-out sessions. Residual is defined as **predicted Level − actual Level**. A positive residual is numerical overprediction. The data file does not document `Level` units or its exact radio standard; if it is a dBm-like measure, a numerically higher (less negative) prediction indicates stronger signal than observed.

## Overall accuracy and bias

| Statistic | Result |
|---|---:|
| MAE | 6.2477 |
| MSE | 67.1942 |
| RMSE | 8.1972 |
| R² | 0.4250 |
| Mean residual | +1.9392 |
| Median residual | +2.4548 |
| Positive residuals (overprediction) | 4,952 / 7,724 (64.1%) |
| Negative residuals (underprediction) | 2,772 / 7,724 (35.9%) |
| Absolute error above 10 Level units | 1,392 (18.0%) |
| 90th percentile absolute error | 12.6265 |
| 95th percentile absolute error | 15.5253 |
| Maximum absolute error | 52.9654 |

On average, the model numerically overpredicts `Level`, but the direction is not consistent across the target range. In the weakest actual-strength quintile (−118.5 to −98), mean residual is +7.65 and 91.8% of records are overpredicted. In the strongest quintile (−81 to −58.5), mean residual is −6.89 and 85.0% are underpredicted. This is a regression-to-the-mean pattern: estimates are pulled toward common middle values. If `Level` is dBm-like, that corresponds to overestimating weak signals and underestimating strong signals.

The mean residual and its sign indicate systematic numerical bias; it is not appropriate to describe the model as uniformly overestimating or uniformly underestimating. Some groups differ: Operator B has MAE 6.86 and mean residual +3.50, while Operator C has MAE 5.50 and mean residual near zero. Driving records have MAE 6.60, compared with 5.76 for walking records. These are descriptive differences on the held-out sessions, not causal operator or mobility effects.

## Largest errors and poor-performing situations

The 25 largest absolute errors include 24 records with actual `Level` equal to the dataset maximum, −58.5. The largest miss is an actual value of −58.5 versus a prediction of −111.47 (residual −52.97). The model particularly struggles at this high end of the observed target range; the corresponding records should be checked against measurement documentation to determine whether this is a valid signal value, clipping, or a recording issue. It should not be removed without that evidence.

Errors also vary by node and cell. The output tables `errors_by_Node.csv` and `errors_by_CellID.csv` list group counts and error statistics; interpret small groups carefully. The worst individual cases, with timestamps, node/cell, technology, operator, and mobility context, are in `worst_25_predictions.csv`.

## The 45-degree reference line

On an actual-versus-predicted graph, the 45-degree line is `predicted = actual`. A point on the line is an exact prediction. Points above the line have positive residuals (numerical overprediction); points below it have negative residuals (numerical underprediction). Greater distance from the line means greater error. A slope flatter than the line indicates predictions vary less than actual values, consistent with the observed weak-signal overprediction and strong-signal underprediction.

The residual-versus-predicted plot adds a horizontal zero-error reference. Random scatter around zero with roughly constant spread is desirable. A changing center or widening spread suggests bias or error variance that depends on predicted signal strength. Here, the binned residual summaries show a changing error direction across signal-strength ranges.

## Reproduce locally

Run after the regression comparison has created `regression_comparison/test_predictions.csv`:

```powershell
python analyze_best_model_predictions.py "C:\Users\BELINDA MISENU\Downloads\An Urban Multi-Operator QoE-Aware Dataset for Cell\An Urban Multi-Operator QoE-Aware Dataset for Cell\raw_dataset.csv"
```

The script saves all per-record errors, worst cases, grouped diagnostics, and charts under `best_model_analysis/`. The script reads the already generated test predictions; it does not retrain the Random Forest or use test labels to fit it.
