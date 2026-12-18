# Regression model comparison

## Target and evaluation design

The script predicts `Level`, the candidate signal-strength target used in this project. The CSV does not define its exact metric or units, so confirm that `Level` is the intended dependent variable. All models share the same 80/20 `SessionID`-grouped holdout split and the same preprocessing results from `preprocess_signal_strength.py`. Grouping keeps samples from one measurement session out of both training and test data, reducing leakage from nearby observations.

Imputation, numeric IQR capping, robust scaling, and categorical one-hot encoding are fitted on training rows only. The target is not imputed, capped, or scaled for evaluation. The SVR's target standardization is an estimator-specific transformation fitted only to training targets and predictions are returned to the original `Level` scale.

## Algorithms

| Algorithm | Working principle | Why it is useful here | Main limitation |
|---|---|---|---|
| Linear Regression | Fits coefficients that minimize squared prediction error. | Interpretable baseline; shows whether approximately linear feature effects explain signal variation. | Cannot naturally model nonlinear propagation or complex interactions. |
| Decision Tree Regressor | Recursively splits the feature space and predicts a leaf average. | Captures thresholds and nonlinear interactions between location, technology, and context. | A single tree can overfit and vary strongly with the sample. |
| Random Forest Regressor | Averages many trees trained with randomized samples/features. | Often strong on mixed, nonlinear tabular data and less variable than a single tree. | Less directly interpretable; can favor high-cardinality identifiers if treated as useful categories. |
| SVR (linear kernel) | Finds a margin-based function that tolerates errors inside an epsilon tube; regularization controls complexity. | Provides a regularized linear alternative and scales more practically to this dataset size than exact nonlinear SVR. | Linear kernel cannot model nonlinear propagation patterns unless features encode them. |
| KNN Regressor | Predicts from the target values of the nearest training observations. | Can represent local geographic/context patterns without fitting a global equation. | Sensitive to scaling, sparse one-hot dimensions, and the choice of neighbors; prediction can be costly. |

The script uses a **linear-kernel SVR** implementation (`LinearSVR`). Exact RBF SVR can be much slower on roughly 25,000 training records because its computation grows poorly with sample count. If an RBF SVR is required, test it separately on the same training rows with a carefully benchmarked runtime/memory budget, or compare all models on one shared, preselected training sample.

## Metrics

- **MAE**: average absolute error in `Level` units; lower is better.
- **RMSE**: square-root mean squared error in target units; lower is better and large errors receive more weight.
- **R²**: proportion of target variation explained relative to predicting the test-set mean; higher is better and can be negative on poor predictions.

The script writes `regression_comparison/model_metrics.csv` and `test_predictions.csv`. The metrics are a single held-out grouped split, not a guarantee of generalization to every route, operator, or future time period. Hyperparameter tuning should use grouped cross-validation within training data, leaving the test set untouched.

## Run locally

From the project folder:

```powershell
python -m pip install -r requirements.txt
python compare_regression_models.py "C:\Users\BELINDA MISENU\Downloads\An Urban Multi-Operator QoE-Aware Dataset for Cell\An Urban Multi-Operator QoE-Aware Dataset for Cell\raw_dataset.csv"
```

The comparison excludes same-time signal-quality and radio-strength readings by default, following the preprocessing pipeline, to reduce target leakage. Only include such features if the intended task is estimating `Level` when those measurements are already available.
