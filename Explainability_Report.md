# Explaining the baseline Random Forest signal-strength model

## Model and scope

The explanations below concern the **baseline Random Forest** that achieved the best held-out test scores. The model was refit with the same seed, feature pipeline, and `SessionID`-grouped split; its test predictions match the saved model-comparison predictions. The fitted pipeline is saved as `explainability_results/best_random_forest.joblib`.

The model uses location, network/serving context, and movement fields. It excludes same-time radio readings such as `SNR`, `CQI`, `LTERSSI`, `Qual`, and `SecondCell_RSRP`, plus downstream throughput/ping outcomes, to avoid using information that may only exist when the target is measured. The dataset does not define the measurement standard or units of `Level`.

## Global feature influence

Holdout permutation importance estimates how much test RMSE rises when one input column is shuffled. It preserves original categorical columns and is more relevant to generalization than tree split counts. Mean decrease in impurity (MDI) sums each transformed feature's tree split importance back to its original source field.

| Feature | Holdout RMSE increase after permutation | Summed tree importance (MDI) |
|---|---:|---:|
| `Latitude` | 5.222 | 0.269 |
| `Longitude` | 2.277 | 0.205 |
| `NetworkTech` | 1.288 | 0.076 |
| `Node_Longitude` | 0.241 | 0.030 |
| `Operatorname` | 0.135 | 0.010 |
| `SERVINGTIME` | 0.125 | 0.041 |
| `Altitude` | 0.110 | 0.056 |
| `ElapsedTime` | 0.069 | 0.084 |

Geographical coordinates are the strongest predictors in this fitted model. They likely identify the sampled route, local propagation environment, serving-cell area, and other spatial patterns. The model does not contain a direct `DistanceToNode_m` input, so this analysis cannot assign an importance to distance itself. `Node_Longitude`, node/cell IDs, and coordinates provide related location context. A separate feature-selection experiment with engineered distance found it useful, but that is not an attribution for this trained Random Forest.

`NetworkTech` is also influential, meaning the model makes different predictions for 4G and 5G records after learning the associations in the training set. Operator and serving context have smaller but measurable test importance. `Altitude` has modest MDI importance but only a small test permutation effect; that difference cautions against interpreting tree split importance alone. `ElapsedTime` has noticeable MDI importance but low test permutation importance, so it may be a weak or unstable proxy rather than a robust physical driver.

Permutation importance can be understated when correlated predictors substitute for one another: shuffling latitude may be partly compensated by longitude or cell identifiers. It measures predictive reliance under this test distribution, not a causal effect.

## Partial dependence

The generated PDP figure shows the average prediction as one continuous feature is varied over its observed range while the model averages across other rows. In this data, latitude and longitude curves are nonlinear and uneven, consistent with location-specific patterns rather than a simple monotonic distance law. Speed and altitude curves are comparatively flatter in the plotted ranges, indicating smaller average changes in the fitted model's output.

Coordinates are strongly structured and correlated. Standard partial dependence can combine a latitude with longitude/cell combinations that rarely occur, so sharp bends are exploratory model behavior, not evidence that changing latitude itself changes radio propagation. Accumulated local effects or spatially blocked validation can provide more reliable spatial interpretation.

## Individual prediction example

The largest held-out miss is source row 9021: actual `Level` is −58.5 and predicted `Level` is −111.47, a residual (predicted minus actual) of −52.97. The feature-perturbation table changes one feature at a time to its training median or mode. For this row, replacing its latitude with the training median moves the prediction about 10.50 `Level` units toward the training average; replacing longitude moves it about 6.01 units. This indicates strong geographic influence on that particular prediction, but does not explain the entire error.

The one-feature perturbations are local sensitivity checks, not an additive decomposition and not causal effects. The extreme target value is at the dataset's observed maximum. Check its source measurement and site/session context before drawing a network-planning conclusion.

## SHAP availability

TreeSHAP is suitable for a tree ensemble and the script attempts a global summary and a worst-case waterfall when `shap` is installed. SHAP could not be run in this environment because the package was absent and the network blocked installation from PyPI. Install it in a network-enabled local Python environment with `python -m pip install shap`, then rerun `explain_best_model.py` to generate SHAP outputs. The current executed results use tree importance, holdout permutation importance, PDP, and one-at-a-time local perturbations.

## Engineering interpretation and limitations

The strongest usable signal in these features is spatial context. Operators could use this result to prioritize location-aware coverage reviews, compare held-out errors by cell/site, and collect additional site attributes such as antenna height, azimuth, transmit power, terrain, building clutter, and indoor/outdoor status. Those environmental and antenna variables are not present in the current data; latitude/longitude may be proxies for them.

These explanations describe model behavior in the sampled urban routes. They do not establish that geography, technology, altitude, or operator causes a signal change. The test holdout contains five sessions, and the model's test R² is 0.425 with substantial weak/strong-signal errors. Validate across more sessions or routes before operational use.

## Reproduce locally

```powershell
python explain_best_model.py "C:\Users\BELINDA MISENU\Downloads\An Urban Multi-Operator QoE-Aware Dataset for Cell\An Urban Multi-Operator QoE-Aware Dataset for Cell\raw_dataset.csv"
```

Outputs are saved under `explainability_results/`: grouped and encoded MDI tables, holdout permutation importance, PDP, local perturbation table/plot, explained predictions, and the fitted model. SHAP files are added if SHAP is available.
