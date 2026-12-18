# Local run and results

All five Python scripts and both local notebooks were executed against the supplied `raw_dataset.csv` using Python 3.13 and the installed pandas, scikit-learn, Matplotlib, and Seaborn packages.

## Before and after tuning

The same session-grouped 80/20 split was used for all rows in the table. Lower MAE/RMSE is better; higher R² is better.

| Model | Stage | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Decision Tree | Before tuning | 8.3566 | 11.4263 | -0.1173 |
| Decision Tree | After tuning | 7.3225 | 9.9765 | 0.1482 |
| Random Forest | Before tuning | 6.2477 | 8.1972 | 0.4250 |
| Random Forest | After tuning | 6.3005 | 8.2183 | 0.4220 |
| Linear-kernel SVR | Before tuning | 7.2004 | 9.4466 | 0.2363 |
| Linear-kernel SVR | After tuning | 7.4239 | 9.6121 | 0.2093 |

In this run, the tuned Decision Tree improved. Tuning slightly worsened held-out Random Forest and SVR performance, despite selecting the lowest cross-validation RMSE within their candidate searches. For the current split, the **baseline Random Forest** remains the best of the tested models. Do not replace it with a tuned version just because the search selected parameters.

The search used three grouped folds, a 24-combination Decision Tree grid, and two randomized candidates each for Random Forest and SVR to keep execution practical on this computer. The observed train-to-validation RMSE gaps were about 4.92 for Decision Tree, 4.12 for Random Forest, and 1.19 for SVR. Those gaps suggest overfitting in the tree models. Search results are preliminary; a broader search and repeated grouped cross-validation can improve confidence, but should be run with sufficient time.

## Other successful outputs

- Preprocessing ran without errors: 30,925 input rows, 0 exact duplicate rows, and 23,201 training / 7,724 test rows across 18 / 5 sessions. The prepared sparse feature arrays had 622 columns.
- EDA generated seven PNG figures and `eda_summary.txt` under `eda_outputs/`.
- Feature analysis produced correlation, pairwise multicollinearity, numeric VIF, permutation importance, and grouped feature-set comparison tables under `feature_analysis/`.
- The common test-set model comparison selected Random Forest as the best baseline: MAE 6.2477, RMSE 8.1972, R² 0.4250.
- Both local notebooks executed. Notebook cell IDs were added so the files validate cleanly with current `nbformat`.

## Why `python` did not run

On this computer, the `python` command resolves to a disabled Windows app alias. The working interpreter is at `%LOCALAPPDATA%\Programs\Python\Python313\python.exe`. The PowerShell runner `run_all_project.ps1` finds that interpreter and runs the five scripts in sequence. From the project directory, use:

```powershell
.\run_all_project.ps1
```

The CSV path is set in that runner. If the CSV is moved, update `$csvPath` near the top of the file. Generated outputs are stored in `eda_outputs`, `feature_analysis`, `regression_comparison`, and `tuning_results`.
