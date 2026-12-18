# Run from PowerShell: .\run_all_project.ps1
$ErrorActionPreference = 'Stop'

$pythonCandidates = @(
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'),
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'),
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe')
)
$pythonExe = $pythonCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $pythonExe) {
    throw 'Python was not found in the standard per-user installation folders. Install Python or update $pythonCandidates in this script.'
}

$csvPath = 'C:\Users\BELINDA MISENU\Downloads\An Urban Multi-Operator QoE-Aware Dataset for Cell\An Urban Multi-Operator QoE-Aware Dataset for Cell\raw_dataset.csv'
if (-not (Test-Path -LiteralPath $csvPath)) {
    throw "Dataset was not found at: $csvPath. Update `$csvPath in this script."
}

Set-Location -LiteralPath $PSScriptRoot
$scripts = @(
    'preprocess_signal_strength.py',
    'eda_mobile_signal_strength.py',
    'feature_selection_analysis.py',
    'compare_regression_models.py',
    'tune_regression_models.py'
)

foreach ($script in $scripts) {
    Write-Host "`n===== Running $script =====" -ForegroundColor Cyan
    & $pythonExe -u $script $csvPath
    if ($LASTEXITCODE -ne 0) {
        throw "$script exited with code $LASTEXITCODE. See the error above."
    }
}

Write-Host "`n===== Scoring saved model predictions =====" -ForegroundColor Cyan
& $pythonExe -u 'evaluate_saved_models.py'
if ($LASTEXITCODE -ne 0) { throw "evaluate_saved_models.py exited with code $LASTEXITCODE." }

Write-Host "`n===== Analysing winning-model errors =====" -ForegroundColor Cyan
& $pythonExe -u 'analyze_best_model_predictions.py' $csvPath
if ($LASTEXITCODE -ne 0) { throw "analyze_best_model_predictions.py exited with code $LASTEXITCODE." }

Write-Host "`n===== Explaining the winning model =====" -ForegroundColor Cyan
& $pythonExe -u 'explain_best_model.py' $csvPath
if ($LASTEXITCODE -ne 0) { throw "explain_best_model.py exited with code $LASTEXITCODE." }

Write-Host "`nAll scripts completed. Review eda_outputs, feature_analysis, regression_comparison, tuning_results, best_model_analysis, and explainability_results." -ForegroundColor Green
