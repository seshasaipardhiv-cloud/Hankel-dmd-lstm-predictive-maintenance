param(
    [switch]$Quick,
    [switch]$TrainNoise
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"

$ArgsList = @()
if ($Quick) { $ArgsList += "--quick" }

$NoiseArgs = @($ArgsList)
if ($TrainNoise) { $NoiseArgs += "--train_noise" }

Write-Host "Running Experiment 1 (Horizon)..."
& $Py experiments/exp1_horizon.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running Experiment 2 (Training Fraction)..."
& $Py experiments/exp2_training_fraction.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running Experiment 3 (Sensor Noise)..."
& $Py experiments/exp3_noise.py @NoiseArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running Experiment 4 (Degradation Stage)..."
& $Py experiments/exp4_stage.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Building consolidated Stage 7A summary CSV & report..."
& $Py experiments/build_summary_and_report.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
