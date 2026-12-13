param(
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"

$ArgsList = @()
if ($Quick) { $ArgsList += "--quick" }

Write-Host "Ensuring train-only noise floor..."
& $Py -m experiments.noise_floor
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$t1 = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Running Experiment 1 (Horizon)..."
& $Py experiments/exp1_horizon.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$t1.Stop()

$t2 = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Running Experiment 2 (Training Fraction + Retuning)..."
& $Py experiments/exp2_training_fraction.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$t2.Stop()

$t3 = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Running Experiment 3 (Sensor Noise Clean + 0.05 + 0.10)..."
& $Py experiments/exp3_noise.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$t3.Stop()

$t4 = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Running Experiment 4 (Degradation Stage)..."
& $Py experiments/exp4_stage.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$t4.Stop()

Write-Host "Building consolidated Stage 7D summary CSV & report..."
& $Py experiments/build_summary_and_report.py --rt-exp1 $t1.Elapsed.TotalSeconds --rt-exp2 $t2.Elapsed.TotalSeconds --rt-exp3 $t3.Elapsed.TotalSeconds --rt-exp4 $t4.Elapsed.TotalSeconds
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
