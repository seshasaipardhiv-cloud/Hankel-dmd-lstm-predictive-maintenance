param(
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$env:MPLCONFIGDIR = Join-Path $env:TEMP "mplconfig_hankel"

$ArgsList = @()
if ($Quick) { $ArgsList += "--quick" }

$Sw5 = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Running Experiment 5 (Subsets & Regime Ablation)..."
& $Py experiments/exp5_subsets.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$Sw5.Stop()

$Sw6 = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Running Experiment 6 (Cross-Subset Transfer)..."
& $Py experiments/exp6_transfer.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$Sw6.Stop()

$Sw7 = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Running Experiment 7 (Truncated-Engine Ablation)..."
& $Py experiments/exp7_truncated.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$Sw7.Stop()

$Sw8 = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "Running Experiment 8 (Conditional N-CMAPSS)..."
& $Py experiments/exp8_ncmapss.py @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$Sw8.Stop()

$RtJson = "{`"exp5_subsets`": $([math]::Round($Sw5.Elapsed.TotalSeconds, 2)), `"exp6_transfer`": $([math]::Round($Sw6.Elapsed.TotalSeconds, 2)), `"exp7_truncated`": $([math]::Round($Sw7.Elapsed.TotalSeconds, 2)), `"exp8_ncmapss`": $([math]::Round($Sw8.Elapsed.TotalSeconds, 2))}"
Write-Host "Building consolidated Stage 7B summary CSV & report..."
& $Py -c "import json; from experiments.build_summary_and_report_5_8 import build_summary_and_report_5_8; rt=json.loads('''$RtJson'''); build_summary_and_report_5_8(runtimes_sec=rt)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
