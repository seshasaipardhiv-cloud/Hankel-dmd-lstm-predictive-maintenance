param(
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$env:MPLCONFIGDIR = Join-Path $env:TEMP "mplconfig_hankel"

Write-Host "=== Stage 6: Core Held-Out Test Comparison ==="
if ($Quick) {
    & $Py scripts/run_core_comparison.py --quick
} else {
    & $Py scripts/run_core_comparison.py
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Stage 7A: Experiments 1-4 ==="
if ($Quick) {
    & (Join-Path $PSScriptRoot "run_experiments_1_4.ps1") -Quick
} else {
    & (Join-Path $PSScriptRoot "run_experiments_1_4.ps1") -TrainNoise
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Stage 7B: Experiments 5-8 ==="
if ($Quick) {
    & (Join-Path $PSScriptRoot "run_experiments_5_8.ps1") -Quick
} else {
    & (Join-Path $PSScriptRoot "run_experiments_5_8.ps1")
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Stage 8: Maintenance Warning Module ==="
if ($Quick) {
    & $Py -m src.warning.evaluate --quick
} else {
    & $Py -m src.warning.evaluate
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Stage 8B: Matched False-Alarm Warning Comparison ==="
if ($Quick) {
    & $Py -m src.warning.matched_fa --quick
} else {
    & $Py -m src.warning.matched_fa
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
