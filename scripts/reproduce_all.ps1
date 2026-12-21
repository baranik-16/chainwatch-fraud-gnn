<#
.SYNOPSIS
    Reproduce ChainWatch end-to-end (or run a fast -Quick verification smoke check).
.PARAMETER Quick
    Runs data/artifact verification, ruff, pytest (all 62 tests), frontend lint/build,
    and automated Playwright E2E QA without re-running multi-hour Optuna/5-seed training.
#>
param(
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Ruff = Join-Path $RepoRoot ".venv\Scripts\ruff.exe"
$Pytest = Join-Path $RepoRoot ".venv\Scripts\pytest.exe"

if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found at $Python. Run: python -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; pip install -r requirements.txt"
    exit 1
}

if ($Quick) {
    Write-Host "=== ChainWatch QUICK Verification Mode ===" -ForegroundColor Cyan
    & $Ruff check .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $Pytest
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Push-Location (Join-Path $RepoRoot "web")
    npm run lint
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
    npm run build
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
    Pop-Location

    node (Join-Path $RepoRoot "scripts\qa_e2e.mjs")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[OK] Quick verification passed cleanly!" -ForegroundColor Green
    exit 0
}

Write-Host "=== ChainWatch FULL Reproduction Pipeline (Phases 1-13) ===" -ForegroundColor Cyan
& powershell -ExecutionPolicy Bypass -File (Join-Path $RepoRoot "scripts\download_data.ps1")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Steps = @(
    "scripts\run_eda.py",
    "scripts\build_processed.py",
    "scripts\run_baselines.py",
    "scripts\run_gnn_zoo.py",
    "scripts\run_tuning_and_selection.py",
    "scripts\run_drift_study.py",
    "scripts\run_explain_and_errors.py",
    "scripts\export_demo_pack.py"
)

foreach ($s in $Steps) {
    Write-Host "`n>>> Running $s ..." -ForegroundColor Yellow
    & $Python (Join-Path $RepoRoot $s)
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $Ruff check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Pytest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Push-Location (Join-Path $RepoRoot "web")
npm run lint
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
npm run build
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
Pop-Location

node (Join-Path $RepoRoot "scripts\qa_e2e.mjs")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
node (Join-Path $RepoRoot "scripts\capture_screenshots.mjs")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python (Join-Path $RepoRoot "scripts\build_gifs.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[OK] Full ChainWatch reproduction complete!" -ForegroundColor Green
