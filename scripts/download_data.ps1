<#
.SYNOPSIS
    Download the Elliptic Bitcoin dataset into data\raw using configured Kaggle credentials.
.DESCRIPTION
    Checks whether data\raw already contains the three Elliptic CSV files. If not, attempts
    download via kagglehub (using %USERPROFILE%\.kaggle\kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY).
    Never prints or writes credentials.
#>
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$RawDir = Join-Path $RepoRoot "data\raw"
New-Item -ItemType Directory -Force -Path $RawDir | Out-Null

$Expected = @(
    "elliptic_txs_features.csv",
    "elliptic_txs_classes.csv",
    "elliptic_txs_edgelist.csv"
)

$AllPresent = $true
foreach ($f in $Expected) {
    if (-not (Test-Path (Join-Path $RawDir $f))) {
        $AllPresent = $false
    }
}

if ($AllPresent) {
    Write-Host "[OK] All three Elliptic CSV files are already present in $RawDir."
    exit 0
}

$KaggleJson = Join-Path $env:USERPROFILE ".kaggle\kaggle.json"
$HasEnvCreds = ($env:KAGGLE_USERNAME -and $env:KAGGLE_KEY)
if (-not (Test-Path $KaggleJson) -and -not $HasEnvCreds) {
    Write-Error "Kaggle credentials not found at $KaggleJson and KAGGLE_USERNAME/KAGGLE_KEY are not set."
    exit 1
}

$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "Downloading ellipticco/elliptic-data-set via kagglehub..."
& $PythonExe -c @"
import shutil
from pathlib import Path
import kagglehub

path = Path(kagglehub.dataset_download('ellipticco/elliptic-data-set'))
raw_dir = Path(r'$RawDir')
expected = {'elliptic_txs_features.csv', 'elliptic_txs_classes.csv', 'elliptic_txs_edgelist.csv'}
found = 0
for csv_file in path.rglob('*.csv'):
    if csv_file.name in expected:
        shutil.copy2(csv_file, raw_dir / csv_file.name)
        print(f'Copied {csv_file.name} -> {raw_dir / csv_file.name}')
        found += 1
if found != 3:
    raise SystemExit(f'Expected 3 CSV files, copied {found}')
"@

Write-Host "[OK] Download complete. Files in ${RawDir}:"
Get-ChildItem $RawDir | Format-Table Name, Length
