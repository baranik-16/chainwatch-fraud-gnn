<#
.SYNOPSIS
    Start ChainWatch FastAPI backend and React frontend dev server in separate PowerShell terminals.
#>
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$WebDir = Join-Path $RepoRoot "web"

Write-Host "Starting ChainWatch FastAPI backend on http://127.0.0.1:8000 ..."
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$RepoRoot'; & '$PythonExe' -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000"
)

if (Test-Path (Join-Path $WebDir "package.json")) {
    Write-Host "Starting ChainWatch Vite frontend on http://127.0.0.1:5173 ..."
    Start-Process powershell -ArgumentList @(
        "-NoExit",
        "-Command",
        "Set-Location '$WebDir'; npm run dev -- --host 127.0.0.1 --port 5173"
    )
} else {
    Write-Host "Frontend /web not scaffolded yet; API running at http://127.0.0.1:8000/docs"
}
