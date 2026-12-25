$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "[ViDub] Creating virtual environment..."
    $py313 = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
    if (Test-Path $py313) {
        & $py313 -m venv .venv
    } else {
        python -m venv .venv
    }
    & $venvPy -m pip install --upgrade pip
    & $venvPy -m pip install -r requirements.txt
}

& $venvPy -m app @args
