$ErrorActionPreference = 'Stop'

$Project = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Project '.venv-tts\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python virtual environment not found: $Python"
}

Set-Location -LiteralPath $Project

& $Python -c "import PySide6" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing desktop UI dependency..." -ForegroundColor Cyan
    & $Python -m pip install -r requirements-ui.txt
    if ($LASTEXITCODE -ne 0) {
        throw "PySide6 installation failed."
    }
}

Write-Host "Starting desktop UI..." -ForegroundColor Cyan
& $Python -m ui.main

if ($LASTEXITCODE -ne 0) {
    throw "Desktop UI exited with code $LASTEXITCODE"
}
