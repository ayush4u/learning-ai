param(
    [switch]$InstallOptional
)

$ErrorActionPreference = "Stop"

Write-Host "[setup] Creating virtual environment (./.venv) if needed..."
if (!(Test-Path ".venv")) {
    py -m venv .venv
}

$venvPython = Join-Path ".venv" "Scripts/python.exe"

Write-Host "[setup] Upgrading pip..."
& $venvPython -m pip install --upgrade pip

Write-Host "[setup] Installing core requirements..."
& $venvPython -m pip install -r requirements.txt

if ($InstallOptional) {
    Write-Host "[setup] Installing optional requirements (this may take a while)..."
    try {
        & $venvPython -m pip install -r optional-requirements.txt
    } catch {
        Write-Warning "Optional installs failed. See https://pytorch.org for platform-specific wheels."
    }
}

Write-Host "[setup] Done. To use this environment in this shell, run:"
Write-Host "`n    . .\\.venv\\Scripts\\Activate.ps1`n"
