param(
    [Parameter(Mandatory=$true)][string]$Module
)

$ErrorActionPreference = "Stop"
$venvPython = Join-Path ".venv" "Scripts/python.exe"
if (!(Test-Path $venvPython)) {
    Write-Error "Python venv not found. Please run scripts/setup.ps1 first."
    exit 1
}

# Convert dotted module path to file path if needed (e.g., 01_ml_core.kmeans_scratch)
$modulePath = $Module -replace '\.', [IO.Path]::DirectorySeparatorChar

if ($Module.ToLower().EndsWith('.py')) {
    & $venvPython $Module
} else {
    # Try executing as a module file under learning_concepts root
    $candidate = "$modulePath.py"
    if (Test-Path $candidate) {
        & $venvPython $candidate
    } else {
        Write-Error "Module/file not found: $Module"
        exit 1
    }
}
