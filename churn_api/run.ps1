param(
    [int]$Port = 8000,
    [switch]$SkipTests
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    $version = (python --version) -replace "Python ", ""
    $parts = $version.Split(".")
    if ([int]$parts[0] -lt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -lt 11)) {
        throw "Python 3.11 or newer is required (found $version). Install it from python.org."
    }
    Write-Host "Creating virtual environment (.venv)..."
    python -m venv .venv
}

$stamp = ".venv\requirements.hash"
$hash = (Get-FileHash requirements.txt).Hash + (Get-FileHash requirements-dev.txt).Hash
if (-not (Test-Path $stamp) -or (Get-Content $stamp) -ne $hash) {
    Write-Host "Installing pinned dependencies (first time takes a few minutes)..."
    & $py -m pip install --disable-pip-version-check -q -r requirements-dev.txt
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
    Set-Content $stamp $hash
}

foreach ($f in "models\final_model.json", "models\model_info.json", "models\pipeline_v2.pkl") {
    if (-not (Test-Path $f)) { throw "Model file missing: $f (run: $py export_model.py)" }
}

if (-not $SkipTests) {
    Write-Host "Running tests..."
    & $py -m pytest -q -p no:cacheprovider -p no:warnings
    if ($LASTEXITCODE -ne 0) { throw "Tests failed - not starting the server." }
}

Write-Host ""
Write-Host "Open http://127.0.0.1:$Port in your browser   (stop with Ctrl+C)"
& $py -m uvicorn app:app --host 127.0.0.1 --port $Port
