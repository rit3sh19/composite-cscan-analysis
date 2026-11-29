param(
    [int]$Port = 8000,
    [switch]$UseExploratoryDemoModel
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if ($UseExploratoryDemoModel) {
    $demoCheckpoint = Join-Path $root "models\checkpoints\composite_cv5_final\fold_0\best.pt"
    if (-not (Test-Path -LiteralPath $demoCheckpoint -PathType Leaf)) {
        throw "Exploratory demo checkpoint not found: $demoCheckpoint"
    }
    $env:COMPOSITE_EXPERIMENTAL_CHECKPOINT = $demoCheckpoint
}

Push-Location frontend
npm install
npm run build
Pop-Location

python -m pip install -r backend/requirements.txt
$env:PORT = "$Port"
python -m uvicorn backend.main:app --host 0.0.0.0 --port $Port
