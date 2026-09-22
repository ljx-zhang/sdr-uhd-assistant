$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    $env:PYTHONPATH = "src"
    python -m sdr_assistant verify
    python -m sdr_assistant build
    python -m unittest discover -s tests -v
    python -m sdr_assistant evaluate --mode bm25 --output artifacts/evaluation-bm25-raw.json
    python -m sdr_assistant evaluate --mode bm25-expanded --output artifacts/evaluation-bm25-expanded.json
    python -m sdr_assistant evaluate-policy --output artifacts/evaluation-policy.json
}
finally {
    Pop-Location
}
