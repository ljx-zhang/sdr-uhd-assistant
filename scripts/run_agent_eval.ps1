param(
    [int]$Port = 8080,
    [string]$Mode = "hybrid",
    [int]$MaxSteps = 4,
    [string]$Output = "artifacts/eval_agent_rtx5060.json"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = ""
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$LlamaScript = Join-Path $PSScriptRoot "run_llama_server.ps1"
$LogOut = Join-Path $ProjectRoot "artifacts\llama_agent_eval_stdout.log"
$LogErr = Join-Path $ProjectRoot "artifacts\llama_agent_eval_stderr.log"

$proc = Start-Process -FilePath "powershell.exe" `
    -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$LlamaScript`"", `
        "-Port", "$Port", "-Parallel", "1", "-SlotContext", "4096", "-Jinja" `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $LogOut `
    -RedirectStandardError $LogErr `
    -WindowStyle Hidden `
    -PassThru

try {
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 2
            if ($resp.data.Count -gt 0) {
                $ready = $true
                break
            }
        } catch {
        }
    }
    if (-not $ready) {
        throw "llama-server did not become ready on port $Port"
    }

    Set-Location $ProjectRoot
    Write-Host "=== Running 16-case Tool-Use Agent evaluation ($Mode, Qwen3-4B --jinja) ==="
    & $Python -m sdr_assistant.cli evaluate-agent `
        --mode $Mode `
        --generator openai-compatible `
        --endpoint "http://127.0.0.1:$Port" `
        --max-steps $MaxSteps `
        --max-repair-attempts 1 `
        --entailment lexical `
        --abstain-on-failure `
        --audit-verifier hybrid-judge `
        --output $Output
    if ($LASTEXITCODE -ne 0) {
        throw "evaluate-agent exited with code $LASTEXITCODE"
    }
} finally {
    if ($proc -and -not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
    Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
