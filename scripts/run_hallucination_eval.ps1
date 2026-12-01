param(
    [int]$LlamaPort = 18081,
    [int]$SlotContext = 4096,
    [string]$KvCacheType = "q8_0"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = ""

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot

$Python = (Resolve-Path ".\.venv\Scripts\python.exe").Path
$LlamaExe = (Resolve-Path "artifacts/runtime/b11095/llama-server.exe").Path
$ModelPath = (Resolve-Path "artifacts/models/qwen3-4b-gguf/Qwen3-4B-Q4_K_M.gguf").Path
$LogDir = Join-Path $ProjectRoot "artifacts/logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$LlamaStdOut = Join-Path $LogDir "eval-llama.stdout.log"
$LlamaStdErr = Join-Path $LogDir "eval-llama.stderr.log"
$LlamaProc = $null

function Wait-HttpReady {
    param([string]$Url, [int]$TimeoutSec = 90)
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            return Invoke-RestMethod -Uri $Url -TimeoutSec 3
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
    throw "Timed out waiting for $Url"
}

try {
    Write-Output "=== [1/5] Starting llama-server (parallel=1, ctx=$SlotContext, kv=$KvCacheType, port=$LlamaPort) ==="
    $llamaArgs = @(
        "-m", $ModelPath,
        "--host", "127.0.0.1",
        "--port", "$LlamaPort",
        "-c", "$SlotContext",
        "--parallel", "1",
        "--gpu-layers", "all",
        "--flash-attn", "on",
        "--cache-type-k", $KvCacheType,
        "--cache-type-v", $KvCacheType,
        "--reasoning", "off",
        "--reasoning-format", "none",
        "--offline",
        "--no-webui",
        "--cache-prompt"
    )
    $LlamaProc = Start-Process -FilePath $LlamaExe -ArgumentList $llamaArgs `
        -RedirectStandardOutput $LlamaStdOut -RedirectStandardError $LlamaStdErr `
        -PassThru -WindowStyle Hidden

    Wait-HttpReady -Url "http://127.0.0.1:$LlamaPort/v1/models" -TimeoutSec 90 | Out-Null
    $endpoint = "http://127.0.0.1:$LlamaPort/v1/chat/completions"

    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $gpuInfo = & nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
        Write-Output "GPU Snapshot: $gpuInfo"
    }

    Write-Output "=== [2/5] Run 1: Baseline (bm25-expanded, syntax-only, no repair) ==="
    & $Python -m sdr_assistant evaluate-hallucination `
        --questions data/heldout-questions.json `
        --mode bm25-expanded --supplement `
        --generator openai-compatible --endpoint $endpoint `
        --entailment off --max-repair-attempts 0 `
        --audit-verifier hybrid-judge `
        --output artifacts/eval_heldout_baseline.json
    if ($LASTEXITCODE -ne 0) { throw "Baseline evaluation failed" }

    Write-Output "=== [3/5] Run 2: Hybrid + Injection Guard + Lexical Entailment + Repair + Abstain ==="
    & $Python -m sdr_assistant evaluate-hallucination `
        --questions data/heldout-questions.json `
        --mode hybrid --supplement `
        --generator openai-compatible --endpoint $endpoint `
        --entailment lexical --max-repair-attempts 1 `
        --injection-guard --abstain-on-failure `
        --audit-verifier hybrid-judge `
        --output artifacts/eval_heldout_lexical_repair.json
    if ($LASTEXITCODE -ne 0) { throw "Lexical repair evaluation failed" }

    Write-Output "=== [4/5] Run 3: Hybrid + Injection Guard + Hybrid-NLI Entailment + Repair + Abstain ==="
    & $Python -m sdr_assistant evaluate-hallucination `
        --questions data/heldout-questions.json `
        --mode hybrid --supplement `
        --generator openai-compatible --endpoint $endpoint `
        --entailment hybrid-judge --max-repair-attempts 1 `
        --injection-guard --abstain-on-failure `
        --audit-verifier hybrid-judge `
        --output artifacts/eval_heldout_hybrid_judge_repair.json
    if ($LASTEXITCODE -ne 0) { throw "Hybrid-judge repair evaluation failed" }

    Write-Output "=== [5/5] Historical Dev Q12 diagnostic check (baseline vs hybrid-judge repair) ==="
    & $Python -m sdr_assistant ask "接收端创建 streamer 后，采样会自动持续送给应用吗？" `
        --mode bm25-expanded --supplement `
        --generator openai-compatible --endpoint $endpoint `
        --entailment hybrid-judge --max-repair-attempts 1 --json `
        > artifacts/eval_dev_q12_repaired.json
    Write-Output "Saved Q12 diagnostic trace -> artifacts/eval_dev_q12_repaired.json"
}
finally {
    if ($LlamaProc -and -not $LlamaProc.HasExited) {
        Stop-Process -Id $LlamaProc.Id -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
