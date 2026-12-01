param(
    [int]$LlamaPort = 18080,
    [int]$ApiPort = 18001,
    [int]$Parallel = 4,
    [int]$SlotContext = 4096,
    [string]$KvCacheType = "q8_0",
    [int]$DurationSeconds = 45,
    [int[]]$UsersList = @(1, 4, 8),
    [string]$OutputPrefix = "artifacts/bench_rtx5060"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = ""

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot

$Python = (Resolve-Path ".\.venv\Scripts\python.exe").Path
$Locust = (Resolve-Path ".\.venv\Scripts\locust.exe").Path
$LlamaExe = (Resolve-Path "artifacts/runtime/b11095/llama-server.exe").Path
$ModelPath = (Resolve-Path "artifacts/models/qwen3-4b-gguf/Qwen3-4B-Q4_K_M.gguf").Path
$LogDir = Join-Path $ProjectRoot "artifacts/logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$LlamaStdOut = Join-Path $LogDir "bench-llama.stdout.log"
$LlamaStdErr = Join-Path $LogDir "bench-llama.stderr.log"
$ApiStdOut = Join-Path $LogDir "bench-api.stdout.log"
$ApiStdErr = Join-Path $LogDir "bench-api.stderr.log"

$TotalContext = $SlotContext * [Math]::Max(1, $Parallel)
$LlamaProc = $null
$ApiProc = $null

function Wait-HttpReady {
    param(
        [string]$Url,
        [int]$TimeoutSec = 90
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-RestMethod -Uri $Url -TimeoutSec 3
            return $resp
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
    throw "Timed out waiting for $Url"
}

function Invoke-ApiProbe {
    param(
        [string]$BaseUrl,
        [string]$Label
    )
    & $Python scripts/probe_service.py $BaseUrl --label $Label
    if ($LASTEXITCODE -ne 0) {
        throw "API probe ($Label) failed with exit code $LASTEXITCODE"
    }
}

try {
    Write-Output "=== [1/5] Starting llama-server (parallel=$Parallel, total_ctx=$TotalContext, kv=$KvCacheType, port=$LlamaPort) ==="
    $llamaArgs = @(
        "-m", $ModelPath,
        "--host", "127.0.0.1",
        "--port", "$LlamaPort",
        "-c", "$TotalContext",
        "--parallel", "$Parallel",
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

    $modelsResp = Wait-HttpReady -Url "http://127.0.0.1:$LlamaPort/v1/models" -TimeoutSec 90
    Write-Output "llama-server ready. Models: $(($modelsResp.data | ForEach-Object { $_.id }) -join ', ')"

    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $gpuInfo = & nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
        Write-Output "GPU Snapshot (loaded): $gpuInfo"
    }

    Write-Output "=== [2/5] Starting FastAPI service (port=$ApiPort -> llama-server:$LlamaPort) ==="
    $apiArgs = @(
        "-m", "sdr_assistant", "serve",
        "--host", "127.0.0.1",
        "--port", "$ApiPort",
        "--generator", "openai-compatible",
        "--endpoint", "http://127.0.0.1:$LlamaPort"
    )
    $ApiProc = Start-Process -FilePath $Python -ArgumentList $apiArgs `
        -RedirectStandardOutput $ApiStdOut -RedirectStandardError $ApiStdErr `
        -PassThru -WindowStyle Hidden

    Wait-HttpReady -Url "http://127.0.0.1:$ApiPort/health" -TimeoutSec 30 | Out-Null

    Write-Output "=== [3/5] Warmup & functional check (/health, /v1/ask, /v1/ask/stream) ==="
    Invoke-ApiProbe -BaseUrl "http://127.0.0.1:$ApiPort" -Label "warmup"

    Write-Output "=== [4/5] Running Locust benchmarks ($($UsersList -join ', ') users, ${DurationSeconds}s each) ==="
    $summaryArgs = @()
    foreach ($u in $UsersList) {
        $csvBase = "${OutputPrefix}_u${u}"
        Write-Output "--- Running concurrency u=$u for ${DurationSeconds}s -> ${csvBase}_stats.csv ---"
        & $Locust -f scripts/locustfile.py --headless -u $u -r $u -t "${DurationSeconds}s" `
            --host "http://127.0.0.1:$ApiPort" --csv $csvBase --only-summary
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Locust returned exit code $LASTEXITCODE at u=$u (inspect ${csvBase}_failures.csv)"
        }
        if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
            $gpuSnap = & nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu --format=csv,noheader
            Write-Output "GPU Snapshot (post u=$u): $gpuSnap"
        }
        $summaryArgs += "rtx5060_u${u}=${csvBase}_stats.csv"
    }

    Write-Output "=== [5/5] Live fault-injection check (stop llama-server -> verify graceful degradation) ==="
    Stop-Process -Id $LlamaProc.Id -Force
    $LlamaProc = $null
    Start-Sleep -Seconds 1

    Invoke-ApiProbe -BaseUrl "http://127.0.0.1:$ApiPort" -Label "degraded"

    Write-Output "=== Markdown Summary ==="
    & $Python scripts/summarize_locust.py @summaryArgs
}
finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($LlamaProc -and -not $LlamaProc.HasExited) {
        Stop-Process -Id $LlamaProc.Id -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
