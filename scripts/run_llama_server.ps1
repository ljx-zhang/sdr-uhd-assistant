param(
    [string]$LlamaServerPath = "artifacts/runtime/b11095/llama-server.exe",
    [string]$ModelPath = "artifacts/models/qwen3-4b-gguf/Qwen3-4B-Q4_K_M.gguf",
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8080,
    [int]$Parallel = 4,
    [int]$SlotContext = 4096,
    [string]$KvCacheType = "q8_0",
    [switch]$Jinja
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ResolvedServer = Resolve-Path -LiteralPath (Join-Path $ProjectRoot $LlamaServerPath)
$ResolvedModel = Resolve-Path -LiteralPath (Join-Path $ProjectRoot $ModelPath)
$TotalContext = $SlotContext * [Math]::Max(1, $Parallel)

$ServerArgs = @(
    "-m", $ResolvedModel.Path,
    "--host", $BindHost,
    "--port", $Port,
    "-c", $TotalContext,
    "--parallel", $Parallel,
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
if ($Jinja) {
    $ServerArgs += "--jinja"
}

& $ResolvedServer.Path @ServerArgs
