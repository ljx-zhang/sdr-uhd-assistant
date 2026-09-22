param(
    [string]$LlamaServerPath = "artifacts/runtime/b11095/llama-server.exe",
    [string]$ModelPath = "artifacts/models/qwen3-4b-gguf/Qwen3-4B-Q4_K_M.gguf"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ResolvedServer = Resolve-Path -LiteralPath (Join-Path $ProjectRoot $LlamaServerPath)
$ResolvedModel = Resolve-Path -LiteralPath (Join-Path $ProjectRoot $ModelPath)

& $ResolvedServer.Path -m $ResolvedModel.Path --host 127.0.0.1 --port 8080 `
    -c 4096 --gpu-layers all --reasoning off --reasoning-format none `
    --offline --no-webui --cache-prompt
