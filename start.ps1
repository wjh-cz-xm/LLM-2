# ============================================
# LiteLLM Dashboard — 单一启动入口
# 用法: .\start.ps1
# ============================================
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"

$Base = "$PSScriptRoot"

# ---- 1. 清理系统代理（避免 Clash/V2Ray 干扰 localhost）----
$env:HTTP_PROXY = ""
$env:HTTPS_PROXY = ""
$env:http_proxy = ""
$env:https_proxy = ""
$env:ALL_PROXY = ""
$env:all_proxy = ""
$env:NO_PROXY = "127.0.0.1,localhost,.local"
$env:no_proxy = "127.0.0.1,localhost,.local"

# ---- 2. 加载 .env（key 与学号密码的唯一来源）----
$EnvFile = "$Base\.env"
if (-not (Test-Path $EnvFile)) {
    Write-Host "找不到 .env 文件！" -ForegroundColor Red
    Write-Host "请复制 .env.example 为 .env 并填入真实值：" -ForegroundColor Yellow
    Write-Host "    Copy-Item .env.example .env" -ForegroundColor White
    exit 1
}
Get-Content $EnvFile -Encoding UTF8 | ForEach-Object {
    $line = $_.Trim()
    if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
        $idx = $line.IndexOf("=")
        $key = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim()
        Set-Item -Path "Env:$key" -Value $val
    }
}
Write-Host "[start] 已加载 .env" -ForegroundColor Green

# ---- 3. 重建 LiteLLM config.yaml（单一数据源 models.yaml）----
Write-Host "[start] 构建 config.yaml ..." -NoNewline -ForegroundColor Cyan
Push-Location $Base
python build_config.py
Pop-Location
if ($LASTEXITCODE -ne 0) {
    Write-Host "config.yaml 构建失败" -ForegroundColor Red
    exit 1
}

# ---- 4. 启动 Dashboard（它托管 litellm/xiaodong/xmu-box 三个子进程）----
Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  LiteLLM Dashboard -> http://localhost:5000" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  LiteLLM  -> http://localhost:4000" -ForegroundColor DarkGray
Write-Host "  XiaoDong -> http://localhost:8800" -ForegroundColor DarkGray
Write-Host "  XMU Box  -> http://localhost:8801" -ForegroundColor DarkGray
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

Set-Location $Base\dashboard
python -m uvicorn server:app --host 127.0.0.1 --port 5000
