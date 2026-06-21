# ============================================
# 停止所有 LLM-2 相关进程
# 用法: .\stop.ps1
# ============================================
$names = @("litellm", "uvicorn")
$ports = @(5000, 4000, 8800, 8801)

foreach ($port in $ports) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        foreach ($c in $conns) {
            try {
                $proc = Get-Process -Id $c.OwningProcess -ErrorAction Stop
                Write-Host "停止端口 $port (PID $($c.OwningProcess), $($proc.ProcessName))" -ForegroundColor Yellow
                Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
            } catch {}
        }
    }
}
Write-Host "完成" -ForegroundColor Green
