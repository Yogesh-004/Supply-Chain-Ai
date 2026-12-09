<#
.SYNOPSIS
  SupplyChain-AI deployment recovery + health check.

.DESCRIPTION
  Starts Streamlit (port 8501) and a Cloudflare Quick Tunnel if they are not
  already running, then verifies both are healthy.

  IMPORTANT: a Cloudflare Quick Tunnel URL is RANDOM PER SESSION. If the tunnel
  process dies, the previous URL is gone forever (DNS returns NXDOMAIN) and a
  NEW URL is printed below. To keep a permanent URL, use a named tunnel with a
  Cloudflare account (see README "Deployment").

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File deploy\start.ps1
#>
param(
    [int]$Port = 8501,
    [switch]$NoTunnel
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Test-PortListening([int]$p) {
    # "Already running" = the port is bound (even if still booting), so we never
    # spawn a duplicate instance that would fail to bind.
    return [bool](Get-NetTCPConnection -LocalPort $p -ErrorAction SilentlyContinue |
                  Select-Object -First 1)
}

function Test-HttpHealthy([int]$p) {
    # Definitive readiness check: Streamlit dual-binds IPv4/IPv6 and socket
    # state alone can be misleading.
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$p/_stcore/health" -UseBasicParsing -TimeoutSec 3
        return ($r.StatusCode -eq 200 -and $r.Content -eq "ok")
    } catch { return $false }
}

function Invoke-Health([string]$url, [int]$timeoutSec = 10) {
    try {
        $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec $timeoutSec
        return "$($r.StatusCode) $($r.Content)".Trim()
    } catch {
        return "FAILED: $($_.Exception.Message)"
    }
}

# ---------------------------------------------------------------- Streamlit
if (Test-PortListening $Port) {
    Write-Host "[ok] Streamlit already listening on :$Port" -ForegroundColor Green
} else {
    Write-Host "[..] starting Streamlit on :$Port" -ForegroundColor Yellow
    Start-Process -FilePath "python" `
        -ArgumentList "-m","streamlit","run","app.py",
                       "--server.headless","true",
                       "--server.port","$Port",
                       "--browser.gatherUsageStats","false" `
        -WorkingDirectory $root -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(60)
    while (-not (Test-HttpHealthy $Port) -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
    }
    if (Test-HttpHealthy $Port) { Write-Host "[ok] Streamlit is up and healthy" -ForegroundColor Green }
    else { Write-Host "[FAIL] Streamlit did not become healthy on :$Port within 60s" -ForegroundColor Red }
}

$local = Invoke-Health "http://localhost:$Port/_stcore/health"
Write-Host "     local health -> $local"

# ------------------------------------------------------------------- Tunnel
$cf = Join-Path $env:TEMP "opencode\cloudflared.exe"
if (-not (Test-Path $cf)) {
    Write-Host "[..] downloading cloudflared" -ForegroundColor Yellow
    Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" `
        -OutFile $cf -UseBasicParsing
}

$alreadyRunning = Get-Process cloudflared -ErrorAction SilentlyContinue
if ($alreadyRunning) {
    Write-Host "[ok] cloudflared already running (PID $($alreadyRunning.Id -join ','))" -ForegroundColor Green
    Write-Host "     NOTE: if this is a NEW process, the old URL is dead. Check the log for the URL."
} elseif ($NoTunnel) {
    Write-Host "[--] tunnel skipped (-NoTunnel)" -ForegroundColor DarkGray
} else {
    Write-Host "[..] starting Cloudflare Quick Tunnel -> http://localhost:$Port" -ForegroundColor Yellow
    Write-Host "     A NEW random URL will be printed in the log below." -ForegroundColor Yellow
    Start-Process -FilePath $cf `
        -ArgumentList "tunnel","--url","http://localhost:$Port","--no-autoupdate" `
        -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput "$root\deploy\tunnel.log" `
        -RedirectStandardError "$root\deploy\tunnel.err.log"
    Start-Sleep -Seconds 12
}

# -------------------------------------------------------------- report URL
$tunnelLog = Join-Path $root "deploy\tunnel.log"
if (Test-Path $tunnelLog) {
    $url = Select-String -Path $tunnelLog -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" |
           Select-Object -Last 1
    if ($url) {
        $u = ($url.Matches[0].Value)
        Write-Host ""
        Write-Host "PUBLIC URL: $u" -ForegroundColor Cyan
        $h = Invoke-Health "$u/_stcore/health" 30
        Write-Host "     public health -> $h"
    } else {
        Write-Host "[..] no URL found in $tunnelLog yet (tunnel may still be negotiating)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Local app: http://localhost:$Port" -ForegroundColor Cyan
