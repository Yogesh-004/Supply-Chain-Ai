<#
.SYNOPSIS
  Read-only health check for the SupplyChain-AI deployment.

.DESCRIPTION
  Verifies Streamlit, datasets, model artifacts and (if a tunnel log exists)
  the public URL. Exits 0 when healthy, 1 when something is broken.
  Never starts, stops or restarts anything.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File deploy\healthcheck.ps1
#>
param([int]$Port = 8501)

$failed = 0
function Report([string]$name, [bool]$ok, [string]$detail) {
    if ($ok) { Write-Host "[ok]   $name -> $detail" -ForegroundColor Green }
    else     { Write-Host "[FAIL] $name -> $detail" -ForegroundColor Red; $script:failed++ }
}

$root = Split-Path -Parent $PSScriptRoot

# 1. Streamlit process + health endpoint.
#    Probe HTTP first: it is definitive. `Get-NetTCPConnection -State Listen`
#    can miss the socket (IPv6 :: / 0.0.0.0 dual bind, transient states), and
#    Streamlit runs as python.exe, not streamlit.exe.
$localHealth = $null
try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/_stcore/health" -UseBasicParsing -TimeoutSec 10
    $localHealth = "$($r.StatusCode) $($r.Content)".Trim()
} catch { $localHealth = $null }

$ok = ($localHealth -eq "200 ok")
Report "Streamlit http://127.0.0.1:$Port/_stcore/health" $ok `
    $(if ($ok) { $localHealth } else { "no response (server down?)" })

if (-not $ok) {
    # give a precise reason: port bound vs no process at all
    $bound = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue |
             Select-Object -First 1
    if ($bound) {
        $owner = Get-Process -Id $bound.OwningProcess -ErrorAction SilentlyContinue
        Write-Host "       port $Port is bound to PID $($bound.OwningProcess) ($($owner.ProcessName)) but not answering HTTP" -ForegroundColor Yellow
    } else {
        Write-Host "       no process is bound to port $Port" -ForegroundColor Yellow
    }
}

# 2. Required datasets
$m5 = @("sales_train_validation.csv","calendar.csv","sell_prices.csv")
foreach ($f in $m5) {
    $p = Join-Path $root "data\$f"
    Report "dataset data/$f" ((Test-Path $p) -and ((Get-Item $p).Length -gt 0)) "$([math]::Round((Get-Item $p).Length/1MB,1)) MB"
}
$dc = Join-Path $root "data\DataCoSupplyChainDataset.csv"
Report "dataset data/DataCoSupplyChainDataset.csv" ((Test-Path $dc) -and ((Get-Item $dc).Length -gt 0)) "$([math]::Round((Get-Item $dc).Length/1MB,1)) MB"

# 3. Model artifacts (2 ML models)
foreach ($f in @("demand_model.pkl","delay_model.cbm","delay_model_meta.json")) {
    $p = Join-Path $root "models\$f"
    Report "model models/$f" ((Test-Path $p) -and ((Get-Item $p).Length -gt 0)) "$((Get-Item $p).Length) bytes"
}

# 4. Metrics
$metrics = Join-Path $root "reports\metrics.json"
Report "reports/metrics.json" (Test-Path $metrics) $(if (Test-Path $metrics) { "present" } else { "missing" })

# 5. Tunnel process
$cf = Get-Process cloudflared -ErrorAction SilentlyContinue
Report "cloudflared tunnel process" ([bool]$cf) $(if ($cf) { "PID $($cf.Id -join ',')" } else { "not running - public URL is DOWN" })

# 6. Public URL from the most recent tunnel log
$log = Join-Path $root "deploy\tunnel.log"
if (Test-Path $log) {
    $m = Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -Last 1
    if ($m) {
        $u = $m.Matches[0].Value
        try {
            $h = Invoke-WebRequest -Uri "$u/_stcore/health" -UseBasicParsing -TimeoutSec 30
            Report "public URL $u" ($h.StatusCode -eq 200) "$($h.StatusCode) $($h.Content)"
        } catch {
            Report "public URL $u" $false $_.Exception.Message
        }
    }
} else {
    Write-Host "[--]   no deploy/tunnel.log - cannot determine public URL" -ForegroundColor DarkGray
}

Write-Host ""
if ($failed -eq 0) { Write-Host "HEALTHY" -ForegroundColor Green; exit 0 }
Write-Host "$failed check(s) FAILED" -ForegroundColor Red; exit 1
