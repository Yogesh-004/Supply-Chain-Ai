#!/usr/bin/env bash
#
# Read-only health check for the SupplyChain-AI deployment (Linux / macOS).
# POSIX equivalent of deploy/healthcheck.ps1.
#
# Verifies Streamlit, the datasets, the model artifacts and (if a tunnel log
# exists) the public URL. Exits 0 when healthy, 1 when a check fails.
# NEVER starts, stops or restarts anything.
#
# Usage:
#   ./deploy/healthcheck.sh          # default port 8501
#   ./deploy/healthcheck.sh 8501

set -uo pipefail

PORT="${1:-8501}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAILED=0

report() {
    # report <name> <ok:0|1> <detail>
    if [ "$2" -eq 0 ]; then
        printf '[ok]   %s -> %s\n' "$1" "$3"
    else
        printf '[FAIL] %s -> %s\n' "$1" "$3"
        FAILED=$((FAILED + 1))
    fi
}

http_probe() {
    # http_probe <url> -> prints "STATUS BODY" or nothing on failure
    if command -v curl >/dev/null 2>&1; then
        curl -fsS --max-time "${2:-10}" "$1" 2>/dev/null | head -c 200
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- --timeout="${2:-10}" "$1" 2>/dev/null | head -c 200
    fi
}

file_size() {
    # GNU first, BSD/macOS second (stat flags differ).
    if stat -c%s "$1" 2>/dev/null; then return; fi
    stat -f%z "$1" 2>/dev/null
}

tunnel_running() {
    # pgrep under MSYS/Git Bash only sees MSYS processes, so a native Windows
    # cloudflared.exe is invisible to it. Fall back to tasklist when present.
    if command -v pgrep >/dev/null 2>&1 && pgrep -x cloudflared >/dev/null 2>&1; then
        return 0
    fi
    if command -v tasklist >/dev/null 2>&1; then
        tasklist 2>/dev/null | grep -qi '^cloudflared' && return 0
    fi
    return 1
}

# ---------------------------------------------------------------- 1. Streamlit
# HTTP probe is authoritative: socket-state checks differ across platforms.
BODY="$(http_probe "http://127.0.0.1:${PORT}/_stcore/health" 10)"
if [ "$BODY" = "ok" ]; then
    report "Streamlit http://127.0.0.1:${PORT}/_stcore/health" 0 "200 ok"
else
    report "Streamlit http://127.0.0.1:${PORT}/_stcore/health" 1 "no response (server down?)"
fi

# ------------------------------------------------------- 2. Required datasets
for f in sales_train_validation.csv calendar.csv sell_prices.csv; do
    p="$ROOT/data/$f"
    if [ -s "$p" ]; then
        report "dataset data/$f" 0 "$(file_size "$p" | awk '{printf "%.1f MB", $1/1048576}')"
    else
        report "dataset data/$f" 1 "missing or empty"
    fi
done

p="$ROOT/data/DataCoSupplyChainDataset.csv"
if [ -s "$p" ]; then
    report "dataset data/DataCoSupplyChainDataset.csv" 0 "$(file_size "$p" | awk '{printf "%.1f MB", $1/1048576}')"
else
    report "dataset data/DataCoSupplyChainDataset.csv" 1 "missing or empty"
fi

# --------------------------------------------------- 3. Model artifacts (2 ML)
for f in demand_model.pkl delay_model.cbm delay_model_meta.json; do
    p="$ROOT/models/$f"
    if [ -s "$p" ]; then
        report "model models/$f" 0 "$(file_size "$p" | awk '{printf "%d bytes", $1}')"
    else
        report "model models/$f" 1 "missing or empty"
    fi
done

# ----------------------------------------------------------------- 4. Metrics
if [ -s "$ROOT/reports/metrics.json" ]; then
    report "reports/metrics.json" 0 "present"
else
    report "reports/metrics.json" 1 "missing"
fi

# ------------------------------------------- 5. Public URL (authoritative probe)
URL=""
LOG="$ROOT/deploy/tunnel.log"
if [ -f "$LOG" ]; then
    URL="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG" | tail -n 1)"
fi

PUB_OK=1
if [ -n "$URL" ]; then
    BODY="$(http_probe "$URL/_stcore/health" 30)"
    if [ "$BODY" = "ok" ]; then
        report "public URL $URL" 0 "200 ok"
        PUB_OK=0
    else
        report "public URL $URL" 1 "no response"
    fi
else
    printf '[--]   no public URL recorded in %s\n' "${LOG:-'(no tunnel log)'}"
fi

# ------------------------------------------------------- 6. Tunnel process
# Advisory: the HTTP probe above is authoritative. A healthy public URL with an
# undetectable process is normal under MSYS, not a failure.
if tunnel_running; then
    report "cloudflared tunnel process" 0 "running"
elif [ "$PUB_OK" -eq 0 ]; then
    report "cloudflared tunnel process" 0 "not visible to pgrep (MSYS/Windows), but public URL is healthy"
else
    report "cloudflared tunnel process" 1 "not running - public URL is DOWN"
fi

printf '\n'
if [ "$FAILED" -eq 0 ]; then
    printf 'HEALTHY\n'
    exit 0
fi
printf '%d check(s) FAILED\n' "$FAILED"
exit 1
