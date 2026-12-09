#!/usr/bin/env bash
#
# SupplyChain-AI deployment recovery + health check (Linux / macOS).
# POSIX equivalent of deploy/start.ps1.
#
# Starts Streamlit (port 8501) and a Cloudflare Quick Tunnel if they are not
# already running, then verifies both are healthy. Idempotent: safe to re-run,
# it only starts what is missing.
#
# IMPORTANT: a Cloudflare Quick Tunnel URL is RANDOM PER SESSION. If the tunnel
# process dies, the previous URL is gone forever (DNS returns NXDOMAIN) and a
# NEW URL is printed. For a permanent hostname use a named tunnel or a PaaS —
# see the "Deployment plan" section of README.md.
#
# Usage:
#   ./deploy/start.sh              # Streamlit + tunnel
#   ./deploy/start.sh --no-tunnel  # Streamlit only
#
# Requires: python3 (with requirements.txt installed), curl, and either
# `cloudflared` on PATH or a cloudflared binary at $CLOUDFLARED.

set -uo pipefail

PORT=8501
NO_TUNNEL=0
for arg in "$@"; do
    case "$arg" in
        --no-tunnel) NO_TUNNEL=1 ;;
        --port=*) PORT="${arg#--port=}" ;;
        *) printf 'unknown argument: %s\n' "$arg" >&2; exit 2 ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

# Pick a Python that actually executes. On Windows, `python3` often resolves to
# the Microsoft Store app-execution alias, which does not run Python at all.
PY=""
for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys' >/dev/null 2>&1; then
        PY="$candidate"
        break
    fi
done
if [ -z "$PY" ]; then
    printf '[FAIL] no working Python interpreter found (tried python3, python)\n' >&2
    printf '       install Python 3.9+ and: pip install -r requirements.txt\n' >&2
    exit 1
fi

http_ok() {
    command -v curl >/dev/null 2>&1 && curl -fsS --max-time 3 "$1" >/dev/null 2>&1
}

tunnel_running() {
    # pgrep under MSYS/Git Bash only sees MSYS processes, so a native Windows
    # cloudflared.exe is invisible to it. Fall back to tasklist when present.
    # Without this the script would start a duplicate tunnel.
    if command -v pgrep >/dev/null 2>&1 && pgrep -x cloudflared >/dev/null 2>&1; then
        return 0
    fi
    if command -v tasklist >/dev/null 2>&1; then
        tasklist 2>/dev/null | grep -qi '^cloudflared' && return 0
    fi
    return 1
}

tunnel_pid() {
    if command -v pgrep >/dev/null 2>&1; then
        local p
        p="$(pgrep -x cloudflared 2>/dev/null | tr '\n' ',' | sed 's/,$//')"
        if [ -n "$p" ]; then
            printf '%s' "$p"
            return
        fi
    fi
    # MSYS: pgrep sees nothing, so read the PID column from tasklist.
    if command -v tasklist >/dev/null 2>&1; then
        tasklist 2>/dev/null | awk 'tolower($1) ~ /^cloudflared/ {print $2}' | paste -sd, -
    fi
}

# ---------------------------------------------------------------- Streamlit
if http_ok "http://127.0.0.1:${PORT}/_stcore/health"; then
    printf '[ok] Streamlit already healthy on :%s\n' "$PORT"
else
    printf '[..] starting Streamlit on :%s\n' "$PORT"
    "$PY" -m streamlit run app.py \
        --server.headless true \
        --server.port "$PORT" \
        --browser.gatherUsageStats false \
        >"$ROOT/deploy/streamlit.log" 2>&1 &
    deadline=$(( $(date +%s) + 60 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        http_ok "http://127.0.0.1:${PORT}/_stcore/health" && break
        sleep 2
    done
    if http_ok "http://127.0.0.1:${PORT}/_stcore/health"; then
        printf '[ok] Streamlit is up and healthy\n'
    else
        printf '[FAIL] Streamlit did not become healthy on :%s within 60s\n' "$PORT"
        printf '       see %s/deploy/streamlit.log\n' "$ROOT"
    fi
fi

BODY="$(curl -fsS --max-time 10 "http://127.0.0.1:${PORT}/_stcore/health" 2>/dev/null)"
printf '     local health -> %s\n' "${BODY:-no response}"

# ------------------------------------------------------------------- Tunnel
CLOUDFLARED="${CLOUDFLARED:-$(command -v cloudflared 2>/dev/null || true)}"

if tunnel_running; then
    printf '[ok] cloudflared already running (PID %s)\n' "$(tunnel_pid)"
    printf '     NOTE: if this is a NEW process, the old URL is dead. Check the log for the URL.\n'
elif [ "$NO_TUNNEL" -eq 1 ]; then
    printf '[--] tunnel skipped (--no-tunnel)\n'
elif [ -z "$CLOUDFLARED" ]; then
    printf '[FAIL] cloudflared not found. Install it or set CLOUDFLARED=/path/to/cloudflared\n'
else
    printf '[..] starting Cloudflare Quick Tunnel -> http://localhost:%s\n' "$PORT"
    printf '     A NEW random URL will be printed below.\n'
    "$CLOUDFLARED" tunnel --url "http://localhost:${PORT}" --no-autoupdate \
        >"$ROOT/deploy/tunnel.log" 2>&1 &
    sleep 12
fi

# -------------------------------------------------------------- report URL
LOG="$ROOT/deploy/tunnel.log"
if [ -f "$LOG" ]; then
    URL="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG" | tail -n 1)"
    if [ -n "$URL" ]; then
        printf '\nPUBLIC URL: %s\n' "$URL"
        PUB="$(curl -fsS --max-time 30 "$URL/_stcore/health" 2>/dev/null)"
        printf '     public health -> %s\n' "${PUB:-no response}"
    else
        printf '[..] no URL found in %s yet (tunnel may still be negotiating)\n' "$LOG"
    fi
else
    printf '[--] no tunnel log yet\n'
fi

printf '\nLocal app: http://localhost:%s\n' "$PORT"
