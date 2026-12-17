#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Starting Telco Churn Telemetry Engine on http://127.0.0.1:8000 ..."
(
  sleep 2
  if command -v open >/dev/null 2>&1; then
    open "http://127.0.0.1:8000"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://127.0.0.1:8000" >/dev/null 2>&1 || true
  fi
) &
python3 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
