#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Starting Telco Churn on http://127.0.0.1:8000 ..."
exec python3 -m app.launch
