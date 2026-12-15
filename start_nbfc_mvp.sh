#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "[1/2] Ensuring synthetic NBFC databases exist..."
uv run python -m nbfc_assistant.data.generate
echo "[2/2] Starting NBFC Fraud Investigation Assistant MVP (http://localhost:8501)..."
uv run streamlit run nbfc_assistant/ui/app.py
