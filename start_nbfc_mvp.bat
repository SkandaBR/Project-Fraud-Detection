@echo off
setlocal
cd /d "%~dp0"
echo [1/2] Ensuring synthetic NBFC databases exist...
uv run python -m nbfc_assistant.data.generate
if errorlevel 1 exit /b 1
echo [2/2] Starting NBFC Fraud Investigation Assistant MVP (http://localhost:8501)...
uv run streamlit run nbfc_assistant/ui/app.py
