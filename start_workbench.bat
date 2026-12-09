@echo off
REM Starts the UPI Fraud Investigation Workbench (Streamlit) at http://localhost:8501
REM Double-click this file, or run it from a terminal. Close this window to stop the app.
cd /d "%~dp0"
set "UV=uv"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
echo Starting the workbench... your browser will open at http://localhost:8501
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8501"
"%UV%" run streamlit run src/ui/app.py --server.headless true
echo.
echo The workbench stopped. If you saw an error above, copy it to Claude.
pause
