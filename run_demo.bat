@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv\Scripts\python.exe not found. Please create venv and install requirements.txt first.
    exit /b 1
)

".venv\Scripts\python.exe" -m scripts.verify_quickstart --config config.yaml --limit 5 --output-dir outputs\demo
if errorlevel 1 (
    echo [FAIL] Demo verification failed.
    exit /b 1
)

echo [DONE] Demo report generated: outputs\demo\report.html
endlocal
