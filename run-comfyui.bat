@echo off
setlocal
cd /d "%~dp0ComfyUI"
if not exist ".venv\Scripts\python.exe" (
  echo ComfyUI Python environment is missing. Install ComfyUI requirements in ComfyUI\.venv first.
  exit /b 1
)
for /f %%i in ('".venv\Scripts\python.exe" -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"') do set "DEVICE=%%i"
if /I "%DEVICE%"=="cuda" (
  ".venv\Scripts\python.exe" main.py --listen 127.0.0.1 --port 8188
) else (
  echo Starting ComfyUI on CPU. Image generation will be slower.
  ".venv\Scripts\python.exe" main.py --cpu --listen 127.0.0.1 --port 8188
)
