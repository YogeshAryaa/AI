#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/ComfyUI"
PYTHON=".venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "ComfyUI Python environment is missing. Create .venv and install requirements.txt first." >&2
  exit 1
fi
if "$PYTHON" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
  exec "$PYTHON" main.py --listen 127.0.0.1 --port 8188
else
  echo "Starting ComfyUI on CPU. Image generation will be slower."
  exec "$PYTHON" main.py --cpu --listen 127.0.0.1 --port 8188
fi
