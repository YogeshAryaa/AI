# Offline training pipeline (never runs inside the API). Needs: pip install -r requirements-training.txt
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
python -m training.prepare_data --n 6000
python -m training.train_intent --activate
python -m training.train_span_ranker
python -m training.train_nlg --epochs 22 --batch-size 32      # use --batch-size 4 for the spec baseline (much slower)
python -m training.promote_model --component nlg --version v2  # replace v2 with the version printed above
python -m training.evaluate --label manual
