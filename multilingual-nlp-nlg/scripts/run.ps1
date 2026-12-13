# Starts the API (loads .env). Independent of VS Code - run it from any PowerShell window.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
.\.venv\Scripts\Activate.ps1
Get-Content .env | Where-Object { $_ -match '^\s*[^#].*=' } | ForEach-Object {
  $k, $v = $_ -split '=', 2; [Environment]::SetEnvironmentVariable($k.Trim(), $v.Trim(), "Process") }
$env:PYTHONPATH = (Get-Location).Path
$port = if ($env:PORT) { $env:PORT } else { 8080 }
python -m uvicorn app.main:app --host 127.0.0.1 --port $port --log-level info
