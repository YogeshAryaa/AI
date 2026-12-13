# Registers a Task Scheduler job: starts at boot and is restarted automatically (every minute, up to 999 times) if it stops.
# Run in an ADMIN PowerShell:  powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$root\scripts\run.ps1`"" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable
Register-ScheduledTask -TaskName "NlpNlgService" -Action $action -Trigger $trigger -Settings $settings -RunLevel Highest -Force
Start-ScheduledTask -TaskName "NlpNlgService"
Write-Host "Installed. Remove with: Unregister-ScheduledTask -TaskName NlpNlgService -Confirm:`$false"
