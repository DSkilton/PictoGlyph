$ErrorActionPreference = 'Stop'
$folder = Join-Path $env:LOCALAPPDATA 'PictoGlyphBackup'
$backup = Join-Path $folder 'run-postgres-backup.ps1'
$health = Join-Path $folder 'check-postgres-backup-health.ps1'
$key = Join-Path $env:USERPROFILE '.ssh\id_ed25519_pictoglyph_backup'
$hosts = Join-Path $env:USERPROFILE '.ssh\known_hosts'
foreach ($path in @($backup, $health, $key, $hosts)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing required file: $path" }
}
$names = @('PictoGlyph-PostgreSQL-Backup', 'PictoGlyph-Backup-Health')
foreach ($name in $names) {
    if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) { throw "Refusing to replace existing task: $name" }
}
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
$exe = Join-Path $PSHOME 'powershell.exe'
$backupAction = New-ScheduledTaskAction -Execute $exe -Argument ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{0}" -IdentityFile "{1}" -KnownHostsFile "{2}"' -f $backup, $key, $hosts) -WorkingDirectory $folder
$healthAction = New-ScheduledTaskAction -Execute $exe -Argument ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{0}"' -f $health) -WorkingDirectory $folder
Register-ScheduledTask -TaskName $names[0] -Action $backupAction -Trigger (New-ScheduledTaskTrigger -Daily -At 03:00) -Principal $principal -Settings $settings -Description 'Encrypted academic PostgreSQL backup to existing Restic repository'
Register-ScheduledTask -TaskName $names[1] -Action $healthAction -Trigger (New-ScheduledTaskTrigger -Daily -At 09:15) -Principal $principal -Settings $settings -Description 'Independent PictoGlyph snapshot freshness and backup task result'
