param(
    [string]$Repository = 'G:\TeessideBytesBackups\mysql',
    [int]$MaximumAgeHours = 36,
    [switch]$SelfTest
)
$ErrorActionPreference = 'Stop'

function Test-PictoGlyphSnapshot {
    param($Snapshot)
    if (-not $Snapshot -or $Snapshot.host -ne 'pictoglyph-academic-vps' -or $Snapshot.tags -notcontains 'pictoglyph-academic-db') { return $false }
    return (@($Snapshot.paths | Where-Object { $_ -match '^(?:[A-Za-z]:)?[\\/]pictoglyph_collaboration\.dump$helper = Join-Path $env:LOCALAPPDATA 'TeessideBytesBackup\get-restic-password.ps1'
$restic = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter 'restic_*.exe' -File -Recurse | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
$prior = $env:RESTIC_PASSWORD_COMMAND
try {
    if ($MaximumAgeHours -le 0) { throw 'Maximum age must be positive' }
    foreach ($path in @($Repository, $helper, $restic)) {
        if (-not $path -or -not (Test-Path -LiteralPath $path)) { throw 'Required repository or backup helper missing' }
    }
    $task = Get-ScheduledTaskInfo -TaskName 'PictoGlyph-PostgreSQL-Backup' -ErrorAction Stop
    $env:RESTIC_PASSWORD_COMMAND = 'powershell.exe -NoProfile -NonInteractive -File "' + $helper + '"'
    $json = & $restic -r $Repository --retry-lock 5m snapshots --json --host pictoglyph-academic-vps --tag pictoglyph-academic-db
    if ($LASTEXITCODE -ne 0) { throw "Unable to inspect snapshots: restic exit $LASTEXITCODE" }
    $snapshots = @($json -join "`n" | ConvertFrom-Json)
    $latest = $snapshots | Where-Object { Test-PictoGlyphSnapshot $_ } | Sort-Object { [DateTimeOffset]::Parse($_.time) } -Descending | Select-Object -First 1
    if (-not $latest) { throw 'No matching PictoGlyph snapshot' }
    $age = ([DateTimeOffset]::UtcNow - [DateTimeOffset]::Parse($latest.time)).TotalHours
    Write-Output ('Latest snapshot: {0}; age: {1:N1} hours; task result: {2}' -f $latest.short_id, $age, $task.LastTaskResult)
    if ($age -lt 0 -or $age -gt $MaximumAgeHours) { throw 'Snapshot timestamp is invalid or stale' }
    if ($task.LastTaskResult -ne 0) { throw 'Scheduled backup has not completed successfully' }
    Write-Output 'HEALTHY: Recent PictoGlyph snapshot and successful scheduled task'
} finally {
    if ($null -eq $prior) { Remove-Item Env:RESTIC_PASSWORD_COMMAND -ErrorAction SilentlyContinue } else { $env:RESTIC_PASSWORD_COMMAND = $prior }
}
 }).Count -eq 1)
}

if ($SelfTest) {
    foreach ($path in @('C:\pictoglyph_collaboration.dump', 'C:/pictoglyph_collaboration.dump', '/pictoglyph_collaboration.dump')) {
        $sample = [pscustomobject]@{ host = 'pictoglyph-academic-vps'; tags = @('pictoglyph-academic-db'); paths = @($path) }
        if (-not (Test-PictoGlyphSnapshot $sample)) { throw "Expected matching path: $path" }
    }
    foreach ($path in @('C:\other.dump', 'C:\other\pictoglyph_collaboration.dump', '/pictoglyph_collaboration.dump.bak')) {
        $sample.paths = @($path)
        if (Test-PictoGlyphSnapshot $sample) { throw "Unexpected matching path: $path" }
    }
    $sample.paths = @('C:\pictoglyph_collaboration.dump')
    $sample.host = 'teessidebytes-vps'
    if (Test-PictoGlyphSnapshot $sample) { throw 'Unexpected matching host' }
    $sample.host = 'pictoglyph-academic-vps'
    $sample.tags = @('teessidebytes-db')
    if (Test-PictoGlyphSnapshot $sample) { throw 'Unexpected matching tag' }
    Write-Output 'Snapshot selection regression tests passed'
    return
}
$helper = Join-Path $env:LOCALAPPDATA 'TeessideBytesBackup\get-restic-password.ps1'
$restic = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter 'restic_*.exe' -File -Recurse | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
$prior = $env:RESTIC_PASSWORD_COMMAND
try {
    if ($MaximumAgeHours -le 0) { throw 'Maximum age must be positive' }
    foreach ($path in @($Repository, $helper, $restic)) {
        if (-not $path -or -not (Test-Path -LiteralPath $path)) { throw 'Required repository or backup helper missing' }
    }
    $task = Get-ScheduledTaskInfo -TaskName 'PictoGlyph-PostgreSQL-Backup' -ErrorAction Stop
    $env:RESTIC_PASSWORD_COMMAND = 'powershell.exe -NoProfile -NonInteractive -File "' + $helper + '"'
    $json = & $restic -r $Repository --retry-lock 5m snapshots --json --host pictoglyph-academic-vps --tag pictoglyph-academic-db
    if ($LASTEXITCODE -ne 0) { throw "Unable to inspect snapshots: restic exit $LASTEXITCODE" }
    $snapshots = @($json -join "`n" | ConvertFrom-Json)
    $latest = $snapshots | Where-Object { $_ -and $_.host -eq 'pictoglyph-academic-vps' -and $_.tags -contains 'pictoglyph-academic-db' -and $_.paths -contains '/pictoglyph_collaboration.dump' } | Sort-Object { [DateTimeOffset]::Parse($_.time) } -Descending | Select-Object -First 1
    if (-not $latest) { throw 'No matching PictoGlyph snapshot' }
    $age = ([DateTimeOffset]::UtcNow - [DateTimeOffset]::Parse($latest.time)).TotalHours
    Write-Output ('Latest snapshot: {0}; age: {1:N1} hours; task result: {2}' -f $latest.short_id, $age, $task.LastTaskResult)
    if ($age -lt 0 -or $age -gt $MaximumAgeHours) { throw 'Snapshot timestamp is invalid or stale' }
    if ($task.LastTaskResult -ne 0) { throw 'Scheduled backup has not completed successfully' }
    Write-Output 'HEALTHY: Recent PictoGlyph snapshot and successful scheduled task'
} finally {
    if ($null -eq $prior) { Remove-Item Env:RESTIC_PASSWORD_COMMAND -ErrorAction SilentlyContinue } else { $env:RESTIC_PASSWORD_COMMAND = $prior }
}
