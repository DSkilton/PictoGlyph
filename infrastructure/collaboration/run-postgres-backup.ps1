param(
    [Parameter(Mandatory=$true)][string]$IdentityFile,
    [Parameter(Mandatory=$true)][string]$KnownHostsFile,
    [string]$Repository = 'G:\TeessideBytesBackups\mysql'
)
$ErrorActionPreference = 'Stop'
$helper = Join-Path $env:LOCALAPPDATA 'TeessideBytesBackup\get-restic-password.ps1'
$restic = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter 'restic_*.exe' -File -Recurse | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
foreach ($path in @($IdentityFile, $KnownHostsFile, $Repository, $helper, $restic)) {
    if (-not $path -or -not (Test-Path -LiteralPath $path)) { throw 'Required backup file or repository missing' }
}
$ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
$prior = $env:RESTIC_PASSWORD_COMMAND
try {
    $env:RESTIC_PASSWORD_COMMAND = 'powershell.exe -NoProfile -NonInteractive -File "' + $helper + '"'
    & $restic -r $Repository backup --host pictoglyph-academic-vps --tag pictoglyph-academic-db --stdin-filename pictoglyph_collaboration.dump --stdin-from-command -- $ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes -o ConnectTimeout=15 -o "UserKnownHostsFile=$KnownHostsFile" -i $IdentityFile -p 64321 pgbackup@vps-695eb287.vps.ovh.net
    if ($LASTEXITCODE -ne 0) { throw "PictoGlyph backup failed: restic exit $LASTEXITCODE" }
} finally {
    if ($null -eq $prior) { Remove-Item Env:RESTIC_PASSWORD_COMMAND -ErrorAction SilentlyContinue } else { $env:RESTIC_PASSWORD_COMMAND = $prior }
}
