param(
  [Parameter(Mandatory)][string]$MatrixJson,
  [Parameter(Mandatory)][string]$Version,
  [Parameter(Mandatory)][string]$StagedRoot,
  [Parameter(Mandatory)][string]$SignedRoot,
  [Parameter(Mandatory)][string]$SignTool,
  [Parameter(Mandatory)][string]$Thumbprint,
  [switch]$AllowMissingExperimental
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/release-layout.ps1"

$expectedThumbprint = '63719E47107E1C9E3E132AA1F45C5C7180EBD7A0'
if ($Thumbprint -ne $expectedThumbprint) { throw "Unexpected SimplySign certificate: $Thumbprint" }

$files = @(foreach ($row in (ConvertFrom-Json $MatrixJson)) {
  $distRoot = Join-Path $StagedRoot $row.target
  if (-not (Test-Path -LiteralPath $distRoot -PathType Container)) {
    if ($AllowMissingExperimental -and $row.experimental) { continue }
    throw "No staged files for $($row.target)"
  }
  foreach ($path in (Get-WindowsReleasePePaths $row $Version $distRoot)) {
    [pscustomobject]@{
      Source = (Get-Item -LiteralPath (Join-Path $distRoot $path)).FullName
      Destination = Join-Path $SignedRoot "$($row.target)/$path"
    }
  }
})
if (-not $files) { throw 'No Windows PEs to sign' }

foreach ($file in $files) {
  # Use the interactive client's existing session, but time out if a PIN
  # prompt or other blocking dialog appears on the unattended runner.
  # The public timestamp server fails now and then, hence the retries.
  foreach ($attempt in 1..3) {
    $p = Start-Process $SignTool -PassThru -NoNewWindow -ArgumentList (
      "sign /sha1 $Thumbprint /fd sha256 /tr http://time.certum.pl /td sha256 /v `"$($file.Source)`""
    )
    $null = $p.Handle
    if (-not $p.WaitForExit(120000)) {
      $p.Kill()
      throw "Signing timed out for $($file.Source)"
    }
    if (-not $p.ExitCode) { break }
    if ($attempt -eq 3) { throw "Signing failed for $($file.Source): $($p.ExitCode)" }
    Start-Sleep 10
  }

  & $SignTool verify /pa /all /tw /v $file.Source
  if ($LASTEXITCODE) { throw "Signature verification failed for $($file.Source): $LASTEXITCODE" }
  $signature = Get-AuthenticodeSignature -LiteralPath $file.Source
  if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Thumbprint -ne $expectedThumbprint -or
      -not $signature.TimeStamperCertificate) {
    throw "Expected a valid timestamped Certum signature on $($file.Source)"
  }
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $file.Destination) | Out-Null
  Copy-Item -LiteralPath $file.Source -Destination $file.Destination
}
