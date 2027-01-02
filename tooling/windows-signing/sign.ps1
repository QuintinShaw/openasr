param([ValidateNotNullOrEmpty()][string[]]$Path, [switch]$VerifyOnly)

$certumThumbprint = '63719E47107E1C9E3E132AA1F45C5C7180EBD7A0'
$timestampUrl = 'http://time.certum.pl'
# The login script dot-sources this file only for the certificate pin.
if ($MyInvocation.InvocationName -eq '.') { return }

$ErrorActionPreference = 'Stop'
if (-not $Path) { throw 'Provide at least one file with -Path' }
$signtool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\10.*\x64\signtool.exe" |
  Sort-Object { [version]$_.Directory.Parent.Name } | Select-Object -Last 1
if (-not $signtool) { throw 'signtool.exe not found' }

foreach ($file in (Get-Item -LiteralPath $Path)) {
  if ($file -isnot [IO.FileInfo]) { throw "Not a file: $file" }
  foreach ($attempt in $(if (-not $VerifyOnly) { 1..3 })) {
    # No /as: sign the file's primary signature, not an additional signature.
    $p = Start-Process $signtool.FullName -PassThru -NoNewWindow -ArgumentList (
      "sign /sha1 $certumThumbprint /fd sha256 /tr $timestampUrl /td sha256 /v `"$($file.FullName)`""
    )
    $null = $p.Handle
    if (-not $p.WaitForExit(120000)) {
      $p.Kill()
      throw "Signing timed out for $($file.FullName)"
    }
    if (-not $p.ExitCode) { break }
    if ($attempt -eq 3) { throw "Signing failed for $($file.FullName): $($p.ExitCode)" }
    # SignTool reports timestamp failures as a nonzero exit, including warnings.
    Start-Sleep 10
  }

  # Validate Windows trust and inspect the same embedded signature. A catalog
  # entry alone is not evidence that the downloaded file carries our signature.
  $signature = Get-AuthenticodeSignature -LiteralPath $file.FullName
  if ($signature.Status -ne 'Valid' -or $signature.SignatureType -ne 'Authenticode' -or
      $signature.SignerCertificate.Thumbprint -ne $certumThumbprint -or -not $signature.TimeStamperCertificate) {
    throw "Expected a valid embedded, timestamped Certum signature on $($file.FullName)"
  }
}
