$ErrorActionPreference = 'Stop'
$signingDir = Join-Path $PSScriptRoot '../../tooling/windows-signing'
foreach ($script in (Get-ChildItem -LiteralPath $signingDir -Filter '*.ps1' -File)) {
  $errors = $null
  [void][Management.Automation.Language.Parser]::ParseFile($script.FullName, [ref]$null, [ref]$errors)
  if ($errors) { throw ($errors -join "`n") }
}

# RFC 6238 test vectors; these are public fixtures, not account credentials.
. "$signingDir/totp.ps1"
$sha1 = 'GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ'
$sha256 = 'GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZA'
$cases = @(, @($sha1, 'SHA1', 59, '94287082')) + , @($sha256, 'SHA256', 59, '46119246') + , @($sha256, 'SHA256', 20000000000, '77737706')
foreach ($case in $cases) {
  $got = Get-Totp $case[0] $case[1] 8 30 $case[2]
  if ($got -ne $case[3]) { throw "$($case[1]) at $($case[2]): $got, expected $($case[3])" }
}
Write-Host 'Windows signing syntax and RFC 6238 vectors passed'
