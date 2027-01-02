$ErrorActionPreference = 'Stop'
foreach ($script in (Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.ps1' -File)) {
  $errors = $null
  [void][Management.Automation.Language.Parser]::ParseFile($script.FullName, [ref]$null, [ref]$errors)
  if ($errors) { throw ($errors -join "`n") }
}

# RFC 6238 test vectors; these are public fixtures, not account credentials.
. "$PSScriptRoot/totp.ps1"
$sha1 = 'GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ'
$sha256 = 'GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZA'
$cases = @(, @($sha1, 'SHA1', 59, '94287082')) + , @($sha256, 'SHA256', 59, '46119246') + , @($sha256, 'SHA256', 20000000000, '77737706')
foreach ($case in $cases) {
  $got = Get-Totp $case[0] $case[1] 8 30 $case[2]
  if ($got -ne $case[3]) { throw "$($case[1]) at $($case[2]): $got, expected $($case[3])" }
}

. "$PSScriptRoot/release-layout.ps1"
$root = [IO.Directory]::CreateTempSubdirectory('windows-release-layout-').FullName
try {
  $hostRow = @{ distribution = 'host'; asset = 'windows-x86_64'; binary_name = 'openasr.exe' }
  $pluginRow = @{ distribution = 'plugin'; asset = 'windows-x86_64-vulkan'; provider = 'vulkan' }
  $hostArchive = 'openasr-1.2.3-windows-x86_64'
  $pluginArchive = 'openasr-1.2.3-windows-x86_64-vulkan'
  New-Item -ItemType Directory -Path "$root/$hostArchive", "$root/$pluginArchive-vendor" | Out-Null
  New-Item -ItemType File -Path "$root/$hostArchive/openasr.exe", "$root/$hostArchive/ggml-base.dll", `
    "$root/$hostArchive/README.md", "$root/$pluginArchive.dll", "$root/$pluginArchive-vendor/vulkan-1.dll" | Out-Null
  $hostPaths = @(Get-WindowsReleasePePaths $hostRow '1.2.3' $root)
  $pluginPaths = @(Get-WindowsReleasePePaths $pluginRow '1.2.3' $root)
  if (($hostPaths -join ',') -ne "$hostArchive/openasr.exe,$hostArchive/ggml-base.dll" -or
      ($pluginPaths -join ',') -ne "$pluginArchive.dll") {
    throw 'Windows signing must select the built host and plugin PEs only'
  }
} finally {
  Remove-Item -LiteralPath $root -Recurse -Force
}
Write-Host 'Windows signing syntax, RFC 6238 vectors and PE layout passed'
