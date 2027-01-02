# Log in to Certum SimplySign Desktop and expose the code signing certificate.
#
# Certum has no headless login, so this types into the desktop client. It runs only in
# a job that builds nothing and whose environment needs the owner's approval, because
# CERTUM_OTP_URI holds the long-lived seed of the signing account. Nothing typed here
# is printed, and no screenshot is taken: logs and artifacts of this repository are public.
param(
  [string]$Version = '9.4.4.92',
  [string]$Sha256 = '8EC420FC27798B86078B7BD02FE7152097E1B3005BAB51820EACA8E57DF84DA3',
  [Parameter(Mandatory)][string]$CertificateSerial
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/totp.ps1"
if (-not $env:CERTUM_USERNAME -or -not $env:CERTUM_OTP_URI) { throw 'CERTUM_USERNAME and CERTUM_OTP_URI are required' }

$uri = [Uri]$env:CERTUM_OTP_URI
if ($uri.Scheme -ne 'otpauth') { throw 'CERTUM_OTP_URI is not an otpauth URI' }
$query = [Web.HttpUtility]::ParseQueryString($uri.Query)
Write-Host "::add-mask::$($query['secret'])"
Write-Host "::add-mask::$env:CERTUM_USERNAME"
$algorithm = if ($query['algorithm']) { $query['algorithm'].ToUpper().Replace('-', '') } else { 'SHA1' }
$digits = if ($query['digits']) { [int]$query['digits'] } else { 6 }
$period = if ($query['period']) { [int]$query['period'] } else { 30 }
if ($algorithm -notin 'SHA1', 'SHA256', 'SHA512') { throw 'unsupported OTP algorithm' }

function Get-Code {
  # A code must outlive typing and the request; wait for the next one when it is about to expire.
  $left = $period - [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() % $period
  if ($left -lt 12) { Start-Sleep -Seconds ($left + 1) }
  $code = Get-Totp $query['secret'] $algorithm $digits $period ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())
  Write-Host "::add-mask::$code"
  $code
}

$app = "$env:ProgramFiles\Certum\SimplySign Desktop\SimplySignDesktop.exe"
if (-not (Test-Path $app)) {
  $msi = Join-Path ([IO.Path]::GetTempPath()) 'SimplySignDesktop.msi'
  $url = "https://files.certum.eu/software/SimplySignDesktop/Windows/$Version/SimplySignDesktop-$Version-64-bit-en.msi"
  & curl.exe -fsSL --retry 5 --retry-all-errors -o $msi $url
  if ($LASTEXITCODE) { throw 'SimplySign Desktop download failed' }
  if ((Get-FileHash $msi -Algorithm SHA256).Hash -ne $Sha256) { throw 'SimplySign Desktop hash mismatch' }
  $publisher = Get-AuthenticodeSignature $msi
  if ($publisher.Status -ne 'Valid' -or $publisher.SignerCertificate.Subject -notmatch 'O="?Asseco Data Systems') { throw 'SimplySign Desktop is not signed by its publisher' }
  $p = Start-Process msiexec.exe -ArgumentList "/i `"$msi`" /qn /norestart" -Wait -PassThru
  if ($p.ExitCode -notin 0, 3010) { throw "SimplySign Desktop install failed: $($p.ExitCode)" }
}

$settings = 'HKCU:\Software\Certum\SimplySign'
New-Item $settings -Force | Out-Null
@{ ShowLoginDialogOnStart = 1; Autostart = 0; LangID = 9 }.GetEnumerator() |
  ForEach-Object { Set-ItemProperty $settings $_.Key $_.Value -Type DWord }

function Get-Certificate {
  @(Get-ChildItem Cert:\CurrentUser\My | Where-Object { $_.SerialNumber -eq $CertificateSerial -and $_.HasPrivateKey })
}
function Get-Window { Get-Process *SimplySign* -ErrorAction SilentlyContinue | Where-Object MainWindowTitle | Select-Object -First 1 }

$shell = New-Object -ComObject WScript.Shell
(New-Object -ComObject Shell.Application).MinimizeAll()
Start-Process $app; Start-Sleep 5
$escape = { param($text) $text -replace '([+^%~(){}\[\]])', '{$1}' }
$found = @()
foreach ($attempt in 1..3) {
  for ($i = 0; $i -lt 10 -and -not (Get-Window); $i++) { Start-Process $app; Start-Sleep 3 }
  $window = Get-Window
  if (-not $window) { throw 'the SimplySign login window did not appear' }
  $code = Get-Code
  # Never type a secret into whatever else happens to have the focus.
  if (-not $shell.AppActivate($window.Id)) { throw 'the SimplySign login window cannot be focused' }
  Start-Sleep -Milliseconds 500
  $shell.SendKeys('^a'); $shell.SendKeys((& $escape $env:CERTUM_USERNAME)); Start-Sleep -Milliseconds 200
  $shell.SendKeys('{TAB}'); $shell.SendKeys('^a'); $shell.SendKeys($code); Start-Sleep -Milliseconds 200
  $shell.SendKeys('{ENTER}')
  for ($i = 0; $i -lt 20 -and -not ($found = @(Get-Certificate)); $i++) { Start-Sleep 2 }
  if ($found) { break }
  Write-Host "login attempt $attempt did not expose the certificate; window: $((Get-Window).MainWindowTitle)"
  if ($window = Get-Window) { [void]$shell.AppActivate($window.Id); $shell.SendKeys('{ENTER}'); Start-Sleep 1 }
}
if ($found.Count -ne 1) { throw "expected one certificate with the configured serial, found $($found.Count)" }

$signtool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\10.*\x64\signtool.exe" |
  Sort-Object { [version]$_.Directory.Parent.Name } | Select-Object -Last 1
if (-not $signtool) { throw 'signtool.exe not found' }
Write-Host "certificate $($found[0].Thumbprint), valid until $($found[0].NotAfter.ToString('u'))"
"thumbprint=$($found[0].Thumbprint)" >> $env:GITHUB_OUTPUT
"signtool=$($signtool.FullName)" >> $env:GITHUB_OUTPUT
