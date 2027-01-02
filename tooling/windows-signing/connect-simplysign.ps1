# Log in to Certum SimplySign Desktop and expose the code signing certificate.
#
# Certum has no headless login, so this types into the desktop client. It runs only in
# a job that builds nothing and whose environment needs the owner's approval, because
# CERTUM_OTP_URI holds the long-lived seed of the signing account. Nothing typed here
# is printed, and no screenshot is taken: logs and artifacts of this repository are public.
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/sign.ps1"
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
  $version = '9.4.4.92'
  $url = "https://files.certum.eu/software/SimplySignDesktop/Windows/$version/SimplySignDesktop-$version-64-bit-en.msi"
  & curl.exe -fsSL --retry 5 --retry-all-errors -o $msi $url
  if ($LASTEXITCODE) { throw 'SimplySign Desktop download failed' }
  if ((Get-FileHash $msi -Algorithm SHA256).Hash -ne '8EC420FC27798B86078B7BD02FE7152097E1B3005BAB51820EACA8E57DF84DA3') {
    throw 'SimplySign Desktop hash mismatch'
  }
  $publisher = Get-AuthenticodeSignature $msi
  if ($publisher.Status -ne 'Valid' -or $publisher.SignerCertificate.Subject -notmatch 'O="?Asseco Data Systems') { throw 'SimplySign Desktop is not signed by its publisher' }
  $p = Start-Process msiexec.exe -ArgumentList "/i `"$msi`" /qn /norestart" -Wait -PassThru
  if ($p.ExitCode -notin 0, 3010) { throw "SimplySign Desktop install failed: $($p.ExitCode)" }
}

$settings = 'HKCU:\Software\Certum\SimplySign'
New-Item $settings -Force | Out-Null
@{ ShowLoginDialogOnStart = 1; Autostart = 0; LangID = 9 }.GetEnumerator() |
  ForEach-Object { Set-ItemProperty $settings $_.Key $_.Value -Type DWord }

Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
# What the client's windows say, without the input fields: the only explanation of a refused login.
function Get-ClientText {
  $all = [Windows.Automation.Condition]::TrueCondition
  foreach ($id in (Get-Process SimplySignDesktop -ErrorAction SilentlyContinue).Id) {
    $mine = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::ProcessIdProperty, $id)
    foreach ($window in [Windows.Automation.AutomationElement]::RootElement.FindAll('Children', $mine)) {
      foreach ($part in $window.FindAll('Subtree', $all)) {
        if ($part.Current.ClassName -notmatch 'EDIT' -and $part.Current.Name) { $part.Current.Name }
      }
    }
  }
}

$shell = New-Object -ComObject WScript.Shell
(New-Object -ComObject Shell.Application).MinimizeAll()
$escape = { param($text) $text -replace '([+^%~(){}\[\]])', '{$1}' }
foreach ($attempt in 1..2) {
  # A refused login leaves dialogs behind, so every attempt starts with a fresh client.
  Get-Process SimplySignDesktop -ErrorAction SilentlyContinue | Stop-Process -Force -PassThru | Wait-Process
  $client = Start-Process $app -PassThru
  for ($i = 0; $i -lt 30 -and -not $client.MainWindowTitle; $i++) { Start-Sleep 1; $client.Refresh() }
  Start-Sleep 2
  $code = Get-Code
  # Never type a secret into whatever else happens to have the focus.
  if (-not $shell.AppActivate($client.Id)) { throw 'the SimplySign login window cannot be focused' }
  Start-Sleep -Milliseconds 500
  $shell.SendKeys('^a'); $shell.SendKeys((& $escape $env:CERTUM_USERNAME)); Start-Sleep -Milliseconds 200
  $shell.SendKeys('{TAB}'); $shell.SendKeys('^a'); $shell.SendKeys($code); Start-Sleep -Milliseconds 200
  $shell.SendKeys('{ENTER}')
  $sent = [Diagnostics.Stopwatch]::StartNew()
  while ($sent.Elapsed.TotalSeconds -lt 90) {
    if ((Get-Item -LiteralPath "Cert:\CurrentUser\My\$certumThumbprint" -ErrorAction SilentlyContinue).HasPrivateKey) {
      Write-Host "attempt $attempt exposed the certificate after $([int]$sent.Elapsed.TotalSeconds) s"
      return
    }
    Start-Sleep 2
  }
  Write-Host "login attempt $attempt did not expose the certificate; the client says: $((Get-ClientText) -join ' | ')"
}
throw 'SimplySign did not expose the configured signing certificate'
