# RFC 6238 one-time codes.
function Get-Totp([string]$Secret, [string]$Algorithm, [int]$Digits, [int]$Period, [long]$Now) {
  $bits = -join ($Secret.Trim().TrimEnd('=').ToUpper().ToCharArray() | ForEach-Object {
      $i = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567'.IndexOf($_)
      if ($i -lt 0) { throw 'invalid OTP seed' }
      [Convert]::ToString($i, 2).PadLeft(5, '0') })
  $key = [byte[]]@(for ($i = 0; $i + 8 -le $bits.Length; $i += 8) { [Convert]::ToByte($bits.Substring($i, 8), 2) })
  $counter = [BitConverter]::GetBytes([long][Math]::Floor($Now / $Period))
  [Array]::Reverse($counter)
  $hash = [int[]](New-Object "Security.Cryptography.HMAC$Algorithm" (, $key)).ComputeHash($counter)
  $at = $hash[-1] -band 15
  $value = (($hash[$at] -band 127) -shl 24) -bor ($hash[$at + 1] -shl 16) -bor ($hash[$at + 2] -shl 8) -bor $hash[$at + 3]
  ($value % [int][Math]::Pow(10, $Digits)).ToString().PadLeft($Digits, '0')
}
