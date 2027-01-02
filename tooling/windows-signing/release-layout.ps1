# The build, signing and packaging jobs share the same staged file layout.
function Get-WindowsReleaseLayout($Row, [string]$Version) {
  $archive = "openasr-$Version-$($Row.asset)"
  $layout = @{
    ARCHIVE_NAME = $archive
    DIST_DIR = "dist/$archive"
  }
  if ($Row.distribution -eq 'plugin') {
    $provider = $Row.provider
    $targetPack = if ($Row.shared_plugin) {
      'shared'
    } elseif ($provider -eq 'cuda') {
      "sm_$($Row.cuda_gpu_target)"
    } elseif ($provider -eq 'hip') {
      $Row.hip_gpu_target
    } else {
      'generic'
    }
    if ([string]::IsNullOrWhiteSpace($targetPack)) {
      throw "Target-scoped plugin leg has no GPU target: $($Row.target)"
    }
    $layout.PLUGIN_ASSET_PATH = "dist/$archive.dll"
    $layout.VENDOR_DIR = "dist/$archive-vendor"
    $layout.VENDOR_LAYER_KEY = switch ($provider) {
      cuda { 'cuda-runtime' }
      hip { 'rocm-runtime' }
      vulkan { 'vulkan-loader' }
      default { throw "Unknown Windows plugin provider: $provider" }
    }
    $layout.BACKEND_PACK_NAME = "backend-pack-$provider-$targetPack.json"
  }
  $layout
}

# Paths relative to the contents of dist/. Only sign the PE files we built;
# the vendor runtime directory contains third-party redistributables.
function Get-WindowsReleasePePaths($Row, [string]$Version, [string]$DistRoot) {
  $archive = (Get-WindowsReleaseLayout $Row $Version).ARCHIVE_NAME
  if ($Row.distribution -eq 'plugin') {
    "$archive.dll"
    return
  }
  "$archive/$($Row.binary_name)"
  Get-ChildItem -LiteralPath (Join-Path $DistRoot $archive) -Filter 'ggml*.dll' -File |
    ForEach-Object { "$archive/$($_.Name)" }
}
