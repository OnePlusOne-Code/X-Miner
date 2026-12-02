# Builds a Release x-miner.exe and packs dist\X-Miner-<version>-win64.zip with the launchers and docs.
#   .\tools\package.ps1   (always builds: packing a stale build-release\x-miner.exe once shipped an old binary)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$version = (Select-String -Path src\core\version.hpp -Pattern '#define XM_VERSION "([^"]+)"').Matches[0].Groups[1].Value
& .\build.ps1 -Config Release -BuildDir build-release
if ($LASTEXITCODE) { throw "build failed (exit $LASTEXITCODE): not packaging an older x-miner.exe" }
$exe = Join-Path $root 'build-release\x-miner.exe'
if (-not (Test-Path $exe)) { throw "missing $exe (build first)" }

$name = "X-Miner-$version-win64"
$stage = Join-Path $root "dist\$name"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null

Copy-Item $exe $stage
# Run-time compilers for the ProgPoW family (KawPow): NVRTC for NVIDIA (the driver does not include it) and hipRTC
# with its code-object library for AMD (Adrenalin does not include them). Both are redistributable; see THIRD_PARTY.md.
$rtc = @()
if ($env:CUDA_PATH) {
  $cb = Join-Path $env:CUDA_PATH 'bin'
  $rtc += Get-ChildItem (Join-Path $cb 'nvrtc64_*_0.dll'), (Join-Path $cb 'nvrtc-builtins64_*.dll') -ErrorAction SilentlyContinue |
    Where-Object Name -notlike '*.alt.dll'
}
if ($env:HIP_PATH) {
  $hb = Join-Path $env:HIP_PATH 'bin'
  $rtc += Get-ChildItem (Join-Path $hb 'hiprtc0*.dll'), (Join-Path $hb 'hiprtc-builtins0*.dll'), (Join-Path $hb 'amd_comgr0*.dll') -ErrorAction SilentlyContinue
}
if (-not ($rtc | Where-Object Name -like 'nvrtc64_*')) { Write-Warning "NVRTC not found (CUDA_PATH): KawPow will not run on NVIDIA" }
if (-not ($rtc | Where-Object Name -like 'hiprtc0*')) { Write-Warning "hipRTC not found (HIP_PATH): KawPow will not run on AMD" }
$rtc | ForEach-Object { Copy-Item $_.FullName $stage; "runtime compiler: $($_.Name)" }
foreach ($f in 'LICENSE', 'NOTICE', 'THIRD_PARTY.md', 'README.md') { Copy-Item $f $stage }
# NEB's dataset file (nebhash), from the NEB project's v1.0.12 release, checked against its SHA-256.
$nebDs = Join-Path $root 'dist\cache\neb-datasets.bin'
if (-not (Test-Path $nebDs)) {
  New-Item -ItemType Directory -Force (Split-Path $nebDs) | Out-Null
  Invoke-WebRequest -UseBasicParsing 'https://github.com/SilasEigen/neb/releases/download/v1.0.12/neb-datasets.bin' -OutFile $nebDs
}
if ((Get-FileHash $nebDs -Algorithm SHA256).Hash.ToLower() -ne '57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174') {
  throw "$nebDs does not match the NEB v1.0.12 dataset"
}
Copy-Item $nebDs $stage
# Launchers with CRLF line endings whatever the checkout settings.
Get-ChildItem launchers\windows\*.bat | ForEach-Object {
  $text = [IO.File]::ReadAllText($_.FullName) -replace "`r?`n", "`r`n"
  [IO.File]::WriteAllText((Join-Path $stage $_.Name), $text, [Text.Encoding]::ASCII)
}

& $exe --version
$zip = Join-Path $root "dist\$name.zip"
if (Test-Path $zip) { Remove-Item $zip }
# ZipArchive directly: Windows PowerShell's Compress-Archive writes '\' separators, which other unzip tools reject.
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::Open($zip, [System.IO.Compression.ZipArchiveMode]::Create)
try {
  $base = (Resolve-Path (Join-Path $stage "..")).Path.TrimEnd('\') + '\'
  foreach ($f in Get-ChildItem $stage -Recurse -File) {
    $entry = $f.FullName.Substring($base.Length).Replace('\', '/')
    [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $f.FullName, $entry,
      [System.IO.Compression.CompressionLevel]::Optimal)
  }
} finally { $archive.Dispose() }
$hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
# LF line ending: sha256sum -c on Linux reads a trailing CR as part of the file name.
[IO.File]::WriteAllText("$zip.sha256", "$hash  $name.zip`n", [Text.Encoding]::ASCII)
Write-Host "packed $zip"
Write-Host "sha256 $hash"
