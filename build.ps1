# Build Live Captions for Windows:  powershell -ExecutionPolicy Bypass -File build.ps1 [-Offline]
# Output in dist\:
#   LiveCaptions-Setup-<ver>.exe             installer (Inno Setup, per-user, no admin); downloads models on first start
#   LiveCaptions-Portable-<ver>.zip          unzip and run; works even with Smart App Control on
# With -Offline, also (all models included, no internet needed on the target PC):
#   LiveCaptions-Offline-Setup-<ver>.exe
#   LiveCaptions-Offline-Portable-<ver>.zip
param([switch]$Offline, [string]$AiModel = 'qwen2.5:1.5b')
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$stage = Join-Path $root 'dist-staging'
$pyVer = '3.11.9'                       # must match backend\.venv (site-packages are copied from it)
$version = (Get-Content "$root\app\package.json" -Raw | ConvertFrom-Json).version

Write-Host "== 1/4 Bundled Python $pyVer" -ForegroundColor Cyan
if (-not (Test-Path "$stage\python\python.exe")) {
  New-Item -ItemType Directory -Force $stage | Out-Null
  $zip = Join-Path $env:TEMP "python-$pyVer-embed-amd64.zip"
  if (-not (Test-Path $zip)) { Invoke-WebRequest "https://www.python.org/ftp/python/$pyVer/python-$pyVer-embed-amd64.zip" -OutFile $zip }
  Expand-Archive $zip "$stage\python" -Force
}
$sp = "$stage\python\Lib\site-packages"
if (Test-Path $sp) { Remove-Item -Recurse -Force $sp }
robocopy "$root\backend\.venv\Lib\site-packages" $sp /E /NFL /NDL /NJH /NJS /NP `
  /XD __pycache__ pip pip-* setuptools setuptools-* _distutils_hack pkg_resources sherpa_onnx sherpa_onnx-* `
  /XF distutils-precedence.pth *.pyc | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
"python311.zip`r`n.`r`nLib\site-packages`r`n..\backend`r`nimport site" | Set-Content -Encoding ascii "$stage\python\python311._pth"
# Microsoft Visual C++ runtime (app-local copy, allowed by Microsoft): onnxruntime needs msvcp140*.dll, which
# clean Windows PCs without the "VC++ Redistributable" don't have. Copy the whole matching set next to python.exe.
foreach ($dll in 'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll',
                 'vcruntime140.dll', 'vcruntime140_1.dll', 'concrt140.dll') {
  $src = Join-Path "$env:WINDIR\System32" $dll
  if (-not (Test-Path $src)) { throw "$dll not found on the build PC. Install the Microsoft Visual C++ Redistributable (x64)." }
  Copy-Item $src "$stage\python\" -Force
}

Write-Host "== 1b/4 Built-in AI engine (Ollama runtime, CPU + Vulkan)" -ForegroundColor Cyan
# Taken from the Ollama installed on the build PC (winget install Ollama.Ollama). Files are signed by Ollama Inc.
# The big NVIDIA/AMD folders (cuda_*, rocm_*, ~3.3 GB) are left out: CPU works everywhere, Vulkan uses any GPU.
$ollamaSrc = "$env:LOCALAPPDATA\Programs\Ollama"
if (-not (Test-Path "$ollamaSrc\ollama.exe")) { throw 'Ollama not found on the build PC. Install it: winget install Ollama.Ollama' }
if (Test-Path "$stage\ollama") { Remove-Item -Recurse -Force "$stage\ollama" }
New-Item -ItemType Directory -Force "$stage\ollama\lib\ollama" | Out-Null
Copy-Item "$ollamaSrc\ollama.exe" "$stage\ollama\"
Get-ChildItem "$ollamaSrc\lib\ollama" -File | Copy-Item -Destination "$stage\ollama\lib\ollama\"
if (Test-Path "$ollamaSrc\lib\ollama\vulkan") { Copy-Item -Recurse "$ollamaSrc\lib\ollama\vulkan" "$stage\ollama\lib\ollama\" }
& "$stage\ollama\ollama.exe" --version | Out-String | Write-Host

Write-Host "== 2/4 Package the app (electron-builder, unpacked)" -ForegroundColor Cyan
Push-Location "$root\app"
$env:CSC_IDENTITY_AUTO_DISCOVERY = 'false'
npx electron-builder --win dir --x64
if ($LASTEXITCODE) { Pop-Location; throw 'electron-builder failed' }
Pop-Location

Write-Host "== 3/4 Installer (Inno Setup)" -ForegroundColor Cyan
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw 'Inno Setup 6 not found. Install it: winget install JRSoftware.InnoSetup' }
& $iscc /Q "/DAppVersion=$version" "$root\installer\live-captions.iss"
if ($LASTEXITCODE) { throw 'Inno Setup failed' }

function New-PortableZip($name) {
  $zipOut = "$root\dist\$name"
  if (Test-Path $zipOut) { Remove-Item $zipOut }
  Push-Location "$root\dist"
  Rename-Item 'win-unpacked' 'Live Captions'
  try { tar.exe -a -c -f $zipOut 'Live Captions'; if ($LASTEXITCODE) { throw 'zip failed' } }
  finally { Rename-Item 'Live Captions' 'win-unpacked'; Pop-Location }
}

Write-Host "== 4/4 Portable ZIP" -ForegroundColor Cyan
New-PortableZip "LiveCaptions-Portable-$version.zip"

if ($Offline) {
  Write-Host "== Offline edition: bundle speech, speaker and AI ($AiModel) models" -ForegroundColor Cyan
  $off = "$root\dist\win-unpacked\resources\offline-models"
  if (Test-Path $off) { Remove-Item -Recurse -Force $off }
  $userData = "$env:LOCALAPPDATA\LiveMeetingCaptions"
  # speech + speaker models: from the build PC (installed app data, or the dev project)
  $src = @("$userData\models", "$root\models") | Where-Object { Test-Path "$_\whisper-small\onnx\encoder_model_quantized.onnx" } | Select-Object -First 1
  if (-not $src) { throw 'Whisper model not found. Start Live Captions once (it downloads it), then build again.' }
  New-Item -ItemType Directory -Force "$off\models\speaker" | Out-Null
  # Tamil + English model (default)
  $kili = @("$userData\models\kili", "$root\models\kili") | Where-Object { Test-Path "$_\onnx\encoder_int8.onnx.data" } | Select-Object -First 1
  if (-not $kili) { throw 'Tamil + English model not found. Start Live Captions once (it downloads it), then build again.' }
  New-Item -ItemType Directory -Force "$off\models\kili\onnx" | Out-Null
  foreach ($f in 'meta.json', 'frontend.npz', 'dec.npz', 'encoder_int8.onnx', 'encoder_int8.onnx.data') { Copy-Item "$kili\onnx\$f" "$off\models\kili\onnx\" }
  # Hindi (AI4Bharat IndicConformer pack); other Indian languages download when first used (137 MB each)
  $ind = @("$userData\models\indic\hi", "$root\models\indic\hi") | Where-Object { Test-Path "$_\model.int8.opt.onnx.data" } | Select-Object -First 1
  if ($ind) {
    New-Item -ItemType Directory -Force "$off\models\indic\hi" | Out-Null
    foreach ($f in 'model.int8.opt.onnx', 'model.int8.opt.onnx.data', 'vocab.txt', 'mel_filters.json', 'hanning_window.json') { Copy-Item "$ind\$f" "$off\models\indic\hi\" }
  }
  # Whisper small: other languages + translation (Large v3 Turbo stays a download from Settings)
  foreach ($w in 'whisper-small') {
    $ws = @("$userData\models\$w", "$root\models\$w") | Where-Object { Test-Path "$_\onnx\encoder_model_quantized.onnx" } | Select-Object -First 1
    if (-not $ws) { throw "$w not found. Start Live Captions once (it downloads it) or run: python -c `"from session import ensure_model; ensure_model('$($w.Substring(8))', print)`"" }
    New-Item -ItemType Directory -Force "$off\models\$w\onnx" | Out-Null
    Copy-Item "$ws\*.json" "$off\models\$w\"
    Copy-Item "$ws\onnx\*_quantized.onnx" "$off\models\$w\onnx\"
  }
  $spk = @("$userData\models\speaker", "$root\models\speaker") | Where-Object { Test-Path "$_\*.onnx" } | Select-Object -First 1
  if (-not $spk) { throw 'Speaker model not found. Start Live Captions once, then build again.' }
  Copy-Item "$spk\*.onnx" "$off\models\speaker\"

  # AI model: copy just this model (manifest + its blobs) from the app's AI folder, or download it
  $name, $tag = $AiModel.Split(':'); if (-not $tag) { $tag = 'latest' }
  $rel = "manifests\registry.ollama.ai\library\$name\$tag"
  $aiSrc = "$userData\ai-models"
  if (-not (Test-Path "$aiSrc\$rel")) {
    Write-Host "   downloading $AiModel with the bundled engine..."
    $aiSrc = "$stage\ai-download"; New-Item -ItemType Directory -Force $aiSrc | Out-Null
    $env:OLLAMA_HOST = '127.0.0.1:11436'; $env:OLLAMA_MODELS = $aiSrc
    $srv = Start-Process "$stage\ollama\ollama.exe" -ArgumentList 'serve' -PassThru -WindowStyle Hidden
    try { Start-Sleep 3; & "$stage\ollama\ollama.exe" pull $AiModel; if ($LASTEXITCODE) { throw "pull failed" } }
    finally { Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue; Remove-Item Env:OLLAMA_HOST, Env:OLLAMA_MODELS }
  }
  $manifest = Get-Content "$aiSrc\$rel" -Raw | ConvertFrom-Json
  New-Item -ItemType Directory -Force "$off\ai-models\blobs", (Split-Path "$off\ai-models\$rel") | Out-Null
  Copy-Item "$aiSrc\$rel" "$off\ai-models\$rel"
  foreach ($d in @($manifest.config.digest) + @($manifest.layers.digest)) {
    Copy-Item "$aiSrc\blobs\$($d.Replace(':', '-'))" "$off\ai-models\blobs\"
  }
  "   bundled models: {0:N2} GB" -f (((Get-ChildItem $off -Recurse -File | Measure-Object Length -Sum).Sum) / 1GB) | Write-Host

  Write-Host "== Offline installer (Inno Setup)" -ForegroundColor Cyan
  & $iscc /Q "/DAppVersion=$version" /DOffline "$root\installer\live-captions.iss"
  if ($LASTEXITCODE) { throw 'Inno Setup (offline) failed' }
  Write-Host "== Offline portable ZIP" -ForegroundColor Cyan
  New-PortableZip "LiveCaptions-Offline-Portable-$version.zip"
  Remove-Item -Recurse -Force $off        # keep win-unpacked = standard edition
}
Remove-Item "$root\dist\builder-debug.yml" -ErrorAction SilentlyContinue
# win-unpacked is only a working folder for the steps above; keep dist\ to the files people actually share
cmd /c "rd /s /q `"\\?\$root\dist\win-unpacked`"" 2>$null

Get-ChildItem "$root\dist" -File | Select-Object Name, @{n = 'MB'; e = { [math]::Round($_.Length / 1MB, 1) } } | Format-Table -AutoSize

