# Stream simulations (continuous audio through the app's own segmentation and caption pipeline) for one version.
#   powershell -File benchmarks\run_streams.ps1 -Label improved
#   powershell -File benchmarks\run_streams.ps1 -Label original -Backend <worktree>\backend
param([string]$Label = 'improved', [string]$Backend = '')
$root = Split-Path $PSScriptRoot
$py = "$root\backend\.venv\Scripts\python.exe"
if (-not $Backend) { $Backend = "$root\backend" }
$env:LMC_DATA_DIR = "$env:TEMP\lmc-bench-data"; $env:LMC_MODELS_DIR = "$root\models"; $env:PYTHONIOENCODING = 'utf-8'
$runs = @(
  @('ami_ihm', 'auto', 25), @('earnings22', 'auto', 25), @('edacc_indian', 'auto', 25),
  @('mile_tamil', 'auto', 25), @('switch_ta_en', 'auto', 15), @('mucs_hindi', 'hi', 25)
)
foreach ($r in $runs) {
  foreach ($q in 0, 0.1) {
    & $py "$PSScriptRoot\stream_sim.py" --set $r[0] --language $r[1] --clips $r[2] --quiet $q --backend $Backend --label $Label 2>$null | Select-Object -Last 1
  }
}
