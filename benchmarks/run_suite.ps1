# Run the standard benchmark suite against one backend.
#   powershell -File benchmarks\run_suite.ps1 -Label improved
#   powershell -File benchmarks\run_suite.ps1 -Label original -Backend <worktree>\backend
#   -Engines also runs the single-model comparisons (slow: Whisper Large v3 Turbo on every set)
param([string]$Label = 'improved', [string]$Backend = '', [switch]$Engines, [string]$Sets = '')
$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot
$py = "$root\backend\.venv\Scripts\python.exe"
if (-not $Backend) { $Backend = "$root\backend" }
# keep benchmark runs away from the user's real settings / transcripts
$env:LMC_DATA_DIR = "$env:TEMP\lmc-bench-data"; $env:LMC_MODELS_DIR = "$root\models"
New-Item -ItemType Directory -Force $env:LMC_DATA_DIR | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$all = 'ami_ihm', 'ami_sdm', 'earnings22', 'edacc_indian', 'mile_tamil', 'mucs_hindi', 'switch_ta_en'
$list = if ($Sets) { $Sets.Split(',') } else { $all }
function Run($set, $engine, $extra) {
  & $py "$PSScriptRoot\run_benchmark.py" --set $set --engine $engine --backend $Backend --label $Label --show 0 @extra
}
foreach ($s in $list) {
  # the application path with its default settings (language box on Auto)
  Run $s app @('--app-language', 'auto')
}
# the application with the language chosen in the language box (Hindi)
if ($list -contains 'mucs_hindi') { Run 'mucs_hindi' app @('--app-language', 'hi') }
if ($Engines) {
  foreach ($s in $list) {
    if ($s -eq 'mucs_hindi') { Run $s 'indic:hi' @() }
    elseif ($s -eq 'mile_tamil') { Run $s 'indic:ta' @(); Run $s 'kili' @() }
    elseif ($s -ne 'switch_ta_en') { Run $s 'kili' @() }
    Run $s 'whisper:large-v3-turbo' @('--lang', 'auto')
    if ($s -ne 'switch_ta_en') { Run $s 'whisper:large-v3-turbo' @('--lang', 'ref') }
  }
}
