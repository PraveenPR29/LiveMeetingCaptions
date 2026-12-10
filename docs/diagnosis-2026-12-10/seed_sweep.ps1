$sp = "C:\Users\Trainee 2\AppData\Local\Temp\claude\5ae25cfaafc6755a\5a4ebf9c-52d3-4a13-8b53-11cbfde1cfdc\scratchpad"
$root = "C:\Users\Trainee 2\Desktop\LiveMeetingCaptions"
$py = "$root\backend\.venv\Scripts\python.exe"
$env:LMC_DATA_DIR = "$env:TEMP\lmc-bench-data"; $env:LMC_MODELS_DIR = "$root\models"; $env:PYTHONIOENCODING = 'utf-8'
Set-Location "$root\benchmarks"
foreach ($set in 'switch_ta_en', 'ami_ihm', 'earnings22') {
  foreach ($seed in 1, 2, 4, 5, 6) {
    foreach ($v in @(@('old', "$sp\wt_base\backend"), @('new', "$root\backend"))) {
      $line = & $py "$sp\seed_sweep.py" $v[1] $set 0.1 $seed 2>$null | Select-Object -Last 1
      "$($v[0]) $line"
    }
  }
}
