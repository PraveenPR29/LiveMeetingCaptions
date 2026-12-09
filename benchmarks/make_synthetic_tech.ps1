# SYNTHETIC test set (Windows offline text-to-speech): technical / business terms, plus look-alike sentences
# that must NOT turn into those terms. Tests custom-vocabulary boosting and false insertions only; synthetic
# speech says nothing about accuracy on real meetings.
#   powershell -File benchmarks\make_synthetic_tech.ps1
Add-Type -AssemblyName System.Speech
$out = Join-Path $PSScriptRoot 'data\synthetic_tech'
New-Item -ItemType Directory -Force $out | Out-Null
$sentences = @(
  @{ t = 'We migrated the trading database to PostgreSQL and added Redis for caching.'; k = 'pos' },
  @{ t = 'The MT5 server connects to MetaTrader through a WebSocket API.'; k = 'pos' },
  @{ t = 'Clients can increase leverage, but a margin call happens when liquidity drops.'; k = 'pos' },
  @{ t = 'The commission on each Forex deposit and withdrawal is shown in the report.'; k = 'pos' },
  @{ t = 'We deploy the Python service on Kubernetes every Friday evening.'; k = 'pos' },
  @{ t = 'Check the Redis logs before you restart the PostgreSQL replica.'; k = 'pos' },
  @{ t = 'The withdrawal request failed because the MT5 bridge timed out.'; k = 'pos' },
  @{ t = 'Red is my favourite colour for the new office walls.'; k = 'neg' },
  @{ t = 'We met a trader at the market near the station.'; k = 'neg' },
  @{ t = 'Please post the meeting notes in the group chat today.'; k = 'neg' },
  @{ t = 'The python at the zoo was sleeping all afternoon.'; k = 'neg' },
  @{ t = 'I will call you back after lunch to discuss the plan.'; k = 'neg' }
)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en-*' } | ForEach-Object { $_.VoiceInfo.Name }
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$lines = @(); $i = 0
foreach ($v in $voices) {
  $synth.SelectVoice($v)
  foreach ($s in $sentences) {
    $fn = 'tech_{0:D3}.wav' -f $i
    $synth.SetOutputToWaveFile((Join-Path $out $fn), $fmt); $synth.Speak($s.t); $synth.SetOutputToNull()
    $lines += (@{ audio = $fn; reference = $s.t; language = 'en'; category = "synthetic_tech_$($s.k)"; source = "Windows TTS ($v)" } | ConvertTo-Json -Compress)
    $i++
  }
}
[IO.File]::WriteAllLines((Join-Path $out 'manifest.jsonl'), $lines, (New-Object System.Text.UTF8Encoding($false)))
"voices: $($voices -join ', '); clips: $i"
