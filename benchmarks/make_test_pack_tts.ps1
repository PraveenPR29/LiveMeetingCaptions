# Synthetic sentences for test track 01 (confusing words, phrases, terms, numbers), one WAV per sentence.
#   powershell -File benchmarks\make_test_pack_tts.ps1 <out folder>
param([string]$Out)
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force $Out | Out-Null
$sentences = @(
  'We need to increase the limit, not decrease it.',
  'When the client comes back, we will increase his margin.',
  'The moral of the story is simple, but team morale is low.',
  'The results are more or less the same as last week.',
  'Please accept the request, except for the last two.',
  'We lost the connection, so the last order failed.',
  'Their account is there, and they are checking it now.',
  'The weather is bad, so check whether the server is up.',
  'Hey, shall we test the new release today?',
  'In case of a margin call, the system closes the trade.',
  'As a result, the withdrawal was delayed by one day.',
  'At the same time, we will update the trading account.',
  'Every deposit and withdrawal needs approval.',
  'The margin requirement for gold is higher this week.',
  'We will increase and decrease the position size slowly.',
  'On the other hand, the commission is lower.',
  'Please restart the MT5 server and check the MetaTrader logs.',
  'The data is stored in PostgreSQL, and Redis is used for caching.',
  'The API sends prices through a WebSocket connection.',
  'We deploy the Python service on Kubernetes every Friday.',
  'Forex clients can change leverage, but liquidity is low today.',
  'The spread is one point two pips and the commission is seven dollars.',
  'We had twenty five thousand deposits in twenty twenty five.',
  'The price moved four point five percent in thirty minutes.',
  'Ravi will send the report to Priya and Karthik.'
)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en-*' } | ForEach-Object { $_.VoiceInfo.Name }
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$lines = @(); $i = 0
foreach ($s in $sentences) {
  $v = $voices[$i % $voices.Count]; $synth.SelectVoice($v)
  $fn = 'tts_{0:D2}.wav' -f $i
  $synth.SetOutputToWaveFile((Join-Path $Out $fn), $fmt); $synth.Speak($s); $synth.SetOutputToNull()
  $lines += (@{ audio = $fn; reference = $s; language = 'en'; category = 'synthetic_confusable'; source = "Windows TTS ($v)" } | ConvertTo-Json -Compress)
  $i++
}
[IO.File]::WriteAllLines((Join-Path $Out 'manifest.jsonl'), $lines, (New-Object System.Text.UTF8Encoding($false)))
"sentences: $i"
