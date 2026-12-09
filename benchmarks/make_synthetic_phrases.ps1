# SYNTHETIC test set: business phrases from the requirements as TEST CASES (not rules), plus look-alike sentences
# whose real words ("comes", "moral") must NOT be changed. Windows offline text-to-speech, 2 voices.
#   powershell -File benchmarks\make_synthetic_phrases.ps1
Add-Type -AssemblyName System.Speech
$out = Join-Path $PSScriptRoot 'data\synthetic_phrases'
New-Item -ItemType Directory -Force $out | Out-Null
$sentences = @(
  'Prices will move more or less in line with the market this week.',
  'We need to increase and decrease the position size carefully.',
  'In case of a margin call, the system closes the trade automatically.',
  'As a result, the withdrawal was delayed by one day.',
  'At the same time, we will update the trading account settings.',
  'Every deposit and withdrawal needs approval from the finance team.',
  'The margin requirement for gold is higher this week.',
  'Please increase the limit for this trading account.',
  'The results are more or less the same as last quarter.',
  'If the price falls, we increase the margin requirement.',
  'When the client comes back tomorrow, we will call him.',
  'The moral of the story is simple, check the logs first.',
  'He comes to the office at nine every morning.',
  'Team morale was high after the release.'
)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en-*' } | ForEach-Object { $_.VoiceInfo.Name }
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$lines = @(); $i = 0
foreach ($v in $voices) {
  $synth.SelectVoice($v); $synth.Rate = 1
  foreach ($s in $sentences) {
    $fn = 'phrase_{0:D3}.wav' -f $i
    $synth.SetOutputToWaveFile((Join-Path $out $fn), $fmt); $synth.Speak($s); $synth.SetOutputToNull()
    $lines += (@{ audio = $fn; reference = $s; language = 'en'; category = 'synthetic_phrases'; source = "Windows TTS ($v)" } | ConvertTo-Json -Compress)
    $i++
  }
}
[IO.File]::WriteAllLines((Join-Path $out 'manifest.jsonl'), $lines, (New-Object System.Text.UTF8Encoding($false)))
"clips: $i"
