$sp = "C:\Users\Trainee 2\AppData\Local\Temp\claude\5ae25cfaafc6755a\5a4ebf9c-52d3-4a13-8b53-11cbfde1cfdc\scratchpad"
$bm = "$sp\packs_untrusted\Live_Captions_IT_Meeting_Benchmark_v2"
$tp = "C:\Users\Trainee 2\Desktop\LiveCaptions-TestAudio"
$py = "C:\Users\Trainee 2\Desktop\LiveMeetingCaptions\backend\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$runs = @(
  @("REAL AMI meeting (test pack 02)", "$tp\02_english_meeting.wav", "$tp\02_english_meeting_CORRECT_TEXT.txt", "en", "1.0", ""),
  @("REAL business call (test pack 03)", "$tp\03_business_call.wav", "$tp\03_business_call_CORRECT_TEXT.txt", "en", "1.0", ""),
  @("REAL Indian English (test pack 04)", "$tp\04_indian_accent_english.wav", "$tp\04_indian_accent_english_CORRECT_TEXT.txt", "en", "1.0", ""),
  @("REAL far mic (test pack 08)", "$tp\08_far_noisy_mic.wav", "$tp\08_far_noisy_mic_CORRECT_TEXT.txt", "en", "1.0", ""),
  @("TTS 01 at 30% volume via 44.1k", "$bm\01_English_IT_Sprint_Meeting.wav", "$bm\01_English_IT_Sprint_Meeting_REFERENCE.txt", "en", "0.3", "via44k"),
  @("TTS 05 noisy", "$bm\05_English_Meeting_Low_Background_Noise.wav", "$bm\05_English_Meeting_Low_Background_Noise_REFERENCE.txt", "en", "1.0", ""),
  @("TTS 05 noisy at 30% volume via 44.1k", "$bm\05_English_Meeting_Low_Background_Noise.wav", "$bm\05_English_Meeting_Low_Background_Noise_REFERENCE.txt", "en", "0.3", "via44k"),
  @("TTS 02 Tamil", "$bm\02_Tamil_IT_Team_Meeting.wav", "$bm\02_Tamil_IT_Team_Meeting_REFERENCE.txt", "ta", "1.0", "")
)
foreach ($r in $runs) {
  "#################### $($r[0])"
  $a = @("$sp\probe_segments.py", $r[1], $r[2], $r[3], $r[4])
  if ($r[5]) { $a += $r[5] }
  & $py @a 2>$null
}
