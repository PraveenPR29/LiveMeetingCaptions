# Live Meeting Captions â€” Plan & Status

Live captions for **any** meeting (Google Meet, Teams, Zoom, Webex, ...) in a small
always-on-top window, with auto language detection, translation, bookmarks, an
automatic summary, history search and export. 100% free and runs offline.

## How to run
1. First time only: double-click **`setup.bat`** (already done on this PC).
2. Double-click **`Start Live Captions.bat`**.
3. Join your meeting and press **â— Start** (or let it detect the meeting and ask you).

| Shortcut | Action |
|---|---|
| `Ctrl+Alt+S` | Start / stop captions |
| `Ctrl+Alt+B` | Bookmark the current moment â­ |
| `Ctrl+Alt+A` | Ask the meeting / Catch me up |
| `Ctrl+Alt+T` | Switch between the subtitle bar and the full window |
| `Ctrl+Alt+C` | Show / hide the window |

Shortcuts use Ctrl+Alt because Teams uses Ctrl+Shift+A/S/C/K for calls and Chrome uses Ctrl+Shift+B/C/A.
They don't work while a Remote Desktop window has focus, because Remote Desktop captures Ctrl+Alt keys.

## Architecture
```
 Meet/Teams/Zoom audio â”€â”€(WASAPI loopback)â”€â”€â”
                                            â”œâ”€â–º backend (Python, 127.0.0.1:8765)
 Your microphone â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜     audio_capture.py  energy VAD â†’ utterances
                                                  whisper_onnx.py   Whisper on onnxruntime
                                                  session.py        captions, echo filter, auto-save
                                                  meeting_detector  watches which app uses the mic
                                                  summarizer.py     Ollama â†’ Groq â†’ built-in
                                                  exporter.py       TXT/MD/SRT/JSON/DOCX
                                                  main.py           REST + WebSocket, serves UI
                                                        â”‚
                                       Electron window â—„â”˜  app/main.js + app/ui/*
```

**Why onnxruntime instead of faster-whisper?** This PC has Windows *Smart App Control* on,
which blocks unsigned native DLLs (ctranslate2, av, lxml, sherpa-onnx). Microsoft's signed
onnxruntime is allowed, so Whisper runs through the official ONNX export
(`onnx-community/whisper-*`, int8 quantized). The audio features, language detection, and decoding
are implemented in numpy (`backend/whisper_onnx.py`). DOCX is written without lxml.

## Features
### Built and tested (v1)
- [x] Captures meeting audio (system loopback) and your mic: "Others" vs "You"
- [x] Whisper speech-to-text, **auto language detection** (99 languages) or a fixed language
- [x] Live in-progress (grey) text, then the final line with a timestamp
- [x] Echo filter: mic lines that repeat speaker audio are dropped (headphones still recommended)
- [x] Filters out silence and hallucinated text
- [x] Captions for the whole meeting, **auto-saved every 10 s** to `transcripts/`
- [x] **Auto-detect meeting**: notices Teams/Zoom/Meet (browser) using the mic, then prompts or auto-starts
- [x] **Bookmarks â­**: hotkey, button, or click any line; "â­ only" filter in history
- [x] **Translateâ†’EN** for non-English speech (shown under the original line)
- [x] **Summary** after Stop: summary, decisions, action items (owner + due date)
  - Uses Ollama if installed (free, private), else a free Groq key, else a built-in rule-based summary
  - **Ollama is installed on this PC with `llama3.2:3b`** and starts automatically if it isn't running
  - A separate pass extracts action items; long meetings are summarized in parts and then merged
  - About 20â€“25 s for a short meeting and about 2 min for a 1-hour meeting on this CPU
- [x] **Hide from screen sharing** (on by default)
- [x] Copy all, export **Word / TXT / Markdown / SRT / JSON**
- [x] **History**: list, rename, delete, **search across all meetings**
- [x] Custom words (names / jargon) to improve spelling
- [x] Model choice: tiny / base / small / medium / large-v3-turbo (downloads on first use)
- [x] Always-on-top, opacity, font size, light/dark theme
- [x] Local API locked to the app's own window (other websites can't read transcripts)

### Built and tested (v2)
- [x] **ðŸ’¬ Ask the meeting**: chat over the transcript (live or past meetings) with clickable `[00:12:30]` citations;
      follow-up questions keep context; says "not found" instead of guessing; keyword-search fallback without AI
- [x] **âª Catch me up**: "what did I miss" for the last 5 or 10 minutes, plus a "â“ Asked of me?" quick button
- [x] **ðŸ”” Alerts**: your name or keywords highlighted in red, with a sound, a Windows notification and a taskbar flash
- [x] While captions run, Ollama uses only half the CPU cores so captions stay fast
- Shortcut `Ctrl+Alt+A` opens the Ask panel

### Built and tested (v3): speaker names
- [x] **ðŸ‘¥ Speaker names**: meeting audio is split into Speaker 1, Speaker 2, ... using a voice-embedding model
      (WeSpeaker ResNet34 ONNX, about 60 ms per line, `backend/speakers.py`); colour-coded names and a talk-time bar
- [x] Click a name to **rename** it, **merge** two speakers who are the same person (asks first), or **move one line**
      to another or a new speaker; works live and in History; exports and summaries use the real names
- [x] **Remembers voices**: a name you give is recognised automatically in later meetings (`voices.json`,
      only on this PC; forget one or all in Settings)
- [x] Auto-merges speakers whose voices turn out to be the same person (never two people you named)
- [x] "My mic only" mode (in-room meeting) splits speakers on the microphone instead
- Limits: one-word replies ("Okay.") are too short to identify, so they get the nearest speaker; people talking
  over each other in one sentence get one label

### Built and tested (v4): subtitle bar
- [x] **â–­ Subtitle bar mode** (`Ctrl+Alt+T` or the â–­ button): movie-style captions in a see-through strip at the
      bottom of the screen, above everything including full-screen meetings; the full window hides
- [x] Shows the last 1â€“3 lines plus the in-progress line, with coloured speaker names, alert highlights and
      translation (Original / EN only / Both); grows upward and fades out after 12 s of silence
- [x] Hover toolbar: â ¿ Move (drag), Aâˆ’ A+, lines, width 50/70/90/100%, background darkness, Lock, Panel
- [x] **ðŸ”’ Lock = click-through**: clicks pass through the bar to the meeting; hover shows a ðŸ”“ button to unlock
- [x] Remembers its position and settings; hidden from screen sharing like the main window

### App icon: Pop-Art "CC!"
- Comic-book burst shouting "CC!" (closed captions) on hot-pink halftone dots
- `app/build/icon.svg` (master), `icon-small.svg` (simplified for 16â€“32 px), `icon-*.png` (16â€“512 px),
  `icon.ico` (9 sizes, used for the window, taskbar and the future installer)
- Favicons in `app/ui/` (browser tab, title-bar logo, notifications); **Desktop shortcut "Live Captions"**
- Other icon ideas are kept in `design/`

### Windows installer (v1.0.0)
Build everything with `powershell -ExecutionPolicy Bypass -File build.ps1`. Output in `dist\`:

| File | Size | Use it when |
|---|---|---|
| `LiveCaptions-Setup-1.0.0.exe` | 110 MB | Normal Windows 10/11 PCs: wizard, Start Menu + Desktop shortcut, uninstaller, no admin needed |
| `LiveCaptions-Portable-1.0.0.zip` | 205 MB | PCs with **Smart App Control** (like this one), or no-install use: unzip anywhere and run `Live Captions.exe`; the first start creates the shortcuts |
| `LiveCaptions-Offline-Setup-1.0.0.exe` | 1.24 GB | **No internet / slow internet**: everything included (speech, speaker and AI models), ready in about 10 s, zero downloads |
| `LiveCaptions-Offline-Portable-1.0.0.zip` | 1.31 GB | Offline **and** Smart App Control |

Offline editions: `build.ps1 -Offline` (default AI model qwen2.5:1.5b; `-AiModel llama3.2:3b` for the larger "Better" model). Models are bundled
in `resources\offline-models` and used in place (no copying); uninstall removes them. Tested on a simulated fresh PC:
speech and AI were ready in 9 s with no download, and captions and the AI summary worked.

- Self-contained: bundles official signed Python 3.11.9 (embeddable) and all libraries, so no Python or Node is needed
- Installs per user to `%LOCALAPPDATA%\Programs\Live Captions`; data (transcripts, settings, voices, models) lives in
  `%LOCALAPPDATA%\LiveMeetingCaptions` and is kept on uninstall or upgrade
- First start downloads the Whisper model (about 260 MB), then the AI model (about 1 GB), once, in the background. Disk use after install: about 1.8 GB
- **Built-in AI engine:** the app bundles the Ollama runtime (signed by Ollama Inc., MIT licence; CPU + Vulkan,
  126 MB) in `resources\ollama`. Electron runs it headless and private on 127.0.0.1:11435 with models in
  `%LOCALAPPDATA%\LiveMeetingCaptions\ai-models`, and stops it (and its model process) on exit. Users never
  install or see Ollama. Settings â†’ AI summaries shows status and progress and lets users choose Fast 1B,
  Fast: Qwen 2.5 1.5B (default; tested better than Llama 3.2 1B, which invented facts), Better: Llama 3.2 3B or Best 7B; Advanced has their own Ollama server, Off, or a Groq key. Until the model is
  ready, summaries fall back to the built-in rule-based summary and say why.
- **Smart App Control**: `Live Captions.exe` is the unmodified, trusted Electron binary (deliberately not edited), and Python is
  PSF-signed, so the app runs under SAC. The *Setup.exe* is unsigned, so SAC blocks it; to fix that, sign it with a
  code-signing certificate (for example Azure Trusted Signing) and add a `SignTool=` line to `installer\live-captions.iss`
- Installed on this PC from the portable ZIP (Desktop and Start Menu shortcut "Live Captions")

### AI model choice in Settings (v1.0.0)
- Settings → AI summaries shows three cards: **Fast** (Qwen 2.5 1.5B, 1.0 GB, default), **Better** (Llama 3.2 3B,
  2.0 GB), **Best** (Qwen 2.5 7B, 4.7 GB), each with quality stars, size, speed and RAM needed, plus this PC's RAM
- "⬇ Download & switch" asks for confirmation, downloads in the background with progress and **Cancel**, and the
  current model keeps working meanwhile; when finished it switches and deletes the old model ("Switch back" to return)
- Warns when the PC has less RAM than the model needs
- Housekeeping: half-finished or unused AI files are cleaned automatically (tested: 5.28 GB → 0.92 GB after a
  cancelled download)
- Updates: UI pages are served with `Cache-Control: no-cache` and the window cache is cleared when the app files
  change, so users never see an old screen after updating; settings store only what the user changed

### UI design: "Onyx" (chosen)
- Minimal, precise neutrals; black (light) or white (dark) primary buttons; one sky-blue accent for links, focus and
  switches; red only for Stop/alerts and green for status. Font: Geist (bundled, `app/ui/fonts`, SIL OFL licence).
- Themes in Settings → Window → Theme: **Auto** (follows Windows light/dark, live), Light, Dark, High contrast.
- Applied to the main window, the subtitle bar and the startup screen. Design options kept in `design/`.

### Next (v5)
- [ ] Translation into languages other than English
- [ ] Subtitle-bar mode (thin bar at the bottom of the screen)
- [ ] Windows installer (.exe) via electron-builder

## Performance on this PC (CPU, 16 GB, `small` model)
About 2 s audio encoding plus about 1 s text decoding per sentence, so captions appear about 1â€“3 s after a sentence ends.
On a slow PC choose **Base** in Settings; for higher accuracy in Indian languages try **Medium**.

## Privacy
Audio never leaves the PC. Transcripts are stored in `transcripts/` as JSON. Only the
optional Groq summary sends transcript text to the internet. Tell participants you are transcribing.

