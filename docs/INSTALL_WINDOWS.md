# Installing Live Captions on Windows

Works on Windows 10/11, 64-bit, with Smart App Control on or off. No administrator rights needed.
Runs entirely on the PC (no cloud service); the internet is needed only to download models once, or never with
the Offline installer.

## For users

| File (in `dist\` after a build) | Use |
|---|---|
| `LiveCaptions-Offline-Setup-<ver>.exe` | Recommended for sharing: everything included (Tamil + English model, Hindi model, Whisper small, speaker model, AI summaries), works without internet |
| `LiveCaptions-Setup-<ver>.exe` | Small installer; downloads about 1 GB of models the first time it starts |
| `LiveCaptions-Offline-Portable-<ver>.zip`, `LiveCaptions-Portable-<ver>.zip` | No installation: unzip and run `Live Captions.exe` |

1. Run the installer, click through (installs for the current user into `%LOCALAPPDATA%\Programs\Live Captions`).
2. Start Live Captions. Wait for "Tamil + English (Parakeet) ready".
3. Settings → **Meeting languages**: tick the languages people speak in your meetings (default English + Tamil).
   Settings → **Custom words**: names, products and technical terms (defaults: MT5, MetaTrader, PostgreSQL…).
4. Join the meeting, press **● Start**. Use a headset microphone if possible (a webcam mic far away is the
   hardest case for any recogniser).

Hardware: 8 GB RAM minimum (16 GB recommended), any 4-core or better CPU from the last ~6 years. An NVIDIA GPU is
not required. Other Indian languages (Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi) download
137 MB each the first time they are selected (the Offline installer includes Hindi only).

Data: transcripts, settings and models are in `%LOCALAPPDATA%\LiveMeetingCaptions`. Uninstall from Windows
Settings → Apps; delete that folder to remove all data.

## Optional: NVIDIA GPU

The installers use the CPU build of ONNX Runtime. On a PC with an NVIDIA GPU, a developer can install the GPU
build (`onnxruntime-gpu` with a matching CUDA runtime) into the bundled Python; the app then uses CUDA for the
large speech encoders automatically (set environment variable `LMC_DEVICE=cpu` to force CPU). This path has not
been tested on the development PC (no NVIDIA GPU).

## For developers

```powershell
# backend (Python 3.11 x64)
cd backend; py -3.11 -m venv .venv; .venv\Scripts\pip install -r requirements.txt
# app (Node 20+)
cd ..\app; npm install
# run in development
npm start
# tests (63 automated tests; model tests run when models are present)
..\backend\.venv\Scripts\python.exe -m unittest discover -s ..\tests
# installers (needs Inno Setup 6 and Ollama on the build PC)
powershell -ExecutionPolicy Bypass -File ..\build.ps1 -Offline
```

Benchmarks: see `benchmarks\README.md`.
