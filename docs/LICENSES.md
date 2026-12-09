# Components, models and licences

Everything runs locally. No component requires a cloud service (the optional Groq key is off by default).

## Runtime software

| Component | Use | Licence | Shipped |
|---|---|---|---|
| Electron 33 | desktop window | MIT | yes |
| Python 3.11 (embeddable, PSF-signed) | backend | PSF | yes |
| onnxruntime (Microsoft) | runs all speech / voice models | MIT | yes |
| numpy | signal processing, decoders | BSD-3 | yes |
| FastAPI, Uvicorn, Starlette, Pydantic | local API | MIT / BSD | yes |
| soundcard (+ cffi) | WASAPI capture | BSD-3 / MIT | yes |
| tokenizers, huggingface_hub | Whisper tokenizer, model download | Apache-2.0 | yes |
| Ollama runtime | local AI summaries | MIT | yes |
| Microsoft Visual C++ runtime DLLs | needed by onnxruntime | Microsoft redistributable | yes |
| Windows process-loopback API (`process_loopback.py`) | app-only meeting audio | Windows API (no package) | – |

## Models

| Model | Use | Licence | In installer |
|---|---|---|---|
| Parakeet "Kili" (shrirajh/parakeet-tamil-kili), from NVIDIA parakeet-tdt-0.6b-v3 | English / Tamil / mixed | weights CC BY-SA 4.0 (base CC BY 4.0); code Apache-2.0 | offline edition |
| AI4Bharat IndicConformer per-language packs (nmukthap/vertexvoice-indic) | Hindi, Telugu, … | MIT (AI4Bharat) / Apache-2.0 (packs) | Hindi (offline) |
| OpenAI Whisper small / Large v3 Turbo (onnx-community exports) | other languages, translation, second pass | MIT | small (offline) |
| Silero VAD v5 | speech detection | MIT | yes (2 MB) |
| WeSpeaker ResNet34 | speaker names, "My voice" | Apache-2.0 | yes |
| GTCRN (Xiaobin-Rong/gtcrn; ONNX export k2-fsa/sherpa-onnx) | optional mic enhancement | MIT / Apache-2.0 | yes (0.5 MB) |
| Qwen 2.5 / Llama 3.2 | AI summaries | Apache-2.0 / Llama 3.2 licence | Qwen 2.5 1.5B (offline) |

CC BY-SA 4.0 (Kili weights) requires attribution and share-alike for modified weights; the app uses the weights
unmodified and credits the authors here.

## Evaluated and not used

| Option | Why not |
|---|---|
| WebRTC Audio Processing (AEC3), RNNoise, speexdsp, sherpa-onnx native | native DLLs without a trusted signature are blocked by Windows Smart App Control on the target PCs |
| DeepFilterNet (ONNX) | not benchmarked: GTCRN (same purpose, 0.5 MB) already showed that enhancement hurts Parakeet except with a nearby talker |
| Classical Wiener noise suppression | measured worse in every condition (enhance_eval.py) |
| Full acoustic echo cancellation | replaced by echo detection (duplicates dropped, your speech kept and marked); true cancellation of double talk needs a native AEC |
