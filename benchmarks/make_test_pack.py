"""Build a test audio pack to PLAY into the microphone (or as meeting audio), with the correct text and what the
app itself produces from the same file (clean, direct input) for comparison.

    python benchmarks/make_test_pack.py <output folder>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from bench_utils import SR, error_counts, load_wav, rates, read_manifest, save_wav  # noqa: E402

TRACKS = [
    ("01_confusing_words_and_terms", "testpack_tts", None, 25, "en", "auto",
     "English: confusing words, phrases, technical terms, numbers (synthetic Windows voices)"),
    ("02_english_meeting", "ami_ihm", None, 12, "en", "auto", "Real English meeting (AMI corpus, CC BY 4.0)"),
    ("03_business_call", "earnings22", None, 10, "en", "auto", "Real business call with numbers (Earnings-22)"),
    ("04_indian_accent_english", "edacc_indian", None, 10, "en", "auto", "Real Indian-accented English (EdAcc)"),
    ("05_tamil", "mile_tamil", None, 12, "ta", "auto", "Real Tamil (IISc MILE)"),
    ("06_tamil_then_english", "switch_ta_en", None, 8, "ta+en", "auto", "Tamil sentence followed by English"),
    ("07_hindi", "mucs_hindi", None, 10, "hi", "hi", "Real Hindi (MUCS) - choose Hindi in the language box"),
    ("08_far_noisy_mic", "ami_sdm", None, 10, "en", "auto", "Real meeting from a far room microphone (AMI distant mic)"),
]
GAP_S = 2.0
TARGET_RMS = 0.08


def ts(t):
    t = int(t)
    return f"{t // 3600:02}:{t % 3600 // 60:02}:{t % 60:02}"


def level(x):
    n = len(x) // 512
    r = np.sqrt(np.mean(x[: n * 512].reshape(n, 512) ** 2, axis=1)) if n else np.array([1e-3])
    loud = np.sqrt(np.mean(np.sort(r)[n // 2:] ** 2)) + 1e-9
    return np.clip(x * min(30.0, TARGET_RMS / loud), -0.99, 0.99).astype(np.float32)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    py = str(HERE.parent / "backend" / ".venv" / "Scripts" / "python.exe")
    summary = []
    for name, set_name, _, count, lang, app_lang, desc in TRACKS:
        items = read_manifest(HERE / "data" / set_name / "manifest.jsonl")[:count]
        parts, refs, t = [np.zeros(int(1.0 * SR), np.float32)], [], 1.0
        for it in items:
            x = level(load_wav(it["audio_path"]))
            refs.append((t, it["reference"]))
            parts += [x, np.zeros(int(GAP_S * SR), np.float32)]
            t += len(x) / SR + GAP_S
        audio = np.concatenate(parts)
        wav = out / f"{name}.wav"
        save_wav(wav, audio)
        (out / f"{name}_CORRECT_TEXT.txt").write_text(
            f"{desc}\nLanguage box: {'Hindi' if app_lang == 'hi' else 'Auto'}\n\n" +
            "\n".join(f"[{ts(a)}] {r}" for a, r in refs) + "\n", encoding="utf-8")
        # what the app makes of the same file (clean input, full pipeline)
        res_json = out / f"_{name}_app.json"
        args = [py, str(HERE / "transcribe_file.py"), str(wav), str(res_json), "--language", app_lang]
        if app_lang == "hi":
            args += ["--languages", "en,ta,hi"]
        subprocess.run(args, check=True, capture_output=True)
        lines = json.loads(res_json.read_text(encoding="utf-8"))["lines"]
        hyp = " ".join(l["text"] for l in lines)
        c = error_counts(" ".join(r for _, r in refs), hyp, lang.split("+")[0])
        wer, cer = rates(c)
        (out / f"{name}_APP_RESULT_direct.txt").write_text(
            f"What Live Captions 1.3.0 writes when this file is fed in directly (perfect audio).\n"
            f"Word error rate {wer * 100:.1f}%  |  character error rate {cer * 100:.1f}%\n\n" +
            "\n".join(f"[{ts(l['t'])}] {l['text']}" for l in lines) + "\n", encoding="utf-8")
        res_json.unlink()
        summary.append((name, desc, len(audio) / SR, wer * 100, cer * 100, app_lang))
        print(f"{name}: {len(audio) / SR:.0f}s  WER {wer * 100:.1f}%  CER {cer * 100:.1f}%", flush=True)
    (out / "_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
