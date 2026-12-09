"""Second-pass verification (verify.py) with mock models, the app-comparison scorer, and forced scoring with the
real model where available."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import DATA, MODELS, SR
import verify as V


class FakeKili:
    """forced_score: higher for the candidate words listed in `acoustic` (what the audio 'contains')."""

    def __init__(self, acoustic):
        self.acoustic = acoustic
        self.tokenizer = type("T", (), {"encode": staticmethod(lambda text: [hash(w) % 1000 for w in text.split()])})()

    def encode(self, audio):
        return np.zeros((100, 4), np.float32), 100

    def forced_score(self, f, f0, f1, prefix, ids):
        return self.acoustic.get(len(ids), -5.0)


class FakeWhisper:
    def __init__(self, alt, lm):
        self.alt, self.lm = alt, lm

    def encode(self, audio):
        return "enc"

    def decode(self, enc, **kw):
        return {"text": self.alt}

    def score(self, enc, text, language="en", prompt=""):
        return self.lm.get(text, -20.0), len(text.split())


def words(spec):
    """'We[.99] need to comes[.4] the margin' -> [[w, start, end, conf]]"""
    out, t = [], 0.0
    for tok in spec.split():
        w, conf = (tok.split("[")[0], float(tok.split("[")[1][:-1])) if "[" in tok else (tok, 0.99)
        out.append([w, t, t + 0.3, conf])
        t += 0.35
    return out


class SecondPass(unittest.TestCase):
    def test_nothing_uncertain_means_no_second_pass(self):
        v = V.Verifier(FakeKili({}), FakeWhisper("x", {}))
        self.assertIsNone(v.verify(np.zeros(SR), {"words": words("we need to increase the margin")}))

    def test_supported_correction_is_applied_and_original_kept(self):
        kw = words("we need to comes[0.4] the margin.")
        alt = "We need to increase the margin."
        lm = {"we need to comes the margin": -30.0, "we need to increase the margin": -8.0}
        kili = FakeKili({3: -4.0})                           # anchor + 1 word + anchor = 3 tokens, both versions
        r = V.Verifier(kili, FakeWhisper(alt, lm)).verify(np.zeros(SR), {"words": kw})
        self.assertEqual(r["text"], "we need to increase the margin.")
        self.assertEqual(r["corrections"][0]["from"], "comes")
        self.assertEqual(r["alternative"], alt)

    def test_grammar_alone_cannot_change_a_word(self):
        """Whisper prefers the new wording, but the acoustic model says the audio does not contain it."""
        kw = words("the moral[0.5] of the story")
        lm = {"the moral of the story": -15.0, "the morale of the story": -5.0}

        class Acoustic(FakeKili):
            def forced_score(self, f, f0, f1, prefix, ids):
                return -1.0 if ids == self.tokenizer.encode("the moral of") else -9.0
        r = V.Verifier(Acoustic({}), FakeWhisper("the morale of the story", lm)).verify(np.zeros(SR), {"words": kw})
        self.assertEqual(r["text"], "the moral of the story")
        self.assertEqual(r["corrections"], [])

    def test_confident_words_are_never_touched(self):
        kw = words("he comes[0.98] to the office[0.3]")
        lm = {"he comes to the office": -10.0, "he increase to the office": -2.0}
        r = V.Verifier(FakeKili({3: -1.0}), FakeWhisper("he increase to the office", lm)).verify(
            np.zeros(SR), {"words": kw})
        self.assertEqual(r["text"], "he comes to the office")

    def test_heard_words_are_never_deleted(self):
        kw = words("they're[0.5] probably going home")
        lm = {"they're probably going home": -10.0, "going home": -1.0}
        r = V.Verifier(FakeKili({2: 0.0}), FakeWhisper("going home", lm)).verify(np.zeros(SR), {"words": kw})
        self.assertEqual(r["text"], "they're probably going home")

    def test_acceptance_rule(self):
        self.assertTrue(V.Verifier.accept(dk=-1.0, dw=V.W_MARGIN + 0.5))
        self.assertFalse(V.Verifier.accept(dk=-(V.K_MARGIN + 0.1), dw=50.0))   # acoustics reject it
        self.assertFalse(V.Verifier.accept(dk=5.0, dw=V.W_MARGIN - 0.5))       # context does not prefer it


@unittest.skipUnless((MODELS / "kili" / "onnx" / "encoder_int8.onnx.data").exists()
                     and (DATA / "synthetic_phrases" / "manifest.jsonl").exists(), "model / data")
class ForcedScore(unittest.TestCase):
    def test_true_words_score_higher_than_wrong_words(self):
        import parakeet
        from bench_utils import load_wav, read_manifest
        k = parakeet.ParakeetONNX(MODELS / "kili")
        it = next(i for i in read_manifest(DATA / "synthetic_phrases" / "manifest.jsonl")
                  if i["reference"].startswith("Please increase"))
        f, n = k.encode(load_wav(it["audio_path"]))
        good = k.forced_score(f, 0, n, [], k.tokenizer.encode("Please increase the limit for this trading account"))
        bad = k.forced_score(f, 0, n, [], k.tokenizer.encode("Please comes the limit for this trading account"))
        self.assertGreater(good, bad + 5)
        g = k._greedy(f, n)
        exact = k.forced_score(f, 0, n, [], g["ids"])
        self.assertGreaterEqual(exact, g["score"] - 1e-3)     # sum over all alignments >= the greedy path itself


class CompareApps(unittest.TestCase):
    def test_scores_and_formats(self):
        import compare_apps as C
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "reference.txt").write_text("We need to increase the margin requirement by 5 percent.\n"
                                             "Ravi will check the MT5 deposit.\n", encoding="utf-8")
            (d / "ours.json").write_text(json.dumps({"lines": [
                {"type": "caption", "text": "We need to increase the margin requirement by 5%.", "t_end": 3.0, "shown_at": 3.8},
                {"type": "caption", "text": "Ravi will check the MT5 deposit.", "t_end": 6.0, "shown_at": 6.9}]}),
                encoding="utf-8")
            (d / "other.vtt").write_text("WEBVTT\n\n00:00:00.000 --> 00:00:03.000\n<v Speaker 1>We need to comes the "
                                         "margin requirement by five percent.</v>\n\n00:00:03.000 --> 00:00:06.000\n"
                                         "Speaker 2: Ravi will check the empty five deposit.\n", encoding="utf-8")
            (d / "comparison.json").write_text(json.dumps({
                "recording": "demo", "language": "en", "conditions": "test",
                "terms": ["MT5", "margin", "deposit"], "proper_nouns": ["Ravi"],
                "apps": {"ours": {"file": "ours.json"}, "other": {"file": "other.vtt"},
                         "missing": {"file": "nope.txt"}}}), encoding="utf-8")
            import sys
            argv = sys.argv
            sys.argv = ["x", str(d)]
            try:
                C.main()
            finally:
                sys.argv = argv
            res = json.loads((d / "results.json").read_text(encoding="utf-8"))["apps"]
        self.assertEqual(res["ours"]["WER"], 0.0)
        self.assertEqual(res["ours"]["numbers"], "1/1 (100%)")
        self.assertEqual(res["ours"]["caption_latency_s"]["mean"], 0.85)
        self.assertGreater(res["other"]["WER"], 0)
        self.assertTrue(res["other"]["technical_terms"].startswith("2/3"))   # MT5 missed
        self.assertTrue(res["other"]["complete_sentences"].startswith("1/2"))   # 9/10 words = complete, 5/6 not
        self.assertIn("pending", res["missing"]["status"])


if __name__ == "__main__":
    unittest.main()
