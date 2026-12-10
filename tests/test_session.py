"""Caption pipeline (session.py) with mock engines: sentence lines, language routing and state, filters,
error recovery, queue order, preview scheduling. No audio devices and no real models needed."""
import queue
import threading
import time
import unittest

import numpy as np

from helpers import SR, FakeEngine, make_session, tone_speech
import session as S


def utt(s, source, t0, seconds, **kw):
    s.process_utterance(source, tone_speech(seconds), t0, t0 + seconds, seconds)


def captions(events):
    return [e for e in events if e["type"] == "caption"]


def updates(events):
    return [e for e in events if e["type"] == "line_update"]


class Lines(unittest.TestCase):
    def test_close_utterances_become_one_line_recognised_together(self):
        eng = FakeEngine("kili")
        s, st, ev = make_session(engines={"kili": eng})
        utt(s, "system", 0.0, 2.0)
        utt(s, "system", 2.8, 1.5)          # 0.8 s pause: same sentence
        self.assertEqual(len(captions(ev)), 1)
        self.assertEqual(len(updates(ev)), 1)
        self.assertEqual(len(s.meeting["lines"]), 1)
        # second recognition saw both pieces (2.0 + 0.5 inserted pause + 1.5 s)
        self.assertAlmostEqual(eng.calls[-1][0], 4.0, delta=0.05)
        self.assertEqual(s.meeting["lines"][0]["t_end"], 4.3)

    def test_long_pause_starts_new_line(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})
        utt(s, "system", 0.0, 2.0)
        utt(s, "system", 2.0 + S.TURN_GAP_S + 0.5, 1.0)
        self.assertEqual(len(captions(ev)), 2)

    def test_line_length_is_capped(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})
        t = 0.0
        for _ in range(4):                  # 4 x 8 s back to back > TURN_MAX_S
            utt(s, "system", t, 8.0)
            t += 8.5
        self.assertGreaterEqual(len(captions(ev)), 2)

    def test_sources_never_share_a_line(self):
        eng = FakeEngine("kili", text="the release notes are ready")
        s, st, ev = make_session(engines={"kili": eng})
        utt(s, "system", 0.0, 2.0)
        eng.text = "okay I will check the deposit page"      # different words (similar ones = echo, dropped)
        utt(s, "mic", 2.3, 1.0)
        self.assertEqual(len(captions(ev)), 2)
        self.assertEqual({l["source"] for l in s.meeting["lines"]}, {"system", "mic"})

    def test_speaker_change_starts_new_line(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})
        speakers = iter(["S1", "S2"])
        s._speaker_for = lambda source, audio: next(speakers)
        s._who = lambda source, sid: (sid, sid)
        utt(s, "system", 0.0, 2.0)
        utt(s, "system", 2.5, 2.0)
        self.assertEqual(len(captions(ev)), 2)

    def test_empty_recognition_keeps_previous_text(self):
        eng = FakeEngine("kili")
        s, st, ev = make_session(engines={"kili": eng})
        utt(s, "system", 0.0, 2.0)
        first = s.meeting["lines"][0]["text"]
        eng.text = ""
        utt(s, "system", 2.5, 1.0)
        self.assertEqual(s.meeting["lines"][0]["text"], first)

    def test_word_times_are_meeting_times(self):
        eng = FakeEngine("kili")
        eng.decode = lambda enc, **kw: {"text": "a b", "language": "en", "avg_logprob": -0.1,
                                        "words": [["a", 0.1, 0.3], ["b", 2.6, 2.9]], "no_speech": 0.0}
        s, st, ev = make_session(engines={"kili": eng})
        utt(s, "system", 10.0, 2.0)
        utt(s, "system", 12.8, 1.5)         # pause 0.8 s, inserted 0.5 s -> second piece starts at 2.5 s
        words = s.meeting["lines"][0]["words"]
        self.assertAlmostEqual(words[0][1], 10.1, places=2)
        self.assertAlmostEqual(words[1][1], 12.8 + 0.1, places=2)


class Routing(unittest.TestCase):
    def test_english_tamil_meeting_uses_kili_without_language_detection(self):
        lid_called = []
        s, st, ev = make_session({"language": "auto", "languages": "en,ta"}, engines={"kili": FakeEngine("kili")})
        s._whisper_engine = lambda name: lid_called.append(name)
        r = s.recognize(tone_speech(2.0))
        self.assertEqual(r["engine"], "kili")
        self.assertEqual(lid_called, [])

    def test_chosen_language_routes_to_its_engine(self):
        s, st, ev = make_session({"language": "hi"}, engines={"eng-hi": FakeEngine("indic-hi", "hi")})
        self.assertEqual(s.recognize(tone_speech(2.0))["engine"], "eng-hi")

    def test_failed_engine_is_never_silently_replaced(self):
        """v1.0: if the Hindi model failed to load, Hindi speech went to the Tamil+English model unnoticed."""
        s, st, ev = make_session({"language": "hi"}, engines={"kili": FakeEngine("kili")})
        r = s.recognize(tone_speech(2.0))
        self.assertEqual(r["text"], "")
        self.assertEqual(r["dropped"], "no_engine")
        self.assertTrue(any(e["type"] == "warning" for e in ev))

    def test_auto_with_other_languages_uses_detection_and_needs_two_votes_to_switch(self):
        class FakeLID:
            def __init__(self, answers):
                self.answers = iter(answers)

            def encode(self, a):
                return a

            def detect_language(self, enc, allowed):
                return next(self.answers)
        lid = FakeLID([("en", 0.99), ("hi", 0.6), ("hi", 0.6), ("en", 0.5)])
        s, st, ev = make_session({"language": "auto", "languages": "en,ta,hi"},
                                 engines={"kili": FakeEngine("kili"), "eng-hi": FakeEngine("hi", "hi")})
        s._whisper_engine = lambda name: lid
        a = tone_speech(2.0)
        self.assertEqual(s.recognize(a)["engine"], "kili")        # en, confident
        self.assertEqual(s.recognize(a)["engine"], "kili")        # hi but unsure: one vote, keep en
        self.assertEqual(s.recognize(a)["engine"], "eng-hi")      # second hi vote: switch
        self.assertEqual(s.recognize(a)["engine"], "eng-hi")      # en unsure: keep hi

    def test_short_utterance_keeps_current_language(self):
        s, st, ev = make_session({"language": "auto", "languages": "en,hi"},
                                 engines={"kili": FakeEngine("kili"), "eng-hi": FakeEngine("hi", "hi")})
        s._src_state("system")["lang"] = "hi"
        s._whisper_engine = lambda name: self.fail("no detection for a 0.6 s utterance")
        self.assertEqual(s.recognize(tone_speech(0.6))["engine"], "eng-hi")

    def test_language_state_is_per_source(self):
        s, st, ev = make_session({"language": "auto", "languages": "en,hi"},
                                 engines={"kili": FakeEngine("kili"), "eng-hi": FakeEngine("hi", "hi")})
        s._src_state("mic")["lang"] = "hi"
        s._src_state("system")["lang"] = "en"
        s._whisper_engine = lambda name: self.fail("not needed")
        self.assertEqual(s.recognize(tone_speech(0.6), source="mic")["engine"], "eng-hi")
        self.assertEqual(s.recognize(tone_speech(0.6), source="system")["engine"], "kili")


class Filters(unittest.TestCase):
    def test_real_thank_you_is_kept_for_parakeet(self):
        """v1.0 applied Whisper's hallucination list to every engine and deleted real 'Thank you.' lines."""
        import parakeet
        eng = FakeEngine("kili", text="Thank you.")
        eng.__class__ = type("FakeKili", (FakeEngine, parakeet.ParakeetONNX), {})
        self.assertIsNone(S.Session._junk_reason({"text": "Thank you.", "avg_logprob": -0.05}, eng))

    def test_whisper_hallucination_is_dropped(self):
        from whisper_onnx import WhisperONNX
        eng = object.__new__(WhisperONNX)
        res = {"text": "Thank you.", "avg_logprob": -0.3, "no_speech": 0.7, "compression_ratio": 1.0}
        self.assertEqual(S.Session._junk_reason(res, eng), "whisper_junk")

    def test_whisper_looping_output_is_dropped(self):
        from whisper_onnx import WhisperONNX
        text = "the deposit link the deposit link " * 10
        res = {"text": text, "avg_logprob": -0.2, "no_speech": 0.01,
               "compression_ratio": WhisperONNX._compression_ratio(text)}
        self.assertTrue(WhisperONNX.is_junk(res))

    def test_punctuation_only_is_empty(self):
        self.assertEqual(S.Session._junk_reason({"text": " . "}, FakeEngine("x")), "empty")

    def test_low_confidence_short_text_is_dropped_but_long_text_kept(self):
        e = FakeEngine("x")
        self.assertEqual(S.Session._junk_reason({"text": "uh huh", "avg_logprob": -2.0}, e), "low_confidence")
        self.assertIsNone(S.Session._junk_reason({"text": "we will ship the api next week", "avg_logprob": -2.0}, e))


class WrongLanguage(unittest.TestCase):
    def test_warning_after_consistently_low_confidence(self):
        eng = FakeEngine("kili", avg_logprob=-0.05)
        s, st, ev = make_session(engines={"kili": eng})
        for i in range(3):
            utt(s, "system", 10.0 * i, 2.0)
        self.assertFalse(any(e["type"] == "warning" for e in ev))
        eng.avg_logprob = -0.7                         # e.g. Hindi through the English/Tamil model
        for i in range(3, 6):
            utt(s, "system", 10.0 * i, 2.0)
        self.assertTrue(any(e["type"] == "warning" and "Meeting languages" in e["message"] for e in ev))
        self.assertTrue(s.meeting["lines"][-1]["language_doubt"])
        self.assertNotIn("language_doubt", s.meeting["lines"][0])

    def test_grown_line_is_rechecked(self):
        eng = FakeEngine("kili", avg_logprob=-0.7)
        s, st, ev = make_session(engines={"kili": eng})
        utt(s, "system", 0.0, 2.0)
        self.assertTrue(s.meeting["lines"][0]["language_doubt"])
        eng.avg_logprob = -0.05                    # the whole sentence, recognised with context, is confident
        utt(s, "system", 2.5, 2.0)
        self.assertEqual(len(s.meeting["lines"]), 1)
        self.assertNotIn("language_doubt", s.meeting["lines"][0])


class Worker(unittest.TestCase):
    def run_worker(self, s, items):
        s._q = queue.Queue()
        s._worker_done = threading.Event()
        for it in items:
            s._q.put(it)
        s._q.put(None)
        s._worker()

    def test_error_in_one_utterance_does_not_stop_captions(self):
        good, bad = FakeEngine("kili"), FakeEngine("kili", fail=True)
        s, st, ev = make_session(engines={"kili": good})
        calls = {"n": 0}
        real = s.recognize

        def flaky(audio, source="system", preview=False):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return real(audio, source, preview)
        s.recognize = flaky
        self.run_worker(s, [("system", tone_speech(1.0), 0.0, 1.0), ("system", tone_speech(1.0), 5.0, 6.0)])
        self.assertEqual(len(captions(ev)), 1)
        self.assertTrue(any(e["type"] == "warning" and "boom" in e["message"] for e in ev))

    def test_all_queued_utterances_processed_in_order(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})
        items = [("system", tone_speech(1.0), 3.0 * i, 3.0 * i + 1.0) for i in range(6)]
        self.run_worker(s, items)
        ts = [l["t"] for l in s.meeting["lines"]]
        self.assertEqual(ts, sorted(ts))
        self.assertEqual(len(ts), 6)

    def test_backlog_recognises_joined_line_once(self):
        """When behind, waiting pieces of the same speaker are joined first and recognised once."""
        eng = FakeEngine("kili")
        s, st, ev = make_session(engines={"kili": eng})
        items = [("system", tone_speech(2.0), 0.0, 2.0), ("system", tone_speech(2.0), 2.5, 4.5),
                 ("system", tone_speech(2.0), 5.0, 7.0)]
        self.run_worker(s, items)
        self.assertEqual(len(s.meeting["lines"]), 1)
        self.assertEqual(len(eng.calls), 2)                        # first piece (new line) + once for the rest
        self.assertAlmostEqual(eng.calls[-1][0], 7.0, delta=0.05)   # 3 x 2 s + 2 x 0.5 s pauses

    def test_backlog_warning(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})
        items = [("system", tone_speech(8.0), 10.0 * i, 10.0 * i + 8.0) for i in range(5)]
        self.run_worker(s, items)
        self.assertTrue(any(e["type"] == "warning" and "behind" in e["message"] for e in ev))

    def test_waits_for_engines_before_recognising(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})
        s._eng_ready = threading.Event()
        threading.Timer(0.3, s._eng_ready.set).start()
        t0 = time.time()
        self.run_worker(s, [("system", tone_speech(1.0), 0.0, 1.0)])
        self.assertGreaterEqual(time.time() - t0, 0.25)
        self.assertEqual(len(captions(ev)), 1)

    def test_preview_never_runs_while_utterances_wait(self):
        s, st, ev = make_session(engines={"kili": FakeEngine("kili")})

        class Stream:
            source, in_speech = "system", True

            def current_audio(self):
                return tone_speech(2.0), 0.0
        s.capture = type("C", (), {"streams": [Stream()]})()
        s._q = queue.Queue()
        s._q.put(("system", tone_speech(1.0), 0.0, 1.0))
        s._maybe_partial()
        self.assertFalse(any(e["type"] == "partial" for e in ev))
        s._q = queue.Queue()
        s._maybe_partial()
        self.assertTrue(any(e["type"] == "partial" for e in ev))


class Levelling(unittest.TestCase):
    def test_quiet_and_loud_pieces_end_at_same_level(self):
        loud, quiet = S.Session._level(tone_speech(1.0, 0.3)), S.Session._level(tone_speech(1.0, 0.003))
        r = lambda x: float(np.sqrt(np.mean(x ** 2)))
        self.assertAlmostEqual(r(loud) / r(quiet), 1.0, delta=0.1)

    def test_silence_is_not_blown_up(self):
        x = S.Session._level(np.zeros(SR, np.float32))
        self.assertEqual(float(np.abs(x).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
