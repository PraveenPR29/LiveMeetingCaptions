"""Transcript quality, Phase 1 (docs/MEETING_QUALITY_AUDIT_2026-12-11.md): duplicate marking between microphone and
meeting audio, start-time ordering, short acknowledgements, source labels, AI summary attribution, old meetings.
Synthetic lines (the real meeting's audio is not available); sentences taken from the audited transcript where useful."""
import copy
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from helpers import ROOT, FakeEngine, make_session, tone_speech
import dedupe
import exporter
import summarizer
import transcript_view as TV

UI_JS = ROOT / "app" / "ui" / "transcript_view.js"
NODE = shutil.which("node")


def line(id, source, t, text, step=0.3, words=True, **kw):
    """A caption line as the session stores it; word times step seconds apart (meeting time)."""
    ws = text.split()
    l = {"type": "caption", "id": id, "source": source, "t": t, "t_end": round(t + step * max(1, len(ws)), 2),
         "ts": f"00:{int(t) // 60:02}:{int(t) % 60:02}", "text": text, "bookmarked": False,
         "speaker": "S2" if source == "system" else "mic", "who": "Speaker 2" if source == "system" else "Microphone"}
    if words:
        l["words"] = [[w, round(t + i * step, 2), round(t + i * step + step * 0.8, 2), 0.9] for i, w in enumerate(ws)]
    l.update(kw)
    return l


# ---------------------------------------------------------------- 1-7 duplicate detection
class DuplicateMatching(unittest.TestCase):
    def test_near_identical_sentence(self):                                    # case 4
        mic = line(1, "mic", 459.0, "It is not that we are not saying anything doesn't mean we are not seeing anything.")
        sysl = line(0, "system", 459.2, "It is not that we are not saying anything, doesn't mean we are not seeing anything.")
        ev = dedupe.match(mic, sysl)
        self.assertIsNotNone(ev)
        self.assertGreaterEqual(ev["score"], 0.95)
        dedupe.link(mic, [sysl])
        self.assertEqual(mic["dup"]["of"], 0)
        self.assertEqual(mic["dup"]["kind"], "full")
        self.assertNotIn("dup", sysl)                        # the meeting-audio line is the original
        self.assertIn("reason", mic["dup"])
        self.assertIn("score", mic["dup"])

    def test_one_word_different(self):                                         # audit pair 03:38 / 03:39
        mic = line(1, "mic", 219.0, "And we are still stuck on it.")
        sysl = line(0, "system", 218.8, "And we are still stuck on this.")
        dedupe.link(mic, [sysl])
        self.assertEqual(mic["dup"]["kind"], "full")
        self.assertGreaterEqual(mic["dup"]["coverage"], 0.8)

    def test_mic_holds_part_of_a_longer_meeting_line(self):                     # case 3 (audit 07:01 / 07:07)
        sysl = line(0, "system", 421.0, "All of you guys, he's talking to you 40 minutes, standing there, then there's nothing.")
        mic = line(1, "mic", 421.0 + 0.3 * 11, "than there's nothing")     # same moment as "then there's nothing"
        dedupe.link(mic, [sysl])
        self.assertEqual(mic["dup"]["kind"], "full")         # everything the mic line says is in the other line

    def test_mic_line_with_extra_words_is_only_partly_marked(self):            # case 3 (partial)
        sysl = line(0, "system", 100.0, "and we are still stuck on this")
        mic = line(1, "mic", 100.1, "and we are still stuck on this I will check the routing table now")
        dedupe.link(mic, [sysl])
        self.assertEqual(mic["dup"]["kind"], "partial")      # shown in the clean view: it has its own words
        self.assertLess(mic["dup"]["coverage"], 0.8)

    def test_two_word_line_inside_a_longer_one(self):                          # audit 02:59
        sysl = line(0, "system", 179.0, "this parameter.")
        mic = line(1, "mic", 179.05, "This parameter. December 15 started only PL standard new stages.")
        dedupe.link(mic, [sysl])
        self.assertEqual(mic["dup"]["kind"], "partial")

    def test_repeating_a_sentence_afterwards_is_not_a_duplicate(self):         # case 5
        sysl = line(0, "system", 10.0, "please deploy the build today")
        mic = line(1, "mic", 13.5, "please deploy the build today")         # said again 3.5 s later
        self.assertIsNone(dedupe.match(mic, sysl))

    def test_similar_sentences_at_the_same_time_are_not_merged(self):          # case 5
        sysl = line(0, "system", 10.0, "I will check the deposit page")
        mic = line(1, "mic", 10.0, "we will check the withdrawal page")
        self.assertIsNone(dedupe.match(mic, sysl))

    def test_short_reply_at_a_different_moment_is_not_a_duplicate(self):       # case 5
        sysl = line(0, "system", 10.0, "okay")
        mic = line(1, "mic", 11.5, "okay")
        self.assertIsNone(dedupe.match(mic, sysl))
        mic_same = line(2, "mic", 10.1, "Okay.")
        self.assertIsNotNone(dedupe.match(mic_same, sysl))

    def test_far_apart_lines_never_match(self):
        self.assertIsNone(dedupe.match(line(1, "mic", 100.0, "the same words here"),
                                       line(0, "system", 10.0, "the same words here")))

    def test_tamil_duplicate(self):                                            # case 6
        self.assertEqual(dedupe.tokens("பண்ணிருக்காங்க."), ["பண்ணிருக்காங்க"])     # vowel signs stay in the word
        sysl = line(0, "system", 50.0, "நான் நாளைக்கு அந்த ரிப்போர்ட்டை அனுப்புறேன்")
        mic = line(1, "mic", 50.2, "நான் நாளைக்கு அந்த ரிப்போர்ட்ட அனுப்புறேன்")
        dedupe.link(mic, [sysl])
        self.assertEqual(mic["dup"]["kind"], "full")

    def test_tamil_english_mixed_duplicate(self):                              # case 7
        sysl = line(0, "system", 1673.0, "அந்த MGR position-க்கு different modules configure பண்ணிருக்காங்க.")
        mic = line(1, "mic", 1673.1, "அந்த MGR position-க்கு different module configure பண்ணிருக்காங்க")
        dedupe.link(mic, [sysl])
        self.assertEqual(mic["dup"]["kind"], "full")

    def test_different_tamil_sentences_are_not_merged(self):
        sysl = line(0, "system", 50.0, "நான் நாளைக்கு அந்த ரிப்போர்ட்டை அனுப்புறேன்")
        mic = line(1, "mic", 50.0, "அவங்க இன்னைக்கு meeting-ல இல்ல")
        self.assertIsNone(dedupe.match(mic, sysl))

    def test_mark_removed_when_the_line_changes(self):
        sysl = line(0, "system", 10.0, "and we are still stuck on this")
        mic = line(1, "mic", 10.1, "and we are still stuck on this")
        dedupe.link(mic, [sysl])
        self.assertIn("dup", mic)
        mic.update(line(1, "mic", 10.1, "I will call the bridge team after lunch"))
        changed = dedupe.link(mic, [sysl])
        self.assertNotIn("dup", mic)
        self.assertEqual(changed, [mic])

    def test_verified_user_voice_is_the_original(self):
        mic = line(1, "mic", 10.0, "I will send the routing changes today", speaker="you", who="You", voice_match=0.71)
        sysl = line(0, "system", 10.4, "I will send the routing changes today")
        dedupe.link(mic, [sysl])
        self.assertNotIn("dup", mic)
        self.assertEqual(sysl["dup"]["of"], 1)              # the meeting audio repeated the user

    def test_thresholds_are_configurable(self):
        p = dedupe.params({"max_lag_s": "5", "unknown": 1})
        self.assertEqual(p["max_lag_s"], 5.0)
        self.assertNotIn("unknown", p)
        sysl = line(0, "system", 10.0, "please deploy the build today")
        mic = line(1, "mic", 13.5, "please deploy the build today")
        self.assertIsNotNone(dedupe.match(mic, sysl, p))     # a wider lag allowance now accepts it


class SessionDuplicates(unittest.TestCase):
    """The order in which the two sources finish recognition must not matter (audit finding 3.1)."""

    def run_pair(self, first, second):
        eng = FakeEngine("kili", text="and we are still stuck on this")
        s, st, ev = make_session(engines={"kili": eng})
        times = {"mic": 10.0, "system": 10.2}
        for src in (first, second):
            s.process_utterance(src, tone_speech(3.0), times[src], times[src] + 3.0)
        return s, ev

    def check(self, s, ev):
        L = s.meeting["lines"]
        self.assertEqual(len(L), 2)                                          # nothing deleted
        self.assertEqual({l["text"] for l in L}, {"and we are still stuck on this"})   # recognised text untouched
        mic = next(l for l in L if l["source"] == "mic")
        sysl = next(l for l in L if l["source"] == "system")
        self.assertEqual(mic["dup"]["of"], sysl["id"])
        self.assertEqual(mic["dup"]["kind"], "full")
        self.assertNotIn("dup", sysl)
        self.assertTrue(any(e["type"] == "line_update" and e["line"]["id"] == mic["id"] and "dup" in e["line"]
                            for e in ev) or any(e["type"] == "caption" and e["line"]["id"] == mic["id"] for e in ev))

    def test_mic_line_first(self):                                             # case 1
        s, ev = self.run_pair("mic", "system")
        self.check(s, ev)
        self.assertTrue(any(e["type"] == "line_update" and "dup" in e["line"] for e in ev))   # marked afterwards

    def test_meeting_audio_line_first(self):                                   # case 2
        s, ev = self.run_pair("system", "mic")
        self.check(s, ev)

    def test_switched_off(self):
        eng = FakeEngine("kili", text="and we are still stuck on this")
        s, st, ev = make_session({"duplicate_detection": False}, engines={"kili": eng})
        s.process_utterance("mic", tone_speech(3.0), 10.0, 13.0)
        s.process_utterance("system", tone_speech(3.0), 10.2, 13.2)
        self.assertEqual(len(s.meeting["lines"]), 2)
        self.assertFalse(any("dup" in l for l in s.meeting["lines"]))


# ---------------------------------------------------------------- 8 ordering
class Ordering(unittest.TestCase):
    def meeting(self):
        # stored in the order recognition finished: the mic line (started 70.0) finished after the 71.0 line
        L = [line(0, "system", 60.0, "Yes, yes."), line(1, "system", 71.0, "Where is your group? Open the group."),
             line(2, "mic", 70.0, "If we changed.")]
        return {"id": "20261211-170600", "title": "t", "started_at": "2026-12-11T17:06:00", "duration": "00:02:00",
                "platform": None, "lines": L, "summary": None}

    def test_ordered_by_start_time_and_storage_unchanged(self):              # case 8
        m = self.meeting()
        self.assertEqual([l["id"] for l in TV.ordered(m["lines"])], [0, 2, 1])
        self.assertEqual([l["id"] for l in m["lines"]], [0, 1, 2])         # stored order / ids untouched

    def test_exports_in_start_time_order(self):
        m = self.meeting()
        txt = exporter.to_txt(m)
        self.assertLess(txt.index("If we changed."), txt.index("Where is your group?"))
        md = exporter.to_md(m)
        self.assertLess(md.index("If we changed."), md.index("Where is your group?"))
        srt = exporter.to_srt(m).strip().split("\n\n")
        self.assertEqual([b.split("\n")[0] for b in srt], ["1", "2", "3"])
        starts = [b.split("\n")[1].split(" --> ")[0] for b in srt]
        self.assertEqual(starts, sorted(starts))
        self.assertIn("If we changed.", srt[1])
        self.assertEqual(json.loads(exporter.to_json(m))["lines"], m["lines"])   # JSON = stored meeting as is
        exporter.to_docx(m)

    def test_same_start_keeps_creation_order(self):
        L = [line(5, "system", 3.0, "hello, share your screen."), line(4, "mic", 3.0, "Yes, it is.")]
        self.assertEqual([l["id"] for l in TV.ordered(L)], [4, 5])


# ---------------------------------------------------------------- 9-10 acknowledgements
class Acknowledgements(unittest.TestCase):
    def test_meaningful_one_word_replies_are_never_fillers(self):              # case 9
        for t in ["Yes.", "No", "Stop!", "Okay.", "ok.", "Sure.", "Right.", "What?", "சரி", "இல்ல", "ஆமா", "வேண்டாம்",
                  "Thank you.", "Two.", "நீ.", "Yeah, if it is working.", "ம், copy the parameter"]:
            self.assertFalse(TV.is_filler(t), t)

    def test_bare_acknowledgements_are_fillers(self):
        for t in ["ம்.", "உம்.", "ஹம்.", "ம், ம்.", "Yeah.", "Yeah, yeah, yeah.", "Hmm.", "Mm-hmm.", "ஆ."]:
            self.assertTrue(TV.is_filler(t), t)

    def test_ai_input_leaves_out_fillers_and_copies_but_keeps_bookmarks(self):
        L = [line(0, "system", 10.0, "and we are still stuck on this"),
             line(1, "mic", 10.1, "and we are still stuck on this"),
             line(2, "mic", 20.0, "ம்."), line(3, "mic", 30.0, "ம்.", bookmarked=True),
             line(4, "system", 40.0, "No.")]
        before = copy.deepcopy(L)
        kept = [l["id"] for l in TV.ai_lines(L)]
        self.assertEqual(kept, [0, 3, 4])
        self.assertEqual(L, before)                          # the meeting itself is not changed


@unittest.skipUnless(NODE, "node not installed")
class UICleanView(unittest.TestCase):
    """The real app/ui/transcript_view.js, run in Node."""

    def js(self, expr, data):
        script = (f"const TV = require({json.dumps(str(UI_JS))}); const data = {json.dumps(data, ensure_ascii=False)};"
                  f"process.stdout.write(JSON.stringify({expr}));")
        out = subprocess.run([NODE, "-e", script], capture_output=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr.decode("utf-8", "replace"))
        return json.loads(out.stdout.decode("utf-8"))

    def test_filler_list_and_rules_match_python(self):
        self.assertEqual(set(self.js("[...TV.FILLERS]", None)), TV.FILLERS)
        samples = ["ம்.", "உம்.", "Yeah, yeah.", "Yes.", "No", "சரி", "Hmm.", "Mm-hmm.", "ம், copy the parameter", "Okay."]
        self.assertEqual(self.js("data.map(TV.isFiller)", samples), [TV.is_filler(t) for t in samples])
        self.assertEqual(self.js("data.map(t => TV.tokens(t))", samples), [dedupe.tokens(t) for t in samples])

    def test_grouping(self):                                                   # case 10
        L = [line(0, "system", 10.0, "and we are still stuck on this"),
             line(1, "mic", 10.1, "and we are still stuck on this",
                  dup={"of": 0, "kind": "full", "score": 1.0, "reason": "r", "matched": "m"}),
             line(2, "mic", 20.0, "ம்."), line(3, "mic", 25.0, "உம்."), line(4, "system", 27.0, "Yeah."),
             line(5, "system", 30.0, "No."),
             line(6, "mic", 40.0, "ம்.", bookmarked=True),
             line(7, "mic", 50.0, "this parameter and more words",
                  dup={"of": 5, "kind": "partial", "score": 1.0, "reason": "r", "matched": "m"})]
        items = self.js("TV.buildView(data, true).map(i => i.kind === 'line' ? "
                        "{k: 'line', id: i.line.id, copies: i.copies.map(c => c.id)} : {k: 'fillers', ids: i.lines.map(l => l.id)})", L)
        self.assertEqual(items, [{"k": "line", "id": 0, "copies": [1]},
                                 {"k": "fillers", "ids": [2, 3, 4]},
                                 {"k": "line", "id": 5, "copies": []},
                                 {"k": "line", "id": 6, "copies": []},           # bookmarked: never folded
                                 {"k": "line", "id": 7, "copies": []}])          # partial: shown
        raw = self.js("TV.buildView(data, false).map(i => i.line.id)", L)
        self.assertEqual(raw, list(range(8)))                                    # raw view: every line

    def test_ui_order_and_labels(self):
        L = [line(0, "system", 71.0, "Where is your group?"), line(1, "mic", 70.0, "If we changed.")]
        legacy = {"type": "caption", "id": 2, "source": "mic", "speaker": "you", "who": "You", "t": 1, "text": "x"}
        verified = dict(legacy, id=3, voice_match=0.7)
        others = {"type": "caption", "id": 4, "source": "system", "speaker": "others", "who": "Others", "t": 2, "text": "y"}
        self.assertEqual(self.js("TV.sortLines(data).map(l => l.id)", L), [1, 0])
        self.assertEqual(self.js("data.map(TV.whoLabel)", [legacy, verified, others, L[0]]),
                         ["Microphone", "You", "Meeting audio", "Speaker 2"])
        self.assertEqual([TV.display_who(x) for x in (legacy, verified, others, L[0])],
                         ["Microphone", "You", "Meeting audio", "Speaker 2"])


# ---------------------------------------------------------------- 11 old meetings
class OldMeetings(unittest.TestCase):
    LEGACY = {   # shape of a meeting saved by 1.4.2 and earlier: "You" for every mic line, "Others", no dup marks
        "id": "20261210-144956", "title": "Meeting", "started_at": "2026-12-10T14:49:56", "platform": None,
        "settings": {"source": "both"}, "duration": "00:00:30", "speakers": {}, "summary": None,
        "lines": [
            {"type": "caption", "id": 0, "t": 4.8, "t_end": 6.0, "ts": "00:00:04", "source": "mic", "speaker": "you",
             "who": "You", "bookmarked": False, "text": "and we are still stuck on this", "language": "en"},
            {"type": "caption", "id": 1, "t": 4.6, "t_end": 6.2, "ts": "00:00:04", "source": "system",
             "speaker": "others", "who": "Others", "bookmarked": True, "text": "and we are still stuck on this",
             "language": "en"},
            {"type": "caption", "id": 2, "t": 9.0, "ts": "00:00:09", "source": "mic", "who": "You", "text": "ம்."},
        ]}

    def test_exports_and_labels(self):                                         # case 11
        m = copy.deepcopy(self.LEGACY)
        txt = exporter.to_txt(m)
        self.assertIn("Microphone (en): and we are still stuck on this", txt)
        self.assertIn("Meeting audio (en)", txt)
        self.assertNotIn(" You ", txt)
        for fmt, (fn, _) in exporter.EXPORTERS.items():
            fn(m)
        self.assertEqual(m, self.LEGACY)                     # exporting changes nothing

    def test_duplicates_found_on_a_copy_only(self):
        m = copy.deepcopy(self.LEGACY)
        view = copy.deepcopy(m)
        dedupe.annotate(view["lines"])
        self.assertEqual(view["lines"][0]["dup"]["of"], 1)
        self.assertEqual(m, self.LEGACY)

    def test_history_view_does_not_rewrite_the_file(self):
        import main
        path = main.TRANSCRIPTS_DIR / f"{self.LEGACY['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.LEGACY, ensure_ascii=False, indent=1), encoding="utf-8")
        before = path.read_bytes()
        try:
            view = main.meeting_view(self.LEGACY["id"])
            self.assertEqual(view["lines"][0]["dup"]["of"], 1)         # marks computed for the view
            self.assertEqual(path.read_bytes(), before)                # file untouched
            listed = next(x for x in main.meetings() if x["id"] == self.LEGACY["id"])
            self.assertEqual(listed["speakers"], ["Meeting audio", "Microphone"])
            hit = next(h for h in main.search("stuck") if h["meeting_id"] == self.LEGACY["id"])
            self.assertEqual(hit["who"], "Microphone")
            self.assertEqual(path.read_bytes(), before)
        finally:
            path.unlink()

    def test_summary_of_old_meeting(self):
        out = summarizer._rule_based(TV.ai_lines(copy.deepcopy(self.LEGACY["lines"])))
        self.assertIn("summary", out)


# ---------------------------------------------------------------- 12 AI summary attribution
class SummaryAttribution(unittest.TestCase):
    LINES = [line(0, "system", 10.0, "Ravi, please fix the routing for the elite group by Friday."),
             line(1, "mic", 10.2, "please fix the routing for the elite group by Friday"),          # mic copy
             line(2, "mic", 30.0, "I will send the report tomorrow."),                              # unverified mic
             line(3, "mic", 40.0, "I will update the parameters today.", speaker="you", who="You", voice_match=0.8),
             line(4, "mic", 50.0, "ம்.")]

    def test_transcript_given_to_the_ai(self):                                 # case 12
        L = copy.deepcopy(self.LINES)
        text = summarizer.transcript_text(L)
        rows = text.split("\n")
        self.assertEqual(len(rows), 3)                       # mic copy and "ம்" left out
        self.assertIn("Speaker 2: Ravi, please fix", rows[0])
        self.assertIn("Microphone: I will send the report", rows[1])
        self.assertIn("You: I will update the parameters", rows[2])
        self.assertEqual(L, self.LINES)                      # stored lines unchanged
        for p in (summarizer.PROMPT, summarizer.ACTIONS_PROMPT, summarizer.SUMMARY_TEXT_PROMPT):
            self.assertIn('Do NOT assume a "Microphone" line was said by the note-taker', p)
        self.assertIn('"unclear"', summarizer.PROMPT)
        self.assertIn('Never use "Microphone"', summarizer.PROMPT)
        self.assertNotIn('"You" is the note-taker', summarizer.PROMPT)
        summarizer.PROMPT.format(transcript="x")             # still a valid template
        summarizer.ACTIONS_PROMPT.format(transcript="x")

    def test_microphone_is_never_an_owner(self):
        out = summarizer._rule_based(TV.ai_lines(copy.deepcopy(self.LINES)))
        owners = {a["task"]: a["owner"] for a in out["action_items"]}
        self.assertEqual(owners["I will send the report tomorrow."], "")
        self.assertEqual(owners["I will update the parameters today."], "You")
        self.assertNotIn("Microphone", {a["owner"] for a in out["action_items"]})

    def test_ai_answer_grounded(self):
        captured = []

        def fake_call(settings, prompt):
            captured.append(prompt)
            return {"summary": "Routing for the elite group was discussed. A report was mentioned.",
                    "decisions": [], "topics": [], "unclear": ["Who will send the report is not clear."],
                    "action_items": [{"task": "Send the report", "owner": "Microphone", "due": "tomorrow"}]}
        orig = (summarizer.llm_engine.ready, summarizer._ollama_call)
        summarizer.llm_engine.ready = lambda: ("http://127.0.0.1:1", "test-model")
        summarizer._ollama_call = fake_call
        try:
            out = summarizer.summarize(copy.deepcopy(self.LINES), {"ai_engine": "auto"})
        finally:
            summarizer.llm_engine.ready, summarizer._ollama_call = orig
        self.assertTrue(captured)
        self.assertEqual(captured[0].count("fix the routing"), 1)       # the microphone copy was not sent
        task = next(a for a in out["action_items"] if a["task"].lower().startswith("send the report"))
        self.assertEqual(task["owner"], "")                  # "Microphone" is not a person
        self.assertEqual(out["unclear"], ["Who will send the report is not clear."])
        self.assertIn("UNCLEAR OR NOT STATED", exporter.to_txt({"title": "t", "started_at": "2026-12-11T17:06",
                                                                 "lines": [], "summary": out}))


if __name__ == "__main__":
    unittest.main()
