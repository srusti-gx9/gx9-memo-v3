"""Tests for llm/meeting_search.py (MIN-088). Run: python3 -m unittest tests.test_meeting_search -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "llm"))
import meeting_search as ms  # noqa: E402

T1 = """[00:00 - 00:20] Speaker 1
Welcome everyone, today we review the budget for the next quarter.

[00:21 - 00:50] Speaker 2  (new speaker)
The cloud budget is over by ten percent, we should reduce GPU hours.

[00:51 - 12:30] Speaker 1
Agreed. Ravi will send the revised forecast by Friday.
"""
M1 = {
    "summary": "The team reviewed the quarterly cloud budget and agreed to reduce GPU hours.",
    "topics": ["Cloud budget", "GPU usage"],
    "decisions": ["Reduce GPU hours next quarter"],
    "action_items": [{"task": "Send revised forecast", "owner": "Ravi", "deadline": "Friday"}],
    "commitments": [], "questions": [], "follow_ups": [], "risks": ["Budget overrun"],
    "blockers": [], "dependencies": [],
}
T2 = """[00:00 - 01:10] Speaker 1
Kickoff for the diarization benchmark, speaker counts look correct.

[01:11 - 03:40] Speaker 3
We still need word level timestamps for the transcript.
"""
M2 = {
    "summary": "Diarization benchmark kickoff.",
    "topics": ["Benchmark"], "decisions": [],
    "action_items": [{"task": "Add word timestamps", "owner": "Srusti", "deadline": None}],
    "commitments": [], "questions": [{"question": "Which model?", "asked_by": "Speaker 3",
                                      "answered_by": None, "answer": None}],
    "follow_ups": [], "risks": [], "blockers": [], "dependencies": [],
}
T3 = "[00:00 - 40:00] Speaker 1\nLong planning session about the roadmap.\n"


def make_dir(root):
    for mid, t, m in (("20261105_100000", T1, M1), ("20261117_150000", T2, M2),
                      ("20261125_090000", T3, None)):
        (root / f"meeting_{mid}_transcript.txt").write_text(t, encoding="utf-8")
        (root / f"meeting_{mid}.wav").write_bytes(b"RIFF")
        (root / f"meeting_{mid}_16k.wav").write_bytes(b"RIFF")
        if m is not None:
            (root / f"meeting_{mid}_llm_output.json").write_text(json.dumps(m), encoding="utf-8")


class Base:
    use_fts = True

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "wav"
        self.dir.mkdir()
        make_dir(self.dir)
        self.store = ms.MeetingStore(Path(self.tmp.name) / "m.db", use_fts=self.use_fts)
        self.counts = self.store.index_dir(self.dir)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def ids(self, **kw):
        return [r["id"] for r in self.store.search(**kw)]

    def test_index_counts(self):
        self.assertEqual(self.counts, {"indexed": 3, "skipped": 0, "removed": 0})
        self.assertEqual(self.store.fts, self.use_fts)

    def test_keyword_across_transcript_and_memo(self):
        # "budget" is in the transcript and the memo of the first meeting only
        r = self.store.search(query="budget")
        self.assertEqual([x["id"] for x in r], ["20261105_100000"])
        self.assertEqual({h["source"] for h in r[0]["hits"]}, {"transcript", "memo"})
        # a name that appears in two different meetings finds both
        self.assertEqual(sorted(self.ids(query="ravi srusti", any_term=True)),
                         ["20261105_100000", "20261117_150000"])

    def test_all_terms_vs_any_term(self):
        self.assertEqual(self.ids(query="budget GPU"), ["20261105_100000"])
        self.assertEqual(sorted(self.ids(query="roadmap kickoff", any_term=True)),
                         ["20261117_150000", "20261125_090000"])

    def test_phrase_quotes(self):
        self.assertEqual(self.ids(query='"GPU hours"'), ["20261105_100000"])

    def test_snippet_marks_the_match(self):
        r = self.store.search(query="forecast")[0]
        self.assertTrue(any("[forecast]" in h["snippet"].lower() for h in r["hits"]))

    def test_date_filter(self):
        self.assertEqual(self.ids(since="2026-11-10", until="2026-11-20"), ["20261117_150000"])
        self.assertEqual(self.ids(query="budget", since="2026-11-10"), [])

    def test_speaker_filter_limits_hits_to_that_speaker(self):
        r = self.store.search(query="budget", speaker="Speaker 2")
        self.assertEqual([x["id"] for x in r], ["20261105_100000"])
        self.assertTrue(all(h["speaker"] == "Speaker 2" for h in r[0]["hits"]))
        self.assertEqual(self.ids(speaker="speaker 3"), ["20261117_150000"])

    def test_field_and_owner_filters(self):
        self.assertEqual(self.ids(field="action_items", owner="ravi"), ["20261105_100000"])
        self.assertEqual(self.ids(query="timestamps", field="action_items"), ["20261117_150000"])
        self.assertEqual(self.ids(query="timestamps", field="decisions"), [])
        self.assertEqual(self.ids(owner="nobody"), [])

    def test_filters_without_keyword_show_the_matching_items(self):
        r = self.store.search(field="action_items", owner="ravi")[0]
        self.assertEqual(len(r["hits"]), 1)
        self.assertIn("Send revised forecast", r["hits"][0]["snippet"])
        self.assertEqual(r["hits"][0]["owner"], "Ravi")

    def test_duration_and_memo_filters(self):
        self.assertEqual(self.ids(min_minutes=30), ["20261125_090000"])
        self.assertEqual(sorted(self.ids(has_memo=True)), ["20261105_100000", "20261117_150000"])
        self.assertEqual(self.ids(has_memo=False), ["20261125_090000"])

    def test_list_is_newest_first(self):
        self.assertEqual(self.ids(), ["20261125_090000", "20261117_150000", "20261105_100000"])

    def test_metadata(self):
        r = self.store.get("20261105_100000")
        self.assertEqual(r["speakers"], ["Speaker 1", "Speaker 2"])
        self.assertEqual(r["duration_min"], 12.5)
        self.assertEqual(r["memo"]["decisions"], ["Reduce GPU hours next quarter"])
        self.assertTrue(r["files"]["wav"].endswith("meeting_20261105_100000.wav"))
        self.assertIsNone(self.store.get("nope"))

    def test_incremental_reindex_and_removal(self):
        self.assertEqual(self.store.index_dir(self.dir), {"indexed": 0, "skipped": 3, "removed": 0})
        p = self.dir / "meeting_20261125_090000_transcript.txt"
        p.write_text("[00:00 - 01:00] Speaker 1\nNow mentions kubernetes.\n", encoding="utf-8")
        self.assertEqual(self.store.index_dir(self.dir)["indexed"], 1)
        self.assertEqual(self.ids(query="kubernetes"), ["20261125_090000"])
        self.assertEqual(self.ids(query="roadmap"), [])
        for f in self.dir.glob("meeting_20261117_150000*"):
            f.unlink()
        self.assertEqual(self.store.index_dir(self.dir)["removed"], 1)
        self.assertNotIn("20261117_150000", self.ids())

    def test_unreadable_memo_is_tolerated_in_get(self):
        (self.dir / "meeting_20261105_100000_llm_output.json").unlink()
        self.store.index_dir(self.dir)
        self.assertIsNone(self.store.get("20261105_100000")["memo"])

    def test_special_characters_do_not_break_search(self):
        for q in ['"', "a OR", "50%", "it's", "(budget"]:
            self.store.search(query=q)         # must not raise

    def test_bad_memo_json_is_tolerated(self):
        (self.dir / "meeting_20261105_100000_llm_output.json").write_text("{not json", encoding="utf-8")
        self.store.index_dir(self.dir)
        self.assertIn("20261105_100000", self.ids(query="forecast"))
        self.assertFalse(self.store.get("20261105_100000")["has_memo"])


class FtsTests(Base, unittest.TestCase):
    use_fts = True

    def test_stemming(self):
        self.assertIn("20261105_100000", self.ids(query="reviewing"))


class PlainTests(Base, unittest.TestCase):
    use_fts = False


HEADER = "GX9 MEMO - MEETING TRANSCRIPT\n=============================\n\n"
REAL_SPOKEN = (
    HEADER + "Session started: 2026-11-26 06:09:24\n\n"
    "[01:09 - 01:12] Unidentified speaker\n"
    "Good morning, today I am going to explain the weekly project update.\n\n"
    "[01:40 - 01:43] Srusti  (new speaker)\n"
    "The demo voice enrollment workflow stores sample embeddings in a test profile.\n\n"
    "[04:13 - 04:14] Srusti\n\n"
    "Session ended: 2026-11-26 06:13:00\n"
)
REAL_EMPTY = HEADER + "Session started: 2026-11-26 05:30:19\n\n\nSession ended: 2026-11-26 05:33:29\n"
EMPTY_MEMO = {k: ([] if k != "summary" else "") for k in ms.MEMO_FIELDS}


class RealFormatTests(unittest.TestCase):
    """Transcripts exactly as GX9 Memo writes them (title, session lines, empty turns)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for mid, text in (("20261126_060924", REAL_SPOKEN), ("20261126_053019", REAL_EMPTY)):
            (self.dir / f"meeting_{mid}_transcript.txt").write_text(text, encoding="utf-8")
            (self.dir / f"meeting_{mid}_llm_output.json").write_text(json.dumps(EMPTY_MEMO))
        # files that are not meetings must be ignored
        (self.dir / "gx9_q4_test_llm_output.json").write_text("{}")
        (self.dir / "meeting_20261126_101614.wav").write_bytes(b"RIFF")   # wav only, no transcript
        self.store = ms.MeetingStore(self.dir / "m.db")
        self.counts = self.store.index_dir(self.dir)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_only_real_meetings_are_indexed(self):
        self.assertEqual(self.counts["indexed"], 2)

    def test_header_and_session_lines_are_not_searchable(self):
        for word in ("transcript", "session", "started", "====="):
            self.assertEqual(self.store.search(query=word), [], word)

    def test_empty_session_has_no_turns_but_is_listed(self):
        m = self.store.get("20261126_053019")
        self.assertEqual(m["speakers"], [])
        self.assertEqual(m["duration_min"], 3.2)          # from Session started/ended
        self.assertFalse(m["has_memo"])                   # all-empty memo is not a memo
        self.assertIn("20261126_053019", [r["id"] for r in self.store.search()])
        self.assertNotIn("20261126_053019", [r["id"] for r in self.store.search(has_memo=True)])

    def test_spoken_session(self):
        m = self.store.get("20261126_060924")
        self.assertEqual(m["speakers"], ["Srusti", "Unidentified speaker"])   # empty turn dropped
        self.assertEqual(m["duration_min"], 3.6)                              # 06:09:24 -> 06:13:00
        hit = self.store.search(query="voice enrollment")[0]
        self.assertEqual(hit["hits"][0]["speaker"], "Srusti")
        self.assertEqual(hit["hits"][0]["start_s"], 100)
        self.assertEqual([r["id"] for r in self.store.search(speaker="Unidentified speaker")],
                         ["20261126_060924"])


class CliTests(unittest.TestCase):
    def test_cli_search_json(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "wav"
            d.mkdir()
            make_dir(d)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = ms.main(["--dir", str(d), "--db", str(Path(tmp) / "x.db"),
                              "search", "budget", "--speaker", "Speaker 2", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual([r["id"] for r in data], ["20261105_100000"])

    def test_cli_text_output_and_show(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "wav"
            d.mkdir()
            make_dir(d)
            base = ["--dir", str(d), "--db", str(Path(tmp) / "x.db")]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ms.main(base + ["search", "forecast"])
                ms.main(base + ["show", "20261105_100000"])
            out = buf.getvalue()
            self.assertIn("[20261105_100000]", out)
            self.assertIn("Speaker 1, Speaker 2", out)
            self.assertIn('"decisions"', out)


if __name__ == "__main__":
    unittest.main()
