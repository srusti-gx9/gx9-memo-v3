#!/usr/bin/env python3
"""GX9 Memo - meeting search and filtering (MIN-088).

Search across all saved meetings by keyword and filter by date, speaker,
memo field, action-item owner and duration.  Standard library only.

It reads the files GX9 Memo already writes under meeting_bot/audio_files/wav/:
    meeting_<YYYYMMDD_HHMMSS>_transcript.txt     [MM:SS - MM:SS] Speaker N
    meeting_<YYYYMMDD_HHMMSS>_llm_output.json    the ten-field memo
    meeting_<YYYYMMDD_HHMMSS>.wav                (only its path is stored)
and keeps a small SQLite index (full-text search, FTS5) next to them.  The
index is rebuilt incrementally: only new or changed meetings are re-read.

Usage (from the project root):
    python3 llm/meeting_search.py index
    python3 llm/meeting_search.py search "budget review"
    python3 llm/meeting_search.py search budget --speaker "Speaker 2" --since 2026-11-01
    python3 llm/meeting_search.py search --field action_items --owner Ravi
    python3 llm/meeting_search.py list --min-minutes 20 --json
    python3 llm/meeting_search.py show 20261117_101500

From Python / an API layer:
    from meeting_search import MeetingStore
    store = MeetingStore(); store.index_dir()
    results = store.search("budget", speaker="Speaker 2", since="2026-11-01")
"""
import argparse
import json
import re
import shlex
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "meeting_bot" / "audio_files" / "wav"
DEFAULT_DB = ROOT / "meeting_bot" / "audio_files" / "meetings.db"

MEMO_FIELDS = ["summary", "topics", "decisions", "action_items", "commitments",
               "questions", "follow_ups", "risks", "blockers", "dependencies"]
TURN_RE = re.compile(
    r"\[(\d+):(\d+) - (\d+):(\d+)\] ([^\n]+?)(?:  \(new speaker\))?(?:\n(.*))?$", re.S)
ID_RE = re.compile(r"meeting_(\d{8}_\d{6})")
SESSION_RE = re.compile(
    r"^Session (started|ended):\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*$", re.M)
HEADER_RE = re.compile(r"^(?:GX9 MEMO - MEETING TRANSCRIPT|=+)\s*$", re.M)

_FTS_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5("
    "meeting_id UNINDEXED, source UNINDEXED, field UNINDEXED, speaker UNINDEXED, "
    "owner UNINDEXED, start_s UNINDEXED, text, tokenize='porter unicode61')")
_PLAIN_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS docs(meeting_id TEXT, source TEXT, field TEXT, "
    "speaker TEXT, owner TEXT, start_s INTEGER, text TEXT)")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings(
    id TEXT PRIMARY KEY, date TEXT, started_at TEXT, duration_s INTEGER,
    speakers TEXT, n_turns INTEGER, has_memo INTEGER, summary TEXT,
    transcript_path TEXT, memo_path TEXT, wav_path TEXT, sig TEXT);
CREATE INDEX IF NOT EXISTS meetings_date ON meetings(date);
"""


# ---------------------------------------------------------------- parsing
def parse_session(text):
    """Return (started, ended) datetimes from the 'Session started/ended' lines (or None)."""
    found = {}
    for kind, stamp in SESSION_RE.findall(text):
        found[kind] = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    return found.get("started"), found.get("ended")


def parse_transcript(text):
    """Return [{start, end, speaker, text}] from a GX9 Memo transcript.

    The title, the '=====' line and the 'Session started/ended' lines are not speech
    and are dropped; a session with no speech yields no turns.
    """
    body = HEADER_RE.sub("", SESSION_RE.sub("", text))
    turns = []
    for block in re.split(r"\n\s*\n", body):
        m = TURN_RE.match(block.strip())
        if not m:
            continue
        spoken = " ".join((m[6] or "").split())
        if not spoken:                       # a turn header with no words: nothing to search
            continue
        turns.append({
            "start": int(m[1]) * 60 + int(m[2]),
            "end": int(m[3]) * 60 + int(m[4]),
            "speaker": m[5].strip(),
            "text": spoken,
        })
    if not turns and body.strip() and not SESSION_RE.search(text):
        # not a GX9 Memo transcript at all: keep the raw text searchable
        turns.append({"start": 0, "end": 0, "speaker": "", "text": " ".join(body.split())})
    return turns


def _item_text(item):
    if isinstance(item, dict):
        return " | ".join(f"{k}: {v}" for k, v in item.items() if v not in (None, "", []))
    return str(item)


def flatten_memo(memo):
    """Return [(field, text, owner)] for every memo item."""
    out = []
    if not isinstance(memo, dict):
        return out
    for field in MEMO_FIELDS:
        value = memo.get(field)
        if value in (None, "", []):
            continue
        items = value if isinstance(value, list) else [value]
        for item in items:
            text = _item_text(item).strip()
            if not text:
                continue
            owner = item.get("owner") if isinstance(item, dict) else None
            out.append((field, text, str(owner) if owner else None))
    return out


def _find_meetings(directory):
    """Group files by session id -> {id: {transcript, memo, wav}}."""
    found = {}
    for path in Path(directory).rglob("meeting_*"):
        m = ID_RE.search(path.name)
        if not m or not path.is_file():
            continue
        entry = found.setdefault(m[1], {})
        name = path.name
        if name.endswith("_transcript.txt"):
            entry["transcript"] = path
        elif name.endswith("_llm_output.json"):
            entry["memo"] = path
        elif name.endswith(".wav"):
            # prefer the plain recording over derived copies such as *_16k.wav
            if "wav" not in entry or len(name) < len(entry["wav"].name):
                entry["wav"] = path
    return {k: v for k, v in found.items() if "transcript" in v or "memo" in v}


def _sig(files):
    parts = []
    for key in ("transcript", "memo"):
        p = files.get(key)
        if p:
            st = p.stat()
            parts.append(f"{key}:{st.st_mtime_ns}:{st.st_size}")
    return "|".join(parts)


# ------------------------------------------------------------------ store
class MeetingStore:
    def __init__(self, db_path=DEFAULT_DB, use_fts=None):
        db_path = Path(db_path)
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        existing = self.db.execute(
            "SELECT sql FROM sqlite_master WHERE name='docs'").fetchone()
        if existing:
            self.fts = "fts5" in existing["sql"].lower()
        else:
            self.fts = self._fts5_available() if use_fts is None else bool(use_fts)
            self.db.execute(_FTS_SCHEMA if self.fts else _PLAIN_SCHEMA)
            if not self.fts:
                self.db.execute("CREATE INDEX IF NOT EXISTS docs_meeting ON docs(meeting_id)")
        self.db.commit()

    @staticmethod
    def _fts5_available():
        c = sqlite3.connect(":memory:")
        try:
            c.execute("CREATE VIRTUAL TABLE t USING fts5(a)")
            return True
        except sqlite3.Error:
            return False
        finally:
            c.close()

    def close(self):
        self.db.close()

    # ---------------------------------------------------------- indexing
    def index_dir(self, directory=DEFAULT_DIR):
        """Index new/changed meetings, drop vanished ones. Returns counts."""
        meetings = _find_meetings(directory)
        counts = {"indexed": 0, "skipped": 0, "removed": 0}
        known = {r["id"]: r["sig"] for r in self.db.execute("SELECT id, sig FROM meetings")}
        for mid, files in sorted(meetings.items()):
            sig = _sig(files)
            if known.get(mid) == sig:
                counts["skipped"] += 1
                continue
            self._index_one(mid, files, sig)
            counts["indexed"] += 1
        for mid in set(known) - set(meetings):
            self._delete(mid)
            counts["removed"] += 1
        self.db.commit()
        return counts

    def _delete(self, mid):
        self.db.execute("DELETE FROM docs WHERE meeting_id=?", (mid,))
        self.db.execute("DELETE FROM meetings WHERE id=?", (mid,))

    def _index_one(self, mid, files, sig):
        self._delete(mid)
        turns, memo, items = [], None, []
        s_start = s_end = None
        if "transcript" in files:
            raw = files["transcript"].read_text(encoding="utf-8", errors="replace")
            turns = parse_transcript(raw)
            s_start, s_end = parse_session(raw)
        if "memo" in files:
            try:
                memo = json.loads(files["memo"].read_text(encoding="utf-8"))
            except (OSError, ValueError):
                memo = None
            items = flatten_memo(memo)
        speakers = sorted({t["speaker"] for t in turns if t["speaker"]})
        duration = max((t["end"] for t in turns), default=0)
        if s_start and s_end and s_end > s_start:       # the real recording length
            duration = max(duration, int((s_end - s_start).total_seconds()))
        started = datetime.strptime(mid, "%Y%m%d_%H%M%S")
        summary = memo.get("summary") if isinstance(memo, dict) and isinstance(memo.get("summary"), str) else ""
        self.db.execute(
            "INSERT INTO meetings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (mid, started.date().isoformat(), started.isoformat(timespec="seconds"), duration,
             json.dumps(speakers), len(turns), 1 if items else 0, summary,
             str(files.get("transcript", "")), str(files.get("memo", "")),
             str(files.get("wav", "")), sig))
        rows = [(mid, "transcript", None, t["speaker"], None, t["start"], t["text"]) for t in turns]
        rows += [(mid, "memo", f, None, o, None, txt) for f, txt, o in items]
        self.db.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?,?)", rows)

    # ----------------------------------------------------------- queries
    @staticmethod
    def _terms(query):
        try:
            tokens = shlex.split(query or "")
        except ValueError:
            tokens = (query or "").split()
        return [t.strip() for t in tokens if t.strip()]

    def search(self, query="", speaker=None, since=None, until=None, field=None,
               owner=None, has_memo=None, min_minutes=None, max_minutes=None,
               any_term=False, limit=20, per_meeting=3):
        """Return meetings (newest first, best match first when searching)."""
        terms = self._terms(query)
        mcond, mpar = [], []
        if since:
            mcond.append("date >= ?"); mpar.append(since)
        if until:
            mcond.append("date <= ?"); mpar.append(until)
        if has_memo is not None:
            mcond.append("has_memo = ?"); mpar.append(1 if has_memo else 0)
        if min_minutes is not None:
            mcond.append("duration_s >= ?"); mpar.append(int(min_minutes * 60))
        if max_minutes is not None:
            mcond.append("duration_s <= ?"); mpar.append(int(max_minutes * 60))

        # hit-level filters: they restrict which transcript turns / memo items count
        dcond, dpar = [], []
        if speaker:
            dcond.append("source = 'transcript' AND speaker = ? COLLATE NOCASE"); dpar.append(speaker)
        if field:
            dcond.append("source = 'memo' AND field = ?"); dpar.append(field)
        if owner:
            dcond.append("source = 'memo' AND owner LIKE ? ESCAPE '\\'"); dpar.append(f"%{_like(owner)}%")

        meeting_sql = "SELECT * FROM meetings" + (" WHERE " + " AND ".join(mcond) if mcond else "")
        meetings = {r["id"]: r for r in self.db.execute(meeting_sql, mpar)}
        if not meetings:
            return []

        hits_by_meeting = {}
        if terms:
            for row in self._text_hits(terms, any_term, dcond, dpar):
                if row["meeting_id"] in meetings:
                    hits_by_meeting.setdefault(row["meeting_id"], []).append(row)
            ids = sorted(hits_by_meeting,
                         key=lambda m: (min(h["score"] for h in hits_by_meeting[m]),
                                        _neg(meetings[m]["started_at"])))
        else:
            if dcond:
                sql = ("SELECT meeting_id, source, field, speaker, owner, start_s, text "
                       "FROM docs WHERE " + " AND ".join(dcond) + " ORDER BY rowid")
                for r in self.db.execute(sql, dpar):
                    if r["meeting_id"] in meetings:
                        d = dict(r)
                        text = d.pop("text")
                        d["snippet"] = text if len(text) <= 160 else text[:157] + "..."
                        d["score"] = 0.0
                        hits_by_meeting.setdefault(d["meeting_id"], []).append(d)
                ok = set(hits_by_meeting)
            else:
                ok = set(meetings)
            ids = sorted((m for m in ok if m in meetings),
                         key=lambda m: meetings[m]["started_at"], reverse=True)
        return [self._result(meetings[m], hits_by_meeting.get(m, [])[:per_meeting])
                for m in ids[:limit]]

    def _text_hits(self, terms, any_term, dcond, dpar):
        if self.fts:
            quoted = ['"' + t.replace('"', '""') + '"' for t in terms]
            match = (" OR " if any_term else " AND ").join(quoted)
            where = ["docs MATCH ?"] + dcond
            sql = ("SELECT meeting_id, source, field, speaker, owner, start_s, "
                   "snippet(docs, 6, '[', ']', ' ... ', 14) AS snippet, bm25(docs) AS score "
                   "FROM docs WHERE " + " AND ".join(where) + " ORDER BY bm25(docs)")
            try:
                return [dict(r) for r in self.db.execute(sql, [match] + dpar)]
            except sqlite3.OperationalError:
                return []
        like = [f"text LIKE ? ESCAPE '\\'" for _ in terms]
        joiner = " OR " if any_term else " AND "
        where = ["(" + joiner.join(like) + ")"] + dcond
        sql = ("SELECT meeting_id, source, field, speaker, owner, start_s, text "
               "FROM docs WHERE " + " AND ".join(where))
        params = [f"%{_like(t)}%" for t in terms] + dpar
        out = []
        for r in self.db.execute(sql, params):
            d = dict(r)
            d["snippet"] = _snippet(d.pop("text"), terms)
            d["score"] = 0.0
            out.append(d)
        return out

    def _result(self, m, hits):
        return {
            "id": m["id"],
            "date": m["date"],
            "started_at": m["started_at"],
            "duration_min": round(m["duration_s"] / 60, 1),
            "speakers": json.loads(m["speakers"] or "[]"),
            "has_memo": bool(m["has_memo"]),
            "summary": m["summary"],
            "files": {"transcript": m["transcript_path"], "memo": m["memo_path"], "wav": m["wav_path"]},
            "hits": [{"source": h["source"], "field": h["field"], "speaker": h["speaker"],
                      "owner": h["owner"], "start_s": h["start_s"], "snippet": h["snippet"]}
                     for h in hits],
        }

    def get(self, mid):
        """Full details of one meeting, including its memo."""
        m = self.db.execute("SELECT * FROM meetings WHERE id=?", (mid,)).fetchone()
        if not m:
            return None
        res = self._result(m, [])
        memo_path = m["memo_path"]
        res["memo"] = None
        if memo_path:
            try:
                res["memo"] = json.loads(Path(memo_path).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return res


# ---------------------------------------------------------------- helpers
def _like(s):
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _neg(iso):
    """Sort key that puts newer timestamps first inside an ascending sort."""
    return -int(re.sub(r"\D", "", iso) or 0)


def _snippet(text, terms, width=70):
    low = text.lower()
    pos = min((low.find(t.lower()) for t in terms if t.lower() in low), default=0)
    start = max(0, pos - width // 2)
    piece = text[start:start + width * 2]
    for t in terms:
        piece = re.sub(re.escape(t), lambda m: f"[{m.group(0)}]", piece, flags=re.I)
    return ("... " if start else "") + piece + (" ..." if start + width * 2 < len(text) else "")


def _mmss(s):
    return f"{int(s) // 60:02d}:{int(s) % 60:02d}"


def format_results(results):
    if not results:
        return "No meetings found."
    lines = []
    for r in results:
        who = ", ".join(r["speakers"]) or "-"
        time_ = r["started_at"][11:16]
        lines.append(f"{r['date']} {time_}  {r['duration_min']:>5} min  {who}  [{r['id']}]")
        if r["summary"]:
            s = r["summary"]
            lines.append("    " + (s if len(s) <= 140 else s[:137] + "..."))
        for h in r["hits"]:
            if h["source"] == "transcript":
                lines.append(f"    > [{_mmss(h['start_s'])}] {h['speaker']}: {h['snippet']}")
            else:
                who_ = f" ({h['owner']})" if h["owner"] else ""
                lines.append(f"    > {h['field']}{who_}: {h['snippet']}")
    return "\n".join(lines)


# -------------------------------------------------------------------- CLI
def _add_filters(p):
    p.add_argument("--speaker", help="only turns spoken by this speaker label")
    p.add_argument("--since", help="meetings on/after YYYY-MM-DD")
    p.add_argument("--until", help="meetings on/before YYYY-MM-DD")
    p.add_argument("--field", choices=MEMO_FIELDS, help="only this memo field")
    p.add_argument("--owner", help="action items/commitments owned by this name")
    p.add_argument("--has-memo", action="store_true", help="only meetings that have a memo")
    p.add_argument("--min-minutes", type=float)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--any", action="store_true", dest="any_term", help="match any word, not all")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--json", action="store_true", help="print JSON (for an API/frontend)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="GX9 Memo meeting search and filtering")
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="folder with meeting files")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="SQLite index file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="(re)build the index from the meeting files")
    sp = sub.add_parser("search", help="keyword search with optional filters")
    sp.add_argument("query", nargs="*")
    _add_filters(sp)
    lp = sub.add_parser("list", help="list meetings, filtered")
    _add_filters(lp)
    shp = sub.add_parser("show", help="show one meeting and its memo")
    shp.add_argument("id")
    args = ap.parse_args(argv)

    store = MeetingStore(args.db)
    try:
        return _run(store, args)
    finally:
        store.close()


def _run(store, args):
    counts = store.index_dir(args.dir)          # cheap: only changed meetings are re-read
    if args.cmd == "index":
        print(f"Indexed {counts['indexed']}, unchanged {counts['skipped']}, removed {counts['removed']}"
              f" ({'FTS5' if store.fts else 'plain'} index: {args.db})")
        return 0
    if args.cmd == "show":
        res = store.get(args.id)
        if not res:
            print(f"No meeting with id {args.id}", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    query = " ".join(args.query) if args.cmd == "search" else ""
    results = store.search(
        query, speaker=args.speaker, since=args.since, until=args.until, field=args.field,
        owner=args.owner, has_memo=True if args.has_memo else None,
        min_minutes=args.min_minutes, max_minutes=args.max_minutes,
        any_term=args.any_term, limit=args.limit)
    print(json.dumps(results, indent=2, ensure_ascii=False) if args.json else format_results(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
