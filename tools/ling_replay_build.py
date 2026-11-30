#!/usr/bin/env python3
"""tools/ling_replay_build.py - a replay set (tools/ling_replay.py) from a finished agent run (part Z).

Without a new run: a job's state.db (copy) holds the conversation - the system prompt, every message with
its tool calls and reasoning, and after each compaction the rebuilt history as new rows.  From it this tool
rebuilds the main conversation's model requests in order, and takes the live figures (prompt_tokens, cached,
completion_tokens, finish, duration) from what the run left beside it:

    --receipts DIR    the job's model receipts (control/model_receipts/*.json: the streamed answer with its usage);
                      joined exactly, by the answer's tool-call ids (or its text)
    --adapter FILE    the adapter's adapter-*.jsonl (usage per chat request); joined by message count and time
    (neither)         completion tokens estimated from the stored answer (characters / 3.5), marked "estimated"

    python3 tools/ling_replay_build.py --db /path/to/E02/state.db \\
        --adapter adapter-maya.jsonl --tools tools.json --out /tmp/rep-e02
    python3 tools/ling_replay_build.py --db /path/to/jobs/E05/state.db \\
        --receipts /path/to/model_receipts --out /tmp/rep-flash-e05
    python3 tools/ling_replay_build.py --db DIR ...      every */state.db and jobs/*/state.db below DIR, in start order

Output: the MAYA_REQ_DUMP format (NNNNNN-<ts>.json bodies + index.jsonl; directory 0700, files 0600) and a
manifest.json with what could not be rebuilt.  Rebuilt are the main turns only.  Not rebuildable from a state.db:
  - the vision calls a tool makes itself (bild_pruefen: one message with a picture; the picture is not stored),
  - the compaction's summary call (its prompt is the harness's), and a notes turn that left no row.
With --receipts their number, tokens and time are counted in the manifest ("not_rebuilt"), so the replay's share
of the run is known.  For those, record a run with MAYA_REQ_DUMP instead.

The tool definitions are not in a state.db.  --tools FILE gives them (a JSON list, an object with "tools", or a
MAYA_REQ_DUMP directory: the newest recorded request's).  Without it, stubs with the used tools' names stand in -
the prompt is then shorter than live by the schemas' size: check with `ling_replay.py --check-tokens`.

stdlib only; the database is opened read-only (immutable, or a private copy when it has a WAL to apply).  Only
synthetic or scrubbed data belongs in a replay set.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

CHARS_PER_TOKEN = 3.5


# ---------------------------------------------------------------------------------------------- the database
def open_db(path: Path, tmp: Path) -> sqlite3.Connection:
    """Read-only, and never touching the original's -shm/-wal: immutable when there is no WAL to apply, else a
    private copy (db + wal) opened from tmp."""
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size > 0:
        d = Path(tempfile.mkdtemp(dir=tmp))
        shutil.copy2(path, d / path.name)
        shutil.copy2(wal, d / wal.name)
        con = sqlite3.connect(f"file:{d / path.name}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _cols(con, table) -> set:
    return {r[1] for r in con.execute(f"pragma table_info({table})")}


def sessions_of(con) -> list[dict]:
    rows = [dict(r) for r in con.execute("select * from sessions order by started_at")]
    prompts = {}
    if "system_prompts" in {r[0] for r in con.execute("select name from sqlite_master where type='table'")}:
        prompts = {r["hash"]: r["prompt"] for r in con.execute("select hash, prompt from system_prompts")}
    for s in rows:
        s["_system"] = s.get("system_prompt") or prompts.get(s.get("system_prompt_hash") or "")
        try:
            s["_config"] = json.loads(s.get("model_config") or "{}") or {}
        except ValueError:
            s["_config"] = {}
    return rows


def messages_of(con, session_id: str) -> list[dict]:
    cols = _cols(con, "messages")
    want = [c for c in ("id", "role", "content", "tool_call_id", "tool_calls", "tool_name", "timestamp",
                        "finish_reason", "reasoning", "reasoning_content", "api_content", "message_uid")
            if c in cols]
    return [dict(r) for r in con.execute(f"select {', '.join(want)} from messages where session_id=? order by id",
                                         (session_id,))]


# ------------------------------------------------------------------------------------------- the messages
def _calls(raw) -> list[dict]:
    try:
        calls = json.loads(raw) if isinstance(raw, str) else (raw or [])
    except ValueError:
        return []
    out = []
    for c in calls if isinstance(calls, list) else []:
        if not isinstance(c, dict):
            continue
        fn = c.get("function") or {}
        args = fn.get("arguments", "")
        out.append({"id": c.get("id") or c.get("call_id"), "type": "function",
                    "function": {"name": fn.get("name") or c.get("name") or "",
                                 "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    return out


def _content(row):
    api = row.get("api_content")
    if isinstance(api, str) and api:
        try:
            v = json.loads(api)
            if isinstance(v, (list, str)):
                return v
        except ValueError:
            return api
    return row.get("content") or ""


def to_message(row: dict, reasoning: bool = True) -> dict:
    role = row["role"]
    if role == "assistant":
        m = {"role": "assistant", "content": _content(row)}
        r = row.get("reasoning_content") or row.get("reasoning")
        if reasoning and r:
            m["reasoning_content"] = r
        calls = _calls(row.get("tool_calls"))
        if calls:
            m["tool_calls"] = calls
        return m
    if role == "tool":
        m = {"role": "tool", "tool_call_id": row.get("tool_call_id") or "", "content": _content(row)}
        if row.get("tool_name"):
            m["name"] = row["tool_name"]
        return m
    return {"role": role, "content": _content(row)}


def merge_runs(messages: list[dict]) -> list[dict]:
    """Two assistant messages in a row - a compaction's summary followed by the carried-over turn - go out as one
    (the live requests have one message fewer there; the adapter's counts show it).  The text is joined with a
    blank line, reasoning and tool calls are the second's.  An approximation: the harness's exact join is not in
    the database."""
    out: list[dict] = []
    for m in messages:
        prev = out[-1] if out else None
        if (prev is not None and prev.get("role") == "assistant" and m.get("role") == "assistant"
                and not prev.get("tool_calls") and isinstance(prev.get("content"), str)
                and isinstance(m.get("content"), str)):
            merged = dict(m)
            merged["content"] = "\n\n".join(x for x in (prev["content"], m["content"]) if x)
            out[-1] = merged
            continue
        out.append(m)
    return out


def rebuild(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(calls, other): the main conversation's model calls, each {row, history (rows before it), epoch}, and the
    assistant rows that were no main call (a compaction's summary written into the rebuilt history).

    After a compaction the harness writes the new history as new rows; rows it carries over keep their
    message_uid (a copy), so: a copied user row that is the epoch's first row starts a new epoch, and an assistant
    row with a new uid whose predecessor is new too is a model call of the main conversation (its request was
    the epoch's rows before it).  A new assistant row right after copied rows is the summary."""
    seen: set = set()
    epoch, hist, calls, other = 0, [], [], []
    fresh_prev = True
    for r in rows:
        uid = r.get("message_uid") or f"row{r['id']}"
        copy = uid in seen
        if r["role"] == "user" and copy and hist and (hist[0].get("message_uid") or f"row{hist[0]['id']}") == uid:
            epoch, hist, fresh_prev = epoch + 1, [], False
        if r["role"] == "assistant" and not copy:
            if fresh_prev or not hist:
                calls.append({"row": r, "history": list(hist), "epoch": epoch})
            else:
                other.append({"row": r, "epoch": epoch, "kind": "summary"})
        hist.append(r)
        seen.add(uid)
        fresh_prev = not copy
    return calls, other


# ---------------------------------------------------------------------------------------------- receipts
def parse_sse(body: str) -> dict:
    """A streamed answer: its tool-call ids, text, usage, timings, finish and created time."""
    out = {"ids": [], "content": "", "usage": {}, "timings": {}, "finish": None, "created": None}
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            item = json.loads(data)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        out["created"] = out["created"] or item.get("created")
        if isinstance(item.get("usage"), dict):
            out["usage"] = item["usage"]
        if isinstance(item.get("timings"), dict):
            out["timings"] = item["timings"]
        for ch in item.get("choices") or []:
            if ch.get("finish_reason"):
                out["finish"] = ch["finish_reason"]
            d = ch.get("delta") or ch.get("message") or {}
            out["content"] += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                if tc.get("id"):
                    out["ids"].append(tc["id"])
    return out


def load_receipts(root: Path, job_id: str) -> list[dict]:
    out = []
    for p in sorted(root.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or d.get("job_id") != job_id or d.get("status") != 200:
            continue
        body = d.get("body") or ""
        try:
            text = base64.b64decode(body).decode("utf-8", "replace")
        except (ValueError, TypeError):
            text = body if isinstance(body, str) else ""
        r = parse_sse(text)
        r.update(file=p.name, duration=d.get("duration_seconds"), attempt=d.get("attempt"))
        out.append(r)
    return out


def join_receipts(calls: list[dict], receipts: list[dict]) -> list[dict]:
    """Each call's receipt (by its first tool-call id, else by its text); the receipts left over."""
    by_id = {}
    for r in receipts:
        for i in r["ids"]:
            by_id.setdefault(i, r)
    used = set()
    for c in calls:
        calls_ = _calls(c["row"].get("tool_calls"))
        rec = next((by_id[x["id"]] for x in calls_ if x["id"] in by_id), None)
        if rec is None:
            text = (c["row"].get("content") or "").strip()
            if text:
                rec = next((r for r in receipts if id(r) not in used and r["content"].strip()[:400] == text[:400]),
                           None)
        if rec is not None and id(rec) not in used:
            used.add(id(rec))
            c["live"] = _live_from_usage(rec["usage"], rec["finish"], rec.get("duration"), "receipt:" + rec["file"])
            c["live"]["prompt_ms"] = rec["timings"].get("prompt_ms")
            c["live"]["predicted_ms"] = rec["timings"].get("predicted_ms")
    return [r for r in receipts if id(r) not in used]


# ---------------------------------------------------------------------------------------------- adapter
def load_adapter(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("kind") == "chat" and isinstance(d.get("ts"), (int, float)):
            out.append(d)
    out.sort(key=lambda d: d["ts"])
    return out


def join_adapter(calls: list[dict], adapter: list[dict], window: float = 30.0) -> None:
    """A call's adapter line: same message count (system + history), ended at most `window` s before the row was
    stored (the row is written when the answer is in), the nearest unused one."""
    used = set()
    for c in calls:
        if c.get("live"):
            continue
        n = c["n_messages"]
        t = float(c["row"].get("timestamp") or 0)
        best = None
        for k, d in enumerate(adapter):
            if k in used or d.get("messages") != n:
                continue
            dt = t - d["ts"]
            if -2.0 <= dt <= window and (best is None or abs(dt) < abs(t - adapter[best]["ts"])):
                best = k
        if best is not None:
            used.add(best)
            d = adapter[best]
            c["live"] = _live_from_usage(d.get("usage") or {}, (d.get("finish_reasons") or [None])[0],
                                         d.get("duration_s"), "adapter")


def _live_from_usage(usage: dict, finish, duration, source: str) -> dict:
    return {"prompt_tokens": usage.get("prompt_tokens"),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "finish": finish,
            "duration_s": duration, "join": source}


def estimate(row: dict) -> dict:
    text = (row.get("reasoning_content") or row.get("reasoning") or "") + (row.get("content") or "")
    text += "".join(c["function"]["name"] + c["function"]["arguments"] for c in _calls(row.get("tool_calls")))
    return {"prompt_tokens": None, "cached": None, "completion_tokens": max(1, round(len(text) / CHARS_PER_TOKEN)),
            "finish": row.get("finish_reason") or ("tool_calls" if row.get("tool_calls") else "stop"),
            "duration_s": None, "join": "estimated"}


# ------------------------------------------------------------------------------------------------- tools
def load_tools(spec: str | None) -> list | None:
    if not spec:
        return None
    p = Path(spec).expanduser()
    if p.is_dir():                                   # a MAYA_REQ_DUMP directory: its newest request with tools
        for f in sorted(p.glob("*.json"), reverse=True):
            try:
                b = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(b, dict) and isinstance(b.get("tools"), list) and b["tools"]:
                return b["tools"]
        raise SystemExit(f"--tools {p}: no recorded request with tools there")
    v = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(v, dict):
        v = v.get("tools")
    if not isinstance(v, list):
        raise SystemExit(f"--tools {p}: want a JSON list of tools or an object with a 'tools' list")
    return v


def stub_tools(rows: list[dict]) -> list:
    names = []
    for r in rows:
        for c in _calls(r.get("tool_calls")):
            n = c["function"]["name"]
            if n and n not in names:
                names.append(n)
        if r.get("tool_name") and r["tool_name"] not in names:
            names.append(r["tool_name"])
    return [{"type": "function", "function": {"name": n, "description": "",
                                              "parameters": {"type": "object", "properties": {}}}} for n in names]


# -------------------------------------------------------------------------------------------------- build
def find_dbs(paths: list[str]) -> list[Path]:
    out = []
    for s in paths:
        p = Path(s).expanduser()
        if p.is_dir():
            found = sorted(set(p.glob("*/state.db")) | set(p.glob("jobs/*/state.db")) | set(p.glob("state.db")))
            out.extend(found)
        elif p.exists():
            out.append(p)
        else:
            raise SystemExit(f"--db {p}: not found")
    return out


class Writer:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(root, 0o700)
        if any(root.glob("*.json")) or (root / "index.jsonl").exists():
            raise SystemExit(f"--out {root}: not empty (a replay set is written into a new directory)")
        self.seq = 0

    def _open(self, name, mode="w"):
        flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC)
        return open(os.open(self.root / name, flags, 0o600), mode, encoding="utf-8")

    def add(self, body: dict, ts: float, meta: dict) -> str:
        self.seq += 1
        name = f"{self.seq:06d}-{ts:.3f}.json"
        with self._open(name) as fh:
            json.dump(body, fh, ensure_ascii=False)
        with self._open("index.jsonl", "a") as fh:
            fh.write(json.dumps({"ts": round(ts, 3), "file": name, **meta}, ensure_ascii=False) + "\n")
        return name

    def manifest(self, m: dict) -> None:
        with self._open("manifest.json") as fh:
            json.dump(m, fh, ensure_ascii=False, indent=1)


def build(args) -> dict:
    dbs = find_dbs(args.db)
    tools = load_tools(args.tools)
    adapter = load_adapter(Path(args.adapter).expanduser()) if args.adapter else None
    receipts_dir = Path(args.receipts).expanduser() if args.receipts else None
    out = Writer(Path(args.out).expanduser())
    manifest = {"sources": [], "requests": 0, "joins": {}, "tools": "given" if tools else "stub",
                "not_rebuilt": {"summary_rows": 0, "receipts": 0, "receipt_completion_tokens": 0,
                                "receipt_seconds": 0.0}}
    with tempfile.TemporaryDirectory(prefix="ling-replay-build-") as tmp:
        for db in dbs:
            con = open_db(db, Path(tmp))
            try:
                for s in sessions_of(con):
                    if args.session and s["id"] != args.session:
                        continue
                    rows = messages_of(con, s["id"])
                    calls, other = rebuild(rows)
                    system = s["_system"]
                    effort = ((s["_config"].get("reasoning_config") or {}).get("effort")
                              or s["_config"].get("reasoning_effort"))
                    for c in calls:
                        c["messages"] = ([{"role": "system", "content": system}] if system else []) + \
                                        merge_runs([to_message(r, not args.no_reasoning) for r in c["history"]])
                        c["n_messages"] = len(c["messages"])
                    left = []
                    if receipts_dir is not None:
                        job = s["id"].split("-", 1)[1] if "-" in s["id"] else s["id"]
                        left = join_receipts(calls, load_receipts(receipts_dir, job))
                    if adapter is not None:
                        join_adapter(calls, adapter)
                    stub = None if tools else stub_tools(rows)
                    for k, c in enumerate(calls):
                        if args.limit and manifest["requests"] >= args.limit:
                            break
                        live = c.get("live") or estimate(c["row"])
                        body = {"model": args.model or s.get("model") or "", "messages": c["messages"],
                                "stream": True}
                        if tools or stub:
                            body["tools"] = tools or stub
                        if effort:
                            body["reasoning_effort"] = effort
                        ct = live.get("completion_tokens") or estimate(c["row"])["completion_tokens"]
                        body["max_tokens"] = ct
                        dur = live.get("duration_s")
                        ts = float(c["row"].get("timestamp") or 0) - float(dur or 0)
                        meta = {"prompt_tokens": live.get("prompt_tokens"), "cached": live.get("cached"),
                                "completion_tokens": ct, "finish": live.get("finish"), "duration_s": dur,
                                "prompt_ms": live.get("prompt_ms"), "predicted_ms": live.get("predicted_ms"),
                                "join": live.get("join"), "source": f"{db.parent.name}/{db.name}:{s['id']}#{c['row']['id']}",
                                "epoch": c["epoch"]}
                        if meta["cached"] is None and k == 0:
                            meta["cached"] = 0               # (a job's first turn: nothing of it was cached)
                        out.add(body, ts, meta)
                        manifest["requests"] += 1
                        kind = str(meta["join"]).split(":", 1)[0]
                        manifest["joins"][kind] = manifest["joins"].get(kind, 0) + 1
                    nr = manifest["not_rebuilt"]
                    nr["summary_rows"] += len(other)
                    nr["receipts"] += len(left)
                    nr["receipt_completion_tokens"] += sum((r["usage"].get("completion_tokens") or 0) for r in left)
                    nr["receipt_seconds"] = round(nr["receipt_seconds"] + sum(float(r.get("duration") or 0)
                                                                              for r in left), 1)
                    manifest["sources"].append({"db": str(db), "session": s["id"], "calls": len(calls),
                                                "epochs": 1 + max([c["epoch"] for c in calls] or [0]),
                                                "summary_rows": len(other), "receipts_left": len(left)})
            finally:
                con.close()
    out.manifest(manifest)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build a ling_replay.py set from a state.db copies "
                                             "(+ model receipts or the adapter's JSONL).")
    ap.add_argument("--db", action="append", required=True,
                    help="a state.db, or a directory holding */state.db or jobs/*/state.db (repeatable)")
    ap.add_argument("--receipts", help="the job's model_receipts directory (exact join of the live usage)")
    ap.add_argument("--adapter", help="the adapter's adapter-*.jsonl (join by message count and time)")
    ap.add_argument("--tools", help="the tool definitions: a JSON list, {'tools': [...]} or a MAYA_REQ_DUMP dir")
    ap.add_argument("--out", required=True, help="a new directory for the replay set")
    ap.add_argument("--model", help="the model name the requests carry (default: the session's)")
    ap.add_argument("--session", help="only this session id")
    ap.add_argument("--limit", type=int, help="at most N requests")
    ap.add_argument("--no-reasoning", action="store_true",
                    help="leave the earlier answers' reasoning out of the history (default: keep, as the live run sends it)")
    args = ap.parse_args(argv)
    m = build(args)
    print(json.dumps(m, ensure_ascii=False, indent=1))
    if m["tools"] == "stub":
        print("note: no --tools given: stub tool definitions stand in, the prompts are shorter than live "
              "(ling_replay.py --check-tokens shows by how much)", file=sys.stderr)
    return 0 if m["requests"] else 1


if __name__ == "__main__":
    sys.exit(main())
