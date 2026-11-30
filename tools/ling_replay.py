#!/usr/bin/env python3
"""tools/ling_replay.py - plays a recorded session back to a running maya-ling (a session gate, part Z).

The gate (bench/) measures single prompts; a recorded session is many turns with tool results, vision calls in
between and compactions, and its expert-cache hit rate is about 85 % rather than the gate's 90.8 %.  A recorded
session is therefore the yardstick every build or configuration is measured against: same requests, same order,
same lengths, same prompt-prefix reuse.

A recording comes from one of two places (both the same directory format: NNNNNN-<ts>.json + index.jsonl):

    MAYA_REQ_DUMP=/tmp/ling-rec maya-ling --serve ...          the server's request recorder (serve/req_dump.py)
    python3 tools/ling_replay_build.py --db state.db ...       rebuilt from a state.db copy (+ receipts)

Replay, one request after another (restart the server before each replay so both runs start alike):

    python3 tools/ling_replay.py --dir /tmp/ling-rec --out f2.csv --log ~/.../maya-ling.log
    python3 tools/ling_replay.py --dir /tmp/ling-rec --out var.csv --log ... --speed-only --exact-length
    python3 tools/ling_replay.py --compare f2.csv var.csv
    python3 tools/ling_replay.py --dir /tmp/ling-rec --check-tokens       # /tokenize only: prompt sizes vs recorded
    python3 tools/ling_replay.py --dir /tmp/ling-rec --dry-run            # what the recording holds

What goes out: every request as recorded (effort, tool_choice, tools, images, sampling fields) except
  - max_tokens (and max_completion_tokens, if the request had it) = the recorded completion_tokens: the answer
    gets the room it used live; a stop of the model still ends it earlier.  --exact-length adds ignore_eos, so
    every replay decodes exactly the recorded number of tokens (the fair setting for an engine A/B: same work).
  - stream: true (TTFT is a stream's figure); --seed N pins the sampler's seed; --model replaces the name.

Prefix reuse as in the live run ("priming"): live, request k+1 starts with request k's prompt plus the answer the
model gave, and the server had that answer in its cache (cached = prompt + completion of k).  A replayed answer is
a different sample, so request k+1 would re-read the recorded answer cold and its prefill would be too long.
Before such a request the tool therefore sends a primer: the same request cut after that assistant message,
max_tokens 1 - the server reads the recorded answer into its cache, and request k+1 then finds the prefix as it
did live.  The primer is timed apart (prime_s) and is in no per-request figure.  --no-prime turns it off (then
`cached` falls short of `rec_cached` by about the previous answer's length).

Measured per request: TTFT (first delta with text, reasoning or a tool call), prompt tokens, the reused (cached)
part and the new prefill tokens, decode tok/s (the engine's `timings`, else the client clock), duration, and from
the server log (--log maya-ling.log; the lines written while the request ran) the expert-cache hit rate, the
prefill segments' time and the engine's decode ms/token.  Written: one CSV row per request, a summary per
category like ling-hebel-3 §1 (warm-main, cold, vision/1msg, summary) on stdout and in --json, and unless
--speed-only a JSONL of the answers (<out>.answers.jsonl, 0600) for a build-to-build look at the outputs.

Sequential by design.  Nothing here starts an engine or touches a GPU; it speaks HTTP like any client.  Only
synthetic or scrubbed data belongs in a recording (the request bodies hold whole conversations).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import time
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ling_logsplit as LS  # noqa: E402

CATEGORIES = ("warm-main", "cold", "vision/1msg", "summary")
FIELDS = ("seq", "file", "category", "ok", "finish", "rec_finish", "max_tokens",
          "rec_prompt_tokens", "rec_cached", "rec_completion_tokens",
          "prompt_tokens", "cached", "new_prompt_tokens", "ttft_s", "duration_s", "completion_tokens",
          "decode_tok_s", "prompt_ms", "decode_ms", "log_prefill_s", "log_prefill_segments",
          "log_decode_ms_per_tok", "hit_pct", "primed", "prime_s", "prime_cached", "error")
TEXT_FIELDS = ("file", "category", "finish", "rec_finish", "error")
SEQ = re.compile(r"^(\d+)-")
DEFAULT_SERVER = "http://127.0.0.1:8080"   # maya-ling --serve's default (maya.sh --port changes it)
EXTRA_HEADERS: dict[str, str] = {}


# ----------------------------------------------------------------------------------------------- the recording
def load_recording(root: Path) -> list[dict]:
    """The request files in arrival order, each joined with its index line (meta None: no answer was recorded)."""
    index: dict[str, dict] = {}
    path = root / "index.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("file"):
                index[str(row["file"])] = row
    out = []
    for p in root.glob("*.json"):
        m = SEQ.match(p.name)
        if m:
            out.append({"seq": int(m.group(1)), "path": p, "meta": index.get(p.name)})
    out.sort(key=lambda r: r["seq"])
    return out


def category(body: dict, cached) -> str:
    """The four classes ling-hebel-3 §1 counts (from the request itself and its recorded cache state)."""
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    tools = body.get("tools") if isinstance(body.get("tools"), list) else []
    effort = str(body.get("reasoning_effort") or "").strip().lower()
    if len(messages) == 1 and not tools:
        return "summary" if effort in ("low", "minimal", "none") else "vision/1msg"
    if not cached:
        return "cold"
    return "warm-main"


def cap(body: dict, completion_tokens: int, exact: bool = False, seed=None, model=None) -> dict:
    """The recorded body with the answer's room set to what it used live (a stop may end it earlier)."""
    body = dict(body)
    if "max_completion_tokens" in body:
        body["max_completion_tokens"] = completion_tokens
    body["max_tokens"] = completion_tokens
    body["stream"] = True                     # (TTFT is a stream's figure; usage comes in the last chunk)
    if exact:
        body["ignore_eos"] = True
    if seed is not None:
        body["seed"] = seed
    if model:
        body["model"] = model
    return body


# ---------------------------------------------------------------------------------------------- priming
def prefix_hash(messages: list) -> str:
    """One hash of a conversation (a chain over its messages, so equal prefixes hash equal)."""
    h = hashlib.sha256()
    for m in messages:
        h.update(hashlib.sha256(json.dumps(m, sort_keys=True, ensure_ascii=False).encode("utf-8")).digest())
    return h.hexdigest()


def primer(body: dict, sent: set) -> dict | None:
    """The primer before this request: the request cut after its last assistant message, when the conversation up
    to that message was itself a request of this replay (so that message is the answer it got live).  None when
    there is nothing to prime (no assistant message, or no such earlier request)."""
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    a = next((i for i in range(len(messages) - 1, -1, -1)
              if isinstance(messages[i], dict) and messages[i].get("role") == "assistant"), None)
    if a is None or a == len(messages) - 1 or prefix_hash(messages[:a]) not in sent:
        return None
    p = {k: v for k, v in body.items() if k not in ("tool_choice", "ignore_eos", "max_completion_tokens")}
    p["messages"] = messages[:a + 1]
    return p


# --------------------------------------------------------------------------------------------- the log
class LogTail:
    """The server log's lines written since the last take() - one request's lines when requests are sequential."""

    def __init__(self, path=None):
        self.path = Path(path).expanduser() if path else None
        self.offset = self.path.stat().st_size if self.path and self.path.exists() else 0
        self.pending = ""
        self.text = ""

    def _read(self) -> None:
        if self.path is None or not self.path.exists():
            return
        size = self.path.stat().st_size
        if size < self.offset:                # (rotated or cut: read it from its new start)
            self.offset, self.pending = 0, ""
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            data = fh.read()
            self.offset = fh.tell()
        parts = (self.pending + data.decode("utf-8", "replace")).split("\n")
        self.pending = parts.pop()            # (a line still being written waits for its newline)
        if parts:
            self.text += "\n".join(parts) + "\n"

    def take(self, wait: float = 3.0) -> dict | None:
        """The engine request (ling_logsplit.parse_log) whose done line was written since the last take."""
        if self.path is None:
            return None
        deadline = time.monotonic() + wait
        while True:
            self._read()
            if LS.DONE.search(self.text) or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        reqs = LS.parse_log(self.text)
        self.text = ""
        return reqs[-1] if reqs else None


# ---------------------------------------------------------------------------------------------- one request
def _conn(base: str, timeout: float):
    u = urlsplit(base)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"--server must be an http(s) URL, not {base!r}")
    cls = HTTPSConnection if u.scheme == "https" else HTTPConnection
    return cls(u.hostname, u.port, timeout=timeout), u.path.rstrip("/")


def _headers(api_key):
    h = {"Content-Type": "application/json", **EXTRA_HEADERS}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def post_json(server: str, path: str, body: dict, timeout: float, api_key=None) -> tuple[int, dict | None]:
    conn, base = _conn(server, timeout)
    try:
        conn.request("POST", base + path, body=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                     headers=_headers(api_key))
        resp = conn.getresponse()
        data = resp.read()
        try:
            return resp.status, json.loads(data)
        except ValueError:
            return resp.status, None
    finally:
        conn.close()


def stream_one(server: str, body: dict, timeout: float, api_key=None, keep_answer: bool = True):
    """Send one streamed chat request and read it to its end: (figures, answer)."""
    row = {"ok": False, "error": None, "finish": None, "prompt_tokens": None, "cached": None,
           "new_prompt_tokens": None, "ttft_s": None, "duration_s": None, "completion_tokens": None,
           "decode_tok_s": None, "prompt_ms": None, "decode_ms": None}
    answer = {"content": "", "reasoning": "", "tool_calls": []}
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.monotonic()
    conn, base = _conn(server, timeout)
    try:
        try:
            conn.request("POST", base + "/v1/chat/completions", body=payload,
                         headers={**_headers(api_key), "Accept": "text/event-stream"})
            resp = conn.getresponse()
        except OSError as e:
            row["error"] = f"{type(e).__name__}: {e}"
            row["duration_s"] = round(time.monotonic() - t0, 3)
            return row, answer
        if resp.status != 200:
            detail = resp.read(2000).decode("utf-8", "replace")
            row["error"] = f"HTTP {resp.status}: {detail.strip()[:500]}"
            row["duration_s"] = round(time.monotonic() - t0, 3)
            return row, answer
        first = None
        usage: dict = {}
        timings: dict = {}
        calls: dict[int, dict] = {}
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    item = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(item, dict):
                    continue
                if item.get("error"):
                    row["error"] = json.dumps(item["error"], ensure_ascii=False)[:500]
                if isinstance(item.get("usage"), dict):
                    usage = item["usage"]
                if isinstance(item.get("timings"), dict):
                    timings = item["timings"]
                choice = (item.get("choices") or [{}])[0] or {}
                if choice.get("finish_reason"):
                    row["finish"] = choice["finish_reason"]
                delta = choice.get("delta") or {}
                if first is None and (delta.get("content") or delta.get("reasoning_content")
                                      or delta.get("tool_calls")):
                    first = time.monotonic()
                if not keep_answer:
                    continue
                answer["content"] += delta.get("content") or ""
                answer["reasoning"] += delta.get("reasoning_content") or ""
                for tc in delta.get("tool_calls") or []:
                    cur = calls.setdefault(tc.get("index", len(calls)),
                                           {"id": None, "function": {"name": "", "arguments": ""}})
                    cur["id"] = tc.get("id") or cur["id"]
                    fn = tc.get("function") or {}
                    cur["function"]["name"] += fn.get("name") or ""
                    a = fn.get("arguments")
                    cur["function"]["arguments"] += a if isinstance(a, str) else (json.dumps(a) if a else "")
        except OSError as e:
            row["error"] = f"{type(e).__name__}: {e}"
        t_end = time.monotonic()
    finally:
        conn.close()
    answer["tool_calls"] = [calls[i] for i in sorted(calls)]
    row["ttft_s"] = round(first - t0, 3) if first is not None else None
    row["duration_s"] = round(t_end - t0, 3)
    row["prompt_tokens"] = usage.get("prompt_tokens")
    row["completion_tokens"] = usage.get("completion_tokens")
    row["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if row["prompt_tokens"] is not None and row["cached"] is not None:
        row["new_prompt_tokens"] = row["prompt_tokens"] - row["cached"]
    row["prompt_ms"] = timings.get("prompt_ms")
    row["decode_ms"] = timings.get("predicted_ms")
    if timings.get("predicted_per_second"):
        row["decode_tok_s"] = round(float(timings["predicted_per_second"]), 2)
    elif row["completion_tokens"] and row["completion_tokens"] > 1 and first is not None and t_end > first:
        row["decode_tok_s"] = round((row["completion_tokens"] - 1) / (t_end - first), 2)
    row["ok"] = row["finish"] is not None and not row["error"]
    if row["finish"] is None and not row["error"]:
        row["error"] = "the stream ended without a finish reason"
    return row, answer


# ----------------------------------------------------------------------------------------------- summary
def _stats(rows: list[dict]) -> dict:
    def total(key):
        return sum((r.get(key) or 0) for r in rows)

    ttft = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    dec_tok = sum((r.get("completion_tokens") or 0) for r in rows if r.get("decode_ms"))
    dec_ms = total("decode_ms")
    hit_w = [(r["hit_pct"], r.get("completion_tokens") or 0) for r in rows if r.get("hit_pct") is not None]
    wsum = sum(w for _h, w in hit_w)
    rec_cached = total("rec_cached")
    return {"n": len(rows), "ok": sum(1 for r in rows if r.get("ok")),
            "duration_s": round(total("duration_s"), 1),
            "ttft_s": round(sum(ttft), 1),
            "ttft_median_s": round(statistics.median(ttft), 2) if ttft else None,
            "prompt_s": round(total("prompt_ms") / 1000, 1),
            "decode_s": round(dec_ms / 1000, 1),
            "decode_tok_s": round(dec_tok / (dec_ms / 1000), 1) if dec_ms else None,
            "completion_tokens": total("completion_tokens"),
            "prompt_tokens": total("prompt_tokens"),
            "new_prompt_tokens": total("new_prompt_tokens"),
            "cached_vs_recorded": round(total("cached") / rec_cached, 3) if rec_cached else None,
            "hit_pct": (round(sum(h * w for h, w in hit_w) / wsum, 1) if wsum else
                        (round(statistics.fmean(h for h, _w in hit_w), 1) if hit_w else None)),
            "prime_s": round(total("prime_s"), 1)}


def summarize(rows: list[dict]) -> dict:
    out = {cat: _stats([r for r in rows if r.get("category") == cat]) for cat in CATEGORIES}
    out = {k: v for k, v in out.items() if v["n"]}
    if rows:
        out["all"] = _stats(rows)
    return out


def _f(v, fmt: str) -> str:
    """A number in `fmt`, or a dash as wide as the format."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return format(v, fmt)
    m = re.search(r"(\d+)", fmt)
    return "-".rjust(int(m.group(1)) if m else 1)


def print_summary(summary: dict, out=None) -> None:
    out = out or sys.stdout
    print(f"\n{'category':<12} {'n':>4} {'ok':>4} {'dur_s':>8} {'ttft_s':>7} {'ttft_med':>8} {'prompt_s':>8} "
          f"{'decode_s':>8} {'tok/s':>6} {'ctok':>8} {'new_ptok':>9} {'cache/rec':>9} {'hit%':>5} {'prime_s':>7}",
          file=out)
    for cat, s in summary.items():
        print(f"{cat:<12} {s['n']:>4} {s['ok']:>4} {s['duration_s']:>8.1f} {s['ttft_s']:>7.1f} "
              f"{_f(s['ttft_median_s'], '>8.2f')} {s['prompt_s']:>8.1f} {s['decode_s']:>8.1f} "
              f"{_f(s['decode_tok_s'], '>6.1f')} {s['completion_tokens']:>8} {s['new_prompt_tokens']:>9} "
              f"{_f(s['cached_vs_recorded'], '>9.3f')} {_f(s['hit_pct'], '>5.1f')} {s['prime_s']:>7.1f}", file=out)


# ------------------------------------------------------------------------------------------------- driver
def _recording(args) -> list[dict]:
    where = args.dir or os.environ.get("MAYA_REQ_DUMP") or ""
    root = Path(where).expanduser()
    if not where or not root.is_dir():
        raise SystemExit(f"no recording at {where!r}; pass --dir (a MAYA_REQ_DUMP directory or "
                         f"tools/ling_replay_build.py output)")
    return load_recording(root)


def _read_body(rec) -> dict:
    body = json.loads(rec["path"].read_text(encoding="utf-8"))
    if not isinstance(body, dict):
        raise ValueError("the body is not a JSON object")
    return body


def run(args) -> tuple[list[dict], dict]:
    recording = _recording(args)
    todo = [r for r in recording if r["meta"] and (r["meta"].get("completion_tokens") or 0) > 0]
    missing = len(recording) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    counts: dict[str, int] = {}
    for rec in todo:
        try:
            cat = category(_read_body(rec), rec["meta"].get("cached"))
        except (OSError, ValueError):
            cat = "unreadable"
        counts[cat] = counts.get(cat, 0) + 1
    print(f"{len(todo)} requests ({missing} without a recorded answer are not replayed): "
          + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if args.dry_run:
        return [], {}

    log = LogTail(args.log)
    rows: list[dict] = []
    sent: set = set()
    answers_fh = None
    if not args.speed_only:
        ap = Path(args.answers) if args.answers else Path(str(args.out) + ".answers.jsonl")
        ap.parent.mkdir(parents=True, exist_ok=True)
        answers_fh = open(os.open(ap, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8")
    try:
        for n, rec in enumerate(todo, 1):
            meta = rec["meta"]
            ct = int(meta.get("completion_tokens") or 0)
            row = {k: None for k in FIELDS}
            row.update(seq=rec["seq"], file=rec["path"].name, rec_finish=meta.get("finish"), max_tokens=ct,
                       rec_prompt_tokens=meta.get("prompt_tokens"), rec_cached=meta.get("cached"),
                       rec_completion_tokens=ct, ok=False, primed=False)
            try:
                body = _read_body(rec)
            except (OSError, ValueError) as e:
                row["error"] = f"unreadable request: {e}"
                rows.append(row)
                continue
            row["category"] = category(body, meta.get("cached"))
            msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
            prime_error = None
            if not args.no_prime:
                p = primer(body, sent)
                if p is not None:
                    pr, _ = stream_one(args.server, cap(p, 1, seed=args.seed, model=args.model),
                                       args.timeout, args.api_key, keep_answer=False)
                    log.take(wait=1.0)               # (the primer's lines are not this request's)
                    row.update(primed=True, prime_s=pr["duration_s"], prime_cached=pr["cached"])
                    prime_error = pr["error"]
            sent.add(prefix_hash(msgs))
            done, answer = stream_one(args.server, cap(body, ct, args.exact_length, args.seed, args.model),
                                      args.timeout, args.api_key, keep_answer=not args.speed_only)
            for key in ("finish", "prompt_tokens", "cached", "new_prompt_tokens", "ttft_s", "duration_s",
                        "completion_tokens", "decode_tok_s", "prompt_ms", "decode_ms"):
                row[key] = done.get(key)
            row["ok"] = done["ok"]
            row["error"] = done["error"] or (f"primer: {prime_error}" if prime_error else None)
            e = log.take()
            if e is not None:
                row["hit_pct"] = e.get("hit")
                row["log_prefill_s"] = round(sum(s[3] for s in e["pf"]) / 1000, 3)
                row["log_prefill_segments"] = len(e["pf"])
                row["log_decode_ms_per_tok"] = e.get("decode_ms_per_tok")
            if answers_fh is not None:
                answers_fh.write(json.dumps({"seq": rec["seq"], "category": row["category"],
                                             "finish": row["finish"], **answer}, ensure_ascii=False) + "\n")
            rows.append(row)
            rec_new = (row["rec_prompt_tokens"] or 0) - (row["rec_cached"] or 0)
            print(f"[{n:>4}/{len(todo)}] #{rec['seq']:>6} {row['category']:<11} "
                  f"prompt {row['prompt_tokens'] or 0:>7} (+{row['new_prompt_tokens'] or 0:>6} new, rec +{rec_new:>6}) "
                  f"ttft {_f(row['ttft_s'], '>6.2f')} s {row['completion_tokens'] or 0:>5} tok "
                  f"{_f(row['decode_tok_s'], '>6.1f')} tok/s hit {_f(row['hit_pct'], '>5.1f')} "
                  f"{'P ' if row['primed'] else ''}{row['finish'] or row['error'] or '-'}", flush=True)
    finally:
        if answers_fh is not None:
            answers_fh.close()
    summary = summarize(rows)
    write_csv(Path(args.out), rows)
    if args.json:
        Path(args.json).write_text(json.dumps({"requests": rows, "categories": summary,
                                               "options": {"exact_length": args.exact_length,
                                                           "prime": not args.no_prime, "seed": args.seed,
                                                           "server": args.server}},
                                              indent=1, ensure_ascii=False), encoding="utf-8")
    print_summary(summary)
    failures = [r for r in rows if not r["ok"]]
    if failures:
        print(f"{len(failures)} request(s) did not finish cleanly: "
              + ", ".join(f"#{r['seq']}" for r in failures[:12]))
    return rows, summary


def check_tokens(args) -> list[dict]:
    """POST /tokenize per request (no generation): the prompt's size here against the recorded prompt_tokens -
    shows whether a rebuilt recording (stub tools, another system prompt) renders what ran live."""
    out = []
    for rec in _recording(args)[: args.limit or None]:
        meta = rec["meta"] or {}
        try:
            body = _read_body(rec)
        except (OSError, ValueError) as e:
            print(f"#{rec['seq']}: unreadable ({e})")
            continue
        req = {k: body[k] for k in ("messages", "tools", "reasoning_effort", "chat_template_kwargs", "model")
               if k in body}
        status, res = post_json(args.server, "/tokenize", req, args.timeout, args.api_key)
        n = (res or {}).get("count") if status == 200 else None
        rp = meta.get("prompt_tokens")
        diff = (n - rp) if isinstance(n, int) and isinstance(rp, int) else None
        out.append({"seq": rec["seq"], "tokens": n, "rec_prompt_tokens": rp, "diff": diff})
        print(f"#{rec['seq']:>6} tokenize {n if n is not None else 'HTTP %s' % status:>8}  recorded {rp}  diff {diff}")
    diffs = [r["diff"] for r in out if r["diff"] is not None]
    if diffs:
        print(f"{len(diffs)} prompts: diff median {statistics.median(diffs):+.0f}, "
              f"min {min(diffs):+d}, max {max(diffs):+d}")
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in FIELDS})


def read_csv(path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            for k, v in list(r.items()):
                if k in TEXT_FIELDS:
                    r[k] = v or None
                elif v in ("", None):
                    r[k] = None
                elif v in ("True", "False"):
                    r[k] = v == "True"
                else:
                    try:
                        r[k] = int(v)
                    except ValueError:
                        try:
                            r[k] = float(v)
                        except ValueError:
                            pass
            rows.append(r)
    return rows


def compare(a_path, b_path, out=None) -> dict:
    """Two replays of the same recording (A = reference, B = variant): per category the sums and B against A."""
    out = out or sys.stdout
    a, b = summarize(read_csv(a_path)), summarize(read_csv(b_path))
    print(f"A = {a_path}\nB = {b_path}", file=out)
    print(f"\n{'category':<12} {'n':>4} {'dur A':>8} {'dur B':>8} {'Δdur':>7} {'ttft A':>7} {'ttft B':>7} "
          f"{'Δttft':>7} {'tok/s A':>7} {'tok/s B':>7} {'Δtok/s':>7} {'hit A':>5} {'hit B':>5}", file=out)
    res = {}

    def rel(p, q):
        ok = isinstance(p, (int, float)) and isinstance(q, (int, float)) and p
        return (q - p) / p * 100 if ok else None

    for cat in a:
        if cat not in b:
            continue
        x, y = a[cat], b[cat]
        d = {"duration_pct": rel(x["duration_s"], y["duration_s"]), "ttft_pct": rel(x["ttft_s"], y["ttft_s"]),
             "decode_tok_s_pct": rel(x["decode_tok_s"], y["decode_tok_s"])}
        res[cat] = {"A": x, "B": y, **d}
        print(f"{cat:<12} {x['n']:>4} {x['duration_s']:>8.1f} {y['duration_s']:>8.1f} "
              f"{_f(d['duration_pct'], '>+6.1f')}% {x['ttft_s']:>7.1f} {y['ttft_s']:>7.1f} "
              f"{_f(d['ttft_pct'], '>+6.1f')}% {_f(x['decode_tok_s'], '>7.1f')} {_f(y['decode_tok_s'], '>7.1f')} "
              f"{_f(d['decode_tok_s_pct'], '>+6.1f')}% {_f(x['hit_pct'], '>5.1f')} {_f(y['hit_pct'], '>5.1f')}",
              file=out)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay a recorded session against a running maya-ling (a session gate), "
                                             "one request at a time.")
    ap.add_argument("--dir", help="the recording (MAYA_REQ_DUMP directory or ling_replay_build output; "
                                  "default $MAYA_REQ_DUMP)")
    ap.add_argument("--server", default=DEFAULT_SERVER,
                    help="the running maya-ling server (default %(default)s; ./maya.sh --port N changes it)")
    ap.add_argument("--out", default="replay.csv", help="the CSV to write (default %(default)s)")
    ap.add_argument("--answers", help="the JSONL of answers (default: <out>.answers.jsonl; not with --speed-only)")
    ap.add_argument("--json", help="also write rows and summary as JSON here")
    ap.add_argument("--log", help="the server log (maya-ling.log) for hit rate, prefill segments, decode ms/token")
    ap.add_argument("--limit", type=int, help="replay only the first N requests")
    ap.add_argument("--model", help="send this model name instead of the recorded one")
    ap.add_argument("--seed", type=int, help="the sampler seed for every request")
    ap.add_argument("--api-key", default=os.environ.get("LING_REPLAY_API_KEY"),
                    help="the server's API key, if it has one (default $LING_REPLAY_API_KEY; never written)")
    ap.add_argument("--header", action="append", default=[], metavar="NAME:VALUE",
                    help="an extra HTTP header for every request (repeatable)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds a request may take (default %(default)s)")
    ap.add_argument("--speed-only", action="store_true", help="only times and hit rate: no answers file")
    ap.add_argument("--exact-length", action="store_true",
                    help="ignore_eos: decode exactly the recorded completion tokens (same work in an A/B)")
    ap.add_argument("--no-prime", action="store_true", help="no primer before a follow-up turn (see the docstring)")
    ap.add_argument("--dry-run", action="store_true", help="list the recording's categories and send nothing")
    ap.add_argument("--check-tokens", action="store_true",
                    help="POST /tokenize per request and compare with the recorded prompt_tokens (no generation)")
    ap.add_argument("--compare", nargs=2, metavar=("A_CSV", "B_CSV"), help="compare two replays' CSVs")
    args = ap.parse_args(argv)
    EXTRA_HEADERS.clear()
    for h in args.header:
        name, sep, value = h.partition(":")
        if not sep or not name.strip():
            ap.error(f"--header wants NAME:VALUE, not {h!r}")
        EXTRA_HEADERS[name.strip()] = value.strip()
    if args.compare:
        compare(*args.compare)
        return 0
    if args.check_tokens:
        check_tokens(args)
        return 0
    rows, _ = run(args)
    return 0 if all(r["ok"] for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
