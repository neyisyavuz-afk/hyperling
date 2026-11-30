#!/usr/bin/env python3
"""tools/ling_logsplit.py - one maya-ling run's time split from its log and the adapter's JSONL (part Z).

The replay (tools/ling_replay.py) measures a session it sends itself.  A run that already happened is read
here instead, from the two files it left: the server/engine log (`maya-ling.log`) and the adapter's request
log (`adapter-*.jsonl`).  Same split, same categories: how much of the wall time was prefill, how much decode,
how much waited between turns - and the prefill fit.

    python3 tools/ling_logsplit.py --log maya-ling.log --adapter adapter-maya.jsonl
    python3 tools/ling_logsplit.py --log ... --adapter ... --since 1796007000 --csv run.csv --json run.json

What it reads (the engine's own lines, one request at a time):
    ling prompt: tok=N pos0=P B=.. P=.. total=Tms (...)   one per prefill segment (a cut cold read has several)
    ling stat: decode D ms/tok (R t/s) prompt Z ms        the request's decode and prompt clock
    [maya] done: N tokens in S s (...) (finish, ...)      the request's end, its completion tokens and hit rate

and from the adapter, per chat request: ts (its end), duration_s, messages, tools, effort and the usage
(prompt_tokens, prompt_tokens_details.cached_tokens, completion_tokens).  The two are paired by the completion
tokens (falling back to their order), because the log carries no timestamps of its own.

Categories, as ling-hebel-3 §1: warm-main, cold (no cached prompt), vision/1msg (one message, no tools) and
summary (one message, no tools, effort low).  The prefill fit is the one of §1.2:

    t[s] = a + b·n[k] + c·n[k]·depth[k]      depth = pos0 + n/2 (the MLA attention's average context)

The decode fit is weighted by the request's completion tokens: ms/token = a + b·context[k].

Only stdlib; it reads the files, writes nothing unless --csv / --json is given, and starts no engine.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

PROMPT = re.compile(r"ling prompt: tok=(\d+) pos0=(\d+) B=(\d+) P=\d+ total=([\d.]+)ms")
STAT = re.compile(r"ling stat: decode ([\d.]+) ms/tok \(([\d.]+) t/s\) prompt ([\d.]+) ms")
DONE = re.compile(r"\[maya\] done: (\d+) tokens in (\d+) s .*?\(([a-z_]+), cancel=(\w+)\)(?:, expert cache ([\d.]+)% hit)?")
RESTART = re.compile(r"\[maya\] starting the engine")
CATEGORIES = ("warm-main", "cold", "vision/1msg", "summary")
FIELDS = ("start", "duration_s", "gap_s", "category", "messages", "tools", "effort", "prompt_tokens",
          "cached", "new_prompt_tokens", "completion_tokens", "finish", "prompt_ms", "decode_ms",
          "prefill_s", "prefill_segments", "decode_s", "decode_ms_per_tok", "hit_pct")
BUCKETS = ((0, 10_000), (10_000, 60_000), (60_000, 100_000), (100_000, 150_000), (150_000, 220_000),
           (220_000, 400_000))


# ------------------------------------------------------------------------------------------------ the engine
def parse_log(text: str) -> list[dict]:
    """The log's requests in order: their prefill segments, their stat line, their DONE line."""
    out: list[dict] = []
    cur = new_req()
    for line in text.splitlines():
        if RESTART.search(line):            # (a restart: what the old engine had begun never ended)
            cur = new_req()
            continue
        m = PROMPT.search(line)
        if m:
            cur["pf"].append((int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))))
            continue
        m = STAT.search(line)
        if m:
            cur["decode_ms_per_tok"] = float(m.group(1))
            cur["decode_tok_s"] = float(m.group(2))
            cur["prompt_ms"] = float(m.group(3))
            continue
        m = DONE.search(line)
        if m:
            cur.update(ntok=int(m.group(1)), secs=float(m.group(2)), finish=m.group(3),
                       cancel=m.group(4) == "True", hit=float(m.group(5)) if m.group(5) else None)
            out.append(cur)
            cur = new_req()
    return out


def new_req() -> dict:
    return {"pf": [], "decode_ms_per_tok": None, "decode_tok_s": None, "prompt_ms": None,
            "ntok": None, "secs": None, "finish": None, "cancel": False, "hit": None}


# ------------------------------------------------------------------------------------------------ the adapter
def parse_adapter(path: Path, since: float | None = None) -> list[dict]:
    """The adapter's chat lines (its own record of what each request was), oldest first."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict) or d.get("kind") != "chat":
            continue
        ts = d.get("ts")
        if not isinstance(ts, (int, float)) or (since is not None and ts <= since):
            continue
        usage = d.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        out.append({"ts": float(ts), "duration_s": float(d.get("duration_s") or 0.0),
                    "messages": d.get("messages"), "tools": d.get("tools"), "effort": d.get("effort"),
                    "pt": usage.get("prompt_tokens"), "cached": details.get("cached_tokens"),
                    "ct": usage.get("completion_tokens"), "finish": (d.get("finish_reasons") or [None])[0]})
    out.sort(key=lambda r: r["ts"])
    return out


def align(engine: list[dict], adapter: list[dict]) -> tuple[list[tuple[dict, dict]], int]:
    """Pair each adapter request with its engine request (by completion tokens, else by position)."""
    pairs: list[tuple[dict, dict]] = []
    mismatches = 0
    j = max(0, len(engine) - len(adapter))
    for a in adapter:
        ct = a.get("ct")
        found = next((k for k in range(j, min(j + 12, len(engine))) if engine[k]["ntok"] == ct), None)
        if found is None:
            if j >= len(engine):
                break
            found = j
            mismatches += 1
        pairs.append((a, engine[found]))
        j = found + 1
    return pairs, mismatches


# --------------------------------------------------------------------------------------------------- rows
def category(a: dict) -> str:
    messages = a.get("messages") if isinstance(a.get("messages"), int) else 0
    tools = a.get("tools") if isinstance(a.get("tools"), int) else 0
    effort = str(a.get("effort") or "").lower()
    if messages == 1 and not tools:
        return "summary" if effort in ("low", "minimal", "none") else "vision/1msg"
    if not a.get("cached"):
        return "cold"
    return "warm-main"


def build_rows(pairs: list[tuple[dict, dict]]) -> list[dict]:
    rows, prev_end = [], None
    for a, e in pairs:
        start = a["ts"] - a["duration_s"]
        newtok = sum(p[0] for p in e["pf"])
        prefill_s = sum(p[3] for p in e["pf"]) / 1000
        if a.get("pt") is not None and a.get("cached") is not None:
            new_prompt = a["pt"] - a["cached"]
        else:
            new_prompt = newtok
        rows.append({
            "start": round(start, 3), "duration_s": round(a["duration_s"], 3),
            "gap_s": round(start - prev_end, 3) if prev_end is not None else None,
            "category": category(a), "messages": a.get("messages"), "tools": a.get("tools"),
            "effort": a.get("effort"), "prompt_tokens": a.get("pt"), "cached": a.get("cached"),
            "new_prompt_tokens": new_prompt, "completion_tokens": a.get("ct"), "finish": a.get("finish"),
            "prompt_ms": e.get("prompt_ms"), "decode_ms": (e["ntok"] * e["decode_ms_per_tok"]
                                                           if e.get("decode_ms_per_tok") and e.get("ntok") else None),
            "prefill_s": round(prefill_s, 3), "prefill_segments": len(e["pf"]),
            "decode_s": round((e["ntok"] * e["decode_ms_per_tok"] / 1000)
                              if e.get("decode_ms_per_tok") and e.get("ntok") else 0.0, 3),
            "decode_ms_per_tok": e.get("decode_ms_per_tok"), "hit_pct": e.get("hit")})
        prev_end = a["ts"]
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for cat in CATEGORIES + ("all",):
        sel = rows if cat == "all" else [r for r in rows if r["category"] == cat]
        if not sel:
            continue
        def total(key):
            return sum((r.get(key) or 0) for r in sel)
        hits = [r["hit_pct"] for r in sel if r.get("hit_pct") is not None]
        gaps = [r["gap_s"] for r in sel if r.get("gap_s") is not None and r["gap_s"] < 600]
        out[cat] = {"n": len(sel), "duration_s": round(total("duration_s"), 1),
                    "prompt_s": round(total("prompt_ms") / 1000, 1),
                    "decode_s": round(total("decode_s"), 1),
                    "prefill_s": round(total("prefill_s"), 1),
                    "completion_tokens": total("completion_tokens"),
                    "prompt_tokens": total("prompt_tokens"),
                    "new_prompt_tokens": total("new_prompt_tokens"),
                    "rest_s": round(total("duration_s") - total("prompt_ms") / 1000 - total("decode_s"), 1),
                    "gap_median_s": round(statistics.median(gaps), 2) if gaps else None,
                    "hit_pct_mean": round(statistics.fmean(hits), 1) if hits else None}
    return out


# ---------------------------------------------------------------------------------------------------- fits
def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (the fits are 2x2 and 3x3)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-15:
            raise ValueError("singular")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def fit_prefill(rows: list[dict]) -> dict | None:
    segments = [(tok, pos0, total_ms) for r in rows for tok, pos0, _b, total_ms in
                _segments_for(r)]
    if len(segments) < 3:
        return None
    x = [(1.0, tok / 1e3, tok * (pos0 + tok / 2) / 1e9) for tok, pos0, _ in segments]
    y = [ms / 1000 for *_, ms in segments]
    a = [[sum(v[i] * v[j] for v in x) for j in range(3)] for i in range(3)]
    b = [sum(v[i] * t for v, t in zip(x, y)) for i in range(3)]
    try:
        c = solve([[float(v) for v in row] for row in a], [float(v) for v in b])
    except ValueError:
        return None
    resid = [t - sum(ci * vi for ci, vi in zip(c, v)) for v, t in zip(x, y)]
    return {"a": c[0], "b": c[1], "c": c[2], "n": len(segments),
            "resid_median_s": round(statistics.median([abs(r) for r in resid]), 3),
            "resid_max_s": round(max(abs(r) for r in resid), 3)}


def _segments_for(row: dict):
    """The prefill segments behind a row (kept in the row by run(), absent in a JSON round trip)."""
    return row.get("_segments") or []


def fit_decode(rows: list[dict]) -> dict | None:
    data = [(r["prompt_tokens"], r["decode_ms_per_tok"], r["completion_tokens"]) for r in rows
            if r.get("prompt_tokens") and r.get("decode_ms_per_tok") and (r.get("completion_tokens") or 0) > 0]
    if len(data) < 3:
        return None
    sw = sum(w for *_x, w in data)
    sx = sum(w * pt / 1e3 for pt, _d, w in data)
    sxx = sum(w * (pt / 1e3) ** 2 for pt, _d, w in data)
    sy = sum(w * d for _pt, d, w in data)
    sxy = sum(w * (pt / 1e3) * d for pt, d, w in data)
    try:
        a, b = solve([[sw, sx], [sx, sxx]], [sy, sxy])
    except ValueError:
        return None
    return {"a": a, "b": b, "n": len(data)}


def rate_by_context(rows: list[dict]) -> list[dict]:
    out = []
    for lo, hi in BUCKETS:
        sel = [r for r in rows if r.get("prompt_tokens") and lo <= r["prompt_tokens"] < hi
               and (r.get("completion_tokens") or 0) > 0 and r.get("decode_ms_per_tok")]
        if not sel:
            continue
        toks = sum(r["completion_tokens"] for r in sel)
        secs = sum(r["completion_tokens"] * r["decode_ms_per_tok"] / 1000 for r in sel)
        out.append({"context": f"{lo // 1000}-{hi // 1000}k", "n": len(sel),
                    "tok_s": round(toks / secs, 1) if secs else None})
    return out


# --------------------------------------------------------------------------------------------------- output
def overheads(rows: list[dict]) -> dict:
    """join.py's checks: the stat clock against its prefill lines (render + tokenize), the adapter's duration
    against prompt + decode (the adapter and HTTP), and the gaps between one request's end and the next start
    (tool execution in the harness, job changes)."""
    def st(v):
        return ({"median": round(statistics.median(v), 3), "mean": round(statistics.fmean(v), 3),
                 "max": round(max(v), 3), "sum": round(sum(v), 1)} if v else None)
    pre = [r["prompt_ms"] / 1000 - r["prefill_s"] for r in rows if r.get("prompt_ms") is not None]
    rest = [r["duration_s"] - (r.get("prompt_ms") or 0) / 1000 - (r.get("decode_s") or 0) for r in rows]
    gaps = [r["gap_s"] for r in rows if r.get("gap_s") is not None]
    return {"prompt_minus_prefill_s": st(pre), "duration_minus_engine_s": st(rest),
            "gaps_s": st(gaps), "gaps_under_2s": sum(1 for g in gaps if g < 2),
            "gaps_2_600_s_sum": round(sum(g for g in gaps if 2 <= g < 600), 1),
            "gaps_over_600": sum(1 for g in gaps if g >= 600)}


def print_report(rows: list[dict], summary: dict, prefill: dict | None, decode: dict | None,
                 buckets: list[dict], mismatches: int, over: dict | None = None) -> None:
    print(f"\n{'category':<12} {'n':>4} {'dur_s':>8} {'prompt_s':>9} {'decode_s':>9} {'pf_s':>7} "
          f"{'ctok':>8} {'new_ptok':>9} {'rest_s':>7} {'gap_med':>8} {'hit%':>6}")
    for cat, s in summary.items():
        print(f"{cat:<12} {s['n']:>4} {s['duration_s']:>8.1f} {s['prompt_s']:>9.1f} {s['decode_s']:>9.1f} "
              f"{s['prefill_s']:>7.1f} {s['completion_tokens']:>8} {s['new_prompt_tokens']:>9} "
              f"{s['rest_s']:>7.1f} {(s['gap_median_s'] if s['gap_median_s'] is not None else 0):>8.2f} "
              f"{(s['hit_pct_mean'] if s['hit_pct_mean'] is not None else 0):>6.1f}")
    print(f"\nprompt_s is the engine's stat clock, pf_s the sum of its prefill segments, rest_s = duration - prompt - decode")
    if mismatches:
        print(f"{mismatches} adapter request(s) had no engine request with the same completion tokens "
              f"(paired by position)")
    if prefill:
        print(f"prefill fit ({prefill['n']} segments): t[s] = {prefill['a']:.3f} + {prefill['b']:.3f}·n[k] "
              f"+ {prefill['c'] / 1000:.3g}·n[k]·depth[k],  depth = pos0 + n/2")
        print(f"  residual: median {prefill['resid_median_s']:.2f} s, max {prefill['resid_max_s']:.2f} s")
    if decode:
        print(f"decode fit ({decode['n']} requests, weighted by completion tokens): "
              f"ms/token = {decode['a']:.2f} + {decode['b']:.4f}·context[k]")
    if over:
        for key in ("prompt_minus_prefill_s", "duration_minus_engine_s", "gaps_s"):
            v = over.get(key)
            if v:
                print(f"{key}: median {v['median']:.2f}, mean {v['mean']:.2f}, max {v['max']:.2f}, sum {v['sum']:.0f}")
        print(f"gaps: {over['gaps_under_2s']} under 2 s, 2-600 s together {over['gaps_2_600_s_sum']:.0f} s, "
              f"{over['gaps_over_600']} over 600 s")
    if buckets:
        print("decode rate by context: " + ", ".join(f"{b['context']} {b['tok_s']:.1f} tok/s ({b['n']})"
                                                     for b in buckets))


def run(args) -> dict:
    log_text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    engine = parse_log(log_text)
    adapter = parse_adapter(Path(args.adapter), args.since)
    pairs, mismatches = align(engine, adapter)
    rows = build_rows(pairs)
    for row, (_a, e) in zip(rows, pairs):
        row["_segments"] = e["pf"]
    summary = summarize(rows)
    prefill = fit_prefill(rows)
    decode = fit_decode(rows)
    buckets = rate_by_context(rows)
    over = overheads(rows)
    print_report(rows, summary, prefill, decode, buckets, mismatches, over)
    result = {"overheads": over, "pair_mismatches": mismatches, "requests": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
              "categories": summary, "prefill_fit": prefill, "decode_fit": decode,
              "decode_by_context": buckets, "log_requests": len(engine), "adapter_requests": len(adapter)}
    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k) for k in FIELDS})
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Split a maya-ling run's time from its log and adapter JSONL.")
    ap.add_argument("--log", required=True, help="the server/engine log (maya-ling.log)")
    ap.add_argument("--adapter", required=True, help="the adapter's request log (adapter-*.jsonl)")
    ap.add_argument("--since", type=float, help="only adapter requests that ended after this epoch second")
    ap.add_argument("--csv", help="write the per-request rows here")
    ap.add_argument("--json", help="write rows, categories and fits as JSON here")
    args = ap.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError) as e:
        print(f"ling_logsplit: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
