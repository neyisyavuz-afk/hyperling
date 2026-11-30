"""tools/test_ling_replay.py - the session gate tools of part Z on the CPU: tools/ling_replay.py against a fake server
(order, max_tokens, priming, CSV fields, log figures), tools/ling_logsplit.py (parser, pairing, fits) and
tools/ling_replay_build.py (state.db + receipts/adapter -> replay set).  No engine, no GPU.

    python -m unittest tools.test_ling_replay -v
    LING_LOGSPLIT_REAL=/tmp/x/maya-ling.log:/tmp/x/adapter-maya.jsonl python -m unittest tools.test_ling_replay
"""
from __future__ import annotations

import base64
import csv
import io
import json
import os
import sqlite3
import stat
import sys
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ling_logsplit as LS  # noqa: E402
import ling_replay as LR  # noqa: E402
import ling_replay_build as LB  # noqa: E402


def render(messages) -> str:
    """The fake server's 'prompt': one character run per message (so a cache can match prefixes)."""
    return "".join(f"<{m['role']}>{m.get('content') or ''}{m.get('reasoning_content') or ''}" for m in messages)


class FakeServer:
    """Streams an answer of exactly max_tokens 'x' tokens; cache = longest common prefix with the last prompt
    plus its answer (as the engine keeps generated tokens); writes maya-ling-style log lines."""

    def __init__(self, log: Path):
        self.requests, self.cache, self.log = [], "", log
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "body": body, "headers": dict(self.headers)})
                if self.path == "/tokenize":
                    data = json.dumps({"count": len(render(body["messages"]))}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                prompt = render(body["messages"])
                cached = 0
                while cached < min(len(prompt), len(outer.cache)) and prompt[cached] == outer.cache[cached]:
                    cached += 1
                n = int(body["max_tokens"])
                answer = "y" * n if len(body["messages"]) % 2 else "x" * n
                outer.cache = prompt + "<assistant>" + answer
                with outer.log.open("a") as fh:
                    fh.write(f"ling prompt: tok={len(prompt) - cached} pos0={cached} B=2048 P=2048 total=12.5ms "
                             f"(compute=12.5ms warm=0.0ms, 1.0 t/s)\n"
                             f"ling stat: decode 10.00 ms/tok (100.00 t/s) prompt 13.0 ms\n"
                             f"[maya] done: {n} tokens in 0 s (100.0 tok/s) (length, cancel=False), "
                             f"expert cache 84.5% hit\n")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [{"choices": [{"delta": {"role": "assistant", "content": ""}}]}]
                chunks += [{"choices": [{"delta": {"content": "x"}}]} for _ in range(n)]
                chunks.append({"choices": [{"delta": {}, "finish_reason": "length"}],
                               "usage": {"prompt_tokens": len(prompt), "completion_tokens": n,
                                         "prompt_tokens_details": {"cached_tokens": cached}},
                               "timings": {"prompt_ms": 13.0, "predicted_ms": 10.0 * n,
                                           "predicted_per_second": 100.0}})
                for c in chunks:
                    self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def recording(root: Path) -> list[dict]:
    """A small synthetic agent-like session: three main turns (each the previous plus the live answer and a tool
    result), a vision call and a summary call in between; one request without an answer."""
    root.mkdir(mode=0o700)
    sysm = {"role": "system", "content": "S" * 50}
    u = {"role": "user", "content": "brief"}
    a1 = {"role": "assistant", "content": "LIVE-ANSWER-ONE", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]}
    t1 = {"role": "tool", "tool_call_id": "c1", "content": "result one"}
    a2 = {"role": "assistant", "content": "LIVE-ANSWER-TWO", "tool_calls": [
        {"id": "c2", "type": "function", "function": {"name": "t", "arguments": "{}"}}]}
    t2 = {"role": "tool", "tool_call_id": "c2", "content": "result two"}
    tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]
    reqs = [
        ({"model": "m", "messages": [sysm, u], "tools": tools, "reasoning_effort": "xhigh", "max_tokens": 9000},
         {"prompt_tokens": 60, "cached": 0, "completion_tokens": 7, "finish": "tool_calls"}),
        ({"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, {
            "type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}],
          "reasoning_effort": "xhigh"},
         {"prompt_tokens": 300, "cached": 0, "completion_tokens": 5, "finish": "stop"}),
        ({"model": "m", "messages": [sysm, u, a1, t1], "tools": tools, "reasoning_effort": "xhigh",
          "tool_choice": "auto", "max_completion_tokens": 100},
         {"prompt_tokens": 90, "cached": 70, "completion_tokens": 4, "finish": "tool_calls"}),
        ({"model": "m", "messages": [{"role": "user", "content": "summarize"}], "reasoning_effort": "low"},
         {"prompt_tokens": 20, "cached": 0, "completion_tokens": 3, "finish": "stop"}),
        ({"model": "m", "messages": [sysm, u, a1, t1, a2, t2], "tools": tools, "reasoning_effort": "xhigh"},
         {"prompt_tokens": 130, "cached": 100, "completion_tokens": 6, "finish": "stop"}),
        ({"model": "m", "messages": [sysm, u]}, None),
    ]
    for i, (body, meta) in enumerate(reqs, 1):
        name = f"{i:06d}-{1000 + i}.000.json"
        (root / name).write_text(json.dumps(body))
        if meta:
            with (root / "index.jsonl").open("a") as fh:
                fh.write(json.dumps({"ts": 1000 + i, "file": name, **meta}) + "\n")
    return reqs


class Replay(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.log = self.tmp / "maya-ling.log"
        self.log.write_text("old line\n[maya] done: 1 tokens in 0 s (1 tok/s) (stop, cancel=False)\n")
        self.srv = FakeServer(self.log)
        self.reqs = recording(self.tmp / "rec")

    def tearDown(self):
        self.srv.close()

    def run_replay(self, *extra):
        out = self.tmp / "out.csv"
        argv = ["--dir", str(self.tmp / "rec"), "--server", self.srv.url, "--out", str(out),
                "--log", str(self.log), "--json", str(self.tmp / "out.json"), *extra]
        with unittest.mock.patch("sys.stdout", io.StringIO()):
            rc = LR.main(argv)
        return rc, out

    def chats(self):
        return [r for r in self.srv.requests if r["path"] == "/v1/chat/completions"]

    def test_order_lengths_fields_and_priming(self):
        rc, out = self.run_replay()
        self.assertEqual(rc, 0)
        chats = self.chats()
        # 5 answered requests (the one without an index line is not replayed) + 2 primers (turns 3 and 5)
        self.assertEqual(len(chats), 7)
        primers = [c["body"] for c in chats if c["body"]["max_tokens"] == 1]
        mains = [c["body"] for c in chats if c["body"]["max_tokens"] != 1]
        self.assertEqual([len(b["messages"]) for b in mains], [2, 1, 4, 1, 6])      # the recorded order
        self.assertEqual([b["max_tokens"] for b in mains], [7, 5, 4, 3, 6])        # = recorded completion
        self.assertEqual(mains[2]["max_completion_tokens"], 4)
        self.assertEqual(mains[2]["tool_choice"], "auto")                          # parameters kept
        self.assertEqual(mains[1]["messages"][0]["content"][1]["type"], "image_url")
        self.assertTrue(all(b["stream"] for b in mains))
        self.assertNotIn("ignore_eos", mains[0])
        # primer: the request cut after the live answer, no forced tool choice
        self.assertEqual([len(p["messages"]) for p in primers], [3, 5])
        self.assertEqual(primers[0]["messages"][-1]["content"], "LIVE-ANSWER-ONE")
        self.assertNotIn("tool_choice", primers[0])
        rows = list(csv.DictReader(io.StringIO(out.read_text())))
        self.assertEqual(list(rows[0].keys()), list(LR.FIELDS))
        self.assertEqual([r["category"] for r in rows], ["cold", "vision/1msg", "warm-main", "summary", "warm-main"])
        self.assertEqual([r["max_tokens"] for r in rows], ["7", "5", "4", "3", "6"])
        r3 = rows[2]
        self.assertEqual(r3["primed"], "True")
        # primed: the follow-up finds the recorded answer in the cache - only the tool result is new
        # (the fake cache may also match the '<' that opens the next message: one character less)
        self.assertLessEqual(int(r3["new_prompt_tokens"]), len(render([self.reqs[2][0]["messages"][3]])))
        self.assertGreaterEqual(int(r3["new_prompt_tokens"]), len(render([self.reqs[2][0]["messages"][3]])) - 1)
        self.assertEqual(r3["hit_pct"], "84.5")
        self.assertEqual(r3["log_prefill_segments"], "1")
        self.assertEqual(r3["log_decode_ms_per_tok"], "10.0")
        self.assertEqual(r3["decode_tok_s"], "100.0")
        self.assertTrue(float(r3["ttft_s"]) >= 0)
        summary = json.loads((self.tmp / "out.json").read_text())["categories"]
        self.assertEqual(summary["warm-main"]["n"], 2)
        self.assertEqual(summary["all"]["completion_tokens"], 25)
        ans = self.tmp / "out.csv.answers.jsonl"
        self.assertEqual(stat.S_IMODE(ans.stat().st_mode), 0o600)
        self.assertEqual(len(ans.read_text().splitlines()), 5)

    def test_without_primer_the_answer_is_read_again(self):
        _, out = self.run_replay("--no-prime", "--speed-only", "--exact-length", "--seed", "7", "--limit", "3")
        mains = [c["body"] for c in self.chats()]
        self.assertEqual(len(mains), 3)
        self.assertTrue(all(b["ignore_eos"] and b["seed"] == 7 for b in mains))
        rows = list(csv.DictReader(io.StringIO(out.read_text())))
        primed_new = len(render([self.reqs[2][0]["messages"][3]]))
        self.assertEqual(rows[2]["primed"], "False")
        self.assertGreater(int(rows[2]["new_prompt_tokens"]), primed_new)   # the live answer is new again
        self.assertFalse((self.tmp / "out.csv.answers.jsonl").exists())

    def test_dry_run_sends_nothing_and_compare(self):
        with unittest.mock.patch("sys.stdout", io.StringIO()):
            LR.main(["--dir", str(self.tmp / "rec"), "--server", self.srv.url, "--dry-run"])
        self.assertEqual(self.srv.requests, [])
        _, a = self.run_replay("--speed-only")
        b = self.tmp / "b.csv"
        rows = LR.read_csv(a)
        for r in rows:
            r["duration_s"] = 1.0
        LR.write_csv(a, rows)
        for r in rows:
            r["duration_s"] = 2.0
        LR.write_csv(b, rows)
        buf = io.StringIO()
        res = LR.compare(a, b, out=buf)
        self.assertAlmostEqual(res["all"]["duration_pct"], 100.0, delta=1.0)
        self.assertIn("warm-main", buf.getvalue())

    def test_check_tokens(self):
        with unittest.mock.patch("sys.stdout", io.StringIO()):
            res = LR.check_tokens(LR.main.__globals__["argparse"].Namespace(
                dir=str(self.tmp / "rec"), server=self.srv.url, limit=None, timeout=10, api_key=None))
        self.assertEqual(len(res), 6)
        self.assertEqual(res[0]["tokens"], len(render(self.reqs[0][0]["messages"])))
        self.assertEqual(res[0]["diff"], res[0]["tokens"] - 60)


LOG = """\
[maya] starting the engine: reading the model's weights ...
ling prompt: tok=999 pos0=0 B=2048 P=2048 total=50.0ms (compute=50.0ms warm=0.0ms, 1 t/s)
[maya] starting the engine: reading the model's weights ...
ling prompt: tok={t1} pos0=0 B=4096 P=4096 total={m1}ms (compute=1ms warm=0.0ms, 1 t/s) free_vram_before=[0.6]
ling stat: decode 9.00 ms/tok (111.11 t/s) prompt {p1} ms
[maya] done: 100 tokens in 2 s (110.0 tok/s) (tool_calls, cancel=False), expert cache 85.0% hit
ling prompt: tok={t2} pos0={c2} B=4096 P=4096 total={m2}ms (compute=1ms warm=0.0ms, 1 t/s)
ling stat: decode 10.00 ms/tok (100.00 t/s) prompt {p2} ms
[maya] done: 200 tokens in 3 s (99.0 tok/s) (stop, cancel=False), expert cache 86.0% hit
ling prompt: tok={t3} pos0=0 B=4096 P=4096 total={m3}ms (compute=1ms warm=0.0ms, 1 t/s)
ling prompt: tok={t4} pos0={t3} B=4096 P=4096 total={m4}ms (compute=1ms warm=0.0ms, 1 t/s)
ling stat: decode 12.00 ms/tok (83.33 t/s) prompt {p3} ms
[maya] done: 50 tokens in 1 s (80.0 tok/s) (stop, cancel=False)
"""


def fit_ms(n, pos0):
    return 1000 * (1.0 + 0.3 * n / 1e3 + 4e-3 * (n / 1e3) * ((pos0 + n / 2) / 1e3))


class LogSplit(unittest.TestCase):
    def synthetic(self):
        t1, t2, c2, t3, t4 = 5000, 3000, 5100, 16384, 9000
        m1, m2, m3, m4 = fit_ms(t1, 0), fit_ms(t2, c2), fit_ms(t3, 0), fit_ms(t4, t3)
        text = LOG.format(t1=t1, m1=m1, p1=m1 + 100, t2=t2, c2=c2, m2=m2, p2=m2 + 50, t3=t3, t4=t4, m3=m3, m4=m4,
                          p3=m3 + m4 + 80)
        adapter = [{"kind": "chat", "ts": 1010.0, "duration_s": 2.5, "messages": 2, "tools": 9, "effort": "xhigh",
                    "usage": {"prompt_tokens": 5000, "completion_tokens": 100,
                              "prompt_tokens_details": {"cached_tokens": 0}}, "finish_reasons": ["tool_calls"]},
                   {"kind": "tokenize", "ts": 1011.0},
                   {"kind": "chat", "ts": 1020.0, "duration_s": 3.2, "messages": 4, "tools": 9, "effort": "xhigh",
                    "usage": {"prompt_tokens": 8100, "completion_tokens": 200,
                              "prompt_tokens_details": {"cached_tokens": 5100}}, "finish_reasons": ["stop"]},
                   {"kind": "chat", "ts": 1040.0, "duration_s": 3.0, "messages": 1, "tools": 0, "effort": "low",
                    "usage": {"prompt_tokens": 25384, "completion_tokens": 50,
                              "prompt_tokens_details": {"cached_tokens": 0}}, "finish_reasons": ["stop"]}]
        return text, adapter

    def test_parse_pair_split_and_fit(self):
        text, adapter = self.synthetic()
        eng = LS.parse_log(text)
        self.assertEqual(len(eng), 3)                           # the restart dropped the unfinished segment
        self.assertEqual([len(e["pf"]) for e in eng], [1, 1, 2])
        self.assertEqual([e["hit"] for e in eng], [85.0, 86.0, None])
        self.assertEqual(eng[0]["finish"], "tool_calls")
        d = Path(tempfile.mkdtemp())
        (d / "a.jsonl").write_text("\n".join(json.dumps(a) for a in adapter) + "\nnot json\n")
        (d / "m.log").write_text(text)
        with unittest.mock.patch("sys.stdout", io.StringIO()):
            res = LS.run(LS.main.__globals__["argparse"].Namespace(
                log=str(d / "m.log"), adapter=str(d / "a.jsonl"), since=None, csv=str(d / "o.csv"),
                json=str(d / "o.json")))
        self.assertEqual(res["pair_mismatches"], 0)
        self.assertEqual([r["category"] for r in res["requests"]], ["cold", "warm-main", "summary"])
        self.assertEqual(res["requests"][1]["gap_s"], round(1020 - 3.2 - 1010, 3))
        f = res["prefill_fit"]
        self.assertAlmostEqual(f["a"], 1.0, places=3)
        self.assertAlmostEqual(f["b"], 0.3, places=3)
        self.assertAlmostEqual(f["c"] / 1000, 4e-3, places=5)
        self.assertEqual(res["categories"]["all"]["n"], 3)
        self.assertEqual(res["overheads"]["prompt_minus_prefill_s"]["max"], 0.1)
        self.assertEqual(list(next(csv.DictReader((d / "o.csv").open())).keys()), list(LS.FIELDS))

    @unittest.skipUnless(os.environ.get("LING_LOGSPLIT_REAL"), "LING_LOGSPLIT_REAL=<log>:<adapter> (copies in /tmp)")
    def test_real_log_copy(self):
        log, adapter = os.environ["LING_LOGSPLIT_REAL"].split(":")
        with unittest.mock.patch("sys.stdout", io.StringIO()):
            res = LS.run(LS.main.__globals__["argparse"].Namespace(log=log, adapter=adapter, since=1796007000,
                                                                    csv=None, json=None))
        allc = res["categories"]["all"]
        self.assertGreater(allc["n"], 50)
        self.assertLess(res["pair_mismatches"], allc["n"] * 0.05)
        self.assertTrue(70 < allc["hit_pct_mean"] < 95)
        self.assertTrue(0.2 < res["prefill_fit"]["b"] < 0.45)
        self.assertTrue(0.5 < res["prefill_fit"]["a"] < 2.0)


def make_db(path: Path):
    con = sqlite3.connect(path)
    con.executescript("""
        create table sessions (id text primary key, model text, model_config text, system_prompt text,
                               system_prompt_hash text, started_at real);
        create table system_prompts (hash text primary key, prompt text not null);
        create table messages (id integer primary key autoincrement, session_id text, role text, content text,
                               tool_call_id text, tool_calls text, tool_name text, timestamp real,
                               finish_reason text, reasoning text, reasoning_content text, api_content text,
                               message_uid text);
    """)
    con.execute("insert into system_prompts values ('h1', 'SYSTEM PROMPT')")
    con.execute("insert into sessions values ('employee-t_abc', 'qm', ?, null, 'h1', 1.0)",
                (json.dumps({"reasoning_config": {"effort": "xhigh"}}),))

    def call(i):
        return json.dumps([{"id": f"call_{i}", "call_id": f"call_{i}", "response_item_id": "fc",
                            "type": "function", "function": {"name": "lesen", "arguments": "{\"x\": 1}"}}])
    rows = [  # (role, content, tool_call_id, tool_calls, tool_name, ts, reasoning, uid)
        ("user", "BRIEF", None, None, None, 10, None, "u1"),
        ("assistant", "eins", None, call(1), None, 20, "denk1", "a1"),
        ("tool", "res1", "call_1", None, "lesen", 21, None, "t1"),
        ("assistant", "zwei", None, call(2), None, 30, "denk2", "a2"),
        ("tool", "res2", "call_2", None, "lesen", 31, None, "t2"),
        # compaction: the brief again (copy), the summary (new, after a copy), carried-over turn 2, the notes
        ("user", "BRIEF", None, None, None, 10, None, "u1"),
        ("assistant", "ZUSAMMENFASSUNG", None, None, None, 40, None, "s1"),
        ("assistant", "zwei", None, call(2), None, 30, "denk2", "a2"),
        ("tool", "res2 (gekuerzt)", "call_2", None, "lesen", 31, None, "t2"),
        ("user", "[notes]", None, None, None, 40, None, "n1"),
        ("assistant", "drei", None, call(3), None, 50, "denk3", "a3"),
        ("tool", "res3", "call_3", None, "lesen", 51, None, "t3"),
        ("assistant", "fertig", None, None, None, 60, "denk4", "a4"),
    ]
    for r in rows:
        con.execute("insert into messages (session_id, role, content, tool_call_id, tool_calls, tool_name, "
                    "timestamp, reasoning_content, message_uid) values ('employee-t_abc',?,?,?,?,?,?,?,?)", r)
    con.commit()
    con.close()


def sse(ids, text, usage):
    lines = [{"choices": [{"delta": {"content": text}}]}]
    lines += [{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": i, "function": {"name": "lesen"}}]}}]}
              for i in ids]
    lines.append({"choices": [{"delta": {}, "finish_reason": "tool_calls" if ids else "stop"}],
                  "timings": {"prompt_ms": 5.0, "predicted_ms": 50.0}})
    lines.append({"choices": [], "usage": usage})
    return base64.b64encode(("".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n")
                            .encode()).decode()


class Build(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        make_db(self.tmp / "state.db")

    def build(self, *extra):
        out = self.tmp / "out"
        with unittest.mock.patch("sys.stdout", io.StringIO()), unittest.mock.patch("sys.stderr", io.StringIO()):
            rc = LB.main(["--db", str(self.tmp / "state.db"), "--out", str(out), *extra])
        return rc, out

    def test_rebuild_epochs_and_requests(self):
        rows = [dict(r) for r in LB.messages_of(LB.open_db(self.tmp / "state.db", self.tmp), "employee-t_abc")]
        calls, other = LB.rebuild(rows)
        self.assertEqual([c["row"]["content"] for c in calls], ["eins", "zwei", "drei", "fertig"])
        self.assertEqual([c["epoch"] for c in calls], [0, 0, 1, 1])
        self.assertEqual([o["row"]["content"] for o in other], ["ZUSAMMENFASSUNG"])
        rc, out = self.build()
        self.assertEqual(rc, 0)
        idx = [json.loads(x) for x in (out / "index.jsonl").read_text().splitlines()]
        bodies = [json.loads((out / x["file"]).read_text()) for x in idx]
        self.assertEqual(len(bodies), 4)
        b3 = bodies[2]
        self.assertEqual(b3["messages"][0], {"role": "system", "content": "SYSTEM PROMPT"})
        # after the compaction: brief, summary + carried-over turn as one assistant message, its tool, notes
        self.assertEqual([m["role"] for m in b3["messages"]], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(b3["messages"][2]["content"], "ZUSAMMENFASSUNG\n\nzwei")
        self.assertEqual(b3["messages"][2]["tool_calls"][0], {"id": "call_2", "type": "function", "function": {
            "name": "lesen", "arguments": "{\"x\": 1}"}})
        self.assertEqual(b3["messages"][2]["reasoning_content"], "denk2")
        self.assertEqual(b3["messages"][3]["content"], "res2 (gekuerzt)")
        self.assertEqual(b3["reasoning_effort"], "xhigh")
        self.assertEqual(b3["tools"][0]["function"]["name"], "lesen")               # a stub
        self.assertEqual([x["join"] for x in idx], ["estimated"] * 4)
        self.assertEqual(idx[0]["cached"], 0)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)
        for f in out.iterdir():
            self.assertEqual(stat.S_IMODE(f.stat().st_mode), 0o600, f.name)
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual((m["requests"], m["tools"], m["not_rebuilt"]["summary_rows"]), (4, "stub", 1))
        with self.assertRaises(SystemExit):                 # (a set is written into a new directory)
            self.build()

    def test_receipts_join_tools_and_leftovers(self):
        rec = self.tmp / "receipts"
        rec.mkdir()
        usage = lambda pt, c, ct: {"prompt_tokens": pt, "completion_tokens": ct,  # noqa: E731
                                   "prompt_tokens_details": {"cached_tokens": c}}
        items = [(["call_1"], "eins", usage(100, 0, 11)), (["call_2"], "zwei", usage(150, 120, 22)),
                 (["call_3"], "drei", usage(130, 20, 33)), ([], "fertig", usage(160, 140, 44)),
                 ([], "ein bild", usage(900, 0, 55))]                        # (a vision call: no row)
        for k, (ids, text, u) in enumerate(items):
            (rec / f"r{k}.json").write_text(json.dumps({"job_id": "t_abc", "status": 200, "attempt": 1,
                                                        "duration_seconds": 2.0 + k, "body": sse(ids, text, u)}))
        (rec / "other.json").write_text(json.dumps({"job_id": "t_zzz", "status": 200, "body": ""}))
        tools = self.tmp / "tools.json"
        tools.write_text(json.dumps({"tools": [{"type": "function", "function": {"name": "echt"}}]}))
        rc, out = self.build("--receipts", str(rec), "--tools", str(tools), "--model", "ling")
        idx = [json.loads(x) for x in (out / "index.jsonl").read_text().splitlines()]
        self.assertEqual([x["completion_tokens"] for x in idx], [11, 22, 33, 44])
        self.assertEqual([x["cached"] for x in idx], [0, 120, 20, 140])
        self.assertTrue(all(x["join"].startswith("receipt:") for x in idx))
        self.assertEqual(idx[0]["prompt_ms"], 5.0)
        b = json.loads((out / idx[0]["file"]).read_text())
        self.assertEqual((b["model"], b["max_tokens"], b["tools"][0]["function"]["name"]), ("ling", 11, "echt"))
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual(m["not_rebuilt"]["receipts"], 1)
        self.assertEqual(m["not_rebuilt"]["receipt_completion_tokens"], 55)
        self.assertEqual(m["joins"], {"receipt": 4})
        # the set replays: categories from the joined cache state
        recs = LR.load_recording(out)
        self.assertEqual([LR.category(json.loads(r["path"].read_text()), r["meta"]["cached"]) for r in recs],
                         ["cold", "warm-main", "warm-main", "warm-main"])

    def test_adapter_join(self):
        ad = self.tmp / "adapter.jsonl"
        lines = [{"kind": "chat", "ts": 19.5, "messages": 2, "duration_s": 9, "finish_reasons": ["tool_calls"],
                  "usage": {"prompt_tokens": 70, "completion_tokens": 7}},
                 {"kind": "chat", "ts": 29.9, "messages": 4, "duration_s": 9,
                  "usage": {"prompt_tokens": 90, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 77}}},
                 {"kind": "chat", "ts": 49.0, "messages": 5, "duration_s": 9, "usage": {"completion_tokens": 9}},
                 {"kind": "tokenize", "ts": 59.0}]
        ad.write_text("\n".join(json.dumps(x) for x in lines))
        _, out = self.build("--adapter", str(ad))
        idx = [json.loads(x) for x in (out / "index.jsonl").read_text().splitlines()]
        self.assertEqual([x["join"] for x in idx], ["adapter", "adapter", "adapter", "estimated"])
        self.assertEqual([x["completion_tokens"] for x in idx[:3]], [7, 8, 9])
        self.assertEqual(idx[1]["cached"], 77)


if __name__ == "__main__":
    unittest.main()
