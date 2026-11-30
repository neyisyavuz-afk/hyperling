"""serve/test_req_dump.py - MAYA_REQ_DUMP, a request recorder (part Z): off by default, files 0600 in a
0700 directory, no credential in a body, one index line per answered request - and the server with it unset is
unchanged.  Mock engine only (no GPU).

    python -m unittest serve.test_req_dump -v
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
import unittest.mock
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import req_dump  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


class Unit(unittest.TestCase):
    def setUp(self):
        req_dump._DUMPS.clear()
        self.tmp = Path(tempfile.mkdtemp())

    def test_off_unless_set(self):
        for env in ({}, {"MAYA_REQ_DUMP": ""}, {"MAYA_REQ_DUMP": "0"}, {"MAYA_REQ_DUMP": "off"}):
            with self.subTest(env=env):
                self.assertIsNone(req_dump.dump_dir(env))
                self.assertIsNone(req_dump.begin(b'{"messages": []}', env))
        self.assertEqual(req_dump.dump_dir({"MAYA_REQ_DUMP": str(self.tmp / "d")}), self.tmp / "d")
        self.assertFalse((self.tmp / "d").exists())

    def test_files_modes_and_index(self):
        d = self.tmp / "rec"
        env = {"MAYA_REQ_DUMP": str(d)}
        raw = b'{"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}'
        rec = req_dump.begin(raw, env)
        self.assertIsNotNone(rec)
        last = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 7}},
                "timings": {"prompt_ms": 3.5, "predicted_ms": 40.0}}
        out = list(rec.chunks(iter([{"choices": [{"delta": {"content": "x"}}]}, None, last])))
        self.assertEqual(len(out), 3)                       # every chunk passed on, unchanged
        self.assertIs(out[2], last)
        files = sorted(d.glob("*.json"))
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].name.startswith("000001-"))
        self.assertEqual(files[0].read_bytes(), raw)        # the body as it arrived
        self.assertEqual(mode(d), 0o700)
        self.assertEqual(mode(files[0]), 0o600)
        self.assertEqual(mode(d / "index.jsonl"), 0o600)
        line = json.loads((d / "index.jsonl").read_text().strip())
        self.assertEqual(line["file"], files[0].name)
        self.assertEqual((line["prompt_tokens"], line["cached"], line["completion_tokens"], line["finish"]),
                         (12, 7, 5, "stop"))
        self.assertEqual((line["prompt_ms"], line["predicted_ms"]), (3.5, 40.0))
        for k in ("ts", "duration_s"):
            self.assertIn(k, line)

    def test_numbering_continues_and_open_dir_is_tightened(self):
        d = self.tmp / "rec"
        d.mkdir(mode=0o755)
        os.chmod(d, 0o755)
        (d / "000007-1.000.json").write_text("{}")
        rec = req_dump.begin(b'{"a": 1}', {"MAYA_REQ_DUMP": str(d)})
        self.assertTrue(rec.path.name.startswith("000008-"))
        self.assertEqual(mode(d), 0o700)

    def test_no_credentials_in_the_body(self):
        raw = json.dumps({"model": "m", "api_key": "sk-secret", "extra_headers": {"Authorization": "Bearer x"},
                          "client_secret": "y", "max_tokens": 3,
                          "tools": [{"type": "function", "function": {"name": "login", "parameters": {
                              "type": "object", "properties": {"password": {"type": "string"}}}}}],
                          "messages": [{"role": "user", "content": "my api_key is in the text"}]}).encode()
        rec = req_dump.begin(raw, {"MAYA_REQ_DUMP": str(self.tmp / "r")})
        body = json.loads(rec.path.read_text())
        for k in ("api_key", "extra_headers", "client_secret"):
            self.assertNotIn(k, body)
        self.assertNotIn(b"sk-secret", rec.path.read_bytes())
        self.assertEqual(body["max_tokens"], 3)
        # (below the top level is the prompt itself: a tool's parameter named password stays)
        self.assertIn("password", body["tools"][0]["function"]["parameters"]["properties"])
        self.assertEqual(body["messages"][0]["content"], "my api_key is in the text")

    def test_a_disconnect_still_gets_its_line(self):
        d = self.tmp / "r"
        rec = req_dump.begin(b'{"x": 1}', {"MAYA_REQ_DUMP": str(d)})
        gen = rec.chunks(iter([{"choices": []}, {"choices": []}]))
        next(gen)
        gen.close()
        line = json.loads((d / "index.jsonl").read_text())
        self.assertEqual(line["finish"], "disconnect")


class ServerHook(unittest.TestCase):
    """The real server with the mock engine: recorded with the variable, untouched without it."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "</think>\n\nhello there", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        req_dump._DUMPS.clear()

    def post(self, body: bytes, headers=None):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()

    def test_recorded_stream_and_plain(self):
        d = Path(tempfile.mkdtemp()) / "rec"
        plain = json.dumps({"model": "m", "messages": [{"role": "user", "content": "one"}], "max_tokens": 8}).encode()
        streamed = json.dumps({"model": "m", "messages": [{"role": "user", "content": "two"}], "max_tokens": 8,
                               "stream": True}).encode()
        with unittest.mock.patch.dict(os.environ, {"MAYA_REQ_DUMP": str(d)}):
            s1, b1 = self.post(plain, {"Authorization": "Bearer top-secret"})
            s2, b2 = self.post(streamed)
        self.assertEqual((s1, s2), (200, 200))
        u = json.loads(b1)["usage"]
        files = sorted(d.glob("*.json"))
        self.assertEqual([f.read_bytes() for f in files], [plain, streamed])
        for f in [*files, d / "index.jsonl"]:
            self.assertEqual(mode(f), 0o600)
            self.assertNotIn(b"top-secret", f.read_bytes())
        lines = [json.loads(x) for x in (d / "index.jsonl").read_text().splitlines()]
        self.assertEqual([x["file"] for x in lines], [f.name for f in files])
        self.assertEqual(lines[0]["prompt_tokens"], u["prompt_tokens"])
        self.assertEqual(lines[0]["completion_tokens"], u["completion_tokens"])
        self.assertTrue(all(x["completion_tokens"] and x["finish"] in ("stop", "length") for x in lines))
        self.assertIn(b"data: [DONE]", b2)

    def test_unset_writes_nothing(self):
        d = Path(tempfile.mkdtemp())
        env = {k: v for k, v in os.environ.items() if k != "MAYA_REQ_DUMP"}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            s, b = self.post(json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}],
                                         "max_tokens": 4}).encode())
        self.assertEqual(s, 200)
        self.assertIn("usage", json.loads(b))
        self.assertEqual(list(d.iterdir()), [])
        self.assertEqual(req_dump._DUMPS, {})


if __name__ == "__main__":
    unittest.main()
