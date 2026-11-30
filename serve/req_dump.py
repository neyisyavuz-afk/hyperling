"""serve/req_dump.py - MAYA_REQ_DUMP: a request recorder for /v1/chat/completions (part Z).

Off unless MAYA_REQ_DUMP names a directory.  Set, every chat request is kept there for a replay
(tools/ling_replay.py) against another build or configuration:

    <dir>/000001-1796013212.873.json   the request body exactly as it arrived (raw bytes)
    <dir>/index.jsonl                 one line per request that got an answer:
                                      {"ts": <start, epoch>, "file": "000001-...json",
                                       "prompt_tokens": .., "cached": .., "completion_tokens": ..,
                                       "finish": "..", "duration_s": .., "prompt_ms": .., "predicted_ms": ..}

The directory is made (or tightened to) 0700 and every file is created 0600: a request body holds the whole
conversation.  Only synthetic or scrubbed traffic belongs in a recording - the product never sets the variable,
nothing here starts unless it is set, and with it unset the server behaves exactly as before (no recorder is
built, no file is touched).

No credential is kept: the HTTP headers (Authorization, x-api-key) are never written, and a top-level body field that names
a secret (api_key, authorization, password, secret, access_token, ... - see SECRET_KEYS) is dropped before the
body is written (the body is then re-serialized; otherwise its bytes are kept as they arrived).

A request that fails before its answer starts (a malformed body, a 400) keeps its .json and gets no index line:
the raw request is still worth replaying, and the tools report it as unreplayable rather than inventing a result.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

INDEX = "index.jsonl"
OFF = ("", "0", "off", "no", "false", "none")
_SEQ = re.compile(r"^(\d+)-")
_LOCK = threading.Lock()
SECRET_KEYS = frozenset(("api_key", "apikey", "api-key", "x-api-key", "authorization", "auth", "password",
                         "passwd", "secret", "client_secret", "access_token", "auth_token", "bearer",
                         "refresh_token", "id_token", "session_token", "credentials"))


def _secretish(key) -> bool:
    k = str(key).strip().lower()
    return k in SECRET_KEYS or "password" in k or "secret" in k or k.endswith("api_key") or k.endswith("_token")


def scrub(raw: bytes) -> bytes:
    """The body without a top-level field that names a credential, and without headers a client put into the body
    (`headers` / `extra_headers`); unchanged bytes when there is none.  Only the top level: deeper down are the
    conversation and the tool schemas, whose words (a tool parameter called `password`) are the prompt itself."""
    try:
        body = json.loads(raw)
    except ValueError:
        return raw                          # (not JSON: the server answers it with a 400; kept for the record)
    if not isinstance(body, dict):
        return raw
    drop = [k for k in body if _secretish(k) or str(k).lower() in ("headers", "extra_headers")]
    if not drop:
        return raw
    for k in drop:
        del body[k]
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def dump_dir(env=None) -> Path | None:
    """The directory MAYA_REQ_DUMP names, or None (off, or unset - the default)."""
    v = str((env if env is not None else os.environ).get("MAYA_REQ_DUMP", "") or "").strip()
    if v.lower() in OFF:
        return None
    return Path(v).expanduser()


class Dump:
    """One directory's files: the raw bodies (numbered in arrival order) and the index of answers."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if root.stat().st_mode & 0o077:
            os.chmod(root, 0o700)          # (a directory that was there with group/other rights is tightened)
        self.seq = self._last_seq()

    def _last_seq(self) -> int:
        n = 0
        for p in self.root.iterdir():
            m = _SEQ.match(p.name)
            if m and p.suffix == ".json":
                n = max(n, int(m.group(1)))
        return n

    def write(self, raw: bytes, ts: float) -> "Record":
        """Keep one request's body; the record writes its line when the answer ends."""
        with self.lock:
            self.seq += 1
            seq = self.seq
        path = self.root / f"{seq:06d}-{ts:.3f}.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:         # (write all of it: a 10 MB body with images may come in pieces)
            fh.write(scrub(raw))
        return Record(self, path, ts)

    def line(self, fields: dict) -> None:
        with self.lock:
            fd = os.open(self.root / INDEX, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(fields, ensure_ascii=False) + "\n")


class Record:
    """One recorded request: its file is written at once, its index line when the answer ends (or fails)."""

    def __init__(self, dump: Dump, path: Path, ts: float):
        self.dump, self.path, self.ts = dump, path, ts
        self.started = time.monotonic()
        self.fields: dict = {}
        self.ending = None                 # "disconnect" / "error", when the answer never came
        self.closed = False
        self._lock = threading.Lock()

    def observe(self, item) -> None:
        """A stream chunk (or a whole non-streamed body): its usage and finish are the request's outcome."""
        if not isinstance(item, dict):
            return
        usage = item.get("usage")
        if not isinstance(usage, dict):
            return
        choice = (item.get("choices") or [{}])[0] or {}
        details = usage.get("prompt_tokens_details") or {}
        timings = item.get("timings") if isinstance(item.get("timings"), dict) else {}
        self.fields = {"prompt_tokens": usage.get("prompt_tokens"),
                       "cached": details.get("cached_tokens"),
                       "completion_tokens": usage.get("completion_tokens"),
                       "finish": choice.get("finish_reason"),
                       "prompt_ms": timings.get("prompt_ms"),
                       "predicted_ms": timings.get("predicted_ms")}

    def chunks(self, gen):
        """The answer's chunks, unchanged; the request's line is written when the generator ends."""
        try:
            for item in gen:
                self.observe(item)
                yield item
        except GeneratorExit:              # the client went away, or the server stopped the answer
            self.ending = self.ending or "disconnect"
            raise
        except BaseException:
            self.ending = self.ending or "error"
            raise
        finally:
            self.close()

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
        f = dict(self.fields)
        line = {"ts": round(self.ts, 3), "file": self.path.name,
                "prompt_tokens": f.get("prompt_tokens"),
                "cached": f.get("cached"),
                "completion_tokens": f.get("completion_tokens"),
                "finish": f.get("finish") or self.ending or "incomplete",
                "duration_s": round(time.monotonic() - self.started, 2),
                "prompt_ms": f.get("prompt_ms"), "predicted_ms": f.get("predicted_ms")}
        try:
            self.dump.line(line)
        except OSError as e:               # (a full disk must not fail the answer it measured)
            _warn(f"the line for {self.path.name} was not written ({e})")


_DUMPS: dict[str, Dump] = {}
_WARNED: set[str] = set()


def _warn(text: str) -> None:
    if text not in _WARNED:
        _WARNED.add(text)
        print(f"[maya] MAYA_REQ_DUMP: {text}", flush=True)


def begin(raw: bytes | None, env=None) -> Record | None:
    """Start a recording for this request (None: the option is off, or there is no body to keep)."""
    root = dump_dir(env)
    if root is None or not isinstance(raw, bytes) or not raw:
        return None
    try:
        with _LOCK:
            dump = _DUMPS.get(str(root))
            if dump is None:
                dump = Dump(root)
                _DUMPS[str(root)] = dump
        return dump.write(raw, time.time())
    except OSError as e:
        _warn(f"cannot record into {root} ({e}); this request is not recorded")
        return None
