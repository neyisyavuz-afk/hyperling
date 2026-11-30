"""serve/test_ling_as_written.py - Ling-3.2-air: the history in the model's own ids (MAYA_LING_AS_WRITTEN).

At temperature 1.0 Ling often writes a text in other ids than its tokenizer gives that text (`\\n -(` as `\\n `+`-(`,
a word in two pieces).  The next request renders the history again and tokenizes it the canonical way, so the prompt
left the engine's session at the first such id and the engine read the whole previous answer again (E02 of the ABC
run: 26 of 68 turns, ~133k tokens).  With MAYA_LING_AS_WRITTEN=1 the server puts the engine's own ids back where the
new prompt holds a remembered answer's text byte for byte (Service._as_written_ling); a textual difference is never
bridged, only reported.

- the server's whole path (prepare -> run with a scripted engine -> the client's message -> the next prepare):
  reasoning + two tool calls (a string and an object argument), written in non-canonical ids -> the next prompt
  starts with the engine's prompt + answer, its text is the canonical render's byte for byte;
- three turns in a row, each non-canonical: the third prompt still holds all of them in the engine's ids;
- a value the model left without its </arg_value> (part U, Fix A): the remembered ids are the REPAIRED ones
  (</arg_value> in front of `\\n<arg_key>`), the broken form never goes back;
- a textual difference (a newline before </think> the template strips; compact JSON the template re-spaces): the
  prompt as rendered, the log line names the byte offset;
- real Ling conversations (copies of a long agent run's state.db, if present): every answer's ids made non-canonical,
  the chained prompts - their text equals the canonical render's everywhere, their ids differ only inside answers;
- the option off: as before; "diag": the line only; Qwen's / GLM's templates: unchanged.

    python -m unittest serve.test_ling_as_written

Offline, no GPU.  Needs the model's tokenizer (MAYA_TEST_LING_TOKENIZER, default
~/maya-data/Ling-3.2-air-Maya-L/maya-ling/tokenizer); the real-conversation test also MAYA_TEST_LING_DB (a directory of
state.db copies, no default).  Without them those tests are skipped.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import random
import sqlite3
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, LingCallTokens, openai_to_messages  # noqa: E402
from serve.server import Service  # noqa: E402

TPL_PATH = ROOT / "tools" / "ling" / "chat_template.jinja"
TOK_DIR = Path(os.environ.get("MAYA_TEST_LING_TOKENIZER",
                              str(Path.home() / "maya-data" / "Ling-3.2-air-Maya-L" / "maya-ling" / "tokenizer")))
DB_DIR = Path(os.environ["MAYA_TEST_LING_DB"]) if os.environ.get("MAYA_TEST_LING_DB") else None

S = {"type": "string"}
TOOLS = [
    {"type": "function", "function": {"name": "datei_lesen", "description": "Datei lesen", "parameters": {
        "type": "object", "properties": {"pfad": S, "optionen": {"type": "object"}}, "required": ["pfad"]}}},
    {"type": "function", "function": {"name": "template_fill", "description": "Vorlage füllen", "parameters": {
        "type": "object", "properties": {"template": S, "fields": {"type": "object"}, "output": S}}}},
]
SYSTEM = {"role": "system", "content": "Du bist eine sorgfältige Bürokraft."}
USER = {"role": "user", "content": "Bitte lies die Rechnung und fülle die Mahnung aus."}

_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None and (TOK_DIR / "vocab.json").exists() and (TOK_DIR / "tokenizer.json").exists():
        import strata_tokenizer as ST
        _TOK = ST.Tokenizer.from_dir(TOK_DIR)
    return _TOK


class Splitter:
    """Non-canonical ids of the same text, as sampling writes them: an ordinary token whose bytes are two tokens of
    the vocabulary goes out as those two (every one that can, or a random share)."""

    def __init__(self, tok):
        sp = {i for i, t in enumerate(tok.token_types or []) if t in (3, 4)}
        self.tok, self.sp, self.by = tok, sp, {}
        for i in range(len(tok.tokens)):
            if i not in sp:
                try:
                    self.by.setdefault(tok.token_bytes(i), i)
                except (KeyError, IndexError):
                    pass

    def split(self, ids, share=1.0, rng=None):
        out, n = [], 0
        for t in ids:
            pair = None
            if t not in self.sp and (rng is None or rng.random() < share):
                b = self.tok.token_bytes(t)
                for i in range(1, len(b)):
                    x, y = self.by.get(b[:i]), self.by.get(b[i:])
                    if x is not None and y is not None:
                        pair = [x, y]
                        break
            if pair:
                out += pair
                n += 1
            else:
                out.append(t)
        return out, n


class Scripted:
    """The engine: each generate() yields the next scripted answer (ids, ending at <|role_end|>)."""

    def __init__(self, tok):
        self.tok, self.max_context, self.answers, self.prompts = tok, 262144, [], []
        self.info = {"engine": "ling", "engine_kind": "ling"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from self.answers.pop(0)[:max_new]


def turn(svc, messages, answer_ids):
    """One request through the server: prepare, run with `answer_ids` as the engine's answer.  -> (prompt ids, the
    assistant message the client stores from the events, the server's lines)."""
    svc.engine.answers.append(list(answer_ids))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        m, t, kw = openai_to_messages({"messages": messages, "tools": TOOLS})
        ids, thinking, max_new = svc.prepare(m, t, kw, 4000)
        events = [x for k, x in svc.run(ids, thinking, t, max_new, {}, threading.Event()) if k == "event"]
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [e.call for e in events if e.kind == "tool_call"]
    msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if calls:
        msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {
            "name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}} for c in calls]
    return ids, msg, out.getvalue()


def results(msg, text="ok"):
    return [{"role": "tool", "tool_call_id": c["id"], "content": f"{text} {i}"}
            for i, c in enumerate(msg.get("tool_calls") or [])]


ANSWER = ("Ich lese zuerst die Rechnung RE-2026-6673 (Familie Knopp), dann fülle ich die Mahnung - Stufe 2, "
          "Fälligkeit 14.11.2026, Betrag 1.284,50 €.</think>Ich lese die Rechnung und prüfe die Felder.\n"
          "<tool_call>datei_lesen\n<arg_key>pfad</arg_key>\n<arg_value>working/rechnungen/RE-2026-6673.txt</arg_value>"
          "\n</tool_call>\n<tool_call>template_fill\n<arg_key>template</arg_key>\n<arg_value>mahnung_stufe2.docx"
          "</arg_value>\n<arg_key>fields</arg_key>\n<arg_value>{\"empfaenger\": {\"name\": \"Familie Knopp\", "
          "\"ort\": \"Würzburg\"}, \"posten\": [\"RE-2026-6673\", 1284.5]}</arg_value>\n</tool_call><|role_end|>")


@unittest.skipIf(tokenizer() is None, "Ling tokenizer not found (MAYA_TEST_LING_TOKENIZER)")
class LingAsWritten(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        cls.split = Splitter(cls.tok)
        cls.sp = cls.tok.special_tokens

    def svc(self):
        return Service(Scripted(self.tok), self.tok, ChatTemplate(TPL_PATH))

    def ids(self, text):
        return self.tok.encode(text, parse_special=True)

    def text(self, ids):
        return b"".join(self.tok.token_bytes(t) for t in ids)

    def test_own_ids_go_back_in_the_history(self):
        own, n = self.split.split(self.ids(ANSWER))
        self.assertGreater(n, 20)                                     # (the premise: other ids, the same text)
        self.assertEqual(self.text(own), self.text(self.ids(ANSWER)))
        for mode, used in (("1", True), ("diag", False), ("", False)):
            with self.subTest(mode=mode), mock.patch.dict(os.environ, {"MAYA_LING_AS_WRITTEN": mode}):
                svc = self.svc()
                p1, a1, _ = turn(svc, [SYSTEM, USER], own)
                self.assertEqual([c["function"]["name"] for c in a1["tool_calls"]], ["datei_lesen", "template_fill"])
                hist = [SYSTEM, USER, a1] + results(a1)
                m, t, kw = openai_to_messages({"messages": hist, "tools": TOOLS})
                canon = svc.render_ids(m, t, kw)
                p2, _, said = turn(svc, hist, self.ids("Fertig.</think>Erledigt.<|role_end|>"))
                self.assertEqual(self.text(p2), self.text(canon))     # the text the model reads: the same
                self.assertNotEqual(canon[:len(p1) + len(own)], p1 + own)
                if used:
                    self.assertEqual(p2[:len(p1) + len(own)], p1 + own)   # the engine goes on from all of it
                    self.assertEqual(p2[len(p1) + len(own):], canon[len(canon) - (len(p2) - len(p1) - len(own)):])
                    self.assertIn("as_written: hit - the previous answer in the model's own ids", said)
                else:
                    self.assertEqual(p2, canon)
                    if mode == "diag":
                        self.assertIn("as_written (diag): hit", said)
                    else:
                        self.assertNotIn("as_written", said)
                        self.assertFalse(getattr(svc, "_written", None))

    def test_canonical_answer_is_a_hit_with_the_same_ids(self):
        with mock.patch.dict(os.environ, {"MAYA_LING_AS_WRITTEN": "1"}):
            svc = self.svc()
            canon_answer = self.ids(ANSWER)
            p1, a1, _ = turn(svc, [SYSTEM, USER], canon_answer)
            p2, _, said = turn(svc, [SYSTEM, USER, a1] + results(a1), self.ids("Gut.</think>Ok.<|role_end|>"))
            self.assertEqual(p2[:len(p1) + len(canon_answer)], p1 + canon_answer)
            self.assertIn("hit - the previous answer as rendered", said)

    def test_three_turns_in_a_row_keep_every_answer_in_own_ids(self):
        rng = random.Random(7)
        with mock.patch.dict(os.environ, {"MAYA_LING_AS_WRITTEN": "1"}):
            svc = self.svc()
            hist, prompts, answers = [SYSTEM, USER], [], []
            for i in range(4):
                text = (f"Schritt {i}: ich prüfe Posten {i} - Würzburg, Größe {i * 7}.</think>"
                        f"<tool_call>datei_lesen\n<arg_key>pfad</arg_key>\n<arg_value>a/{i}.txt</arg_value>\n"
                        "</tool_call><|role_end|>")
                own, n = self.split.split(self.ids(text), 0.5, rng)
                self.assertGreater(n, 0)
                p, msg, said = turn(svc, hist, own)
                if i:
                    self.assertIn("hit - the previous answer in the model's own ids", said)
                    self.assertEqual(p[:len(prompts[-1]) + len(answers[-1])], prompts[-1] + answers[-1])
                prompts.append(p)
                answers.append(own)
                hist = hist + [msg] + results(msg, f"Inhalt {i}")
            for a in answers[:-1]:                                    # every earlier answer still in its own ids
                self.assertTrue(any(prompts[-1][j:j + len(a)] == a for j in range(len(prompts[-1]))))

    def test_repaired_value_goes_back_repaired(self):
        """part U, Fix A: the model wrote `}}\\n<arg_key>` (no </arg_value>); the client got separate arguments and the
        next history renders `}}</arg_value>\\n<arg_key>` - the remembered ids must be that repaired form."""
        broken = ("Ich fülle die Vorlage.</think><tool_call>template_fill\n<arg_key>template</arg_key>\n<arg_value>"
                  "mahnung.docx</arg_value>\n<arg_key>fields</arg_key>\n<arg_value>{\"nr\": {\"belegnummer\": "
                  "{\"belegart\": \"Mahnung\"}}}\n<arg_key>output</arg_key>\n<arg_value>working/m1.docx</arg_value>\n"
                  "</tool_call><|role_end|>")
        own, _ = self.split.split(self.ids(broken))
        val, val_end = self.sp["<arg_value>"], self.sp["</arg_value>"]
        self.assertEqual(own.count(val) - own.count(val_end), 1)      # (the premise: one value left open)
        with mock.patch.dict(os.environ, {"MAYA_LING_AS_WRITTEN": "1"}):
            svc = self.svc()
            p1, a1, said1 = turn(svc, [SYSTEM, USER], own)
            self.assertIn("had no </arg_value>", said1)
            self.assertEqual(json.loads(a1["tool_calls"][0]["function"]["arguments"]),
                             {"template": "mahnung.docx", "fields": {"nr": {"belegnummer": {"belegart": "Mahnung"}}},
                              "output": "working/m1.docx"})
            remembered = svc._written[0][1][len(p1):]
            self.assertEqual(remembered.count(val), remembered.count(val_end))   # never the broken form
            fixed = LingCallTokens(self.sp).repaired_ids(own, self.tok.token_bytes)
            self.assertEqual(remembered, fixed)
            self.assertIn('"Mahnung"}}}</arg_value>\n<arg_key>output', self.text(fixed).decode())
            hist = [SYSTEM, USER, a1] + results(a1)
            m, t, kw = openai_to_messages({"messages": hist, "tools": TOOLS})
            canon = svc.render_ids(m, t, kw)
            p2, _, said = turn(svc, hist, self.ids("Gut.</think>Ok.<|role_end|>"))
            self.assertIn("as_written: hit", said)
            self.assertEqual(p2[:len(p1) + len(fixed)], p1 + fixed)
            self.assertEqual(self.text(p2), self.text(canon))
            self.assertNotIn(b"}}}\n<arg_key>", self.text(p2))

    def test_repaired_ids_match_the_detokenizers_text(self):
        """repaired_ids is the token form of LingCallTokens.push: the same text, for the real leaked calls of P05."""
        from serve.server import LingDetokenizer
        cases = json.loads((ROOT / "serve" / "fixtures" / "ling_argkey_p05.json").read_text(encoding="utf-8"))
        for c in cases:
            with self.subTest(msg=c["msg"]):
                text = "<tool_call>" + c["name"] + "".join(
                    f"\n<arg_key>{k}</arg_key>\n<arg_value>"
                    f"{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}</arg_value>"
                    for k, v in c["arguments"].items()) + "\n</tool_call>"
                ids = self.ids(text)
                det = LingDetokenizer(self.tok)
                pushed = "".join(det.push(t) for t in ids) + det.calls.flush()
                fixed = LingCallTokens(self.sp).repaired_ids(ids, self.tok.token_bytes)
                self.assertEqual(self.text(fixed).decode(), pushed)
                self.assertGreater(len(fixed), len(ids))

    def test_textual_difference_is_not_bridged(self):
        variants = {
            # the reasoning's newline before </think>: the template writes reasoning.strip('\n')
            "newline before </think>": ANSWER.replace("€.</think>", "€.\n</think>"),
            # compact JSON: the template writes the object with tojson's spacing
            "compact JSON": ANSWER.replace('{"empfaenger": {"name": "Familie Knopp", "ort": "Würzburg"}, "posten": '
                                           '["RE-2026-6673", 1284.5]}',
                                           '{"empfaenger":{"name":"Familie Knopp","ort":"Würzburg"},"posten":'
                                           '["RE-2026-6673",1284.5]}'),
        }
        for name, text in variants.items():
            with self.subTest(name), mock.patch.dict(os.environ, {"MAYA_LING_AS_WRITTEN": "1"}):
                self.assertNotEqual(text, ANSWER)
                own, _ = self.split.split(self.ids(text))
                svc = self.svc()
                p1, a1, _ = turn(svc, [SYSTEM, USER], own)
                hist = [SYSTEM, USER, a1] + results(a1)
                m, t, kw = openai_to_messages({"messages": hist, "tools": TOOLS})
                canon = svc.render_ids(m, t, kw)
                p2, _, said = turn(svc, hist, self.ids("Gut.</think>Ok.<|role_end|>"))
                self.assertEqual(p2, canon)                           # the prompt as rendered
                self.assertIn("as_written: byte-diff at offset", said)
                self.assertIn("(the text differs)", said)

    def test_other_conversation_is_no_memo(self):
        with mock.patch.dict(os.environ, {"MAYA_LING_AS_WRITTEN": "1"}):
            svc = self.svc()
            _, a1, _ = turn(svc, [SYSTEM, USER], self.split.split(self.ids(ANSWER))[0])
            other = [SYSTEM, {"role": "user", "content": "Etwas ganz anderes."}]
            m, t, kw = openai_to_messages({"messages": other, "tools": TOOLS})
            canon = svc.render_ids(m, t, kw)
            p, _, said = turn(svc, other, self.ids("Gut.</think>Ok.<|role_end|>"))
            self.assertEqual(p[:len(canon)], canon)
            self.assertIn("as_written: no memo (1 remembered", said)


@unittest.skipIf(tokenizer() is None, "Ling tokenizer not found (MAYA_TEST_LING_TOKENIZER)")
class OtherTemplatesUnchanged(unittest.TestCase):
    def test_qwen_and_glm_unchanged_with_the_option_on(self):
        from serve.server import MockEngine
        from serve.test_prompt_memo import MODELS, make_tokenizer
        with mock.patch.dict(os.environ, {"MAYA_LING_AS_WRITTEN": "1"}):
            for model in ("qwen", "glm5"):
                with self.subTest(model):
                    path, pre, control, user = MODELS[model]
                    tok = make_tokenizer(pre, control, user)
                    svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / path))
                    self.assertFalse(svc.template.ling)
                    end = tok.encode("<|im_end|>" if model == "qwen" else "<|user|>", parse_special=True)
                    u1 = {"role": "user", "content": "Read the file and tell me."}
                    a1 = {"role": "assistant", "content": "The quick brown fox.", "reasoning_content": "Read it.\n"}
                    ids = svc.render_ids(*openai_to_messages({"messages": [u1]}))
                    own = [i for ch in "Read it.\n" for i in tok.encode(ch)] + \
                        tok.encode("</think>", parse_special=True) + tok.encode("\n\n") + \
                        [i for ch in "The quick brown fox." for i in tok.encode(ch)] + end
                    svc._note_written(ids, own, None)
                    canon = svc.render_ids(*openai_to_messages(
                        {"messages": [u1, a1, {"role": "user", "content": "And then?"}]}))
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        got = svc._as_written(canon)
                    self.assertNotIn("as_written", out.getvalue())     # (no Ling line)
                    self.assertEqual(got, svc._as_written_ids(canon))   # Qwen's own path, as before
                    if model == "glm5":
                        self.assertFalse(getattr(svc, "_written", None))
                        self.assertEqual(got, canon)


def conversations():
    """Real Ling conversations of a long agent run (state.db copies): each session's active messages in OpenAI's form, cut
    at the first user message after the first (a compaction's summary starts a new history)."""
    out = {}
    if DB_DIR is None or not DB_DIR.is_dir():
        return out
    for db in sorted(DB_DIR.glob("*/state.db")):
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = con.execute("select role, content, tool_calls, tool_call_id, reasoning_content from messages "
                           "where active = 1 order by id").fetchall()
        con.close()
        msgs = [SYSTEM]
        for role, content, calls, call_id, reasoning in rows:
            if role == "user":
                if len(msgs) > 1:
                    break
                msgs.append({"role": "user", "content": content or ""})
            elif role == "assistant":
                m = {"role": "assistant", "content": content or "", "reasoning_content": reasoning or ""}
                calls = json.loads(calls) if calls else []
                if calls:
                    m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                        "name": c["function"]["name"], "arguments": c["function"]["arguments"]}} for c in calls]
                msgs.append(m)
            elif role == "tool":
                msgs.append({"role": "tool", "tool_call_id": call_id, "content": content or ""})
        out[db.parent.name] = msgs
    return out


@unittest.skipIf(tokenizer() is None, "Ling tokenizer not found (MAYA_TEST_LING_TOKENIZER)")
class RealConversations(unittest.TestCase):
    """The prompts of a real job's turns, chained as the server sends them: each answer's canonical ids made
    non-canonical (a random share of its tokens split, as sampling writes them) and remembered; the next prompt
    goes through _as_written.  Its text must be the canonical render's everywhere, its ids the canonical ones
    outside the answers, the engine's inside them - and the whole previous prompt + answer its prefix."""

    TURNS = int(os.environ.get("MAYA_TEST_LING_TURNS", "12"))

    def test_chained_prompts(self):
        convs = conversations()
        if not convs:
            self.skipTest(f"no state.db copies under {DB_DIR} (MAYA_TEST_LING_DB)")
        tok, split, rng = tokenizer(), Splitter(tokenizer()), random.Random(30)
        role_end = tok.special_tokens["<|role_end|>"]
        checked = 0
        with mock.patch.dict(os.environ, {"MAYA_LING_AS_WRITTEN": "1"}):
            for name, msgs in convs.items():
                svc = Service(Scripted(tok), tok, ChatTemplate(TPL_PATH))
                turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"][:self.TURNS]
                prev = None
                for i in turns:
                    m, t, kw = openai_to_messages({"messages": msgs[:i], "tools": TOOLS})
                    canon = svc.render_ids(m, t, kw)
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        prompt = svc._as_written(canon)
                    with self.subTest(job=name, msg=i):
                        self.assertEqual(tok.decode(prompt), tok.decode(canon))
                        if prev is not None:
                            self.assertEqual(prompt[:len(prev)], prev, out.getvalue())
                            self.assertIn("as_written: hit", out.getvalue())
                        # outside the answers the ids are the canonical ones: the tail after the last answer
                        if prev is not None:
                            k = len(prev)
                            self.assertEqual(prompt[k:], canon[len(canon) - (len(prompt) - k):])
                    # the canonical answer: the render of this turn closed, after the prompt
                    m2, t2, kw2 = openai_to_messages({"messages": msgs[:i + 1], "tools": TOOLS})
                    full = svc.render_ids(m2, t2, {**kw2, "add_generation_prompt": False})
                    self.assertEqual(full[:len(canon)], canon, f"{name} {i}: the render is no prefix")
                    answer = full[len(canon):]
                    self.assertEqual(answer[-1], role_end)
                    own, _ = split.split(answer, 0.3, rng)
                    svc._note_written(prompt, own, None)
                    prev = prompt + own
                    checked += 1
        self.assertGreater(checked, 10)


if __name__ == "__main__":
    unittest.main()
