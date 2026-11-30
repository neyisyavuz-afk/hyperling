"""serve/test_ling_call_tokens.py - Ling-3.2-air: a tool call value the model left without its </arg_value>.

Replays the five calls of a real agent job (Ling-3.2-air, 30.11.2026; fixtures/ling_argkey_p05.json holds the
arguments as the client stored them) through the server's token path: the model's text is rebuilt from the stored
arguments - each value as written, the leaked one with the next argument inside it, exactly the text the model wrote -
and tokenized with the model's own tokenizer, so every tag is the special id the engine emits.

- the plain Detokenizer reproduces the stored, broken arguments (the replay is the trace);
- LingDetokenizer (Service.new_detok, Ling's template only) gives separate, correct arguments;
- the streamed tool_args make the same JSON as the final call;
- "<arg_key>" as TEXT inside a string value stays data;
- every other model's template keeps the plain Detokenizer (bit-identical text).

    python -m unittest serve.test_ling_call_tokens

Offline, no GPU.  Needs the model's tokenizer (MAYA_TEST_LING_TOKENIZER, default
~/maya-data/Ling-3.2-air-Maya-L/maya-ling/tokenizer): its tags are special ids; without it the tests are skipped.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, LingCallTokens, OutputParser, may_be_string, openai_to_messages  # noqa: E402
from serve.server import Detokenizer, LingDetokenizer, Service  # noqa: E402

TPL_PATH = ROOT / "tools" / "ling" / "chat_template.jinja"
QWEN_TPL = ROOT / "serve" / "chat_template.jinja"
FIXTURE = ROOT / "serve" / "fixtures" / "ling_argkey_p05.json"
TOK_DIR = Path(os.environ.get("MAYA_TEST_LING_TOKENIZER",
                              str(Path.home() / "maya-data" / "Ling-3.2-air-Maya-L" / "maya-ling" / "tokenizer")))

S = {"type": "string"}
TOOLS = [
    {"type": "function", "function": {"name": "mcp__employee_job__template_fill", "description": "DOCX-Vorlage füllen",
                                      "parameters": {"type": "object", "properties": {
                                          "template": S, "fields": {"type": "object"}, "output": S,
                                          "positions": {"type": "array"}, "paragraphs": {"type": "array"},
                                          "dry_run": {"type": "boolean"}}, "required": ["template", "fields"]}}},
    {"type": "function", "function": {"name": "notes_write", "description": "Notizblock schreiben",
                                      "parameters": {"type": "object", "properties": {
                                          "arbeitsstand": S, "entries": {"type": "array"}, "ersetzen": {"type": "array"},
                                          "schluessel": S}}}},
]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in TOOLS}
MESSAGES = [{"role": "system", "content": "Du bist eine sorgfältige Bürokraft."},
            {"role": "user", "content": "Bitte das Angebot vorbereiten."}]


def tokenizer():
    if (TOK_DIR / "vocab.json").exists() and (TOK_DIR / "tokenizer.json").exists():
        import strata_tokenizer as ST
        return ST.Tokenizer.from_dir(TOK_DIR)
    return None


def value_text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def model_text(name: str, args: dict) -> str:
    """The call as the model wrote it: the stored arguments in their order, each value as text (a leaked value carries
    the next argument's tags inside it - what the text parser had read into it)."""
    return "<tool_call>" + name + "".join(f"\n<arg_key>{k}</arg_key>\n<arg_value>{value_text(v)}</arg_value>"
                                          for k, v in args.items()) + "\n</tool_call>"


def expected_args(name: str, stored: dict) -> dict:
    """What the model meant: a leaked value split at its tags into its own argument and the one(s) after it."""
    out = {}
    for k, v in stored.items():
        if isinstance(v, str) and "\n<arg_key>" in v:
            head, *rest = v.split("\n<arg_key>")
            out[k] = json.loads(head)
            for piece in rest:
                k2, v2 = piece.split("</arg_key>\n<arg_value>", 1)
                out[k2] = v2 if SCHEMAS[name].get(k2, {}).get("type") == "string" else json.loads(v2)
        else:
            out[k] = v
    return out


def parse_ids(tok, ids, detok, tools=TOOLS):
    """The server's token path in small: each id through the detokenizer, its text through OutputParser (streaming)."""
    p = OutputParser(thinking=False, tools=[t["function"] for t in tools], stream_tools=True)
    events = []
    for t in ids:
        events += p.feed(detok.push(t))
    events += p.feed("")
    calls = [e.call for e in events if e.kind == "tool_call"]
    streamed = "".join(e.text for e in events if e.kind == "tool_args")
    return calls, streamed


class Scripted:
    def __init__(self, tok, script):
        self.tok, self.max_context, self.script, self.prompts = tok, 32768, script, []
        self.info = {"engine": "ling", "engine_kind": "ling"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        out = self.tok.encode(self.script, parse_special=True) + [self.tok.special_tokens["<|role_end|>"]]
        yield from out[:max_new]


class LingCallTokensTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        if cls.tok is None:
            raise unittest.SkipTest("Ling tokenizer not found (MAYA_TEST_LING_TOKENIZER)")
        cls.cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.sp = cls.tok.special_tokens
        for tag in ("<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<tool_call>", "</tool_call>"):
            assert tag in cls.sp, tag

    def ids(self, text):
        return self.tok.encode(text, parse_special=True)

    def test_fixture_is_the_trace(self):
        self.assertEqual(len(self.cases), 5)
        for c in self.cases:
            self.assertTrue(any(isinstance(v, str) and "\n<arg_key>" in v for v in c["arguments"].values()), c["msg"])

    def test_plain_detokenizer_reproduces_the_stored_broken_call(self):
        # the replay is faithful: the text path as it was gives exactly the arguments the client stored
        for c in self.cases:
            with self.subTest(msg=c["msg"]):
                calls, _ = parse_ids(self.tok, self.ids(model_text(c["name"], c["arguments"])), Detokenizer(self.tok))
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].arguments, c["arguments"])

    def test_ling_detokenizer_separates_the_arguments(self):
        for c in self.cases:
            with self.subTest(msg=c["msg"]):
                det = LingDetokenizer(self.tok)
                calls, streamed = parse_ids(self.tok, self.ids(model_text(c["name"], c["arguments"])), det)
                self.assertEqual(len(calls), 1)
                want = expected_args(c["name"], c["arguments"])
                self.assertEqual(calls[0].arguments, want)
                self.assertEqual(det.calls.repaired, 1)
                # fields an object / entries a list, the next argument its own key
                leaked = next(k for k, v in c["arguments"].items() if isinstance(v, str) and "\n<arg_key>" in v)
                self.assertIsInstance(calls[0].arguments[leaked], (dict, list))
                self.assertTrue(set(want) - set(c["arguments"]))   # output / paragraphs / ersetzen
                # the stream says the same as the final call
                self.assertEqual(json.loads(streamed), want)

    def test_well_formed_call_unchanged(self):
        args = {"fields": {"nr": {"belegnummer": {"belegart": "Angebot"}}}, "output": "ausgabe/a.docx",
                "template": "vorlagen/Vorlage_Angebot.docx"}
        ids = self.ids(model_text("mcp__employee_job__template_fill", args))
        plain = Detokenizer(self.tok)
        a = "".join(plain.push(t) for t in ids)
        det = LingDetokenizer(self.tok)
        b = "".join(det.push(t) for t in ids)
        self.assertEqual(a, b)
        self.assertEqual(det.calls.repaired, 0)
        calls, streamed = parse_ids(self.tok, ids, LingDetokenizer(self.tok))
        self.assertEqual(calls[0].arguments, args)
        self.assertEqual(json.loads(streamed), args)

    def test_arg_key_as_text_stays_data(self):
        # a string value that talks about the format: its "<arg_key>" is BPE text, not the tag's id
        # (a quoted "</arg_value>" the text parser cannot tell from the tag, for every model of this form: not here)
        text = 'Format: \n<arg_key>k</arg_key>\n<arg_value>v (siehe Doku)'
        head = self.ids("<tool_call>notes_write\n<arg_key>arbeitsstand</arg_key>\n<arg_value>")
        body = self.tok.encode(text, parse_special=True, plain=[(0, len(text))])   # (as the server marks a quoted literal)
        self.assertNotIn(self.sp["<arg_key>"], body)
        tail = self.ids("</arg_value>\n</tool_call>")
        det = LingDetokenizer(self.tok)
        calls, streamed = parse_ids(self.tok, head + body + tail, det)
        self.assertEqual(det.calls.repaired, 0)
        self.assertEqual(calls[0].arguments, {"arbeitsstand": text})
        self.assertEqual(json.loads(streamed), {"arbeitsstand": text})

    def test_newlines_inside_a_string_value_kept(self):
        args = {"arbeitsstand": "Zeile 1\n\nZeile 3\n", "schluessel": "a"}
        ids = self.ids(model_text("notes_write", args))
        calls, streamed = parse_ids(self.tok, ids, LingDetokenizer(self.tok))
        self.assertEqual(calls[0].arguments, args)
        self.assertEqual(json.loads(streamed), args)

    def test_missing_close_before_call_end(self):
        ids = self.ids("<tool_call>notes_write\n<arg_key>ersetzen</arg_key>\n<arg_value>[\"N7\"]\n</tool_call>")
        det = LingDetokenizer(self.tok)
        calls, streamed = parse_ids(self.tok, ids, det)
        self.assertEqual(det.calls.repaired, 1)
        self.assertEqual(calls[0].arguments, {"ersetzen": ["N7"]})
        self.assertEqual(json.loads(streamed), {"ersetzen": ["N7"]})

    def test_outside_a_call_nothing_changes(self):
        ids = self.ids("Ich schreibe <arg_value> und dann <arg_key> ohne Aufruf.")
        a = "".join(Detokenizer(self.tok).push(t) for t in ids)
        b = "".join(LingDetokenizer(self.tok).push(t) for t in ids)
        self.assertEqual(a, b)

    def test_without_the_tags_in_the_vocabulary_a_no_op(self):
        fix = LingCallTokens({})
        self.assertFalse(fix.ok)
        self.assertEqual(fix.push(5, "abc"), "abc")

    def test_service_run_end_to_end(self):
        # the whole server path (Service.run with a scripted engine): the call goes out with separate arguments
        c = self.cases[0]
        svc = Service(Scripted(self.tok, model_text(c["name"], c["arguments"])), self.tok, ChatTemplate(TPL_PATH))
        self.assertIsInstance(svc.new_detok(), LingDetokenizer)
        msgs, tools, kw = openai_to_messages({"messages": MESSAGES, "tools": TOOLS, "reasoning_effort": "none"})
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 2000)
        events = [x for kind, x in svc.run(ids, thinking, tools, max_new, {}, threading.Event()) if kind == "event"]
        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
        self.assertEqual(calls, [(c["name"], expected_args(c["name"], c["arguments"]))])


class OtherModelsUnchanged(unittest.TestCase):
    def test_qwen_template_keeps_the_plain_detokenizer(self):
        from serve.server import ByteTokenizer
        tpl = ChatTemplate(QWEN_TPL)
        self.assertFalse(tpl.ling)
        svc = Service(Scripted(ByteTokenizer(), ""), ByteTokenizer(), tpl)
        d = svc.new_detok()
        self.assertIs(type(d), Detokenizer)


# ------------------------------------------------------------------ MAYA_LING_EMPTY_ARGS (Ling: "typed" by default)
OPT_STR = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
OPT_INT = {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None}
OPT_OBJ = {"anyOf": [{"type": "object", "additionalProperties": {"type": "string"}}, {"type": "null"}],
           "default": None}
EMPTY_TOOLS = [
    {"type": "function", "function": {"name": "mcp__employee_job__calculator_calculate", "parameters": {
        "type": "object", "properties": {"expression": OPT_STR, "inputs": OPT_OBJ, "rechnungen": OPT_OBJ,
                                         "kalender": {"anyOf": [{"type": "object"}, {"type": "null"}]}}}}},
    {"type": "function", "function": {"name": "mcp__employee_job__accounting_documents_list", "parameters": {
        "type": "object", "properties": {"after_record_id": OPT_STR, "input_limit": {"type": "integer"},
                                         "input_offset": {"type": "integer"}, "profile_id": OPT_STR,
                                         "profile_offset": OPT_INT}}}},
]
EMPTY_FIXTURE = ROOT / "serve" / "fixtures" / "ling_empty_args.json"


def parse_with(tok, ids, mode, tools=EMPTY_TOOLS):
    """(final arguments, streamed arguments) of one call through the server's token path, with MAYA_LING_EMPTY_ARGS
    `mode`."""
    p = OutputParser(thinking=False, tools=[t["function"] for t in tools], stream_tools=True, empty_args=mode)
    det, events = LingDetokenizer(tok), []
    for t in ids:
        events += p.feed(det.push(t))
    events += p.feed("")
    calls = [e.call for e in events if e.kind == "tool_call"]
    return calls[0].arguments, json.loads("".join(e.text for e in events if e.kind == "tool_args"))


class LingEmptyArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        if cls.tok is None:
            raise unittest.SkipTest("Ling tokenizer not found (MAYA_TEST_LING_TOKENIZER)")
        cls.cases = [c for c in json.loads(EMPTY_FIXTURE.read_text(encoding="utf-8"))
                     if any(v == "" for v in c["arguments"].values())]

    def ids(self, c):
        return self.tok.encode(model_text(c["name"], c["arguments"]), parse_special=True)

    def test_default_keeps_the_empty_values(self):
        for c in self.cases:
            with self.subTest(job=c["job"], msg=c["msg"]):
                final, streamed = parse_with(self.tok, self.ids(c), "keep")
                self.assertEqual(final, c["arguments"])
                self.assertEqual(streamed, c["arguments"])

    def test_typed_leaves_out_empty_values_of_types_without_a_string(self):
        props = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in EMPTY_TOOLS}
        dropped = 0
        for c in self.cases:
            with self.subTest(job=c["job"], msg=c["msg"]):
                final, streamed = parse_with(self.tok, self.ids(c), "typed")
                want = {k: v for k, v in c["arguments"].items()
                        if not (v == "" and not may_be_string(props[c["name"]][k]))}
                self.assertEqual(final, want)
                self.assertEqual(streamed, want)
                dropped += len(c["arguments"]) - len(want)
                # a string parameter's "" stays (expression, profile_id, after_record_id)
                for k in ("expression", "profile_id", "after_record_id"):
                    if c["arguments"].get(k) == "":
                        self.assertEqual(final[k], "")
        self.assertEqual(dropped, 3)     # rechnungen (E01), profile_offset twice (P09)

    def test_required_parameter_keeps_its_empty_value(self):
        tools = [{"type": "function", "function": {"name": "t", "parameters": {
            "type": "object", "properties": {"n": {"type": "integer"}, "m": OPT_INT}, "required": ["n"]}}}]
        ids = self.tok.encode(model_text("t", {"n": "", "m": ""}), parse_special=True)
        p = OutputParser(thinking=False, tools=[x["function"] for x in tools], stream_tools=True, empty_args="all")
        det, events = LingDetokenizer(self.tok), []
        for t in ids:
            events += p.feed(det.push(t))
        final = [e.call for e in events if e.kind == "tool_call"][0].arguments
        self.assertEqual(final, {"n": ""})
        self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"n": ""})

    def test_server_switch_is_ling_only(self):
        from serve import server as srv
        old = os.environ.get("MAYA_LING_EMPTY_ARGS")
        try:
            for v, want in (("", "typed"), ("typed", "typed"), ("drop", "typed"), ("all", "all"), ("ALL", "all"),
                            ("keep", "keep"), ("off", "keep"), ("0", "keep"), ("bogus", "typed")):
                os.environ["MAYA_LING_EMPTY_ARGS"] = v
                self.assertEqual(srv.ling_empty_args(), want, v)
            os.environ.pop("MAYA_LING_EMPTY_ARGS")
            self.assertEqual(srv.ling_empty_args(), "typed")      # plug and play: on without any setting
        finally:
            if old is None:
                os.environ.pop("MAYA_LING_EMPTY_ARGS", None)
            else:
                os.environ["MAYA_LING_EMPTY_ARGS"] = old


# ------------------------------------------------------------------ the 20 real calls with their real schemas
CALLS_FIXTURE = ROOT / "serve" / "fixtures" / "ling_empty_args_calls.json"
# what "typed" leaves out, by hand: "" of an optional non-string parameter without a default value
TYPED_LEFT_OUT = {("E01", 35, "mcp__employee_job__calculator_calculate"): ["rechnungen"],
                  ("P09", 20, "mcp__employee_job__accounting_documents_list"): ["profile_offset"],
                  ("P09", 27, "mcp__employee_job__accounting_documents_list"): ["profile_offset"]}


def with_env(value):
    """A context: MAYA_LING_EMPTY_ARGS set to `value` (None: unset), restored afterwards."""
    import contextlib

    @contextlib.contextmanager
    def cm():
        old = os.environ.get("MAYA_LING_EMPTY_ARGS")
        try:
            if value is None:
                os.environ.pop("MAYA_LING_EMPTY_ARGS", None)
            else:
                os.environ["MAYA_LING_EMPTY_ARGS"] = value
            yield
        finally:
            if old is None:
                os.environ.pop("MAYA_LING_EMPTY_ARGS", None)
            else:
                os.environ["MAYA_LING_EMPTY_ARGS"] = old
    return cm()


class ScriptedEos(Scripted):
    """Scripted for a tokenizer without Ling's <|role_end|>: the answer ends at the tokenizer's eos."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        out = self.tok.encode(self.script, parse_special=True) + [self.tok.special_ids["eos"]]
        yield from out[:max_new]


def run_service(tok, template, text, tools, env, engine=Scripted):
    """Service.run end to end (scripted engine writing `text`): the tool calls and the streamed tool_args text."""
    with with_env(env):
        svc = Service(engine(tok, text), tok, template)
        msgs, tls, kw = openai_to_messages({"messages": MESSAGES, "tools": tools, "reasoning_effort": "none"})
        ids, thinking, max_new = svc.prepare(msgs, tls, kw, 4000)
        events = [x for kind, x in svc.run(ids, thinking, tls, max_new, {}, threading.Event()) if kind == "event"]
    return ([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
            "".join(e.text for e in events if e.kind == "tool_args"))


class LingEmptyArgsRealCalls(unittest.TestCase):
    """The 20 Ling calls (synthetic data) that had an empty top-level value, with the tool
    schemas the harness sends (`default: null` arrives: pydantic's Optional[X] = None after the MCP conversion)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        if cls.tok is None:
            raise unittest.SkipTest("Ling tokenizer not found (MAYA_TEST_LING_TOKENIZER)")
        data = json.loads(CALLS_FIXTURE.read_text(encoding="utf-8"))
        cls.tools, cls.calls = data["tools"], data["calls"]
        cls.props = {t["function"]["name"]: t["function"]["parameters"] for t in cls.tools}

    def parse(self, c, mode):
        ids = self.tok.encode(model_text(c["name"], c["arguments"]), parse_special=True)
        return parse_with(self.tok, ids, mode, self.tools)

    def left_out(self, c, mode):
        if mode == "keep":
            return []
        if mode == "typed":
            return TYPED_LEFT_OUT.get((c["job"], c["msg"], c["name"]), [])
        return c["f274_left_out"]

    def test_fixture_is_clean_and_complete(self):
        self.assertEqual(len(self.calls), 20)
        self.assertNotIn('"description"', json.dumps(self.tools))   # schemas without their prose
        for c in self.calls:
            self.assertTrue(any(v in ("", {}, []) for v in c["arguments"].values()), (c["job"], c["msg"]))

    def test_each_mode_final_and_streamed_alike(self):
        for mode in ("keep", "typed", "all"):
            for c in self.calls:
                with self.subTest(mode=mode, job=c["job"], msg=c["msg"], tool=c["name"]):
                    final, streamed = self.parse(c, mode)
                    want = {k: v for k, v in c["arguments"].items() if k not in self.left_out(c, mode)}
                    self.assertEqual(final, want)
                    self.assertEqual(streamed, want)

    def test_char_by_char_stream_alike(self):
        # the held key of a candidate across every split of the text (a value's end tag cut anywhere)
        for mode in ("typed", "all"):
            for c in self.calls:
                with self.subTest(mode=mode, job=c["job"], msg=c["msg"], tool=c["name"]):
                    p = OutputParser(thinking=False, tools=[t["function"] for t in self.tools], stream_tools=True,
                                     empty_args=mode)
                    events = []
                    for ch in model_text(c["name"], c["arguments"]):
                        events += p.feed(ch)
                    events += p.feed("")
                    final = [e.call for e in events if e.kind == "tool_call"][0].arguments
                    streamed = json.loads("".join(e.text for e in events if e.kind == "tool_args"))
                    want = {k: v for k, v in c["arguments"].items() if k not in self.left_out(c, mode)}
                    self.assertEqual(final, want)
                    self.assertEqual(streamed, want)

    def test_never_touched(self):
        # required (template_fill fields {}), a default VALUE ("" of zeitraum / aktion / branch / profile_id,
        # after_record_id), an undeclared key (notes_write eintrag []), an explicit null: as written in every mode
        seen = set()
        for c in self.calls:
            params = self.props[c["name"]]
            final, _ = self.parse(c, "all")
            for k, v in c["arguments"].items():
                schema = (params.get("properties") or {}).get(k)
                kind = ("required" if k in (params.get("required") or ()) else "undeclared" if schema is None else
                        "default value" if "default" in schema and schema["default"] is not None else
                        "null" if v is None else None)
                if kind and v in ("", {}, [], None):
                    self.assertIn(k, final, (c["job"], c["msg"], k))
                    self.assertEqual(final[k], v)
                    seen.add(kind)
        self.assertEqual(seen, {"required", "undeclared", "default value", "null"})

    def test_rejections(self):
        # the 6 recorded rejected calls (7 reasons: E01 msg 35 had two); "all" = f274's reading
        rejected = [c for c in self.calls if c["recorded_rejected"]]
        self.assertEqual(len(rejected), 6)
        fixed = {m: [(c["job"], c["msg"], c["name"].split("__")[-1]) for c in rejected if self.left_out(c, m)]
                 for m in ("typed", "all")}
        self.assertEqual(fixed["typed"], [("E01", 35, "calculator_calculate"),
                                          ("P09", 20, "accounting_documents_list"),
                                          ("P09", 27, "accounting_documents_list")])
        self.assertEqual(len(fixed["all"]), 5)    # P09 msg 24 (profile_offset 0 without profile_id) stays

    def test_service_run_default_is_typed(self):
        tpl = ChatTemplate(TPL_PATH)
        c = next(x for x in self.calls if x["msg"] == 20 and x["name"].endswith("accounting_documents_list"))
        text = model_text(c["name"], c["arguments"])
        want = {k: v for k, v in c["arguments"].items() if k != "profile_offset"}
        for env, args in ((None, want), ("typed", want), ("all", want), ("keep", c["arguments"])):
            with self.subTest(env=env):
                calls, streamed = run_service(self.tok, tpl, text, self.tools, env)
                self.assertEqual(calls, [(c["name"], args)])
                self.assertEqual(json.loads(streamed), args)


class OtherFamiliesEmptyArgsUnchanged(unittest.TestCase):
    """A non-Ling template (GLM-5's, the same <arg_key> call form) gets empty_args "keep" whatever the setting: its
    output is the same text byte for byte."""

    def test_glm_template_ignores_the_setting(self):
        from serve.server import ByteTokenizer
        tpl = ChatTemplate(ROOT / "serve" / "glm5_chat_template.jinja")
        self.assertFalse(getattr(tpl, "ling", False))
        tools = json.loads(CALLS_FIXTURE.read_text(encoding="utf-8"))["tools"]
        args = {"expression": "", "kalender": {"operation": "wochentag", "datum": "03.12.2026"},
                "rechnungen": "", "inputs": {}}
        text = model_text("mcp__employee_job__calculator_calculate", args)
        tok = ByteTokenizer()
        outs = [run_service(tok, tpl, text, tools, env, ScriptedEos) for env in (None, "keep", "typed", "all")]
        self.assertTrue(all(o == outs[0] for o in outs))
        calls, streamed = outs[0]
        self.assertEqual(calls[0][1]["expression"], "")
        self.assertIn('"rechnungen"', streamed)


if __name__ == "__main__":
    unittest.main()
