"""The Qwen4 dialect against the model's own reference (encoding_qwen4.py): the prompt of every request in the golden
file is the reference's byte for byte and token for token (message text is data there, so a control tag in it is text,
and the model's tokenizer reads each segment on its own, so no BPE piece spans two); the reply is parsed as the
reference parser reads it. Text only: no engine, no pack. Regenerate the golden file with tools/qwen4_golden.py."""
import json
import sys
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import CHAT_PROTOCOL_KEY, dialect_for
from serve.models.qwen import Qwen
from serve.models.qwen4 import MARKED, QWEN4_PROTOCOL, Qwen4, Qwen4Template
from serve.prompt import PromptIds, PromptText
from serve.service import Service
from serve.tests.test_qwen4_dialect import controls
from serve.util.text import ByteTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import tokenizer as ST  # noqa: E402

GOLDEN = json.loads((Path(__file__).resolve().parent / "fixtures" / "qwen4_golden.json").read_text(encoding="utf-8"))


class Tok(ByteTokenizer):
    """One id per byte, and every control token one id."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                "<|video_pad|>", "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", "<think>", "</think>",
                "<tool_call>", "</tool_call>"]


def bpe(tags=3):
    """A byte-level BPE with Qwen4's pre-tokenizer, every control token one id, and merges that join whitespace runs and
    a space with the letter after it: a BPE piece that crosses a segment boundary gets other ids. `tags`: the type of the
    four tags its replies are read by (3 control, 4 user-defined, as a GGUF may name them)."""
    letters = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    merges = ["Ċ Ċ", "Ġ Ġ", "Ġ Ċ", "ĠĠ Ġ"] + [f"Ġ {c}" for c in "abcdefghijklmnopqrstuvwxyz"]
    tokens = letters + [m.replace(" ", "") for m in merges] + Tok.SPECIALS
    types = [1] * (len(tokens) - len(Tok.SPECIALS)) + [tags if t in MARKED else 3 for t in Tok.SPECIALS]
    return ST.Tokenizer(tokens, merges, types, pre="qwen4")


def service(tok=None):
    tok = tok or Tok()
    dialect = Qwen4()
    return Service(MockEngine(tok, "x", max_context=4096), tok, dialect.template(""), model_name="q4", dialect=dialect)


def reference_ids(tok, segments):
    """What the reference tokenizer does: each segment on its own, control tokens read only where it says so."""
    out = []
    for text, special in segments:
        out += tok.encode(text, parse_special=special)
    return out


class PromptTest(unittest.TestCase):
    def test_every_case_is_the_references_prompt(self):
        svc = service(bpe())
        for case in GOLDEN["render"]:
            with self.subTest(case["name"]):
                req = case["request"]
                messages, tools, kwargs = openai_to_messages(req)
                want = "".join(text for text, _ in case["segments"])
                kwargs = svc.thinking_kwargs(kwargs)
                if not case["generation_prompt"]:
                    kwargs = dict(kwargs, add_generation_prompt=False)
                prompt, plain, cuts = svc.render_text(messages, tools, kwargs)
                self.assertEqual(prompt, want)
                ids = PromptText(svc.tok, prompt, plain, cuts=cuts).ids()     # as the engine tokenizes the text
                self.assertEqual(ids, reference_ids(svc.tok, case["segments"]))

    def test_the_server_tokenizes_every_case_as_the_reference_does(self):
        """(Lapilli) The same through the server's own two ways: the tokens it sends to an engine with several slots, and the text
        it hands to an engine that tokenizes, for either type of the four tags."""
        for tags in (3, 4):
            for case in GOLDEN["render"]:
                with self.subTest(case["name"], tags=tags):
                    svc = service(bpe(tags))
                    messages, tools, kwargs = openai_to_messages(case["request"])
                    if not case["generation_prompt"]:
                        kwargs = dict(kwargs, add_generation_prompt=False)
                    want = reference_ids(svc.tok, case["segments"]) if tags == 3 else \
                        reference_ids(bpe(), case["segments"])                # a segment of data holds no control token of any type
                    self.assertEqual(svc.encode_prompt(messages, tools, kwargs), want)
                    svc.engine.takes_text = True
                    self.assertEqual(svc._prepare_text(messages, tools, svc.thinking_kwargs(kwargs), 16, None)[0].ids(), want)

    def test_a_boundary_changes_the_ids(self):
        """Joined, the tool result's last newline and the one before `<|im_end|>` merge into one token."""
        svc, tok = service(bpe()), bpe()
        case = next(c for c in GOLDEN["render"] if c["name"] == "tool result ending in a newline")
        joined = tok.encode("".join(text for text, _ in case["segments"]), parse_special=True)
        self.assertNotEqual(joined, reference_ids(tok, case["segments"]))
        self.assertIn(tok.ids["ĊĊ"], joined)

    def test_the_cases_cover_what_the_reference_encodes(self):
        names = " ".join(c["name"] for c in GOLDEN["render"])
        for word in ("plain", "system", "reasoning", "tools", "parallel", "effort", "thinking", "image", "video", "control tokens",
                     "ending in a newline", "ending in spaces", "ending in a space"):
            self.assertIn(word, names)


class ReplyIdsTest(unittest.TestCase):
    """The reply is read by token id, as the reference parser reads it: a tag the model writes as ordinary text (prose
    about tool calling) is text; only its control token is the tag."""
    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}]
    CALL = [("<tool_call>", True), ("\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n", False),
            ("</tool_call>", True)]

    def read(self, pieces, stream_tools=True, tags=3):
        """The reply of `pieces` ((text, as control tokens)) run through the server: (reasoning, content, calls)."""
        svc = service(bpe(tags))
        ids = [t for text, control in pieces for part in ([text] if control else text)      # text: a token a character
               for t in svc.tok.encode(part, parse_special=control)]
        svc.engine.script = svc.engine.scripts[0] = ids + svc.tok.encode("<|im_end|>", parse_special=True)
        evs = [ev for kind, ev in svc.run(svc.tok.encode("x"), True, self.TOOLS, 1024, {}, threading.Event(),
                                          stream_tools=stream_tools) if kind == "event"]
        return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])

    def test_tags_written_as_text_are_text(self):
        prose = "To call a tool, write <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>."
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                self.assertEqual(self.read([("Explaining. </think> is the end.", False), ("</think>", True), (prose, False)],
                                           stream_tools), ("Explaining. </think> is the end.", prose, []))

    def test_control_tokens_are_the_tags(self):
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                self.assertEqual(self.read([("hm", False), ("</think>", True), ("Calling.", False)] + self.CALL, stream_tools),
                                 ("hm", "Calling.", [("f", {"a": "x"})]))

    def test_tags_a_pack_names_user_defined_are_read_by_id_too(self):
        # (Lapilli) a pack made from a GGUF may type the tags 4, not 3: the same reading
        prose = "Write <tool_call>\n<function=f>\n</function>\n</tool_call>."
        self.assertEqual(self.read([("hm </think> hm", False), ("</think>", True), (prose, False)] + self.CALL, tags=4),
                         ("hm </think> hm", prose, [("f", {"a": "x"})]))

    def test_a_call_token_mid_line_while_thinking_is_reasoning_text(self):
        self.assertEqual(self.read([("hm ", False)] + self.CALL + [("</think>", True), ("done", False)]),
                         ("hm <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>", "done", []))

    def test_a_call_token_on_its_own_line_while_thinking_is_a_call(self):
        # GH #1391: the turn ends on the call, and the server does not close the thinking and let the model call again
        for stream_tools in (True, False):
            with self.subTest(stream_tools=stream_tools):
                self.assertEqual(self.read([("hm\n", False)] + self.CALL, stream_tools), ("hm\n", "", [("f", {"a": "x"})]))

    def test_a_forced_call_follows_the_thinking_directly(self):
        # (Lapilli) Qwen4 writes nothing between its thinking and a call: newlines put there came out as the answer, and the
        # next turn, whose prompt has the call right behind the thinking, no longer went on from what the engine held
        svc, rest = service(bpe()), "<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>"
        svc.engine.scripts = [svc.tok.encode(text + "<|im_end|>", parse_special=True) for text in ("hm</think>Hello", rest)]
        asked = svc.tok.encode("x")
        evs = [ev for kind, ev in svc.run(asked, True, self.TOOLS, 1024, {}, threading.Event(),
                                          force=Qwen4().forced_opening("f")) if kind == "event"]
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "")
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], [("f", {"a": "x"})])
        written = svc.tok.decode(svc.engine.requests[1][0][len(asked):])
        turn = {"role": "assistant", "content": "", "reasoning_content": "hm", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"a": "x"}}}]}
        history = Qwen4Template().render([{"role": "user", "content": "x"}, turn], add_generation_prompt=False)
        self.assertIn("<think>" + written + rest, history)

    def test_a_call_written_as_text_while_thinking_stays_thinking(self):
        call = "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(self.read([("hm\n" + call + "\n", False), ("</think>", True), ("done", False)]),
                         ("hm\n" + call + "\n", "done", []))


class TextEngine(MockEngine):
    """An engine that tokenizes the prompt's text itself and says how many tokens it made, as the C++ one does."""
    takes_text = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        if isinstance(ids, PromptText):
            ids.set_counted(len(ids.ids()), max_new)
            yield None
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class NextTurnTest(unittest.TestCase):
    """(Lapilli) The exact resume (Service._exact_resume) of a chat cut into segments: the next turn's prompt is the very tokens
    the engine holds, the pieces the model chose included, then the rest, each segment tokenized on its own."""
    TOOLS = ReplyIdsTest.TOOLS
    ASKED = [{"role": "user", "content": "list  them"},
             {"role": "assistant", "content": "", "reasoning_content": "look", "tool_calls": [
                 {"id": "c0", "type": "function", "function": {"name": "f", "arguments": {"a": "."}}}]},
             {"role": "tool", "tool_call_id": "c0", "content": "a.txt\n"}]
    # the reply: two spaces written as two tokens, where the tokenizer makes one of them
    REPLY = [("so  far", False), ("</think>", True), ("Wait.", False), ("<tool_call>", True),
             ("\n<function=f>\n<parameter=a>\nb  c\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("<|im_end|>", True)]
    ANSWER = {"role": "assistant", "content": "Wait.", "reasoning_content": "so  far", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"a": "b  c"}}}]}
    RESULT = {"role": "tool", "tool_call_id": "c1", "content": "d.txt\n"}

    def setUp(self):
        tok, dialect = bpe(), Qwen4()
        self.svc = Service(TextEngine(tok, "x", max_context=4096), tok, dialect.template(""), model_name="q4", dialect=dialect)
        self.reply = [t for text, control in self.REPLY for part in ([text] if control else text)
                      for t in tok.encode(part, parse_special=control)]

    def prompt(self, messages, kwargs=None):
        """The prompt as the server sends it, the request run to its end."""
        ids, thinking, max_new = self.svc.prepare(messages, self.TOOLS, kwargs or {}, 512)
        self.svc.engine.script = self.svc.engine.scripts[0] = self.reply
        for _ in self.svc.run(ids, thinking, self.TOOLS, max_new, {}, threading.Event()):
            pass
        return ids

    def reference(self, messages):
        """[(its text, its tokens)] of each segment, as the reference tokenizer reads the encoder's output."""
        return [(s.text, self.svc.tok.encode(s.text, parse_special=s.allow_special))
                for s in Qwen4Template().encoder.encode(messages, self.TOOLS, add_generation_prompt=True)]

    def resumed(self, turns, kept, at):
        """`turns`' prompt goes on from the `kept` tokens, which stand for its first `at` characters."""
        ids, rest = self.prompt(turns), []
        for text, tokens in self.reference(turns):
            rest += tokens if at <= 0 else []
            at -= len(text)
        self.assertIsInstance(ids, PromptIds)
        self.assertEqual(list(ids), kept + rest)
        self.assertEqual(ids.text, "".join(text for text, _ in self.reference(turns)))
        return list(ids)

    def test_two_turns_then_a_third(self):
        first = self.prompt(self.ASKED)
        self.assertIsInstance(first, PromptText)
        self.assertEqual(first.ids(), [t for _, tokens in self.reference(self.ASKED) for t in tokens])
        turns = [*self.ASKED, self.ANSWER, self.RESULT]
        held = first.ids() + self.reply[:-1]                # what the engine holds: all but the last token written
        written = len("".join(text for text, _ in self.REPLY[:-1]))
        self.assertNotEqual(self.svc.tok.encode(self.svc.tok.decode(held), parse_special=True), held)      # the model's own pieces
        second = self.resumed(turns, held, len(first.text) + written)
        more = [*turns, {**self.ANSWER, "tool_calls": [{**self.ANSWER["tool_calls"][0], "id": "c2"}]}, {**self.RESULT, "tool_call_id": "c2"}]
        self.resumed(more, second + self.reply[:-1], len(self.svc.last_turn["text"]) + written)

    def test_a_control_text_in_a_message_goes_as_text(self):
        """As before: the whole prompt is sent as text, its control texts inside messages as plain text."""
        self.prompt(self.ASKED)
        turns = [*self.ASKED, self.ANSWER, {**self.RESULT, "content": "a </think> b\n"}]
        ids = self.prompt(turns)
        self.assertIsInstance(ids, PromptText)
        self.assertEqual([ids.body[a:b] for a, b in ids.plain], ["a </think> b\n"])     # the one segment that needs saying
        self.assertEqual(ids.ids(), [t for _, tokens in self.reference(turns) for t in tokens])

    def test_the_same_text_in_other_parts_goes_as_text(self):
        """A client that sends an earlier message in other parts: the same characters, other tokens."""
        self.prompt(self.ASKED)
        parts = {"role": "user", "content": [{"type": "text", "text": "list "}, {"type": "text", "text": " them"}]}
        ids = self.prompt(openai_to_messages({"messages": [parts, *self.ASKED[1:], self.ANSWER, self.RESULT]})[0])
        self.assertIsInstance(ids, PromptText)

    def test_a_continued_answer_is_cut_where_it_stops(self):
        for last, end in (({"content": "It  keeps", "reasoning_content": "so"}, "</think>It  keeps"),
                          ({"content": "", "reasoning_content": "so  far"}, "<think>so  far")):
            with self.subTest(end):
                turns = [*self.ASKED, {"role": "assistant", **last}]
                self.svc.last_turn = None
                ids = self.svc.prepare(turns, self.TOOLS, {}, 16)[0]
                self.assertTrue(ids.text.endswith(end), ids.text[-40:])
                self.assertTrue(all(0 < c < len(ids.text) for c in ids.cuts))
                whole = [t for _, tokens in self.reference(turns) for t in tokens]
                self.assertEqual(ids.ids(), whole[:len(ids.ids())])

    def test_the_reply_opens_with_nothing_that_changes(self):
        """serve.prompt.reply_head, measured on the text alone: Qwen4 keeps its whole prompt in the next turn."""
        for kwargs in ({}, {"enable_thinking": False}, {"reasoning_effort": "low"}):
            self.assertEqual(self.svc.prepare(self.ASKED, None, kwargs, 16)[0].head, 0)


class LiteralSpansTest(unittest.TestCase):
    """(Lapilli) The engine is told only of the data segments in which a control text starts: the tokens are the same as with
    all of them."""

    def test_any_mix_of_control_texts_and_spaces(self):
        import random
        rng, pieces = random.Random(7), [*Tok.SPECIALS[:8], "<think", ">", "<|im_", "end|>", "\n", " ", "  ", "a", "<", "é"]
        for tags in (3, 4):
            svc, said = service(bpe(tags)), 0
            for _ in range(150):
                text = lambda: "".join(rng.choice(pieces) for _ in range(rng.randrange(5)))
                messages = [{"role": "system", "content": text()}, {"role": "user", "content": text()},
                            {"role": "assistant", "content": text(), "reasoning_content": text(), "tool_calls": [
                                {"function": {"name": text() or "f", "arguments": {text() or "a": text()}}}]},
                            {"role": "tool", "content": text()}, {"role": "user", "content": text()}]
                segments = Qwen4Template().encoder.encode(messages, None, add_generation_prompt=True)
                want = reference_ids(bpe(), [(s.text, s.allow_special) for s in segments])
                prompt, plain, cuts = svc.render_text(messages, None, {})
                self.assertEqual(svc.tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts), want, messages)
                every = Qwen4Template().render_spans(messages)[1]
                self.assertEqual(svc.tok.encode(prompt, parse_special=True, plain=every, cuts=cuts), want, messages)
                said += len(plain) < len(every)
            self.assertGreater(said, 100)


class ControlsTest(unittest.TestCase):
    def render(self, **kw):
        return Qwen4Template().render([{"role": "user", "content": "x"}], **kw)

    def test_the_effort_the_encoder_names(self):
        for effort in ("xhigh", "high", "low", "off"):
            self.assertIn(f"Reasoning effort is set to {effort}.", self.render(reasoning_effort=effort))

    def test_thinking_off_closes_the_think_block(self):
        self.assertTrue(self.render(enable_thinking=False).endswith("<|im_start|>assistant\n<think></think>"))
        self.assertTrue(self.render(reasoning_effort="off").endswith("<think></think>"))
        self.assertTrue(self.render().endswith("<|im_start|>assistant\n<think>"))

    def test_conflicting_or_unknown_settings_are_request_errors(self):
        for kw in ({"enable_thinking": False, "reasoning_effort": "high"}, {"enable_thinking": True, "reasoning_effort": "off"},
                   {"reasoning_effort": "maximum"}, {"enable_thinking": "no"}, {"preserve_thinking": "no"}):
            with self.subTest(kw), self.assertRaises(TemplateRequestError):
                self.render(**kw)

    def test_a_refused_message_is_a_request_error(self):
        t = Qwen4Template()
        for messages in ([{"role": "wizard", "content": "x"}], [{"role": "user", "content": [{"type": "hologram"}]}]):
            with self.subTest(messages), self.assertRaises(TemplateRequestError):
                t.render(messages)

    def test_the_servers_levels_map_onto_the_encoders(self):
        d = Qwen4()
        self.assertEqual([d.effort_level(x) for x in ("low", "medium", "high", "xhigh", "max")],
                         ["low", "high", "high", "xhigh", "xhigh"])


class GrammarTest(unittest.TestCase):
    TOOLS = {"kind": "tools", "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
             "tool_choice": "auto"}

    def sent(self, thinking, grammar):
        svc = service()
        list(svc.run(svc.tok.encode("x"), thinking, None, 4, {"_grammar": grammar} if grammar else None, threading.Event()))
        return (svc.engine.requests[-1][1] or {}).get("_grammar")

    def test_thinking_off_tells_the_grammar(self):
        """With thinking off the guard holds a tool or JSON grammar from the reply's first token and never lets a new
        <think> open; with thinking on it reads the prompt's open block."""
        for grammar in (self.TOOLS, {"kind": "json_schema", "schema": {"type": "object"}}):
            with self.subTest(grammar["kind"]):
                self.assertEqual(self.sent(False, grammar), dict(grammar, think=False))
                self.assertEqual(self.sent(True, grammar), grammar)

    def test_a_request_without_a_grammar_gets_none(self):
        self.assertIsNone(self.sent(False, None))


class SelectionTest(unittest.TestCase):
    def test_the_packs_protocol_picks_the_dialect(self):
        self.assertEqual(CHAT_PROTOCOL_KEY, "tokenizer.chat_protocol")
        self.assertIsInstance(dialect_for("qwen4exp", None, QWEN4_PROTOCOL), Qwen4)
        self.assertIsInstance(dialect_for("qwen4exp", "{{ x }}", QWEN4_PROTOCOL), Qwen4)
        self.assertNotIsInstance(dialect_for("qwen4exp", None, None), Qwen4)
        self.assertNotIsInstance(dialect_for("qwen4exp", None, "other"), Qwen4)
        self.assertIsInstance(dialect_for("qwen4exp", None, None), Qwen)

    def test_the_template_is_ignored_once_the_protocol_is_known(self):
        self.assertIsInstance(Qwen4().template("{{ broken"), Qwen4Template)


class ParseTest(unittest.TestCase):
    @staticmethod
    def events(case, cuts=()):
        p = Qwen4().parser(case["thinking"], case["tools"])
        text = controls(case["text"])     # the reference reads every tag in the golden replies as its control token
        events, last = [], 0
        for c in list(cuts) + [len(text)]:
            events += p.feed(text[last:c])
            last = c
        return events + p.finish()

    @classmethod
    def parse(cls, case, cuts=()):
        events = cls.events(case, cuts)
        calls = [{"name": e.call.name, "arguments": e.call.arguments} for e in events if e.kind == "tool_call"]
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"), calls)

    @staticmethod
    def reply(text, thinking=True, **props):
        return {"text": text, "thinking": thinking, "tools": [{"name": "f", "parameters": {"type": "object", "properties": props}}]}

    def test_every_case_is_the_references_reading(self):
        for case in GOLDEN["parse"]:
            ref = case["reference"]
            if "error" in ref:
                continue
            with self.subTest(case["name"]):
                self.assertEqual(self.parse(case), (ref["reasoning_content"] or "", ref["content"] or "", ref["tool_calls"]))

    def test_a_reply_cut_anywhere_reads_the_same(self):
        for case in GOLDEN["parse"]:
            if "error" in case["reference"]:
                continue
            whole = self.parse(case)
            for step in (1, 2, 3, 7):
                with self.subTest(case["name"], step=step):
                    self.assertEqual(self.parse(case, range(step, len(controls(case["text"])), step)), whole)

    def test_streamed_arguments_add_up_to_the_call(self):
        case = next(c for c in GOLDEN["parse"] if c["name"] == "json values")
        for cuts in ((), range(3, len(controls(case["text"])), 5)):
            events = self.events(case, cuts)
            starts = [e.call.id for e in events if e.kind == "tool_start"]
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(starts), len(calls))
            for call in calls:
                streamed = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == call.id)
                self.assertEqual(json.loads(streamed), call.arguments)

    CALL = "<tool_call>\n<function=f>\n<parameter=a>\n{}\n</parameter>\n</function>\n</tool_call>"

    def test_a_declared_string_stays_text(self):
        # the reference reads every value as JSON when it can; the declared type is what tells 75001 the code from 75001 the number
        self.assertEqual(self.parse(self.reply("</think>" + self.CALL.format("75001"), a={"type": "string"}))[2],
                         [{"name": "f", "arguments": {"a": "75001"}}])
        self.assertEqual(self.parse(self.reply("</think>" + self.CALL.format("75001"), a={"type": "integer"}))[2],
                         [{"name": "f", "arguments": {"a": 75001}}])

    def test_text_after_a_call_is_kept(self):
        # the reference drops it
        r, c, calls = self.parse(self.reply("</think>" + self.CALL.format("1") + "\nAnd that is it.", a={}))
        self.assertEqual((c, len(calls)), ("And that is it.", 1))

    def test_a_call_inside_reasoning_is_a_call(self):
        # GH #1391: the thinking goes on after the call up to its </think>, and the answer follows that tag
        case = self.reply("hmm\n" + self.CALL.format("1") + "\nmore</think>done", a={})
        want = ("hmm\nmore", "done", [{"name": "f", "arguments": {"a": 1}}])
        self.assertEqual(self.parse(case), want)
        self.assertEqual(self.parse(case, range(1, len(controls(case["text"])))), want)

    def test_a_call_inside_reasoning_then_its_end(self):
        case = self.reply("hmm\n" + self.CALL.format("1") + "</think>", a={})
        for cuts in ((), range(1, len(controls(case["text"])))):
            self.assertEqual(self.parse(case, cuts), ("hmm\n", "", [{"name": "f", "arguments": {"a": 1}}]))

    def test_a_call_inside_reasoning_reads_back_from_history(self):
        # the turn as parsed goes back in history and the encoder writes it as the template does (the call after the
        # answer): that turn reads as the same reasoning, answer and call
        case = self.reply("hmm\n" + self.CALL.format("1") + "\nmore</think>done", a={})
        r, c, calls = self.parse(case)
        turn = {"role": "assistant", "content": c, "reasoning_content": r,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": x["name"], "arguments": json.dumps(x["arguments"])}} for x in calls]}
        tools = [{"type": "function", "function": t} for t in case["tools"]]
        prompt = Qwen4Template().render([{"role": "user", "content": "x"}, turn], tools, add_generation_prompt=False)
        written = prompt[prompt.rindex("<|im_start|>assistant\n<think>") + len("<|im_start|>assistant\n<think>"):
                         prompt.rindex("<|im_end|>")]
        self.assertEqual(written, "hmm\nmore</think>done" + self.CALL.format("1"))
        self.assertEqual(self.parse(dict(case, text=written)), (r, c, calls))

    def test_a_reply_that_never_closes_is_kept_as_text(self):
        # the reference raises on a reply missing its </think> or its </tool_call>; the server answers with what came
        self.assertEqual(self.parse(self.reply("still thinking")), ("still thinking", "", []))
        self.assertEqual(self.parse(self.reply("still thinking", thinking=False)), ("", "still thinking", []))


if __name__ == "__main__":
    unittest.main()
