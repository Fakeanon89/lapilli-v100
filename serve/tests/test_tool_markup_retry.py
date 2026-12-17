"""A reply that ends in tool-call markup the parser read as no call: held back, reported, and written once more.

The shape this comes from (a live reply): the answer leaves a code fence open (a bare fence, a nested ```python block,
its closer, and one more) and then writes a real call at the start of a line.  The parser took the call for an example
inside the fence and sent it as text, so the agent's loop stopped with the markup in its answer.
"""
from __future__ import annotations

import re
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, Event
from serve.markup import ToolMarkupHold, dead_markup_tail, markup_names, tool_retry_note
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
CALL = ("<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n"
        "</tool_call>")
STRAY = ("the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n" + CALL)


class Tail(unittest.TestCase):
    def test_what_a_text_ends_in(self):
        for text, want in ((CALL, (0, "unreadable")),
                           ("answer\n\n" + CALL, (8, "unreadable")),
                           ("answer\n\n" + CALL + "\nmore", None),
                           ("answer\n\n<tool_call>\n<function=bash>\n", (8, "cut_off")),
                           (STRAY, (83, "unreadable")),          # four fence marks: even, so not "fence"
                           ("x\n```\n" + CALL, (6, "fence"))):   # one fence mark: the reply left a fence open
            with self.subTest(text=text[:34]):
                self.assertEqual(dead_markup_tail(text), want)
        self.assertEqual(markup_names(STRAY), ["bash"])

    def test_the_note_says_why(self):
        for reason in ("rejected", "fence", "cut_off", "unreadable"):
            with self.subTest(reason=reason):
                note = tool_retry_note(reason, ["nosuch"], ["bash", "read"])
                self.assertIn("bash, read", note)
                self.assertIn("<function=TOOL_NAME>", note)
        self.assertIn("`nosuch`", tool_retry_note("rejected", ["nosuch"], ["bash"]))


class Hold(unittest.TestCase):
    def test_an_opener_at_a_line_start_is_held_until_the_reply_goes_on(self):
        hold = ToolMarkupHold(armed=True)
        self.assertEqual(hold.push([Event("content", "a `x` b\n")]), [Event("content", "a `x` b\n")])
        self.assertEqual(hold.push([Event("content", CALL)]), [])       # held: the reply may be writing a call
        self.assertEqual(hold.text, CALL)

    def test_a_fenced_example_is_not_held(self):
        hold = ToolMarkupHold(armed=True)
        out = hold.push([Event("content", "example:\n```xml\n" + CALL + "\n```\nDone.")])
        self.assertEqual(hold.held, [])
        self.assertIn(CALL, "".join(e.text or "" for e in out))

    def test_an_unarmed_hold_sends_everything(self):
        hold = ToolMarkupHold(armed=False)
        self.assertEqual(len(hold.push([Event("content", CALL)])), 1)
        self.assertEqual(hold.held, [])

    def test_a_text_is_judged_the_same_however_its_tokens_fall(self):
        # (v0.16, the reviews) the openers whole, as the parser gives them, the rest in one piece, by 4 or by 1: the same
        # text held, the same text sent. Basalt's hold keeps every block from its opener on, prose that names the form too,
        # and every call written wrong
        more = "More of the answer. " * 3
        texts = {"prose": ("To call a tool, the model writes\n<function=name>\nthen its parameters.\n\n" + more, True),
                 "prose, call": ("To call a tool, the model writes\n<tool_call>\nthen its parameters.\n\n" + more, True),
                 "call": ('Listing.\n<tool_call>\nbash(command="ls")\n</tool_call>', True),
                 "fence": ('Listing.\n<tool_call>\n```json\n{"name": "bash"}\n```\n</tool_call>', True),
                 "list": ('Listing.\n<tool_call>\n[{"name": "bash"}]\n</tool_call>', True),
                 "sentence": ("Reading.\n<tool_call>\nread the file /tmp/a\n</tool_call>", True),
                 "sentence, closed": ("Listing.\n<tool_call>\nI will list the files now.\n</tool_call>", True),
                 "name": ("Listing.\n<tool_call>\nbash\n<parameter=command>\nls\n</parameter>\n</tool_call>", True),
                 "name, json": ('Listing.\n<tool_call>\nbash\n{"command": "ls"}\n</tool_call>', True),
                 "yaml": ("Listing.\n<tool_call>\nname: bash\narguments:\n  command: ls\n</tool_call>", True),
                 "shell": ("Listing.\n<tool_call>\nls -la /tmp\n</tool_call>", True),
                 "inline code": ("To call a tool, the model writes\n<tool_call>\n`name` is the tool.\n\n" + more, True),
                 "long line": ("Listing.\n<tool_call>\nI will list the files in this folder now, then read the README.\n"
                               "</tool_call>", True),
                 "xml": ("Reading.\n<tool_call>\n<function=read>\n<parameter=path>\n/tmp/a\n</parameter>\n</function>\n"
                         "</tool_call>", True)}
        for name, (s, held) in texts.items():
            seen = set()
            for n in (None, 4, 1):
                pieces = []
                for i, x in enumerate(re.split(r"(<tool_call>|<function=[^>\n]*>)", s)):
                    pieces += [x] if i % 2 or n is None else [x[j:j + n] for j in range(0, len(x), n)]
                hold = ToolMarkupHold(armed=True)
                sent = "".join(e.text or "" for e in hold.push([Event("content", x) for x in pieces if x]))
                seen.add((sent, hold.text))
            with self.subTest(text=name):
                self.assertEqual(len(seen), 1, seen)
                self.assertEqual(bool(seen.pop()[1]), held)


class Retry(unittest.TestCase):
    def run_reply(self, scripts, max_tokens=2000, tools=None, sampling=None, template=None):
        class Rec(MockEngine):
            def __init__(self, tok, sc):
                super().__init__(tok, sc, max_context=200000)
                self.prompts = []

            def generate(self, ids, *a, **k):
                self.prompts.append(list(ids))
                yield from super().generate(ids, *a, **k)

        tok = ByteTokenizer()
        engine = Rec(tok, scripts)
        svc = Service(engine, tok, template or ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        evs, done = [], None
        for kind, x in svc.run(tok.encode("hi"), False, tools if tools is not None else TOOLS, max_tokens, sampling or {},
                               threading.Event()):
            if kind == "event":
                evs.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text or "" for e in evs if e.kind == "content")
        calls = [e.call.name for e in evs if e.kind == "tool_call"]
        return engine, text, calls, done, tok

    def test_a_reply_that_ends_in_stray_markup_is_written_again_once(self):
        engine, text, calls, done, tok = self.run_reply([STRAY, CALL])
        self.assertEqual(len(engine.prompts), 2)                    # one retry, no more
        self.assertEqual(calls, ["bash"])                           # the rewritten call came through
        self.assertNotIn("<function=", text)                        # the dead markup was held back
        self.assertIn(done["tool_markup_retry"]["reason"], ("fence", "unreadable"))
        self.assertIn("Your last reply ended with a tool call that was not run",
                      tok.decode(engine.prompts[1]))           # the note the retry read

    def test_the_prose_before_the_dead_markup_goes_out(self):
        # the hold keeps everything from the first opener, so the retry gives back the answer's own prose and drops
        # only the block that is no call
        reply = ("first part of the answer.\nthe reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\n"
                 "second part of the answer.\n\n" + CALL)
        engine, text, calls, done, _ = self.run_reply([reply, CALL])
        self.assertEqual(calls, ["bash"])
        self.assertIn("first part of the answer.", text)
        self.assertIn("second part of the answer.", text)
        self.assertIn(done["tool_markup_retry"]["reason"], ("fence", "unreadable"))
        self.assertLess(done["tool_markup_retry"]["chars"], len(CALL) + 40)
        self.assertTrue(text.rstrip().endswith("second part of the answer."))   # the dead block is gone

    def test_an_ordinary_call_is_untouched(self):
        engine, text, calls, done, _ = self.run_reply([CALL])
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(calls, ["bash"])
        self.assertNotIn("tool_markup_retry", done)
        self.assertNotIn("unread_tool_markup", done)

    def test_a_fenced_example_is_not_retried(self):
        example = "the format is:\n```xml\n" + CALL + "\n```\nDone."
        engine, text, calls, done, _ = self.run_reply([example])
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(calls, [])
        self.assertIn("<tool_call>", text)
        self.assertNotIn("tool_markup_retry", done)

    def test_the_report_names_what_the_retry_could_not_fix(self):
        # no room for the note: the reply goes out as it is, and the done line says what it ends in
        engine, text, calls, done, _ = self.run_reply([STRAY], max_tokens=300)
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn("unread_tool_markup", done)
        self.assertIn(done["unread_tool_markup"]["reason"], ("fence", "unreadable"))

    # (Lapilli, v0.16) the retry, upstream's 54a12eadb (our 91e801c10), with Basalt's hold
    def test_a_closed_block_written_another_way_is_written_again(self):
        # (v0.16, the second and third reviews) a block the parser read as no call: JSON in a code fence, a call written
        # bash(...), the name alone on its line then its parameters, a shell command, JSON with no brace, YAML, a sentence or
        # two. Held, and written again, as Basalt does
        for body in ('```json\n{"name": "bash", "arguments": {"command": "ls"}}\n```', 'bash(command="ls -la")',
                     "bash\n<parameter=command>\nls -la\n</parameter>", 'bash\n{"command": "ls -la"}', "ls -la /tmp",
                     '"name": "bash", "arguments": {"command": "ls"}', "name: bash\narguments:\n  command: ls",
                     "I will list the files now.", "read the file /tmp/a",
                     "I will list the files in this folder now, then read the README to see what it does.",
                     "I will list the files in this folder.\nThen I will read the README to see what it does.",
                     "I will list the files.\n\nThen read them."):
            with self.subTest(body=body[:12]):
                engine, text, calls, done, _ = self.run_reply([f"Listing the files.\n<tool_call>\n{body}\n</tool_call>", CALL])
                self.assertEqual(len(engine.prompts), 2)
                self.assertEqual(calls, ["bash"])
                self.assertEqual(done["tool_markup_retry"]["reason"], "unreadable")
                self.assertEqual(text, "Listing the files.\n")

    def test_the_retry_turn_opens_as_the_models_own_template_does(self):
        # Qwen3.5's family (the Flash-Next and Tinfield-1, the 27B and DaisyRose-27B, Qwen3.6-35B-A3B) writes thinking off with
        # newlines: the bundled template (Strata's, for the Flash-Next), the Flash-Next pack's own (the fixture: its template
        # as the server's /props gave it, Qwen3.8-FN-UD-Q4_K_XL.basalt) and Qwen3.6-35B-A3B's (the fixture)
        fixtures = ROOT / "serve/tests/fixtures"
        for template in (None, *(ChatTemplate((fixtures / f).read_text(encoding="utf-8"))
                                 for f in ("qwen38_flash_next_chat_template.jinja", "qwen36_chat_template.jinja"))):
            engine, _, _, done, tok = self.run_reply([STRAY, CALL], template=template)
            self.assertIn("tool_markup_retry", done)
            self.assertTrue(tok.decode(engine.prompts[1]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        # Qwen4-35B-A3B: the dialect the server picks for its pack (its chat protocol), with Qwen's own encoder, built as
        # build_model builds it; Qwen's reference (the golden file) writes thinking off, with tools, as `<think></think>`
        from serve.engine.mock import MockEngine
        from serve.models import dialect_for
        from serve.models.qwen4 import QWEN4_PROTOCOL
        from serve.tests.test_qwen4_encoder import GOLDEN, Tok
        from serve.util.lazy import Lazy
        case = next(c for c in GOLDEN["render"] if c["name"] == "thinking off with tools")
        want = "".join(s for s, _ in case["segments"]).rsplit("<|im_start|>assistant\n", 1)[1]
        dialect, tok = dialect_for("qwen4exp", None, QWEN4_PROTOCOL), Tok()
        svc = Service(MockEngine(tok, ["x"]), tok, Lazy(lambda: dialect.template("")), dialect=dialect)
        self.assertEqual((type(dialect).__name__, want), ("Qwen4", "<think></think>"))
        self.assertEqual(svc._thinking_off_opening(), want)

    def test_the_retry_never_opens_with_the_thinking_on(self):
        # The guard's two branches, on two templates MADE UP for them (no model's): one that leaves enable_thinking out and
        # opens the thinking anyway gets the constant (Qwen3.5's form), one that writes no thinking at all gets nothing
        on = ChatTemplate("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                          "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}")
        engine, _, _, done, tok = self.run_reply([STRAY, CALL], template=on)
        self.assertIn("tool_markup_retry", done)
        self.assertTrue(tok.decode(engine.prompts[1]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        none = ChatTemplate("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
        engine, _, _, done, tok = self.run_reply([STRAY, CALL], template=none)
        self.assertIn("tool_markup_retry", done)
        self.assertTrue(tok.decode(engine.prompts[1]).endswith("<|im_end|>\n<|im_start|>assistant\n"))

    def test_a_stop_strings_held_tail_goes_with_the_dropped_block(self):
        # the dead block ends in a blank line, which the stop string "\n\nUser:" holds back: it goes with the block, and the
        # retry's own "User: ..." is no stop string
        engine, text, calls, done, _ = self.run_reply([STRAY + "\n\n", "User: the files are listed."],
                                                      sampling={"stop": ["\n\nUser:"]})
        self.assertEqual(len(engine.prompts), 2)
        self.assertIn(done["tool_markup_retry"]["reason"], ("fence", "unreadable"))
        self.assertTrue(text.endswith("User: the files are listed."), text[-80:])
        self.assertNotIn("<tool_call>\n<function=bash>", text)


if __name__ == "__main__":
    unittest.main()
