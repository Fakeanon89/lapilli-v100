"""A reply whose token cap falls inside a tool call: the call is cut, so it is neither run nor sent as the answer's text."""
from __future__ import annotations

import itertools
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
CALL = ("<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n"
        "</tool_call>")


class CutCall(unittest.TestCase):
    def run_reply(self, reply, max_tokens, stream_tools):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, [reply], max_context=200000), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        evs, done = [], None
        for kind, x in svc.run(tok.encode("hi"), False, TOOLS, max_tokens, {}, threading.Event(),
                               stream_tools=stream_tools):
            if kind == "event":
                evs.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text or "" for e in evs if e.kind == "content")
        return text, [e.call.name for e in evs if e.kind == "tool_call"], done

    def test_a_call_cut_at_max_tokens_is_no_answer_text(self):
        head = "answer text.\n\n"
        for tail, stream in itertools.product(("", "second call:\n" + CALL + "\n"), (False, True)):
            with self.subTest(earlier_call=bool(tail), stream=stream):
                reply = (CALL + "\n" + tail if tail else head) + CALL
                text, calls, done = self.run_reply(reply, len(reply) - 40, stream)
                self.assertEqual(done["finish"], "length")
                self.assertNotIn("<function=", text)
                self.assertEqual(calls, ["bash", "bash"] if tail else [])
                if not tail:
                    self.assertEqual(text.strip(), "answer text.")

    def test_a_call_cut_before_its_name_is_no_answer_text_either(self):
        # streamed, a call is announced by its name: one cut before it is still the markup of a call
        reply = "answer text.\n\n" + CALL
        for stream in (False, True):
            with self.subTest(stream=stream):
                text, calls, done = self.run_reply(reply, reply.index("bash>") + 2, stream)
                self.assertEqual((text.strip(), calls, done["finish"]), ("answer text.", [], "length"))

    def test_a_reply_that_stops_inside_a_call_still_shows_it(self):
        # the model ended its turn there: nothing cut it, so what it wrote is its answer
        reply = "answer text.\n\n" + CALL[:60]
        text, calls, done = self.run_reply(reply, 2000, False)
        self.assertNotEqual(done["finish"], "length")
        self.assertIn("<function=bash>", text)
        self.assertEqual(calls, [])
