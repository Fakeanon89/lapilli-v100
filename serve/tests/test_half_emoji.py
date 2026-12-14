"""(Lapilli) Half of an emoji alone, in what a client sends and in what a model writes: U+FFFD, never a refusal nor a lost reply."""
import http.client
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, OutputParser
from serve.handler import serve
from serve.models.deepseek41 import DeepseekParser
from serve.models.ernie55 import Ernie55Parser
from serve.models.gemma4 import Gemma4Parser
from serve.models.glm5next import GlmParser
from serve.models.hy4flash import OFFICIAL_SUFFIX, Hy4Flash, Tags
from serve.models.inkling2 import Inkling2Parser
from serve.service import Service
from serve.util.text import ByteTokenizer, read_json

ROOT = Path(__file__).resolve().parents[2]
ESCAPE = "\\ud83d"                          # as JSON writes it: six characters
HALF, LOST = "\ud83d", "�"
SCHEMA = {"type": "object", "properties": {"o": {"type": "object"}}}


class ReadJson(unittest.TestCase):
    def test_half_a_pair_alone_is_the_replacement_character(self):
        for text, want in (('"a \\ud83d b"', "a � b"), ('"\\uDE00"', LOST), ('"\\ud83d\\ud83d\\ude00"', LOST + "\U0001F600"),
                           ('"\\ud83d\\ude00"', "\U0001F600"), ('{"\\ud83d": ["\\ud83d", 1.50, null, true]}', {LOST: [LOST, 1.5, None, True]}),
                           ('"\\\\ud83d"', ESCAPE), ('"\\u00e9"', "é"), ("[1, 2]", [1, 2])):
            self.assertEqual(read_json(text), want, text)
            self.assertEqual(read_json(text.encode()), want, text)
        self.assertEqual(read_json('"a\nb\\ud83d"', strict=False), "a\nb" + LOST)
        with self.assertRaises(ValueError):
            read_json('"\\ud83d')


class FromTheModel(unittest.TestCase):
    """A call whose JSON stops in the middle of an emoji's two escapes, as each dialect writes it."""

    def test_every_reader_gives_a_call_that_can_be_sent(self):
        tools = [{"name": "f", "parameters": SCHEMA}]
        t, value = Tags(OFFICIAL_SUFFIX), '{"a": "x ' + ESCAPE + '"}'
        for parser, text in (
                (OutputParser(thinking=False, tools=tools, stream_tools=True), f"<tool_call>\n<function=f>\n<parameter=o>\n{value}\n</parameter>\n</function>\n</tool_call>"),
                (Hy4Flash().parser(False, tools), f"{t.calls}{t.call}f{t.key}o{t.key_end}{t.value}{value}{t.value_end}{t.call_end}{t.calls_end}"),
                (Ernie55Parser(False, tools), f'<ernie:tool_call>\n<invoke name="f"><parameter name="o">{value}</parameter></invoke>\n</ernie:tool_call>'),
                (GlmParser(False, tools), f"<tool_call>f<arg_key>o</arg_key><arg_value>{value}</arg_value></tool_call>"),
                (DeepseekParser(False, tools), '<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n<｜DSML｜ parameter name="o" string="false">'
                                               f"{value}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
                (Gemma4Parser(False, tools), "<|tool_call>call:f{o:" + value + "}<tool_call|>"),
                (Inkling2Parser(False, tools), '<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"o":' + value + "}}<|end_message|>")):
            with self.subTest(parser=type(parser).__name__):
                events = [e for c in text for e in parser.feed(c)] + parser.finish()
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"o": {"a": "x " + LOST}}])
                streamed = "".join(e.text for e in events if e.kind == "tool_args").encode()      # no surrogate: it can be sent
                self.assertEqual(read_json(streamed), {"o": {"a": "x " + LOST}})

    def test_the_reply_reaches_the_client_in_every_api(self):
        text = ('x</think>\n\nNoted.\n\n<tool_call>\n<function=f>\n<parameter=o>\n{"a": "x ' + ESCAPE
                + '"}\n</parameter>\n</function>\n</tool_call>')
        for path, body in (
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}],
                                          "tools": [{"type": "function", "function": {"name": "f", "parameters": SCHEMA}}]}),
                ("/v1/messages", {"max_tokens": 500, "messages": [{"role": "user", "content": "x"}], "thinking": {"type": "adaptive"},
                                  "tools": [{"name": "f", "input_schema": SCHEMA}]}),
                ("/v1/responses", {"input": "x", "tools": [{"type": "function", "name": "f", "parameters": SCHEMA}]})):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    status, data, _ = ask(text, path, {**body, "stream": stream})
                    self.assertEqual((status, "codec can't encode" in data), (200, False), data[-300:])
                    self.assertIn(LOST, data)


class FromTheClient(unittest.TestCase):
    """What a JavaScript client sends when it cuts a text in the middle of an emoji, in the text and in a past call."""

    def test_the_conversation_goes_on_in_every_api(self):
        args = '{"a": "x ' + ESCAPE + '"}'
        for path, body, n in (
                ("/v1/chat/completions", {"messages": [
                    {"role": "user", "content": "cut " + HALF}, {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": args}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "done " + HALF}]}, 3),
                ("/v1/messages", {"max_tokens": 50, "messages": [
                    {"role": "user", "content": "cut " + HALF}, {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "c1", "name": "f", "input": {"a": "x " + HALF}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "done " + HALF}]}]}, 3),
                ("/v1/responses", {"input": [
                    {"role": "user", "content": "cut " + HALF}, {"type": "function_call", "call_id": "c1", "name": "f", "arguments": args},
                    {"type": "function_call_output", "call_id": "c1", "output": "done " + HALF}]}, 3),
                ("/v1/completions", {"prompt": "cut " + HALF, "max_tokens": 5}, 1)):
            with self.subTest(path=path):
                status, data, prompt = ask("ok", path, body)
                self.assertEqual(status, 200, data[:300])
                self.assertEqual(prompt.count(LOST), n, prompt[-400:])


def ask(script, path, body):
    """(status, the answer's text, the prompt the engine read) of one request to a server whose model writes `script`."""
    tok = ByteTokenizer()
    engine = MockEngine(tok, script, max_context=9000)
    server = serve(Service(engine, tok, ChatTemplate.from_file(ROOT / "serve" / "chat_template.jinja")), port=0)
    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    try:
        c.request("POST", path, json.dumps({"model": "m", **body}), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read().decode(), tok.decode(engine.last_prompt)
    finally:
        c.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    unittest.main()
