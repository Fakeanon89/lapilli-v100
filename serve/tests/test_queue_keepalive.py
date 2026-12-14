"""A request waiting for its turn, or whose tool argument is held back, keeps the stream alive."""
import contextlib
import io
import json
import shutil
import threading
import unittest
import urllib.request
from unittest.mock import Mock, patch
from pathlib import Path

from serve import handler as handler_module
from serve import prompt as prompt_module
from serve import service as service_module
from serve.engine.errors import EngineError
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_image_sources import DATA, RecordingVision
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "put", "parameters": {"properties": {"items": {"type": "array"}}}}]
CALL = "</think>\n\n<tool_call>\n<function=put>\n<parameter=items>\n[1, 2, 3, 4, 5, 6, 7, 8, 9]\n</parameter>\n</function>\n</tool_call>"


def service(script, delay_s=0.0):
    tok = ByteTokenizer()
    engine = MockEngine(tok, script, max_context=4096, delay_s=delay_s)
    return Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")), tok


def run(svc, tok, cancel=None, tools=None):
    ids = tok.encode("hi")
    return svc.run(ids, True, tools, 200, {}, cancel or threading.Event())


class QueueKeepAlive(unittest.TestCase):
    def setUp(self):
        self.beat = service_module.QUEUE_BEAT_S
        service_module.QUEUE_BEAT_S = 0.02

    def tearDown(self):
        service_module.QUEUE_BEAT_S = self.beat

    def test_a_waiting_request_pings_then_runs(self):
        svc, tok = service("</think>\n\nok")
        svc.fifo.acquire()
        gen = run(svc, tok)
        self.assertEqual(next(gen)[0], "ping")
        self.assertEqual(next(gen)[0], "ping")
        self.assertEqual(svc.status["queued"], 1)
        svc.fifo.release()
        kinds = [k for k, _ in gen]
        self.assertEqual(kinds[-1], "done")
        self.assertEqual(svc.status["queued"], 0)

    def test_a_cancelled_waiting_request_gives_its_place_up(self):
        svc, tok = service("</think>\n\nok")
        cancel = threading.Event()
        svc.fifo.acquire()
        gen = run(svc, tok, cancel)
        self.assertEqual(next(gen)[0], "ping")
        cancel.set()
        self.assertEqual([k for k, _ in gen], ["done"])
        self.assertEqual(svc.status["queued"], 0)
        self.assertEqual(svc.engine.requests, [])
        svc.fifo.release()

    def test_cancelled_request_does_not_start_when_fifo_becomes_free(self):
        for mode in ("chat", "raw"):
            with self.subTest(mode=mode):
                svc, tok = service("ok")
                cancel = threading.Event()

                def request(event):
                    if mode == "raw":
                        return svc.run_raw(tok.encode("hi"), 200, {}, event)
                    return run(svc, tok, event)

                with svc.fifo:
                    gen = request(cancel)
                    self.assertEqual(next(gen)[0], "ping")
                    self.assertEqual(svc.status["queued"], 1)
                    cancel.set()
                # The prior request released the FIFO before the waiting generator resumed.
                with patch.object(svc, "ensure_loaded", wraps=svc.ensure_loaded) as load:
                    events = list(gen)
                self.assertEqual(svc.engine.requests, [])
                load.assert_not_called()
                self.assertEqual([(kind, data["finish"]) for kind, data in events], [("done", "cancel")])
                self.assertEqual(svc.status["queued"], 0)
                self.assertEqual(len(svc.waiting), 0)
                self.assertTrue(svc.fifo.acquire(blocking=False))
                svc.fifo.release()
                self.assertEqual(list(request(threading.Event()))[-1][0], "done")
                self.assertTrue(svc.engine.requests)

    def test_cancel_during_fifo_acquire_releases_the_turn(self):
        svc, tok = service("ok")
        cancel = threading.Event()
        lock = svc.fifo
        fifo = Mock(wraps=lock)

        def acquire(*args, **kwargs):
            got = lock.acquire(*args, **kwargs)
            if got:
                cancel.set()
            return got

        fifo.acquire.side_effect = acquire
        with patch.object(svc, "fifo", fifo):
            events = list(run(svc, tok, cancel))
        self.assertEqual(svc.engine.requests, [])
        self.assertEqual([(kind, data["finish"]) for kind, data in events], [("done", "cancel")])
        fifo.release.assert_called_once_with()
        self.assertTrue(lock.acquire(blocking=False))
        lock.release()

    def test_a_request_closed_while_waiting_is_no_longer_queued(self):
        svc, tok = service("ok")
        svc.fifo.acquire()
        gen = run(svc, tok)
        next(gen)
        gen.close()
        self.assertEqual(svc.status["queued"], 0)
        svc.fifo.release()


class CountingEngine(MockEngine):
    """An engine that takes text and counts it when the request's turn comes; `err` ends the request then."""
    takes_text = True
    err = None

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        if self.err is not None:
            raise self.err
        ids, max_new = ids.resolve(max_new, self.max_context)
        yield None
        yield from super()._run(ids, max_new, sampling, cancel, embeddings)


class WaitingStream(unittest.TestCase):
    """(Lapilli) The one turn is taken by a long answer: what the stream of the next request carries meanwhile, in each API."""
    APIS = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "hi"}]},
            "/v1/messages": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200},
            "/v1/responses": {"input": "hi"}, "/v1/completions": {"prompt": "hi"}}

    def setUp(self):
        for where, beat in ((service_module, "QUEUE_BEAT_S"), (handler_module, "QUEUE_BEAT_S"), (prompt_module, "PRIMED_HOLD_S")):
            p = patch.object(where, beat, 0.02)
            p.start()
            self.addCleanup(p.stop)
        self.start(CountingEngine(ByteTokenizer(), "</think>\n\nok", max_context=4096))

    def start(self, engine, **more):
        self.engine = engine
        self.svc = Service(engine, engine.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), **more)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def waited(self, path) -> str:
        """What a stream receives once the turn is its own, after three signs of life while it was not (self.meanwhile)."""
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "basalt", "stream": True, **self.APIS[path]}).encode())
        self.svc.fifo.acquire()
        try:
            with contextlib.redirect_stdout(io.StringIO()), urllib.request.urlopen(req, timeout=10) as r:
                beats, self.meanwhile = 0, []
                while beats < 3:
                    line = r.readline().decode()
                    beats += line == ": keep-alive\n" or line == "event: response.in_progress\n"
                    self.meanwhile.append(line)
                self.assertEqual(self.engine.requests, [])
                self.svc.fifo.release()
                return r.read().decode()
        except BaseException:
            self.svc.fifo.release()
            raise

    def test_every_api_sends_signs_of_life_then_the_answer(self):
        for path in self.APIS:
            with self.subTest(path=path):
                self.engine.requests.clear()
                self.assertIn("ok", self.waited(path))
                self.assertEqual(len(self.engine.requests), 1)

    def test_a_stream_whose_picture_waits_for_the_card(self):
        # nothing is encoded while a reply is written: the request waits before the server knows its prompt
        vision = RecordingVision()
        self.addCleanup(shutil.rmtree, vision.dir, ignore_errors=True)
        self.start(MockEngine(ByteTokenizer(), "</think>\n\nok", max_context=4096), vision=vision)
        for path, part in (("/v1/chat/completions", {"type": "image_url", "image_url": {"url": DATA}}),
                           ("/v1/messages", {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": DATA.split(",")[1]}}),
                           ("/v1/responses", {"type": "input_image", "image_url": DATA})):
            with self.subTest(path=path):
                said = [{"role": "user", "content": [part]}]
                self.APIS = {path: {"input": said} if path == "/v1/responses" else {"messages": said, "max_tokens": 200}}
                self.assertIn("ok", self.waited(path))
                self.engine.requests.clear()
                with patch.object(vision, "encode", side_effect=ValueError("image 1 cannot be read")):
                    refused = self.waited(path)       # told in the open stream, with its own code
                self.assertIn("invalid_prompt" if path == "/v1/responses" else "invalid_request_error", refused)
                self.assertIn("image 1 cannot be read", refused)
                if path == "/v1/responses":
                    self.one_stream(self.meanwhile + refused.splitlines(), "response.failed")
        self.assertEqual(len(vision.got), 3)

    def one_stream(self, lines, last):
        """What /v1/responses sends while it waits counts for Codex, which hangs up after 5 minutes of comments: events, of
        one response, numbered on into its answer."""
        events = [e for e in (json.loads(x[6:]) for x in lines if x.startswith("data: ")) if e["type"] != "error"]
        self.assertEqual([e["type"] for e in events[:4]], ["response.created"] + ["response.in_progress"] * 3)
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual((len({e["response"]["id"] for e in events if "response" in e}), events[-1]["type"]), (1, last))

    def test_a_stream_whose_model_loads(self):
        with patch.object(self.svc, "loaded", return_value=False), patch.object(self.svc, "ensure_loaded"):
            for path in self.APIS:
                with self.subTest(path=path):
                    self.engine.requests.clear()
                    said = self.waited(path)
                    self.assertIn("ok", said)
                    if path == "/v1/responses":
                        self.one_stream(self.meanwhile + said.splitlines(), "response.completed")

    def test_a_refusal_after_the_wait_keeps_its_own_code(self):
        self.APIS = {**self.APIS, "/v1/responses": {"input": "x" * 5000}, "/v1/completions": {"prompt": "x" * 5000},
                     "/v1/messages": {"messages": [{"role": "user", "content": "x" * 5000}], "max_tokens": 200},
                     "/v1/chat/completions": {"messages": [{"role": "user", "content": "x" * 5000}]}}
        for path in self.APIS:
            with self.subTest(path=path):
                got = [json.loads(x[6:]) for x in self.waited(path).splitlines() if x.startswith("data: {")][-1]
                if path == "/v1/responses":         # (Codex asks again five times after any other code)
                    self.assertEqual((got["type"], got["response"]["status"], got["response"]["error"]["code"]),
                                     ("response.failed", "failed", "context_length_exceeded"))
                    got = got["response"]
                else:
                    self.assertEqual(got["error"]["type"], "invalid_request_error")
                self.assertIn("request exceeds the context window", got["error"]["message"])

    def test_another_refusal_and_a_failure_of_the_engine(self):
        for err, code, kinds in ((ValueError("sampling top_p: 0 < top_p <= 1"), "invalid_prompt", ("invalid_request_error",) * 2),
                                 (EngineError("verify: a device wait timed out"), "server_error", ("api_error", "server_error"))):
            self.engine.err = err
            self.assertIn(f'"code": "{code}"', self.waited("/v1/responses"))
            self.assertIn(f'"type": "{kinds[0]}"', self.waited("/v1/messages"))
            self.assertIn(f'"type": "{kinds[1]}"', self.waited("/v1/chat/completions"))


class HeldArgumentKeepAlive(unittest.TestCase):
    def test_a_held_back_argument_pings(self):
        beat = service_module.KEEPALIVE_S
        service_module.KEEPALIVE_S = 0.03
        try:
            svc, tok = service(CALL, delay_s=0.01)
            kinds = [k for k, _ in run(svc, tok, tools=TOOLS)]
        finally:
            service_module.KEEPALIVE_S = beat
        self.assertIn("ping", kinds)
        self.assertEqual(kinds[-1], "done")


if __name__ == "__main__":
    unittest.main()
