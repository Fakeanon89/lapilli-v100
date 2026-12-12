"""(Lapilli, v0.14) The single turn of an engine of one slot: the order of arrival kept however long one waits, a request's priority
before it, and a lock all the same."""
import json
import random
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from serve import service as service_module
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer
from serve.util.turn import Turn

ROOT = Path(__file__).resolve().parents[2]


def until(test, seconds=5.0):
    end = time.monotonic() + seconds
    while not test():
        if time.monotonic() > end:
            raise AssertionError("it did not come")
        time.sleep(0.002)


class TheTurn(unittest.TestCase):
    def wait(self, turn, name, order, priority=0, place=None):
        """One who waits with its place until it has the turn, and holds it a moment."""
        place = place or turn.place(priority)

        def go():
            turn.acquire(place=place)
            order.append(name)
            time.sleep(0.002)
            turn.release()
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t

    def test_each_keeps_its_place(self):
        """Asking again does not send one behind those that came after (threading.Lock: 4 5 6 7 1 2 3)."""
        turn, order = Turn(), []
        turn.acquire()
        places = [turn.place() for _ in range(8)]
        for k in (0, 1, 2):                                  # the first three have asked once already: they ask again, the last of all
            self.assertFalse(turn.acquire(timeout=0.01, place=places[k]))
        waiting = []
        for n, k in enumerate((3, 4, 5, 6, 7, 2, 0, 1)):
            waiting.append(self.wait(turn, k, order, place=places[k]))
            until(lambda: len(turn._line) == n + 1)
        turn.release()
        for t in waiting:
            t.join(5)
        self.assertEqual(order, list(range(8)))

    def test_by_priority_then_by_arrival(self):
        turn, order = Turn(), []
        turn.acquire()
        waiting = [self.wait(turn, name, order, p) for name, p in (("a", 0), ("later", 5), ("b", 0), ("urgent", -10), ("c", 0), ("urgent too", -10))]
        until(lambda: len(turn._line) == 6)
        turn.release()
        for t in waiting:
            t.join(5)
        self.assertEqual(order, ["urgent", "urgent too", "a", "b", "c", "later"])

    def test_who_has_left_holds_nobody_up(self):
        turn, order = Turn(), []
        turn.acquire()
        first = turn.place(-1)
        self.assertFalse(turn.acquire(timeout=0.02, place=first))        # it has gone to write to its client, and may not come back
        t = self.wait(turn, "second", order)
        until(lambda: turn._line)
        turn.release()
        t.join(5)
        self.assertEqual(order, ["second"])

    def test_a_lock_all_the_same(self):
        turn = Turn()
        with self.assertRaises(RuntimeError):
            turn.release()
        self.assertTrue(turn.acquire(blocking=False))
        self.assertTrue(turn.locked())
        self.assertFalse(turn.acquire(blocking=False))
        t = time.monotonic()
        self.assertFalse(turn.acquire(timeout=0.05))
        self.assertGreater(time.monotonic() - t, 0.04)
        threading.Thread(target=turn.release).start()                    # another thread may give it back, as with a Lock
        with turn:
            self.assertTrue(turn.locked())
        self.assertFalse(turn.locked())
        self.assertEqual(turn._line, [])

    def test_one_at_a_time(self):
        turn, inside, most, done = Turn(), [0], [0], []

        def go(k):
            rnd = random.Random(k)
            for _ in range(20):
                if turn.acquire(timeout=rnd.choice((-1, 0.001, 0.5)), place=turn.place(rnd.randrange(-1, 2))):
                    inside[0] += 1
                    most[0] = max(most[0], inside[0])
                    time.sleep(0)
                    inside[0] -= 1
                    turn.release()
            done.append(k)
        threads = [threading.Thread(target=go, args=(k,), daemon=True) for k in range(40)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual((len(done), most[0], turn.locked(), turn._line), (40, 1, False, []))


class OneSlot(unittest.TestCase):
    """Through this server's own HTTP, on an engine that runs one request at a time."""

    def setUp(self):
        self.order, case = [], self
        self.gate = threading.Event()

        class Engine(MockEngine):
            def generate(self, ids, *a, **k):
                text = ids.text if hasattr(ids, "text") else bytes(int(i) for i in ids if int(i) < 256).decode("utf-8", "replace")
                name = text.split("NAME-")[-1][0]            # the raw route gives the text, the engine tokenizes it
                case.order.append(name)
                while name == "0" and not case.gate.wait(0.01):
                    yield None
                yield from super().generate(ids, *a, **k)
        tok = ByteTokenizer()
        self.svc = Service(Engine(tok, ["ok"]), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        beat = service_module.QUEUE_BEAT_S
        service_module.QUEUE_BEAT_S = 0.03
        self.addCleanup(setattr, service_module, "QUEUE_BEAT_S", beat)

    def ask(self, name, path="/v1/chat/completions", **more):
        body = {"model": "basalt", "max_tokens": 4, **more}
        body.update({"prompt": f"NAME-{name}"} if path == "/v1/completions" else
                    {"messages": [{"role": "user", "content": f"NAME-{name}"}], "reasoning_effort": "none"})
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t = threading.Thread(target=lambda: urllib.request.urlopen(req, timeout=30).read(), daemon=True)
        t.start()
        return t

    def run_in_line(self, *asked):
        threads = [self.ask("0")]
        until(lambda: self.order == ["0"])
        for k, (name, more) in enumerate(asked):
            threads.append(self.ask(name, **more))
            until(lambda: self.svc.status.get("queued") == k + 1)
        time.sleep(0.1)                                                  # each has asked again several times
        service_module.QUEUE_BEAT_S = 30.0
        time.sleep(0.1)
        until(lambda: len(self.svc.fifo._line) == len(asked))            # and now asks for long: nobody is away when the turn comes
        self.gate.set()
        for t in threads:
            t.join(10)
        return "".join(self.order[1:])

    def test_first_come_first_served(self):
        self.assertEqual(self.run_in_line(*((str(k), {}) for k in range(1, 8))), "1234567")

    def test_a_priority_goes_first(self):
        self.assertEqual(self.run_in_line(("1", {}), ("2", {"priority": 3}), ("3", {"path": "/v1/completions"}), ("4", {"priority": -1}),
                                          ("5", {"priority": -1, "path": "/v1/completions"})), "45132")


if __name__ == "__main__":
    unittest.main()
