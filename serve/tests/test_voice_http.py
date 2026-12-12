"""(Lapilli, v0.14) What a conversation over plain requests keeps of what nobody has read yet: bounded, in messages and in bytes. The
conversation itself is test_voice_session's, over requests."""
import threading
import time
import unittest

from serve import voice_http as H


class Waiting(unittest.TestCase):
    def test_in_order(self):
        box = H.Box()
        self.assertIsNone(box.get(0.01))
        for m in ("a", b"b", None):
            self.assertTrue(box.put(m, 1))
        self.assertEqual([box.get(0.01) for _ in range(4)], [("a",), (b"b",), (None,), None])
        threading.Timer(0.1, box.put, ("late",)).start()
        self.assertEqual(box.get(5), ("late",))

    def test_so_many_bytes_at_most(self):
        box, piece = H.Box(), bytes(1 << 20)
        kept = 0
        while box.put(piece, len(piece)):
            kept += len(piece)
        self.assertEqual(kept, H.WAITING_BYTES)
        t = threading.Timer(0.1, box.get, (1,))
        t.start()
        self.assertTrue(box.put(piece, len(piece), 5.0))                     # it waits for room
        while box.get(0.01):
            pass
        self.assertEqual(box.bytes, 0)
        self.assertTrue(box.put(b"x", 2 * H.WAITING_BYTES))                  # one alone always has some
        self.assertFalse(box.put(b"y", 1))

    def test_so_many_messages_at_most(self):
        box = H.Box()
        n = 0
        while box.put("", 0):
            n += 1
        self.assertEqual(n, H.WAITING_MAX)

    def test_a_conversation_nobody_reads(self):
        """Sound sent while the ear is loading: refused once there is too much of it, and the conversation still ends."""
        talk = H.Talk(lambda data: None, timeout=5)
        body = (H.HEAD.pack(b"B", 1 << 18) + bytes(1 << 18)) * 3
        real, t0 = H.Box.put, time.monotonic()
        H.Box.put = lambda self, m, size=0, timeout=0.0: real(self, m, size, min(timeout, 0.05))
        self.addCleanup(setattr, H.Box, "put", real)
        with self.assertRaisesRegex(ValueError, "more than this conversation can read"):
            for _ in range(1000):
                talk.take(body)
        self.assertLessEqual(talk.box.bytes, H.WAITING_BYTES)
        talk.close()
        self.assertIsNone(talk.receive())
        self.assertLess(time.monotonic() - t0, 3)


if __name__ == "__main__":
    unittest.main()
