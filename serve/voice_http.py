"""(Lapilli, v0.14, the voice) A voice conversation without a WebSocket.

Safari lets one open a page whose certificate this server made, after a warning, then refuses that page's WebSocket; some proxies refuse
every WebSocket. Requests pass where the page passed, so the same conversation (serve/voice_session.py) can also go over them:
    POST /api/voice/talk        the first message, {"type": "start", ...}. The answer is all that this side says, as long as it lasts;
                                first {"type": "talk", "id": ID}
    POST /api/voice/talk/ID     what the client says, one message or several
Both ways a message is a kind (1 byte: T a text, B bytes, P nothing but a sign of life, to be given back, C the end, V nothing at all), its
length (4 bytes, little-endian), then itself.

V pushes the others: a browser may keep the end of an answer's last piece until something follows it (WebKit: measured, « said » came nine
seconds late, with the next sign of life)."""
from __future__ import annotations

import collections
import secrets
import struct
import threading

HEAD = struct.Struct("<cI")
TALK_MAX = 1 << 20                           # bytes of one request's messages
WAITING_MAX, WAITING_BYTES = 2048, 4 << 20   # messages nobody has read yet, and their bytes: two minutes of sound
PUSH_S, PUSH = 0.03, bytes(1024)             # how long after the last message it is pushed, and with what


def messages(body: bytes) -> list[tuple[bytes, bytes]]:
    """The (kind, message) pairs of a request."""
    out, at = [], 0
    while at < len(body):
        if len(body) - at < HEAD.size:
            raise ValueError("a message ends in its header")
        kind, n = HEAD.unpack_from(body, at)
        at += HEAD.size
        if kind not in b"TBPC" or n > len(body) - at:
            raise ValueError("a message of an unknown kind, or longer than its request")
        out.append((kind, body[at: at + n]))
        at += n
    return out


class Box:
    """What the client has said and nobody has read yet."""

    def __init__(self):
        self.cv = threading.Condition()
        self.waiting: collections.deque = collections.deque()
        self.bytes = 0

    def put(self, message, size: int = 0, timeout: float = 0.0) -> bool:
        """False: there was no room for it in this time. A message alone always has some."""
        with self.cv:
            if not self.cv.wait_for(lambda: not self.waiting or (len(self.waiting) < WAITING_MAX and self.bytes + size <= WAITING_BYTES), timeout):
                return False
            self.waiting.append((message, size))
            self.bytes += size
            self.cv.notify_all()
            return True

    def get(self, timeout: float):
        """The next one, in a tuple; None: nothing came in this time."""
        with self.cv:
            if not self.cv.wait_for(lambda: self.waiting, timeout):
                return None
            message, size = self.waiting.popleft()
            self.bytes -= size
            self.cv.notify_all()
            return (message,)


class Talk:
    """What a conversation needs of a WebSocket (serve/util/websocket.py), under the same names."""

    def __init__(self, write, timeout: float):
        self.id = secrets.token_urlsafe(24)
        self.write, self.timeout = write, timeout            # write: into the endless answer
        self.lock = threading.Lock()
        self.box = Box()
        self.over = False
        self.goodbye = False                                 # the client left on purpose: not a link that broke
        self.fresh = threading.Event()                       # a message went out, and nothing after it yet
        threading.Thread(target=self._push, daemon=True, name="voice-push").start()

    def take(self, body: bytes) -> None:
        """A request of the client's."""
        for kind, data in messages(body):
            self.goodbye |= kind == b"C"
            if not self.box.put(None if kind == b"C" else data.decode("utf-8") if kind == b"T" else data if kind == b"B" else b"", len(data), 5.0):
                raise ValueError("more than this conversation can read")

    def receive(self) -> str | bytes | None:
        """The next message; None once it is over, or the client silent for too long."""
        while not self.over:
            got = self.box.get(self.timeout)
            if got is None:
                return None
            if got[0] != b"":                                # a sign of life
                return got[0]
        return None

    def _send(self, kind: bytes, data: bytes) -> None:
        with self.lock:
            if self.over:
                raise ConnectionError("the conversation is over")
            try:
                self.write(HEAD.pack(kind, len(data)) + data)
            except (OSError, ValueError) as e:               # the client has left (a ValueError: the file was closed)
                self.over = True
                self._wake()
                self.fresh.set()
                raise ConnectionError(str(e)) from None
        if kind != b"V":
            self.fresh.set()

    def _push(self) -> None:
        while True:
            self.fresh.wait()
            self.fresh.clear()
            while self.fresh.wait(PUSH_S):                   # others follow
                self.fresh.clear()
                if self.over:
                    return
            try:
                self._send(b"V", PUSH)
            except ConnectionError:
                return

    def _wake(self) -> None:
        self.box.put(None)                                   # no room: it is reading, and sees that it is over

    def send_text(self, text: str) -> None:
        self._send(b"T", text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send(b"B", data)

    def ping(self, data: bytes = b"") -> None:
        self._send(b"P", b"")

    def drop(self) -> None:
        """The link is dead (as WebSocket.drop)."""
        self.over = True
        self._wake()
        self.fresh.set()

    def close(self, code: int = 1000, reason: str = "") -> None:
        try:
            self._send(b"C", struct.pack("<H", code) + reason.encode("utf-8"))
        except ConnectionError:
            return
        self.over = True
        self._wake()
        self.fresh.set()
