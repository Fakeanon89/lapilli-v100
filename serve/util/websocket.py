"""(Lapilli, v0.14, the voice) WebSocket (RFC 6455) over this server's own connections, with the standard library alone.

The voice needs sound both ways at once: the page's microphone up, the spoken answer down. Plain HTTP gives one way at a time,
so the voice's route upgrades its connection (upgrade(), from a request handler); the same framing, seen from the other side,
talks to a companion that serves WebSocket (connect(), to 127.0.0.1).

What is here is the protocol whole, minus the extensions (none is offered, so none is used): text and binary messages,
fragments, pings answered, pongs, a clean close with its code, and the limits a server needs (a message's size, a read's
deadline). One thread reads; any thread may send."""
from __future__ import annotations

import base64
import binascii
import hashlib
import os
import socket
import struct
import threading

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
CONT, TEXT, BINARY, CLOSE, PING, PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
MESSAGE_MAX = 1 << 20                        # bytes of one message, its fragments together
BACK = 4000                                  # a client's close code (4000 to 4999 are the applications'): its link is dead, it comes back by another
# the codes a peer may send in a close frame (RFC 6455, 7.4); 1004 to 1006 and 1015 are never on the wire
_CLOSE_OK = frozenset((1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014))


class WebSocketError(Exception):
    """The peer broke the protocol, or a limit: the close code that says it."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def accept_key(key: str) -> str:
    """The Sec-WebSocket-Accept of a Sec-WebSocket-Key."""
    return base64.b64encode(hashlib.sha1(key.strip().encode("latin-1") + GUID).digest()).decode()


def _xor(data: bytes, mask: bytes) -> bytes:
    """data XOR the 4-byte mask, repeated: on one big integer, so that a frame of sound costs microseconds."""
    n = len(data)
    if not n:
        return b""
    key = (mask * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "little") ^ int.from_bytes(key, "little")).to_bytes(n, "little")


def frame(opcode: int, payload: bytes, mask: bytes | None = None, fin: bool = True) -> bytes:
    """One frame; a client's frames are masked, a server's never."""
    n = len(payload)
    head = bytes([(0x80 if fin else 0) | opcode])
    m = 0x80 if mask is not None else 0
    if n < 126:
        head += bytes([m | n])
    elif n < 1 << 16:
        head += bytes([m | 126]) + struct.pack(">H", n)
    else:
        head += bytes([m | 127]) + struct.pack(">Q", n)
    return head + (mask + _xor(payload, mask) if mask is not None else payload)


class WebSocket:
    """One open connection. rfile reads it (buffered), sock writes it; client: this side is the client (it masks)."""

    def __init__(self, sock: socket.socket, rfile, client: bool = False, message_max: int = MESSAGE_MAX):
        self.sock, self.rfile, self.client, self.message_max = sock, rfile, client, message_max
        self.lock = threading.Lock()             # a frame is written whole
        self.closing = False                     # our close frame went out
        self.closed = False                      # nothing more can be read
        self.close_code: int | None = None       # the peer's, or ours when it broke the protocol

    @property
    def goodbye(self) -> bool:
        """Whether the peer left on purpose, once receive() gave None: not a link that broke."""
        return self.close_code not in (None, BACK)

    def drop(self) -> None:
        """The link is dead: nothing more goes through it, and nothing is said to the peer. Whoever waits there is let go, under Windows at
        the end of its timeout only."""
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:                          # closed already
            pass

    # -------------------------------------------------------------------------------------------------- sending
    def _send(self, opcode: int, payload: bytes) -> None:
        data = frame(opcode, payload, os.urandom(4) if self.client else None)
        with self.lock:
            if self.closing and opcode != CLOSE:
                raise ConnectionError("the WebSocket is closed")
            self.sock.sendall(data)

    def send_text(self, text: str) -> None:
        self._send(TEXT, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send(BINARY, data)

    def ping(self, data: bytes = b"") -> None:
        self._send(PING, data)

    def close(self, code: int = 1000, reason: str = "") -> None:
        """Say goodbye once; the peer's answer, if it comes, ends receive()."""
        with self.lock:
            if self.closing:
                return
            self.closing = True
            try:
                self.sock.sendall(frame(CLOSE, struct.pack(">H", code) + reason.encode("utf-8")[:123],
                                        os.urandom(4) if self.client else None))
            except OSError:
                pass

    # ------------------------------------------------------------------------------------------------- receiving
    def _exact(self, n: int) -> bytes:
        data = self.rfile.read(n) if n else b""
        if len(data) != n:
            raise ConnectionError("the connection ended")
        return data

    def _frame(self) -> tuple[bool, int, bytes]:
        b0, b1 = self._exact(2)
        fin, opcode, masked, n = bool(b0 & 0x80), b0 & 0x0F, bool(b1 & 0x80), b1 & 0x7F
        if b0 & 0x70:
            raise WebSocketError(1002, "a reserved bit is set")
        if opcode not in (CONT, TEXT, BINARY, CLOSE, PING, PONG):
            raise WebSocketError(1002, f"unknown opcode {opcode}")
        if masked == self.client:                # a client masks every frame, a server none
            raise WebSocketError(1002, "the mask is missing" if masked is False else "a server's frame is masked")
        if opcode >= CLOSE and (not fin or n > 125):
            raise WebSocketError(1002, "a control frame is fragmented or too long")
        if n == 126:
            n = struct.unpack(">H", self._exact(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._exact(8))[0]
        if n > self.message_max:
            raise WebSocketError(1009, f"a message is larger than {self.message_max} bytes")
        mask = self._exact(4) if masked else None
        data = self._exact(n)
        return fin, opcode, _xor(data, mask) if mask else data

    def receive(self) -> str | bytes | None:
        """The next message: text as str, binary as bytes; None once the connection is over (closed, broken, or silent past
        the socket's timeout). Pings are answered here."""
        kind, parts, size = None, [], 0
        try:
            while True:
                fin, opcode, data = self._frame()
                if opcode == PING:
                    self._pong(data)
                    continue
                if opcode == PONG:
                    continue
                if opcode == CLOSE:
                    self._closed_by_peer(data)
                    return None
                if opcode == CONT:
                    if kind is None:
                        raise WebSocketError(1002, "a continuation without a start")
                elif kind is not None:
                    raise WebSocketError(1002, "a new message inside a fragmented one")
                else:
                    kind = opcode
                size += len(data)
                if size > self.message_max:
                    raise WebSocketError(1009, f"a message is larger than {self.message_max} bytes")
                parts.append(data)
                if fin:
                    whole = b"".join(parts)
                    if kind == BINARY:
                        return whole
                    try:
                        return whole.decode("utf-8")
                    except UnicodeDecodeError:
                        raise WebSocketError(1007, "a text message is not UTF-8") from None
        except WebSocketError as e:
            self.closed, self.close_code = True, e.code
            self.close(e.code, str(e))
            return None
        except (OSError, ValueError):            # the peer left, or stayed silent (a ValueError: the file was closed)
            self.closed = True
            return None

    def _pong(self, data: bytes) -> None:
        try:
            self._send(PONG, data)
        except (ConnectionError, OSError):
            pass

    def _closed_by_peer(self, data: bytes) -> None:
        code = 1005                              # "no status", what an empty close frame means
        if len(data) == 1:
            code = 1002
        elif data:
            code = struct.unpack(">H", data[:2])[0]
            if code not in _CLOSE_OK and not 3000 <= code <= 4999:
                code = 1002
        self.closed, self.close_code = True, code
        self.close(1000 if code == 1005 else code)


# ------------------------------------------------------------------------------------------------------- the handshakes
def refusal(headers) -> str | None:
    """Why this request is not a WebSocket handshake this server takes, or None."""
    if "websocket" not in (headers.get("Upgrade") or "").lower():
        return "this address speaks WebSocket: Upgrade: websocket"
    if "upgrade" not in [x.strip().lower() for x in (headers.get("Connection") or "").split(",")]:
        return "Connection: Upgrade is missing"
    if (headers.get("Sec-WebSocket-Version") or "").strip() != "13":
        return "Sec-WebSocket-Version: 13 only"
    try:
        ok = len(base64.b64decode((headers.get("Sec-WebSocket-Key") or "").strip(), validate=True)) == 16
    except (binascii.Error, ValueError):
        ok = False
    return None if ok else "Sec-WebSocket-Key is not 16 bytes in base64"


def upgrade(handler, timeout: float, message_max: int = MESSAGE_MAX) -> WebSocket:
    """Answer a checked handshake (refusal() is None) from a BaseHTTPRequestHandler and take its connection over. timeout:
    how long the peer may stay silent; whoever runs the session pings more often than that."""
    key = handler.headers["Sec-WebSocket-Key"]
    handler.close_connection = True
    handler.wfile.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                         f"Sec-WebSocket-Accept: {accept_key(key)}\r\n\r\n").encode("latin-1"))
    handler.wfile.flush()
    handler.connection.settimeout(timeout)
    return WebSocket(handler.connection, handler.rfile, message_max=message_max)


def connect(host: str, port: int, path: str = "/", timeout: float = 10.0, message_max: int = 1 << 26) -> WebSocket:
    """Open a WebSocket to a companion of this server. OSError or WebSocketError when it does not answer as one."""
    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode("latin-1"))
        rfile = sock.makefile("rb")
        status = rfile.readline(1024).decode("latin-1").split(" ", 2)
        headers = {}
        while True:
            line = rfile.readline(8192).decode("latin-1")
            if line in ("\r\n", "\n", ""):
                break
            name, _, value = line.partition(":")
            headers[name.strip().lower()] = value.strip()
        if len(status) < 2 or status[1] != "101" or headers.get("sec-websocket-accept") != accept_key(key):
            rfile.close()
            raise WebSocketError(1002, f"{host}:{port} did not accept a WebSocket ({' '.join(status).strip()[:80]})")
        return WebSocket(sock, rfile, client=True, message_max=message_max)
    except BaseException:
        sock.close()
        raise
