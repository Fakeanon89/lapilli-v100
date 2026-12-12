"""(Lapilli, v0.14) https on the server's own address: https://192.168.1.20:8080/ answers as http://192.168.1.20:8080/ does.

Why: a browser gives the microphone to a secure page only, the server's own machine aside, and a phone or a tablet is where one
wants to talk. Off until the page's Voice card, --https or a certificate turns it on.

How: a connection says what it is with its first byte, 0x16 for a TLS handshake, a letter for an HTTP request; so there is one
address, one port, and nothing more to open in a firewall. TLS is OpenSSL's, by the standard library. A handler never sees it: it
reads and writes a plain socket, and a relay of one thread stands between the two, because an SSL connection must not be read and
written by two threads at once, which the handlers do (a voice conversation speaks while it listens), and cannot be peeked at,
which is how a stream notices that its client has left.

The certificate: the user's own (--https-cert and --https-key: mkcert's, Tailscale's, Let's Encrypt's), or one this server makes for
its names and addresses, which a browser warns about once. The standard library cannot make one, and one certificate is no
reason for a dependency: the few lines below write it (P-256, ECDSA with SHA-256, in DER). The key is drawn by the system's generator,
never leaves this machine, and the pure Python arithmetic signs this one certificate, nothing else."""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import os
import secrets
import select
import socket
import ssl
import threading
import time
from pathlib import Path

from serve.util.linger import linger

DAYS = 825                                   # the longest a certificate may last for Apple's devices once it is trusted there
RENEW_DAYS = 30                              # made again when less than this is left
FIRST_BYTE_S = 60.0                          # browsers open a connection ahead and say nothing for a while
HANDSHAKE_S = 15.0
STUCK_S = 60.0                               # a browser that reads nothing for this long is given up, as over http
CHUNK = 1 << 16

# ------------------------------------------------------------------------------------------------------------------ P-256
P = 2**256 - 2**224 + 2**192 + 2**96 - 1
N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
G = (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
     0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5)


def _add(a, b):
    """The sum of two points of the curve; None is its zero."""
    if a is None or b is None:
        return a or b
    if a[0] == b[0]:
        if (a[1] + b[1]) % P == 0:
            return None
        slope = (3 * a[0] * a[0] - 3) * pow(2 * a[1], -1, P)
    else:
        slope = (b[1] - a[1]) * pow(b[0] - a[0], -1, P)
    x = (slope * slope - a[0] - b[0]) % P
    return x, (slope * (a[0] - x) - a[1]) % P


def _times(k: int, point):
    out = None
    while k:
        if k & 1:
            out = _add(out, point)
        point = _add(point, point)
        k >>= 1
    return out


def sign(message: bytes, key: int) -> tuple[int, int]:
    """ECDSA with SHA-256."""
    e = int.from_bytes(hashlib.sha256(message).digest(), "big")
    while True:
        k = 1 + secrets.randbelow(N - 1)
        r = _times(k, G)[0] % N
        s = pow(k, -1, N) * (e + r * key) % N
        if r and s:
            return r, s


# -------------------------------------------------------------------------------------------------------------------- DER
def _der(tag: int, *parts: bytes) -> bytes:
    body = b"".join(parts)
    n = len(body)
    size = bytes([n]) if n < 128 else bytes([0x80 | (n.bit_length() + 7) // 8]) + n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([tag]) + size + body


def _int(n: int) -> bytes:
    return _der(0x02, n.to_bytes(n.bit_length() // 8 + 1, "big"))


def _oid(dotted: str) -> bytes:
    a, b, *rest = map(int, dotted.split("."))
    out = bytearray([40 * a + b])
    for n in rest:
        piece = [n & 0x7F]
        while n := n >> 7:
            piece.append(0x80 | n & 0x7F)
        out += bytes(reversed(piece))
    return _der(0x06, bytes(out))


def _time(t: float) -> bytes:
    return _der(0x17, time.strftime("%y%m%d%H%M%SZ", time.gmtime(t)).encode())          # UTCTime: until 2049


def _sequence(*parts: bytes) -> bytes:
    return _der(0x30, *parts)


ECDSA_SHA256, EC_KEY, P256 = _oid("1.2.840.10045.4.3.2"), _oid("1.2.840.10045.2.1"), _oid("1.2.840.10045.3.1.7")


def certificate(names, days: int = DAYS, now: float | None = None) -> tuple[bytes, bytes]:
    """A new key and a certificate of these names and addresses signed by itself: (certificate, key), both in PEM."""
    now = time.time() if now is None else now
    key = 1 + secrets.randbelow(N - 1)
    x, y = _times(key, G)
    point = b"\x00\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")
    who = _sequence(_der(0x31, _sequence(_oid("2.5.4.3"), _der(0x0C, b"Lapilli"))))
    alt = []
    for name in sorted(set(names)):
        try:
            alt.append(_der(0x87, ipaddress.ip_address(name).packed))
        except ValueError:
            alt.append(_der(0x82, name.encode("ascii")))

    def extension(oid: str, value: bytes, critical: bool = False) -> bytes:
        return _sequence(_oid(oid), _der(0x01, b"\xff") if critical else b"", _der(0x04, value))
    body = _sequence(
        _der(0xA0, _int(2)), _int(secrets.randbits(120) | 1 << 120), _sequence(ECDSA_SHA256), who,
        _sequence(_time(now - 86400), _time(now + days * 86400)), who,
        _sequence(_sequence(EC_KEY, P256), _der(0x03, point)),
        _der(0xA3, _sequence(
            extension("2.5.29.17", _sequence(*alt)),                                    # the names it answers to
            extension("2.5.29.19", _sequence(), True),                                  # not an authority
            extension("2.5.29.15", _der(0x03, b"\x07\x80"), True),                      # it signs handshakes
            extension("2.5.29.37", _sequence(_oid("1.3.6.1.5.5.7.3.1"))))))             # of a server
    r, s = sign(body, key)
    cert = _sequence(body, _sequence(ECDSA_SHA256), _der(0x03, b"\x00" + _sequence(_int(r), _int(s))))
    private = _sequence(_int(1), _der(0x04, key.to_bytes(32, "big")), _der(0xA0, P256), _der(0xA1, _der(0x03, point)))
    return _pem("CERTIFICATE", cert), _pem("EC PRIVATE KEY", private)


def _pem(label: str, der: bytes) -> bytes:
    text = base64.encodebytes(der).replace(b"\n", b"")
    lines = [text[i:i + 64] for i in range(0, len(text), 64)]
    return b"\n".join([b"-----BEGIN %s-----" % label.encode(), *lines, b"-----END %s-----\n" % label.encode()])


def own_certificate(folder: Path, names) -> tuple[str, str]:
    """This server's certificate and key files: those kept, or new ones when there are none, when they end soon, or when the
    server has a name or an address they do not have."""
    cert, key, kept = folder / "cert.pem", folder / "key.pem", folder / "names.txt"
    names = {n for n in (x.strip("[]").split("%")[0].rstrip(".").lower() for x in names) if n and not n.startswith(".") and n.isascii()}
    try:
        has = set(kept.read_text(encoding="utf-8").split())
        until = float(next(x for x in has if x.startswith("until="))[6:])
        if names <= has and until - time.time() > RENEW_DAYS * 86400 and key.is_file():
            ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key)
            return str(cert), str(key)
    except (OSError, ValueError, StopIteration):             # SSLError is an OSError
        pass
    folder.mkdir(parents=True, exist_ok=True)
    c, k = certificate(names)
    for f, data in ((key, k), (cert, c), (kept, "\n".join([f"until={time.time() + DAYS * 86400:.0f}", *sorted(names)]).encode())):
        part = f.with_suffix(".part")
        part.unlink(missing_ok=True)
        with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:     # the key: its owner only
            out.write(data)
        os.replace(part, f)
    return str(cert), str(key)


# ------------------------------------------------------------------------------------------------------------------ the door
class Door:
    """Whether the server answers https too. open() and close() at any time: a connection looks at `context` as it comes."""

    def __init__(self, folder: Path, names, cert: str = "", key: str = "", hosts=(), port: int = 0):
        self.folder, self.names = Path(folder), names        # names(): what the certificate must name
        self.cert, self.key = cert, key                      # the user's own, instead of one made here
        self.hosts, self.port = list(hosts), port            # where other devices reach this server; none: it answers this one only
        self.context: ssl.SSLContext | None = None

    @property
    def own(self) -> bool:
        return not self.cert

    def open(self) -> None:
        """OSError or ValueError when the certificate cannot be made or read."""
        cert, key = own_certificate(self.folder, self.names()) if self.own else (self.cert, self.key or self.cert)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert, key)
        context.set_alpn_protocols(["http/1.1"])
        self.context = context

    def close(self) -> None:
        """No new connection; those open go on."""
        self.context = None

    def serve(self, request: socket.socket, handle) -> bool:
        """When this connection is a TLS one: handle(the plain socket beside it), until it returns. False: it is not one."""
        context = self.context
        if context is None:
            return False
        try:
            request.settimeout(FIRST_BYTE_S)
            if request.recv(1, socket.MSG_PEEK) != b"\x16":
                return False
            request.settimeout(HANDSHAKE_S)
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)      # a stream's events go at once
            tls = context.wrap_socket(request, server_side=True)
        except OSError:                                      # nothing came, or a browser that does not trust the certificate (yet)
            return True
        here, there = socket.socketpair()
        if there.family != getattr(socket, "AF_UNIX", None):                   # Windows makes the pair of two TCP sockets
            there.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        t = threading.Thread(target=relay, args=(tls, there), daemon=True, name="https")
        t.start()
        try:
            handle(here)
        finally:
            try:
                here.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            # what it wrote is sent before its end is closed: a request refused before it was read whole (a wrong key, a body too large)
            # would take the answer with it
            t.join(timeout=HANDSHAKE_S)
            here.close()
        return True


def relay(tls: ssl.SSLSocket, plain: socket.socket) -> None:
    """Between a browser's TLS connection and the plain socket its handler uses, until the handler is done and what it wrote is
    sent, or the browser is gone, or reads nothing more for a minute. One piece at a time each way: the slow side holds the other back."""
    down = up = b""                                          # for the handler; for the browser
    sends = writes = True                                    # the browser may still send; the handler may still write
    read = time.monotonic()                                  # when the browser last took something of what waits for it
    try:
        tls.setblocking(False)
        plain.setblocking(False)
        while writes or up:
            moved = False
            hears = sends and not down                       # what TLS waits for: something to read,
            flush = False                                    # or room to write (what is sent, or a message of its own)
            if sends and not down:
                try:
                    down = tls.recv(CHUNK)
                    moved = True
                    if not down:                             # it will send nothing more: the handler sees the end, as without TLS
                        sends = False
                        plain.shutdown(socket.SHUT_WR)
                except ssl.SSLWantReadError:
                    pass
                except ssl.SSLWantWriteError:
                    flush = True
            if down:
                try:
                    down = down[plain.send(down):]
                    moved = True
                except BlockingIOError:
                    pass
            if writes and not up:
                try:
                    up = plain.recv(CHUNK)
                    moved = True
                    writes = bool(up)
                except BlockingIOError:
                    pass
            if up:
                try:
                    up = up[tls.send(up):]
                    moved, read = True, time.monotonic()
                except ssl.SSLWantWriteError:
                    flush = True
                except ssl.SSLWantReadError:
                    hears = True
                if time.monotonic() - read > STUCK_S:
                    break
            else:
                read = time.monotonic()
            if not moved:
                select.select([s for s, want in ((tls, hears), (plain, writes and not up)) if want],
                              [s for s, want in ((tls, flush), (plain, bool(down))) if want], [], min(30.0, STUCK_S))
        tls.settimeout(0.5)
        try:
            tls.unwrap()                                     # says goodbye: what came is whole
        except OSError:                                      # it was still sending
            pass
        linger(tls)                                          # (an SSLSocket is a plain one once this side has ended)
    except (OSError, ValueError):                            # gone, one side or the other
        pass
    finally:
        for s in (plain, tls):
            try:
                s.close()
            except OSError:
                pass
