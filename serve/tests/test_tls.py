"""(Lapilli, v0.14) https on the server's own address: the certificate it makes, checked by OpenSSL as a browser would; plain and TLS
connections on one port; streams, large bodies both ways, a WebSocket that speaks while it listens, a client that leaves; and the
page's switch."""
import contextlib
import http.client
import io
import json
import os
import socket
import ssl
import stat
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

from serve import tls
from serve.frontend import ChatTemplate
from serve.handler import Server, serve
from serve.router import Router
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.tests.voice_fakes import SMALL_EAR, SPEECH, Client, PlainClient, a_voice, sound
from serve.util import websocket
from serve.util.text import ByteTokenizer
from serve.voice import VoiceError

QWEN = Path(__file__).resolve().parents[2] / "serve/chat_template.jinja"
CHECK_SELF_SIGNATURE = 0x4000                                # OpenSSL's X509_V_FLAG_CHECK_SS_SIGNATURE: not looked at otherwise
PIECE = 1 << 16
NAMES = ("localhost", "127.0.0.1", "192.168.1.20", "fe80::1", "my-pc.local")


class Case(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)      # Windows: a companion just stopped holds its log a moment more
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.door = tls.Door(self.dir / "https", lambda: NAMES)

    def trusting(self, cert=None):
        c = ssl.create_default_context(cafile=str(cert or self.dir / "https" / "cert.pem"))
        c.verify_flags |= CHECK_SELF_SIGNATURE
        return c


class Certificate(Case):
    def test_it_is_kept_until_it_must_change(self):
        a = tls.own_certificate(self.dir, NAMES)
        first = [Path(x).read_bytes() for x in a]
        self.assertEqual(tls.own_certificate(self.dir, NAMES[:3]), a)                                 # fewer names: the same
        self.assertEqual([Path(x).read_bytes() for x in a], first)
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(os.stat(a[1]).st_mode), 0o600)                              # the key: its owner only
        tls.own_certificate(self.dir, (*NAMES, "192.168.1.21"))                                       # the machine has a new address
        second = [Path(x).read_bytes() for x in a]
        self.assertNotEqual(first[0], second[0])
        with mock.patch.object(tls.time, "time", lambda now=time.time(): now + (tls.DAYS - 10) * 86400):
            tls.own_certificate(self.dir, NAMES)                                                      # it ends in ten days
        third = [Path(x).read_bytes() for x in a]
        self.assertNotEqual(second[0], third[0])
        Path(a[1]).write_bytes(first[1])                                                              # not this certificate's key
        tls.own_certificate(self.dir, NAMES)
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(*a)

    def test_who_it_is(self):
        cert, _ = tls.own_certificate(self.dir, (*NAMES, "MY-PC.local", ".example.com", "[::1]"))
        info = ssl._ssl._test_decode_cert(cert)
        names = {(k, v.lower()) for k, v in info["subjectAltName"]}
        self.assertEqual(names, {("DNS", "localhost"), ("DNS", "my-pc.local"), ("IP Address", "127.0.0.1"), ("IP Address", "192.168.1.20"),
                                 ("IP Address", "fe80:0:0:0:0:0:0:1"), ("IP Address", "0:0:0:0:0:0:0:1")})
        days = (ssl.cert_time_to_seconds(info["notAfter"]) - time.time()) / 86400
        self.assertAlmostEqual(days, tls.DAYS, delta=0.1)

    def test_the_curve(self):
        self.assertIsNone(tls._times(tls.N, tls.G))
        self.assertEqual(tls._times(2, tls.G)[0], 0x7CF27B188D034F7E8A52380304B51AC3C08969E277F21B35A60B48FC47669978)
        self.assertEqual(tls._times(112233445566778899, tls.G)[0], 0x339150844EC15234807FE862A86BE77977DBFB3AE3D96F4C22795513AEAAB82F)


class Echo(BaseHTTPRequestHandler):
    """Sends back what it gets, twice, while it is still coming: both sides are full at once."""
    disable_nagle_algorithm = False
    protocol_version = "HTTP/1.1"                            # else http.client opens another connection for the rest of the body
    left = threading.Event()

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        if self.path == "/refused":                          # answered at once, its body never read, as a wrong key is
            self.close_connection = True
            self.send_response(401)
            self.send_header("Content-Length", "20000")
            self.end_headers()
            return self.wfile.write(b"n" * 20_000)
        self.send_response(200)
        self.send_header("Content-Length", str(2 * n))
        self.end_headers()
        while n:
            piece = self.rfile.read(min(n, PIECE))
            n -= len(piece)
            self.wfile.write(piece * 2)

    def do_GET(self):
        self.send_response(200)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b"data: 1\n\n")
        while not (self.connection.recv(1, socket.MSG_PEEK) == b""):                                 # how a stream sees its client leave
            pass
        Echo.left.set()

    def log_message(self, *a):
        pass


class Relay(Case):
    def setUp(self):
        super().setUp()
        Echo.left.clear()
        self.httpd = Server(("127.0.0.1", 0), Echo)
        self.httpd.door = self.door
        self.door.open()
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def test_large_bodies_both_ways_at_once(self):
        data = os.urandom(1 << 20) * 12
        for secure in (True, False):
            port = self.httpd.server_port
            c = http.client.HTTPSConnection("127.0.0.1", port, timeout=30, context=self.trusting()) if secure \
                else http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            got, r, step = [], None, 1 << 18
            c.putrequest("POST", "/")
            c.putheader("Content-Length", str(len(data)))
            c.endheaders()
            for i in range(0, len(data), step):              # one thread here: an SSL connection is not made for two on this side either
                c.send(data[i:i + step])
                r = r or c.getresponse()
                got.append(r.read(2 * step))                 # what it sent, twice: it is already coming
            out = b"".join(got)
            self.assertEqual(len(out), 2 * len(data))
            self.assertTrue(out == b"".join(data[i:i + PIECE] * 2 for i in range(0, len(data), PIECE)))
            c.close()

    def test_a_client_that_leaves_is_seen(self):
        c = http.client.HTTPSConnection("127.0.0.1", self.httpd.server_port, timeout=10, context=self.trusting())
        c.request("GET", "/")
        r = c.getresponse()
        self.assertEqual(r.fp.readline(), b"data: 1\n")
        self.assertFalse(Echo.left.wait(0.2))
        r.close()
        c.close()
        self.assertTrue(Echo.left.wait(5))

    def test_a_refusal_arrives(self):
        trusting = self.trusting()
        for secure, size in ((s, n) for s in (False, True) for n in (20, 60_000, 400_000, 4_000_000)):
            for k in range(20):
                s = socket.create_connection(("127.0.0.1", self.httpd.server_port), timeout=10)
                if secure:
                    s = trusting.wrap_socket(s, server_hostname="127.0.0.1")
                with contextlib.suppress(OSError):           # it may close before all is sent
                    s.sendall(f"POST /refused HTTP/1.1\r\nHost: x\r\nContent-Length: {size}\r\n\r\n".encode())
                    s.sendall(b"x" * size)
                out = b""
                with contextlib.suppress(OSError):
                    while b := s.recv(PIECE):
                        out += b
                s.close()
                self.assertTrue(out.startswith(b"HTTP/1.1 401") and out.endswith(b"n" * 20_000), (secure, size, k, out[:60], len(out)))

    def test_a_browser_that_stops_reading(self):
        before, data = threading.active_count(), bytes(1 << 20)
        s = self.trusting().wrap_socket(socket.create_connection(("127.0.0.1", self.httpd.server_port), timeout=10), server_hostname="127.0.0.1")
        self.addCleanup(s.close)

        def send():
            with contextlib.suppress(OSError):
                for _ in range(30):
                    s.sendall(data)
        with mock.patch.object(tls, "STUCK_S", 0.5):
            s.sendall(f"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: {30 << 20}\r\n\r\n".encode())
            t = threading.Thread(target=send, daemon=True)               # and it never reads the 60 MB that come back
            t.start()
            end = time.monotonic() + 10
            while threading.active_count() > before and time.monotonic() < end:
                time.sleep(0.05)
        self.assertLessEqual(threading.active_count(), before)

    def test_one_that_does_not_trust_it(self):
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            for _ in range(3):
                with self.assertRaises(ssl.SSLCertVerificationError):
                    http.client.HTTPSConnection("127.0.0.1", self.httpd.server_port, timeout=5, context=ssl.create_default_context()).request("GET", "/")
            s = socket.create_connection(("127.0.0.1", self.httpd.server_port))
            s.sendall(b"\x16\x03\x01garbage that is no handshake")
            s.close()
            with mock.patch.object(tls, "FIRST_BYTE_S", 0.1):                                         # it says nothing at all
                s = socket.create_connection(("127.0.0.1", self.httpd.server_port))
                s.settimeout(5)
                self.assertEqual(s.recv(1), b"")
                s.close()
            time.sleep(0.1)
        self.assertEqual(out.getvalue(), "")                                                          # no stack trace for that
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=5)
        c.request("POST", "/", b"still here")
        self.assertEqual(c.getresponse().read(), b"still here" * 2)
        c.close()

    def test_no_thread_is_left(self):
        before = threading.active_count()
        for _ in range(8):
            c = http.client.HTTPSConnection("127.0.0.1", self.httpd.server_port, timeout=10, context=self.trusting())
            c.request("POST", "/", b"x" * 50_000)
            self.assertEqual(len(c.getresponse().read()), 100_000)
            c.close()
        end = time.monotonic() + 5
        while threading.active_count() > before and time.monotonic() < end:
            time.sleep(0.02)
        self.assertLessEqual(threading.active_count(), before)


class WholeServer(Case):
    def setUp(self):
        super().setUp()
        tok = ByteTokenizer()
        svc = Service(ResidentEngine(tok), tok, ChatTemplate.from_file(QWEN), model_name="chat")
        svc.gpu_indices = [0]
        self.router = Router([svc])
        self.voice = self.router.voice = a_voice(self, str(self.dir), self.router, here=SMALL_EAR)
        self.voice.change({"on": True, "language": "fr"})
        self.httpd = serve(self.router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = self.httpd.server_port
        self.door.hosts, self.door.port = ["192.168.1.20"], self.port
        self.router.door = self.httpd.door = self.door

    def get(self, secure, path="/health", **headers):
        c = http.client.HTTPSConnection("localhost", self.port, timeout=10, context=self.trusting()) if secure \
            else http.client.HTTPConnection("localhost", self.port, timeout=10)
        c.request("GET", path, headers=headers)
        r = c.getresponse()
        out = r.status, r.read()
        c.close()
        return out

    def test_the_switch(self):
        self.assertEqual(self.voice.state()["door"], {"on": False, "own": True, "hosts": ["192.168.1.20"], "port": self.port})
        self.assertFalse(self.voice.summary()["https"])
        s = self.voice.change({"https": True})
        self.assertEqual((s["settings"]["https"], s["door"]["on"], self.voice.summary()["https"]), (True, True, True))
        for secure in (True, False):                                                                  # the same address, both ways
            self.assertEqual(self.get(secure)[0], 200)
        self.assertIn(b"<title>Lapilli</title>", self.get(True, "/")[1])
        self.voice.change({"https": False})
        self.assertEqual(self.get(False)[0], 200)
        with self.assertRaises((ssl.SSLError, ConnectionError)):
            self.get(True)
        self.assertFalse(json.loads(self.voice.keep.read_text())["https"])

    def test_it_cannot_be_opened(self):
        self.door.cert = str(self.dir / "absent.pem")
        with self.assertRaisesRegex(VoiceError, "https could not be turned on"):
            self.voice.change({"https": True, "patience": 1.0})
        self.assertEqual((self.voice.settings["https"], self.voice.settings["patience"]), (False, 2.0))   # nothing was changed
        self.router.door = None
        with self.assertRaisesRegex(VoiceError, "cannot answer https"):
            self.voice.change({"https": True})

    def test_a_conversation(self):
        self.voice.change({"https": True})
        plain = socket.create_connection
        trusting = self.trusting()

        def secure(address, timeout=None):
            return trusting.wrap_socket(plain(address, timeout=timeout), server_hostname="127.0.0.1")
        with mock.patch.object(websocket.socket, "create_connection", secure):
            c = Client(self, self.port)
        self.speak(c)

    def test_a_conversation_over_requests(self):
        """What a phone does whose browser refuses the WebSocket of a certificate this server made."""
        self.voice.change({"https": True})
        self.speak(PlainClient(self, self.port, trusting=self.trusting()))

    def speak(self, c):
        c.until("ready")
        c.tell("say", id=1, text="slowly " * 4 + ". Une autre phrase. ")                              # it speaks
        c.tell("said", id=1)
        c.hear(sound(0.5), sound(1.0, SPEECH), sound(0.5))                                            # and listens, at the same time
        c.until("heard")
        c.until("spoken")
        self.assertGreater(c.sounds(1), 0.3)
        c.close()
        end = time.monotonic() + 5
        while self.voice.sessions and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(self.voice.sessions, set())


if __name__ == "__main__":
    unittest.main()
