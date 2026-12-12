"""(Lapilli, v0.14, the voice) WebSocket (RFC 6455): the RFC's own examples, the limits, the protocol errors and their codes,
and a whole conversation through this server's handler class over a real socket."""
import http.server
import os
import socket
import struct
import threading
import unittest

from serve.util import websocket as ws


class Pairs(unittest.TestCase):
    def ends(self):
        a, b = socket.socketpair()
        for s in (a, b):
            s.settimeout(5)
            self.addCleanup(s.close)
        return a, b

    def end(self, sock, **kw):
        rfile = sock.makefile("rb")
        self.addCleanup(rfile.close)
        return ws.WebSocket(sock, rfile, **kw)

    def pair(self):
        """Two ends of a connection, as this module's server and client."""
        a, b = self.ends()
        return self.end(a), self.end(b, client=True)

    def raw(self):
        """This module's server on one end, the bare socket on the other: frames written by hand."""
        a, b = self.ends()
        return self.end(a, message_max=1 << 16), b


class Frames(unittest.TestCase):
    def test_the_rfc_s_examples(self):
        self.assertEqual(ws.accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")       # 1.3
        self.assertEqual(ws.frame(ws.TEXT, b"Hello"), bytes.fromhex("810548656c6c6f"))                    # 5.7
        self.assertEqual(ws.frame(ws.TEXT, b"Hello", bytes.fromhex("37fa213d")), bytes.fromhex("818537fa213d7f9f4d5158"))
        self.assertEqual(ws.frame(ws.BINARY, b"\0" * 256)[:4], bytes.fromhex("827e0100"))
        self.assertEqual(ws.frame(ws.BINARY, b"\0" * 65536)[:10], bytes.fromhex("827f0000000000010000"))

    def test_the_mask(self):
        for n in (0, 1, 3, 4, 5, 1023, 1024, 4097):
            data, mask = os.urandom(n), os.urandom(4)
            self.assertEqual(ws._xor(data, mask), bytes(b ^ mask[i % 4] for i, b in enumerate(data)), n)


class Messages(Pairs):
    def test_both_ways(self):
        server, client = self.pair()
        for n in (0, 1, 125, 126, 1024, 65535, 65536):
            data = os.urandom(n)
            client.send_binary(data)
            self.assertEqual(server.receive(), data, n)
            server.send_binary(data)
            self.assertEqual(client.receive(), data, n)
        client.send_text("écoute « ça » 🙂")
        self.assertEqual(server.receive(), "écoute « ça » 🙂")

    def test_fragments_with_a_ping_between(self):
        server, peer = self.raw()
        m = b"\1\2\3\4"
        peer.sendall(ws.frame(ws.TEXT, "é".encode()[:1], m, fin=False) + ws.frame(ws.PING, b"p", m)
                     + ws.frame(ws.CONT, "é".encode()[1:], m))
        self.assertEqual(server.receive(), "é")                         # a character cut between two fragments
        self.assertEqual(peer.recv(16), ws.frame(ws.PONG, b"p"))

    def test_a_clean_close(self):
        server, client = self.pair()
        client.close(1000, "bye")
        self.assertIsNone(server.receive())
        self.assertEqual(server.close_code, 1000)
        self.assertIsNone(client.receive())                             # the server answered the close
        self.assertEqual(client.close_code, 1000)
        with self.assertRaises(ConnectionError):
            server.send_text("too late")

    def test_the_peer_vanishes(self):
        server, peer = self.raw()
        peer.close()
        self.assertIsNone(server.receive())
        self.assertTrue(server.closed)

    def test_a_silent_peer(self):
        server, peer = self.raw()
        server.sock.settimeout(0.05)
        self.assertIsNone(server.receive())
        self.assertTrue(server.closed)
        peer.close()


class Broken(Pairs):
    def closes(self, data: bytes, code: int):
        server, peer = self.raw()
        peer.sendall(data)
        self.assertIsNone(server.receive())
        self.assertEqual(server.close_code, code)
        answer = peer.recv(256)
        self.assertEqual(answer[0], 0x88)
        self.assertEqual(struct.unpack(">H", answer[2:4])[0], code)

    def test_each_error_has_its_code(self):
        m = b"abcd"
        self.closes(ws.frame(ws.TEXT, b"no mask"), 1002)
        self.closes(bytes([0xC1, 0x80]) + m, 1002)                      # a reserved bit
        self.closes(bytes([0x83, 0x80]) + m, 1002)                      # opcode 3
        self.closes(ws.frame(ws.PING, b"", m, fin=False), 1002)         # a control frame in pieces
        self.closes(ws.frame(ws.CONT, b"x", m), 1002)
        self.closes(ws.frame(ws.TEXT, b"a", m, fin=False) + ws.frame(ws.TEXT, b"b", m), 1002)
        self.closes(ws.frame(ws.TEXT, b"\xff\xfe", m), 1007)
        self.closes(ws.frame(ws.BINARY, b"\0" * 70000, m), 1009)        # past this end's 64 KiB
        self.closes(b"".join([ws.frame(ws.BINARY, b"\0" * 40000, m, fin=False), ws.frame(ws.CONT, b"\0" * 40000, m)]), 1009)
        self.closes(ws.frame(ws.CLOSE, b"\x03", m), 1002)               # a close frame of one byte
        self.closes(ws.frame(ws.CLOSE, struct.pack(">H", 1005), m), 1002)


class Handshake(unittest.TestCase):
    GOOD = {"Upgrade": "websocket", "Connection": "keep-alive, Upgrade", "Sec-WebSocket-Version": "13",
            "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}

    def test_refusals(self):
        self.assertIsNone(ws.refusal(self.GOOD))
        for k, v in (("Upgrade", "h2c"), ("Connection", "keep-alive"), ("Sec-WebSocket-Version", "8"),
                     ("Sec-WebSocket-Key", "short"), ("Sec-WebSocket-Key", "")):
            self.assertIsNotNone(ws.refusal({**self.GOOD, k: v}), k)

    def test_through_a_handler(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if ws.refusal(self.headers):
                    self.send_error(400)
                    return
                s = ws.upgrade(self, timeout=5)
                while (m := s.receive()) is not None:
                    s.send_text("text " + m) if isinstance(m, str) else s.send_binary(m[::-1])

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            c = ws.connect("127.0.0.1", httpd.server_port, "/voice")
            c.send_text("bonjour")
            c.send_binary(b"\1\2\3")
            self.assertEqual(c.receive(), "text bonjour")
            self.assertEqual(c.receive(), b"\3\2\1")
            c.close()
            self.assertIsNone(c.receive())
            c.rfile.close()
            c.sock.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_server_that_is_not_one(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_error(404)

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with self.assertRaises(ws.WebSocketError):
                ws.connect("127.0.0.1", httpd.server_port)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
