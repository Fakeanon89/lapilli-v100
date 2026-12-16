"""A stand-in for Kyutai's pocket-tts serve: what the real one answers (3.3.0, recorded 2026-12-12): a chunked WAV whose header
leaves first and says a length of 2e9, then 80 ms of sound a chunk, the sentence between 0.24 s of silence and 0.64 s; one
request at a time; a client that leaves stops it. Here a word is one chunk: the first at 3000, the second at 3010, and so on.
On a port another program holds, it stops as the real one does (its Linux build, measured 2026-12-16): its last line
"ERROR: Address already in use (os error 98)", exit code 1."""
import argparse
import json
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("command", choices=["serve"])
for o in ("--host", "--config", "--default-voice"):
    ap.add_argument(o, required=True)
ap.add_argument("--port", type=int, required=True)
a = ap.parse_args()
assert os.environ.get("HF_HUB_OFFLINE") == "1" and os.path.isfile(a.default_voice), a.default_voice
config = open(a.config, encoding="utf-8").read()
assert "hf://" not in config, config
print("INFO: serving", a.default_voice, file=sys.stderr)
one = threading.Lock()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *x):
        pass

    def out(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.out(200, {"status": "healthy"}) if self.path == "/health" else self.out(404, {})

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"])).decode()
        text = data.split('name="text"\r\n\r\n')[1].split("\r\n--")[0]
        if not text.strip():
            return self.out(400, {"detail": "Text cannot be empty"})
        with one:
            self.send_response(200)
            self.send_header("content-type", "audio/wav")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            fmt = struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
            self.chunk(b"RIFF" + struct.pack("<I", 2_000_000_036) + b"WAVEfmt " + fmt + b"data" + struct.pack("<I", 2_000_000_000))
            try:
                for level in [0] * 3 + [3000 + 10 * i for i in range(len(text.split()))] + [0] * 8:
                    self.chunk(struct.pack("<h", level) * 1920)
                    time.sleep(0.01 if "slowly" not in text else 0.1)
                self.chunk(b"")
            except OSError:
                print("INFO: the client left", file=sys.stderr, flush=True)

    def chunk(self, b):
        self.wfile.write(f"{len(b):X}\r\n".encode() + b + b"\r\n")
        self.wfile.flush()


try:
    server = ThreadingHTTPServer((a.host, a.port), H)
except OSError as e:
    print(f"ERROR: Address already in use (os error {e.errno})" if e.errno in (98, 48, 10048) else f"ERROR: {e}", file=sys.stderr, flush=True)
    sys.exit(1)
server.serve_forever()
