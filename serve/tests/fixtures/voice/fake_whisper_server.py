"""A stand-in for whisper.cpp's whisper-server: the answers the real one gave (b5907, recorded 2026-12-12), its health
check while it loads, its addresses behind --request-path."""
import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
for o in ("-m", "--host", "--request-path", "-t"):
    ap.add_argument(o, required=True)
ap.add_argument("--port", type=int, required=True)
a = ap.parse_args()
born = time.time()
if os.environ.get("FAKE_WHISPER_DIES"):
    raise SystemExit("error: failed to initialize whisper context")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *x):
        pass

    def out(self, code, body, kind="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != a.request_path + "/health":
            return self.out(404, b"")
        self.out(*((503, {"status": "loading model"}) if time.time() - born < 0.3 else (200, {"status": "ok"})))

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path != a.request_path + "/inference":
            return self.out(404, b"")
        if b"RIFF" not in data or b"WAVEfmt " not in data:
            return self.out(400, b"Invalid request", "text/html")
        lang = data.split(b'name="language"\r\n\r\n')[1].split(b"\r\n")[0].decode()
        assert b'name="response_format"\r\n\r\nverbose_json' in data and b'name="no_language_probabilities"\r\n\r\ntrue' in data
        seg = [{"id": 0, "text": " Il ajoutait un bailleur de monna", "avg_logprob": -0.5, "no_speech_prob": 1.9e-05},
               {"id": 1, "text": "ie, et voilà.", "avg_logprob": -0.49, "no_speech_prob": 0.0},
               {"id": 2, "text": " Sous-titres réalisés par la communauté", "avg_logprob": -0.9, "no_speech_prob": 0.93}]
        self.out(200, {"task": "transcribe", "language": {"fr": "french", "auto": "english"}.get(lang, lang), "duration": 8.3,
                       "text": "\n".join(s["text"] for s in seg), "segments": seg})


ThreadingHTTPServer((a.host, a.port), H).serve_forever()
