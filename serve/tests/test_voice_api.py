"""(Lapilli, v0.14) OpenAI's audio routes: what is read (forms, WAV files of every kind, ffmpeg's other formats), how a long recording
is cut, what is answered in each shape; and a speech, whole or as it is made. The ears and the voices are fixtures/voice's."""
import http.client
import json
import shutil
import socket
import struct
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from serve import voice_api as A
from serve import voice_text
from serve.tests.test_voice_session import Case
from serve.tests.voice_fakes import AROUND, SPEECH, sound
from serve.voice import VoiceError
from serve.voice_companions import form, wav


def a_wav(x, rate, code=1, bits=16, channels=1, extensible=False):
    """A WAV file of these samples (-1 to 1), with a chunk of another kind before them."""
    x = np.repeat(np.asarray(x, dtype=np.float64)[:, None], channels, axis=1).ravel()
    raw = {(3, 32): lambda: x.astype("<f4").tobytes(), (3, 64): lambda: x.astype("<f8").tobytes(), (1, 8): lambda: (x * 127 + 128).astype(np.uint8).tobytes(),
           (1, 16): lambda: (x * 32767).astype("<i2").tobytes(), (1, 32): lambda: (x * (2**31 - 1)).astype("<i4").tobytes(),
           (1, 24): lambda: b"".join(int(v * 8388607).to_bytes(3, "little", signed=True) for v in x)}[(code, bits)]()
    width = bits // 8 * channels
    head = struct.pack("<HHIIHH", 0xFFFE if extensible else code, channels, rate, rate * width, width, bits)
    if extensible:
        head += struct.pack("<HHIH", 22, bits, 0, code) + bytes(14)
    return b"RIFF" + struct.pack("<I", 0) + b"WAVEfmt " + struct.pack("<I", len(head)) + head + b"LIST\x03\x00\x00\x00abc\x00" + \
        b"data" + struct.pack("<I", len(raw)) + raw


def tone(hz, seconds, rate):
    return 0.5 * np.sin(2 * np.pi * hz * np.arange(int(seconds * rate)) / rate)


class Reading(unittest.TestCase):
    def test_a_form(self):
        data = bytes(range(256)) * 20 + b"\r\n--not the boundary\r\n"
        body, kind = form({"file": ("a « b ».wav", data), "language": "fr", "prompt": "é\r\nligne"})
        out = A.read_form(body, kind)
        self.assertEqual(out["file"][1], data)
        self.assertEqual((out["language"], out["prompt"]), ("fr", "é\r\nligne"))
        for wrong, kind2 in ((body, "application/json"), (body[:-40], kind), (b"", kind), (b"x", "multipart/form-data")):
            with self.assertRaises(ValueError):
                A.read_form(wrong, kind2)

    def test_the_forms_of_other_clients(self):
        kind = 'multipart/form-data; boundary="B"'
        body = (b"before the first part\r\n--B\r\nContent-Disposition: form-data; name=model\r\n\r\nwhisper-1\r\n--B\r\nContent-Type: audio/wav\r\n"     # .NET's
                b"Content-Disposition: form-data; name=file; filename=a.wav; filename*=utf-8''a.wav\r\n\r\nRIFF\r\n--B\r\ncontent-disposition: form-data; "
                b'name="note"\r\n\r\n\r\n--B--\r\n')
        self.assertEqual(A.read_form(body, kind), {"model": "whisper-1", "file": ("a.wav", b"RIFF"), "note": ""})
        t0 = time.perf_counter()
        for wrong in (b'--B\r\nContent-Disposition: form-data; name="' + b"x" * (8 << 20), b'--B\r\nContent-Disposition: form-data; name="' + b"x" * (8 << 20) + b"\r\n\r\n1\r\n--B--",
                      b"--B\r\n\r\n" + bytes(8 << 20) + b"\r\n--B--"):
            tracemalloc.start()
            try:
                with self.assertRaises(ValueError):
                    A.read_form(wrong, kind)
                self.assertLess(tracemalloc.get_traced_memory()[1], 1 << 20)                   # it took 139 bytes for each byte
            finally:
                tracemalloc.stop()
        self.assertLess(time.perf_counter() - t0, 1.0)

    def test_a_small_file_that_lasts_for_hours(self):
        def lasting(seconds, rate, bits):
            return a_wav(np.zeros(1), rate, 1, bits)[:-(4 + bits // 8)] + b"\xff" * 4 + bytes(seconds * rate * bits // 8)
        long = A.LONGEST_S + 60
        self.addCleanup(tracemalloc.stop)
        tracemalloc.start()
        for bits, rate in ((8, 4000), (16, 8000)):
            data = lasting(long, rate, bits)
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
            with self.assertRaisesRegex(VoiceError, "2 hours at most"):
                A.recording(data, None)
            self.assertLess(tracemalloc.get_traced_memory()[1] - before, 1 << 20)               # refused before anything is made of it
        if shutil.which("ffmpeg"):
            with self.assertRaisesRegex(VoiceError, "2 hours at most"):
                A.recording(wav(bytes(2 * long), 1), shutil.which("ffmpeg"))                    # 14 KB: one sample a second
        data = lasting(1800, 48000, 16)                                                         # half an hour: half a minute in memory at a time
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        self.assertEqual(len(A.recording(data, None)), 1800 * 32000)
        self.assertLess(tracemalloc.get_traced_memory()[1] - before, 3 * 1800 * 32000)

    @unittest.skipIf(shutil.which("ffmpeg") is None, "no ffmpeg here")
    def test_a_playlist_is_no_recording(self):
        """What a client sends never makes ffmpeg read another file of this machine."""
        with tempfile.TemporaryDirectory() as d:
            secret = Path(d) / "secret.wav"
            secret.write_bytes(a_wav(tone(440, 1.0, 16000), 16000))
            url = secret.as_uri()
            for text in (f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{url}\n#EXT-X-ENDLIST\n", f"ffconcat version 1.0\nfile '{secret}'\n",
                         f'<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT1S"><Period><AdaptationSet '
                         f'contentType="audio"><Representation id="0" bandwidth="1"><BaseURL>{url}</BaseURL></Representation></AdaptationSet></Period></MPD>'):
                with self.assertRaisesRegex(VoiceError, "cannot read"):
                    A.recording(text.encode(), shutil.which("ffmpeg"))

    def test_wav_files(self):
        x = tone(440, 0.5, 16000)
        for code, bits in ((1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64)):
            for channels, ext in ((1, False), (2, True)):
                w = A.Wav(a_wav(x, 16000, code, bits, channels, ext))
                y = np.concatenate([w.samples(0, 3000), w.samples(3000, 99999)])
                self.assertEqual((w.rate, w.frames, len(y)), (16000, len(x), len(x)), (code, bits, channels))
                self.assertLess(float(np.abs(y - x).max()), 0.02 if bits == 8 else 1e-3, (code, bits, channels))
        cut = a_wav(x, 16000, 1, 16, 1, True)                                                  # in the middle of its header: 44 bytes, then every length
        for wrong in (*(cut[:n] for n in range(70)), b"", b"RIFF\x00\x00\x00\x00WAVE", a_wav(x, 16000)[:50], b"ID3" + bytes(100), a_wav(x, 16000, 1, 16)[:20] + b"\x55" + a_wav(x, 16000)[21:]):
            with self.assertRaises(ValueError):
                A.Wav(wrong)
        self.assertEqual(len(A.recording(a_wav(x, 48000), None)), round(len(x) / 3) * 2)       # at 16 kHz, 16-bit
        self.assertEqual(A.recording(a_wav(x[:0], 16000), None), b"")

    def test_another_rate(self):
        for rate in (8000, 22050, 44100, 48000):
            y = A.resampled(tone(440, 62, rate).astype(np.float32), rate)                     # over more than one piece
            self.assertAlmostEqual(len(y) / 16000, 62, delta=0.001)
            want = tone(440, 62, 16000)[: len(y)]
            self.assertLess(float(np.abs(y - want)[100:-100].max()), 0.02, rate)

    @unittest.skipIf(shutil.which("ffmpeg") is None, "no ffmpeg here")
    def test_other_formats(self):
        import subprocess
        mp3 = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "mp3", "pipe:1"], input=wav((tone(440, 1.0, 48000) * 32767).astype("<i2").tobytes(), 48000),
                             capture_output=True).stdout
        pcm = A.recording(mp3, shutil.which("ffmpeg"))
        self.assertAlmostEqual(len(pcm) / 32000, 1.0, delta=0.1)
        with self.assertRaisesRegex(VoiceError, "cannot read"):
            A.recording(b"nothing of the kind" * 50, shutil.which("ffmpeg"))

    def test_without_ffmpeg(self):
        with self.assertRaisesRegex(VoiceError, "send a WAV file"):
            A.recording(b"ID3" + bytes(1000), None)

    def test_the_language_of_a_text(self):
        for text, lang in (("Le chat est sur la table, et il dort.", "fr"), ("The cat is on the table and it sleeps.", "en"), ("Bonjour", "fr"),
                           ("What do you think of this?", "en"), ("L'été, c'est où ?", "fr"), ("42", None), ("Non.", "fr"), ("No, thanks.", "en"),
                           ("Paris", None), ("It's fine.", "en"), ("C’est bon.", "fr"), ("3.6 s", None), ("I don't know.", "en"), ("J'sais pas.", "fr"),
                           ("Ok.", None)):
            self.assertEqual(voice_text.guess_language(text), lang, text)


class Routes(Case):
    def post(self, path, body, kind="application/json", **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request("POST", path, body if isinstance(body, bytes) else json.dumps(body), {"Content-Type": kind, **headers})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, r.getheader("Content-Type"), raw

    def write(self, pcm, **fields):
        body, kind = form({"file": ("sound.wav", wav(pcm, 16000)), "model": "whisper-1", **fields})
        return self.post("/v1/audio/transcriptions", body, kind)

    def test_a_recording(self):
        two = sound(0.6) + sound(1.0, SPEECH) + sound(0.1) + sound(0.032, SPEECH) + sound(28.0) + sound(0.04, SPEECH) + sound(1.0) + sound(2.0, SPEECH)
        code, kind, raw = self.write(two)                    # a click in the silence, and a sentence that the recording cuts
        self.assertEqual((code, kind), (200, "application/json"))
        text = json.loads(raw)["text"]
        self.assertEqual(text.count(" s fr."), 2)
        code, _, raw = self.write(two, response_format="verbose_json")
        out = json.loads(raw)
        self.assertEqual((out["text"], out["language"], len(out["segments"])), (text, "fr", 2))
        self.assertAlmostEqual(out["duration"], 32.77, delta=0.05)
        a, b = out["segments"]
        self.assertAlmostEqual(a["start"], 0.2, delta=0.05)
        self.assertAlmostEqual(b["end"], 32.77, delta=0.05)
        code, kind, raw = self.write(two, response_format="text")
        self.assertEqual((kind, raw.decode()), ("text/plain; charset=utf-8", text + "\n"))
        lines = self.write(two, response_format="srt")[2].decode().split("\n")
        self.assertEqual((lines[0], lines[4]), ("1", "2"))
        self.assertRegex(lines[1], r"^00:00:00,[12]\d\d --> 00:00:01,[89]\d\d$")
        self.assertRegex(self.write(two, response_format="vtt")[2].decode(), r"^WEBVTT\n\n00:00:00\.[12]\d\d --> 00:00:01\.[89]\d\d\n")

    def test_a_long_one_is_cut(self):
        pcm = b"".join(sound(4.0, SPEECH) + sound(0.8) for _ in range(12)) + sound(40.0, SPEECH)
        out = json.loads(self.write(pcm, response_format="verbose_json")[2])
        long = [s["end"] - s["start"] for s in out["segments"]]
        self.assertGreater(len(long), 3)
        self.assertLessEqual(max(long), A.PART_S + 0.5)
        self.assertAlmostEqual(sum(long), 12 * 4.8 + 40.0, delta=1.5)                         # nothing that was said is left out

    def test_silence(self):
        self.assertEqual(json.loads(self.write(sound(3.0))[2]), {"text": ""})

    def test_what_is_refused(self):
        self.assertEqual(self.write(sound(1.0), response_format="xml")[0], 400)
        self.assertEqual(self.post("/v1/audio/transcriptions", {"file": "x"})[0], 400)
        body, kind = form({"model": "whisper-1"})
        code, _, raw = self.post("/v1/audio/transcriptions", body, kind)
        self.assertEqual((code, json.loads(raw)["error"]["code"]), (400, "file"))
        self.assertEqual(self.post("/v1/audio/transcriptions", body, kind, Origin="https://elsewhere.example")[0], 403)
        self.assertEqual(self.post("/v1/audio/translations", body, kind)[0], 501)
        self.voice.change({"on": False})
        code, _, raw = self.write(sound(1.0))
        self.assertEqual((code, json.loads(raw)["error"]["code"]), (501, "unsupported_endpoint"))
        self.assertIn("voice mode", json.loads(raw)["error"]["message"])

    def test_wrong_kinds_of_values(self):
        for field, value in (("language", "xx"), ("response_format", "doc")):
            code, _, raw = self.write(sound(0.5), **{field: value})
            self.assertEqual((code, json.loads(raw)["error"]["code"]), (400, field))
        body, kind = form({"file": ("a.wav", wav(sound(0.5), 16000)), "language": ("l.txt", b"fr")})
        self.assertEqual(self.post("/v1/audio/transcriptions", body, kind)[0], 400)
        self.assertEqual(self.write(sound(0.5), language="fr-FR")[0], 200)
        for field in ("language", "response_format"):
            for value in (["fr"], {"a": 1}, 3):
                code, _, raw = self.post("/v1/audio/speech", {"input": "Oui.", "response_format": "wav", field: value})
                self.assertEqual((code, json.loads(raw)["error"]["code"]), (400, field))
        for setting in ("ear", "language", "ear_place"):
            self.assertEqual(self.post("/api/voice", {setting: ["auto"]})[0], 400)

    def test_come_back_in_a_moment(self):
        """What passes is a 503, which a client tries again; not a 400."""
        with mock.patch.object(self.voice, "say", side_effect=VoiceError("2 other voices are speaking: ask again in a moment", "voices")):
            code, _, raw = self.post("/v1/audio/speech", {"input": "Oui.", "response_format": "wav"})
        self.assertEqual((code, json.loads(raw)["error"]["code"]), (503, "voices"))
        self.voice.installer.installed = lambda key: False                                      # no ear at all
        code, _, raw = self.write(sound(0.5) + sound(1.0, SPEECH), language="fr")
        self.assertEqual((code, json.loads(raw)["error"]["code"]), (503, "missing"))

    def test_for_a_page_of_another_site(self):
        self.httpd.router.shared.cors_origins = ("https://app.example",)
        for req in ({"input": "Oui.", "response_format": "wav"}, {"input": "Oui.", "response_format": "pcm"}):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
            c.request("POST", "/v1/audio/speech", json.dumps(req), {"Content-Type": "application/json", "Origin": "https://app.example"})
            r = c.getresponse()
            r.read()
            self.assertEqual((r.status, r.getheader("Access-Control-Allow-Origin")), (200, "https://app.example"), req)
            c.close()
        body, kind = form({"file": ("a.wav", wav(sound(0.5) + sound(1.0, SPEECH), 16000)), "response_format": "srt"})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request("POST", "/v1/audio/transcriptions", body, {"Content-Type": kind, "Origin": "https://app.example"})
        r = c.getresponse()
        self.assertEqual((r.status, r.getheader("Access-Control-Allow-Origin"), r.read()[:1]), (200, "https://app.example", b"1"))
        c.close()

    def test_a_client_that_leaves(self):
        """The rest of a long text is not said to nobody."""
        said, say = [], self.voice.say

        def counted(*a, **k):
            said.append(a[0])
            return say(*a, **k)
        self.voice.say = counted
        body = json.dumps({"input": "Une phrase de sept mots pour essayer. " * 60, "response_format": "wav"}).encode()
        with socket.create_connection(("127.0.0.1", self.port)) as s:
            s.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            end = time.monotonic() + 10
            while len(said) < 2 and time.monotonic() < end:
                time.sleep(0.01)
        end = time.monotonic() + 10
        while self.voice._work and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(self.voice._work, 0)
        self.assertLess(len(said), 7)                        # of thirteen pieces

    def test_a_speech(self):
        code, kind, raw = self.post("/v1/audio/speech", {"model": "tts-1", "voice": "alloy", "input": "**Bonjour** ! Il est 14 h 30.", "response_format": "wav"})
        self.assertEqual((code, kind, raw[:4]), (200, "audio/wav", b"RIFF"))
        # « Bonjour ! », « Il est quatorze heures trente. »: 7 words of the stand-in's 80 ms, and a reader's pause between the two
        self.assertAlmostEqual((len(raw) - 44) / 48000, 7 * 0.08 + 2 * AROUND + 0.3, places=2)
        code, kind, pcm = self.post("/v1/audio/speech", {"input": "**Bonjour** ! Il est 14 h 30.", "voice": "lola", "response_format": "pcm"})
        self.assertEqual((code, kind), (200, "audio/pcm;rate=24000"))
        self.assertAlmostEqual(len(pcm), len(raw) - 44, delta=1000)
        self.assertEqual([k for k in self.voice.mouths], [("fr", "pocket:estelle"), ("fr", "pocket:lola")])
        code, _, pcm = self.post("/v1/audio/speech", {"input": "Bonjour !", "voice": "Ryan", "response_format": "pcm"})
        self.assertEqual((code, round(len(pcm) / 48000, 2)), (200, round(0.16 + AROUND, 2)))      # « Bonjour », « ! »
        self.assertIn(("*", "qwen3"), self.voice.mouths)                                           # its name alone finds its engine
        self.voice.change({"language": "auto"})
        self.assertEqual(self.post("/v1/audio/speech", {"input": "What is the time, and where are you?", "response_format": "pcm"})[0], 200)
        self.assertIn(("en", "pocket:alba"), self.voice.mouths)

    def test_what_a_speech_refuses(self):
        for req, code in (({"input": ""}, "input"), ({}, "input"), ({"input": "x", "voice": "nobody"}, "voice"), ({"input": "x", "voice": 3}, "voice"),
                          ({"input": "x", "response_format": "midi"}, "response_format"), ({"input": "x", "speed": 9}, "speed"),
                          ({"input": "x", "language": "xx"}, "language"), ({"input": "x", "stream_format": "sse"}, "stream_format"), ({"input": "x" * 70000}, "input")):
            status, _, raw = self.post("/v1/audio/speech", {"response_format": "wav", **req})
            self.assertEqual((status, json.loads(raw)["error"]["code"]), (400, code), req if len(str(req)) < 200 else "long")
        self.svc.gpu_indices = [0, 1]                        # a voice that needs a card, and none is free: not this server's fault for ever
        code, _, raw = self.post("/v1/audio/speech", {"input": "x", "voice": "qwen3-1.7b:ryan", "response_format": "wav"})
        self.assertEqual((code, json.loads(raw)["error"]["code"]), (503, "no_free_card"))
        self.voice.here = self.voice.here - {"voice:fr"}
        self.voice.here = set()
        self.voice.installer.installed = lambda key: False
        status, _, raw = self.post("/v1/audio/speech", {"input": "x", "response_format": "wav"})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (503, "missing"))

    @unittest.skipIf(shutil.which("ffmpeg") is None, "no ffmpeg here")
    def test_other_formats_and_speeds(self):
        for shape, head in (("mp3", (b"ID3", b"\xff\xfb")), ("flac", (b"fLaC",)), ("opus", (b"OggS",)), ("aac", (b"\xff\xf1",))):
            code, kind, raw = self.post("/v1/audio/speech", {"input": "Bonjour à tous.", "response_format": shape})
            self.assertEqual(code, 200, raw[:200])
            self.assertTrue(raw.startswith(head), (shape, raw[:8]))
        plain = len(self.post("/v1/audio/speech", {"input": "Un deux trois quatre.", "response_format": "wav"})[2])
        fast = len(self.post("/v1/audio/speech", {"input": "Un deux trois quatre.", "response_format": "wav", "speed": 4})[2])
        self.assertAlmostEqual(fast / plain, 0.25, delta=0.06)


if __name__ == "__main__":
    unittest.main()
