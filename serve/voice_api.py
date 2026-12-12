"""(Lapilli, v0.14) OpenAI's audio routes on this server's ear and voices, for any client that speaks that API:

    POST /v1/audio/transcriptions    a recording (a form: file, language, response_format) -> its text
    POST /v1/audio/speech            a text (JSON: input, voice, response_format) -> its sound

They answer while the voice mode is on, with what the page's Voice card has chosen: the ear, and the voice of each language. `model` is
accepted and not looked at. Beyond OpenAI's: "language" on speech too (else the one set, or the text's own).

Without ffmpeg (the Images tab's, or the system's), recordings are read in WAV and speech is written in WAV or raw PCM; with it, in
everything it reads and in mp3, opus, aac and flac."""
from __future__ import annotations

import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from serve import voice_catalog as C
from serve.voice import VoiceError
from serve.voice_companions import RATE_IN, RATE_OUT, wav
from serve.voice_text import Sentences, guess_language, spoken

PART_S = 25.0                                # a long recording is written a part at a time, cut at its silences:
SILENCE_S = 0.5                              # from this long
LONGEST_S = 2 * 3600                         # a recording's length at most: 230 MB of memory once it is read
HEAD_MAX = 1 << 13                           # the bytes before a form field's value
READ = "wav,w64,mp3,ogg,flac,mov,matroska,aac,aiff,asf,amr,caf,au,wv,ac3,eac3,mpeg,mpegts,avi,flv"           # ffmpeg's names of what is read
INPUT_MAX = 1 << 16                          # characters of one speech request (OpenAI: 4,096)
OPENAI_VOICES = {"alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage", "shimmer", "verse"}
SPEECH_FORMATS = {                           # ffmpeg's arguments and the type of each
    "mp3": (["-f", "mp3", "-b:a", "128k"], "audio/mpeg"), "opus": (["-f", "ogg", "-c:a", "libopus", "-b:a", "48k"], "audio/ogg"),
    "aac": (["-f", "adts", "-c:a", "aac", "-b:a", "96k"], "audio/aac"), "flac": (["-f", "flac"], "audio/flac"),
    "wav": (None, "audio/wav"), "pcm": (None, "audio/pcm"),
}


# ------------------------------------------------------------------------------------------------------------- what comes in
def read_form(body: bytes, content_type: str) -> dict:
    """A multipart/form-data body: {name: text}, a file as (its name, its bytes). ValueError when it is not one."""
    m = re.search(r'boundary="?([^";]+)"?', content_type or "")
    if not (content_type or "").lower().startswith("multipart/form-data") or not m:
        raise ValueError("send multipart/form-data, with the recording in `file`")
    edge, out = b"--" + m.group(1).encode("latin-1"), {}
    at = 0 if body.startswith(edge) else body.find(b"\r\n" + edge)
    while at >= 0:
        at += 2 * (body[at:at + 2] == b"\r\n")
        at += len(edge)
        if body[at:at + 2] == b"--":
            return out
        blank = body.find(b"\r\n\r\n", at, at + HEAD_MAX)      # a part's header: a line or two
        end = body.find(b"\r\n" + edge, blank + 4) if blank >= 0 else -1
        if end < 0:
            break
        head = body[at:blank].decode("utf-8", "replace")
        name, file = (re.search(rf'(?i)[;\s]{k}=(?:"((?:[^"\\]|\\.)*)"|([^\s;"]+))', head) for k in ("name", "filename"))
        if not name:
            break
        data = body[blank + 4:end]
        out[name[1] if name[1] is not None else name[2]] = (
            data.decode("utf-8", "replace") if not file else (file[1] if file[1] is not None else file[2], data))
        at = end
    raise ValueError("the form ends before its last boundary")


class Wav:
    """A WAV file: 8 to 32-bit integers, 32 and 64-bit floats. ValueError for anything else."""

    def __init__(self, data: bytes):
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise ValueError("not a WAV file")
        at, fmt = 12, None
        while at + 8 <= len(data):
            kind, size = data[at:at + 4], struct.unpack("<I", data[at + 4:at + 8])[0]
            if kind == b"fmt " and size >= 16 and at + 24 <= len(data):
                code, channels, rate, _, _, bits = struct.unpack("<HHIIHH", data[at + 8:at + 24])
                if code == 0xFFFE and size >= 26 and at + 34 <= len(data):
                    code = struct.unpack("<H", data[at + 32:at + 34])[0]
                fmt = code, bits
                self.kind, self.channels, self.rate, self.width = fmt, channels, rate, bits // 8 * channels
            elif kind == b"data" and fmt:
                if not 1 <= self.channels <= 8 or not 4000 <= self.rate <= 384000 or fmt not in (
                        (1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64)):
                    break
                self.sound = memoryview(data)[at + 8:at + 8 + size]
                self.frames = len(self.sound) // self.width
                return
            at += 8 + size + (size & 1)
        raise ValueError("a WAV file this server cannot read")

    def samples(self, a: int, b: int):
        """Its frames from a to b in one channel: -1 to 1, float32."""
        import numpy as np
        raw, (code, bits) = self.sound[a * self.width:min(b, self.frames) * self.width], self.kind
        if code == 3:
            x = np.nan_to_num(np.frombuffer(raw, f"<f{bits // 8}").astype(np.float32))
        elif bits == 8:
            x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
        elif bits == 24:
            y = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
            x = ((y[:, 0] << 8 | y[:, 1] << 16 | y[:, 2] << 24) >> 8).astype(np.float32) / 2.0 ** 23
        else:
            x = np.frombuffer(raw, f"<i{bits // 8}").astype(np.float32) / 2.0 ** (bits - 1)
        return x.reshape(-1, self.channels).mean(axis=1)


def at_rate(read, n: int, rate: int, to: int = RATE_IN):
    """The n samples that read(a, b) gives, at another rate, in pieces: by the spectrum, half a minute at a time with a second around
    each piece."""
    import numpy as np
    step, edge = 30 * rate, rate
    for at in range(0, n, step):
        if rate == to:
            yield read(at, min(n, at + step))
            continue
        a, b = max(0, at - edge), min(n, at + step + edge)
        piece = read(a, b)
        m = round(len(piece) * to / rate)
        s = np.fft.rfft(piece)
        t = np.zeros(m // 2 + 1, dtype=complex)
        k = min(len(s), len(t))
        t[:k] = s[:k]
        y = np.fft.irfft(t, m) * m / len(piece)
        first, last = round((at - a) * to / rate), round((min(n, at + step) - a) * to / rate)
        yield y[first:last].astype(np.float32)


def resampled(x, rate: int, to: int = RATE_IN):
    """These samples at another rate."""
    import numpy as np
    return np.concatenate([x[:0], *at_rate(lambda a, b: x[a:b], len(x), rate, to)])


def recording(data: bytes, ffmpeg: str | None) -> bytes:
    """A recording as the ears read it: 16 kHz, 16-bit, mono. A small file can hold days of sound: what it makes is bounded as it is read."""
    import numpy as np
    long = VoiceError(f"file: a recording of {LONGEST_S // 3600} hours at most", "file")
    try:
        w = Wav(data)
    except ValueError:
        if ffmpeg is None:
            raise VoiceError("send a WAV file: this server has no ffmpeg to read another format", "format") from None
    else:
        if w.frames > LONGEST_S * w.rate:
            raise long
        return b"".join((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes() for x in at_rate(w.samples, w.frames, w.rate))
    with tempfile.TemporaryDirectory() as d:                 # a file, not a pipe: an MP4 keeps its index at its end
        f = Path(d) / "sound"
        f.write_bytes(data)
        # only formats that hold their own sound: a playlist would have it read any file of this machine
        r = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-format_whitelist", READ, "-protocol_whitelist", "file", "-i", str(f),
                            "-vn", "-ac", "1", "-ar", str(RATE_IN), "-t", str(LONGEST_S + 1), "-f", "s16le", "-"], capture_output=True, timeout=600)
    if r.returncode or not r.stdout:
        raise VoiceError("ffmpeg cannot read this file: " + (r.stderr.decode("utf-8", "replace").strip()[-200:] or "no sound in it"), "format")
    if len(r.stdout) > LONGEST_S * RATE_IN * 2:
        raise long
    return r.stdout


def parts(voice, pcm: bytes) -> list[tuple[int, int]]:
    """Where someone speaks in a recording, in samples: its silences left out, at most PART_S at a time unless nobody breathes."""
    import queue
    events: queue.Queue = queue.Queue()
    mic = voice.listening().microphone(events.put, patience=SILENCE_S, longest=PART_S)
    spans: list[list[int]] = []
    try:
        for i in range(0, len(pcm), RATE_IN * 2):
            mic.sound(pcm[i:i + RATE_IN * 2])
        mic.commit()                                         # its answer is the last event: the end of the recording
        last = False
        while not last:
            e = events.get(timeout=120)
            last = e.get("why") == "commit"
            if e["e"] == "lost":
                raise VoiceError("the detectors stopped while they listened to this recording", "listen")
            if e["e"] == "end":
                to = e["to"] - (int((SILENCE_S - 0.15) * RATE_IN) if e["why"] == "patience" else 0)      # the silence that ended it
                if spans and to - spans[-1][0] <= PART_S * RATE_IN:
                    spans[-1][1] = to
                else:
                    spans.append([e["from"], to])
    finally:
        mic.close()
    return [(a, min(b, len(pcm) // 2)) for a, b in spans]


def transcribe(voice, form: dict, ffmpeg: str | None, gone=None) -> tuple[str, object]:
    """POST /v1/audio/transcriptions: ("json" or "text", what is answered). gone: an event, set when the client has left."""
    if not isinstance(form.get("file"), tuple) or not form["file"][1]:
        raise VoiceError("file: the recording is missing", "file")
    shape, lang = form.get("response_format") or "json", form.get("language") or voice.settings["language"]
    if not isinstance(shape, str) or shape not in ("json", "text", "verbose_json", "srt", "vtt"):
        raise VoiceError("response_format: json, text, verbose_json, srt or vtt", "response_format")
    lang = re.split(r"[-_]", lang)[0].lower() if isinstance(lang, str) else None             # « fr-FR » is « fr »
    known = sorted({x for k in voice.ears_here() for x in C.EARS[k].languages})
    if known and lang != "auto" and lang not in known:       # no ear here: it is said below
        raise VoiceError(f"language: auto, {', '.join(known)}", "language")
    pcm = recording(form["file"][1], ffmpeg)
    segments, heard = [], None
    for a, b in parts(voice, pcm):
        if gone is not None and gone.is_set():               # nobody is there to read the rest
            break
        out = voice.hear(pcm[a * 2:b * 2], lang)
        heard = heard or out["lang"]
        if out["text"]:
            segments.append({"id": len(segments), "start": round(a / RATE_IN, 2), "end": round(b / RATE_IN, 2), "text": out["text"]})
    text = " ".join(s["text"] for s in segments)
    if shape == "json":
        return "json", {"text": text}
    if shape == "verbose_json":
        return "json", {"task": "transcribe", "language": heard or (lang if lang != "auto" else None), "duration": round(len(pcm) / 2 / RATE_IN, 2),
                        "text": text, "segments": segments}
    if shape == "text":
        return "text", text + "\n"
    mark = "," if shape == "srt" else "."

    def clock(s: float) -> str:
        ms = round(s * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{mark}{ms % 1000:03d}"
    lines = [f"{f'{i}' + chr(10) if shape == 'srt' else ''}{clock(s['start'])} --> {clock(s['end'])}\n{s['text']}\n" for i, s in enumerate(segments, 1)]
    return "text", ("WEBVTT\n\n" if shape == "vtt" else "") + "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------ what goes out
def speaker(voice, name, lang: str) -> str:
    """The voice a request names: one of the catalog (« estelle », « ryan », « pocket-24l:estelle »); none, or one of OpenAI's: the one
    set, or the one that speaks in its place now."""
    if isinstance(name, dict):
        name = name.get("id")
    if name is None or name == "" or (isinstance(name, str) and name.lower() in OPENAI_VOICES):
        return voice.voice_now(lang)[0]
    if not isinstance(name, str):
        raise VoiceError("voice: a name", "voice")
    ident = C.full_name(name)
    try:
        C.voice_item(ident, lang)
    except ValueError as e:
        raise VoiceError(str(e), "voice") from None
    return ident


def speech(voice, req: dict, ffmpeg: str | None, gone=None) -> tuple[str, object]:
    """POST /v1/audio/speech: (its type, its bytes or, for pcm, the pieces as they are made). gone: an event, set when the client has left."""
    text = req.get("input")
    if not isinstance(text, str) or not text.strip():
        raise VoiceError("input: the text to say", "input")
    if len(text) > INPUT_MAX:
        raise VoiceError(f"input: at most {INPUT_MAX} characters", "input")
    shape = req.get("response_format") or ("mp3" if ffmpeg else "wav")       # OpenAI's default, when it can be made
    if not isinstance(shape, str) or shape not in SPEECH_FORMATS:
        raise VoiceError(f"response_format: {', '.join(SPEECH_FORMATS)}", "response_format")
    speed = req.get("speed", 1.0)
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 0.25 <= speed <= 4.0:
        raise VoiceError("speed: from 0.25 to 4", "speed")
    if ffmpeg is None and (speed != 1 or SPEECH_FORMATS[shape][0] is not None):
        raise VoiceError("this server has no ffmpeg: response_format wav or pcm, speed 1", "response_format")
    if req.get("stream_format", "audio") != "audio":
        raise VoiceError("stream_format: audio", "stream_format")
    lang = req.get("language") or voice.settings["language"]
    if lang == "auto":
        lang = guess_language(text) or next(iter(C.LANGUAGES))
    lang = re.split(r"[-_]", lang)[0].lower() if isinstance(lang, str) else None
    if lang not in C.LANGUAGES:
        raise VoiceError(f"language: {', '.join(C.LANGUAGES)}", "language")
    who = speaker(voice, req.get("voice"), lang)
    pieces = sound(voice, text, lang, who, gone)
    if shape == "pcm" and speed == 1:
        first = next(pieces, b"")                            # what cannot be said is said before the first byte goes out
        return f"audio/pcm;rate={RATE_OUT}", (p for part in ((first,), pieces) for p in part)
    pcm = b"".join(pieces)
    args, kind = SPEECH_FORMATS[shape]
    if args is None and speed == 1:
        return kind, wav(pcm, RATE_OUT)
    tempo = []                                               # ffmpeg changes the tempo by a factor of 0.5 to 2 at a time
    while speed < 0.5 or speed > 2:
        step = 0.5 if speed < 0.5 else 2.0
        tempo.append(f"atempo={step}")
        speed /= step
    tempo.append(f"atempo={speed}")
    r = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "s16le", "-ar", str(RATE_OUT), "-ac", "1", "-i", "pipe:0",
                        *(["-af", ",".join(tempo)] if tempo != ["atempo=1.0"] and tempo != ["atempo=1"] else []),
                        *(args or ["-f", "s16le"]), "pipe:1"], input=pcm, capture_output=True, timeout=300)
    if r.returncode:
        raise VoiceError("ffmpeg: " + r.stderr.decode("utf-8", "replace").strip()[-200:], "format")
    return kind, wav(r.stdout, RATE_OUT) if shape == "wav" else r.stdout


def sound(voice, text: str, lang: str, who: str, gone=None):
    """A text said sentence by sentence, with a reader's pauses: 24 kHz, 16-bit, mono, in pieces."""
    from serve.voice_sound import pause_after
    cut = Sentences(lang)
    before = None
    for piece in [*cut.feed(text), *cut.flush()]:
        if gone is not None and gone.is_set():               # nobody is there to hear the rest
            return
        said = spoken(piece, lang)
        if any(c.isalnum() for c in said):
            yield from voice.say(said, lang, who, lead=pause_after(before) if before else 0.0)
            before = said


def ffmpeg_of(router) -> str | None:
    """The Images tab's ffmpeg, else the system's."""
    images = getattr(router, "images", None)
    return images.ffmpeg() if images is not None else shutil.which("ffmpeg")
