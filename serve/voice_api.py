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
    for part in (b"\r\n" + body).split(b"\r\n" + edge)[1:]:
        if part[:2] == b"--":
            return out
        head, blank, data = part.partition(b"\r\n\r\n")
        name = re.search(r'\bname="((?:[^"\\]|\\.)*)"', head.decode("utf-8", "replace"))
        if not blank or not name:
            break
        file = re.search(r'\bfilename="((?:[^"\\]|\\.)*)"', head.decode("utf-8", "replace"))
        out[name.group(1)] = (file.group(1), data) if file else data.decode("utf-8", "replace")
    raise ValueError("the form ends before its last boundary")


def read_wav(data: bytes):
    """A WAV file as (samples in one channel, -1 to 1, float32; its rate): 8 to 32-bit integers, 32 and 64-bit floats.
    ValueError for anything else."""
    import numpy as np
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    at, fmt = 12, None
    while at + 8 <= len(data):
        kind, size = data[at:at + 4], struct.unpack("<I", data[at + 4:at + 8])[0]
        piece = data[at + 8:at + 8 + size]
        if kind == b"fmt " and len(piece) >= 16:
            code, channels, rate, _, _, bits = struct.unpack("<HHIIHH", piece[:16])
            fmt = (struct.unpack("<H", piece[24:26])[0] if code == 0xFFFE and len(piece) >= 26 else code), channels, rate, bits
        elif kind == b"data" and fmt:
            code, channels, rate, bits = fmt
            if not 1 <= channels <= 8 or not 4000 <= rate <= 384000:
                break
            width = bits // 8 * channels
            piece = piece[: len(piece) // width * width] if width else b""
            if (code, bits) in ((3, 32), (3, 64)):
                x = np.frombuffer(piece, f"<f{bits // 8}").astype(np.float32)
            elif (code, bits) == (1, 8):
                x = (np.frombuffer(piece, np.uint8).astype(np.float32) - 128) / 128
            elif (code, bits) in ((1, 16), (1, 32)):
                x = np.frombuffer(piece, f"<i{bits // 8}").astype(np.float32) / 2.0 ** (bits - 1)
            elif (code, bits) == (1, 24):
                b = np.frombuffer(piece, np.uint8).reshape(-1, 3).astype(np.int32)
                x = ((b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8).astype(np.float32) / 2.0 ** 23
            else:
                break
            return x.reshape(-1, channels).mean(axis=1), rate
        at += 8 + size + (size & 1)
    raise ValueError("a WAV file this server cannot read")


def resampled(x, rate: int, to: int = RATE_IN):
    """These samples at another rate, by the spectrum, half a minute at a time with a second around each piece."""
    import numpy as np
    if rate == to:
        return x
    out, step, edge = [], 30 * rate, rate
    for at in range(0, len(x), step):
        a, b = max(0, at - edge), min(len(x), at + step + edge)
        piece = x[a:b]
        n = round(len(piece) * to / rate)
        s = np.fft.rfft(piece)
        t = np.zeros(n // 2 + 1, dtype=complex)
        k = min(len(s), len(t))
        t[:k] = s[:k]
        y = np.fft.irfft(t, n) * n / len(piece)
        first, last = round((at - a) * to / rate), round((min(len(x), at + step) - a) * to / rate)
        out.append(y[first:last].astype(np.float32))
    return np.concatenate(out) if out else x


def recording(data: bytes, ffmpeg: str | None) -> bytes:
    """A recording as the ears read it: 16 kHz, 16-bit, mono."""
    import numpy as np
    try:
        x, rate = read_wav(data)
        return (np.clip(resampled(x, rate), -1, 1) * 32767).astype("<i2").tobytes()
    except ValueError:
        if ffmpeg is None:
            raise VoiceError("send a WAV file: this server has no ffmpeg to read another format", "format") from None
    with tempfile.TemporaryDirectory() as d:                 # a file, not a pipe: an MP4 keeps its index at its end
        f = Path(d) / "sound"
        f.write_bytes(data)
        r = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(f), "-vn", "-ac", "1", "-ar", str(RATE_IN),
                            "-f", "s16le", "-"], capture_output=True, timeout=600)
    if r.returncode or not r.stdout:
        raise VoiceError("ffmpeg cannot read this file: " + (r.stderr.decode("utf-8", "replace").strip()[-200:] or "no sound in it"), "format")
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


def transcribe(voice, form: dict, ffmpeg: str | None) -> tuple[str, object]:
    """POST /v1/audio/transcriptions: ("json" or "text", what is answered)."""
    if not isinstance(form.get("file"), tuple) or not form["file"][1]:
        raise VoiceError("file: the recording is missing", "file")
    shape = form.get("response_format") or "json"
    if shape not in ("json", "text", "verbose_json", "srt", "vtt"):
        raise VoiceError("response_format: json, text, verbose_json, srt or vtt", "response_format")
    lang = (form.get("language") or voice.settings["language"]).lower()
    pcm = recording(form["file"][1], ffmpeg)
    segments, heard = [], None
    for a, b in parts(voice, pcm):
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
    """The voice a request names: one of the catalog (« estelle », « pocket-24l:estelle »); none, or one of OpenAI's: the one set."""
    if isinstance(name, dict):
        name = name.get("id")
    if name is None or name == "" or (isinstance(name, str) and name.lower() in OPENAI_VOICES):
        return voice.settings["voice"][lang]
    if not isinstance(name, str):
        raise VoiceError("voice: a name", "voice")
    ident = name if ":" in name else "pocket:" + name.strip().lower().replace(" ", "_")
    try:
        C.voice_item(ident, lang)
    except ValueError as e:
        raise VoiceError(str(e), "voice") from None
    return ident


def speech(voice, req: dict, ffmpeg: str | None) -> tuple[str, object]:
    """POST /v1/audio/speech: (its type, its bytes or, for pcm, the pieces as they are made)."""
    text = req.get("input")
    if not isinstance(text, str) or not text.strip():
        raise VoiceError("input: the text to say", "input")
    if len(text) > INPUT_MAX:
        raise VoiceError(f"input: at most {INPUT_MAX} characters", "input")
    shape = req.get("response_format") or ("mp3" if ffmpeg else "wav")       # OpenAI's default, when it can be made
    if shape not in SPEECH_FORMATS:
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
    if lang not in C.LANGUAGES:
        raise VoiceError(f"language: {', '.join(C.LANGUAGES)}", "language")
    who = speaker(voice, req.get("voice"), lang)
    pieces = sound(voice, text, lang, who)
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


def sound(voice, text: str, lang: str, who: str):
    """A text said sentence by sentence, with a reader's pauses: 24 kHz, 16-bit, mono, in pieces."""
    from serve.voice_sound import pause_after
    cut = Sentences(lang)
    before = None
    for piece in [*cut.feed(text), *cut.flush()]:
        said = spoken(piece, lang)
        if any(c.isalnum() for c in said):
            yield from voice.say(said, lang, who, lead=pause_after(before) if before else 0.0)
            before = said


def ffmpeg_of(router) -> str | None:
    """The Images tab's ffmpeg, else the system's."""
    images = getattr(router, "images", None)
    return images.ffmpeg() if images is not None else shutil.which("ffmpeg")
