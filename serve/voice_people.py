"""(Lapilli, v0.14, the voice) The voices recorded on this machine, for the filter that listens to them and to nobody else
(serve/voice_hearing.py): a few sentences each, read once into the page's microphone. They stay in the voice folder, people/<id>.wav with
its name beside it: the sound itself, so that whose it is can be heard, and so that a better network can learn it again. Nothing of them
leaves the machine, and removing one deletes its two files."""
from __future__ import annotations

import json
import os
import re
import secrets
import time
import wave
from pathlib import Path

RATE = 16000
LEAST_S, MOST_S = 5.0, 60.0                  # seconds of speech a recording needs; what is kept of a long one
MOST, NAME_MAX = 8, 40                       # voices; characters of a name
_ID = re.compile(r"[0-9a-f]{8}")


class People:
    """What it refuses is a ValueError(message, code): the page has its own words for the code."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def _file(self, ident: str, end: str = ".wav") -> Path:
        if not isinstance(ident, str) or not _ID.fullmatch(ident) or not (self.folder / f"{ident}.wav").is_file():
            raise ValueError("there is no such voice here", "missing")
        return self.folder / f"{ident}{end}"

    def all(self) -> list[dict]:
        """Those recorded here, the first one first: {"id", "name", "s": seconds, "made": when}."""
        out = []
        for f in self.folder.glob("*.wav"):
            if not _ID.fullmatch(f.stem):
                continue
            try:
                about = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                about = {}
            out.append({"id": f.stem, "name": str(about.get("name") or ""), "made": about.get("made") or f.stat().st_mtime,
                        "s": round((f.stat().st_size - 44) / 2 / RATE, 1)})
        return sorted(out, key=lambda x: x["made"])

    def pcm(self, ident: str) -> bytes:
        with wave.open(str(self._file(ident)), "rb") as w:
            return w.readframes(w.getnframes())

    def wav(self, ident: str) -> bytes:
        return self._file(ident).read_bytes()

    def add(self, name: str, pcm: bytes) -> dict:
        """A voice read into the microphone: 16 kHz, 16-bit, mono."""
        import numpy as np
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > NAME_MAX or any(ord(c) < 32 or 0xD800 <= ord(c) < 0xE000 for c in name):
            raise ValueError(f"name: from 1 to {NAME_MAX} characters", "name")
        if len(self.all()) >= MOST:
            raise ValueError(f"{MOST} voices are recorded already: remove one first", "many")
        x = np.frombuffer(pcm[: int(MOST_S * RATE) * 2], dtype="<i2").astype(np.float32) / 32768.0
        n = len(x) // 320
        power = np.mean(np.square(x[: n * 320].reshape(n, 320)), axis=1) if n else np.zeros(1)
        loud = float(np.median(np.sort(power)[-max(1, n // 5):]))              # its speech: the loudest fifth, whatever knocked on the desk
        if loud < 10 ** (-55 / 10):
            raise ValueError("the microphone heard almost nothing", "quiet")
        spoken = np.flatnonzero(power > loud / 100)                            # within 20 dB of it
        if len(spoken) * 0.02 < LEAST_S:
            raise ValueError(f"{len(spoken) * 0.02:.0f} s of speech were heard: {LEAST_S:.0f} are needed", "short")
        a, b = max(0, spoken[0] - 10) * 320, (spoken[-1] + 10) * 320
        ident = secrets.token_hex(4)
        self.folder.mkdir(parents=True, exist_ok=True)
        part, about = self.folder / f"{ident}.part", self.folder / f"{ident}.json"
        try:
            with wave.open(str(part), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
                w.writeframes(pcm[a * 2: b * 2])
            about.write_text(json.dumps({"name": name.strip(), "made": round(time.time(), 3)}, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(part, self.folder / f"{ident}.wav")
        except Exception:                                    # a disk that is full: nothing is left of it
            part.unlink(missing_ok=True), about.unlink(missing_ok=True)
            raise
        return next(x for x in self.all() if x["id"] == ident)

    def remove(self, ident: str) -> None:
        f = self._file(ident)
        f.with_suffix(".json").unlink(missing_ok=True)
        f.unlink()
