"""(Lapilli, v0.14, the voice) The programs that listen and speak beside the chat, each a process of its own, started when a
voice conversation needs it and stopped with the server however it ends (serve/engine/lifeline.py):

  Detectors      this fork's listening companion (serve/voice_listen.py): speech, pauses, ends of sentences, for every open
                 microphone; its own Python, its own pipes, no port;
  CpuEar         the same program with the ear that runs on the processor;
  WhisperServer  whisper.cpp's whisper-server on one card: the ear that runs on a card;
  PocketServer   Kyutai's pocket-tts serve: the voice, on the processor, one voice at a time (a second to change).

whisper-server and pocket-tts are used as published. They listen on 127.0.0.1 only, on a port picked free at each start; whisper-server's
addresses hide behind a path drawn at random, since it answers any web page of this machine (its CORS allows all) and one of its
routes loads a file. Nothing here waits for the chat model nor makes it wait."""
from __future__ import annotations

import http.client
import itertools
import json
import os
import queue
import secrets
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

from serve import ROOT
from serve.engine import lifeline
from serve.voice_listen import (CLOSE, COMMIT, EVENT, HEAR, HEARD, OPEN, PLAYING, READY, SETTLE, SETTLED, SOUND, read_message,
                                write_message)

RATE_IN, RATE_OUT = 16000, 24000             # what the microphones send and what the voices give: 16-bit mono


class CompanionError(RuntimeError):
    """A companion that could not start, stopped, or answered wrong: the sentence the page shows."""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def clean_env(**more) -> dict:
    """The server's environment without what would change a companion's own Python or its Hugging Face cache."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "HF_", "HUGGING"))}
    env.update(more)
    return env


class Process:
    name = "companion"

    def __init__(self, log: Path):
        self.log = Path(log)
        self.proc: subprocess.Popen | None = None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _spawn(self, args: list[str], env: dict, cwd=None, pipes: bool = False) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        if self.log.exists() and self.log.stat().st_size > 4 << 20:      # its last runs are enough
            os.replace(self.log, self.log.with_suffix(".old.log"))
        with open(self.log, "ab") as out:
            out.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {self.name}\n".encode())
            out.flush()
            try:
                self.proc = lifeline.popen(args, env=env, cwd=cwd, stdin=subprocess.PIPE if pipes else subprocess.DEVNULL,
                                           stdout=subprocess.PIPE if pipes else out, stderr=out)
            except OSError as e:
                raise CompanionError(f"{self.name} could not start: {e.strerror or e} ({args[0]})") from None

    def _died(self) -> CompanionError:
        return CompanionError(f"{self.name} stopped (exit code {self.proc.poll() if self.proc else None}); its log: {self.log}")

    def stop(self) -> None:
        """End this exact process."""
        p = self.proc
        if p is None:
            return
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
        for f in (p.stdin, p.stdout):
            if f is not None:
                try:
                    f.close()
                except OSError:                              # its last bytes had nowhere to go
                    pass


# ------------------------------------------------------------------------------------------------------- what listens
class Microphone:
    """One open microphone of the Detectors: its sound in, its events out (on_event, called from the reader's thread)."""

    def __init__(self, listener: "Detectors", ident: int, on_event):
        self.listener, self.ident, self.on_event = listener, ident, on_event

    def sound(self, pcm: bytes) -> None:
        self.listener.send(SOUND, self.ident, pcm)

    def playing(self, on: bool) -> None:
        self.listener.send(PLAYING, self.ident, b"\1" if on else b"\0")

    def commit(self) -> None:
        self.listener.send(COMMIT, self.ident)

    def settle(self, at: int, silence: float) -> None:
        """The silence that ends the turn at the pause said at this position (serve.voice_turn.Turns.settle)."""
        self.listener.send(SETTLE, self.ident, SETTLED.pack(at, silence))

    def close(self) -> None:
        self.listener.mics.pop(self.ident, None)
        try:
            self.listener.send(CLOSE, self.ident)
        except CompanionError:
            pass


class _Listening(Process):
    """serve/voice_listen.py as a process: its messages sent, its answers given to whoever waits for them."""

    def __init__(self, python: str, packages: str, args: list[str], log: Path, threads: int):
        super().__init__(log)
        # -E -s: neither this machine's Python variables nor a user's own packages reach it
        self.args = [python, "-E", "-s", "-m", "serve.voice_listen", "--packages", packages, "--threads", str(threads), *args]
        self.mics: dict[int, Microphone] = {}
        self.waiting: dict[int, queue.Queue] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()                         # one message at a time into its pipe
        self.about: dict = {}

    def start(self, timeout: float = 120.0) -> None:
        # numpy's own threads: one. Its few small products woke sixteen of them at each pause, 80 ms each (measured)
        self._spawn(self.args, clean_env(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"), cwd=str(ROOT), pipes=True)
        ready: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, ready), daemon=True, name="voice-listener").start()
        try:
            self.about = ready.get(timeout=timeout)
        except queue.Empty:
            self.stop()
            raise CompanionError(f"{self.name} was not ready after {timeout:.0f} s; its log: {self.log}") from None
        if not self.about:
            raise self._died()

    def _read(self, proc, ready: queue.Queue) -> None:
        try:
            while (m := read_message(proc.stdout)) is not None:
                kind, ident, data = m
                obj = json.loads(data)
                if kind == READY:
                    ready.put(obj)
                elif kind == EVENT:
                    mic = self.mics.get(ident)
                    if mic is not None:
                        mic.on_event(obj)
                elif kind == HEARD:
                    q = self.waiting.pop(ident, None)
                    if q is not None:
                        q.put(obj)
        except (OSError, ValueError):
            pass
        ready.put({})
        # it is over: whoever waits is told
        for q in list(self.waiting.values()):
            q.put({"error": f"{self.name} stopped"})
        for mic in list(self.mics.values()):
            mic.on_event({"e": "lost"})

    def send(self, kind: int, ident: int, payload: bytes = b"") -> None:
        with self.lock:
            if not self.alive():
                raise self._died()
            try:
                write_message(self.proc.stdin, kind, ident, payload)
            except (OSError, ValueError):
                raise self._died() from None


class Detectors(_Listening):
    name = "the listening companion"

    def __init__(self, python: str, packages: str, vad: str, turn: str, log: Path, threads: int = 4):
        super().__init__(python, packages, ["--vad", vad, "--turn", turn], log, threads)

    def microphone(self, on_event, **timing) -> Microphone:
        mic = Microphone(self, next(self.ids), on_event)
        self.mics[mic.ident] = mic
        self.send(OPEN, mic.ident, json.dumps(timing).encode())
        return mic


class CpuEar(_Listening):
    name = "the ear"

    def __init__(self, python: str, packages: str, kind: str, folder: str, log: Path, threads: int = 4):
        super().__init__(python, packages, ["--ear-kind", kind, "--ear", folder], log, threads)

    def hear(self, pcm: bytes, lang: str, timeout: float = 60.0) -> dict:
        """What was said in this sound: {"text", "ms"} and, when it was told one, {"lang"}."""
        ident, q = next(self.ids), queue.Queue()
        self.waiting[ident] = q
        self.send(HEAR, ident, json.dumps({"lang": lang}).encode() + b"\n" + pcm)
        try:
            out = q.get(timeout=timeout)
        except queue.Empty:
            self.waiting.pop(ident, None)
            raise CompanionError(f"{self.name} did not answer in {timeout:.0f} s") from None
        if "error" in out:
            raise CompanionError(out["error"])
        return out


# ------------------------------------------------------------------------------------------------- programs with a port
def wav(pcm: bytes, rate: int) -> bytes:
    """16-bit mono samples as a WAV file."""
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


def form(fields: dict) -> tuple[bytes, str]:
    """A multipart form: text fields, and files as (name, bytes)."""
    edge = secrets.token_hex(16)
    out = []
    for k, v in fields.items():
        if isinstance(v, tuple):
            out.append(f'--{edge}\r\nContent-Disposition: form-data; name="{k}"; filename="{v[0]}"\r\n'
                       "Content-Type: application/octet-stream\r\n\r\n".encode() + v[1] + b"\r\n")
        else:
            out.append(f'--{edge}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    return b"".join(out) + f"--{edge}--\r\n".encode(), f"multipart/form-data; boundary={edge}"


class HttpProcess(Process):
    path = ""                                                # what its addresses start with

    def __init__(self, log: Path):
        super().__init__(log)
        self.port = 0

    def _request(self, method: str, path: str, body: bytes | None = None, kind: str = "", timeout: float = 60.0):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, self.path + path, body, {"Content-Type": kind} if kind else {})
            return c, c.getresponse()
        except BaseException:
            c.close()
            raise

    def _wait_ready(self, timeout: float) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if not self.alive():
                raise self._died()
            try:
                c, r = self._request("GET", "/health", timeout=2)
                r.read()
                c.close()
                if r.status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.05)
        self.stop()
        raise CompanionError(f"{self.name} was not ready after {timeout:.0f} s; its log: {self.log}")


class WhisperServer(HttpProcess):
    name = "whisper-server"

    def __init__(self, program: str | list, model: str, log: Path):
        super().__init__(log)
        self.program = [program] if isinstance(program, str) else list(program)
        self.model = model

    def start(self, card: int, timeout: float = 120.0) -> None:
        self.port, self.path = free_port(), "/" + secrets.token_hex(16)
        env = clean_env(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(card))
        env.pop("GGML_CUDA_P2P", None)                       # no peer access between the cards
        self._spawn(self.program + ["-m", self.model, "--host", "127.0.0.1", "--port", str(self.port),
                                    "--request-path", self.path, "-t", "4"], env)
        self._wait_ready(timeout)

    def hear(self, pcm: bytes, lang: str, timeout: float = 60.0) -> dict:
        t0 = time.perf_counter()
        body, kind = form({"file": ("sound.wav", wav(pcm, RATE_IN)), "language": lang, "temperature": "0",
                           "response_format": "verbose_json", "no_language_probabilities": "true"})
        try:
            c, r = self._request("POST", "/inference", body, kind, timeout)
            raw = r.read()
            c.close()
            out = json.loads(raw)
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise self._died() if not self.alive() else CompanionError(f"{self.name}: {e}") from None
        if r.status != 200 or not isinstance(out, dict) or "text" not in out:
            raise CompanionError(f"{self.name} answered {r.status}: {str(out)[:200]}")
        return {"text": whisper_text(out), "lang": WHISPER_LANGUAGES.get(str(out.get("language")).lower()),
                "ms": round((time.perf_counter() - t0) * 1000)}


# whisper-server names the language it heard in full; those a voice may follow
WHISPER_LANGUAGES = {"french": "fr", "english": "en", "german": "de", "spanish": "es", "italian": "it", "portuguese": "pt",
                     "dutch": "nl"}


def whisper_text(out: dict) -> str:
    """The text of a verbose_json answer. Its segments, put end to end as they are: whisper-server cuts them by length, in the
    middle of a word (« monna », « ie »), and its own "text" has a line break at each cut. Without those Whisper itself takes
    for silence: on a noise it can write a sentence of its training (« Sous-titres réalisés par… »)."""
    segments = out.get("segments")
    if not isinstance(segments, list) or not segments:
        return " ".join(str(out.get("text") or "").split())
    kept = [s.get("text") or "" for s in segments
            if not ((s.get("no_speech_prob") or 0) > 0.6 and (s.get("avg_logprob") or 0) < -0.5)]
    return " ".join("".join(kept).split())


class PocketServer(HttpProcess):
    name = "pocket-tts"
    rate = RATE_OUT

    def __init__(self, program: str | list, folder: Path, log: Path):
        """folder: one language's, as downloaded (config.yaml, model.safetensors, tokenizer.json, voices/)."""
        super().__init__(log)
        self.program = [program] if isinstance(program, str) else list(program)
        self.folder = Path(folder)
        self.voice = ""

    def config(self) -> Path:
        """The language's published configuration, its three addresses replaced by the files here: nothing else changes."""
        here = {"weights_path": "model.safetensors", "weights_path_without_voice_cloning": "model.safetensors",
                "tokenizer_path": "tokenizer.json"}
        out, found = [], set()
        for line in (self.folder / "config.yaml").read_text(encoding="utf-8").splitlines():
            key = line.strip().split(":", 1)[0]
            if key in here and not line.lstrip().startswith("#"):
                found.add(key)
                line = line[: len(line) - len(line.lstrip())] + f"{key}: {json.dumps((self.folder / here[key]).as_posix())}"
            out.append(line)
        if found != set(here):
            raise CompanionError(f"{self.folder / 'config.yaml'}: not the configuration expected ({sorted(set(here) - found)})")
        path = self.folder / "config.here.yaml"
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
        return path

    def start(self, voice: str, timeout: float = 60.0) -> None:
        self.port, self.voice = free_port(), voice
        self._spawn(self.program + ["serve", "--host", "127.0.0.1", "--port", str(self.port), "--config", str(self.config()),
                                    "--default-voice", str(self.folder / "voices" / f"{voice}.safetensors")],
                    clean_env(HF_HUB_OFFLINE="1"))
        self._wait_ready(timeout)

    def say(self, text: str, timeout: float = 60.0):
        """The text spoken: 16-bit mono samples at `rate`, in pieces, as they are made. Closing the generator stops the
        computation (it ends when its client leaves)."""
        body, kind = form({"text": text})
        try:
            c, r = self._request("POST", "/tts", body, kind, timeout)
        except (OSError, http.client.HTTPException) as e:
            raise self._died() if not self.alive() else CompanionError(f"{self.name}: {e}") from None
        try:
            if r.status != 200:
                raise CompanionError(f"{self.name} answered {r.status}: {r.read(300).decode('utf-8', 'replace')}")
            yield from samples(iter(lambda: r.read1(16384), b""))
        except (OSError, http.client.HTTPException) as e:
            raise CompanionError(f"{self.name}: {e}") from None
        finally:
            c.close()


def samples(pieces):
    """The samples of a WAV that comes in pieces: its header read (its length is not known when it is written, so the file's
    own sizes say nothing), then whole 16-bit samples only."""
    head, rest = b"", None
    for piece in pieces:
        if rest is None:
            head += piece
            i = head.find(b"data", 12)
            if i < 0 or len(head) < i + 8:
                if len(head) > 4096:
                    raise CompanionError("the voice did not answer with a WAV")
                continue
            fmt = head.find(b"fmt ")
            kind, channels, rate = struct.unpack("<HHI", head[fmt + 8: fmt + 16]) if fmt > 0 else (0, 0, 0)
            bits = struct.unpack("<H", head[fmt + 22: fmt + 24])[0] if fmt > 0 else 0
            if head[:4] != b"RIFF" or (kind, channels, rate, bits) != (1, 1, RATE_OUT, 16):
                raise CompanionError(f"the voice answered another sound than 24 kHz, 16-bit, mono ({kind}, {channels}, {rate}, {bits})")
            piece, rest = head[i + 8:], b""
        piece = rest + piece
        whole = len(piece) // 2 * 2
        rest = piece[whole:]
        if whole:
            yield piece[:whole]
