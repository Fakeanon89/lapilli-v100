"""(Lapilli, v0.14, the voice) The programs that listen and speak beside the chat, each a process of its own, started when a
voice conversation needs it and stopped with the server however it ends (serve/engine/lifeline.py):

  Detectors      this fork's listening companion (serve/voice_listen.py): speech, pauses, ends of sentences, for every open
                 microphone; its own Python, its own pipes, no port;
  Speech         speech.cpp, one model a process: the ear, or Qwen3-TTS's voices, on the processor or on a card; its own pipes, no port;
  PocketServer   Kyutai's pocket-tts serve: the voices of the processor, one at a time (a second to change); it listens on 127.0.0.1
                 only, on a port picked free at each start (picked again if another program takes it first).

Both programs are used as their authors publish their source. Nothing here waits for the chat model nor makes it wait."""
from __future__ import annotations

import base64
import contextlib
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
from serve.voice_listen import (ALONE, AT, BETWEEN, CLOSE, COMMIT, EVENT, FORGET, HEARD, LISTEN, OPEN, PLAYING, READY, SETTLE, SETTLED, SOUND,
                                VOICE, read_message, write_message)

RATE_IN, RATE_OUT = 16000, 24000             # what the microphones send and what the voices give: 16-bit mono


class CompanionError(RuntimeError):
    """A companion that could not start, stopped, or answered wrong: the sentence the page shows."""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# What a program says when the port it was given is taken: pocket-tts 3.3.0's last line under Linux, "ERROR: Address already in use
# (os error 98)" (measured 2026-12-16). Under Windows the words are the system's, in its language, and the code is 10048 (not measured)
PORT_TAKEN = ("address already in use", "os error 10048")


def clean_env(**more) -> dict:
    """The server's environment without what would change a companion's own Python or its Hugging Face cache."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "HF_", "HUGGING"))}
    env.update(more)
    return env


# They work a tenth of a second at a time, and someone waits for it: a step above the programs that compute all day, which Windows lets any
# user ask for. On a processor that is full, an ear's six threads then take 0.7 s for a sentence instead of 6.5 (measured). Linux keeps
# that for the administrator: there an ear that is stifled goes on with one thread (Voice._pace)
AHEAD = {"creationflags": 0x8000} if os.name == "nt" else {}                 # ABOVE_NORMAL_PRIORITY_CLASS


class Process:
    name = "companion"
    ahead = True                                             # a step above the programs that compute all day (AHEAD)

    def __init__(self, log: Path):
        self.log = Path(log)
        self.proc: subprocess.Popen | None = None
        self.speaking, self.leaving = 0, False               # a voice: the sentences it is saying; whether it begins others (Voice)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _spawn(self, args: list[str], env: dict, cwd=None, pipes: bool = False) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        if self.log.exists() and self.log.stat().st_size > 4 << 20:      # its last runs are enough
            with contextlib.suppress(OSError):               # Windows: not while another voice writes in it
                os.replace(self.log, self.log.with_suffix(".old.log"))
        with open(self.log, "ab") as out:
            out.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {self.name}\n".encode())
            out.flush()
            try:
                self.proc = lifeline.popen(args, env=env, cwd=cwd, stdin=subprocess.PIPE if pipes else subprocess.DEVNULL,
                                           stdout=subprocess.PIPE if pipes else out, stderr=out, **(AHEAD if self.ahead else {}))
            except OSError as e:
                raise CompanionError(f"{self.name} could not start: {e.strerror or e} ({args[0]})") from None

    def _died(self) -> CompanionError:
        """It is gone: its exit code and its last words."""
        code, words = None, ""
        if self.proc:
            with contextlib.suppress(subprocess.TimeoutExpired):     # its pipes close a moment before it ends
                code = self.proc.wait(timeout=2)
        with contextlib.suppress(OSError):
            with open(self.log, "rb") as f:
                f.seek(max(0, self.log.stat().st_size - 4096))
                lines = [x.strip() for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()]
            words = "" if not lines or lines[-1].startswith("--- ") else f": {lines[-1][-300:]}"
        return CompanionError(f"{self.name} stopped (exit code {code}){words}; its log: {self.log}")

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
    """One open microphone of the Detectors: its sound in, its events out (on_event, called from the reader's thread) and, with the
    filter, the sound of the voice listened to (on_alone: a position, 16-bit samples), before the events that speak of it."""

    def __init__(self, listener: "Detectors", ident: int, on_event, on_alone=None):
        self.listener, self.ident, self.on_event, self.on_alone = listener, ident, on_event, on_alone

    def sound(self, pcm: bytes) -> None:
        self.listener.send(SOUND, self.ident, pcm)

    def playing(self, on: bool) -> None:
        self.listener.send(PLAYING, self.ident, b"\1" if on else b"\0")

    def commit(self) -> None:
        self.listener.send(COMMIT, self.ident)

    def settle(self, at: int, silence: float) -> None:
        """The silence that ends the turn at the pause said at this position (serve.voice_turn.Turns.settle)."""
        self.listener.send(SETTLE, self.ident, SETTLED.pack(at, silence))

    def forget(self) -> None:
        """The turn that has just begun was nobody's: the voice's own echo."""
        self.listener.send(FORGET, self.ident)

    def heard(self, begin: int, end: int) -> None:
        """Words were said between these positions, a message: the sample of the voice that starts the conversation, for the filter."""
        self.listener.send(HEARD, self.ident, BETWEEN.pack(begin, end))

    def listen(self) -> None:
        """The last turn that the filter refused is the one to listen to."""
        self.listener.send(LISTEN, self.ident)

    def close(self) -> None:
        self.listener.mics.pop(self.ident, None)
        try:
            self.listener.send(CLOSE, self.ident)
        except CompanionError:
            pass


class Detectors(Process):
    """serve/voice_listen.py as a process: each open microphone's sound sent, its events given back."""
    name = "the listening companion"

    def __init__(self, python: str, packages: str, vad: str, turn: str, log: Path, threads: int = 4, isolate: str = "", prints: str = ""):
        super().__init__(log)
        # -E -s: neither this machine's Python variables nor a user's own packages reach it
        self.args = [python, "-E", "-s", "-m", "serve.voice_listen", "--packages", packages, "--threads", str(threads), "--vad", vad, "--turn", turn,
                     *(("--isolate", isolate, "--print", prints) if isolate else ())]
        self.filters = bool(isolate)                         # it can listen to one voice only. Over a television it then computes without a
        self.ahead = not self.filters                        # pause: beside a chat model whose experts are on the processor, not before it
        self.mics: dict[int, Microphone] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()                         # one message at a time into its pipe
        self.about: dict = {}
        self.gone = False                                    # its pipes are closed: a moment before it ends
        self.asked = False                                   # this server stopped it

    def alive(self) -> bool:
        return not self.gone and super().alive()

    def stop(self) -> None:
        self.asked = self.asked or self.alive()
        super().stop()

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
                if kind == ALONE:
                    if (mic := self.mics.get(ident)) is not None and mic.on_alone is not None:
                        mic.on_alone(AT.unpack_from(data)[0], data[AT.size:])
                    continue
                obj = json.loads(data)
                if kind == READY:
                    ready.put(obj)
                elif kind == EVENT and (mic := self.mics.get(ident)) is not None:
                    mic.on_event(obj)
        except (OSError, ValueError):
            pass
        self.gone, asked = True, self.asked
        ready.put({})
        for mic in list(self.mics.values()):                 # it is over: whoever listens is told
            mic.on_event({"e": "lost", "asked": asked})

    def send(self, kind: int, ident: int, payload: bytes = b"") -> None:
        with self.lock:
            if not self.alive():
                raise self._died()
            try:
                write_message(self.proc.stdin, kind, ident, payload)
            except (OSError, ValueError):
                raise self._died() from None

    def microphone(self, on_event, on_alone=None, voices=(), **want) -> Microphone:
        """want: OPEN's JSON (serve/voice_listen.py); voices: those recorded here, 16 kHz, 16-bit, mono, when only they are listened to."""
        mic = Microphone(self, next(self.ids), on_event, on_alone)
        self.mics[mic.ident] = mic
        for pcm in voices:
            self.send(VOICE, mic.ident, pcm)
        self.send(OPEN, mic.ident, json.dumps(want).encode())
        return mic


# ------------------------------------------------------------------------------------------- speech.cpp: an ear, or voices
class Speech(Process):
    """One model of speech.cpp (MIT) kept loaded, an ear or Qwen3-TTS's voices, on the processor or on a card: its own program, as it
    is built, spoken to through its own pipes, an object of JSON a line (its docs/worker.md). Nothing is opened on the network. It
    answers one request at a time, in the order they came; a request given up stops at its next step."""
    PROTOCOL = 4

    def __init__(self, program: str | list, model: str, log: Path, name: str = "speech.cpp"):
        super().__init__(log)
        self.program = [program] if isinstance(program, str) else list(program)
        self.model, self.name = str(model), name
        self.waiting: dict[str, queue.Queue] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()                         # one request at a time into its pipe
        self.about: dict = {}                                # what it says of its model once it is ready
        self.threads = 0

    def start(self, card: int | None = None, threads: int = 4, timeout: float = 120.0) -> None:
        """card: the only one it sees; None: the processor, and no card is even looked at."""
        # the ears ask for activations that are not made 8-bit, which ggml's CUDA products do not know: its own switch makes them 8-bit, a
        # block at a time with its scale, as the processor's products do (without it, speech.cpp 0.17.0 stops on a V100: mmq.cu, GGML_ASSERT(prec))
        env = clean_env(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="-1" if card is None else str(card), GGML_CUDA_MMQ_PREC="q8")
        env.pop("GGML_CUDA_P2P", None)                       # no peer access between the cards
        self.threads = threads
        self._spawn([*self.program, "worker", self.model, "--device", "cpu" if card is None else "gpu", "--threads", str(threads)], env,
                    pipes=True)
        ready: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, ready), daemon=True, name="voice-speech").start()
        try:
            m = ready.get(timeout=timeout)
        except queue.Empty:
            m = {"error": {"message": f"not ready after {timeout:.0f} s; its log: {self.log}"}}
        if m.get("type") != "ready" or m.get("protocol") != self.PROTOCOL:
            died = self._died() if not m else None
            self.stop()
            raise died or CompanionError(f"{self.name}: " + (m.get("error") or {}).get("message", f"protocol {m.get('protocol')}, not {self.PROTOCOL}"))
        self.about = m.get("model") or {}

    def _read(self, proc, ready: queue.Queue) -> None:
        try:
            for line in proc.stdout:
                m = json.loads(line)
                if m.get("type") in ("ready", "fatal"):
                    ready.put(m)
                elif (q := self.waiting.get(m.get("id"))) is not None:
                    q.put(m)
        except (OSError, ValueError):
            pass
        ready.put({})
        for q in list(self.waiting.values()):                # it is over: whoever waits is told
            q.put({})

    def _send(self, *messages: dict) -> None:
        data = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in messages).encode()
        with self.lock:
            if not self.alive():
                raise self._died()
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (OSError, ValueError):
                raise self._died() from None

    def _ask(self, timeout: float, *messages: dict):
        """Send a request; its answers as they come, the last one included. Left halfway, it is cancelled."""
        ident, q = str(next(self.ids)), queue.Queue()
        self.waiting[ident] = q
        last = False
        try:
            self._send(*({**m, "id": ident} for m in messages))
            while not last:
                try:
                    m = q.get(timeout=timeout)
                except queue.Empty:
                    raise CompanionError(f"{self.name}: no answer after {timeout:.0f} s") from None
                if not m:
                    raise self._died()
                last = m["type"] in ("end", "error", "cancelled")
                if m["type"] == "error":
                    raise CompanionError(f"{self.name}: {m['error'].get('message')}")
                yield m
        finally:
            self.waiting.pop(ident, None)
            if not last and self.alive():
                with contextlib.suppress(CompanionError):
                    self._send({"type": "cancel", "id": ident})

    def hear(self, pcm: bytes, lang: str, timeout: float = 120.0) -> dict:
        """What was said in this sound (16 kHz, 16-bit, mono), word for word, told the language or not ("auto"): {"text", "ms"}."""
        t0, text = time.perf_counter(), ""
        for m in self._ask(timeout, {"type": "chunk", "seq": 0, "pcm": base64.b64encode(pcm).decode()},
                           {"type": "transcribe", "sample_rate": RATE_IN, "language": lang}):
            text = m.get("text") or text
        return {"text": " ".join(text.split()), "ms": round((time.perf_counter() - t0) * 1000)}

    def say(self, text: str, voice: str, lang: str, instructions: str = "", draws: dict | None = None, timeout: float = 60.0):
        """The text spoken: 16-bit mono samples at RATE_OUT, in pieces as they are made. Closing the generator stops it. It draws its
        sounds at random (draws: how, when not as the model says), each time anew, and once in a while does not stop, up to eleven
        minutes: it is given a quarter of a second a character, twice what the slowest of its voices takes."""
        for m in self._ask(timeout, {"type": "synthesize", "text": text, "voice": voice, "language": lang, "max_seconds": round(3 + len(text) / 4, 2),
                                     "seed": secrets.randbelow(1 << 31), **(draws or {}), **({"instructions": instructions} if instructions else {})}):
            if m["type"] == "chunk":
                yield base64.b64decode(m["pcm"])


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
    def __init__(self, log: Path):
        super().__init__(log)
        self.port = 0

    def _request(self, method: str, path: str, body: bytes | None = None, kind: str = "", timeout: float = 60.0):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, path, body, {"Content-Type": kind} if kind else {})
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
        """free_port() closes the port it found, and pocket-tts binds it only once its model is read: another program can take it
        meanwhile, and pocket-tts then stops. It starts again on another port, three times at most; any other end is said as it is."""
        self.voice, port = voice, free_port()
        for attempt in range(3):
            self.port = port
            self._spawn(self.program + ["serve", "--host", "127.0.0.1", "--port", str(port), "--config", str(self.config()),
                                        "--default-voice", str(self.folder / "voices" / f"{voice}.safetensors")],
                        clean_env(HF_HUB_OFFLINE="1"))
            try:
                return self._wait_ready(timeout)
            except CompanionError as e:
                if attempt == 2 or not any(w in str(e).lower() for w in PORT_TAKEN):
                    raise
            port = free_port()
            print(f"[server] voice: {self.name}: port {self.port} was taken by another program, it starts again on port {port}", flush=True)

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
