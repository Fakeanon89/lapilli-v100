"""(Lapilli, v0.14, the voice) The companion that listens, on the processor: a process of its own, so that what it loads (ONNX
Runtime, the models) never enters the server, and a failure here never takes the chat down.

    python -m serve.voice_listen --packages DIR --vad FILE --turn FILE [--threads N]

The ear is another process (serve/voice_companions.py, Speech): it can be changed, or work for half a second, without a microphone
noticing. This one talks through its own pipes only, nothing is opened on the network. Each message, both ways, is a length (4 bytes),
a kind (1 byte), an id (4 bytes), then the payload. From the server:
    OPEN     id of a microphone; JSON: {"hold": true} for push to talk, and Timing's names to change
    SOUND    its sound: 16 kHz, 16-bit, mono, pieces of any size
    PLAYING  one byte: 1 while the voice speaks, 0 when it is silent (it takes more to interrupt it)
    COMMIT   the person says their turn is over (push to talk)
    CLOSE    the microphone is gone
    SETTLE   the position of a pause (8 bytes) and the seconds of silence that end the turn there (a 4-byte float)
    FORGET   the turn that has just begun was the voice's own echo
To the server:
    READY    JSON: what was loaded and how long it took
    EVENT    id of the microphone; JSON: an event of serve.voice_turn.Turns
The end of its input is its end."""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

HEAD = struct.Struct("<IBI")
SETTLED = struct.Struct("<Qf")
OPEN, SOUND, PLAYING, COMMIT, CLOSE, SETTLE, FORGET = 1, 2, 3, 4, 5, 6, 7
READY, EVENT = 10, 11
PAYLOAD_MAX = 1 << 24


def read_message(f):
    """(kind, id, payload), or None at the end of the stream."""
    head = f.read(HEAD.size)
    if len(head) < HEAD.size:
        return None
    n, kind, ident = HEAD.unpack(head)
    if n > PAYLOAD_MAX:
        raise ValueError(f"a message of {n} bytes")
    data = f.read(n) if n else b""
    return (kind, ident, data) if len(data) == n else None


def write_message(f, kind: int, ident: int, payload: bytes = b"") -> None:
    f.write(HEAD.pack(len(payload), kind, ident) + payload)
    f.flush()


class Vad:
    """Silero VAD, one stream: each 32 ms frame's probability of speech. The session is shared, the state is not."""

    def __init__(self, session, np):
        self.session, self.np = session, np
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(64, dtype=np.float32)            # the model reads the 4 ms before the frame too
        self.rate = np.array(16000, dtype=np.int64)

    def __call__(self, frame) -> float:
        x = self.np.concatenate([self.context, frame.astype(self.np.float32) / 32768.0])
        p, self.state = self.session.run(None, {"input": x[None], "state": self.state, "sr": self.rate})
        self.context = x[-64:]
        return float(p[0, 0])


def options(ort, threads: int):
    """ONNX Runtime's settings here. Its threads spin while a run needs them and stop dead at its end: measured, Smart Turn in
    14 ms against 23 without spinning, for a tenth more processor; spinning left on between two runs costs three times the processor,
    which the chat model may be computing on."""
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    o.log_severity_level = 3
    o.add_session_config_entry("session.force_spinning_stop", "1")
    return o


def session(ort, path: str, threads: int):
    return ort.InferenceSession(path, options(ort, threads), providers=["CPUExecutionProvider"])


class Microphones:
    """The open microphones: each its VAD stream, its turns, and the samples that do not fill a frame yet."""

    def __init__(self, vad_session, complete, np, say):
        self.vad_session, self.complete, self.np, self.say = vad_session, complete, np, say
        self.open: dict[int, list] = {}

    def message(self, kind: int, ident: int, data: bytes) -> None:
        from serve.voice_turn import FRAME, Timing, Turns
        if kind == OPEN:
            want = json.loads(data or b"{}")
            timing = Timing(**{k: v for k, v in want.items() if k in Timing.__dataclass_fields__})
            turns = Turns(self.complete, timing)
            turns.hold = want.get("hold") is True
            self.open[ident] = [Vad(self.vad_session, self.np), turns, b""]
            return
        mic = self.open.get(ident)
        if mic is None:
            return                                           # closed meanwhile: its last pieces are dropped
        vad, turns, _ = mic
        if kind == SOUND:
            data = mic[2] + data
            size = FRAME * 2
            whole = len(data) // size * size
            mic[2] = data[whole:]
            for i in range(0, whole, size):
                frame = self.np.frombuffer(data, dtype="<i2", count=FRAME, offset=i)
                for e in turns.feed(frame, vad(frame)):
                    self.say(ident, e)
        elif kind == PLAYING:
            turns.playing = data[:1] == b"\1"
        elif kind == COMMIT:
            for e in turns.commit():
                self.say(ident, e)
        elif kind == SETTLE:
            for e in turns.settle(*SETTLED.unpack(data)):
                self.say(ident, e)
        elif kind == FORGET:
            turns.forget()
        elif kind == CLOSE:
            del self.open[ident]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packages", default="")
    ap.add_argument("--vad", required=True)
    ap.add_argument("--turn", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                                  # a library that prints must not write into the pipe
    if a.packages:
        sys.path.insert(0, os.path.abspath(a.packages))
    t0 = time.perf_counter()
    import numpy as np
    import onnxruntime as ort

    from serve.voice_turn import FRAME, WINDOW, smart_turn_features
    vad_session, turn_session = session(ort, a.vad, 1), session(ort, a.turn, min(4, a.threads))

    def write(kind: int, ident: int, obj: dict) -> None:
        write_message(stdout, kind, ident, json.dumps(obj, ensure_ascii=False).encode())

    def complete(sound) -> float:
        return float(turn_session.run(None, {"input_features": smart_turn_features(sound)})[0][0, 0])

    Vad(vad_session, np)(np.zeros(FRAME, dtype=np.int16))    # the first run of each allocates: now, not in a sentence
    complete(np.zeros(WINDOW, dtype=np.float32))
    write(READY, 0, {"ms": round((time.perf_counter() - t0) * 1000), "onnxruntime": ort.__version__})
    mics = Microphones(vad_session, complete, np, lambda ident, e: write(EVENT, ident, e))
    while (m := read_message(stdin)) is not None:
        mics.message(*m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
