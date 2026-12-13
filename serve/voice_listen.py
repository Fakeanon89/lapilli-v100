"""(Lapilli, v0.14, the voice) The companion that listens, on the processor: a process of its own, so that what it loads (ONNX
Runtime, the models) never enters the server, and a failure here never takes the chat down.

    python -m serve.voice_listen --packages DIR --vad FILE --turn FILE [--isolate DIR --print FILE] [--threads N]

The ear is another process (serve/voice_companions.py, Speech): it can be changed, or work for half a second, without a microphone
noticing. This one talks through its own pipes only, nothing is opened on the network. Each message, both ways, is a length (4 bytes),
a kind (1 byte), an id (4 bytes), then the payload. From the server:
    VOICE    a voice recorded on this machine, or the one a conversation followed, for the microphone of this id, not open yet: 16 kHz,
             16-bit, mono
    OPEN     id of a microphone; JSON: {"hold": true} for push to talk, "who": "near" or "known" for the filter, "clean": true when the
             VOICE of "near" has nobody else in it, and the names of voice_turn.Timing and voice_hearing.Who to change
    SOUND    its sound: 16 kHz, 16-bit, mono, pieces of any size
    PLAYING  one byte: 1 while the voice speaks, 0 when it is silent (it takes more to interrupt it)
    COMMIT   the person says their turn is over (push to talk)
    CLOSE    the microphone is gone
    SETTLE   the position of a pause (8 bytes) and the seconds of silence that end the turn there (a 4-byte float)
    FORGET   the turn that has just begun was the voice's own echo
    HEARD    two positions (8 bytes each): words were said there, a message
    LISTEN   the last turn refused is the one to listen to
To the server:
    READY    JSON: what was loaded and how long it took
    EVENT    id of the microphone; JSON: an event of serve.voice_hearing.Hearing
    ALONE    id of the microphone; a position (8 bytes), then the sound of the voice listened to from there on, without the others
Each microphone has its own thread: the filter takes a third of one's time. The end of the input is the companion's end."""
from __future__ import annotations

import argparse
import json
import os
import queue
import struct
import sys
import threading
import time
import traceback

HEAD = struct.Struct("<IBI")
SETTLED, BETWEEN, AT = struct.Struct("<Qf"), struct.Struct("<QQ"), struct.Struct("<Q")
OPEN, SOUND, PLAYING, COMMIT, CLOSE, SETTLE, FORGET, VOICE, HEARD, LISTEN = range(1, 11)
READY, EVENT, ALONE = 20, 21, 22
PAYLOAD_MAX = 1 << 24
BEHIND_S, TOO_SLOW, JUDGED_S = 1.0, 0.9, 4.0 # the filter is late from this many seconds of sound that wait for it; when, late, it takes more than
                                             # this part of a second to hear one, and again, for this long, this processor cannot keep up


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


class Microphone:
    """One open microphone: its messages, in their order, in a thread of its own; the pieces of sound that wait are heard at once."""

    def __init__(self, tools, want: dict, voices: list, say, give):
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        self.waits = 0                                       # bytes of sound received and not heard yet
        self.slow, self.took = 0, 0.0                        # the last seconds of sound that were heard too slowly, in a row: how many, and for how long
        self.gone = False                                    # closed: what it has not heard yet is for nobody
        self.lock = threading.Lock()
        self.args = tools, want, voices, say, give
        threading.Thread(target=self._run, daemon=True, name="microphone").start()

    def send(self, kind: int, data: bytes) -> None:
        if kind == SOUND:
            with self.lock:
                self.waits += len(data)
        elif kind == CLOSE:
            self.gone = True
        self.inbox.put((kind, data))

    def _run(self) -> None:
        try:
            self._work()
        except Exception:                                    # the server starts this companion again, and says so if it lasts
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)

    def _work(self) -> None:
        from serve.voice_hearing import Hearing
        tools, want, voices, say, give = self.args
        h = Hearing(tools(want.get("who")), want, say, give, voices)
        while True:
            messages = [self.inbox.get()]
            while True:
                try:
                    messages.append(self.inbox.get_nowait())
                except queue.Empty:
                    break
            sound: list = []
            for kind, data in [*messages, (None, b"")]:
                if kind == SOUND:
                    sound.append(data)
                    continue
                if sound:
                    self._hear(h, b"".join(sound))
                    sound = []
                if kind == PLAYING:
                    h.playing(data[:1] == b"\1")
                elif kind == COMMIT:
                    h.commit()
                elif kind == SETTLE:
                    h.settle(*SETTLED.unpack(data))
                elif kind == FORGET:
                    h.forget()
                elif kind == HEARD:
                    h.heard(*BETWEEN.unpack(data))
                elif kind == LISTEN:
                    h.listen()
                if self.gone:
                    return

    def _hear(self, h, sound: bytes) -> None:
        late = len(sound) >= BEHIND_S * 32000
        if not late:
            self.slow, self.took = 0, 0.0
        for i in range(0, len(sound), 32000):                # a second at a time: what waited may be long
            if self.gone:
                return
            piece, t0 = sound[i: i + 32000], time.perf_counter()
            h.sound(piece)
            took = time.perf_counter() - t0
            with self.lock:
                self.waits -= len(piece)
                waits = self.waits / 32000
            if late and len(piece) == 32000:                 # the machine may have done something else for a moment: then it catches up
                self.slow, self.took = (self.slow + 1, self.took + took) if took > TOO_SLOW else (0, 0.0)
                if h.who and waits > BEHIND_S and self.slow > 1 and self.took > JUDGED_S:
                    h.everyone()


class Microphones:
    """The open microphones, and the voices that came for the ones not open yet."""

    def __init__(self, tools, say, give):
        """tools(who): the models, the filter's too when it says who is listened to; say(id, event); give(id, position, sound)."""
        self.tools, self.say, self.give = tools, say, give
        self.open: dict[int, Microphone] = {}
        self.voices: dict[int, list] = {}

    def message(self, kind: int, ident: int, data: bytes) -> None:
        if kind == VOICE:
            import numpy as np
            self.voices.setdefault(ident, []).append(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0)
        elif kind == OPEN:
            self.open[ident] = Microphone(self.tools, json.loads(data or b"{}"), self.voices.pop(ident, []), lambda e: self.say(ident, e),
                                          lambda at, pcm: self.give(ident, at, pcm))
        elif (mic := self.open.get(ident)) is not None:      # closed meanwhile: its last pieces are dropped
            mic.send(kind, data)
            if kind == CLOSE:
                del self.open[ident]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packages", default="")
    ap.add_argument("--vad", required=True)
    ap.add_argument("--turn", required=True)
    ap.add_argument("--isolate", default="")                 # the folder of VoxLock's two graphs
    ap.add_argument("--print", default="", dest="prints")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                                  # a library that prints must not write into the pipe
    if a.packages:
        sys.path.insert(0, os.path.abspath(a.packages))
    t0 = time.perf_counter()
    import numpy as np
    import onnxruntime as ort

    from serve.voice_hearing import Tools
    from serve.voice_turn import FRAME, WINDOW, smart_turn_features
    vad_session, turn_session = session(ort, a.vad, 1), session(ort, a.turn, min(4, a.threads))
    one, filters = threading.Lock(), []                      # one message at a time into the pipe; the filter's models, once someone wants them

    def write(kind: int, ident: int, payload: bytes) -> None:
        with one:
            write_message(stdout, kind, ident, payload)

    def complete(sound) -> float:
        return float(turn_session.run(None, {"input_features": smart_turn_features(sound)})[0][0, 0])

    loading = threading.Lock()

    def tools(who) -> Tools:
        plain = Tools(lambda: Vad(vad_session, np), complete)
        if not who or not a.isolate or not a.prints:
            return plain
        from serve.voice_isolate import Isolator, Prints
        with loading:
            if not filters:
                # its own threads: two keep up with a microphone where one does not, on a processor of ten years ago
                n = min(2, a.threads)
                filters.extend([Isolator(session(ort, os.path.join(a.isolate, "enroll.onnx"), n), session(ort, os.path.join(a.isolate, "chunk_int8.onnx"), n)),
                                Prints(session(ort, a.prints, n))])
        return plain._replace(isolator=filters[0], prints=filters[1])

    Vad(vad_session, np)(np.zeros(FRAME, dtype=np.int16))    # the first run of each allocates: now, not in a sentence
    complete(np.zeros(WINDOW, dtype=np.float32))
    write(READY, 0, json.dumps({"ms": round((time.perf_counter() - t0) * 1000), "onnxruntime": ort.__version__}).encode())
    mics = Microphones(tools, lambda ident, e: write(EVENT, ident, json.dumps(e, ensure_ascii=False).encode()),
                       lambda ident, at, pcm: write(ALONE, ident, AT.pack(at) + pcm.tobytes()))
    while (m := read_message(stdin)) is not None:
        mics.message(*m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
