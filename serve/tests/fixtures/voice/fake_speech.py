"""A stand-in for speech.cpp's `speech worker` (0.17.0): its protocol, its messages and its refusals as the real one gave them
(recorded 2026-12-12). A model in a folder named "ears" is an ear, any other speaks.

An ear writes how long the sound was and the language it was told, « 2.0 s fr. »; nothing for a silence. The loudest sample chooses
another text: 3000 a hum; 11000 a noise, other words each time it is heard; 12000 a sentence that the first hearing gets wrong; a sound
that ends on 7000s is a sentence cut in its middle.
A voice says a word a chunk of 80 ms between its silences: the first at 3000, the second at 3010, and so on."""
import array
import base64
import json
import os
import queue
import struct
import sys
import threading
import time

args = sys.argv[1:]
assert args[0] == "worker", args
model, option = args[1], dict(zip(args[2::2], args[3::2]))
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
one = threading.Lock()


def out(o):
    with one:
        sys.stdout.write(json.dumps(o, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()


def fatal(code, name, message):
    out({"type": "fatal", "error": {"code": code, "option": name, "message": message}})
    print(f"speech: {code}: {message}", file=sys.stderr)
    sys.exit(1)


if not os.path.isfile(model):
    fatal("io", None, f"cannot open {model}; check the path and that the file can be read")
seen = os.environ.get("CUDA_VISIBLE_DEVICES")
if option["--device"] == "gpu" and seen in (None, "", "-1"):
    fatal("device", "device", 'no GPU was found; the devices are CPU. Give "cpu" or "auto" to run on the CPU')
falls = os.environ.get("FAKE_SPEECH_DIES") or option["--device"] == "gpu" and os.environ.get("FAKE_SPEECH_DIES_ON_A_CARD")


def fall():                                                  # as 0.17.0 does on a V100
    print("mmq.cu:126: GGML_ASSERT(prec == GGML_PREC_UNDEFINED) failed", file=sys.stderr, flush=True)
    os._exit(1)


if falls and falls != "at work":
    fall()
EAR = "ears" in model.replace("\\", "/").split("/")
LANGS = (["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"] if EAR
         else ["de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"])
VOICES = ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"]
out({"type": "ready", "protocol": int(os.environ.get("FAKE_SPEECH_PROTOCOL", 4)), "version": "0.17.0", "defaults": {},
     "model": {"name": os.path.basename(model), "task": "recognition" if EAR else "synthesis", "sample_rate": 16000 if EAR else 24000,
               "languages": LANGS, "device": "CPU" if option["--device"] == "cpu" else "CUDA0", "threads": int(option["--threads"])}})
asked, gone, heard = queue.Queue(), set(), {}


def refuse(ident, code, name, message):
    out({"type": "error", "id": ident, "error": {"code": code, "option": name, "message": message}})


def write(m):
    x = array.array("h", heard.pop(m["id"]))
    if m["language"] not in (*LANGS, "auto"):
        return refuse(m["id"], "out_of_range", "language", f"{model} recognizes {', '.join(LANGS)}, not \"{m['language']}\"")
    if m.get("transcript_mode", "verbatim") not in ("verbatim", "clean"):
        return refuse(m["id"], "out_of_range", "transcript_mode", "takes one of verbatim, clean")
    if len(x) < 320:
        return refuse(m["id"], "out_of_range", "audio", f"the audio has {len(x)} samples at 16000 Hz; the model needs at least 320")
    out({"type": "progress", "id": m["id"], "done": 0.33})
    if os.environ.get("FAKE_SPEECH_STIFLED") and int(option["--threads"]) > 1:
        time.sleep(1.5)
    if falls:
        fall()
    loud = max(map(abs, x))
    text = f"{len(x) / m['sample_rate']:.1f} s {m['language']}" + ("..." if 7000 in x[-16000:] else ".")
    if loud == 0:
        text = ""
    elif loud == 3000:
        text = "Hum, hum."
    elif loud == 11000:
        text = ("Voilà.", "Et si !", "Un dieu !")[len(x) // 4000 % 3]
    elif loud == 12000:
        text = ("Quel oreille ?", "Quelle heure est-il ?", "Quelle heure est-il ?")[len(x) // 4000 % 3]
    out({"type": "end", "id": m["id"], "text": text, "stop": "complete", **({} if m["language"] == "auto" else {"languages": [m["language"]]})})


def speak(m):
    if m.get("voice") not in VOICES:
        return refuse(m["id"], "out_of_range", "voice", f"the voice is {m.get('voice')!r}; give one of {', '.join(VOICES)}")
    if not m["text"].strip():
        return refuse(m["id"], "invalid_argument", "text", "the text is empty")
    levels = [0] * 3 + [3000 + 10 * i for i in range(len(m["text"].split()))] + [0] * 8
    if "for ever" in m["text"]:                              # what the real one does once in a while
        levels = [3000] * 8192
    most = int(m.get("max_seconds", 655.36) / 0.08)
    stop, levels = "complete" if len(levels) <= most else "max_seconds", levels[:most]
    for n, level in enumerate(levels):
        if falls and n == 4:
            fall()
        if m["id"] in gone:
            print("cancelled", m["id"], file=sys.stderr, flush=True)
            return out({"type": "cancelled", "id": m["id"]})
        out({"type": "chunk", "id": m["id"], "seq": n, "pcm": base64.b64encode(struct.pack("<h", level) * 1920).decode()})
        time.sleep(0.01 if "slowly" not in m["text"] else 0.1)
    print("said", m["voice"], m["language"], m.get("instructions"), file=sys.stderr, flush=True)
    out({"type": "end", "id": m["id"], "seed": 1, "samples": len(levels) * 1920, "stop": stop})


def work():
    while (m := asked.get()) is not None:
        if m["id"] in gone:
            out({"type": "cancelled", "id": m["id"]})
        elif m["type"] == "transcribe":
            write(m)
        else:
            speak(m)


worker = threading.Thread(target=work)
worker.start()
for line in sys.stdin:
    m = json.loads(line)
    if m["type"] == "chunk":
        heard[m["id"]] = heard.get(m["id"], b"") + base64.b64decode(m["pcm"])
    elif m["type"] == "cancel":
        gone.add(m["id"])
    elif m["type"] == ("transcribe" if EAR else "synthesize"):
        asked.put(m)
    else:
        refuse(m.get("id"), "invalid_argument", "type", f"the message's \"type\" is \"{m['type']}\"")
asked.put(None)
worker.join()
