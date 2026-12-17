# The voice: talk to the model, and hear it answer

The Lapilli page has a voice mode: you speak, the model answers aloud, and you can interrupt it. The microphone is in the chat, beside
the Send button. A spoken conversation is a conversation like the others: what you said and what was answered are written in the chat as
they are said, and you can go on typing in it.

**New to it? [The voice, step by step](voice-tutorial.md)** takes you from nothing to a conversation, with pictures
([en français](voice-tutorial.fr.md)). This page says what each part is, and how it was measured.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="img/voice/how-dark.png"><img src="img/voice/how-light.png" alt="How the voice works: in the browser, the microphone and the loudspeaker; on the machine that runs Lapilli, whose voice it is, whether you have finished, the ear, your model, the voice; 0.7 s from your last word to its first sound" width="860"></picture></p>

Everything runs on your machine. What you say is written down there, by a model of yours, and no sound leaves it.

The chat model does not change: what you said reaches it as a typed message does. Its engine and its answers are the same, and its speed is
within the 3% measured [below](#on-which-card-or-on-the-processor). Off, the default, the voice runs nothing and loads nothing.

Back to the [README](../README.md).

## Turn it on

In **About** (the ⓘ button at the end of the tabs), the **Voice** section has a switch.
The first time, it lists what it needs, with the licenses: 1.0 GB for one language (what
hears that someone speaks, whose voice it is, an ear, its voices), downloaded from their authors' own pages, each file checked by its size and
its SHA-256. Then click the microphone in the chat, or **Talk now** in that section.

- **Hands free** (the default): it hears when you have finished, and answers. Speak while it talks and it stops to listen.
- **Push to talk**: hold the orb, or the space bar, while you speak. The third of a second before is heard too: one often speaks a moment
  before the button is down.
- The microphone can be muted, and Esc gives the keyboard back.

### From a phone or another PC

Browsers give the microphone to `https` pages only, and to `localhost`. Turn on **Microphone of other devices** in the Voice section (or start the
server with `--https`): the server then answers `https://` too, at the same address and the same port. It makes its own certificate, so
the browser warns you once. With a certificate of your own (mkcert's, Tailscale's), give it with `--https-cert` and `--https-key`, and
there is no warning.

Safari, on an iPhone or an iPad, accepts the page after its warning and then refuses it a WebSocket; some proxies refuse every WebSocket.
The conversation then goes over plain requests by itself, a tenth of a second later. We have no iPhone: this was tried in WebKit, Firefox and
Chromium on a computer, the WebSocket refused.

**When the Wi-Fi stalls**, nothing is closed, and a browser may take minutes to know it. So the server says something every four seconds, and a
page that gets nothing for ten opens another connection by itself. The conversation goes on: the same voice is listened to, and the answer
resumes at the sentence that was cut. After thirty seconds without the server, the page says so and gives the keyboard back.

## Who it listens to

A microphone hears a television, and everyone in the room. **Who it listens to**, in the Voice section, says what becomes of them:

- **One voice** (the default): the voice that starts the conversation. Nothing is to be recorded: its first words are its sample, kept in
  memory only, and forgotten with the conversation.
- **My voice**: the voices recorded on this machine, and no other. You read a few sentences once, in the Voice section, with the microphone you use.
  Up to eight people can be recorded, and each is heard in turn (a short word over the model's voice, from another than the last one heard,
  may be missed). **With a television on, this is the one to choose**: nothing then depends on who speaks first.
- **Everyone**: no filter.

It may be changed during a conversation: it counts from the next sentence. With push to talk, **One voice** hears whoever holds the button.

The voice listened to is picked out of the sound by a network, [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) v2 (Arbaz Siddiqui,
Apache 2.0); its loudness and its print ([CAM++](https://github.com/modelscope/3D-Speaker), Apache 2.0) tell what the network lets through.
The ear, the end of your sentence and the interruptions are then made of that voice alone: the television does not answer for you, does not
keep your turn open, and does not cut the answer. Where nobody else speaks, the ear gets your microphone's sound as it is: in a calm room the
filter only says whose voice it is, from the other end of the room too.

Measured with the server's own code: 12 people who read in French (Multilingual LibriSpeech; none of them was used to set it), in simulated
rooms, over French news and talk shows (MediaSpeech). The sentences heard, of 60; the words wrong in them; the time from the last word to the
end of the turn (the median):

| The television | Everyone (no filter) | One voice | My voice |
|---|---|---|---|
| off | 60, 2% wrong, 0.5 s | 60, 2% wrong, 0.5 s | 60, 2% wrong, 0.5 s |
| 20 dB under the person | mixed with 96 of its words a minute, 4.7 s | 60, 8% wrong, 0.5 s | 60, 5% wrong, 0.5 s |
| 12 dB under | mixed with 116, 8.4 s | 58, 26% wrong, 0.5 s | 60, 12% wrong, 0.5 s |
| 6 dB under | mixed with 139, 9.1 s | 57, 64% wrong, 0.6 s | 59, 15% wrong, 0.5 s |
| as loud as the person | mixed with 153, 9.7 s | 46, more wrong than right, 0.6 s | 60, 37% wrong, 0.5 s |

In the 36 minutes of television between those sentences, it made 2 messages of its own with **My voice**, both when it was as loud as the
person, and 13 with **One voice**, 8 of them then. **One voice** loses more because a television that is on when the conversation opens may be
the voice that starts it: that is when to record yours.

The same way, without a television:

- **someone else, as near as you** (36 pairs of people): **My voice** heard the 180 sentences (5% wrong) and took 36 of the other one's 205 for
  messages; **One voice** heard 169, and took 66;
- **you, from the other end of the room**, 18 dB lower (18 people): 89 sentences of 90 with **My voice**, 85 with **One voice**;
- **an everyday noise** (a washing machine, the rain, an engine: 17 of them), 12 dB under you: the 85 sentences, 6% wrong, as without a
  filter; 6 dB under: 83 and 84 of them, 14% wrong, where no filter gives 85 and 12%;
- **one word alone**, « Oui », « Stop ! » (27 synthetic voices): 260 of 270, as without a filter. A sneeze, a dog or a door is refused four
  times in ten, being like nobody; the rest of them are caught as before, by the ear.

When someone spoke as near as you and was not heard, the page says so for a few seconds: **That was me** has them listened to, from the words
they have just said. When others talk again and again, it offers **My voice**, or to record it. A recording stays in the voice folder
(`people/`), as sound, so that you can hear whose it is; the Voice section plays it and removes it.

The filter runs on the processor: 0.6 s of one core of an i9-14900K for each second in which someone speaks, 0.7 s when every core is busy,
next to nothing in a quiet room. Where the processor cannot keep up with it, the page says so, and everyone is heard. With the filter the
page turns off the browser's own gain, which turns a television up by 15 to 20 dB each time you are silent (measured in Chromium).

## What listens, and what speaks

Three small programs run beside the chat model, each a process of its own. They start with a conversation and stop ten minutes after the
last one.

| Part | What it is | Where |
|---|---|---|
| Listening to one voice | [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) v2 and [CAM++](https://github.com/modelscope/3D-Speaker) (Apache 2.0) | processor |
| Hearing that someone speaks, and when they have finished | [Silero VAD](https://github.com/snakers4/silero-vad) 6.3 (MIT), [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) 3.2 (BSD 2-Clause) | processor |
| The ear: what was said | [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0), through [speech.cpp](https://github.com/nyosegawa/speech.cpp) (MIT) | the small one on the processor, the large one on a card |
| The voice | [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (MIT; Kyutai), 27 voices | processor |
| or | [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) (Apache 2.0), 9 voices, through speech.cpp | a card |

### On which card, or on the processor

By default, never on a card the chat model uses: an ear or a voice working there without a pause takes a third of its speed, the two half of
it. On a machine with two V100s and a model on one of them, the large ear goes to the other; with a model on both, or a single card,
everything runs on the processor. When the chat model loads on a card an ear or a voice sits on, they leave it first, and go on elsewhere:
one of Qwen3-TTS's voices, which needs a card, then gives its place to Pocket TTS's until a card is free again.

What the voice takes from the chat model when everything runs on the processor (an i9-14900K), in tokens/s of `basalt-bench` for a
conversation, a structured answer and prose. Each program worked without a pause for the whole measure, the filter on a television that never
stopped talking: a real conversation asks less of them.

| Beside the chat model | Qwen3.6-35B-A3B | Qwen3.8-Flash-Next |
|---|---|---|
| nothing | 277, 496, 259 | 97, 185, 91 |
| the filter that listens to one voice | 279, 496, 259 | 95, 184, 91 |
| the filter, the ear and a voice | 277, 494, 257 | 94, 183, 89 |

Qwen3.8-Flash-Next computes experts on the processor too; the differences on the other model are those of one run to the next. On the other
card, the ear or the voice takes nothing from the model either.

If one of them stops on a card, whatever the reason, the processor hears or says that same sentence and goes on. No card is tried again by
itself: **More settings** says which program stopped and where, **Monitor > Logs** says why
(the Monitor is the tab with a pulse line), and **Try the card again** does.

The Voice section's **More settings** says what runs where, and why. You can choose the ear, where it listens and where the voice speaks; the section
says what a choice costs the model.

### The ear

It writes 14 languages, and hears which one is spoken. Measured on recordings in French, the words wrong and the time one takes on a V100,
or on an i9-14900K (6 threads, 10 for the large one):

| Ear | A short sentence (3 s) | A long one (11 s) | Memory |
|---|---|---|---|
| Cohere Transcribe 2.0 nano, on the processor | 3.0%, in 0.15 s | 4.4%, in 0.43 s | 0.6 GB |
| Cohere Transcribe 2.0, on the processor | 2.9%, in 0.56 s | 3.0%, in 1.43 s | 2.3 GB |
| Cohere Transcribe 2.0, on a V100 | 3.0%, in 0.07 s | 3.0%, in 0.17 s | 2.7 GB of the card |

The sentences are people's, from FLEURS; the short ones are cut at their first pause, as the ear gets them in a conversation.

On very short ones the large ear does better: of 540 phrases of two to four words said by 27 synthetic voices, many of them with a foreign
accent, it wrote 496 right, the small one 448. Where no card is free and memory is not short, it can be set to listen on the processor, for 0.4 s more.

On a processor that other programs fill, an ear on the processor is slower: under Windows it runs a step above them (0.7 s for a short
sentence when every core is taken), elsewhere it goes on with one thread (0.9 s).

### The voices

A touch on a voice plays it, and chooses it. Each has its license, beside its name: some of Pocket TTS's were recorded under a license that
forbids a commercial use, and the Voice section says so. Pocket TTS also has a larger model for some languages, which its authors give as a preview.
**Qwen3 1.7B** follows an instruction on how to speak (*Calmly, with warmth*).

On a V100, Qwen3-TTS speaks five times faster than one listens (four times for the 1.7B), its first sound comes in 0.05 to 0.2 s, and it
takes 1.6 GB of the card (2.6 GB). It draws its sounds at random, and may lose a sentence: none of 288 for the 0.6B, five for the 1.7B. So,
from the second sentence of an answer on, the ear reads each one before you hear it, and one that came out wrong is said again, while the
one before it plays (not on `/v1/audio/speech`, where nothing says what has been heard). Pocket TTS draws nothing: on the processor it
speaks seven times faster than one listens, its first sound in 0.05 s.

Numbers, times, dates, units and amounts are said in words, in French and in English. Code, tables and links are shown and not read.

### The language

Français, English, or **either one**: it then hears which language you speak, and each sentence of an answer is read by the voice of its own
language.

## When you have finished

A silence is not the end of a sentence. At each pause, two things are looked at: how the voice sounds, and what the words say. Both
finished, it answers at once. A whole sentence said as if more was coming: it waits a second. Words left in the air (*I would like…*, or a last
« um »): it waits for the rest, two seconds. **Patience** sets both.
If you go on after it has started to answer, it stops, and what you add joins the same message. Interrupt it later, and the model is told how
far you heard: « that one », said in the middle of a list, is the one you had just heard.

On a server that others use too, what you say goes before the requests that wait (its `priority` is -1: [concurrent
requests](running.md#concurrent-requests)), after the answer being written when the engine has one slot.

## When you interrupt it

Speak over the voice, and it stops; a touch of the orb does the same. With a loudspeaker, the microphone hears the voice too. Browsers take
it out, not at once and not all; so the server, which knows what the voice is saying and when, does not take its echo for you either.
Measured with the loudspeaker's sound coming back in a small room (a simulated one), in Chromium and Firefox: thirty answers of fifteen
seconds, nobody speaking. The voice hesitated for half a second now and then, mostly in its first seconds, while the browser learns the room.
It answered itself once, where nothing took the echo out and the sound card had just lost a moment. Where the echo stays, the page says so,
once: with headphones, or a lower volume, you are heard better.

A word said wholly under the voice counts when it is for it: *stop*, *wait*, *no*, or *yes* when it has just asked you something. Otherwise it
goes on.

Noises are no messages: of 2,000 everyday noises (ESC-50: coughs, sneezes, doors, dogs, keyboards), 27 ended in words, without the noise
reduction of a browser, which comes before. Neither are « mm-hmm » nor a laugh: the voice goes on.

## With OpenAI's API

While the voice mode is on, the server answers OpenAI's audio routes, for any client that speaks that API:

- `POST /v1/audio/transcriptions`: a recording of two hours at most (WAV, and with ffmpeg MP3, OGG, FLAC, M4A, MP4, WebM and others), as
  `json`, `text`, `verbose_json`, `srt` or `vtt`;
- `POST /v1/audio/speech`: a text, as `wav` or `pcm`, and with ffmpeg (the Images tab's, or the system's) as `mp3`, `opus`, `aac` or `flac`.
  `voice` is a voice of the Voice section (`estelle`, `ryan`, `qwen3-1.7b:serena`); OpenAI's own names give the one that is set.

Two voices at most are kept started: a third one waits for the end of a sentence, and takes the place of the one used longest ago.

```bash
curl http://127.0.0.1:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "Bonjour, il est 14 h 30.", "voice": "estelle", "response_format": "wav"}' -o hello.wav
```

## Options

The page's Voice section sets all of this, and the server keeps it. What is given on the command line, or in `--config`, wins, and the section says so.

| Option | |
|---|---|
| `--voice on\|off` | the voice mode (default: the Voice section's switch, off at first) |
| `--voice-language fr\|en\|auto` | the language listened to and spoken; `auto`: either one |
| `--voice-name NAME` | the voice: `estelle`, `pocket-24l:estelle`, `ryan`, `qwen3-1.7b:ryan` |
| `--voice-place auto\|N` | the card Qwen3-TTS's voices speak on (default: one the chat model does not use) |
| `--voice-tone TEXT` | how to speak, in words, for `qwen3-1.7b` |
| `--voice-ear auto\|cohere-nano\|cohere` | what listens |
| `--voice-ear-place auto\|cpu\|N` | where it listens |
| `--voice-who near\|known\|all` | who it listens to: the voice that starts the conversation (default), those recorded from the page, everyone |
| `--no-voice-hands-free` | push to talk |
| `--voice-patience SECONDS` | the silence that ends a sentence left in the air, 0.5 to 5 (default 2) |
| `--voice-thinking` | let the model think before a spoken answer (default: no, it starts sooner) |
| `--voice-style TEXT` | what the model is told of a spoken conversation, once, with the first message said (default: the page's own sentence) |
| `--voice-dir DIR` | where the files go (default `models/voice`); `none`: no voice, no Voice section |
| `--voice-speech EXE` | speech.cpp built for the cards (default: `bin/speech` when it is there); `off`: its release, on the processor only |
| `--https`, `--https-cert FILE`, `--https-key FILE` | https on the same address |

## speech.cpp on a V100

The Windows archive and the Docker image hold `bin/speech`, speech.cpp 0.17.0 as its author publishes the source, built for sm_70. Without it,
the Voice section downloads speech.cpp's own release, which listens on the processor. To build it, with the same CUDA Toolkit as Lapilli
(12.6 to 12.9):

```bash
git clone --recurse-submodules --branch v0.17.0 https://github.com/nyosegawa/speech.cpp && cd speech.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_FA=OFF -DGGML_NATIVE=OFF
cmake --build build --target speech-cli
```

and put `build/speech` (`speech.exe`) in `bin/`.

`GGML_CUDA_FA=OFF` leaves out ggml's flash attention: for Qwen3-TTS it picks, on a V100, a kernel that it does not compile for one, and the
program stops at the first sentence. Without it, speech.cpp computes the same attention as two matrix products.

Back to the [README](../README.md).
