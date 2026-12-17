# The voice, step by step

Talk to your model, and hear it answer. This page takes you from nothing to a conversation, then to your phone, in about ten minutes, most
of them for the download. *[En français](voice-tutorial.fr.md)*

1. [How it works](#how-it-works)
2. [Before you start](#before-you-start)
3. [Step 1: turn it on](#step-1-turn-it-on)
4. [Step 2: talk](#step-2-talk)
5. [Step 3: a television on, other people](#step-3-a-television-on-other-people)
6. [Step 4: from a phone or a tablet](#step-4-from-a-phone-or-a-tablet)
7. [Make it yours](#make-it-yours)
8. [If something goes wrong](#if-something-goes-wrong)
9. [Turn it off, or remove it](#turn-it-off-or-remove-it)

Every option, and how each part was measured, is in [the voice](voice.md).

## How it works

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="img/voice/how-dark.png"><img src="img/voice/how-light.png" alt="The loop of a spoken conversation. In your browser: the microphone and the loudspeaker. On the machine that runs Lapilli: 1, whose voice is it; 2, have you finished; 3, the ear writes your words; 4, your model answers; 5, the voice says each sentence. 0.7 s from your last word to its first sound; speak over it, and it stops." width="860"></picture></p>

1. **Whose voice is it?** A small network picks one voice out of the sound of the room: yours. What the television says stops here.
2. **Have you finished?** At each pause, it looks at how your voice sounded and at what your words say. *"I would like, um…"* is not a
   finished sentence: it waits.
3. **The ear** writes down what you said.
4. **Your model** answers. It is the one you chat with, unchanged: your words reach it as a typed message does, and the whole conversation
   is written in the chat.
5. **The voice** says each sentence as soon as the model has written it.

From your last word to the first sound of the answer, it takes about 0.7 s (Qwen3.6-35B-A3B on one V100, the ear on another). Speak over
the voice, and it stops to listen.

**Nothing you say leaves your machine.** The internet is needed once, to download the files. And the voice takes nothing from the speed of
a model that runs on its cards alone, and 1 to 3% of it from the Flash-Next, which computes on the processor too
([the figures](voice.md#on-which-card-or-on-the-processor)).

## Before you start

- **Lapilli 0.14 or later, with a model that answers when you type.** If you are not there yet, begin with the
  [Quick start](../README.md#quick-start-windows).
- **On the machine that runs Lapilli**: 1 GB on the disk for one language, and 4 GB of free memory, of which the voice takes less than 2 while
  you talk. Nothing else is to be installed: it brings its own programs. It needs no second card: everything can run on the processor. If the
  model leaves one of your V100s free, a better ear and other voices can go there ([Make it yours](#make-it-yours)).
- **On the device you talk to**: a recent browser, a microphone, and a loudspeaker or a headset. It is the microphone of *that* device, the
  one that shows the page: your PC, your phone, not the server in the next room.

It was tried in Chromium, Firefox and WebKit (Safari's engine, on a computer: we have no iPhone), with the server under Windows and under Linux. Under
Linux, what the page downloads runs on the processor; for an ear or a voice on a V100, [build speech.cpp](voice.md#speechcpp-on-a-v100) once, or use
the [Docker image](platforms.md#container-image), which holds it. The Windows archive has it already.

## Step 1: turn it on

Open the page (`http://127.0.0.1:8080/` on the machine itself), then **About** (the ⓘ button at the end of the tabs), and its
**Voice** section.

<p align="center"><img src="img/voice/install.png" alt="The Voice section just turned on: 1, the Voice mode switch; 2, the licenses to accept; 3, the Download button; below, the language you speak" width="760"></p>

1. Turn on **Voice mode**. The section lists what it has to download. The list follows **Language you speak**, just below: if it is not the
   right one, choose yours first.
2. Read the licenses (each name opens its text), then tick **I accept these licenses**.
3. Click **Download**.

| In the list | Size | What it does |
|---|---|---|
| Listening | 79 MB | hears that someone speaks, and when they have finished |
| The filter of the other voices | 101 MB | finds your voice among the others |
| Cohere Transcribe 2.0 nano, the ear | 477 MB | writes down what you said |
| Voices in English | 375 MB | the voices that answer you, 27 of them |

<p align="center"><img src="img/voice/downloading.png" alt="The download under way: 435 MB of 1.0 GB, the speed, the time left, and the button that stops it" width="760"></p>

Each file comes from its authors' own page and is checked when it arrives. If the connection is cut, or if you stop the download, it goes on
from there the next time. When everything is there, the section shows **Talk now**.

<p align="center"><img src="img/voice/ready.png" alt="The Voice section once everything is downloaded: the microphone is in Chat, beside the Send button, and a Talk now button" width="760"></p>

## Step 2: talk

Go to **Chat**. There is now a microphone (1) beside the Send button: click it (**Talk now**, in the Voice section, does the same).

<p align="center"><img src="img/voice/mic.png" alt="The message box of the chat, with the microphone beside the Send button" width="760"></p>

The browser asks once whether the page may use the microphone: **allow it**. Then say something, for instance *"Hello! Can you explain what
a black hole is, in two sentences?"*, and stop talking. There is nothing else to click.

The orb shows where you are:

<p align="center"><img src="img/voice/orb.png" alt="The orb in its four states: I'm listening; I hear you; Thinking; Tap the orb to interrupt" width="720"></p>

- **I'm listening**: your turn.
- **I hear you**: you are speaking.
- **Thinking…**: the model has your words.
- **Tap the orb to interrupt**: it is answering.

And at any time:

- **Interrupt it.** Just speak, as you would to someone: *"wait"*, or your next question. With a television on, a very short word may be
  missed: say a little more. Touching the orb always works.
- **Take your time.** Hesitate, look for a word: when your sentence sounds unfinished, it waits for the rest. If you go on just as it starts to
  answer, it stops, and what you add joins the same message.
- **Mute the microphone** with the button on the left.
- **Go back to the keyboard** with the button on the right, or Esc. Everything that was said is written in the chat: go on by typing, or click
  the microphone again.

## Step 3: a television on, other people

A microphone hears the whole room. **Who it listens to**, in the Voice section, says what to do about it:

| | It listens to | Choose it when |
|---|---|---|
| **One voice** (the default) | the voice that starts the conversation | you are alone, or nearly |
| **My voice** | the voices recorded here, and no other | a television or a radio is on, people talk near you |
| **Everyone** | the whole room | several of you talk to it together |

**My voice** asks for one thing, once: that you read a few sentences aloud.

<p align="center"><img src="img/voice/record.png" alt="Record your voice: 1, My voice is chosen; a short text to read, a name; 2, the Start reading button" width="760"></p>

1. Choose **My voice**.
2. Type a name, click **Start reading**, and read the text with your everyday voice, into the microphone you will use. A quiet moment is best,
   but not needed.

<p align="center"><img src="img/voice/reading.png" alt="The reading under way: the bar is almost full, and 3, the I am done button can be pressed" width="760"></p>

3. Go on to the end of the text, then click **I am done**.

<p align="center"><img src="img/voice/recorded.png" alt="The recorded voice in the list, with buttons to hear it and to remove it, and Add a voice" width="760"></p>

From then on, it answers the people in this list only. Up to eight can be there (**Add a voice**). What you read stays, as a short sound, in
the voice folder of this machine: the arrow plays it, the bin removes it.

In a conversation, when someone else speaks as near as you and is left out, the page says **Another voice, ignored**. If it was you, click
**That was me**.

## Step 4: from a phone or a tablet

Browsers give the microphone to secure pages only: those in `https`, and the machine's own `localhost`. So the server has to answer in
`https`, which takes one switch.

1. **Let other devices in.** The server answers its own machine only, unless it is started with `--host 0.0.0.0`: add it to the command you start it
   with, and start it again. On a network that you share with others, add `--api-key KEY` too, and type this key once on each device, in **About** >
   **Page settings**. If Windows asks about the firewall, allow private networks.
2. **On the server's machine**, in the Voice section, turn on **Microphone of other devices** (1). The section shows your server's
   address (2).

<p align="center"><img src="img/voice/phone-switch.png" alt="Microphone of other devices turned on (1), and the https address to open on the phone (2)" width="760"></p>

3. **On the phone**, on the same Wi-Fi, open that `https` address.
4. **The browser warns you, once.** The server made its certificate itself, so no authority vouches for it. On your own network, with your own
   machine, that is expected:

   | Browser | What to press |
   |---|---|
   | Chrome | **Advanced**, then **Proceed to …** |
   | Edge | **Advanced**, then **Continue to …** |
   | Firefox | **Advanced…**, then **Accept the Risk and Continue** |
   | Safari | **Show Details**, then **visit this website** |

5. Touch the microphone, allow it, and talk.

<p align="center"><img src="img/voice/phone.png" alt="A spoken conversation on a phone: the questions, the answers, and the orb while it speaks" width="280"></p>

If you opened the page by `http://` on the phone, nothing is lost: the microphone offers **Open it by https**, and one touch does it. With a
certificate of your own there is no warning: see [From a phone or another PC](voice.md#from-a-phone-or-another-pc).

If the Wi-Fi stalls in the middle of a sentence, the page says **Reconnecting…**, then goes on where it was.

## Make it yours

<p align="center"><img src="img/voice/voices.png" alt="The voices to hear and choose, Hands free or Push to talk, and the Patience slider" width="760"></p>

- **Voice**: a touch plays a voice, and chooses it.
- **Language you speak**: French, English, or **Either one**. With that last choice, you may go from one to the other in the same conversation,
  and each answer is read by a voice of its own language.
- **How you talk**: **Hands free**, or **Push to talk**: hold the orb, or the space bar, while you speak. In a noisy place, this is the surest.
- **Patience**: how long it waits when your sentence sounds unfinished, 2 seconds at first. More if it cuts you off, less if it keeps you waiting.
- **Think before a spoken answer**: off, it answers at once. On, the model thinks first, in silence.

**More settings** shows which ear and which voice are in use, where they run, and why:

<p align="center"><img src="img/voice/more.png" alt="More settings on a machine with two V100s: the large ear and Qwen3-TTS 1.7B on card 1, which the model does not use; the ear, the voice model, where each runs, and how the voice speaks" width="760"></p>

- **The ear**: the large one makes half the mistakes on very short sentences. If the model leaves one of your V100s free, download it (2.1 GB,
  in **Files on this server**, at the bottom): it goes there by itself.
- **Voice model**: **Pocket** is light, and runs on the processor. **Qwen3 0.6B** and **1.7B** (1.1 and 2.1 GB to download)
  need a V100 that the model does not use; the 1.7B can be told **How it speaks**: *Calmly, with warmth*.
- **What the model is told**: the sentence that asks it for short answers, made to be heard. Change it as you like.

## If something goes wrong

| What you see | What to do |
|---|---|
| No microphone beside the Send button | The voice mode is off: turn it on in **About** > **Voice**. |
| *Some of the voice's files are not here yet* | **About** > **Voice**, then **Download**. |
| *This machine is short of memory for the voice* | Close a program on the server: the voice always leaves 2 GB to the others. |
| *The microphone needs a secure page* | This page was opened by `http` from another device: click **Open it by https** ([step 4](#step-4-from-a-phone-or-a-tablet)). |
| *The browser refused the microphone* | Click the icon beside the page's address, allow the microphone, then reload the page. |
| *No microphone was found*, *Another program is using the microphone* | Plug one in, or close the other program; then check which microphone your system uses. |
| It writes what the television says | It spoke before you, and is being followed. Choose **My voice**, and record yours ([step 3](#step-3-a-television-on-other-people)). |
| *Another voice, ignored*, and it was you | Click **That was me**. If it happens often, record your voice again, with this microphone. |
| It answers before you have finished | Raise **Patience**. |
| It keeps you waiting | Lower **Patience**. If someone else is talking in the room, choose **My voice**. |
| It does not stop when you speak | Say two or three words more, or touch the orb. |
| *The microphone hears the voice* | The loudspeaker is loud, and this browser leaves its echo in: headphones, or a lower volume. |
| *It hears everyone now* | This processor cannot keep up with the filter, or the filter stopped: use **Push to talk** where others speak. |
| *This answer is not said aloud* | The voice stopped; the answer is written all the same. **Monitor** (the tab with a pulse line) > **Logs** says why. |
| *The connection to the server was lost* | The server did not answer for thirty seconds. Check it, and the Wi-Fi, then click the microphone again. |
| The first conversation of the day starts slowly | The voice's programs start with it, in a few seconds, and stop ten minutes after the last one. |

**Monitor** > **Logs** keeps what each part says. If you [report a problem](https://github.com/chris83-dev/lapilli-v100/issues), add its last
lines (read them first: they may name your folders), your browser, and what **More settings** says is in use.

## Turn it off, or remove it

Turn off **Voice mode**, and nothing of it runs any more. Its files stay, for the next time. To free the disk, open **More settings**, then
**Files on this server**: each bin removes one part.

<p align="center"><img src="img/voice/files.png" alt="The voice's files on this server, each with its size, a button to remove it, or one to download it" width="760"></p>

## Further

- [The voice](voice.md): what each part is, how it was measured, every option of the command line.
- [With OpenAI's API](voice.md#with-openais-api): the same ear and the same voices for your own programs.

Back to the [README](../README.md).
