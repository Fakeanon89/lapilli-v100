# LoRA adapters: one model, several ways to answer

A LoRA adapter is a small file that changes how a model answers, without changing the model's weights. Lapilli loads it beside the
model and adds it to the requests that ask for it. One model can hold up to 8 adapters, and one request can mix up to 4 of them. The
weights stay loaded once: a request with an adapter and a request without one can run at the same time.

The words are llama.cpp's (`--lora`, `--lora-scaled`, the `lora` field of a request, `/lora-adapters`), with vLLM's routes to
load and unload one while the server runs. A client or a llama-swap setup that already uses them does not change.

Back to the [README](../README.md). Every option in one table: [configuration](configuration/index.md#adapters).

## What this version takes

- **Gemma 4**, on every matrix of a layer but its experts: the attention's q, k, v and output, and the gate, up and down of its
  dense MLP (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` in a GGUF adapter; `q_proj`,
  `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` in a PEFT one).
  - On the layers whose values are their keys there is no v, as in llama.cpp: the pair on k changes the keys and the values,
    and a pair on v is refused there.
  - The routed experts are refused, and so is their router (`ffn_gate_inp`):
    `lora: this adapter changes the routed experts (ffn_down_exps, 30 layers): not supported on this model yet`.
  - The drafter's layer takes no adapter: its drafts are checked by the model with the adapter, so the words are the same,
    only fewer drafts may be kept.
- Other models refuse adapters: `lora: this model takes no adapters: Lapilli applies them to Gemma 4 for now`.
- **Two formats, as they come**: a GGUF adapter (llama.cpp's `convert_lora_to_gguf.py` writes them), or a PEFT folder
  (`adapter_config.json` beside `adapter_model.safetensors`, what Hugging Face's PEFT saves). rsLoRA is taken.
- **Never a pickle file** (`.bin`, `.pt`, `.ckpt`): they can run code. Use the safetensors or GGUF form of the adapter.
- Ranks up to 512. Scales from -10 to 10: a negative scale takes away what the adapter adds.
- An adapter that also changes the vision tower is refused, unless you start with `--lora-text-only`: its text part is then
  applied, and a start line says what was left out.
- Nothing is skipped in silence: a matrix that does not fit, a setting Lapilli does not run (DoRA, for one), a value that is not
  a finite number: the adapter is refused, and the sentence says why.

## Start with an adapter

```sh
bin/basalt serve models/gemma-4-26b.basalt --alias gemma4-q8 \
  --lora domain=lora/adapter.gguf --lora-init-without-apply \
  --lora-alias gemma4-q8-lora=domain:1.0
```

Two model names now answer, from one copy of the weights: `gemma4-q8` is the model alone, and `gemma4-q8-lora` is the model with the
adapter. Both are listed by `GET /v1/models`, and a reply names the model as the request asked for it.

| Option | What it does |
| --- | --- |
| `--lora [NAME=]FILE` | Loads an adapter: a GGUF file or a PEFT folder. As in llama.cpp, it applies at 1.0 to the requests that choose nothing. Repeatable. |
| `--lora-scaled [NAME=]FILE:SCALE` | The same, at another scale. The scale starts after the last colon, so `C:\lora\a.gguf:0.5` works. |
| `--lora-init-without-apply` | Loads the adapters at scale 0: the model's own name answers without them. |
| `--lora-alias NAME=ADAPTER[:SCALE][,...]` | Another name for the model, which answers with these adapters at these scales (1.0 when left out). Repeatable. |
| `--lora-text-only` | Takes an adapter that also changes the vision tower, for its text part alone. |
| `--lora-vram-mib N` | VRAM the first card keeps for the adapters (an engine flag). The server works it out itself for the adapters of the start; give it to keep more, for adapters you will load later by the API. |

- Adapters are numbered from 0, in the order of the options. Their name is `NAME`, else the file's name without `.gguf` or
  `.safetensors`, else the folder's name. Two adapters with one name are refused.
- A name of `--lora-alias` must be free: another model, its file name, another alias. The server checks the names before it
  loads anything, and knows them from the start: a request for `gemma4-q8-lora` that arrives while the model loads waits for it.
- When the engine starts, and each time it starts again, the server loads every adapter into it. A refusal stops the start, with
  the engine's sentence: `lora: adapter.gguf is made for qwen35, this model is gemma4`. An engine older than adapters says
  `lora: this engine cannot apply adapters`. An adapter loaded by `POST /v1/load_lora_adapter` that the engine refuses when it
  starts again (its file went away, or no longer fits) is forgotten instead, with a warning in the server's log, and the model
  starts.
- **The VRAM they take.** Before the engine starts, the server reads the size of each adapter in its file (its tables in 16
  bits, and the scratch they share) and has the engine keep that much on the first card (`--lora-vram-mib`; with it, each
  running slot also keeps room for the graphs of its windows with adapters). The start says
  how much: `[server] lora     4 MiB of VRAM kept for the adapters of the start (--lora-vram-mib)`. A number you give is kept
  as it is; one too small for the adapters of the start stops the model's start:
  `lora: the adapters of the start need 4 MiB of VRAM, --lora-vram-mib 2 keeps less: give --lora-vram-mib 4 or more`.

## In the page

In About (the ⓘ button at the end of the tabs), **Engine settings**, the **LoRA adapters** block sets the same as `--lora`,
`--lora-scaled`, `--lora-init-without-apply`, `--lora-text-only` and `--lora-alias`, for the model the page serves, without a command line. It
opens once the model has loaded (until then the section says `LoRA adapters: known once the model has loaded.`); a model that
takes no adapters says so instead.

- **Add an adapter**: its **Adapter name**, its **File** and its **Scale**, from -10 to 10 (1 as it was trained, 0 off, a negative
  scale takes away what it adds). With **The model alone** (below), these **Scale** fields go: the names of **Other model names**,
  and a request's `lora` field, apply the adapters at their own scales. The files are those of the `lora` folder beside the model
  file, and no other: a GGUF file or a PEFT folder. A file the server refuses is in the list, unavailable, with its reason:
  `old.bin is a pickle file, which can run code: use safetensors or GGUF`.
- **Requests that choose no adapter**: **With the adapters**, or **The model alone**. The model alone loads them all the same:
  other model names and a request's `lora` field apply them.
- **Without the image part**: takes an adapter that also changes image input, for its text part alone.
- **Other model names**, with **Add a name**: each name answers with up to 4 of the adapters, each at its scale, from the same
  weights; `GET /v1/models` lists it.

**Apply and restart** applies them with the section's other settings: the engine restarts, after the response being written if
there is one, with the VRAM the adapters need set aside. An adapter the engine refuses puts the previous settings back, and the
section says why. The server keeps them for the model, for everyone who uses it, and the section says what serves:
`Serving: style (rank 8, 1 MB) · 1 MB of VRAM set aside for adapters`. At a later start, an adapter whose file has gone, or that
the engine refuses, is left out with the model names that apply it, and the model starts: the section says why
(`Left out at the last start: …`), and a request for one of those names gets a 404 that says so.

An adapter option on the command line or in the config file wins over all of the page's: the section then shows what serves, and
says to change it there. A model on several engines (`--gpu-mode pool`) takes its adapters from the command line.

## In a config file

Paths are relative to the config file, as `model` is:

```json
{ "version": 2, "models": [ {
    "model": "models/gemma-4-26b.basalt", "alias": "gemma4-q8",
    "lora": { "domain": "lora/adapter.gguf", "style": { "path": "lora/style", "scale": 0.5 } },
    "lora-init-without-apply": true,
    "lora-alias": { "gemma4-q8-lora": { "domain": 1.0 }, "gemma4-q8-both": { "domain": 1.0, "style": 0.5 } },
    "lora-vram-mib": 64 } ] }
```

The list forms of the command line work too: `"lora": ["domain=lora/adapter.gguf"]`, `"lora-scaled": ["lora/style:0.5"]`,
`"lora-alias": ["gemma4-q8-lora=domain:1.0"]`. The command line replaces the file's adapters, as for any repeatable option.

## Choose per request

By the model's name, with nothing else to know:

```json
{ "model": "gemma4-q8-lora", "messages": [ { "role": "user", "content": "Hello" } ] }
```

Or by llama.cpp's `lora` field, which names each adapter by its number (`"id"`) or by its name (`"name"`), with its scale. It works
on `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/messages`:

```json
{ "model": "gemma4-q8", "lora": [ { "id": 0, "scale": 0.5 } ], "messages": [ { "role": "user", "content": "Hello" } ] }
```

- What wins: the `lora` field, then the model's name, then the scales set for everyone (`POST /lora-adapters`), then the ones of
  the start. As in llama.cpp, an adapter the field leaves out is at 0: `"lora": []` is the model alone.
- A bad field is refused with a 400 before any text: an adapter that is not loaded (`lora: no adapter 3. Loaded: 0 (domain)`), a
  scale out of range, one adapter twice, more than 4 with a scale other than 0.
- Each mix keeps its own conversations. A conversation that the model wrote with one mix (its adapters, their files and their
  scales) is never resumed by a request with another one, in VRAM, in RAM or on disk.
- Changing the adapters or a scale in the middle of a conversation reads it again in full (about 4 s for 16,000 tokens of
  Gemma 4 on a V100); the version written with the old mix stays in RAM, to come back to.

## Routes

| Route | What it does |
| --- | --- |
| `GET /lora-adapters` | The adapters: llama.cpp's fields, then Lapilli's. `[{"id": 0, "path": "lora/adapter.gguf", "scale": 0.0, "task_name": "", "prompt_prefix": "", "name": "domain", "rank": 8, "vram_mib": 3, "aliases": ["gemma4-q8-lora"]}]` |
| `POST /lora-adapters` | `[{"id": 0, "scale": 0.5}]` sets the scales for everyone: `{"success": true}`. An adapter the list leaves out goes to 0. A reply already running keeps its own. |
| `GET /v1/models` | One more row for each name the adapters give a model, as vLLM lists an adapter: `{"id": "gemma4-q8-lora", "object": "model", "parent": "gemma4-q8", "root": "domain", ...}`, with the model's `status`. |
| `POST /v1/load_lora_adapter` | vLLM's route: `{"lora_name": "style", "lora_path": "style.gguf"}`. |
| `POST /v1/unload_lora_adapter` | vLLM's route: `{"lora_name": "style"}`. |

With several models, add `?model=NAME` to the URL; without it, the routes act on the model the page shows.

**Load and unload while the server runs.** The adapter is loaded at scale 0 for everyone, and its name becomes a model name that
applies it at 1.0, as in vLLM: `{"model": "style", ...}`. A load or an unload waits for the replies running to end, and the new
requests wait for it meanwhile. A sleeping model is woken for it; a model that is not loaded takes no adapter (load it first, with
`POST /v1/load`). A request that was waiting when an adapter it asked for was unloaded or replaced is refused:
`lora: adapter 2 changed while this request waited: send it again`. A request that asked for an adapter's
name and was still waiting when it was unloaded is refused too: `lora: the model name style was unloaded while this request waited`. Once an adapter is
unloaded (or forgotten at a start), a request for its name gets a 404 that says so until a load gives the name back, as long as the server runs (it keeps
the last 64 such names; with several models, a name that serves nothing is a 404 anyway).

- `lora_path` is a file or a folder **inside the `lora` folder beside the model file**, and nowhere else: no absolute path, no `..`,
  no link that leads out, for a PEFT folder's two files too. The command line and the config file can name any path; the API
  cannot. Nothing is downloaded.
- **Room.** A load must fit in the VRAM the engine keeps for adapters (`--lora-vram-mib`: by default what the adapters of the
  start take, so none is left for another). One that does not fit is refused at once, with the number to start with next time:
  `lora: style does not fit in the 4 MiB of VRAM kept for adapters (with it they need 7): start the model with --lora-vram-mib 7`.
  To load adapters while the server runs, start it with `--lora-vram-mib` large enough for them all.
- 404: no such file, or no adapter of that name (and, for a request, the name of an adapter unloaded since). 409: 8 adapters are loaded already, the name is taken, the adapter does not fit
  in the VRAM kept for adapters (the sentence above) or the card itself has no room left for it, the model is not loaded, an
  alias of `--lora-alias` applies the adapter you unload, or the replies running did not end within 5 minutes. A file the
  engine refuses is a 400, with its sentence.
- With `--gpu-mode pool`, the adapters belong to the model: each card's engine holds them all, and a load reaches every
  engine at one gap, or none of them.
- These routes are protected as `/v1/load` is: they need the API key when the server has one, and refuse a request from another
  site's page.

## With llama-swap

llama-swap's `setParamsByID` adds a field to the requests for a model name, and makes that name an alias of the model. Give it
llama.cpp's `lora` field:

```yaml
models:
  "gemma4-q8":
    cmd: |
      /opt/lapilli/bin/basalt serve /models/gemma-4-26b.basalt --alias gemma4-q8 --port ${PORT}
      --lora domain=/models/lora/adapter.gguf --lora-init-without-apply
    filters:
      setParamsByID:
        "gemma4-q8-lora":
          lora:
            - id: 0
              scale: 1.0
```

`gemma4-q8` answers as the model alone, `gemma4-q8-lora` with the adapter, and llama-swap never loads the model twice. Without
llama-swap, `--lora-alias` gives Lapilli the second name itself.
