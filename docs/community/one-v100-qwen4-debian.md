# One V100 PCIe on Debian 13: Qwen4-35B-A3B at 250 W

Reported by **rolsch** in [issue #18](https://github.com/chris83-dev/lapilli-v100/issues/18#issuecomment-7714051792),
December 14, 2026, with v0.14 built from source. Qwen4-35B-A3B NVFP4-GPTQ runs on one V100 PCIe 32 GB at its 250 W
power limit, with every expert of the model on the card and the image server (`sd-server`) on the same card. The figures
below are his, as he reported them.

## The machine

| | |
|---|---|
| GPU | 1 x Tesla V100-PCIE-32GB (Volta, GV100), power limit 250 W |
| PCIe | 3.0 x16, running at its full 8 GT/s and x16; the card's slot is on NUMA node 1 |
| CPU | 2 x Intel Xeon E5-2673 v4, 20 cores each (40 cores, 80 threads), 2.30 GHz base, 3.60 GHz maximum, 100 MB of L3 in all, no AVX-512 |
| Memory | 512 GB over 2 NUMA nodes |
| System | Debian 13, NVIDIA driver 580.196.07, CUDA Toolkit 12.9.86 (CUDA runtime 13.0) |
| Version | v0.14 (`5e0c7193e`, the `v0.14.0-v100.1` release), built from source |
| Model | Qwen4-35B-A3B NVFP4-GPTQ (`Qwen4-35B-A3B-NVFP4-GPTQ.basalt`) |

## The test

The server, with the image server beside it:

```sh
basalt serve \
  Qwen4-35B-A3B-NVFP4-GPTQ.basalt \
  --gpu 0 \
  --ple-io ram \
  --host 0.0.0.0 \
  --port 8080 \
  --images-server sd-server
```

`--ple-io ram` locks the pack's per-token table in RAM at start ([Requirements](../../README.md#requirements)). His start
log says the weights took 19.7 GiB (19.2 GiB on the card, 0.5 GiB in RAM) and loaded in 41.5 s, every expert stayed on
the card, and the server opened 64 slots of up to 262,144 tokens with elastic KV, drafts on (`spec=8`). He reports about
31.5 GB of VRAM in use.

He measured with `tools/bench_serve.py` and prompts of his own; the bench keeps its warm-up passes out of the figures.

## Writing

| Workload | Tokens/s |
|---|--:|
| Structured JSON | 175.5 |
| Thinking | 145.8 |
| Code | 140.7 |
| Conversation | 127.8 |
| Prose | 118.4 |
| French | 115.6 |
| Chinese | 113.4 |
| Story | 110.5 |

## Prompt reading

| Prompt | Tokens/s |
|---|--:|
| 4K | 2,725 |
| 16K | 2,975 |
| 32K | 2,950 |
| 64K | 2,795 |

## The Expert map

During this run the **Expert map** stayed still. With every expert on the card, v0.14 plans each layer's experts on the
card itself, so the server never sees which ones a token went through. Basalt fixed this upstream: the card now counts the
experts each token goes through, and v0.16 takes the fix in
([our reply](https://github.com/chris83-dev/lapilli-v100/issues/18#issuecomment-7747169399)).

## The report

His full report, with the start log and the bench's two result files (`qwen4_nvfp4_gptq_prefill.json` and
`qwen4_nvfp4_gptq_decode.json`), is in [issue #18](https://github.com/chris83-dev/lapilli-v100/issues/18#issuecomment-7714051792).
Thank you, rolsch.
