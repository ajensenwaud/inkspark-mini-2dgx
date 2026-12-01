# InkSpark-Mini: Inkling-2-Mini on 2x DGX Spark (GB10) with TensorFold

Thinking Machines' Inkling-2-Mini (26.4B parameters, 3.4B active; MoE loop architecture)
served across two DGX Sparks with tensor parallelism, from our own EXL3 quantisation of Inkling's
NVFP4/MXFP8 release, on TensorFold v1.3.3. The recipe drafts with Inco AI's DFlash2 drafter.

## Running it

What you need:
- Two GB10 DGX Sparks joined by their CX7 ports
- Docker with the NVIDIA runtime on both
- SSH configured from the head to the worker.

Ports: 8888 (API), 29592 (between the Sparks).

Copy `scripts/local.sh.example` to `scripts/local.sh` and set `WORKER` (user@address) and `MASTER` (the head's CX7
address).

Commands:
```bash
scripts/prepare.sh        # the image, TensorFold v1.3.3 + patches-zig/ compiled in it, the DFlash2 drafter (pinned, 1 GB), on both Sparks
scripts/fetch_pack.sh     # the model from Hugging Face (pinned, 15.6 GB), on both Sparks, verified
./start.sh                # OpenAI API on :8888, model id Inkling-2-Mini
./start.sh restart
./stop.sh
```

The model: [ajensenwaud/inkspark-mini-2dgx](https://huggingface.co/ajensenwaud/inkspark-mini-2dgx).

Settings in `scripts/config.sh` (override in `scripts/local.sh` or on the command line): `SHAPE=long` (one
conversation at 1M, the default) or `SHAPE=agents` (eight at 128K each), `DRAFTER=dflash2|dspark|0`, `KV=fp8|bf16`, `VISION=1|0`,
`PORT`, `HOST`.

## Model

| | |
|---|---|
| Size | 15.6 GB, about 11.6 GiB on each Spark |
| Experts | 4 bpw |
| Attention, head | 6 bpw, 8 bpw |
| Kept as released | router, norms, convolutions, the loop's gates and messages, embedding (bf16) |
| Drafter | [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) by Inco AI, bf16 as released; its projections are rounded to NVFP4 when loaded (`DRAFT_WEIGHTS=bf16` keeps them) |
| Vision | bf16 as released by Thinking Machines |

## Quality

Settings: fp8 KV, temperature 1.0, reasoning high, 64K tokens / reply:

| Task | InkSpark-Mini | Thinking Machines' card |
|---|---|---|
| GSM8K (500) | 97.0 % | not reported |
| Global-MMLU-Lite (500 questions, 23 languages) | 82.2 % | not reported |
| MMLU-Pro (500) | 81.4 % | not reported |

## Speed

Settings: fp8 KV, DFlash2 drafter with block verification, 512-token replies, short prompts:

| Streams | Greedy | Thinking Machines' sampling (temperature 1.0) |
|---|---|---|
| 1 (chat / code / agent / report) | 89 / 138 / 91 / 86 tok/s | 91 / 109 / 105 / 87 tok/s |
| 2 | 137 tok/s in total | 152 tok/s in total |
| 4 | 213 tok/s in total | 209 tok/s in total |
| 8 (`SHAPE=agents`) | 261 tok/s in total | 280 tok/s in total |

Long prompts, one stream, greedy, cold (16K and 128K on `SHAPE=agents`, the rest on the default shape):

| Context | Reading the prompt | First token | Decode (drafter on) |
|---|---|---|---|
| 16K | 2,628 tok/s | 6.2 s | 75.9 tok/s |
| 128K | 2,383 tok/s | 55 s | 75.2 tok/s |
| 256K | 2,131 tok/s | 2.0 min | 67.6 tok/s |
| 512K | 1,760 tok/s | 4.9 min | 51.9 tok/s |
| 1M (1,032,744 tokens) | 1,313 tok/s | 13.1 min | 36.3 tok/s |

spark-bench picks its prompts at random, so single cells move by up to 10 % between runs; the depth cells are one
request each.

## Credits and licence

Thanks to Thinking Machines for Inkling-2-Mini, its vision tower and its DSpark drafter; Inco AI for the DFlash2 drafter;
tonyd2wild and knapcio, whose Inkling 2 Mini recipes the DFlash2 patches follow; Ash Hart
([@ashxhart](https://x.com/ashxhart)) for [TensorFold](https://github.com/ashhart/TensorFold); turboderp for
[exllamav3](https://github.com/turboderp-org/exllamav3), which made the pack; the transformers, vLLM and SGLang
contributors whose Inkling 2 Mini code was the reference for the port.

Mia AI Lab ([MiaAI-Lab](https://github.com/MiaAI-Lab)) for the TensorFold CUDA base image, and for her one-Spark
recipe, [Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold).
Our patches `0038`-`0047` port ideas from these of hers:

- DFlash2 drafter: `0018` mini DFlash2 drafter; `0021` batched DFlash2 ingest, FP8 fc/kv, graphed holds and shared
  ring attention; `0027` two-pass radix top-16 selector; `0031` calibrated DFlash2 verify widths at every stream
  count; `0032` 64K hot-vocabulary DFlash2 draft head.
- Block verification: `0033` block verification for sampled DFlash2 drafts; `0041` full-vocabulary block verification.
- Prompt kernels: `0009` mini prompt attention fused rows; `0034` prompt attention with the relative bias in-kernel;
  `0035` prompt loop gates read their inputs once; `0036` FlashAttention-2 prompt attention, one accumulator a row;
  `0037` prompt loop gates and row dots on tensor cores; `0044` E2 prompt kernels at every prompt row count; `0048`
  uncapped loop-gate registers.
- Prompt experts: `0043` rank-ordered prompt expert activations; `0049` prompt MoE V3 tiles.

Evaluation data: GSM8K (MIT), MMLU-Pro (MIT), Global-MMLU-Lite (Apache-2.0). Full list in `CREDITS.md`.

Recipe code: BSD 3-Clause. `patches-zig/` keep TensorFold's Apache-2.0. The model is Apache-2.0.
