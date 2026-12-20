# AEON vLLM Ultimate ROCm (x86)

## Quick start (Docker, gfx1201)

This branch documents the Inkling-2-Mini from-source gfx1201 image
(TheRock ROCm 10.0.0, torch 2.13.0+rocm10.0.0, Python 3.14). The image
is published at `ghcr.io/aeon-7/aeon-vllm-ultimate-rocm` with tags
`inkling2-r6` and `inkling2-r6-gfx1201-2026-11-25`.

```
docker pull ghcr.io/aeon-7/aeon-vllm-ultimate-rocm:inkling2-r6
```

Serve recipes (stock and overlay, TP=1 and TP=2, DSpark opt-in,
multi-variant ablation, VRAM and env flags) are in
`docs/inkling2-rocm/RECIPES.md`. Build notes and the stack pin list are
in `docs/inkling2-rocm/DOCKER.md` and `docs/inkling2-rocm/MANIFEST`.

The older Qwen early-access image on main is unchanged.

[![Buy me a coffee on LotusMake](https://lotusmake.com/badges/coffee-light.v2.svg)](https://lotusmake.com/support) [![Subscribe on lotusmake.com](https://lotusmake.com/badges/subscribe-light.v2.svg)](https://lotusmake.com/support?mode=tiers)

Early access. Pending community testing. This is not a final release.

`ghcr.io/aeon-7/aeon-vllm-ultimate-rocm`

Sibling images:

| Host | Image |
|---|---|
| ROCm x86 (this repo) | `ghcr.io/aeon-7/aeon-vllm-ultimate-rocm` |
| NVIDIA Blackwell x86 | `ghcr.io/aeon-7/aeon-vllm-ultimate-rtx` |
| DGX Spark | `ghcr.io/aeon-7/aeon-vllm-ultimate` |

## What this image is

Official vLLM **v0.31.0** ROCm image, digest `sha256:749f6f3f944f12af49966ac523c1f8573e4b229594b541954bd5f879b4496b1f`, plus two AEON Python patches. Nothing was recompiled. ROCm inside the base image is 7.2.3. The base already contains gfx90a, gfx942, gfx950, gfx1100, gfx1101, gfx1150, gfx1151, gfx1200, and gfx1201.

| Patch | What it changes | Default |
|---|---|---|
| MXFP6 dequant-once | The Gated DeltaNet MXFP6 projections are unpacked once at load, with the same function stock vLLM calls on every forward. Activations stay quantize-dequantize. Output matches stock emulation. | `AEON_MXFP6_DEQUANT_AT_LOAD=1` |
| vLLM #55601 | Hybrid Mamba state is indexed by `mamba_block_size`, so a DFlash2 drafter does not point prefix-cache hits at the wrong state. | Always applied |

Not in this early-access build: a gfx12 packed MXFP4 kernel, vllm-omni speech-out, the reasoning-EOS force-end port, and any W4A8 / FP8-KV / quantized-allreduce path. Those change numerics or are not validated. AITER stays off (`VLLM_ROCM_USE_AITER=0`) except where you opt in later.

16 GB cards do not have room for the unpacked MXFP6 copy. Set `AEON_MXFP6_DEQUANT_AT_LOAD=0` there. Output stays the same and decode is slower.

## Which weights

ROCm does not load the NVIDIA checkpoint.

| Checkpoint | Where it runs |
|---|---|
| [AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-MXFP4-MXFP6-ROCm](https://huggingface.co/AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-MXFP4-MXFP6-ROCm) | This image. Quark MXFP4 MLP + MXFP6 GDN. Gated early access. |
| [AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED](https://huggingface.co/AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED) | CUDA only (DGX Spark, RTX 5090, RTX PRO 6000). Do not point this image at it. |

The Hugging Face card above is the source of truth for the weights. The serve kit's scripts still run on stock `vllm/vllm-openai-rocm:v0.31.0` by bind-mounting these same two files. This image bakes those files in, so the mount is unnecessary.

DFlash2 on ROCm uses the **BF16** drafter, not the NVFP4 one. The current drafter card is [AEON-7/AEON-DFlash2-Qwen3.8-27B](https://huggingface.co/AEON-7/AEON-DFlash2-Qwen3.8-27B) (`bf16/`). The ROCm weight repo also ships an earlier `dflash2/` folder.

## Pull

```bash
docker pull ghcr.io/aeon-7/aeon-vllm-ultimate-rocm:2026-10-06-v0.31.0-x86-early-access
```

Tags `early-access` and `x86` point at the same build until a tested tag replaces them. Pin the digest once `docker pull` prints it.

## 2× Radeon AI PRO R9700 (gfx1201, 32 GB)

Text-only. TRITON attention on the target and on the draft. RCCL on Simple with P2P off. Context 65,536. DFlash2 K=9 with the batch-size lattice. Prefix caching stays off until the baked #55601 line has been checked on AMD. MXFP6 unpack-once is on.

Keep the iGPU out of `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES`. The example assumes the two R9700s are `0,1`.

```bash
MODEL=$HOME/models/aeon-mxfp4-rocm
DRAFT=$MODEL/dflash2          # or the bf16/ folder of AEON-DFlash2-Qwen3.8-27B
CACHE=$HOME/.cache/aeon-vllm-rocm
mkdir -p "$CACHE"

docker run -d --name aeon-rocm \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ipc=host \
  --shm-size 16g \
  -p 8000:8000 \
  -e HIP_VISIBLE_DEVICES=0,1 \
  -e ROCR_VISIBLE_DEVICES=0,1 \
  -e NCCL_PROTO=Simple \
  -e NCCL_P2P_DISABLE=1 \
  -e VLLM_ROCM_USE_AITER=0 \
  -e AEON_MXFP6_DEQUANT_AT_LOAD=1 \
  -v "$MODEL":/model:ro \
  -v "$DRAFT":/draft:ro \
  -v "$CACHE":/root/.cache/vllm \
  ghcr.io/aeon-7/aeon-vllm-ultimate-rocm:2026-10-06-v0.31.0-x86-early-access \
  /model \
  --served-model-name aeon \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 65536 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype auto \
  --attention-backend TRITON_ATTN \
  --no-enable-prefix-caching \
  --language-model-only \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --override-generation-config '{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0}' \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":9,"num_speculative_tokens_per_batch_size":[[1,2,9],[3,8,7],[9,12,6],[13,16,4]],"attention_backend":"TRITON_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"standard"}'
```

Plain serve, no drafter: drop `--speculative-config` and the `/draft` mount, and you can leave prefix caching on (remove `--no-enable-prefix-caching`). Raise `--max-model-len` to `131072` for that path. One 32 GB card uses `--tensor-parallel-size 1`, `HIP_VISIBLE_DEVICES` of that card only, and no `NCCL_*` variables.

Sampling above is the kit default (`temperature` 0.6). The checkpoint's own generation config may differ. Pass the request temperature you actually want to measure.

## Inkling-2-Mini on 2x Radeon AI PRO R9700: performance and recipe

Model home: [AEON-7/Inkling-Mythic-Mage-Unbound](https://huggingface.co/AEON-7/Inkling-Mythic-Mage-Unbound) on Hugging Face. Image: `ghcr.io/aeon-7/aeon-vllm-ultimate-rocm:inkling2-r8` (digest `sha256:0ecb77757eef1c1ab3c7d6ef3c24ab8e249fa1bacedee47d10d08864eec17fcd`, so pin with `ghcr.io/aeon-7/aeon-vllm-ultimate-rocm@sha256:0ecb77757eef1c1ab3c7d6ef3c24ab8e249fa1bacedee47d10d08864eec17fcd`).

![At a glance: up to 3.3x stock vLLM on 2x Radeon R9700, stock beside every figure](repo-assets/inkling2-r8/at-a-glance.png)

*At a glance: stock upstream vLLM vs the shipped AEON stack on the same 2x Radeon AI PRO R9700 box.*

### Stock vLLM vs AEON stack

![Grouped bars: stock vLLM vs AEON stack tok/s by prompt category at 1, 8 and 32 streams, with percent gain over stock](repo-assets/inkling2-r8/speed_vs_stock.png)

*Stock vLLM (defaults) beside the AEON stack at 1, 8 and 32 streams; labels show the gain over stock, including -1% for prose at 32 streams.*

Both columns were measured on the same 2x AMD Radeon AI PRO R9700 box (gfx1201, TP=2), with the same benchmark: five prompt categories, greedy decoding, 256 output tokens, prefix caching on.

- **Stock (naive upstream):** the public upstream image `vllm/vllm-openai-rocm:nightly` (digest `sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac`, vLLM 0.35.0rc1.dev928), default settings, no speculative decoding, no ROCm tuning flags, `--tensor-parallel-size 2 --gpu-memory-utilization 0.85 --max-model-len 131072`. Upstream vLLM already supports Inkling-2-Mini on gfx1201, so this is what you get out of the box. It served stock Inkling-2-Mini weights.
- **AEON stack (shipped):** the inkling2-r8 image, DFlash2 speculative decoding (k=7, with the embedding-norm fix), RCCL peer-to-peer transfers, 32 sequences, and an FP8 copy of the lm_head used only by the drafter. Greedy outputs are byte-identical to the unoptimized AEON serve on 30/30 benchmark prompts.
- **AEON stack (optional fast mode):** the shipped stack plus skinny GEMMs and TunableOp replay. Faster at some stream counts, but it changes numerics (greedy outputs matched on 6/30 prompts), so it is not the default.
- **Weights:** the AEON runs served an earlier abliterated Inkling checkpoint with the same architecture and weight format as stock Inkling-2-Mini.

#### 1 stream (tok/s per stream)

| | agent | code | prose | math | extraction | mean |
|---|---|---|---|---|---|---|
| Stock vLLM, defaults (naive) | 57.8 | 57.9 | 54.1 | 57.8 | 57.7 | 57.1 |
| AEON stack, shipped | **131.0** | **154.6** | **108.1** | **192.9** | **165.6** | **150.4** |
| Gain, shipped over stock | +127% | +167% | +100% | +234% | +187% | +164% |
| AEON stack, optional fast mode | 129.5 | 157.7 | 109.8 | 197.6 | 173.9 | 153.7 |
| Gain, fast mode over stock | +124% | +172% | +103% | +242% | +201% | +169% |

#### 8 streams (aggregate tok/s)

| | agent | code | prose | math | extraction | mean |
|---|---|---|---|---|---|---|
| Stock vLLM, defaults (naive) | 166.4 | 259.9 | 287.3 | 254.3 | 239.7 | 241.5 |
| AEON stack, shipped | **422.1** | **537.7** | **431.4** | **660.4** | **593.6** | **529.0** |
| Gain, shipped over stock | +154% | +107% | +50% | +160% | +148% | +119% |
| AEON stack, optional fast mode | 413.5 | 546.9 | 407.4 | 655.2 | 593.6 | 523.3 |
| Gain, fast mode over stock | +148% | +110% | +42% | +158% | +148% | +117% |

#### 32 streams (aggregate tok/s)

| | agent | code | prose | math | extraction | mean |
|---|---|---|---|---|---|---|
| Stock vLLM, defaults (naive) | 663.0 | 879.9 | 863.6 | 776.3 | 821.9 | 800.9 |
| AEON stack, shipped | **873.6** | **1163.7** | **857.3** | **1397.0** | **1272.5** | **1112.8** |
| Gain, shipped over stock | +32% | +32% | -1% | +80% | +55% | +39% |
| AEON stack, optional fast mode | 910.8 | 1195.7 | 853.9 | 1456.1 | 1263.8 | 1136.1 |
| Gain, fast mode over stock | +37% | +36% | -1% | +88% | +54% | +42% |

At 32 streams the gain is smaller, and prose is 1% slower than stock. The large gains are at 1 to 8 streams, where speculative decoding and the decode-path fixes matter most.

### Speed ladder

![Speed ladder from HF transformers at 3.4 tok/s to the shipped AEON stack at 150 tok/s, 1 stream, log scale](repo-assets/inkling2-r8/ladder.png)

*Single-stream speed ladder, log scale, from plain HF transformers to the shipped AEON stack, each rung labeled with its source type.*

Every rung is a measurement on the same two R9700 cards. Rungs 0-2 used different prompts and output lengths, so ratios involving them are indicative. tok/s; multi-category cells are agent / code / prose / math / extraction.

| # | setup | 1 stream tok/s | 4 streams | 8 streams aggregate |
|---|---|---|---|---|
| 0 | HF transformers, eager, stock weights split over both GPUs (Nov 21) | 3.438 (64 new tokens); 4.287 in a second run | - | 12.786 aggregate (8 x 256 new tokens); 32.23 (8 x 64) |
| 1 | First native ROCm vLLM engine (r6 M1), eager, ONE GPU | 18.8 | - | 140.7 |
| 2 | r6 M2 custom gfx1201 decode kernels + HIP graphs, ONE GPU, no spec | 79.2 | - | 373.1 |
| 3 | NAIVE upstream vLLM ROCm nightly (vllm 0.35.0rc1.dev928+g44d15cc43), stock weights, TP=2, default settings, no spec, util 0.85 | 57.8 / 57.9 / 54.1 / 57.8 / 57.7 | - | 166.4 / 259.9 / 287.3 / 254.3 / 239.7 |
| 4 | AEON r7 image, TP=2, no spec, earlier abliterated Inkling checkpoint | 64.2 / 64.3 / 64.2 / 64.1 / 64.0 | - | 252.3 / 281.7 / 303.2 / 236.5 / 276.2 |
| 5 | r7 TP=2, DSpark depth 3 BEFORE the GEMV fix | 49.2 / 51.6 / 38.2 / 57.4 / 56.9 | - | not measured |
| 6 | r7 TP=2, DSpark depth 4 (the serve as it stood before this build; SHM all-reduce, 8 seqs) | 103.8 / 114.5 / 80.5 / 125.8 / 126.7 | - | 329.3 / 410.0 / 334.0 / 448.9 / 459.4 |
| 7 | SHIPPED: r8 slim image, DFlash2 k7, P2P, 32 seqs, FP8 draft lm_head (MODE=ident) | 131.0 / 154.6 / 108.1 / 192.9 / 165.6 | - | 422.1 / 537.7 / 431.4 / 660.4 / 593.6 |
| 8 | OPT-IN max: shipped + skinny GEMMs + TunableOp (changes numerics, not byte-identical) | 129.5 / 157.7 / 109.8 / 197.6 / 173.9 | - | 413.5 / 546.9 / 407.4 / 655.2 / 593.6 |

The lowest measured single-stream rungs are 3.4 tok/s (transformers) and 18.8 tok/s (first eager engine). Speculative decoding before the expert GEMV fix ran at 38.2-57.4 tok/s, below stock without speculation, which is why that fix matters.

### Long-context decode

![Long-context decode tok/s, stock vs AEON stack: 56.7 vs 112.2 at 8k, 54.2 vs 104.5 at 32k, 51.3 vs 103.1 at 64k](repo-assets/inkling2-r8/long_context.png)

*Long-context decode speed, one stream: the AEON stack decodes at about twice the stock vLLM speed from 8k to 64k prompt tokens.*

| Prompt tokens | Stock vLLM, defaults | AEON stack, shipped | Ratio, shipped / stock | Optional fast mode | Ratio, fast mode / stock |
|---|---|---|---|---|---|
| 8k (7175 tokens) | 56.7 | **112.2** | 1.98x | 140.5 | 2.48x |
| 32k (28889 tokens) | 54.2 | **104.5** | 1.93x | 116.4 | 2.15x |
| 64k (57841 tokens) | 51.3 | **103.1** | 2.01x | 115.9 | 2.26x |

Decode tok/s, one stream, 256 generated tokens.

### Correctness, memory and stability

| | Stock vLLM, defaults | AEON stack, shipped | Optional fast mode |
|---|---|---|---|
| GSM8K-300 greedy, strict | 96.00% | 95.33% | 95.67% |
| GSM8K-300 greedy, flexible | 95.67% | 95.33% | 96.33% |
| GSM8K loop flags / errors | 0 / 0 | 1 / 0 | 1 / 0 |
| VRAM peak, gates run (percent of card) | 81.23% | 80.98% | 81.20% |
| HIP fault / traceback lines in serve log | 0 | 0 | 0 |
| 30-minute mixed-load soak | not run | 1812 s, 2261 requests, 0 errors, vision 90/90 | 1814 s, 2296 requests, 0 errors, vision 91/91 |
| Greedy identity vs the unoptimized AEON serve | n/a (stock weights, different build) | 30/30 | 6/30 |

GSM8K gate for the AEON stack: at least 94.17% strict. The AEON stack also passed the vision, tool-call and reasoning checks. The soak loop counter is a repetition heuristic over sampled responses and is not the GSM8K loop detector.

**Two stock-default traps:**

1. **One GPU does not start at 131072 context.** With the default TP=1, stock vLLM stopped at startup: 7.81 GiB of KV cache was needed for one 131072-token request and 6.34 GiB was available (estimated maximum length 82,624). Use TP=2 on 2x R9700, or lower `--max-model-len`.
2. **Reasoning leaks into the answer, and tool calls fail.** Without parser flags, stock vLLM returns the model's reasoning text inside `content`, and `tool_choice: "auto"` returns HTTP 400. Add `--enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling`.

### Data and reproduction

Raw results, the ladder file and the bench and serve scripts are in [`repo-assets/inkling2-r8/data/`](repo-assets/inkling2-r8/data/README.md). See that README for what each file holds and how to reproduce the runs.

### Recipe: shipped stack (default)

Hardware: 2x AMD Radeon AI PRO R9700 (gfx1201, 32 GB each), TP=2. The drafter is the public [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2). The patches (DFlash2 embedding-norm fix, FP8 draft lm_head, skinny GEMM routing) are baked into the r8 image, so nothing is bind-mounted.

**1. Get the image and the drafter.**

```bash
docker pull ghcr.io/aeon-7/aeon-vllm-ultimate-rocm:inkling2-r8   # tag inkling2-r8
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./drafters/Inkling-2-Mini-DFlash2
```

**2. Make the taps copy of the drafter.** vLLM shifts DFlash2 tap layers by +1 unless the drafter config names them explicitly. The taps copy uses the same weights and adds `"eagle_aux_hidden_state_layer_ids": [5, 23, 41, 48]`:

```bash
mkdir -p ./drafters/Inkling-2-Mini-DFlash2-taps
ln -sf ../Inkling-2-Mini-DFlash2/model.safetensors ./drafters/Inkling-2-Mini-DFlash2-taps/model.safetensors
python3 - <<'PY'
import json
c = json.load(open('./drafters/Inkling-2-Mini-DFlash2/config.json'))
c['eagle_aux_hidden_state_layer_ids'] = [5, 23, 41, 48]
json.dump(c, open('./drafters/Inkling-2-Mini-DFlash2-taps/config.json', 'w'), indent=2)
PY
```

**3. Start the server (shipped default).** Model directory: the Inkling-2-Mini checkpoint you want to serve.

```bash
docker run -d --name inkling-r8 --network host \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ipc=host --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=0,1 -e ROCR_VISIBLE_DEVICES=0,1 \
  -e VLLM_ROCM_USE_AITER=0 -e HSA_ENABLE_SDMA=0 -e GPU_MAX_HW_QUEUES=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e NCCL_P2P_DISABLE=0 -e HSA_ENABLE_IPC_MODE_LEGACY=0 \
  -e AEON_DFLASH2_EMBED_NORM=1 -e AEON_FP8_LM_HEAD=draft \
  -v /path/to/inkling-2-mini:/model:ro \
  -v ./triton-cache:/root/.cache/triton -v ./drafters:/drafters:ro \
  ghcr.io/aeon-7/aeon-vllm-ultimate-rocm:inkling2-r8 /model \
  --served-model-name inkling --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 2 --max-model-len 131072 --max-num-seqs 32 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --disable-custom-all-reduce --limit-mm-per-prompt '{"image":4}' \
  --override-generation-config '{"max_new_tokens": 8192, "repetition_penalty": 1.0}' \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
  --speculative-config '{"method":"dflash","model":"/drafters/Inkling-2-Mini-DFlash2-taps","num_speculative_tokens":7}'
```

This is the command behind the shipped rows above. The measured runs used `--port 18190` and `--max-logprobs 1000`; neither changes speed. They set `max_new_tokens` 8192 without `repetition_penalty`, which leaves it at the default 1.0; it is written out here so it stays 1.0.

| setting | value | why |
|---|---|---|
| `--speculative-config` | DFlash2, taps copy, k=7 | k=5 measured slower |
| `AEON_DFLASH2_EMBED_NORM` | 1 | gives the drafter Inkling's normalized embeddings; without it draft acceptance falls to about 1 token |
| `AEON_FP8_LM_HEAD` | draft | FP8 lm_head for the drafter's candidate logits only; target logits unchanged, greedy output unchanged |
| `NCCL_P2P_DISABLE` / `HSA_ENABLE_IPC_MODE_LEGACY` | 0 / 0 | RCCL peer-to-peer between the two cards |
| `--max-num-seqs` | 32 | stock default is lower |
| `--gpu-memory-utilization` | 0.85 | keeps a VRAM buffer |
| `--max-model-len` | 131072 | at least 64k context |
| `--enable-prefix-caching` | on | |
| `repetition_penalty` | 1.0 | |
| parsers | `--enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling` | keeps reasoning out of the answer and makes tool calls work |

### Optional fast mode (MODE=max, opt-in)

Add these to the command above:

```bash
  -e AEON_INKLING_SKINNY_MAX_ROWS=8 -e PYTORCH_TUNABLEOP_ENABLED=1 -e PYTORCH_TUNABLEOP_TUNING=0 \
  -e PYTORCH_TUNABLEOP_FILENAME=/opt/aeon/tunableop/r7_%d.csv \
```

It is faster at some stream counts: at 32 streams, mean over the five categories 1136.1 vs 1112.8 tok/s for the shipped default; at 1 stream 153.7 vs 150.4; at 8 streams 523.3 vs 529.0. **Caveat:** skinny GEMMs and TunableOp change numerics. Greedy outputs matched the shipped default on only 6/30 benchmark prompts (the differing outputs were coherent). GSM8K-300 strict was 95.67%. Use it only where small numeric differences are acceptable; the default stays the byte-identical shipped stack.

### ROCm do and don't

- **Don't** enable vLLM custom all-reduce on gfx1201. Keep `--disable-custom-all-reduce`; forcing custom all-reduce produced garbage output.
- **Don't** set `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_HIP_ALLOC_CONF` or `PYTORCH_ALLOC_CONF`, and never `expandable_segments`. The image entrypoint unsets them.
- **Do** keep `--gpu-memory-utilization` at or below 0.85.
- **Do** use TP=2 on 2x R9700 for long context.
- **Do** cap `max_tokens` on clients; Inkling can loop in long reasoning.
- **Do** keep the iGPU out of `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES`.

[![Tip AEON Forge on LotusMake](https://lotusmake.com/badges/coffee-light.v2.svg)](https://lotusmake.com/support?mode=gpu&from=%2Fc%2Faeon-forge#once) [![Subscribe to AEON Forge on LotusMake](https://lotusmake.com/badges/subscribe-light.v2.svg)](https://lotusmake.com/support?mode=tiers&billing=month&from=%2Fc%2Faeon-forge)

## What "early access" means

The two patches match the files in the ROCm serve kit. MXFP6 unpack-once has matching numerics against stock emulation (`torch.equal` on the dequant). It has not yet been the default in a published community run on Radeon: Todd's 2× R9700 numbers were on stock unpack-every-forward, about 1.7 tok/s single stream. The unpack was the slow part of that run (about 8.7 ms per layer versus about 0.2 ms for the BF16 GEMM). This image turns the unpack-once path on by default so that cost is paid at load. Treat speed after this image as unmeasured until someone posts a log.

If load fails with `dict object has no attribute endswith`, the tag is not this image. v0.28 through v0.30 cannot read this checkpoint's `algo_config`.

Support the work: Patreon wrongfully shut down our account without notice and never responded to our appeals, so we built something even better. You can now back this project on [LotusMake](https://lotusmake.com/c/aeon-forge) by buying us a Lotus Tea, funding GPU hours, backing a project you want to see done, or [subscribing](https://lotusmake.com/support?mode=tiers&from=%2Fc%2Faeon-forge) for early and full access to publications while supporting the work. You can also join LotusMake yourself, apply to become a creator, and get paid for the work you do in public.

[![Buy me a coffee on LotusMake](https://lotusmake.com/badges/coffee-light.v2.svg)](https://lotusmake.com/support) [![Subscribe on lotusmake.com](https://lotusmake.com/badges/subscribe-light.v2.svg)](https://lotusmake.com/support?mode=tiers)
