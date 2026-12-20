# Data for "Inkling-2-Mini on 2x Radeon AI PRO R9700: performance and recipe"

All runs: 2x AMD Radeon AI PRO R9700 (gfx1201, 32 GB), TP=2, greedy unless noted. The stock rows served stock Inkling-2-Mini on upstream `vllm/vllm-openai-rocm:nightly` (digest `sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac`) with default settings. The AEON rows served an earlier abliterated Inkling checkpoint with the same architecture and weight format.

Internal host paths and model directory names in the scripts and ladder were replaced with placeholders such as `/path/to/...` and `./bench-work`. Numbers and outputs are unchanged.

## results/

| file | contents |
|---|---|
| `naive_tp2.json` | Stock upstream vLLM, TP=2: tok/s for agent, code, prose, math, extraction at 1 stream (`single`, `net_tok_s`) and 8 and 32 streams (`conc`, `agg_tok_s`), plus generated texts. |
| `ident2.json` | AEON stack, shipped default (DFlash2 k=7, P2P, 32 sequences, FP8 draft lm_head): same layout, plus 16 streams. |
| `max.json` | AEON stack, optional fast mode (adds skinny GEMMs and TunableOp; changes numerics): same layout. |
| `*.gsm.json` | GSM8K-300 greedy results: `summary` has strict and flexible accuracy, loop flags, errors; `rows` has one entry per question. |
| `*.lc.json` | Long-context decode: prompt tokens, TTFT and decode tok/s at about 8k, 32k and 64k prompt tokens, 256 generated tokens. |
| `*.vram` | VRAM use samples, percent of card, during the gates run. The peak is the maximum. |
| `soak_ident.json`, `soak_max.json` | 30-minute mixed-load soak for the shipped and fast-mode stacks: requests, errors, vision checks, per-phase aggregate tok/s, VRAM peak. |

Timestamps in the result files are in CST (UTC-6).

## Other files

| file | contents |
|---|---|
| `LADDER.md` | Full speed ladder from HF transformers to the shipped stack, with the stock upstream baseline setup and caveats. |
| `bench/naive_serve.sh` | Starts the stock upstream vLLM server (TP=1 or TP=2). TP=1 did not start at max-model-len 131072, so the baseline used TP=2. |
| `bench/naive_gates.sh` | Runs the speed bench, GSM8K, long-context and vision checks against the stock server, then counts fault lines and reads the VRAM peak. |
| `bench/serve_bench_max.sh` | Starts an AEON bench server with the knobs used for each configuration. |
| `bench/serve_max.sh` | Selects the shipped default, optional fast mode, overlay or rollback configuration and calls `serve_bench_max.sh`. |
| `bench/mk_ladder.py` | Builds `LADDER.md` from run files. It reads earlier history files that are not included here. |
| `bench/cmp_naive.py` | Compares stock outputs with AEON outputs (exact match and similarity). It reads `b0.json`, which is not included here. |

## Reproduce

1. Put the model directories at the placeholder paths in the scripts, or edit the paths.
2. Stock baseline: `TP=2 TAG=naive_tp2 bash bench/naive_serve.sh`, then `TAG=naive_tp2 bash bench/naive_gates.sh`. The gates script calls `bench/bench.py`, `bench/gsm.py`, `bench/lc.py` and a vision check script from the benchmark harness, which are not included here.
3. AEON stack: `bash bench/serve_max.sh` (shipped default) or `MODE=max bash bench/serve_max.sh`, then run the same gates against port 18190.
4. Compare the resulting JSON files with the ones in `results/`.
