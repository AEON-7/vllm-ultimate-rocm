# Speed ladder: Inkling-2-Mini on 2x Radeon AI PRO R9700 (gfx1201)

tok/s, greedy, 256 output tokens unless noted. vLLM rows 3-8 use the same bench.py prompt sets, reported as agent / code / prose / math / extraction. Rows 0-2 used different prompts and output lengths, so treat cross-row ratios involving them as indicative. Every number is copied from the source file named in the last column.

| # | setup | 1 stream tok/s | 4 streams | 8 streams aggregate | source |
|---|---|---|---|---|---|
| 0 | HF transformers, eager, stock weights split over both GPUs (Nov 21) | 3.438 (64 new tokens); 4.287 in a second run | - | 12.786 aggregate (8 x 256 new tokens); 32.23 (8 x 64) | history/bench_confirm_b8.log, history/throughput_bench.log |
| 1 | First native ROCm vLLM engine (r6 M1), eager, ONE GPU | 18.8 | - | 140.7 | history/M2_RESULTS.md |
| 2 | r6 M2 custom gfx1201 decode kernels + HIP graphs, ONE GPU, no spec | 79.2 | - | 373.1 | history/M2_RESULTS.md |
| 3 | NAIVE upstream vLLM ROCm nightly (vllm 0.35.0rc1.dev928+g44d15cc43), stock weights, TP=2, default settings, no spec, util 0.85 | 57.8 / 57.9 / 54.1 / 57.8 / 57.7 | - | 166.4 / 259.9 / 287.3 / 254.3 / 239.7 | results/naive_tp2.json (32 streams: 663.0 / 879.9 / 863.6 / 776.3 / 821.9) |
| 4 | Our r7 image, TP=2, no spec, abliterated weights | 64.2 / 64.3 / 64.2 / 64.1 / 64.0 | - | 252.3 / 281.7 / 303.2 / 236.5 / 276.2 | results/b0.json; earlier run history/if74_d0.json, if74_d0conc.json |
| 5 | r7 TP=2, DSpark depth 3 BEFORE the GEMV fix | 49.2 / 51.6 / 38.2 / 57.4 / 56.9 | - | not measured | history/if74_d3.json |
| 6 | r7 TP=2, DSpark depth 4 (the serve as it stood before this build; SHM all-reduce, 8 seqs) | 103.8 / 114.5 / 80.5 / 125.8 / 126.7 | - | 329.3 / 410.0 / 334.0 / 448.9 / 459.4 | results/b4.json |
| 7 | SHIPPED: r8 slim image, DFlash2 k7, P2P, 32 seqs, FP8 draft lm_head (MODE=ident) | 131.0 / 154.6 / 108.1 / 192.9 / 165.6 | - | 422.1 / 537.7 / 431.4 / 660.4 / 593.6 | results/ident2.json (32 streams: 873.6 / 1163.7 / 857.3 / 1397.0 / 1272.5) |
| 8 | OPT-IN max: shipped + skinny GEMMs + TunableOp (changes numerics, not byte-identical) | 129.5 / 157.7 / 109.8 / 197.6 / 173.9 | - | 413.5 / 546.9 / 407.4 / 655.2 / 593.6 | results/max.json (32 streams: 910.8 / 1195.7 / 853.9 / 1456.1 / 1263.8) |

Row 4 at 4 streams (r7 no-spec, before GEMV fix): 64.4 / 69.0 / 74.3 / 74.8 / 71.0 aggregate (history/if74_d0conc.json). r6 one-GPU 79.2 vs r7 one-GPU ~53 tok/s: the ~53 is not in any result file here, so it is not used.

## Gain over the naive upstream baseline (same bench, same prompts)

| comparison | 1 stream | 8 streams |
|---|---|---|
| shipped ident / naive | 2.27x / 2.67x / 2.00x / 3.34x / 2.87x | 2.54x / 2.07x / 1.50x / 2.60x / 2.48x |
| opt-in max / naive | 2.24x / 2.72x / 2.03x / 3.42x / 3.01x | 2.48x / 2.10x / 1.42x / 2.58x / 2.48x |

Caveat: the naive row serves the STOCK weights; rows 4-8 serve the earlier abliterated Inkling checkpoint. Same architecture and same quantized expert bytes, but not the same weights.

## Naive baseline: exact setup

Image: vllm/vllm-openai-rocm:nightly, digest sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac (pulled Dec 16), vLLM 0.35.0rc1.dev928+g44d15cc43, torch 2.14.0+rocm10.1.0. Upstream main already contains the Inkling 2 ROCm support (PR #70848), and this image registers Inkling2LoopForConditionalGeneration with the gfx1201 AMD path, so a naive user CAN run the model with upstream vLLM.

TP=1 (the default) did NOT start at max-model-len 131072: KV cache 7.81 GiB needed vs 6.34 GiB available, estimated maximum model length 82624 (logs/naive_tp1.serve.log). TP=2 is therefore required for the bench context length.

~~~bash
docker run -d --name naive-upstream --network host \
  --device /dev/kfd --device /dev/dri --group-add 44 --group-add 991 --ipc=host --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=0,1 -e HF_HUB_OFFLINE=1 \
  -v /path/to/Inkling-2-Mini:/model:ro \
  vllm/vllm-openai-rocm:nightly /model --served-model-name inkling --host 0.0.0.0 --port 18190 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.85 --max-model-len 131072
~~~
No speculative decoding, no NCCL/P2P env, no AEON env, default max-num-seqs, default prefix caching, default cudagraph settings. --served-model-name only names the endpoint for the bench client.

## Naive baseline: correctness

- GSM8K-300 greedy: 96.0 strict / 95.67 flex, 5 length-capped, 0 loops, 0 errors (results/naive_tp2.gsm.json).
- Output is coherent (samples in results/naive_tp2.json), but byte identity vs our r7 no-spec run b0 is 0/30 even ignoring the reasoning/content channel split (bench/cmp_naive.py): stock vs abliterated weights plus a different engine build. The naive server was started without --reasoning-parser inkling, so reasoning text arrives in the content field.
- Vision test without our serve flags: text PASS, image PASS, tool_call FAIL (HTTP 400: auto tool choice requires --enable-auto-tool-choice and --tool-call-parser), reasoning FAIL (reasoning_len=0, no reasoning parser) (logs/naive_tp2.vision.log).
- 0 HIP fault / traceback lines; VRAM peak 81.23% (logs/naive_gates.log). Long-context decode 8K/32K/64K: 56.7 / 54.2 / 51.3 tok/s (results/naive_tp2.lc.json).
