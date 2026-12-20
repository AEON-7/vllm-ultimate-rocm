#!/bin/bash
# serve_max.sh - Inkling-2-Mini (earlier abliterated Inkling checkpoint) max serve, port 18190, container aeon-max-best.
# MODE=ident     (default) SHIPPED stack: slim local image inkling2-r8-max-2026-12-15, DFlash2 k7, P2P, seqs 32, FP8 draft lm_head only. Byte-identical greedy output (30/30).
# MODE=max       opt-in: ident + skinny GEMMs (<=8 rows) + TunableOp replay. Faster at some stream counts, but changes numerics (identity 6/30 vs bestA).
# MODE=overlay   the max levers on the stock r7 image via read-only bind-mounted overlays (no rebuild needed).
# MODE=rollback  stock r7 serve as it stood before this build: DSpark depth 4, 8 seqs, SHM all-reduce, no overlays.
# util 0.85 (enforced <=0.85 by serve_bench_max.sh); expandable_segments never set; refuses if another-server is running.
set -euo pipefail
cd ./bench-work
MODE=${MODE:-ident}
R7=aeon-local/aeon-vllm-ultimate-rocm:inkling2-r7-pr70848-dev-2026-12-07
R8=aeon-local/aeon-vllm-ultimate-rocm:inkling2-r8-max-2026-12-15
V=/usr/local/lib/python3.14/dist-packages/vllm; O=./bench-work/overlay
DF2='{"method":"dflash","model":"/drafters/Inkling-2-Mini-DFlash2-taps","num_speculative_tokens":7}'
LEV="AEON_DFLASH2_EMBED_NORM=1 AEON_INKLING_SKINNY_MAX_ROWS=8 AEON_FP8_LM_HEAD=draft PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0"
export NAME=${NAME:-aeon-max-best} PORT=${PORT:-18190} UTIL=${UTIL:-0.85} TAG=${TAG:-serve_max_$MODE}
case "$MODE" in
  max)
    IMG=$R8 P2P=1 SEQS=32 SPEC="$DF2" ENVX="$LEV PYTORCH_TUNABLEOP_FILENAME=/opt/aeon/tunableop/r7_%d.csv" OVERLAY="" \
      bash bench/serve_bench_max.sh ;;
  overlay)
    IMG=$R7 P2P=1 SEQS=32 SPEC="$DF2" ENVX="$LEV PYTORCH_TUNABLEOP_FILENAME=/rocm-max/tunableop/r7_%d.csv" \
    OVERLAY="$O/dflash_utils.py:$V/v1/worker/gpu/spec_decode/dflash/utils.py $O/qwen3_dflash.py:$V/model_executor/models/qwen3_dflash.py $O/qwen3_dflash2.py:$V/model_executor/models/qwen3_dflash2.py $O/skinny.py:$V/models/inkling2/amd/ops/skinny.py $O/inkling_attention.py:$V/models/inkling2/amd/attention.py $O/fp8_head.py:$V/models/inkling2/amd/ops/fp8_head.py" \
      bash bench/serve_bench_max.sh ;;
  ident)
    IMG=$R8 P2P=1 SEQS=32 SPEC="$DF2" ENVX="AEON_DFLASH2_EMBED_NORM=1 AEON_FP8_LM_HEAD=draft" OVERLAY="" \
      bash bench/serve_bench_max.sh ;;
  rollback)
    IMG=$R7 P2P=0 SEQS=8 SPEC='{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"probabilistic"}' ENVX="" OVERLAY="" \
      bash bench/serve_bench_max.sh ;;
  *) echo "MODE must be max|ident|overlay|rollback" >&2; exit 2 ;;
esac
