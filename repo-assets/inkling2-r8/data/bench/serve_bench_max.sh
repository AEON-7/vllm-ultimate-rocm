#!/bin/bash
# serve_bench_max.sh: bench serve for the rocm-max build (2026-12-15). earlier abliterated Inkling checkpoint, vision on, port 18190.
# Knobs: TAG SPEC(json|"" for none) PF=1 UTIL=0.85(<=0.85 enforced) SEQS=8 P2P=0 CUSTOM_AR=0 ENVX="K=V ..." OVERLAY="host:ctr ..." ARGX="..." IMG MD
# Never sets PYTORCH_*_ALLOC_CONF (expandable_segments stays OFF).
set -euo pipefail
IMG=${IMG:-aeon-local/aeon-vllm-ultimate-rocm:inkling2-r7-pr70848-dev-2026-12-07}
MD=${MD:-/path/to/earlier-abliterated-inkling-checkpoint}
PF=${PF:-1}; UTIL=${UTIL:-0.85}; TAG=${TAG:-x}; SEQS=${SEQS:-8}; P2P=${P2P:-0}; CUSTOM_AR=${CUSTOM_AR:-0}
NAME=${NAME:-aeon-max-bench}; PORT=${PORT:-18190}; MAXLEN=${MAXLEN:-131072}
awk -v u="$UTIL" 'BEGIN{exit !(u<=0.85)}' || { echo "UTIL must be <=0.85" >&2; exit 2; }
case "${ENVX:-}" in *expandable*|*ALLOC_CONF*) echo "refusing allocator env" >&2; exit 2;; esac
docker ps --format '{{.Names}}' | grep -qx another-server && { echo "REFUSING: another-server is running" >&2; exit 3; }
# refuse if the port is already served by something else (e.g. aeon-max-best): otherwise the health check passes instantly and the bench measures the wrong server
BUSY=$(ss -ltnH "sport = :$PORT" 2>/dev/null | head -1)
if [ -n "$BUSY" ] || curl -s -o /dev/null -m 3 http://127.0.0.1:$PORT/health; then echo "REFUSING: port $PORT already in use (running: $(docker ps --format '{{.Names}}' | tr '\n' ' ')). Stop that server first." >&2; exit 4; fi
PX=(--enable-prefix-caching); [ "$PF" = 1 ] || PX=(--no-enable-prefix-caching)
SP=(); [ -n "${SPEC:-}" ] && SP=(--speculative-config "$SPEC")
NET=(-e NCCL_P2P_DISABLE=1); [ "$P2P" = 1 ] && NET=(-e NCCL_P2P_DISABLE=0 -e HSA_ENABLE_IPC_MODE_LEGACY=0)
CAR=(--disable-custom-all-reduce); [ "$CUSTOM_AR" = 1 ] && CAR=()
EV=(); for kv in ${ENVX:-}; do EV+=(-e "$kv"); done
OV=(); for m in ${OVERLAY:-}; do OV+=(-v "$m:ro"); done
XA=(); for a in ${ARGX:-}; do XA+=("$a"); done
docker rm -f $NAME >/dev/null 2>&1 || true
docker run -d --name $NAME --label org.aeon.engine=rocm-max --network host \
  --device /dev/kfd --device /dev/dri --group-add 44 --group-add 991 \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ipc=host --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=0,1 -e ROCR_VISIBLE_DEVICES=0,1 -e VLLM_ROCM_USE_AITER=0 -e HSA_ENABLE_SDMA=0 \
  -e GPU_MAX_HW_QUEUES=1 -e VLLM_NO_USAGE_STATS=1 -e HF_HUB_OFFLINE=1 "${NET[@]}" "${EV[@]}" "${OV[@]}" \
  -v "$MD":/model:ro -v ./triton-cache:/root/.cache/triton -v ./drafters:/drafters:ro -v ./bench-work:/rocm-max \
  "$IMG" /model --served-model-name inkling --host 0.0.0.0 --port $PORT \
  --tensor-parallel-size 2 --max-model-len $MAXLEN --max-num-seqs $SEQS --gpu-memory-utilization $UTIL \
  --max-logprobs 1000 "${PX[@]}" "${CAR[@]}" --limit-mm-per-prompt '{"image":4}' \
  --override-generation-config '{"max_new_tokens": 8192}' \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling "${XA[@]}" "${SP[@]}" >/dev/null
t0=$(date +%s)
for i in $(seq 1 240); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && { echo "READY $TAG $(( $(date +%s)-t0 ))s"; amd-smi metric --mem-usage 2>/dev/null | grep -E "USED_VRAM|TOTAL_VRAM" | head -4; exit 0; }
  docker ps --format '{{.Names}}' | grep -q "^$NAME\$" || break
  sleep 5; done
echo "FAILED $TAG"; docker logs --tail 80 $NAME 2>&1 | cut -c1-300; exit 1
