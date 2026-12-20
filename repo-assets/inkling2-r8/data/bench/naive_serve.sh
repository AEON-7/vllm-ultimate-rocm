#!/bin/bash
# naive upstream vLLM ROCm serve of stock Inkling-2-Mini. TP env: TP=1 (default) or 2. Port 18190.
set -uo pipefail
TP=${TP:-1}; TAG=${TAG:-naive_tp$TP}; PORT=18190
docker ps --format '{{.Names}}' | grep -qx another-server && { echo "REFUSING: another-server running"; exit 3; }
if ss -ltnH "sport = :$PORT" | grep -q .; then echo "REFUSING: port busy"; exit 4; fi
docker rm -f naive-upstream >/dev/null 2>&1 || true
VIS=$([ "$TP" = 1 ] && echo 0 || echo 0,1)
docker run -d --name naive-upstream --network host \
  --device /dev/kfd --device /dev/dri --group-add 44 --group-add 991 --ipc=host --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=$VIS -e HF_HUB_OFFLINE=1 \
  -v /path/to/Inkling-2-Mini:/model:ro \
  vllm/vllm-openai-rocm:nightly /model --served-model-name inkling --host 0.0.0.0 --port $PORT \
  --tensor-parallel-size $TP --gpu-memory-utilization 0.85 --max-model-len 131072
t0=$(date +%s)
for i in $(seq 1 240); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ] && { echo "READY $TAG $(( $(date +%s)-t0 ))s"; exit 0; }
  docker ps --format '{{.Names}}' | grep -q '^naive-upstream$' || break
  sleep 5; done
echo "FAILED $TAG"; docker logs --tail 60 naive-upstream 2>&1 | cut -c1-300; exit 1
