#!/bin/bash
# bench the naive upstream server already on :18190 (does not start/stop it)
cd ./bench-work; TAG=${TAG:-naive_tp2}
bash bench/vmon.sh $TAG & VM=$!
TAG=$TAG MODE=both NS=8,32 timeout 5400 python3 bench/bench.py || echo "BENCH FAIL $TAG"
TAG=$TAG timeout 5400 python3 bench/gsm.py || echo "GSM FAIL $TAG"
TAG=$TAG timeout 1800 python3 bench/lc.py || echo "LC FAIL $TAG"
BASE=http://127.0.0.1:18190 timeout 600 python3 bench/vision_check.py > logs/$TAG.vision.log 2>&1; echo "VISION rc=$?"; grep -E "PASS|FAIL|SUMMARY" logs/$TAG.vision.log
docker logs naive-upstream > logs/$TAG.serve.log 2>&1
echo "FAULTLINES $TAG $(grep -cE "HIP error|hipErrorIllegal|Memory access fault|Traceback|core dumped" logs/$TAG.serve.log)"
kill $VM 2>/dev/null; sleep 2; echo "VRAMPEAK $TAG $(sort -n results/$TAG.vram 2>/dev/null | tail -1)"
echo GATESDONE
