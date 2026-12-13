#!/bin/bash
# Why does FLASH_PAR=tp not start? Full log of one attempt (no requests).
set -u
LOGDIR=/tmp/qe-tp2; rm -rf $LOGDIR; mkdir -p $LOGDIR
docker rm -f qe-tp2 >/dev/null 2>&1
docker run -d --name qe-tp2 --gpus '"device=0,1"' --ipc host --ulimit memlock=-1 --security-opt label=disable \
  -p 18090:8080 -v /home/aleksei/Projects/homelab/ai/models:/app/models:ro \
  -v /home/aleksei/Projects/homelab/ai/broker/var/qengine-cache:/root/.cache/qengine \
  -v /tmp/qe-corpus/empty:/corpus \
  -e QE_MODEL=/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212 \
  -e FLASH_PAR=tp -e FLASH_MAX_SEQS=4 -e FLASH_MTP_K=2 -e FLASH_KV_ARCHIVE_GB=10 \
  qengine:w64-dfl2 --max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0 >/dev/null
for i in $(seq 1 30); do
  if ! docker ps --format '{{.Names}}' | grep -q qe-tp2; then break; fi
  c=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/v1/models)
  [ "$c" = 200 ] && break
  sleep 5
done
echo '--- last 40 log lines:'
docker logs qe-tp2 2>&1 | tail -40
docker rm -f qe-tp2 >/dev/null 2>&1
echo TP2_PROBE_DONE
