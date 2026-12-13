#!/bin/bash
# Is the TP2 startup failure mine (MAXM 44/64) or pre-existing? Same probe on three images.
set -u
mkdir -p /tmp/qe-corpus/empty
probe() {
  local img=$1 port=$2
  docker rm -f qe-tp2 >/dev/null 2>&1
  docker run -d --name qe-tp2 --gpus '"device=0,1"' --ipc host --ulimit memlock=-1 --security-opt label=disable \
    -p $port:8080 -v /home/aleksei/Projects/homelab/ai/models:/app/models:ro \
    -v /home/aleksei/Projects/homelab/ai/broker/var/qengine-cache:/root/.cache/qengine -v /tmp/qe-corpus/empty:/corpus \
    -e QE_MODEL=/app/models/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine-mtp1207-fix1212 \
    -e FLASH_PAR=tp -e FLASH_MAX_SEQS=4 -e FLASH_MTP_K=2 -e FLASH_KV_ARCHIVE_GB=10 \
    $img --max-ctx 840K --mtp-k 2 --metrics-host 0.0.0.0 >/dev/null
  local verdict=unknown
  for i in $(seq 1 24); do
    if ! docker ps --format '{{.Names}}' | grep -q qe-tp2; then verdict=DIED; break; fi
    c=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/v1/models)
    if [ "$c" = 200 ]; then verdict=UP; break; fi
    sleep 5
  done
  echo "=== $img -> $verdict"
  docker logs qe-tp2 2>&1 | grep -aE 'CUDA error|misaligned|fatal|up on|listening|v1/models' | head -3
  docker rm -f qe-tp2 >/dev/null 2>&1
  sleep 3
}
probe qengine:w64-fix 18091
probe qengine:w64-dfl2 18092
probe qengine:2.3.0-mig 18093
echo TP2_TRI_DONE
