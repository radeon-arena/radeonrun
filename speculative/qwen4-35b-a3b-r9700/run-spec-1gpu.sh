#!/bin/bash
# Speculative decoding on/off for Qwen4-35B-A3B IQ4R-V4 on ONE R9700, with real prompts
# (same client as run-spec.sh). The IQR-V4 model card serves a single 32 GB card with tp 1,
# the n-gram table streamed from disk and num-speculative-tokens 3; the engine default
# (auto) is run as well.
#
#   MODELS_DIR=$HOME/models GPUS=0 ./run-spec-1gpu.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
M=${MODELS_DIR:?set MODELS_DIR}
GPUS=${GPUS:-0}
DK=${DOCKER:-docker}
RAD=docker.io/stilldeadcode/radiance:2.6.0@sha256:b613c28243102b0f748582cd52a9bdac086789f50e0d5ff370016fd152a39c4e
F=Qwen4-35B-A3B-Radiance-IQR-V4/qwen4-35b-a3b-iq4r-v4-df2.rad
cd "$HERE" && mkdir -p results
if [ ! -s "$M/$F" ]; then
  mkdir -p "$(dirname "$M/$F")"
  curl -fL --retry 5 -C - -o "$M/$F.part" \
    "https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4/resolve/d9d4be884da6da7b7b80cdc77fd3de6c38202bee/qwen4-35b-a3b-iq4r-v4-df2.rad" \
    && mv "$M/$F.part" "$M/$F"
fi
( cd "$M" && grep -F "$F" "$HERE/models.sha256" | sha256sum -c - ) || { echo "model checksum mismatch"; exit 1; }
$DK pull -q $RAD
gid=$(stat -c %g /dev/dri/renderD128)
vid=$(getent group video | cut -d: -f3)

run_case() {  # tag spec
  local tag=$1 spec=$2
  [ -f results/$tag.json ] && { echo "[$tag] done"; return; }
  $DK rm -f specsrv1 >/dev/null 2>&1
  local cmd="mkdir -p /tmp && echo \"{server: {host: \\\"0.0.0.0\\\", port: 8000}, models: {qwen4: {model: /models/$F, tp: 1, max-num-seqs: 32, max-model-len: 32768, kv-cache-dtype: i8, ngram-placement: disk, num-speculative-tokens: $spec}}}\" > /tmp/radiance.yaml && exec radiance --config /tmp/radiance.yaml"
  $DK run -d --name specsrv1 --device /dev/kfd --device /dev/dri --group-add $vid --group-add $gid \
    --ipc=host --init --ulimit memlock=-1:-1 --security-opt seccomp=unconfined -p 127.0.0.1:8032:8000 \
    -e ROCR_VISIBLE_DEVICES=$GPUS -v $M:/models:ro --entrypoint /bin/sh $RAD -c "$cmd" >/dev/null
  for i in $(seq 360); do curl -sf 127.0.0.1:8032/v1/models >/dev/null && break; $DK ps -q -f name=specsrv1 | grep -q . || break; sleep 10; done
  if curl -sf 127.0.0.1:8032/v1/models >/dev/null; then
    python3 spec_bench.py --url http://127.0.0.1:8032 --tag $tag --out results/$tag.json || echo "[$tag] bench failed"
  else echo "[$tag] server failed"; fi
  $DK logs specsrv1 > results/$tag.server.log 2>&1
  $DK rm -f specsrv1 >/dev/null 2>&1
}

run_case qwen4-35b-a3b-iq4r-v4-radiance-1gpu.spec-off 0
run_case qwen4-35b-a3b-iq4r-v4-radiance-1gpu.spec-3 3
run_case qwen4-35b-a3b-iq4r-v4-radiance-1gpu.spec-auto auto
echo ALL_DONE
