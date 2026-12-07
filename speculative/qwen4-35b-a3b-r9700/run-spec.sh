#!/bin/bash
# Speculative decoding on/off for Qwen4-35B-A3B on two R9700s, with real prompts.
#
# The leaderboard profile (benchmarking/halo-arena-v1.yaml) repeats one sentence and
# decodes greedily, so a draft model guesses nearly every token and speculative
# decoding looks much faster than on real text. This harness (spec_bench.py) sends
# four real tasks (code, prose, explanation, SQL) instead; see its docstring.
#
#   MODELS_DIR=$HOME/models GPUS=0,1 ./run-spec.sh
#
# Writes results/<case>.json and results/<case>.server.log next to this script.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
M=${MODELS_DIR:?set MODELS_DIR}
GPUS=${GPUS:-0,1}
DK=${DOCKER:-docker}
RAD=ghcr.io/radeon-arena/radiance:2.6.0@sha256:b613c28243102b0f748582cd52a9bdac086789f50e0d5ff370016fd152a39c4e
LLAMA=ghcr.io/radeon-arena/halo-llamacpp@sha256:bb98c00c8e1cdbf2a9b6d563d2964e5bcbf2852762610e3ea64b6643cdb56ab2
cd "$HERE" && mkdir -p results

get() {  # repo path dest
  mkdir -p "$(dirname "$3")"
  [ -s "$3" ] && return 0
  curl -fL --retry 5 -C - -o "$3.part" "https://huggingface.co/$1/resolve/main/$2" && mv "$3.part" "$3"
}
get StillDeadcode/qwen4-35b-a3b-iq8r-rtn qwen4-35b-a3b-iq8r-df2.rad $M/Qwen4-35B-A3B-Radiance/qwen4-35b-a3b-iq8r-df2.rad
for f in UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf; do
  get unsloth/Qwen4-35B-A3B-GGUF $f $M/Qwen4-35B-A3B-GGUF/$f
done
( cd "$M" && sha256sum -c "$HERE/models.sha256" ) || { echo "model checksum mismatch"; exit 1; }
$DK pull -q $RAD; $DK pull -q $LLAMA
gid=$(stat -c %g /dev/dri/renderD128)
# numeric ids: the Radiance image (busybox) has no "video" entry in /etc/group
vid=$(getent group video | cut -d: -f3)

run_case() {  # tag image shell cmd
  local tag=$1 img=$2 sh=$3 cmd=$4
  [ -f results/$tag.json ] && { echo "[$tag] done"; return; }
  $DK rm -f specsrv >/dev/null 2>&1
  # Only ROCR_VISIBLE_DEVICES: also setting HIP_VISIBLE_DEVICES renumbers twice and can hide every GPU.
  $DK run -d --name specsrv --device /dev/kfd --device /dev/dri --group-add $vid --group-add $gid \
    --ipc=host --init --ulimit memlock=-1:-1 --security-opt seccomp=unconfined -p 127.0.0.1:8031:8000 \
    -e ROCR_VISIBLE_DEVICES=$GPUS -v $M:/models:ro --entrypoint $sh $img -c "$cmd" >/dev/null
  for i in $(seq 360); do curl -sf 127.0.0.1:8031/v1/models >/dev/null && break; $DK ps -q -f name=specsrv | grep -q . || break; sleep 10; done
  # llama.cpp silently falls back to the CPU when it sees no GPU: refuse those runs
  if $DK logs specsrv 2>&1 | grep -qE "no usable GPU|no ROCm-capable device|no device is visible"; then
    echo "[$tag] no GPU visible, abort"; $DK logs specsrv > results/$tag.server.log 2>&1; $DK rm -f specsrv >/dev/null 2>&1; return
  fi
  if curl -sf 127.0.0.1:8031/v1/models >/dev/null; then
    python3 spec_bench.py --url http://127.0.0.1:8031 --tag $tag --out results/$tag.json || echo "[$tag] bench failed"
  else echo "[$tag] server failed"; fi
  $DK logs specsrv > results/$tag.server.log 2>&1
  $DK rm -f specsrv >/dev/null 2>&1
}

RY='mkdir -p /tmp && echo "{server: {host: \"0.0.0.0\", port: 8000}, models: {qwen4: {model: /models/Qwen4-35B-A3B-Radiance/qwen4-35b-a3b-iq8r-df2.rad, tp: 2, max-num-seqs: 32, max-model-len: 32768, kv-cache-dtype: i8, num-speculative-tokens: SPEC}}}" > /tmp/radiance.yaml && exec radiance --config /tmp/radiance.yaml'
run_case qwen4-35b-a3b-iq8r-radiance-2gpu.spec-off $RAD /bin/sh "${RY/SPEC/0}"
run_case qwen4-35b-a3b-iq8r-radiance-2gpu.spec-on  $RAD /bin/sh "${RY/SPEC/auto}"
LB='llama-server -m /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -ngl 999 -fa on --host 0.0.0.0 --port 8000 -c 32768 -np 32 --cache-ram 0'
run_case qwen4-35b-a3b-ud-q4-k-m-llamacpp-2gpu.spec-off $LLAMA /bin/bash "export LD_LIBRARY_PATH=/app:/opt/rocm/lib; exec $LB"
run_case qwen4-35b-a3b-ud-q4-k-m-llamacpp-2gpu.spec-on  $LLAMA /bin/bash "export LD_LIBRARY_PATH=/app:/opt/rocm/lib; exec $LB -md /models/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp"
echo ALL_DONE
