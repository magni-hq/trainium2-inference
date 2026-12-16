#!/usr/bin/env bash
# Qwen3-8B on one Trainium2 chip (8 NeuronCores), vLLM Neuron, decode context-length buckets.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-8B} PORT=${PORT:-8000} CORES=${CORES:-0-7}
export NEURON_LOGICAL_NC_CONFIG=1 NEURON_VISIBLE_DEVICES=$CORES NEURON_SKIP_EFA_AFFINITY=1
exec vllm serve "$MODEL" --served-model-name Qwen/Qwen3-8B --dtype bfloat16 --tensor-parallel-size 8 \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096 --enable-prefix-caching --kv-cache-dtype auto \
  --num-gpu-blocks-override 6029 --host 127.0.0.1 --port "$PORT" \
  --additional-config '{"logical_nc_config":1,"neuron_config":{"decode_context_length_buckets":[1024,2048,4096],"decode_only_weights":false}}'
