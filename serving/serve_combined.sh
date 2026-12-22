#!/usr/bin/env bash
# Qwen3-8B on one Trainium2 chip (8 NeuronCores), vLLM Neuron: decode context-length buckets + a larger KV cache.
# This is the "Buckets + KV 0.40" configuration of README section 3 (argv as logged by vLLM in that run).
# 8,039 KV blocks = 0.40 of the KV budget instead of stock's ~0.30 (6,029 blocks). The block count is set
# explicitly here; vLLM Neuron 0.32 logs VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION as an unknown env var.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-8B} PORT=${PORT:-8000} CORES=${CORES:-0-7}
export NEURON_LOGICAL_NC_CONFIG=1 NEURON_VISIBLE_DEVICES=$CORES NEURON_SKIP_EFA_AFFINITY=1
exec vllm serve "$MODEL" --served-model-name Qwen/Qwen3-8B --dtype bfloat16 --tensor-parallel-size 8 \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 4096 --enable-prefix-caching \
  --num-gpu-blocks-override 8039 --host 127.0.0.1 --port "$PORT" \
  --additional-config '{"logical_nc_config":1,"neuron_config":{"decode_context_length_buckets":[1024,2048,4096]}}'
