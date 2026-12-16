#!/usr/bin/env bash
# Link the stock nkilib that ships inside the vLLM Neuron venv to ref/nkilib. The *_stock kernels import it as the baseline.
# Usage: scripts/link_nkilib.sh [VENV]
set -euo pipefail
VENV=${1:-/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC=$(find "$VENV" -type d -name nkilib -path '*site-packages*' 2>/dev/null | head -1)
[ -n "$SRC" ] || { echo "nkilib not found under $VENV" >&2; exit 1; }
mkdir -p "$ROOT/ref"; ln -sfn "$SRC" "$ROOT/ref/nkilib"; echo "ref/nkilib -> $SRC"
