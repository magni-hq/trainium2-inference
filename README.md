# Faster LLM decode on AWS Trainium2

NKI attention kernels and a vLLM Neuron serving configuration for Trainium2, with the raw measurements behind every number here.

> **Status: work in progress.** These results come from one 24-hour run on a `trn2.48xlarge`. The steps below have not yet been repeated from a clean machine.

## Results

### 1. Decode attention kernel with an FP8 KV cache: 1.17x to 2.40x

The stock kernel transposes the cached keys on the matrix engine, one token at a time. Ours loads them as BF16, which represents every FP8 E4M3 value exactly, and transposes them with the DMA engine.

Median latency on one NeuronCore, at Qwen3-8B shapes (hidden size 4096, 4 query heads per core):

| Batch | Context | Stock (µs) | Ours (µs) | Speedup |
|---|---|---|---|---|
| 1 | 4096 | 137.2 | 117.2 | 1.17x |
| 8 | 4096 | 379.4 | 219.8 | 1.73x |
| 16 | 4096 | 651.0 | 335.5 | 1.94x |
| 32 | 4096 | 1188.0 | 566.4 | 2.10x |
| 1 | 8192 | 184.6 | 142.9 | 1.29x |
| 8 | 8192 | 650.0 | 318.4 | 2.04x |
| 16 | 8192 | 1265.7 | 567.5 | 2.23x |
| 32 | 8192 | 2437.6 | 1013.8 | 2.40x |

At 1024 context the same variant is slower than stock for batches of 8 or more (0.83x to 0.91x). The same idea with a BF16 cache gives 1.17x to 1.33x at 4096 context and batch 8 or more, and is slower at most other shapes. `scripts/summarize_microbench.py` prints every shape, including the losses.

### 2. Serving Qwen3-8B: 46% lower median time per output token

Setting `decode_context_length_buckets` lets short requests decode against a short KV window instead of the full 8192 tokens. **This is a setting that already exists in vLLM Neuron, not new code.**

One chip, conversational load, 2,411 requests sent at a fixed rate over 20 minutes. Values are medians across runs, with the range in brackets:

| | Stock (30 runs) | With buckets (4 runs) |
|---|---|---|
| Time per output token, p50 | 31.1 ms [25.8-39.0] | 16.8 ms [15.5-19.5] |
| Time to first token, p99 | 9.0 s [7.3-123.9] | 1.9 s [1.4-3.4] |
| Output tokens/s | 519 | 520 |

Output tokens/s match because the request rate was fixed. Maximum throughput with buckets has not been measured.

## Limits

- **The kernel gains do not reach serving yet.** In full-model serving (`results/serving-kernels.csv`, 4 runs each, conversational load), the FP8 attention kernel raised median time per output token from 28.05 ms (stock attention, FP8 KV cache) to 36.70 ms, +31%. On the short-prompt high-rate load it was +1.5% (302.6 to 307.1 ms). The stock FP8 KV cache itself was 2% slower than BF16 on the conversational load (28.05 vs 27.50 ms) and 2.2x slower under overload (302.6 vs 140.4 ms), while its p99 time to first token on the conversational load was lower (0.50 vs 6.35 s). Most requests had under 2048 tokens of context, outside the range where these kernels win.
- **No gain under overload.** On a short-prompt, high-rate load, both configurations were saturated and performed the same.
- **Shared host.** Up to 16 servers shared one host CPU, which added noise to the serving runs.
- **The request trace is not included yet,** so the serving table can't be reproduced exactly from this repository.

## Reproduce

Tested versions: Neuron SDK 2.34.0, vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0, NKI 0.8.0, neuronx-cc 2.29.16866.0.

### Summarize the published data (any machine)

```bash
python3 scripts/summarize_microbench.py
```

### Simulate and compile the kernels (x86 Linux, no Trainium needed)

The stock baseline is the `nkilib` that ships in the vLLM Neuron environment of the Neuron Deep Learning AMI.

```bash
uv venv -p 3.12 venv
uv pip install --python venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://pip.repos.neuron.amazonaws.com \
  "nki==0.8.0+44686950052.g5b291982" "neuronx-cc==2.29.16866.0+afdc7c06" numpy ml_dtypes
scripts/link_nkilib.sh        # pass the path of the vLLM Neuron venv if it is not the AMI default
cd kernels
../venv/bin/python nki_run.py attn_block_tkg_fp8_s2s_stock
../venv/bin/python nki_run.py attn_block_tkg_fp8_s2s --only tj8.vsplit4
```

Each run checks the output against a NumPy reference, then compiles for Trainium2.

### Measure on a Trainium2 chip

```bash
../venv/bin/python make_bundle.py ../bundle --families attn_block_tkg_fp8_s2s
python3 nki_bench.py --bundle ../bundle --chips 0 --out ../out
```

Run `nki_bench.py` from an environment that has the Neuron runtime's Python bindings (`nrtpy`). The AMI's vLLM Neuron environment did not include them when we tested.

### Serve

```bash
serving/serve_stock.sh        # baseline
serving/serve_buckets.sh      # with decode context-length buckets
```

The first start compiles the model and can take a long time. Start times with cached compiled files depend on how many servers start at once on the same host; they are not published as rows yet.

## Contents

| Path | What it is |
|---|---|
| `kernels/` | New kernels, their `*_stock` baselines, and the simulate, compile and benchmark tools |
| `overlay/` | Patches the kernels into vLLM Neuron at import time |
| `serving/` | Server launch scripts |
| `results/microbench/` | All 1,581 on-chip kernel measurements, including kernels not yet published here |
| `results/serving.csv` | Every stock and bucketed serving run |
| `results/serving-kernels.csv` | Serving runs with the FP8 attention kernel and its stock FP8 and BF16 baselines |

## License

Apache 2.0. Some kernels adapt code from AWS's `nkilib`, which is also Apache 2.0. See `NOTICE`.
