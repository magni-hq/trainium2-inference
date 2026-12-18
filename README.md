# Faster LLM decode on AWS Trainium2

NKI attention kernels and a vLLM Neuron serving configuration for Trainium2, with the raw measurements behind every number here.

> **Status: work in progress.** Sections 1 and 2 come from one 24-hour run on a `trn2.48xlarge`, section 3 from a second run on 2026-12-18. On 2026-12-18 the Reproduce steps below were followed as written in a fresh environment on a Trainium2 machine: the kernels simulated and compiled, the on-chip benchmark ran, and the server answered its test request.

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

### 3. Buckets and a larger KV cache: 23% to 37% more output under heavy load

This adds a larger KV cache to section 2: the launcher (`serving/serve_combined.sh`) sets 8,039 KV blocks of 32 tokens instead of stock's 6,029 (257,248 instead of 192,928 tokens), which is 0.40 of the KV memory budget instead of about 0.30. The run also set `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.40`, but vLLM Neuron 0.32 logs it as an unknown environment variable; the block count comes from `--num-gpu-blocks-override`.

8 servers per configuration, one chip each, on the same host at the same time, conversational load at a fixed fraction of the rate stock can serve. Goodput counts output tokens from requests that met both targets: time to first token ≤ 10 s and time per output token ≤ 100 ms.

| Load | | Stock | Buckets + KV 0.40 |
|---|---|---|---|
| 0.4x | Output tokens/s | 3,961.5 | 3,962.9 |
| | Goodput tokens/s | 3,961.5 | 3,962.9 |
| | Time per output token, p50 | 27.0 ms | 18.0 ms |
| 0.6x | Output tokens/s | 4,923.2 | 6,035.7 (+22.6%) |
| | Goodput tokens/s | 111.5 | 6,035.5 |
| | Time to first token, p50 | 226.6 s | 0.17 s |
| | Requests served | 91.7% | 99.97% |
| 0.8x | Output tokens/s | 4,958.6 | 6,777.0 (+36.7%) |
| | Goodput tokens/s | 95.7 | 660.5 |
| | Time to first token, p50 | 471.8 s | 118.6 s |
| | Requests served | 63.4% | 96.1% |

Each row combines the 8 servers of a configuration: output and goodput tokens/s are summed, the p50 rows are the median of the 8 servers' p50s, and requests served is the lowest of the 8 servers.

At 0.8x both configurations queue requests; the combined configuration still serves more of them, but its median time per output token is 1.4% worse (36.2 vs 35.7 ms). One pass per load step (`results/serving-combined.csv`). The 1.0x step and full overload were not run in this pass.

Quality, 1,000 paired arithmetic prompts with greedy decoding: 67.5% correct vs 67.0% for stock (difference +0.5 points, ±0.64).

Two earlier single-setting runs on the same machine type point the same way:

- **Buckets alone under overload:** 22% more output tokens/s than stock at 1x (5,934.8 vs 4,875.9) and 18% more at 2x (5,640.7 vs 4,794.5), 8 servers each. Both were past capacity (at 1x about 3% of output met the targets), so this is raw output, not goodput. An earlier pass gave +21% and +16%.
- **KV 0.40 on top of buckets, conversational load:** p99 time to first token was 0.55x, 0.10x, 0.09x and 0.51x of buckets alone at 0.4x, 0.6x, 0.7x and 0.8x load. At 0.7x and above, its p50 time per output token was worse than buckets alone.

The combined servers were also started with `VLLM_SITE_SHM_BUSY_LOOP_S=0`, meant to load a host-side patch for vLLM's shared-memory busy loop. The patch was not installed on the machine and vLLM logged the variable as unknown, so it had no effect: the two configurations differ only in buckets and KV 0.40. Both ran vLLM Neuron's own shared-memory reader patch (0.2 ms spin), which it applies by default.

## Limits

- **The kernel gains do not reach serving yet.** In full-model serving (`results/serving-kernels.csv`, 4 runs each, conversational load), the FP8 attention kernel raised median time per output token from 28.05 ms (stock attention, FP8 KV cache) to 36.70 ms, +31%. On the short-prompt high-rate load it was +1.5% (302.6 to 307.1 ms). The stock FP8 KV cache itself was 2% slower than BF16 on the conversational load (28.05 vs 27.50 ms) and 2.2x slower under overload (302.6 vs 140.4 ms), while its p99 time to first token on the conversational load was lower (0.50 vs 6.35 s). Most requests had under 2048 tokens of context, outside the range where these kernels win.
- **Short-prompt overload.** On a short-prompt, high-rate load, stock and buckets were both saturated and performed the same. The overload gain in section 3 is on the conversational load.
- **The host CPU is shared.** 16 servers share one host's 192 vCPUs. During the section 3 runs the host was 80% to 87% busy, with a 1-minute load average of 203 to 237. This is a limit on all 16 chips at once and adds noise to every serving run.
- **Prompt text differs.** The trace gives token counts only. Our prompts were cut from NarrativeQA document text, which we do not redistribute; any plain-text corpus gives the same prompt and output lengths, since each conversational request gets unique text and generation ignores end-of-sequence. Only incidental prefix-cache hits can differ.
- **Trace license.** `traces/week_conversational_k1.jsonl` is derived from the Azure LLM inference trace 2023 (CC-BY-4.0, see `NOTICE`). We read the license from the repository's LICENSE file; we did not find separate terms for this file.

## Reproduce

Tested versions: Neuron SDK 2.34.0, vLLM 0.32.0, vLLM Neuron 0.32.0.1.3.0, NKI 0.8.0, neuronx-cc 2.29.16866.0.

```bash
git clone https://github.com/magni-hq/trainium2-inference
cd trainium2-inference
```

### Summarize the published data (any machine)

```bash
python3 scripts/summarize_microbench.py
```

### Simulate and compile the kernels (x86 Linux, no Trainium needed)

The stock baseline is the `nkilib` that ships in the vLLM Neuron environment of the Neuron Deep Learning AMI.

```bash
command -v uv || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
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

From the repository root, in the AMI's vLLM Neuron environment. This starts the baseline server, waits until it is ready, sends one request and stops it. `serving/serve_buckets.sh` starts the configuration with decode context-length buckets the same way.

```bash
cd ..
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
serving/serve_stock.sh > serve.log 2>&1 &
SERVER=$!
until curl -sf localhost:8000/health > /dev/null; do kill -0 $SERVER || { tail serve.log; exit 1; }; sleep 10; done
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3-8B", "prompt": "The capital of France is", "max_tokens": 16}'
kill $SERVER
```

The first start compiles the model and can take a long time. Start times with cached compiled files depend on how many servers start at once on the same host; they are not published as rows yet.

### Reproduce section 3 (16 chips)

Section 3 ran 8 stock servers on chips 0-7 and 8 combined servers on chips 8-15, on one `trn2.48xlarge` at the same time. Each server had its own replay client, all sending the same trace. Chip `k` is NeuronCores `8k` to `8k+7`.

The request trace is `traces/week_conversational_k1.jsonl` (19,366 requests, sha256 `b52e2afd981736a15d38c4789475d4934f1b9e299caf15583888ac1fe5caa37a`). `python3 scripts/make_trace.py` rebuilds it from the public Azure CSV and checks the sha256.

In the vLLM Neuron environment activated in Serve above:

```bash
ulimit -n 65536                      # 16 replay clients open many sockets
for k in $(seq 0 15); do
  script=serving/serve_stock.sh; [ $k -ge 8 ] && script=serving/serve_combined.sh
  CORES=$((8*k))-$((8*k+7)) PORT=$((8100+k)) $script > serve-$k.log 2>&1 &
done
for k in $(seq 0 15); do until curl -sf localhost:$((8100+k))/health > /dev/null; do sleep 10; done; done
```

Then, for each load step `S` in 0.4, 0.6 and 0.8 (one step at a time, 36 minutes each), start one replay client per server. `TOKENIZER` is a local Qwen3-8B directory and `CORPUS` any large plain-text file (see Limits). The replay needs `aiohttp` and `transformers`.

```bash
S=0.4
for k in $(seq 0 15); do
  python3 scripts/replay.py --trace traces/week_conversational_k1.jsonl --port $((8100+k)) \
    --model Qwen/Qwen3-8B --tokenizer "$TOKENIZER" --corpus "$CORPUS" --out out/$S/chip$k \
    --speedup $S --minutes 36 --window-id combo --seed 0 --slo-ttft-ms 10000 --slo-tpot-ms 100 &
done
wait
```

Each client writes `out/$S/chip$k/summary.json`. A configuration's output and goodput tokens/s are the sums of `out_tok_s` and `goodput_tok_s` over its 8 servers. `schedule_sha256` in each summary (also printed by `--dry-run`) should be:

| Load | Requests per server | schedule_sha256 |
|---|---|---|
| 0.4 | 4,251 | `1b5c432984c1fb5e65cc1dbc35008612a318ce14c9ac2a4d5e5ad15badec9993` |
| 0.6 | 6,532 | `f101f129c82118ac43e2fd92fa634baf7a5eae445ac89097cd111d6b360318f2` |
| 0.8 | 9,557 | `022dc6e1dbf84f92d316a062a9a9b9ae9d79d42ff1dd6aea1f87abcc929aea53` |

## Contents

| Path | What it is |
|---|---|
| `kernels/` | New kernels, their `*_stock` baselines, and the simulate, compile and benchmark tools |
| `overlay/` | Patches the kernels into vLLM Neuron at import time |
| `serving/` | Server launch scripts: `serve_stock.sh`, `serve_buckets.sh` (section 2), `serve_combined.sh` (section 3) |
| `scripts/replay.py` | Replays a request trace against a server and writes per-request rows and a summary |
| `scripts/make_trace.py` | Rebuilds the section 3 trace from the public Azure CSV |
| `traces/` | The section 3 request trace (timestamps and token counts only) |
| `results/microbench/` | All 1,581 on-chip kernel measurements, including kernels not yet published here |
| `results/serving.csv` | Every stock and bucketed serving run |
| `results/serving-combined.csv` | Section 3: stock against buckets + KV 0.40, per load step |
| `results/serving-kernels.csv` | Serving runs with the FP8 attention kernel and its stock FP8 and BF16 baselines |

## License

Apache 2.0. Some kernels adapt code from AWS's `nkilib`, which is also Apache 2.0. See `NOTICE`.
