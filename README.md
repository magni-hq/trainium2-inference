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

Quality, 1,000 paired arithmetic prompts with greedy decoding: 67.5% correct vs 67.0% for stock: +0.5 points, standard error 0.64. Its interval (tuned minus stock, -0.55 to +1.55, the same 1.645-standard-error width our tool uses in section 4) includes 0, so this pass shows no quality change either way.

Two earlier single-setting runs on the same machine type point the same way:

- **Buckets alone under overload:** 22% more output tokens/s than stock at 1x (5,934.8 vs 4,875.9) and 18% more at 2x (5,640.7 vs 4,794.5), 8 servers each. Both were past capacity (at 1x about 3% of output met the targets), so this is raw output, not goodput. An earlier pass gave +21% and +16%.
- **KV 0.40 on top of buckets, conversational load:** p99 time to first token was 0.55x, 0.10x, 0.09x and 0.51x of buckets alone at 0.4x, 0.6x, 0.7x and 0.8x load. At 0.7x and above, its p50 time per output token was worse than buckets alone.

The combined servers were also started with `VLLM_SITE_SHM_BUSY_LOOP_S=0`, meant to load a host-side patch for vLLM's shared-memory busy loop. The patch was not installed on the machine and vLLM logged the variable as unknown, so it had no effect: the two configurations differ only in buckets and KV 0.40. Both ran vLLM Neuron's own shared-memory reader patch (0.2 ms spin), which it applies by default.

### 4. Our tests vs stock vLLM Neuron, and published Trainium2 serving techniques

Qwen3-8B on one trn2.48xlarge, arms measured together in one session. "Tuned" below means decode-context buckets alone (6,029 KV blocks, the same as stock), not the section 3 configuration (buckets + KV 0.40, 8,039 blocks). The headline compares it with stock vLLM Neuron 0.32. In the technique rows the control is the tuned configuration, so each row changes one thing.

Headline (conversational load, 0.6x): tuned goodput 2,640 tokens/s vs 89 for stock, which is past its saturation point (time to first token p50 141 s vs 3.1 s). At 0.4x both serve about 2,013 tokens/s, and tuned time per output token p50 is 16.6 ms vs 26.1 ms. Quality, 1,000 paired arithmetic prompts with greedy decoding: tuned 67.7% correct vs 67.0% for stock. Our tool prints this as a drop of -0.70 ±0.64, where drop = stock minus tuned and 0.64 is one standard error, so tuned is 0.7 points higher. The tool's interval for the drop is -1.75 to +0.35. It includes 0, so a small loss of up to 0.35 points is not ruled out. The quality check passes because even that bound is under its 1.0-point limit.

The two quality numbers in this README measure different configurations, and both are stated the same way here: section 3 (buckets + KV 0.40) is +0.5 points vs stock, standard error 0.64. This section (buckets alone) is +0.7 points vs stock (printed as a drop of -0.70), standard error 0.64. Both measured values are higher than stock, and both intervals include 0, so neither run rules out a small loss (up to about 0.55 points in section 3 and 0.35 points here).

Qwen3-32B (TP8 x LNC2, 4 servers per configuration, same load): at 0.3x tuned goodput per server 371.5 vs stock 358.6-360.4 (every tuned server above every stock server, +3.1%), TPOT p50 38.1 vs 52.4 ms. At 0.4x both are past their knee: 75.5 vs 11.1 goodput per server.

Techniques from a published Trainium2 serving report, each tried on our tests:

| Technique | Result | Verdict |
|---|---|---|
| Scheduling, max batched tokens 1024 | +2.6% out tok/s per chip at the saturating 1x rung (761.9 vs 742.7; all 4 chips above all control chips) | REPRODUCED |
| TP4 x LNC2 vs TP8 x LNC1 | -1.2% (733.6 vs 742.7), inside control range | NOT REPRODUCED |
| 32k context (long-ctx trace, requests <= 8k) | 0.25x: TPOT p50 15.4 vs 35.4 ms, goodput/server 126.9 vs 125.1; 0.5x: TTFT p50 122.3 vs 1.25 s, goodput/server 33.4 vs 258.9 (knee moves from 1x to 0.5x) | NOT REPRODUCED, confounded: with the same 6,029 KV blocks, vLLM Neuron admits at most 5 requests at a time at 32k context vs 23 at 8k, so this row shows that admission cap, not context length itself |
| DFlash speculative decode (k15) | With buckets, median time per output token 4.8 / 7.2 / 14.0 ms at 0.2x / 0.4x / 0.6x load vs 10.2 / 12.9 / 22.4 for buckets alone and 12.6 / 21.1 / 34.4 for stock. Slower than buckets alone at 16 users (see below) | REPRODUCED on this load, not at 16 users |
| EAGLE-3 speculative decode (k4) | With buckets, 10.3 / 10.8 / 20.4 ms at the same loads: level with buckets alone at 0.2x, 16% lower at 0.4x and 9% lower at 0.6x | SMALL GAIN |

Limits of this section: one load shape for the rows other than speculative decoding; requests over 8k tokens were not tested for 32k context; the host-CPU busy-loop patch was not tested.

#### Speculative decoding with context buckets

Measured 2026-12-20 on real text, in one session on one machine. Output tokens/s for chat questions, 12 chips busy at once, 3 rounds:

| Users | Stock | Buckets | EAGLE-3 k2 + buckets | EAGLE-3 k4 + buckets | DFlash + buckets |
|---|---|---|---|---|---|
| 1 | 103 | 108 | 68 | 74 | **226** |
| 4 | 326 | 378 | 257 | 270 | **462** |
| 16 | 769 | 1,168 | **1,300** | 1,153 | 1,053 |

- **DFlash gives the fastest responses at low load.** On summaries of 900-token and 3,000-token passages its gain shrinks: at 4 users it was 6% and 5% slower than buckets alone, and at 16 users 29% and 21% slower.
- **DFlash has a worse tail under load.** Its p99 time per output token was 34.1 vs 30.7 ms for buckets alone at 0.4x load, and 49.5 vs 44.2 ms at 0.6x.
- **EAGLE-3 with 2 draft tokens gives the most throughput at 16 users:** 11% over buckets alone on chat, 7% and 5% on the two summary lengths.
- **EAGLE-3 needs spare host CPU at low user counts.** Without buckets and with 1 user, k4 was 4% to 8% faster than stock when its chip was the only one working, and 20% slower when all 12 chips were. Stock and buckets changed by 2% or less.
- **Quality**, 400 paired arithmetic prompts: stock 66.5% correct, DFlash + buckets 67.75% (passes our 1-point check), EAGLE-3 + buckets 66.5% for k2 and k4 (same score, too few prompts to pass or fail).

Limits: each draft configuration with buckets ran on one chip, stock and buckets on two. DFlash ran with at most 16 sequences, the others with 32. The load test is 7 minutes per step. Data: `results/speculative-buckets.csv`, `results/speculative-trace.csv`, and an earlier short run in `results/speculative.csv`.

**Correction, 2026-12-20.** Earlier versions of this table reported acceptance lengths of 1.02 (EAGLE-3) and 1.21 (DFlash) and blamed the engine. The cause was our test: the replay client read a packed token file as if it were plain text, so the prompts were unreadable characters that no draft model can predict. On real chat text the acceptance lengths are about 1.8 and 2.9.

## Limits

- **The kernel gains do not reach serving yet.** In full-model serving (`results/serving-kernels.csv`, 4 runs each, conversational load), the FP8 attention kernel raised median time per output token from 28.05 ms (stock attention, FP8 KV cache) to 36.70 ms, +31%. On the short-prompt high-rate load it was +1.5% (302.6 to 307.1 ms). The stock FP8 KV cache itself was 2% slower than BF16 on the conversational load (28.05 vs 27.50 ms) and 2.2x slower under overload (302.6 vs 140.4 ms), while its p99 time to first token on the conversational load was lower (0.50 vs 6.35 s). Most requests had under 2048 tokens of context, outside the range where these kernels win.
- **Short-prompt overload.** On a short-prompt, high-rate load, stock and buckets were both saturated and performed the same. The overload gain in section 3 is on the conversational load.
- **The host CPU is shared.** 16 servers share one host's 192 vCPUs. During the section 3 runs the host was 80% to 87% busy, with a 1-minute load average of 203 to 237. This is a limit on all 16 chips at once and adds noise to every serving run.
- **Prompt text was not natural language.** The trace gives token counts only. Because of the replay error described in section 4, the prompts in the serving runs were unreadable text with the correct token counts. In the runs we rechecked, at least 98% of requests had exactly the planned prompt length. For runs without a draft model, speed depends on token counts and not on the words, so we keep those results. `scripts/replay.py` now refuses a file that is not plain text.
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
