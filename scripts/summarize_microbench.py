#!/usr/bin/env python3
"""Print stock vs new-kernel latency from results/microbench/*.csv. Uses back-to-back runs (stride 1) and medians across runs."""
import collections, csv, glob, json, os, statistics as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTN = '{"tj": 8, "vsplit": 4}'
PAIRS = [("FP8-KV attention block", "attn_block_tkg_fp8_s2s", "attn_block_tkg_fp8_s2s_stock"),
         ("BF16 attention block", "attn_block_tkg_s2s", "attn_block_tkg_s2s_stock")]
runs, status = collections.defaultdict(list), collections.Counter()
for f in glob.glob(os.path.join(ROOT, "results", "microbench", "*.csv")):
    for r in csv.DictReader(open(f)):
        status[r["status"]] += 1
        if r["status"] == "ok" and r["stride"] == "1":
            runs[r["kernel"], r["shape"], r["variant"]].append(float(r["p50_us"]))
print("all rows by status:", dict(status))
for title, new, stock in PAIRS:
    print(f"\n### {title}: fixed variant {ATTN}\n\n| B | S | H | stock p50 us | new p50 us | speedup |\n|---|---|---|---|---|---|")
    base = {}
    for (k, s, v), x in runs.items():
        if k == stock:
            base[s] = min(base.get(s, 1e9), st.median(x))
    for s in sorted(base, key=lambda q: (json.loads(q)["H"], json.loads(q)["S"], json.loads(q)["B"])):
        x = runs.get((new, s, ATTN))
        if x:
            d, n = json.loads(s), st.median(x)
            print(f"| {d['B']} | {d['S']} | {d['H']} | {base[s]:.1f} | {n:.1f} | {base[s] / n:.2f}x |")
