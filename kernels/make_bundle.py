#!/usr/bin/env python3
"""make_bundle.py OUTDIR [--top K] [--families a,b,...]: build the on-chip bench bundle from results/*.jsonl.
Picks compile_ok + birsim_ok items; per (family, shape) group keeps the stock item(s) (family *_stock) + the top K
variants by predicted latency; global order = round-robin over groups (rank 0 = stock, 1 = best pred, ...), groups
ordered by family priority then by the largest predicted gap to the roofline. Writes OUTDIR/index.jsonl and
OUTDIR/items/<item>/{kernel.neff,inputs.npz,ref.npz,meta.json} + OUTDIR/ranking.md."""
import argparse, glob, json, os, re, shutil, sys


from families import family  # noqa: E402  (one rule for both tools)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIO = ["decode_attn", "mlp_tkg", "moe_tkg", "kv_write", "rmsnorm_res", "mlp_cte"]

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--top", type=int, default=4); ap.add_argument("--families")
ap.add_argument("--exclude", help="file with one item id per line to leave out (e.g. cost-model stand-ins that are not deployable)")
a = ap.parse_args()
if not os.path.exists(os.path.join(ROOT, "ref", "nkilib", "version", "__init__.py")):
    sys.exit(f"make_bundle: {ROOT}/ref/nkilib is missing (the *_stock modules import it; not in git). "
             "Run scripts/link_nkilib.sh first.")
EXCL = set(open(a.exclude).read().split()) if a.exclude else set()
rows = {}
for fn in glob.glob(os.path.join(ROOT, "results", "*.jsonl")):
    for line in open(fn):
        r = json.loads(line)
        bd = r.get("bench_dir")
        if (r.get("compile_ok") and r.get("birsim_ok", True) and bd and os.path.exists(os.path.join(bd, "meta.json"))
                and os.path.exists(os.path.join(bd, "kernel.neff")) and "module" in json.load(open(os.path.join(bd, "meta.json")))):
            if r["item"] not in EXCL:
                rows[r["item"]] = r  # last row per item wins
# the same kernel compiled under two module names (decode_attn + decode_attn_full, ...) is one item: keep the first
seen, dedup = set(), {}
for it in sorted(rows):
    r = rows[it]
    key = (family(r["kernel"]), bool(re.search(r"_stock\d*$", r["kernel"])),
           json.dumps(r["variant"], sort_keys=True), json.dumps(r["shape"], sort_keys=True), r.get("lnc", 1))
    if key not in seen:
        seen.add(key); dedup[it] = r
rows = dedup
groups = {}
for r in rows.values():
    fam = family(r["kernel"])      # rmsnorm_res1/2 + _stock, moe_tkg + _stock2: one group
    if a.families and fam not in a.families.split(","):
        continue
    groups.setdefault((fam, json.dumps(r["shape"], sort_keys=True)), []).append(r)
ordered = []
for key, rs in groups.items():
    stock = sorted([r for r in rs if re.search(r"_stock\d*$", r["kernel"])], key=lambda r: r["total_time_ns"])
    mine = sorted([r for r in rs if not re.search(r"_stock\d*$", r["kernel"]) and r.get("pred_valid", True)],
                  key=lambda r: r["total_time_ns"])[: a.top]
    mine += [r for r in rs if r.get("pred_valid") is False and not re.search(r"_stock\d*$", r["kernel"])][:2]  # measure, never rank
    gap = (mine[0]["total_time_ns"] / mine[0]["roofline_ns"]) if mine and mine[0]["roofline_ns"] else 1
    ordered.append((PRIO.index(key[0]) if key[0] in PRIO else 9, -gap, key, stock[:1] + mine))
ordered.sort(key=lambda x: (x[0], x[1]))
index = []
depth = max((len(x[3]) for x in ordered), default=0)
for k in range(depth):
    for _, _, key, lst in ordered:
        if k < len(lst):
            r = lst[k]; index.append(dict(item=r["item"], kernel=r["kernel"], variant=r["variant"], shape=r["shape"], lnc=r.get("lnc", 1),
                                         rank=len(index) + 1, slot=k, pred_ns=r["total_time_ns"], roofline_ns=r["roofline_ns"],
                                         neff_sha256=r.get("neff_sha256")))
if os.path.exists(a.out):
    shutil.rmtree(a.out)
os.makedirs(os.path.join(a.out, "items"))
for it in index:
    src = rows[it["item"]]["bench_dir"]; dst = os.path.join(a.out, "items", it["item"]); os.makedirs(dst)
    for f in ("kernel.neff", "meta.json"):
        shutil.copy2(os.path.join(src, f), dst)
# kernel modules: the box regenerates inputs + refs from them (module.inputs(shape, default_rng(seed)), module.reference)
os.makedirs(os.path.join(a.out, "kernels"))
for f in glob.glob(os.path.join(ROOT, "kernels", "*.py")):
    shutil.copy2(f, os.path.join(a.out, "kernels"))
with open(os.path.join(a.out, "index.jsonl"), "w") as f:
    for it in index:
        f.write(json.dumps(it) + "\n")
with open(os.path.join(a.out, "ranking.md"), "w") as f:
    f.write("| rank | item | pred us | roofline us | pred % roof |\n|---|---|---|---|---|\n")
    for it in index:
        f.write(f"| {it['rank']} | {it['item']} | {it['pred_ns']/1e3:.1f} | {it['roofline_ns']/1e3:.1f} | {100*it['roofline_ns']/it['pred_ns']:.1f} |\n")
shutil.copy2(os.path.join(ROOT, "kernels", "nki_bench.py"), a.out)
# the nkilib copy the *_stock modules import (kernels/../ref/nkilib): same bytes the stock NEFFs were compiled from
shutil.copytree(os.path.join(ROOT, "ref", "nkilib"), os.path.join(a.out, "ref", "nkilib"), ignore=shutil.ignore_patterns("__pycache__"))
# nrtpy matching the AMI runtime (aws-neuronx-runtime-lib 2.36.8.0-bc66b3e06): the AMI venv lacks it; the box installs
# it with pip --no-deps --target <bundle>/../pylib (bench_feed.sh)
os.makedirs(os.path.join(a.out, "wheels"))
for f in glob.glob(os.path.join(ROOT, "wheels", "*.whl")):
    shutil.copy2(f, os.path.join(a.out, "wheels"))
print(f"bundle {a.out}: {len(index)} items, {len(ordered)} groups")
