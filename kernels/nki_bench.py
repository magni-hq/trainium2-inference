#!/usr/bin/env python3
"""nki_bench.py: on-chip NKI kernel benchmark for Trainium2.

Runs every item of a bundle (index.jsonl + items/<item>/{kernel.neff, inputs.npz, ref.npz, meta.json}) on the
NeuronCores of the chips it is given, one worker process per core, items claimed in index order (rank order).
Per item: load NEFF, run once and check outputs vs ref.npz (meta tol), then device-clock benchmark
(warmup W, iterations N) -> p50/p99/mean/min us and % of roofline (roofline_ns / p50).
Rows go to OUT/results-c<core>.csv (one writer per file) and are merged to OUT/results.csv every 30 s.
A worker silent on one item for --item-timeout s is killed (by its own recorded PID), the item is marked
'timeout' and the worker restarts on the next item. --loop: keep polling the bundle for new items (refreshed bundle)
until OUT/STOP exists. --dry-run: fake device (timings from pred_ns), for control-flow tests on a CPU box.

  python3 nki_bench.py --bundle /mnt/nvme/nki/bundle --chips 14,15 --out /mnt/nvme/out/nki-bench [--lnc 1] [--loop]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # reference regen uses NumPy BLAS: cap it
    os.environ.setdefault(_v, "2")
import argparse, csv, json, signal, subprocess, sys, time

FIELDS = ["item", "kernel", "variant", "shape", "lnc", "core", "status", "max_rel", "tol", "p50_us", "p99_us", "mean_us",
          "min_us", "max_us", "n", "roofline_us", "pct_roofline", "pred_us", "p50_over_pred", "load_s", "neff_sha256",
          "err", "stride", "at"]


def now():
    return time.strftime("%FT%TZ", time.gmtime())


def load_index(bundle):
    rows = []
    p = os.path.join(bundle, "index.jsonl")
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def claim(out, item):
    try:
        fd = os.open(os.path.join(out, "claims", item.replace("/", "_")), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {now()}\n".encode()); os.close(fd)
        return True
    except FileExistsError:
        return False


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ---------------------------------------------------------------- worker (one per NeuronCore)
def bench_item(bundle, it, a, core):
    import numpy as np
    d = os.path.join(bundle, "items", it["item"])
    meta = json.load(open(os.path.join(d, "meta.json")))
    ins, refs = regen(bundle, meta)
    arrays = [k for k in meta["arg_order"] if k in ins]
    row = dict(item=it["item"], kernel=it.get("kernel"), variant=json.dumps(it.get("variant")), shape=json.dumps(it.get("shape")),
               lnc=meta["lnc"], core=core, tol=meta["tol"], roofline_us=round(meta["roofline_ns"] / 1e3, 3),
               pred_us=round((meta.get("pred_ns") or 0) / 1e3, 3), neff_sha256=meta.get("neff_sha256"), stride=a.stride, at=now())
    t0 = time.time()
    if a.dry_run:
        if os.environ.get("NKI_BENCH_DRY_HANG") == it["item"]:
            time.sleep(10 ** 6)
        if os.environ.get("NKI_BENCH_DRY_CRASH") == it["item"]:
            os._exit(3)
        rng = np.random.default_rng(abs(hash(it["item"])) % 2 ** 32)
        base = (meta.get("pred_ns") or 10000) / 1e6
        durs = list(base * (1 + 0.05 * rng.standard_normal(a.iters)).clip(0.8, 2))
        time.sleep(0.05)
        outs = {n: refs[n] for n in meta["out_names"]}
    else:
        import hashlib
        from nki.runtime import NrtpyModel, NrtpyTensor
        neff = os.path.join(d, "kernel.neff")
        if meta.get("neff_sha256") and hashlib.sha256(open(neff, "rb").read()).hexdigest() != meta["neff_sha256"]:
            raise RuntimeError("neff sha256 mismatch")
        model = NrtpyModel.load_from_neff(neff, core_id=0)
        row["load_s"] = round(time.time() - t0, 3)
        tin = {n: NrtpyTensor.from_numpy(np.ascontiguousarray(ins[k]), name=n, core_id=0)
               for n, k in zip(meta["in_names"], arrays)}
        alias_out = {meta["out_names"][int(k)]: _alias_input(tin, v) for k, v in meta.get("aliases", {}).items()}
        touts = {n: NrtpyTensor.from_numpy(np.zeros_like(refs[n], dtype=_out_dtype(meta, n, refs)), name=n, core_id=0)
                 for n in meta["out_names"] if n not in alias_out}
        model(tin, touts)
        outs = {n: t.numpy() for n, t in touts.items()}
        for n, in_name in alias_out.items():   # in-place kernels (KV write): the output IS the aliased input tensor
            outs[n] = tin[in_name].numpy() if in_name else None
        bench = model.benchmark(tin, touts, warmup_iter=a.warmup, benchmark_iter=a.iters, mode="device")
        durs = list(bench.durations_ms)
    # correctness
    errs = []
    for n in meta["out_names"]:
        o = outs.get(n)
        if o is None:
            continue
        o = np.asarray(o)
        if o.dtype.kind == "V" and o.dtype.name.startswith("void"):
            o = o.view(_out_dtype(meta, n, refs))
        r = refs[n].astype(np.float32); o = o.astype(np.float32).reshape(r.shape)
        errs.append(float(np.abs(o - r).max() / (float(np.abs(r).max()) or 1.0)))
    row["max_rel"] = max(errs) if errs else None
    us = [x * 1e3 for x in durs]
    row.update(n=len(us), p50_us=round(pct(us, .5), 3), p99_us=round(pct(us, .99), 3), mean_us=round(sum(us) / len(us), 3),
               min_us=round(min(us), 3), max_us=round(max(us), 3))
    row["pct_roofline"] = round(100 * row["roofline_us"] / row["p50_us"], 2) if row["p50_us"] else None
    row["p50_over_pred"] = round(row["p50_us"] / row["pred_us"], 3) if row["pred_us"] else None
    row["status"] = "ok" if row["max_rel"] is None or row["max_rel"] < meta["tol"] else "WRONG"
    return row


def _alias_input(tin, name):
    """meta aliases name the plain input ('K_cache'); the NEFF input is 'K_cache' or 'K_cache<MUST_ALIAS_SUFFIX>'."""
    if name in tin:
        return name
    for k in tin:
        if k.startswith(name + ".") or k.startswith(name + "_must_alias") or k.split(".")[0] == name:
            return k
    return None


_REGEN = {}


def regen(bundle, meta):
    """inputs + refs for an item, regenerated exactly as nki_run built them (module.inputs(shape, default_rng(seed)))."""
    import importlib, numpy as np
    kd = os.path.join(bundle, "kernels")
    if kd not in sys.path:
        sys.path.insert(0, kd)
    key = (meta["module"], json.dumps(meta["shape"], sort_keys=True), meta.get("seed", 0))
    if key not in _REGEN:
        M = importlib.import_module(meta["module"])
        ins = M.inputs(meta["shape"], np.random.default_rng(meta.get("seed", 0)))
        refs = M.reference(**ins)
        refs = refs if isinstance(refs, tuple) else (refs,)
        _REGEN.clear()
        _REGEN[key] = (ins, {n: np.asarray(r, dtype=np.float32) for n, r in zip(meta["out_names"], refs)})
    return _REGEN[key]


def _out_dtype(meta, n, refs):
    import ml_dtypes, numpy as np
    dt = (meta.get("out_dtypes") or {}).get(n, "bfloat16")
    return {
        "bfloat16": ml_dtypes.bfloat16,
        "float32": np.float32,
        "int32": np.int32,
        "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
        "float8_e4m3": ml_dtypes.float8_e4m3,
    }.get(dt, ml_dtypes.bfloat16)


def worker(a):
    core = a.worker
    f = open(os.path.join(a.out, f"results-c{core}.csv"), "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    if f.tell() == 0:
        w.writeheader(); f.flush()
    hb = os.path.join(a.out, f"hb-c{core}.json")
    idle_since = None
    while not os.path.exists(os.path.join(a.out, "STOP")):
        todo = [it for it in load_index(a.bundle) if it.get("lnc", 1) == a.lnc
                and not os.path.exists(os.path.join(a.out, "claims", it["item"].replace("/", "_")))]
        got = None
        for it in todo:
            if claim(a.out, it["item"]):
                got = it; break
        if got is None:
            json.dump(dict(core=core, pid=os.getpid(), item=None, ts=time.time()), open(hb + ".t", "w")); os.replace(hb + ".t", hb)
            if not a.loop:
                break
            idle_since = idle_since or time.time()
            time.sleep(15); continue
        idle_since = None
        json.dump(dict(core=core, pid=os.getpid(), item=got["item"], ts=time.time()), open(hb + ".t", "w")); os.replace(hb + ".t", hb)
        try:
            row = bench_item(a.bundle, got, a, core)
        except Exception as e:
            row = dict(item=got["item"], kernel=got.get("kernel"), core=core, status="error", err=(type(e).__name__ + ": " + str(e))[:300], at=now())
        w.writerow(row); f.flush()
        print(now(), f"c{core}", row["item"], row.get("status"), row.get("p50_us"), row.get("pct_roofline"), flush=True)
    json.dump(dict(core=core, pid=os.getpid(), item=None, ts=time.time(), done=True), open(hb + ".t", "w")); os.replace(hb + ".t", hb)


# ---------------------------------------------------------------- parent
def merge(out):
    rows = []
    for fn in sorted(os.listdir(out)):
        if fn.startswith("results-c") and fn.endswith(".csv"):
            rows += list(csv.DictReader(open(os.path.join(out, fn))))
    rows.sort(key=lambda r: r.get("at") or "")
    with open(os.path.join(out, "results.csv.t"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(os.path.join(out, "results.csv.t"), os.path.join(out, "results.csv"))
    return rows


def cores_for(chips, lnc, per_chip=8, stride=1):
    """stride 2 at LNC1 = one core per HBM stack (2 physical cores share a stack on trn2): uncontended bandwidth,
    the basis of roofline_ns (716 GB/s a core). stride 1 = every core busy, as in serving (~362 GB/s a core)."""
    n = per_chip // lnc
    return [c * n + j for c in chips for j in range(0, n, stride)]


def spawn(a, core):
    env = dict(os.environ)
    if not a.dry_run:
        env["NEURON_RT_VISIBLE_CORES"] = str(core)
        env["NEURON_RT_VIRTUAL_CORE_SIZE"] = str(a.lnc)
        env["NEURON_LOGICAL_NC_CONFIG"] = str(a.lnc)
    args = [sys.executable, os.path.abspath(__file__), "--bundle", a.bundle, "--out", a.out, "--lnc", str(a.lnc),
            "--warmup", str(a.warmup), "--iters", str(a.iters), "--worker", str(core), "--stride", str(a.stride)]
    args += ["--loop"] if a.loop else []
    args += ["--dry-run"] if a.dry_run else []
    log = open(os.path.join(a.out, f"worker-c{core}.log"), "a")
    return subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)


def parent(a):
    os.makedirs(os.path.join(a.out, "claims"), exist_ok=True)
    chips = [int(x) for x in a.chips.split(",") if x != ""]
    cores = cores_for(chips, a.lnc, stride=a.stride)
    procs = {c: spawn(a, c) for c in cores}
    json.dump(dict(pid=os.getpid(), chips=chips, cores=cores, lnc=a.lnc, at=now(), dry_run=a.dry_run),
              open(os.path.join(a.out, "parent.json"), "w"))
    print(now(), "workers", {c: p.pid for c, p in procs.items()}, flush=True)
    last_merge = 0
    while procs:
        time.sleep(2)
        for c, p in list(procs.items()):
            hbp = os.path.join(a.out, f"hb-c{c}.json")
            hb = json.load(open(hbp)) if os.path.exists(hbp) else None
            rc = p.poll()
            if rc is not None:
                procs.pop(c)
                busy = hb and hb.get("item") and hb.get("pid") == p.pid
                if busy:  # died inside an item
                    _fail_row(a, c, hb["item"], f"worker exit rc={rc}")
                if busy or (rc != 0 and not os.path.exists(os.path.join(a.out, "STOP"))):
                    procs[c] = spawn(a, c)
                continue
            if hb and hb.get("item") and hb.get("pid") == p.pid and time.time() - hb["ts"] > a.item_timeout:
                os.kill(p.pid, signal.SIGKILL); p.wait()
                _fail_row(a, c, hb["item"], f"timeout > {a.item_timeout}s")
                print(now(), f"c{c} killed pid {p.pid} on {hb['item']} (timeout)", flush=True)
                procs[c] = spawn(a, c)
        if time.time() - last_merge > 30:
            merge(a.out); last_merge = time.time()
    rows = merge(a.out)
    print(now(), "ALL DONE", len(rows), "rows ->", os.path.join(a.out, "results.csv"), flush=True)


def _fail_row(a, core, item, err):
    with open(os.path.join(a.out, f"results-c{core}-fail.csv".replace("-fail", "")), "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore").writerow(dict(item=item, core=core, status="timeout" if "timeout" in err else "crash", err=err, at=now()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--chips", default=""); ap.add_argument("--lnc", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--item-timeout", type=float, default=180); ap.add_argument("--loop", action="store_true")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--worker", type=int)
    ap.add_argument("--stride", type=int, default=1, help="2 = one core per HBM stack (uncontended); 1 = all cores")
    a = ap.parse_args()
    worker(a) if a.worker is not None else parent(a)
