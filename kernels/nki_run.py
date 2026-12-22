#!/usr/bin/env python3
"""nki_run.py MODULE [--only VARIANT_ID] [--par N] [--no-compile]
For every (variant, shape) of kernels/MODULE.py: nki.simulate vs NumPy reference, then trn2 NEFF compile
(BIRSim numerics + compiler predicted latency), roofline floor, one JSON row to results/MODULE.jsonl.

Kernel module contract:
  make(**variant) -> @nki.jit kernel ; VARIANTS: list[dict] ; SHAPES: list[dict]
  inputs(shape, rng) -> dict name->np.ndarray (kernel arg order) ; reference(**inputs) -> tuple of np arrays
  traffic(shape) -> (hbm_bytes, pe_flops) ; TOL: dict(rel=..) max|o-ref|/max|ref| per output
  optional: valid(variant, shape) -> bool ; LNC (default 1)
"""
import os
# NumPy's BLAS in the simulator otherwise takes about 8 cores per worker. Cap it before numpy loads; workers inherit the env.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse, concurrent.futures as cf, hashlib, importlib, json, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
# neuronx-cc is spawned by the NKI driver: look in <lab>/venv/bin and next to this python, then PATH
os.environ["PATH"] = ":".join([os.path.join(ROOT, "venv", "bin"), os.path.dirname(sys.executable), os.environ["PATH"]])
sys.path.insert(0, HERE)
HBM_BPS_NC = 716e9      # per NeuronCore-v3, as nki's MBU uses (ncc_driver.py:709)
PE_FLOPS_NC = {"bf16": 79e12, "fp8": 158e12}


def vid(v):
    return ".".join(f"{k}{int(x) if isinstance(x, bool) else x}" for k, x in sorted(v.items()))


def sid(s):
    return ".".join(f"{k}{x}" for k, x in s.items())


def relerr(o, r):
    import numpy as np, ml_dtypes
    o = np.asarray(o)
    if o.dtype.kind == "V":
        o = o.view({2: ml_dtypes.bfloat16, 4: np.float32, 1: ml_dtypes.float8_e4m3fn}[o.dtype.itemsize])
    o = o.astype(np.float32); r = np.asarray(r, dtype=np.float32)
    if o.shape != r.shape:
        return float("inf")
    d = float(np.abs(o - r).max()); m = float(np.abs(r).max()) or 1.0
    return d / m


def one(modname, v, s, do_compile):
    import numpy as np, nki
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
    M = importlib.import_module(modname)
    lnc = getattr(M, "LNC", 1)
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
    item = f"{modname}.{vid(v)}.{sid(s)}"
    row = dict(item=item, kernel=modname, variant=v, shape=s, lnc=lnc, at=time.strftime("%FT%TZ", time.gmtime()))
    rng = np.random.default_rng(0)
    ins = M.inputs(s, rng)
    refs = M.reference(**ins)
    refs = refs if isinstance(refs, tuple) else (refs,)
    tol = M.TOL["rel"]
    nbytes, flops = M.traffic(s)
    row["roofline_ns"] = round(max(nbytes / HBM_BPS_NC, flops / PE_FLOPS_NC[getattr(M, "PE_DTYPE", "bf16")]) * 1e9, 1)
    row["hbm_bytes"], row["flops"] = nbytes, flops
    try:
        t = time.time()
        outs = nki.simulate(M.make(**v))(*ins.values())
        outs = outs if isinstance(outs, tuple) else (outs,)
        row["sim_rel"] = [relerr(o, r) for o, r in zip(outs, refs)]
        row["sim_ok"] = all(e < tol for e in row["sim_rel"]); row["sim_s"] = round(time.time() - t, 2)
    except Exception as e:
        row["sim_ok"] = False; row["sim_err"] = (type(e).__name__ + ": " + str(e))[:400]
    if do_compile and row["sim_ok"]:
        from ncompile import compile_variant
        out_dir = os.path.join(ROOT, "build", modname, vid(v), sid(s))
        try:
            ck, r = compile_variant(M.make(**v), ins, out_dir, lnc=lnc)
            row.update(r)
            bo = ck.birsim_outputs
            if bo is not None:
                row["birsim_rel"] = [relerr(o, rf) for o, rf in zip(bo, refs)]
                row["birsim_ok"] = all(e < tol for e in row["birsim_rel"])
            if r.get("neff") and os.path.exists(r["neff"]):
                row["neff_sha256"] = hashlib.sha256(open(r["neff"], "rb").read()).hexdigest()
                # inputs/refs are NOT stored (KV caches made this 11 GB): the bench regenerates them from
                # module.inputs(shape, default_rng(0)) + module.reference(); meta names module/variant/shape/seed
                for dp, _, fs in os.walk(out_dir):
                    for fn in fs:
                        if fn.endswith(".npy") or (fn.endswith(".colz") and os.path.getsize(os.path.join(dp, fn)) > 5e6):
                            os.remove(os.path.join(dp, fn))
                try:
                    in_names = [sp.name for sp in ck.input_specs]; out_names = [sp.name for sp in ck.output_specs]
                    out_dtypes = {sp.name: str(getattr(sp, 'dtype', 'bfloat16')) for sp in ck.output_specs}
                    meta = dict(item=item, module=modname, variant=v, shape=s, seed=0, in_names=in_names, out_names=out_names, out_dtypes=out_dtypes, arg_order=list(ins), lnc=lnc, tol=tol,
                                aliases={str(k): v for k, v in (ck.input_output_aliases or {}).items()},
                                roofline_ns=row["roofline_ns"], pred_ns=row.get("total_time_ns"), neff_sha256=row["neff_sha256"])
                    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
                    row["bench_dir"] = out_dir
                except Exception as e:
                    row["meta_err"] = repr(e)[:300]
            row["compile_ok"] = bool(r.get("neff")) and row.get("birsim_ok", True)
            why_bad = M.pred_invalid(v) if hasattr(M, "pred_invalid") else None
            if why_bad:   # the compiler's latency model is known wrong for this variant: never rank or report it as a win
                row["pred_valid"] = False; row["pred_note"] = why_bad
            elif row.get("total_time_ns"):
                row["pred_valid"] = True
                row["pct_roofline_pred"] = round(100 * row["roofline_ns"] / row["total_time_ns"], 1)
        except Exception as e:
            row["compile_ok"] = False
            row["compile_err"] = (type(e).__name__ + ": " + str(e))[-1200:]
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("module"); ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--no-compile", action="store_true"); ap.add_argument("--only")
    a = ap.parse_args()
    import shutil
    if not a.no_compile and not shutil.which("neuronx-cc"):
        sys.exit("nki_run: neuronx-cc not found (looked in <lab>/venv/bin, next to this python, PATH): install the pinned "
                 "neuronx-cc (README) or pass --no-compile; refusing to report a sweep that compiles nothing")
    M = importlib.import_module(a.module)
    jobs = [(v, s) for v in M.VARIANTS for s in M.SHAPES
            if (not hasattr(M, "valid") or M.valid(v, s)) and (not a.only or vid(v) == a.only)]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    outp = os.path.join(ROOT, "results", f"{a.module}.jsonl")
    n_ok = 0
    with cf.ProcessPoolExecutor(a.par) as ex, open(outp, "a") as f:
        futs = {ex.submit(one, a.module, v, s, not a.no_compile): (v, s) for v, s in jobs}
        for fu in cf.as_completed(futs):
            try:
                row = fu.result()
            except Exception:
                v, s = futs[fu]; row = dict(item=f"{a.module}.{vid(v)}.{sid(s)}", crash=traceback.format_exc()[-800:])
            n_ok += bool(row.get("compile_ok") or (a.no_compile and row.get("sim_ok")))
            f.write(json.dumps(row, default=str) + "\n"); f.flush()
            print(row["item"], "sim", row.get("sim_ok"), "cc", row.get("compile_ok"), "pred_ns", row.get("total_time_ns"),
                  "%roof", row.get("pct_roofline_pred"), (row.get("sim_err") or row.get("compile_err") or row.get("crash") or "")[:200], flush=True)
    print(f"DONE {a.module}: {n_ok}/{len(jobs)} ok -> {outp}")
    if jobs and n_ok == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
