"""ncompile.py: compile one NKI kernel variant to a trn2 NEFF on CPU (no device), with
the compiler's predicted latency + BIRSim numerics. Returns a result dict."""
import json, os, shutil, sys, tempfile, time
import numpy as np
from nki.compiler.ncc_driver import CompileOptions
from nki.compiler._baremetal_driver import compile_kernel_to_neff_baremetal


def compile_variant(kernel, inputs: dict, out_dir: str, lnc=1, sim=True, extra=None):
    os.makedirs(os.path.dirname(out_dir) or ".", exist_ok=True)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    t = time.time()
    opts = CompileOptions(target="trn2", lnc=lnc, artifacts_dir=out_dir, enable_simulation=sim,
                          emit_predicted_latency=True, output_path=os.path.join(out_dir, "kernel.neff"), lnc1_with_shared_mem=False, **(extra or {}))
    ck = compile_kernel_to_neff_baremetal(kernel, inputs, opts)
    r = dict(compile_s=round(time.time() - t, 2), total_time_ns=ck.total_time_ns,
             est_util=ck.estimated_utilization, sbuf_oom_free_bytes=ck.sbuf_oom_free_bytes)
    neffs = [os.path.join(dp, f) for dp, _, fs in os.walk(out_dir) for f in fs if f.endswith(".neff")]
    r["neff"] = getattr(ck, "neff_path", None) or (neffs[0] if neffs else None)
    r["neff_bytes"] = os.path.getsize(r["neff"]) if r["neff"] and os.path.exists(r["neff"]) else None
    return ck, r
