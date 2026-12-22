"""Stock baseline: nkilib.experimental.subkernels.rmsnorm_residual_prefill (the fused residual+RMSNorm kernel
vllm-neuron ships, wired only into GPT-OSS mxfp4; Qwen3 uses torch ops). Same contract/shapes as rmsnorm_res1."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref"))
from nkilib.experimental.subkernels.rmsnorm_residual_prefill import rmsnorm_residual_prefill as _k
import rmsnorm_res1 as _m

TOL, SHAPES, inputs, traffic, reference = _m.TOL, _m.SHAPES, _m.inputs, _m.traffic, _m.reference
VARIANTS = [dict(impl="nkilib")]


def make(impl="nkilib"):
    def k(x, res, gamma):
        return _k(x, gamma, res, 1e-6)
    return _k if False else _Wrap()


class _Wrap:
    """nki.simulate / compile need the jit object with our arg names (x, res, gamma)."""
    def __new__(cls):
        import nki

        @nki.jit
        def rmsnorm_res_stock(x, res, gamma):
            outs = _k(hidden=x, gamma=gamma, residual=res, eps=1e-6)
            return outs[0], outs[1]
        return rmsnorm_res_stock
