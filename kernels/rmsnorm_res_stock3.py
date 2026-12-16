"""Stock baseline for wave-1 H=5120 (Qwen3-32B) and H=8192 (Llama-3.3-70B):
nkilib.experimental.subkernels.rmsnorm_residual_prefill (paired with rmsnorm_res3)."""
import rmsnorm_res_stock as _m

TOL, inputs, traffic, reference, make = _m.TOL, _m.inputs, _m.traffic, _m.reference, _m.make
SHAPES = [dict(T=t, H=h) for h in (5120, 8192) for t in (1, 8, 32, 64, 128)]
VARIANTS = list(_m.VARIANTS)
