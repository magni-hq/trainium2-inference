"""rmsnorm_res v3 (wave-1 shapes): H=5120 (Qwen3-32B, 64L) and H=8192 (Llama-3.3-70B, 80L) using rmsnorm_res2 fold+DMA-add kernel.
Wave-1 bench module (kept separate from rmsnorm_res2 so w0 bundle ddd739080fc3 stays frozen)."""
import rmsnorm_res2 as _m

TOL, inputs, traffic, reference, make = _m.TOL, _m.inputs, _m.traffic, _m.reference, _m.make
SHAPES = [dict(T=t, H=h) for h in (5120, 8192) for t in (1, 8, 32, 64)]
VARIANTS = list(_m.VARIANTS)
