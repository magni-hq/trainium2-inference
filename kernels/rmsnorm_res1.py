"""rmsnorm_res v1: fused residual-add + RMSNorm (Qwen3 H=4096, eps 1e-6), engine-balanced.
new_res = bf16(x + res); out = new_res * rsqrt(mean(new_res^2) + eps) * gamma.
Strategies:
  row   : tokens on partitions, [tt, H] tiles; Vector: add, (s*r)*g fused (scalar_tensor_tensor); Scalar: square+reduce, rsqrt.
  hsplit: as row but H processed in hs chunks (partial sums), so DMA in/out of chunk j overlaps compute of j+1.
  fold  : small T: each token spread over f = 128//T partitions ([T*f, H/f]), so all 128 lanes work; the per-token
          sum is a block-diagonal ones matmul on PE (PSUM), broadcast back to the token's f partitions.
"""
import numpy as _np
import ml_dtypes as _mld
import nki
import nki.isa as nisa
import nki.language as nl

TOL = dict(rel=2e-2)  # bf16 outputs (8 bit mantissa, ~4e-3 per rounding) vs fp32 ref with bf16-rounded residual


def make(mode="row", t_tile=128, hs=1):
    @nki.jit
    def rmsnorm_res1(x, res, gamma):
        T, H = x.shape
        eps = 1e-6
        out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
        res_out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if mode == "fold":
            f = 128 // T
            P = T * f
            Hf = H // f
            xv = x.reshape((P, Hf)); rv = res.reshape((P, Hf))
            ov = out.reshape((P, Hf)); rov = res_out.reshape((P, Hf))
            g_sb = nl.ndarray((P, Hf), dtype=gamma.dtype, buffer=nl.sbuf)
            # partition p holds gamma[(p % f) * Hf : ...]
            for t in range(T):
                nisa.dma_copy(dst=g_sb[t * f:(t + 1) * f, 0:Hf], src=gamma.reshape((f, Hf)))
            # block-diagonal ones [P, P]: 1 iff p // f == q // f, built as a [P, T, f] view with two affine predicates
            full = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=full, value=1.0)
            lo = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
            nisa.affine_select(dst=lo, pattern=[[-f, T], [0, f]], channel_multiplier=1, on_true_tile=full,
                               on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
            ones3 = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
            nisa.affine_select(dst=ones3, pattern=[[f, T], [0, f]], channel_multiplier=-1, on_true_tile=lo,
                               on_false_value=0.0, cmp_op=nl.greater_equal, offset=f - 1)
            ones = ones3.reshape((P, P))
            xa = nl.ndarray((P, Hf), dtype=x.dtype, buffer=nl.sbuf)
            ra = nl.ndarray((P, Hf), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xa, src=xv)
            nisa.dma_copy(dst=ra, src=rv)
            s = nl.ndarray((P, Hf), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=s, data1=xa, data2=ra, op=nl.add)
            nisa.dma_copy(dst=rov, src=s)
            sq = nl.ndarray((P, Hf), dtype=nl.float32, buffer=nl.sbuf)
            red = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(dst=sq, op=nl.square, data=s, reduce_op=nl.add, reduce_res=red)
            tot_p = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=tot_p, stationary=ones, moving=red)
            tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=tot, op=nl.rsqrt, data=tot_p, scale=1.0 / H, bias=eps)
            o = nl.ndarray((P, Hf), dtype=x.dtype, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=o, data=s, op0=nl.multiply, operand0=tot, op1=nl.multiply, operand1=g_sb)
            nisa.dma_copy(dst=ov, src=o)
            return out, res_out
        tt = min(t_tile, T)
        Hc = H // hs
        g_sb = nl.ndarray((tt, H), dtype=gamma.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=g_sb, src=gamma.broadcast(dim=0, size=tt))
        for i in range((T + tt - 1) // tt):
            t0 = i * tt
            sz = min(tt, T - t0)
            s = nl.ndarray((sz, H), dtype=x.dtype, buffer=nl.sbuf)
            parts = nl.ndarray((sz, hs), dtype=nl.float32, buffer=nl.sbuf)
            for j in range(hs):
                h0 = j * Hc
                xa = nl.ndarray((sz, Hc), dtype=x.dtype, buffer=nl.sbuf)
                ra = nl.ndarray((sz, Hc), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=xa, src=x[t0:t0 + sz, h0:h0 + Hc])
                nisa.dma_copy(dst=ra, src=res[t0:t0 + sz, h0:h0 + Hc])
                nisa.tensor_tensor(dst=s[0:sz, h0:h0 + Hc], data1=xa, data2=ra, op=nl.add)
                nisa.dma_copy(dst=res_out[t0:t0 + sz, h0:h0 + Hc], src=s[0:sz, h0:h0 + Hc])
                sq = nl.ndarray((sz, Hc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=sq, op=nl.square, data=s[0:sz, h0:h0 + Hc], reduce_op=nl.add, reduce_res=parts[0:sz, j:j + 1])
            red = nl.ndarray((sz, 1), dtype=nl.float32, buffer=nl.sbuf)
            if hs > 1:
                nisa.tensor_reduce(dst=red, op=nl.add, data=parts, axis=(1,))
            else:
                nisa.tensor_copy(dst=red, src=parts)
            nisa.activation(dst=red, op=nl.rsqrt, data=red, scale=1.0 / H, bias=eps)
            for j in range(hs):
                h0 = j * Hc
                o = nl.ndarray((sz, Hc), dtype=x.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=o, data=s[0:sz, h0:h0 + Hc], op0=nl.multiply, operand0=red,
                                          op1=nl.multiply, operand1=g_sb[0:sz, h0:h0 + Hc])
                nisa.dma_copy(dst=out[t0:t0 + sz, h0:h0 + Hc], src=o)
        return out, res_out
    return rmsnorm_res1


def reference(x, res, gamma, eps=1e-6):
    s = (x.astype(_np.float32) + res.astype(_np.float32)).astype(x.dtype).astype(_np.float32)
    r = 1.0 / _np.sqrt((s * s).mean(-1, keepdims=True) + eps)
    return (s * r * gamma.astype(_np.float32)), s


VARIANTS = ([dict(mode="row", t_tile=t, hs=h) for t in (128, 64) for h in (1, 2, 4)]
            + [dict(mode="fold", t_tile=128, hs=1)])
SHAPES = [dict(T=t, H=4096) for t in (1, 8, 32, 64, 128, 256)]


def valid(v, s):
    if v["mode"] == "fold":
        return s["T"] <= 64
    return v["t_tile"] == 128 or v["t_tile"] < s["T"]


def inputs(s, rng):
    bf = _mld.bfloat16
    return dict(x=rng.standard_normal((s["T"], s["H"])).astype(bf), res=rng.standard_normal((s["T"], s["H"])).astype(bf),
                gamma=(1 + 0.1 * rng.standard_normal((1, s["H"]))).astype(bf))


def traffic(s):
    return 4 * s["T"] * s["H"] * 2 + s["H"] * 2, 0
