"""rmsnorm_res v2: fold layout (each token over f=128//T partitions) + residual add in the DMA engines
(nisa.dma_compute, as nkilib rmsnorm_residual_prefill does), so Vector does one pass (s*r*g) and Scalar one
(square+reduce). Variants: add on DMA vs Vector; nsplit = load/compute split along the free dim into chunks so
the square of chunk j overlaps the load of chunk j+1; gamma load from a pre-folded copy vs per-token DMAs.
Decode-sized T only (T <= 64, 128 % T == 0); T >= 128 uses the stock nkilib kernel (it wins there)."""
import numpy as _np
import nki
import nki.isa as nisa
import nki.language as nl
from . import rmsnorm_res1 as _m

TOL, inputs, traffic, reference = _m.TOL, _m.inputs, _m.traffic, _m.reference
SHAPES = [dict(T=t, H=4096) for t in (1, 2, 4, 8, 16, 32, 64)]
VARIANTS = [dict(add=a, nsplit=n) for a in ("dma", "vec") for n in (1, 2, 4)]  # g1 (one-DMA gamma via SBUF reshape) dropped: SBUF reshape must keep the partition dim (compile assert)


@nki.jit
def rmsnorm_res2_dma(x, res, gamma, eps: float = 1e-6):
    """Top-level @nki.jit kernel (add='dma', nsplit=1) for torch.compile / wrap_nki compatibility.
    Calling a closure factory (.make()) inside TorchDynamo breaks wrap_nki (no .sign -> inspect AttributeError);
    a module-scope @nki.jit kernel taking scalar eps matches nkilib's rmsnorm_residual_prefill pattern."""
    T, H = x.shape
    out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    res_out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    f = 128 // T
    P = T * f
    Hf = H // f
    xv = x.reshape((P, Hf)); rv = res.reshape((P, Hf))
    ov = out.reshape((P, Hf)); rov = res_out.reshape((P, Hf))
    g_sb = nl.ndarray((P, Hf), dtype=gamma.dtype, buffer=nl.sbuf)
    for t in range(T):
        nisa.dma_copy(dst=g_sb[t * f:(t + 1) * f, 0:Hf], src=gamma.reshape((f, Hf)))
    full = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=full, value=1.0)
    lo = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
    nisa.affine_select(dst=lo, pattern=[[-f, T], [0, f]], channel_multiplier=1, on_true_tile=full,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
    ones3 = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
    nisa.affine_select(dst=ones3, pattern=[[f, T], [0, f]], channel_multiplier=-1, on_true_tile=lo,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=f - 1)
    ones = ones3.reshape((P, P))
    s = nl.ndarray((P, Hf), dtype=x.dtype, buffer=nl.sbuf)
    parts = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_compute(dst=s, srcs=[xv, rv], reduce_op=nl.add)
    nisa.dma_copy(dst=rov, src=s)
    sq = nl.ndarray((P, Hf), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=s, reduce_op=nl.add, reduce_res=parts)
    tot_p = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot_p, stationary=ones, moving=parts)
    tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=tot, op=nl.rsqrt, data=tot_p, scale=1.0 / H, bias=eps)
    o = nl.ndarray((P, Hf), dtype=x.dtype, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=o, data=s, op0=nl.multiply, operand0=tot, op1=nl.multiply, operand1=g_sb)
    nisa.dma_copy(dst=ov, src=o)
    return out, res_out


@nki.jit
def rmsnorm_res2_vec(x, res, gamma, eps: float = 1e-6):
    """Top-level @nki.jit kernel (add='vec', nsplit=1, fast T==1 memset) for torch.compile / wrap_nki compatibility.
    Trainium2 silicon winner for T <= 16 across H=4096/5120/8192 (w0/w1/w2 bursts, chips 14-15):
      - T==1 skips 2x affine_select via single memset(1.0): 16.9-17.3 us (1.60x/1.73x/2.21x vs stock nkilib);
      - T<=16 uses add='vec' (separate HBM DMAs + Vector add) + direct HBM gamma DMAs (beats add='dma' by 1-5 us)."""
    T, H = x.shape
    out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    res_out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    f = 128 // T
    P = T * f
    Hf = H // f
    xv = x.reshape((P, Hf)); rv = res.reshape((P, Hf))
    ov = out.reshape((P, Hf)); rov = res_out.reshape((P, Hf))
    g_sb = nl.ndarray((P, Hf), dtype=gamma.dtype, buffer=nl.sbuf)
    for t in range(T):
        nisa.dma_copy(dst=g_sb[t * f:(t + 1) * f, 0:Hf], src=gamma.reshape((f, Hf)))
    if T == 1:
        ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
    else:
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
    parts = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    sq = nl.ndarray((P, Hf), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=s, reduce_op=nl.add, reduce_res=parts)
    tot_p = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot_p, stationary=ones, moving=parts)
    tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=tot, op=nl.rsqrt, data=tot_p, scale=1.0 / H, bias=eps)
    o = nl.ndarray((P, Hf), dtype=x.dtype, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=o, data=s, op0=nl.multiply, operand0=tot, op1=nl.multiply, operand1=g_sb)
    nisa.dma_copy(dst=ov, src=o)
    return out, res_out


def make(add="dma", nsplit=1, g1=False, eps=1e-6):
    eps_val = float(eps)

    @nki.jit
    def rmsnorm_res2(x, res, gamma):
        T, H = x.shape
        out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
        res_out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
        f = 128 // T
        P = T * f
        Hf = H // f
        C = Hf // nsplit
        xv = x.reshape((P, Hf)); rv = res.reshape((P, Hf))
        ov = out.reshape((P, Hf)); rov = res_out.reshape((P, Hf))
        g_sb = nl.ndarray((P, Hf), dtype=gamma.dtype, buffer=nl.sbuf)
        if g1:  # one DMA: gamma viewed [f, Hf], broadcast over the T token groups (stride-0 outer dim)
            nisa.dma_copy(dst=g_sb.reshape((T, f, Hf)), src=gamma.reshape((f, Hf)).expand_dim(0).broadcast(dim=0, size=T))
        else:
            for t in range(T):
                nisa.dma_copy(dst=g_sb[t * f:(t + 1) * f, 0:Hf], src=gamma.reshape((f, Hf)))
        full = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=full, value=1.0)
        lo = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
        nisa.affine_select(dst=lo, pattern=[[-f, T], [0, f]], channel_multiplier=1, on_true_tile=full,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
        ones3 = nl.ndarray((P, T, f), dtype=nl.float32, buffer=nl.sbuf)
        nisa.affine_select(dst=ones3, pattern=[[f, T], [0, f]], channel_multiplier=-1, on_true_tile=lo,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=f - 1)
        ones = ones3.reshape((P, P))
        s = nl.ndarray((P, Hf), dtype=x.dtype, buffer=nl.sbuf)
        parts = nl.ndarray((P, nsplit), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(nsplit):
            c0 = j * C
            if add == "dma":
                nisa.dma_compute(dst=s[0:P, c0:c0 + C], srcs=[xv[0:P, c0:c0 + C], rv[0:P, c0:c0 + C]], reduce_op=nl.add)
            else:
                xa = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
                ra = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=xa, src=xv[0:P, c0:c0 + C])
                nisa.dma_copy(dst=ra, src=rv[0:P, c0:c0 + C])
                nisa.tensor_tensor(dst=s[0:P, c0:c0 + C], data1=xa, data2=ra, op=nl.add)
            nisa.dma_copy(dst=rov[0:P, c0:c0 + C], src=s[0:P, c0:c0 + C])
            sq = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(dst=sq, op=nl.square, data=s[0:P, c0:c0 + C], reduce_op=nl.add, reduce_res=parts[0:P, j:j + 1])
        red = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        if nsplit > 1:
            nisa.tensor_reduce(dst=red, op=nl.add, data=parts, axis=(1,))
        else:
            red = parts
        tot_p = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=tot_p, stationary=ones, moving=red)
        tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=tot, op=nl.rsqrt, data=tot_p, scale=1.0 / H, bias=eps_val)
        for j in range(nsplit):
            c0 = j * C
            o = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=o, data=s[0:P, c0:c0 + C], op0=nl.multiply, operand0=tot, op1=nl.multiply,
                                      operand1=g_sb[0:P, c0:c0 + C])
            nisa.dma_copy(dst=ov[0:P, c0:c0 + C], src=o)
        return out, res_out
    return rmsnorm_res2
