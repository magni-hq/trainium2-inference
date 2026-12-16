"""rmsnorm_res v4 (wave-2 silicon-guided tuning, T <= 64 across H=4096/5120/8192):
Fixes two real bottlenecks observed in w0/w1 on Trainium2:
  1. Gamma load: rmsnorm_res2 ran `for t in range(T): dma_copy(gamma)` (32-64 separate HBM DMAs!).
     Now loads gamma from HBM ONCE (`[f, Hf]`) and doubles inside SBUF in log2(T) steps
     (gmode="dbl" via nisa.tensor_copy, gmode="dma_dbl" via SBUF->SBUF nisa.dma_copy).
  2. T=1 ones matrix: skips the two 128x128 affine_select instructions when T==1 (single memset(1.0)).
Sweeps add in ("vec", "dma"), gmode in ("dbl", "dma_dbl"), nsplit in (1, 2)."""
import nki
import nki.isa as nisa
import nki.language as nl
import rmsnorm_res1 as _m

TOL, inputs, traffic, reference = _m.TOL, _m.inputs, _m.traffic, _m.reference
SHAPES = [dict(T=t, H=h) for h in (4096, 5120, 8192) for t in (1, 8, 16, 32, 64)]
VARIANTS = [
    dict(add="vec", gmode="dbl", nsplit=1),
    dict(add="dma", gmode="dbl", nsplit=1),
    dict(add="vec", gmode="dma_dbl", nsplit=1),
    dict(add="dma", gmode="dma_dbl", nsplit=1),
    dict(add="dma", gmode="dbl", nsplit=2),
    dict(add="vec", gmode="dbl", nsplit=2),
]


def valid(v, s):
    if s["T"] == 1 and v["gmode"] == "dma_dbl":
        return False
    if v["nsplit"] == 2 and s["T"] < 32:
        return False
    return True


def make(add="vec", gmode="dbl", nsplit=1):
    @nki.jit
    def rmsnorm_res4(x, res, gamma):
        T, H = x.shape
        eps = 1e-6
        out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
        res_out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
        f = 128 // T
        P = T * f
        Hf = H // f
        C = Hf // nsplit
        xv = x.reshape((P, Hf)); rv = res.reshape((P, Hf))
        ov = out.reshape((P, Hf)); rov = res_out.reshape((P, Hf))
        g_sb = nl.ndarray((P, Hf), dtype=gamma.dtype, buffer=nl.sbuf)
        # Single HBM DMA for gamma, then log2(T) SBUF doubling steps
        nisa.dma_copy(dst=g_sb[0:f, 0:Hf], src=gamma.reshape((f, Hf)))
        step = f
        while step < P:
            if gmode == "dbl":
                nisa.tensor_copy(dst=g_sb[step:2 * step, 0:Hf], src=g_sb[0:step, 0:Hf])
            else:
                nisa.dma_copy(dst=g_sb[step:2 * step, 0:Hf], src=g_sb[0:step, 0:Hf])
            step *= 2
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
        nisa.activation(dst=tot, op=nl.rsqrt, data=tot_p, scale=1.0 / H, bias=eps)
        for j in range(nsplit):
            c0 = j * C
            o = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=o, data=s[0:P, c0:c0 + C], op0=nl.multiply, operand0=tot, op1=nl.multiply,
                                      operand1=g_sb[0:P, c0:c0 + C])
            nisa.dma_copy(dst=ov[0:P, c0:c0 + C], src=o)
        return out, res_out
    return rmsnorm_res4
