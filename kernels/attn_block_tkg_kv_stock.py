"""Stock baseline for Qwen3 decode attention block (vllm_neuron/model/qwen3/model.py:524):
nkilib.experimental.transformer.attention_block_tkg with update_cache=False (stock Qwen3 does 2 separate
torch index_put_ KV cache scatters after this kernel; paired with attn_block_tkg_kv update_cache=True).
Shapes: Qwen3-8B TP8 (H=4096, HQ=4, HKV=1, D=128) and Qwen3-32B TP32 (H=5120, HQ=2, HKV=1, D=128)."""
import math
import os
import sys

import ml_dtypes as _mld
import nki
import numpy as np

import types

_REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ref")
if _REF not in sys.path:
    sys.path.insert(0, _REF)
# nkilib/experimental/transformer/__init__.py eagerly imports transformer_tkg_torch (needs torch),
# which the CPU nki venv intentionally omits. Pre-register the namespace package so attention_block_tkg
# loads cleanly with or without torch.
if "nkilib.experimental.transformer" not in sys.modules:
    import nkilib.experimental  # noqa: F401, E402
    _pkg = types.ModuleType("nkilib.experimental.transformer")
    _pkg.__path__ = [os.path.join(_REF, "nkilib", "experimental", "transformer")]
    sys.modules["nkilib.experimental.transformer"] = _pkg

from nkilib.core.attention.attention_tkg_utils import is_qk_swapped  # noqa: E402
from nkilib.core.utils.common_types import QuantizationType  # noqa: E402
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg as _abt  # noqa: E402

D = 128
BLK = 32
EPS = 1e-6
LNC = 1
TOL = dict(rel=3e-2)

SHAPES = [
    dict(B=b, S=s, H=h, HQ=hq)
    for (h, hq) in ((4096, 4), (5120, 2))
    for s in (1024, 4096)
    for b in (1, 8, 32)
]
VARIANTS = [dict(upd=False)]


def _swap(s):
    return bool(is_qk_swapped(
        bs=s["B"], q_head=s["HQ"], d_head=D, s_active=1, curr_sprior=s["S"],
        lnc=LNC, p_max=128, is_block_kv=True, is_2byte_kv=True, fp8_packed=False, fuse_rope=False,
    ))


def make(upd=False):
    @nki.jit
    def attn_block_tkg_kv_stock(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache, attention_mask, W_out):
        H = X.shape[2]
        return _abt(
            X=X,
            X_hidden_dim_actual=H,
            rmsnorm_X_enabled=False,
            rmsnorm_X_eps=None,
            rmsnorm_X_gamma=None,
            W_qkv=W_qkv,
            bias_qkv=None,
            quantization_type_qkv=QuantizationType.NONE,
            weight_dequant_scale_qkv=None,
            input_dequant_scale_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=EPS,
            rmsnorm_QK_pre_rope_W_Q=w_q,
            rmsnorm_QK_pre_rope_W_K=w_k,
            cos=cos,
            sin=sin,
            rope_contiguous_layout=True,
            rmsnorm_QK_post_rope_enabled=False,
            rmsnorm_QK_post_rope_eps=EPS,
            rmsnorm_QK_post_rope_W_Q=None,
            rmsnorm_QK_post_rope_W_K=None,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=K_cache,
            V_cache=V_cache,
            attention_mask=attention_mask,
            sink=None,
            update_cache=False,
            kv_cache_update_idx=None,
            W_out=W_out,
            bias_out=None,
            quantization_type_out=QuantizationType.NONE,
            weight_dequant_scale_out=None,
            input_dequant_scale_out=None,
            transposed_out=False,
            out_in_sb=False,
            softmax_scale=1.0 / math.sqrt(D),
            enable_fa_s_prior_tiling=True,
        )
    return attn_block_tkg_kv_stock


def _common_inputs(s, rng):
    bf = _mld.bfloat16
    B, S, H, HQ = s["B"], s["S"], s["H"], s["HQ"]
    MB = S // BLK
    NB = max(256, MB + B + 4)
    # Keep write blocks [NB-B .. NB-1] strictly disjoint from prior read blocks [0 .. NB-B-1]
    avail = NB - B
    tbl = np.stack([rng.permutation(avail)[:MB] for _ in range(B)], axis=0).astype(np.int32)
    angles = rng.uniform(-math.pi, math.pi, (D // 2, B, 1)).astype(np.float32)
    mask_shape = (B, HQ, 1, S) if _swap(s) else (S, B, HQ, 1)
    # All prior positions 0..S-1 valid -> uniform all-1s mask (invariant to block-folding layout)
    mask = np.ones(mask_shape, dtype=np.uint8)
    return dict(
        X=(0.2 * rng.standard_normal((B, 1, H))).astype(bf),
        W_qkv=(0.05 * rng.standard_normal((H, (HQ + 2) * D))).astype(bf),
        w_q=(1.0 + 0.1 * rng.standard_normal((1, D))).astype(bf),
        w_k=(1.0 + 0.1 * rng.standard_normal((1, D))).astype(bf),
        cos=np.cos(angles).astype(bf),
        sin=np.sin(angles).astype(bf),
        active_blocks_table=tbl,
        K_cache=(0.2 * rng.standard_normal((NB, 1, BLK, D))).astype(bf),
        V_cache=(0.2 * rng.standard_normal((NB, 1, BLK, D))).astype(bf),
        attention_mask=mask,
        W_out=(0.05 * rng.standard_normal((HQ * D, H))).astype(bf),
    )


def inputs(s, rng):
    return _common_inputs(s, rng)


def _rmsnorm(x, w):
    x32 = x.astype(np.float32)
    r = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + EPS)
    return x32 * r * w.astype(np.float32)


def _rope_contig(x, cos, sin):
    # x: [B, n_heads, D], cos/sin: [D//2, B, 1] -> [B, 1, D//2]
    c = cos.astype(np.float32).transpose(1, 2, 0)
    sn = sin.astype(np.float32).transpose(1, 2, 0)
    x1, x2 = x[..., : D // 2], x[..., D // 2 :]
    return np.concatenate([x1 * c - x2 * sn, x2 * c + x1 * sn], axis=-1)


def _core_ref(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache, W_out):
    B, _, H = X.shape
    HQ = W_out.shape[0] // D
    qkv = X.reshape(B, H).astype(np.float32) @ W_qkv.astype(np.float32)  # [B, (HQ+2)*D]
    q = qkv[:, : HQ * D].reshape(B, HQ, D)
    k = qkv[:, HQ * D : (HQ + 1) * D].reshape(B, 1, D)
    v = qkv[:, (HQ + 1) * D :].reshape(B, 1, D)
    q = _rope_contig(_rmsnorm(q, w_q.reshape(1, 1, D)), cos, sin)  # [B, HQ, D]
    k = _rope_contig(_rmsnorm(k, w_k.reshape(1, 1, D)), cos, sin)  # [B, 1, D]
    # Gather prior KV: [B, MB, BLK, D] -> [B, S, D]
    kc = K_cache[:, 0, :, :].astype(np.float32)  # [NB, BLK, D]
    vc = V_cache[:, 0, :, :].astype(np.float32)
    kp = kc[active_blocks_table].reshape(B, -1, D)
    vp = vc[active_blocks_table].reshape(B, -1, D)
    # With pre-generated mask and no active_attention_mask, attention_tkg overwrites the last
    # prior slot with the active token (same as vllm-neuron's decode call path).
    ka = np.concatenate([kp[:, :-1, :], k], axis=1)  # [B, S, D]
    va = np.concatenate([vp[:, :-1, :], v], axis=1)
    scores = np.einsum("bhd,bsd->bhs", q, ka) * (1.0 / math.sqrt(D))
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    attn = np.einsum("bhs,bsd->bhd", probs, va)  # [B, HQ, D]
    out = attn.reshape(B, HQ * D) @ W_out.astype(np.float32)  # [B*1, H]
    # K_out: [D, B, 1], V_out: [B, 1, 1, D]
    k_out = k[:, 0, :].T.reshape(D, B, 1)
    v_out = v.reshape(B, 1, 1, D)
    return out, k_out, v_out


def reference(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache, attention_mask, W_out):
    return _core_ref(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache, W_out)


def traffic(s):
    B, S, H, HQ = s["B"], s["S"], s["H"], s["HQ"]
    w_bytes = (H * (HQ + 2) * D + HQ * D * H) * 2
    kv_bytes = B * S * D * 2 * 2
    act_bytes = B * H * 2 * 2
    flops = 2 * B * H * (HQ + 2) * D + 2 * B * HQ * D * H + 4 * B * HQ * S * D
    return w_bytes + kv_bytes + act_bytes, flops
