"""Stock baseline for FP8-KV fused attention_block_tkg K-load optimization (wave-4):
nkilib.experimental.transformer.attention_block_tkg with float8_e4m3fn K/V cache, update_cache=False
(matching vLLM Neuron's qwen3/model.py with an FP8 KV cache), hitting stock's PE nc_transpose path
(attention_tkg.py:2743-2820, use_dma_transpose=False, 32x PE nc_transpose + tensor_copy per fold).
Paired with attn_block_tkg_fp8_s2s (BF16 k_sb + HWDGE SBUF->SBUF dma_transpose)."""
import math

import ml_dtypes as _mld
import nki
import numpy as np

import attn_block_tkg_kv_stock as _st
import nkilib.core.attention.attention_tkg as _tkg
from nkilib.core.attention.attention_tkg_utils import is_qk_swapped
from nkilib.core.utils.common_types import QuantizationType

_ORIG_COMPUTE_QK = getattr(_tkg, "_trn_nki_orig_compute_qk_matmul", _tkg._compute_qk_matmul)
if not hasattr(_tkg, "_trn_nki_orig_compute_qk_matmul"):
    _tkg._trn_nki_orig_compute_qk_matmul = _ORIG_COMPUTE_QK

_abt = _st._abt
D, BLK, EPS, LNC, TOL = _st.D, _st.BLK, _st.EPS, 1, dict(rel=0.15)

SHAPES = [
    dict(B=b, S=s, H=4096, HQ=4)
    for s in (1024, 4096, 8192)
    for b in (1, 8, 16, 32)
]
VARIANTS = [dict(kload="pe_fp8")]


def make(kload="pe_fp8"):
    _tkg._compute_qk_matmul = _ORIG_COMPUTE_QK

    @nki.jit
    def attn_block_tkg_fp8_s2s_stock(
        X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache,
        attention_mask, W_out, k_scale, v_scale,
    ):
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
            k_scale=k_scale,
            v_scale=v_scale,
        )

    return attn_block_tkg_fp8_s2s_stock


def inputs(s, rng):
    d = _st._common_inputs(s, rng)
    fp8 = _mld.float8_e4m3
    bf = _mld.bfloat16
    swapped = bool(is_qk_swapped(
        bs=s["B"], q_head=s["HQ"], d_head=D, s_active=1, curr_sprior=s["S"],
        lnc=LNC, p_max=128, is_block_kv=True, is_2byte_kv=False, fp8_packed=False, fuse_rope=False,
    ))
    mask_shape = (s["B"], s["HQ"], 1, s["S"]) if swapped else (s["S"], s["B"], s["HQ"], 1)
    d["attention_mask"] = np.ones(mask_shape, dtype=np.uint8)
    d["K_cache"] = d["K_cache"].astype(np.float32).astype(fp8)
    d["V_cache"] = d["V_cache"].astype(np.float32).astype(fp8)
    d["k_scale"] = np.ones((1, 1), dtype=bf)
    d["v_scale"] = np.ones((1, 1), dtype=bf)
    return d


def reference(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache, attention_mask, W_out, k_scale, v_scale):
    out, k_out, v_out = _st._core_ref(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache, W_out)
    fp8 = _mld.float8_e4m3
    return out, k_out.astype(fp8).astype(np.float32), v_out.astype(fp8).astype(np.float32)


def traffic(s):
    B, S, H, HQ = s["B"], s["S"], s["H"], s["HQ"]
    w_bytes = (H * (HQ + 2) * D + HQ * D * H) * 2
    kv_bytes = B * S * D * 2 * 1  # FP8 KV = 1 B/elem
    act_bytes = B * H * 2 * 2
    flops = 2 * B * H * (HQ + 2) * D + 2 * B * HQ * D * H + 4 * B * HQ * S * D
    return w_bytes + kv_bytes + act_bytes, flops
