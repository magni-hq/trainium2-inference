"""Stock baseline for fused attention_block_tkg K-load optimization (wave-3):
nkilib.experimental.transformer.attention_block_tkg with update_cache=True + stock SWDGE indirect
dma_transpose in nkilib.core.attention.attention_tkg._compute_qk_matmul.
Paired with attn_block_tkg_s2s (HWDGE natural dma_copy + HWDGE SBUF->SBUF dma_transpose)."""
import math

import nki
import numpy as np

import attn_block_tkg_kv as _kv
import attn_block_tkg_kv_stock as _st
import nkilib.core.attention.attention_tkg as _tkg
from nkilib.core.utils.common_types import QuantizationType

_ORIG_COMPUTE_QK = getattr(_tkg, "_trn_nki_orig_compute_qk_matmul", _tkg._compute_qk_matmul)
if not hasattr(_tkg, "_trn_nki_orig_compute_qk_matmul"):
    _tkg._trn_nki_orig_compute_qk_matmul = _ORIG_COMPUTE_QK

_abt = _st._abt
D, BLK, EPS, LNC, TOL, traffic = _st.D, _st.BLK, _st.EPS, _st.LNC, _st.TOL, _st.traffic
PAD_SLOT = _kv.PAD_SLOT

SHAPES = (
    # Qwen3-8B TP8 (H=4096, HQ=4)
    [dict(B=b, S=1024, H=4096, HQ=4) for b in (1, 8, 32)]
    + [dict(B=b, S=2048, H=4096, HQ=4) for b in (8, 32, 64)]
    + [dict(B=b, S=4096, H=4096, HQ=4) for b in (1, 8, 32, 64)]
    + [dict(B=b, S=8192, H=4096, HQ=4) for b in (8, 32, 64)]
    # Qwen3-32B TP32 (H=5120, HQ=2)
    + [dict(B=b, S=4096, H=5120, HQ=2) for b in (8, 32, 64, 128)]
    + [dict(B=b, S=8192, H=5120, HQ=2) for b in (8, 32)]
    # Llama-3.3-70B TP32 (H=8192, HQ=2)
    + [dict(B=b, S=4096, H=8192, HQ=2) for b in (8, 32, 64)]
    + [dict(B=b, S=8192, H=8192, HQ=2) for b in (8, 32)]
)

VARIANTS = [dict(kload="swdge")]


def make(kload="swdge"):
    _tkg._compute_qk_matmul = _ORIG_COMPUTE_QK

    @nki.jit
    def attn_block_tkg_s2s_stock(
        X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache,
        attention_mask, W_out, kv_cache_update_idx,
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
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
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

    return attn_block_tkg_s2s_stock


inputs = _kv.inputs
reference = _kv.reference
