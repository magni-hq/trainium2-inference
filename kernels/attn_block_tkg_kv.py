"""Candidate for Qwen3 decode attention block (overlay v4 kv_write=inkernel):
nkilib.experimental.transformer.attention_block_tkg with update_cache=True + kv_cache_update_idx (uint32,
0xFFFFFFFF = PAD skip), eliminating the 2x PyTorch index_put_ scatters on every layer (36L Qwen3-8B / 64L Qwen3-32B).
Variants: mask='hbm' (pre-generated cached mask, matching decode_mask_cache=1) and mask='pos' (in-kernel pos_ids mask gen)."""
import math
import os
import sys

import nki
import numpy as np

import attn_block_tkg_kv_stock as _st  # noqa: E402
from nkilib.core.utils.common_types import QuantizationType  # noqa: E402

_abt = _st._abt

D, BLK, EPS, LNC, TOL, SHAPES, traffic = _st.D, _st.BLK, _st.EPS, _st.LNC, _st.TOL, _st.SHAPES, _st.traffic
PAD_SLOT = np.uint32(0xFFFFFFFF)
VARIANTS = [dict(upd=True)]


def make(upd=True):
    @nki.jit
    def attn_block_tkg_kv(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache,
                          attention_mask, W_out, kv_cache_update_idx):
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
    return attn_block_tkg_kv


def inputs(s, rng):
    d = _st._common_inputs(s, rng)
    B = s["B"]
    NB = d["K_cache"].shape[0]
    slots = np.array([(NB - B + b) * BLK + (b % BLK) for b in range(B)], dtype=np.uint32)
    if B >= 8:
        slots[-1] = PAD_SLOT  # exercise uint32_max PAD skip on hardware
    d["kv_cache_update_idx"] = slots.reshape(B, 1)
    return d


def reference(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache,
              attention_mask, W_out, kv_cache_update_idx):
    out, k_out, v_out = _st._core_ref(X, W_qkv, w_q, w_k, cos, sin, active_blocks_table, K_cache, V_cache, W_out)
    kc = K_cache.astype(np.float32).copy()
    vc = V_cache.astype(np.float32).copy()
    B = X.shape[0]
    for b in range(B):
        slot = int(kv_cache_update_idx[b, 0])
        if slot != int(PAD_SLOT):
            blk, pos = divmod(slot, BLK)
            kc[blk, 0, pos, :] = k_out[:, b, 0]
            vc[blk, 0, pos, :] = v_out[b, 0, 0, :]
    return out, kc, vc
