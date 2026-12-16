"""Candidate for fused attention_block_tkg K-load optimization (wave-3):
replaces SWDGE indirect dma_transpose in nkilib.core.attention.attention_tkg._compute_qk_matmul
with HWDGE natural indirect dma_copy (oob_mode.skip, optional vsplit) + HWDGE SBUF->SBUF
dma_transpose (chunks of tj tokens across 8x16 partition blocks).
Bit-exact (0.00e+00 BIRSim diff vs stock) across BF16 block-KV d_head=128 non-swapped shapes
(Qwen3-8B TP8, Qwen3-32B TP32, Llama-3.3-70B TP32)."""
import inspect
import math

import nki

import attn_block_tkg_s2s_stock as _st
import nkilib.core.attention.attention_tkg as _tkg
from nkilib.core.utils.common_types import QuantizationType

_ORIG_COMPUTE_QK = _st._ORIG_COMPUTE_QK
_ORIG_SRC = inspect.getsource(_ORIG_COMPUTE_QK)

_TARGET_CAP = """        k_dma_batch_cap = 64 if nisa.get_nc_version() >= nisa.nc_version.gen4 else 32
        k_dma_batch_n_folds, k_dma_batch_n_batches = _compute_dma_batch_params(
            num_folds_this_tile, atp.bs, k_block_len_dma, cap=k_dma_batch_cap, sbm=sbm
        )"""

_TARGET_DMA = """                    # Note: indirect dma_transpose requires src to be a 4-d tile
                    nisa.dma_transpose(
                        dst=(
                            (k_sb)
                            .slice(1, start=dst_start, end=dst_end)
                            .reshape_dim(1, (k_block_len_row_tiled, k_dma_batch_size * TC.p_max))
                            .expand_dim(1)
                        ),
                        # TODO: Port to NkiTensor once dynamic vector_offset is supported
                        src=k_prior_4d.ap(
                            [
                                [
                                    k_block_len_row_tiled * cfg.d_head * atp.qk_row_tile_factor,
                                    TC.p_max * k_dma_batch_size,
                                ],
                                [1, 1],
                                [cfg.d_head * atp.qk_row_tile_factor, k_block_len_row_tiled],
                                [1, cfg.d_head * atp.qk_row_tile_factor],
                            ],
                            offset=0,
                            vector_offset=blks_u32,
                            indirect_dim=0,
                        ),
                        axes=(3, 1, 2, 0),
                        dge_mode=nisa.dge_mode.swdge,
                    )"""

assert _TARGET_CAP in _ORIG_SRC, "attention_tkg._compute_qk_matmul cap anchor missing"
assert _TARGET_DMA in _ORIG_SRC, "attention_tkg._compute_qk_matmul dma anchor missing"

_PATCH_CACHE = {}


def build_s2s_compute_qk(tj=8, vsplit=2):
    key = (int(tj), int(vsplit))
    if key in _PATCH_CACHE:
        return _PATCH_CACHE[key]

    repl_cap = f"""        _use_s2s_k = (
            atp.is_block_kv
            and atp.use_dma_transpose
            and (not cfg.fp8_packed)
            and (not atp.is_fp8_kv)
            and atp.qk_row_tile_factor == 1
            and cfg.d_head == 128
            and TC.p_max == 128
            and (atp.block_len % {tj} == 0)
            and (atp.block_len % {vsplit} == 0)
        )
        if _use_s2s_k:
            k_dma_batch_n_folds, k_dma_batch_n_batches = 1, 1
        else:
            k_dma_batch_cap = 64 if nisa.get_nc_version() >= nisa.nc_version.gen4 else 32
            k_dma_batch_n_folds, k_dma_batch_n_batches = _compute_dma_batch_params(
                num_folds_this_tile, atp.bs, k_block_len_dma, cap=k_dma_batch_cap, sbm=sbm
            )"""

    repl_dma = f"""                    if _use_s2s_k:
                        sbm.open_scope()
                        _k_nat = sbm.alloc_stack(
                            (128, atp.block_len * 128),
                            dtype=atp.k_prior_load_type,
                            buffer=nl.sbuf,
                        )
                        if fa_ctx.dynamic_tile_offset_sbuf is not None:
                            nisa.memset(_k_nat, value=0)
                        _js = atp.block_len // {vsplit}
                        for _vs in range({vsplit}):
                            nisa.dma_copy(
                                dst=_k_nat[:, _vs * _js * 128 : (_vs + 1) * _js * 128],
                                src=bufs.k_prior_reshaped.ap(
                                    [[atp.block_len * 128, 128], [1, _js * 128]],
                                    offset=_vs * _js * 128,
                                    vector_offset=cur_blks,
                                    indirect_dim=0,
                                ),
                                oob_mode=nisa.oob_mode.skip,
                            )
                        _k_sb_free = fa_tile_s_prior
                        for _j0 in range(0, atp.block_len, {tj}):
                            nisa.dma_transpose(
                                dst=k_sb.ap(
                                    [[_k_sb_free, 128], [16, 8], [128, {tj}], [1, 16]],
                                    offset=dst_start + _j0 * 128,
                                ),
                                src=_k_nat.ap(
                                    [[atp.block_len * 128, 16], [16 * atp.block_len * 128, 8], [128, {tj}], [1, 128]],
                                    offset=_j0 * 128,
                                    partition_axes=[0, 1],
                                ),
                                axes=(3, 1, 2, 0),
                                dge_mode=nisa.dge_mode.hwdge,
                            )
                        sbm.close_scope()
                    else:
                        nisa.dma_transpose(
                            dst=(
                                (k_sb)
                                .slice(1, start=dst_start, end=dst_end)
                                .reshape_dim(1, (k_block_len_row_tiled, k_dma_batch_size * TC.p_max))
                                .expand_dim(1)
                            ),
                            src=k_prior_4d.ap(
                                [
                                    [
                                        k_block_len_row_tiled * cfg.d_head * atp.qk_row_tile_factor,
                                        TC.p_max * k_dma_batch_size,
                                    ],
                                    [1, 1],
                                    [cfg.d_head * atp.qk_row_tile_factor, k_block_len_row_tiled],
                                    [1, cfg.d_head * atp.qk_row_tile_factor],
                                ],
                                offset=0,
                                vector_offset=blks_u32,
                                indirect_dim=0,
                            ),
                            axes=(3, 1, 2, 0),
                            dge_mode=nisa.dge_mode.swdge,
                        )"""

    patched_src = _ORIG_SRC.replace(_TARGET_CAP, repl_cap, 1).replace(_TARGET_DMA, repl_dma, 1)
    assert patched_src != _ORIG_SRC
    ns = dict(_tkg.__dict__)
    exec(compile(patched_src, f"<trn_nki_s2s_compute_qk_tj{tj}_vs{vsplit}>", "exec"), ns)
    fn = ns["_compute_qk_matmul"]
    _PATCH_CACHE[key] = fn
    return fn


_abt = _st._abt
D, BLK, EPS, LNC, TOL, SHAPES, traffic = _st.D, _st.BLK, _st.EPS, _st.LNC, _st.TOL, _st.SHAPES, _st.traffic
inputs = _st.inputs
reference = _st.reference

VARIANTS = [
    dict(tj=8, vsplit=1),
    dict(tj=8, vsplit=2),
    dict(tj=8, vsplit=4),
    dict(tj=4, vsplit=2),
]


def make(tj=8, vsplit=2):
    _tkg._compute_qk_matmul = build_s2s_compute_qk(tj=tj, vsplit=vsplit)

    @nki.jit
    def attn_block_tkg_s2s(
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

    return attn_block_tkg_s2s
