"""Candidate for FP8-KV fused attention_block_tkg K-load optimization (wave-4):
replaces the 32x/fold PE nc_transpose + tensor_copy(bf16->fp8) path in
nkilib.core.attention.attention_tkg._compute_qk_matmul (lines 2743-2820) with:
  1. k_sb allocated as nl.bfloat16 (exact: every float8_e4m3fn value is exact in bfloat16;
     updates sbuf_usage_per_batch before _get_safe_batch_interleave_degree).
  2. Indirect HWDGE dma_copy from FP8 HBM -> BF16 k_loaded (optional vsplit) +
     (block_len // tj) HWDGE SBUF->SBUF dma_transpose directly into k_sb.
Bit-exact (0.00e+00 BIRSim diff vs stock) across all FP8-KV block-KV shapes (S=1024/4096/8192)."""
import inspect
import math

import nki

import attn_block_tkg_fp8_s2s_stock as _st
import nkilib.core.attention.attention_tkg as _tkg
from nkilib.core.utils.common_types import QuantizationType

_ORIG_COMPUTE_QK = _st._ORIG_COMPUTE_QK
_ORIG_SRC = inspect.getsource(_ORIG_COMPUTE_QK)

_TARGET_SBUF = """    sbuf_usage_per_batch = fa_tile_s_prior * sizeinbytes(k_prior.dtype)"""

_TARGET_DTYPE = """    _k_sb_dtype = atp.kv_e4m3_tile_dtype if atp.is_fp8_kv else k_prior.dtype"""

_TARGET_PE = """                    nisa.dma_copy(
                        dst=k_loaded,
                        # TODO: Port to NkiTensor once dynamic vector_offset is supported
                        src=bufs.k_prior_reshaped.ap(
                            [
                                [atp.block_len * cfg.d_head, TC.p_max],
                                [1, atp.block_len * cfg.d_head],
                            ],
                            offset=0,
                            vector_offset=cur_blks,
                            indirect_dim=0,
                        ),
                        oob_mode=nisa.oob_mode.skip,
                        name=f"k_prior_block_load_indirect_fa{fa_ctx.fa_tile_idx}_b{i_b}_f{i_fold}_bt{btc.batch_tile_idx}",
                    )

                    # Transpose to [d_tile_size, blk_len * 128blks] per d_tile
                    # Explicitly group transposes that can share a single psum bank to allow compiler to fuse to a 1024-free-dim PSUM.
                    transpose_grp_size = min(
                        8, atp.block_len
                    )  # FIXME: parameterize this value 8 to psum free_dim size // data size
                    kernel_assert(
                        atp.block_len % transpose_grp_size == 0,
                        (
                            "Internal error: If block length is greater than 8, then it needs to be a multiple of 8 to allow tiling transpose. "
                            f"Instead got block length of {atp.block_len}."
                        ),
                    )
                    num_transpose_grps = atp.block_len // transpose_grp_size
                    for tp_grp_i in range(num_transpose_grps):
                        for tp_j_in_grp in range(transpose_grp_size):
                            blk_len_i = tp_grp_i * transpose_grp_size + tp_j_in_grp
                            for i_d in range(atp.n_d_tiles):
                                d_src_offset = blk_len_i * cfg.d_head + i_d * atp.d_tile_size
                                tp_psum = nl.ndarray(
                                    (atp.d_tile_size, TC.p_max),
                                    dtype=atp.k_prior_load_type,
                                    buffer=nl.psum,
                                    address=None
                                    if sbm.is_auto_alloc()
                                    else (
                                        0,
                                        (tp_j_in_grp % per_batch_interleave_degree) * TC.psum_f_max_bytes,
                                    ),
                                )
                                nisa.nc_transpose(
                                    tp_psum,
                                    k_loaded[:, nl.ds(d_src_offset, atp.d_tile_size)],
                                )

                                # Balance psum->sbuf copies across vector and scalar engines
                                cur_idx = i_fold_rel * atp.block_len + blk_len_i
                                k_sb_offset = i_d * fa_tile_s_prior + cur_idx * TC.p_max
                                if cur_idx % 2 == 0:
                                    engine = nisa.vector_engine
                                else:
                                    engine = nisa.scalar_engine

                                nisa.tensor_copy(k_sb[:, k_sb_offset : k_sb_offset + TC.p_max], tp_psum, engine=engine)"""

assert _TARGET_SBUF in _ORIG_SRC, "attention_tkg._compute_qk_matmul sbuf anchor missing"
assert _TARGET_DTYPE in _ORIG_SRC, "attention_tkg._compute_qk_matmul dtype anchor missing"
assert _TARGET_PE in _ORIG_SRC, "attention_tkg._compute_qk_matmul pe anchor missing"

_PATCH_CACHE = {}


def build_fp8_s2s_compute_qk(tj=8, vsplit=1):
    key = (int(tj), int(vsplit))
    if key in _PATCH_CACHE:
        return _PATCH_CACHE[key]

    repl_sbuf = f"""    _use_fp8_s2s_k = (
        atp.is_block_kv
        and (not atp.use_dma_transpose)
        and atp.is_fp8_kv
        and (not cfg.fp8_packed)
        and (atp.k_prior_load_type == nl.bfloat16)
        and cfg.d_head == 128
        and TC.p_max == 128
        and atp.n_d_tiles == 1
        and atp.d_tile_size == 128
        and (atp.block_len % {tj} == 0)
        and (atp.block_len % {vsplit} == 0)
    )
    sbuf_usage_per_batch = fa_tile_s_prior * (2 if _use_fp8_s2s_k else sizeinbytes(k_prior.dtype))"""

    repl_dtype = """    _k_sb_dtype = nl.bfloat16 if _use_fp8_s2s_k else (atp.kv_e4m3_tile_dtype if atp.is_fp8_kv else k_prior.dtype)"""

    repl_pe = f"""                    if _use_fp8_s2s_k:
                        _js = atp.block_len // {vsplit}
                        for _vs in range({vsplit}):
                            nisa.dma_copy(
                                dst=k_loaded[:, _vs * _js * 128 : (_vs + 1) * _js * 128],
                                src=bufs.k_prior_reshaped.ap(
                                    [[atp.block_len * 128, 128], [1, _js * 128]],
                                    offset=_vs * _js * 128,
                                    vector_offset=cur_blks,
                                    indirect_dim=0,
                                ),
                                oob_mode=nisa.oob_mode.skip,
                            )
                        _k_sb_free = fa_tile_s_prior
                        _fold_off = i_fold_rel * atp.block_len * 128
                        for _j0 in range(0, atp.block_len, {tj}):
                            nisa.dma_transpose(
                                dst=k_sb.ap(
                                    [[_k_sb_free, 128], [16, 8], [128, {tj}], [1, 16]],
                                    offset=_fold_off + _j0 * 128,
                                ),
                                src=k_loaded.ap(
                                    [[atp.block_len * 128, 16], [16 * atp.block_len * 128, 8], [128, {tj}], [1, 128]],
                                    offset=_j0 * 128,
                                    partition_axes=[0, 1],
                                ),
                                axes=(3, 1, 2, 0),
                                dge_mode=nisa.dge_mode.hwdge,
                            )
                    else:
                        nisa.dma_copy(
                            dst=k_loaded,
                            src=bufs.k_prior_reshaped.ap(
                                [
                                    [atp.block_len * cfg.d_head, TC.p_max],
                                    [1, atp.block_len * cfg.d_head],
                                ],
                                offset=0,
                                vector_offset=cur_blks,
                                indirect_dim=0,
                            ),
                            oob_mode=nisa.oob_mode.skip,
                            name=f"k_prior_block_load_indirect_fa{{fa_ctx.fa_tile_idx}}_b{{i_b}}_f{{i_fold}}_bt{{btc.batch_tile_idx}}",
                        )
                        transpose_grp_size = min(8, atp.block_len)
                        kernel_assert(
                            atp.block_len % transpose_grp_size == 0,
                            (
                                "Internal error: If block length is greater than 8, then it needs to be a multiple of 8 to allow tiling transpose. "
                                f"Instead got block length of {{atp.block_len}}."
                            ),
                        )
                        num_transpose_grps = atp.block_len // transpose_grp_size
                        for tp_grp_i in range(num_transpose_grps):
                            for tp_j_in_grp in range(transpose_grp_size):
                                blk_len_i = tp_grp_i * transpose_grp_size + tp_j_in_grp
                                for i_d in range(atp.n_d_tiles):
                                    d_src_offset = blk_len_i * cfg.d_head + i_d * atp.d_tile_size
                                    tp_psum = nl.ndarray(
                                        (atp.d_tile_size, TC.p_max),
                                        dtype=atp.k_prior_load_type,
                                        buffer=nl.psum,
                                        address=None
                                        if sbm.is_auto_alloc()
                                        else (
                                            0,
                                            (tp_j_in_grp % per_batch_interleave_degree) * TC.psum_f_max_bytes,
                                        ),
                                    )
                                    nisa.nc_transpose(
                                        tp_psum,
                                        k_loaded[:, nl.ds(d_src_offset, atp.d_tile_size)],
                                    )
                                    cur_idx = i_fold_rel * atp.block_len + blk_len_i
                                    k_sb_offset = i_d * fa_tile_s_prior + cur_idx * TC.p_max
                                    if cur_idx % 2 == 0:
                                        engine = nisa.vector_engine
                                    else:
                                        engine = nisa.scalar_engine
                                    nisa.tensor_copy(k_sb[:, k_sb_offset : k_sb_offset + TC.p_max], tp_psum, engine=engine)"""

    patched_src = (
        _ORIG_SRC.replace(_TARGET_SBUF, repl_sbuf, 1)
        .replace(_TARGET_DTYPE, repl_dtype, 1)
        .replace(_TARGET_PE, repl_pe, 1)
    )
    assert patched_src != _ORIG_SRC
    ns = dict(_tkg.__dict__)
    exec(compile(patched_src, f"<trn_nki_fp8_s2s_compute_qk_tj{tj}_vs{vsplit}>", "exec"), ns)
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
    dict(tj=4, vsplit=1),
]


def make(tj=8, vsplit=1):
    _tkg._compute_qk_matmul = build_fp8_s2s_compute_qk(tj=tj, vsplit=vsplit)

    @nki.jit
    def attn_block_tkg_fp8_s2s(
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

    return attn_block_tkg_fp8_s2s
