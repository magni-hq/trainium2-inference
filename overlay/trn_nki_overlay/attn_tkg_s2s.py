"""HWDGE SBUF->SBUF K-load patches for nkilib.core.attention.attention_tkg._compute_qk_matmul.

1. BF16 (`attn_tkg_kload=s2s` / `s2s_tj<4|8>_vs<1|2|4>`):
   Stock nkilib loads K_prior on non-swapped BF16 block-KV decode (Qwen3-8B TP8, Qwen3-32B TP32,
   Llama-3.3-70B TP32/64; s_active * q_head <= 4) via indirect nisa.dma_transpose(..., dge_mode=swdge),
   pinning Gpsimd at ~40-65% while DMA sits at ~13-21%.
   Replaces only that SWDGE indirect transpose with HWDGE natural indirect dma_copy(oob_mode=skip) +
   HWDGE SBUF->SBUF dma_transpose.
   Strictly guarded to the silicon-verified win regime (w3/w3s2/w3b 325/325 ok on Trainium2,
   1.17-1.33x vs stock): BF16 block-KV d_head=128 LNC1 non-row-tiled single-fold shapes with
   `block_len == 32`, `fa_tile_s_prior == 4096`, `num_folds_this_tile == 1`, and `bs >= 8`.

2. FP8 E4M3 KV (`attn_tkg_kload=fp8_s2s` / `fp8_s2s_tj<4|8>_vs<1|2|4>`):
   Stock nkilib on unpacked FP8 E4M3 block-KV (`use_dma_transpose=False`)
   loads FP8 K -> BF16 `k_loaded`, then runs 32x/fold PE `nc_transpose` + `tensor_copy` back to
   `float8_e4m3`, making stock FP8 KV ~2.7x slower than BF16 at S=8192.
   Allocating `k_sb` as `nl.bfloat16` (exact: every float8_e4m3 value is exact in bfloat16) and
   replacing the 32x PE transpose loop with HWDGE `dma_copy` (optional `vsplit`) + HWDGE SBUF->SBUF
   `dma_transpose` (`tj` tokens/call) is bit-exact in BIRSim (`0.00e+00` diff across B=1..128) and
   eliminates the PE transpose bottleneck.
   Strictly guarded to the silicon-verified win regime (w4 60/60 ok on Trainium2, 1.17-2.40x vs
   stock across S=4096/8192 B=1..32; S=1024 resized block_len=8 excluded where vsplit=4 regresses):
   LNC1 unpacked FP8 E4M3 block-KV (`is_fp8_kv`, `not fp8_packed`, `not use_dma_transpose`,
   `k_prior_load_type == nl.bfloat16`, `d_head == 128`, `n_d_tiles == 1`, `qk_row_tile_factor == 1`,
   `block_len == 32`).

Every shape outside the selected variant's strict gate executes nkilib's original path unchanged.
"""
import inspect
import re

DEFAULT_TJ = 8
DEFAULT_VSPLIT = 4
VALID_TJ = (4, 8)
VALID_VSPLIT = (1, 2, 4)

_VARIANT_RE = re.compile(r"^s2s(?:_tj(\d+)_vs(\d+))?$")
_KLOAD_RE = re.compile(r"^(s2s|fp8_s2s)(?:_tj(\d+)_vs(\d+))?$")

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

_TARGET_FP8_SBUF = """    sbuf_usage_per_batch = fa_tile_s_prior * sizeinbytes(k_prior.dtype)"""

_TARGET_FP8_DTYPE = """    _k_sb_dtype = atp.kv_e4m3_tile_dtype if atp.is_fp8_kv else k_prior.dtype"""

_TARGET_FP8_PE = """                    nisa.dma_copy(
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


def parse_kload_variant(variant: str) -> tuple[str, int, int]:
    """Parse 's2s[_tj<T>_vs<V>]' or 'fp8_s2s[_tj<T>_vs<V>]' into (kind, tj, vsplit)."""
    m = _KLOAD_RE.match(variant)
    if not m:
        raise ValueError(
            f"unsupported attn_tkg_kload variant {variant!r} "
            "(expected 's2s' or 'fp8_s2s', optionally with '_tj<4|8>_vs<1|2|4>')"
        )
    kind = m.group(1)
    if m.group(2) is None:
        return kind, DEFAULT_TJ, DEFAULT_VSPLIT
    tj, vsplit = int(m.group(2)), int(m.group(3))
    if tj not in VALID_TJ or vsplit not in VALID_VSPLIT:
        raise ValueError(
            f"unsupported attn_tkg_kload params tj={tj}, vsplit={vsplit} "
            f"(valid tj={VALID_TJ}, vsplit={VALID_VSPLIT})"
        )
    return kind, tj, vsplit


def parse_s2s_variant(variant: str) -> tuple[int, int]:
    """Parse BF16 's2s' or 's2s_tj<T>_vs<V>' into (tj, vsplit); raises ValueError on unknown spec."""
    m = _VARIANT_RE.match(variant)
    if not m:
        raise ValueError(f"unsupported attn_tkg_kload variant {variant!r} (expected 's2s' or 's2s_tj<4|8>_vs<1|2|4>')")
    if m.group(1) is None:
        return DEFAULT_TJ, DEFAULT_VSPLIT
    tj, vsplit = int(m.group(1)), int(m.group(2))
    if tj not in VALID_TJ or vsplit not in VALID_VSPLIT:
        raise ValueError(
            f"unsupported attn_tkg_kload params tj={tj}, vsplit={vsplit} "
            f"(valid tj={VALID_TJ}, vsplit={VALID_VSPLIT})"
        )
    return tj, vsplit


def build_s2s_compute_qk(tkg_mod, tj: int = DEFAULT_TJ, vsplit: int = DEFAULT_VSPLIT):
    """Build a patched _compute_qk_matmul bound to tkg_mod's globals."""
    if tj not in VALID_TJ or vsplit not in VALID_VSPLIT:
        raise ValueError(f"unsupported params tj={tj}, vsplit={vsplit}")
    orig = getattr(tkg_mod, "_trn_nki_orig_compute_qk_matmul", tkg_mod._compute_qk_matmul)
    orig_src = inspect.getsource(orig)
    if _TARGET_CAP not in orig_src:
        raise RuntimeError("trn_nki_overlay: attention_tkg._compute_qk_matmul cap anchor missing")
    if _TARGET_DMA not in orig_src:
        raise RuntimeError("trn_nki_overlay: attention_tkg._compute_qk_matmul dma anchor missing")

    repl_cap = f"""        _use_s2s_k = (
            atp.is_block_kv
            and atp.use_dma_transpose
            and (not cfg.fp8_packed)
            and (not atp.is_fp8_kv)
            and atp.qk_row_tile_factor == 1
            and cfg.d_head == 128
            and TC.p_max == 128
            and atp.n_prgs == 1
            and (atp.k_prior_load_type == nl.bfloat16)
            and (_k_sb_dtype == nl.bfloat16)
            and (atp.block_len == 32)
            and (fa_tile_s_prior == 4096)
            and (num_folds_this_tile == 1)
            and (atp.bs >= 8)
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

    patched_src = orig_src.replace(_TARGET_CAP, repl_cap, 1).replace(_TARGET_DMA, repl_dma, 1)
    if patched_src == orig_src:
        raise RuntimeError("trn_nki_overlay: attention_tkg._compute_qk_matmul replacement produced no change")
    ns = dict(tkg_mod.__dict__)
    exec(compile(patched_src, f"<trn_nki_s2s_compute_qk_tj{tj}_vs{vsplit}>", "exec"), ns)
    fn = ns["_compute_qk_matmul"]
    fn._trn_nki_s2s_params = (tj, vsplit)
    return fn


def build_fp8_s2s_compute_qk(tkg_mod, tj: int = DEFAULT_TJ, vsplit: int = DEFAULT_VSPLIT):
    """Build a patched _compute_qk_matmul replacing the FP8-KV PE nc_transpose path with HWDGE SBUF->SBUF dma_transpose."""
    if tj not in VALID_TJ or vsplit not in VALID_VSPLIT:
        raise ValueError(f"unsupported params tj={tj}, vsplit={vsplit}")
    orig = getattr(tkg_mod, "_trn_nki_orig_compute_qk_matmul", tkg_mod._compute_qk_matmul)
    orig_src = inspect.getsource(orig)
    if _TARGET_FP8_SBUF not in orig_src:
        raise RuntimeError("trn_nki_overlay: attention_tkg._compute_qk_matmul fp8 sbuf anchor missing")
    if _TARGET_FP8_DTYPE not in orig_src:
        raise RuntimeError("trn_nki_overlay: attention_tkg._compute_qk_matmul fp8 dtype anchor missing")
    if _TARGET_FP8_PE not in orig_src:
        raise RuntimeError("trn_nki_overlay: attention_tkg._compute_qk_matmul fp8 pe anchor missing")

    repl_sbuf = f"""    _use_fp8_s2s_k = (
        atp.is_block_kv
        and (not atp.use_dma_transpose)
        and atp.is_fp8_kv
        and (not cfg.fp8_packed)
        and (atp.k_prior_load_type == nl.bfloat16)
        and (atp.qk_row_tile_factor == 1)
        and cfg.d_head == 128
        and TC.p_max == 128
        and atp.n_d_tiles == 1
        and atp.d_tile_size == 128
        and atp.n_prgs == 1
        and (atp.block_len == 32)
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
        orig_src.replace(_TARGET_FP8_SBUF, repl_sbuf, 1)
        .replace(_TARGET_FP8_DTYPE, repl_dtype, 1)
        .replace(_TARGET_FP8_PE, repl_pe, 1)
    )
    if patched_src == orig_src:
        raise RuntimeError("trn_nki_overlay: attention_tkg._compute_qk_matmul fp8 replacement produced no change")
    ns = dict(tkg_mod.__dict__)
    exec(compile(patched_src, f"<trn_nki_fp8_s2s_compute_qk_tj{tj}_vs{vsplit}>", "exec"), ns)
    fn = ns["_compute_qk_matmul"]
    fn._trn_nki_s2s_params = ("fp8_s2s", tj, vsplit)
    return fn


def build_kload_compute_qk(tkg_mod, kind: str, tj: int = DEFAULT_TJ, vsplit: int = DEFAULT_VSPLIT):
    """Dispatch to BF16 (`s2s`) or FP8-KV (`fp8_s2s`) _compute_qk_matmul builder."""
    if kind == "s2s":
        return build_s2s_compute_qk(tkg_mod, tj=tj, vsplit=vsplit)
    if kind == "fp8_s2s":
        return build_fp8_s2s_compute_qk(tkg_mod, tj=tj, vsplit=vsplit)
    raise ValueError(f"unsupported attn_tkg_kload kind {kind!r}")
