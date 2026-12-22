"""trn_nki_overlay: NKI kernels wired into vllm-neuron 0.32.0.1.3.0 at serving time.

Active only when env TRN_NKI_OVERLAY=1 (the .pth next to this package calls install()). Which kernels:
env TRN_NKI_KERNELS, comma list of name=variant, e.g. "rmsnorm_res=v2" or "rmsnorm_res=stock". Unset/empty = no patch.

mlp_cte_gate=relax: vllm_neuron.functional.mlp._cte_i_tiles_fit -> always True, so prefill chunks (T > 128) whose
  per-rank intermediate exceeds 8 PSUM banks (Qwen3-8B at TP1/TP2: I 12288 / 6144) run nkilib's mlp CTE kernel
  instead of torch. Evidence (CPU, neuronx-cc 2.29): nkilib mlp auto/CTE at H 4096, I 6144/12288, T 256-1024
  compiles, BIRSim-correct, predicted 93-95 % of roofline (lab results/mlp_cte_probe*.jsonl). On-chip unproven.
  Applies ONLY at the probed shapes in RELAX_ENVELOPE; every other shape keeps vLLM's original gate.

rmsnorm_res: Qwen3DecoderLayer and LlamaDecoderLayer (BF16 path) post-attention `residual + attn_out` then
post_attention_layernorm becomes one fused kernel returning (normed, new_residual).
  v2    : trn-nki fold kernel (rmsnorm_res2_dma, add in DMA) for T <= 64 (H <= 4096) or T <= 32 (H > 4096) with
          128 % T == 0 and H % (128 // T) == 0; nkilib rmsnorm_residual_prefill for every other T.
  v3    : Trainium2 silicon-optimal dispatch (measured w0/w1/w2 on chips 14-15, 1,172/1,172 ok):
          - T <= 16 (128 % T == 0, H % (128 // T) == 0): rmsnorm_res2_vec (fast T==1 memset + add='vec', 1.31-2.21x vs stock);
          - 16 < T <= 64 (T in {32, 64}, H % (128 // T) == 0): rmsnorm_res2_dma (add='dma', 1.30-1.60x vs stock across H=4096/5120/8192);
          - other T / LNC != 1: nkilib rmsnorm_residual_prefill.
  stock : nkilib rmsnorm_residual_prefill for every T (isolates "fusion with the stock kernel" from "my kernel").
  *_all : v2_all | v3_all | stock_all additionally patches Qwen3Model.forward / LlamaModel.forward to fuse
          EVERY inter-layer post-MLP residual add + next-layer input_layernorm AND the final post-MLP residual
          add + backbone norm (doubling fused NKI add+RMSNorms: 72/72 on Qwen3-8B, 128/128 on Qwen3-32B,
          160/160 on Llama-3.3-70B) without fusing input_layernorm into attention_block_tkg QKV (zero #3803
          LongBench drift risk). Guarded to standard BF16 layers (no decode_sp_enabled carry, no FP8 static MLP,
          same attn/mlp DP group); layer 0 input_layernorm stays unchanged.

prefill_gqa=native: Qwen3Attention.forward_prefill (non-APC kv_segment_size=0 path only) skips the redundant
  k/v.repeat_interleave(num_key_value_groups, dim=0) HBM copy before NF.flash_attention when native GQA
  constraints hold (1 <= q_heads <= 16, q_heads % kv_heads == 0, head_dim <= 128). Both nkilib attention_cte
  (0.00e+00 BIRSim diff, 0 ns kernel overhead) and _torch_attention_impl support native GQA directly.

kv_write=inkernel: Qwen3Attention.forward_decode (nkh == 1, head_dim <= 128, BF16 KV cache only; mirrors
  vllm_neuron/model/llama3/model.py:1033-1058). Passes K_cache=self.k_cache, V_cache=self.v_cache,
  update_cache=True, kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32) to NF.attention_decode,
  skipping the two PyTorch index_put_ XLA scatters + K_new/V_new HBM round-trip. CPU BIRSim verified exact
  (0.00e+00 output/K/V diff, PAD -1 -> 0xFFFFFFFF skipped with 0.0e+00 untouched-slot diff).
  Any other shape/dtype (nkh > 1, FP8 KV, d_head > 128) calls vLLM's original forward_decode.

decode_mask_cache=1: Qwen3Attention.forward_decode caches NF.gen_attention_decode_mask in attn_metadata across
  layers (mirrors llama3/model.py:62-68,1006-1020; Qwen3 has no sliding window / hybrid mask geometry). Skipped
  whenever the caller supplies a custom attention_mask (e.g. DFlash). Safe because vllm-neuron constructs a fresh
  attn_metadata dict on every forward step:
    - vllm_neuron/vllm/worker/neuron_model_runner.py:5490,5516 (_build_attention_metadata: attn_metadata = {})
    - vllm_neuron/vllm/worker/neuron_model_runner.py:5713,5753 (_build_warmup_attention_metadata: attn_metadata = {})
    - vllm_neuron/vllm/worker/neuron_model_runner_v2.py:3928-3933 (_build_step_attention_metadata: new dict per graph)
    - vllm_neuron/functional/spec_decode_correction.py:84 (new_attn_metadata = {})
    - vllm_neuron/vllm/spec_decode/eagle.py:575 (first_attn_metadata = {ln: ...})
  Also keyed by (id(positions), B, S_decode, S_ctx, block_size, q_heads): Qwen3Model.forward passes the same
  positions tensor object unchanged to every decoder layer (model/qwen3/model.py:887-915), so intra-step layers
  always hit while any reuse of attn_metadata with a different positions tensor misses (FX/torch.compile safe).

attn_tkg_kload=s2s | s2s_tj<4|8>_vs<1|2|4>: patches nkilib.core.attention.attention_tkg._compute_qk_matmul to
  replace the SWDGE indirect K dma_transpose (which pins Gpsimd at ~40-65% on non-swapped BF16 block-KV decode:
  Qwen3-8B TP8, Qwen3-32B TP32, Llama-3.3-70B TP32/64) with HWDGE indirect dma_copy (oob_mode=skip) + HWDGE
  SBUF->SBUF dma_transpose. Bit-exact (0.00e+00 BIRSim diff vs stock) and strictly guarded to BF16 block-KV
  d_head=128 LNC1 non-row-tiled shapes where block_len is divisible by tj and vsplit; all other shapes (FP8 KV,
  d_head!=128, flat KV, LNC2, small resized block_len, qk_swapped spec-decode) execute nkilib's original path.

Falls back to the original torch ops wherever vllm-neuron's can_run_kernel() says no (CPU, kernels disabled).
"""
import importlib.abc, importlib.util, os, sys

TARGET = "vllm_neuron.model.qwen3.model"
LLAMA_TARGET = "vllm_neuron.model.llama3.model"
MLP_TARGET = "vllm_neuron.functional.mlp"
ATTN_TKG_TARGET = "nkilib.core.attention.attention_tkg"
_PATCHED = []
_DECODE_MASK_CACHE_KEY = "_trn_nki_cached_decode_mask"


def kernels():
    out = {}
    for kv in os.environ.get("TRN_NKI_KERNELS", "").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1); out[k.strip()] = v.strip()
    return out


def _fold_ok(T, H):
    t_max = 64 if H <= 4096 else 32
    return T <= t_max and 128 % T == 0 and H % (128 // T) == 0


def _fold_ok_v3(T, H):
    return T <= 64 and 128 % T == 0 and H % (128 // T) == 0


_rmsnorm_res2_dma = None
_rmsnorm_res2_vec = None


def _ensure_rmsnorm_res2():
    global _rmsnorm_res2_dma, _rmsnorm_res2_vec
    if _rmsnorm_res2_dma is None or _rmsnorm_res2_vec is None:
        try:
            from .rmsnorm_res2 import rmsnorm_res2_dma, rmsnorm_res2_vec
            _rmsnorm_res2_dma = rmsnorm_res2_dma
            _rmsnorm_res2_vec = rmsnorm_res2_vec
        except ImportError:
            pass


_ensure_rmsnorm_res2()


def fused_add_rmsnorm(attn_out, residual, norm, variant):
    """returns (normed, new_residual) like `s = residual + attn_out; norm(s), s`."""
    import torch
    from vllm_neuron.utils.neuron_utils import can_run_kernel
    if not can_run_kernel(attn_out):
        s = residual + attn_out
        return norm(s), s
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from vllm_neuron.utils.hardware_config import get_logical_nc_config
    shape = attn_out.shape; H = shape[-1]
    x2 = attn_out.reshape(-1, H); r2 = residual.reshape(-1, H); T = x2.shape[0]
    g = norm.weight.reshape(1, H)
    lnc = get_logical_nc_config()
    eps = float(norm.variance_epsilon)
    if variant == "v3" and lnc == 1 and _fold_ok_v3(T, H) and eps > 0.0:
        kern = _rmsnorm_res2_vec if T <= 16 else _rmsnorm_res2_dma
        out, s = wrap_nki(kern)[1](x=x2, res=r2, gamma=g, eps=eps)
    elif variant == "v2" and lnc == 1 and _fold_ok(T, H) and eps > 0.0:
        out, s = wrap_nki(_rmsnorm_res2_dma)[1](x=x2, res=r2, gamma=g, eps=eps)
    else:
        from vllm_neuron.functional.rmsnorm_residual_prefill import rmsnorm_residual_prefill
        # kernel computes hidden + residual: same sum, order-independent in bf16
        out, s = rmsnorm_residual_prefill(x2, g, r2, eps=norm.variance_epsilon)
    return out.reshape(shape), s.reshape(shape)


# Shapes where nkilib's mlp CTE kernel was shown to compile + pass BIRSim numerics on CPU (neuronx-cc 2.29, trn2,
# H 4096, no bias, LNC 1): (H, I) -> the exact prefill token counts T probed. EXACT points, not ranges: vLLM Neuron
# compiles prefill at fixed bucket sizes (powers of two up to max_num_batched_tokens), and those are what was probed.
# Any other (T, H, I, bias, lnc) goes to vLLM's original gate.
# SCOPE: probed with norm=False only (no fused-norm CTE). _cte_i_tiles_fit gets no norm argument, so a model that calls
# NF.mlp with norm_type RMS_NORM at T > 128 would relax onto a fused-norm CTE that was never probed. Qwen3 BF16 calls
# NF.mlp without a norm (model/qwen3/model.py:674-679), so use this flag only on such models.
# Probe 1 (kernels/mlp_cte_probe.py): T 256, 512, 1024. Probe 2 (kernels/mlp_cte_probe2.py): T 129, 192, 2048,
# 4096, 8192 (results/mlp_cte_probe*.jsonl).
RELAX_ENVELOPE = {
    (4096, 6144): {129, 192, 256, 512, 1024, 2048, 4096, 8192},
    (4096, 12288): {129, 192, 256, 512, 1024, 2048, 4096, 8192},
}


def relax_ok(T, H, I, has_bias, lnc):
    return (not has_bias) and lnc == 1 and T in RELAX_ENVELOPE.get((H, I), ())


def _patch_mlp(mod):
    if kernels().get("mlp_cte_gate") != "relax":
        return
    orig = mod._cte_i_tiles_fit
    mod._trn_nki_orig_cte_i_tiles_fit = orig
    mod._cte_i_tiles_fit = lambda T, H, I, has_bias, lnc: relax_ok(T, H, I, has_bias, lnc) or orig(T, H, I, has_bias, lnc)
    _PATCHED.append(f"{MLP_TARGET}._cte_i_tiles_fit relax")
    print("[trn_nki_overlay] patched functional.mlp._cte_i_tiles_fit (relax)", file=sys.stderr, flush=True)


PATCHERS = {}


def _kv_inkernel_ok(attn, fp8_dtypes):
    return (
        attn.num_key_value_heads_per_rank == 1
        and attn.head_dim <= 128
        and attn.k_cache is not None
        and attn.v_cache is not None
        and attn.k_cache.dtype == attn.v_cache.dtype
        and attn.k_cache.dtype not in fp8_dtypes
    )


def _patch_qwen3_attn(mod, ks):
    want_kv = ks.get("kv_write") == "inkernel"
    want_mask = ks.get("decode_mask_cache") == "1"
    if not (want_kv or want_mask):
        return
    A = mod.Qwen3Attention
    if hasattr(A, "_trn_nki_orig_forward_decode"):
        return
    orig = A.forward_decode
    A._trn_nki_orig_forward_decode = orig

    def forward_decode(self, hidden_states, positions, position_embeddings, attn_metadata, attention_mask=None):
        import torch
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]
        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        S_ctx = max_blocks_per_seq * block_size

        if want_mask and attention_mask is None:
            assert positions is not None
            cache = attn_metadata.setdefault(_DECODE_MASK_CACHE_KEY, {})
            ckey = (id(positions), B, S_decode, S_ctx, block_size, self.num_attention_heads_per_rank)
            attention_mask = cache.get(ckey)
            if attention_mask is None:
                pos_ids = positions.view(1, B * S_decode)
                attention_mask = mod.NF.gen_attention_decode_mask(
                    pos_ids=pos_ids.to(torch.float32),
                    bs=B,
                    q_head=self.num_attention_heads_per_rank,
                    s_active=S_decode,
                    s_prior=S_ctx,
                    start_pos=None,
                    block_len=block_size,
                    kv_heads=mod.NF.cache_kv_heads(self.v_cache),
                )
                cache[ckey] = attention_mask

        fp8_dtypes = (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
        if not (want_kv and _kv_inkernel_ok(self, fp8_dtypes)):
            return orig(self, hidden_states, positions, position_embeddings, attn_metadata, attention_mask=attention_mask)

        assert tokens == B * S_decode
        hidden_states = hidden_states.to(self.dtype)
        X = hidden_states.view(B, S_decode, hidden)
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = cos[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
        sin_kernel = sin[:, :half_d].view(B, S_decode, half_d).permute(2, 0, 1).contiguous().to(self.dtype)

        if attention_mask is None:
            assert positions is not None
            pos_ids = positions.view(1, B * S_decode)
            attention_mask = mod.NF.gen_attention_decode_mask(
                pos_ids=pos_ids.to(torch.float32),
                bs=B,
                q_head=self.num_attention_heads_per_rank,
                s_active=S_decode,
                s_prior=S_ctx,
                start_pos=None,
                block_len=block_size,
                kv_heads=mod.NF.cache_kv_heads(self.v_cache),
            )

        output = mod.NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=False,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table.to(torch.int32),
            K_cache=self.k_cache,
            V_cache=self.v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling / self.k_scale_float,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=slot_mapping.view(B, S_decode).to(torch.uint32),
            W_out=self.o_proj_weight / self.v_scale_float,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            k_scale=self.k_scale,
            v_scale=self.v_scale,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
        )
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output

    A.forward_decode = forward_decode
    flags = ",".join(x for x in ("kv_write=inkernel" if want_kv else "", "decode_mask_cache=1" if want_mask else "") if x)
    _PATCHED.append(f"{TARGET}.Qwen3Attention.forward_decode {flags}")
    print(f"[trn_nki_overlay] patched Qwen3Attention.forward_decode ({flags})", file=sys.stderr, flush=True)


def _rmsnorm_base_and_all(variant):
    if variant.endswith("_all"):
        base = variant[:-4]
        if base in ("v2", "v3", "stock"):
            return base, True
    return variant, False


def _patch_qwen3_prefill_gqa(mod, ks):
    if ks.get("prefill_gqa") != "native":
        return
    A = mod.Qwen3Attention
    if hasattr(A, "_trn_nki_orig_forward_prefill"):
        return
    orig = A.forward_prefill
    A._trn_nki_orig_forward_prefill = orig

    def forward_prefill(self, hidden_states, positions, position_embeddings, attn_metadata=None):
        import torch
        if attn_metadata is None:
            return orig(self, hidden_states, positions, position_embeddings, attn_metadata=attn_metadata)
        layer_name = f"layers.{self.layer_idx}.self_attn"
        meta = attn_metadata[layer_name]
        kv_segment_size = meta.get("kv_segment_size")
        nh = self.num_attention_heads_per_rank
        nkh = self.num_key_value_heads_per_rank
        if (
            kv_segment_size
            or self.num_key_value_groups <= 1
            or not (1 <= nh <= 16 and nkh >= 1 and nh % nkh == 0 and self.head_dim <= 128)
        ):
            return orig(self, hidden_states, positions, position_embeddings, attn_metadata=attn_metadata)

        hidden_states = hidden_states.to(self.dtype)
        tokens, _hidden = hidden_states.shape
        cos, sin = position_embeddings
        qkv = mod.NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos.unsqueeze(0),
            sin_cache=sin.unsqueeze(0),
            num_q_heads=nh,
            num_kv_heads=nkh,
            qk_norm_pre_rope_q_norm=mod.NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=mod.NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, nh, self.head_dim).transpose(0, 1)
        k = k.view(tokens, nkh, self.head_dim).transpose(0, 1)
        v = v.view(tokens, nkh, self.head_dim).transpose(0, 1)

        slot_mapping = meta["slot_mapping"]
        block_size = meta["block_size"]
        block_indices, position_indices = mod.paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        fp8_dtypes = (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
        if self.k_cache.dtype in fp8_dtypes:
            k_flat = (
                (k.reshape(-1, self.head_dim) * self.k_scale)
                .clamp(-mod.FP8_CLAMP_MAX, mod.FP8_CLAMP_MAX)
                .to(self.k_cache.dtype)
            )
            v_flat = (
                (v.reshape(-1, self.head_dim) * self.v_scale)
                .clamp(-mod.FP8_CLAMP_MAX, mod.FP8_CLAMP_MAX)
                .to(self.v_cache.dtype)
            )
        else:
            k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
            v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            nkh, dtype=torch.long, device=hidden_states.device
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(nkh)
        position_indices_for_put = position_indices.repeat(nkh)
        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat,
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat,
        )

        # Native GQA: pass [nkh, D, T] / [nkh, T, D] directly to NF.flash_attention (no repeat_interleave).
        attn_output = mod.NF.flash_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v,
            scale=self.scaling,
            tp_q=False,
            tp_out=True,
        )
        attn_output = mod.NF.o_proj(attn_output.unsqueeze(0), self.o_proj_weight, None).squeeze(0)
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)
        return attn_output.contiguous()

    A.forward_prefill = forward_prefill
    _PATCHED.append(f"{TARGET}.Qwen3Attention.forward_prefill prefill_gqa=native")
    print("[trn_nki_overlay] patched Qwen3Attention.forward_prefill (prefill_gqa=native)", file=sys.stderr, flush=True)


def _patch(mod):
    ks = kernels()
    if "rmsnorm_res" in ks:
        raw_variant = ks["rmsnorm_res"]
        variant, fuse_all = _rmsnorm_base_and_all(raw_variant)
        if variant in ("v2", "v3"):
            _ensure_rmsnorm_res2()
        L = mod.Qwen3DecoderLayer
        if not hasattr(L, "_trn_nki_orig_forward"):
            def forward(self, hidden_states, positions, position_embeddings, attn_metadata=None):
                is_decode = self._is_decode(attn_metadata)
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
                hidden_states = self.self_attn(hidden_states=hidden_states, positions=positions,
                                               position_embeddings=position_embeddings, attn_metadata=attn_metadata)
                hidden_states, residual = fused_add_rmsnorm(hidden_states, residual, self.post_attention_layernorm, variant)
                hidden_states = self.mlp(hidden_states, is_prefill=not is_decode)
                return residual + hidden_states

            L._trn_nki_orig_forward = L.forward
            L.forward = forward
            _PATCHED.append(f"{TARGET}.Qwen3DecoderLayer.forward rmsnorm_res={raw_variant}")
            print(f"[trn_nki_overlay] patched Qwen3DecoderLayer.forward rmsnorm_res={raw_variant}", file=sys.stderr, flush=True)

        if fuse_all and hasattr(mod, "Qwen3Model") and not hasattr(mod.Qwen3Model, "_trn_nki_orig_forward"):
            M = mod.Qwen3Model
            orig_m = M.forward
            M._trn_nki_orig_forward = orig_m

            def model_forward(
                self,
                input_ids,
                positions,
                attn_metadata=None,
                rank=None,
                inputs_embeds=None,
                is_token_ids=None,
            ):
                if (
                    self.decode_sp_enabled
                    or not self.layers
                    or any(type(layer) is not mod.Qwen3DecoderLayer for layer in self.layers)
                ):
                    return orig_m(
                        self,
                        input_ids,
                        positions,
                        attn_metadata=attn_metadata,
                        rank=rank,
                        inputs_embeds=inputs_embeds,
                        is_token_ids=is_token_ids,
                    )
                first_layer_name = "layers.0.self_attn"
                max_query_len = attn_metadata[first_layer_name]["max_query_len"]
                decode_token_threshold = attn_metadata[first_layer_name]["decode_token_threshold"]
                is_prefill = max_query_len > decode_token_threshold
                sp = self._sp_layout(is_prefill, positions.numel(), max_query_len)

                hidden_states = self.embed_tokens(input_ids, scatter_tokens=sp, rank=rank)
                if (
                    sp
                    and self.world_size > 1
                    and inputs_embeds is not None
                    and is_token_ids is not None
                ):
                    inputs_embeds = mod.shard_select(inputs_embeds, 0, self.tp_group)
                    is_token_ids = mod.shard_select(is_token_ids, 0, self.tp_group)
                hidden_states = mod.NF.merge_prompt_embeds(hidden_states, inputs_embeds, is_token_ids)
                position_embeddings = self.rotary_emb(
                    positions, device=hidden_states.device, dtype=hidden_states.dtype
                )

                aux_hidden_states = []
                residual = None
                mlp_out = None
                for idx, layer in enumerate(self.layers):
                    if idx == 0:
                        if 0 in self.aux_hidden_state_layers:
                            aux_hidden_states.append(hidden_states)
                        residual = hidden_states
                        normed = layer.input_layernorm(hidden_states)
                    else:
                        normed, residual = fused_add_rmsnorm(mlp_out, residual, layer.input_layernorm, variant)
                        if idx in self.aux_hidden_state_layers:
                            aux_hidden_states.append(residual)
                    attn_out = layer.self_attn(
                        hidden_states=normed,
                        positions=positions,
                        position_embeddings=position_embeddings,
                        attn_metadata=attn_metadata,
                    )
                    normed, residual = fused_add_rmsnorm(
                        attn_out, residual, layer.post_attention_layernorm, variant
                    )
                    mlp_out = layer.mlp(normed, is_prefill=is_prefill)

                hidden_states, _ = fused_add_rmsnorm(mlp_out, residual, self.norm, variant)
                if sp and self.world_size > 1:
                    hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
                    aux_hidden_states = [
                        self.tp_group.all_gather(aux, dim=0) for aux in aux_hidden_states
                    ]
                return hidden_states, aux_hidden_states

            M.forward = model_forward
            _PATCHED.append(f"{TARGET}.Qwen3Model.forward rmsnorm_res={raw_variant}")
            print(f"[trn_nki_overlay] patched Qwen3Model.forward rmsnorm_res={raw_variant}", file=sys.stderr, flush=True)
    _patch_qwen3_attn(mod, ks)
    _patch_qwen3_prefill_gqa(mod, ks)


def _patch_llama(mod):
    ks = kernels()
    if "rmsnorm_res" not in ks:
        return
    raw_variant = ks["rmsnorm_res"]
    variant, fuse_all = _rmsnorm_base_and_all(raw_variant)
    if variant in ("v2", "v3"):
        _ensure_rmsnorm_res2()
    L = mod.LlamaDecoderLayer
    if hasattr(L, "_trn_nki_orig_forward"):
        return
    orig_fwd = L.forward
    orig_pf = L._forward_prefill

    def forward(self, hidden_states, positions, position_embeddings, attn_metadata=None, adapter_ids=None):
        is_decode = self._is_decode(attn_metadata)
        if not is_decode:
            return self._forward_prefill(hidden_states, positions, position_embeddings, attn_metadata, adapter_ids)
        if self._mlp_scheme is mod.QuantScheme.FP8_STATIC_PER_TENSOR or self.attn_dp_group is not self.mlp_dp_group:
            return orig_fwd(self, hidden_states, positions, position_embeddings, attn_metadata, adapter_ids)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states=hidden_states, positions=positions,
                                       position_embeddings=position_embeddings, attn_metadata=attn_metadata,
                                       **mod._lora_kwargs(adapter_ids))
        hidden_states, residual = fused_add_rmsnorm(hidden_states, residual, self.post_attention_layernorm, variant)
        hidden_states = self.mlp(hidden_states, is_prefill=False, **mod._lora_kwargs(adapter_ids))
        return residual + hidden_states

    def _forward_prefill(self, hidden_states, positions, position_embeddings, attn_metadata=None, adapter_ids=None):
        if self._mlp_scheme is mod.QuantScheme.FP8_STATIC_PER_TENSOR:
            return orig_pf(self, hidden_states, positions, position_embeddings, attn_metadata, adapter_ids)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states=hidden_states, positions=positions,
                                       position_embeddings=position_embeddings, attn_metadata=attn_metadata,
                                       **mod._lora_kwargs(adapter_ids))
        hidden_states, residual = fused_add_rmsnorm(hidden_states, residual, self.post_attention_layernorm, variant)
        hidden_states = self.mlp(hidden_states, is_prefill=True, **mod._lora_kwargs(adapter_ids))
        return residual + hidden_states

    L._trn_nki_orig_forward = orig_fwd
    L._trn_nki_orig_forward_prefill = orig_pf
    L.forward = forward
    L._forward_prefill = _forward_prefill
    _PATCHED.append(f"{LLAMA_TARGET}.LlamaDecoderLayer rmsnorm_res={raw_variant}")
    print(f"[trn_nki_overlay] patched LlamaDecoderLayer rmsnorm_res={raw_variant}", file=sys.stderr, flush=True)

    if fuse_all and hasattr(mod, "LlamaModel") and not hasattr(mod.LlamaModel, "_trn_nki_orig_forward"):
        M = mod.LlamaModel
        orig_m = M.forward
        M._trn_nki_orig_forward = orig_m

        def llama_model_forward(
            self,
            input_ids,
            positions,
            attn_metadata=None,
            rank=None,
            inputs_embeds=None,
            is_token_ids=None,
            adapter_ids=None,
        ):
            if (
                not self.layers
                or any(
                    type(layer) is not mod.LlamaDecoderLayer
                    or layer._mlp_scheme is mod.QuantScheme.FP8_STATIC_PER_TENSOR
                    or layer.attn_dp_group is not layer.mlp_dp_group
                    for layer in self.layers
                )
            ):
                return orig_m(
                    self,
                    input_ids,
                    positions,
                    attn_metadata=attn_metadata,
                    rank=rank,
                    inputs_embeds=inputs_embeds,
                    is_token_ids=is_token_ids,
                    adapter_ids=adapter_ids,
                )
            first_layer_name = "layers.0.self_attn"
            max_query_len = attn_metadata[first_layer_name]["max_query_len"]
            decode_token_threshold = attn_metadata[first_layer_name]["decode_token_threshold"]
            is_prefill = max_query_len > decode_token_threshold

            emb_rank = rank
            if rank is not None and self.embedding_dp_size > 1:
                emb_rank = self.embedding_tp_group.rank_in_group_tensor.to(rank.dtype)
            hidden_states = self.embed_tokens(input_ids, scatter_tokens=is_prefill, rank=emb_rank)
            if not is_prefill:
                hidden_states = mod._dp_transition(hidden_states, self.embedding_dp_group, self.mlp_dp_group)
            if (
                is_prefill
                and self.world_size > 1
                and inputs_embeds is not None
                and is_token_ids is not None
            ):
                inputs_embeds = mod.shard_select(inputs_embeds, 0, self.tp_group)
                is_token_ids = mod.shard_select(is_token_ids, 0, self.tp_group)
            hidden_states = mod.NF.merge_prompt_embeds(hidden_states, inputs_embeds, is_token_ids)
            position_embeddings = self.rotary_emb(
                positions, device=hidden_states.device, dtype=hidden_states.dtype
            )

            lora_kw = mod._lora_kwargs(adapter_ids)
            aux_hidden_states = []
            residual = None
            mlp_out = None
            for idx, layer in enumerate(self.layers):
                if idx == 0:
                    if 0 in self.aux_hidden_state_layers:
                        aux_hidden_states.append(hidden_states)
                    residual = hidden_states
                    normed = layer.input_layernorm(hidden_states)
                else:
                    normed, residual = fused_add_rmsnorm(mlp_out, residual, layer.input_layernorm, variant)
                    if idx in self.aux_hidden_state_layers:
                        aux_hidden_states.append(residual)
                attn_out = layer.self_attn(
                    hidden_states=normed,
                    positions=positions,
                    position_embeddings=position_embeddings,
                    attn_metadata=attn_metadata,
                    **lora_kw,
                )
                normed, residual = fused_add_rmsnorm(
                    attn_out, residual, layer.post_attention_layernorm, variant
                )
                mlp_out = layer.mlp(normed, is_prefill=is_prefill, **lora_kw)

            hidden_states, _ = fused_add_rmsnorm(mlp_out, residual, self.norm, variant)
            if is_prefill and self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
                aux_hidden_states = [
                    self.tp_group.all_gather(aux, dim=0) for aux in aux_hidden_states
                ]
            return hidden_states, aux_hidden_states

        M.forward = llama_model_forward
        _PATCHED.append(f"{LLAMA_TARGET}.LlamaModel.forward rmsnorm_res={raw_variant}")
        print(f"[trn_nki_overlay] patched LlamaModel.forward rmsnorm_res={raw_variant}", file=sys.stderr, flush=True)


def _patch_attn_tkg(mod):
    variant = kernels().get("attn_tkg_kload")
    if not variant:
        return
    if hasattr(mod, "_trn_nki_orig_compute_qk_matmul"):
        return
    from .attn_tkg_s2s import build_fp8_s2s_compute_qk, build_s2s_compute_qk, parse_kload_variant
    kind, tj, vsplit = parse_kload_variant(variant)
    orig = mod._compute_qk_matmul
    if kind == "s2s":
        patched = build_s2s_compute_qk(mod, tj=tj, vsplit=vsplit)
    else:
        patched = build_fp8_s2s_compute_qk(mod, tj=tj, vsplit=vsplit)
    mod._trn_nki_orig_compute_qk_matmul = orig
    mod._compute_qk_matmul = patched
    _PATCHED.append(f"{ATTN_TKG_TARGET}._compute_qk_matmul attn_tkg_kload={variant} (kind={kind},tj={tj},vsplit={vsplit})")
    print(
        f"[trn_nki_overlay] patched attention_tkg._compute_qk_matmul (attn_tkg_kload={variant}, kind={kind}, tj={tj}, vsplit={vsplit})",
        file=sys.stderr,
        flush=True,
    )


PATCHERS.update({
    TARGET: _patch,
    LLAMA_TARGET: _patch_llama,
    MLP_TARGET: _patch_mlp,
    ATTN_TKG_TARGET: _patch_attn_tkg,
})


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in PATCHERS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader

        class _L(importlib.abc.Loader):
            def create_module(self, s):
                return orig.create_module(s)

            def exec_module(self, m):
                orig.exec_module(m)
                PATCHERS[name](m)
        spec.loader = _L()
        return spec


def install():
    if os.environ.get("TRN_NKI_OVERLAY") != "1" or not kernels():
        return
    for t, fn in PATCHERS.items():
        if t in sys.modules:
            fn(sys.modules[t])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
