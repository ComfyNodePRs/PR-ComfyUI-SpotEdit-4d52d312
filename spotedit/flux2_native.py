from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import torch
from einops import rearrange

import comfy.ldm.flux.model
import comfy.ldm.flux.math as flux_math
from comfy.ldm.flux.layers import apply_mod, timestep_embedding

from .state import SpotEditRunState


@dataclass(frozen=True)
class Flux2KVSegment:
    key: torch.Tensor
    value: torch.Tensor


@dataclass(frozen=True)
class Flux2LayerKV:
    block_type: str
    block_index: int
    dynamic: Flux2KVSegment
    reference: Flux2KVSegment

    @property
    def key(self) -> torch.Tensor:
        return torch.cat((self.dynamic.key, self.reference.key), dim=2)

    @property
    def value(self) -> torch.Tensor:
        return torch.cat((self.dynamic.value, self.reference.value), dim=2)


@dataclass(frozen=True)
class Flux2KVMetadata:
    run_id: UUID
    model_id: int
    model_profile: tuple[int, int, int, int]
    batch: int
    dtype: torch.dtype
    device: torch.device
    text_token_count: int
    generated_token_count: int
    reference_token_counts: tuple[int, ...]
    generated_geometry: tuple[int, int]
    reference_geometries: tuple[tuple[int, int], ...]
    reference_snapshots: tuple[torch.Tensor, ...]
    reference_method: str
    image_ids: torch.Tensor
    text_ids: torch.Tensor
    source_shape: tuple[int, ...]
    source_id: int | None

    def topology_matches(self, other: "Flux2KVMetadata") -> bool:
        return (
            self.run_id == other.run_id
            and self.model_id == other.model_id
            and self.model_profile == other.model_profile
            and self.batch == other.batch
            and self.dtype == other.dtype
            and self.device == other.device
            and self.text_token_count == other.text_token_count
            and self.generated_token_count == other.generated_token_count
            and self.reference_token_counts == other.reference_token_counts
            and self.generated_geometry == other.generated_geometry
            and self.reference_geometries == other.reference_geometries
            and len(self.reference_snapshots) == len(other.reference_snapshots)
            and all(
                torch.equal(left, right)
                for left, right in zip(self.reference_snapshots, other.reference_snapshots)
            )
            and self.reference_method == other.reference_method
            and self.source_shape == other.source_shape
            and self.source_id == other.source_id
            and torch.equal(self.image_ids, other.image_ids)
            and torch.equal(self.text_ids, other.text_ids)
        )


@dataclass(frozen=True)
class Flux2KVCache:
    metadata: Flux2KVMetadata
    layers: tuple[Flux2LayerKV, ...]


@dataclass(frozen=True)
class Flux2LayerKVDelta:
    block_type: str
    block_index: int
    text: Flux2KVSegment
    active: Flux2KVSegment


@dataclass(frozen=True)
class Flux2SparseKVDelta:
    metadata: Flux2KVMetadata
    base_cache: Flux2KVCache
    base_generation: int
    active_indices: torch.Tensor
    reference_layers: tuple[Flux2KVSegment, ...]
    layers: tuple[Flux2LayerKVDelta, ...]


@dataclass(frozen=True)
class Flux2SparseDoubleStats:
    generated_tokens: int
    active_generated_tokens: int
    reference_tokens: int
    img_in_tokens: int
    image_qkv_tokens: tuple[int, ...]
    image_projection_tokens: tuple[int, ...]
    image_mlp_tokens: tuple[int, ...]
    query_lengths: tuple[int, ...]
    key_value_lengths: tuple[int, ...]


@dataclass(frozen=True)
class Flux2SparseDoubleResult:
    text_hidden: torch.Tensor
    active_image_hidden: torch.Tensor
    active_indices: torch.Tensor
    candidate_cache: Flux2SparseKVDelta
    stats: Flux2SparseDoubleStats
    vector: torch.Tensor
    query_pe: torch.Tensor


@dataclass(frozen=True)
class Flux2SparseSingleStats:
    linear1_tokens: tuple[int, ...]
    mlp_tokens: tuple[int, ...]
    linear2_tokens: tuple[int, ...]
    query_lengths: tuple[int, ...]
    key_value_lengths: tuple[int, ...]
    final_layer_tokens: int


@dataclass(frozen=True)
class Flux2SparseTransformerResult:
    active_indices: torch.Tensor
    active_velocity_tokens: torch.Tensor
    candidate_cache: Flux2SparseKVDelta
    double_stats: Flux2SparseDoubleStats
    single_stats: Flux2SparseSingleStats


class Flux2CacheMismatch(ValueError):
    pass


class Flux2SparseCommitFatal(RuntimeError):
    pass


def _sparse_delta_preflight(
    accepted: Flux2KVCache,
    delta: Flux2SparseKVDelta,
    accepted_generation: int,
) -> tuple[int, torch.Tensor]:
    if delta.base_cache is not accepted:
        raise ValueError("SpotEdit sparse K/V delta base cache identity changed before promotion.")
    if delta.base_generation != accepted_generation:
        raise ValueError(
            "SpotEdit sparse K/V delta base generation changed before promotion; "
            f"expected {delta.base_generation}, observed {accepted_generation}."
        )
    if delta.metadata is not accepted.metadata:
        raise ValueError("SpotEdit sparse K/V delta metadata identity changed before promotion.")
    if len(delta.layers) != len(accepted.layers):
        raise ValueError(
            "SpotEdit sparse K/V delta layer count is incomplete; "
            f"expected {len(accepted.layers)}, observed {len(delta.layers)}."
        )
    if len(delta.reference_layers) != len(accepted.layers):
        raise ValueError("SpotEdit sparse K/V delta reference layer count is incomplete.")

    active = delta.active_indices
    generated_tokens = accepted.metadata.generated_token_count
    text_tokens = accepted.metadata.text_token_count
    if active.ndim != 1 or active.dtype != torch.long or active.device != accepted.metadata.device:
        raise ValueError(
            "SpotEdit sparse K/V delta active indices have invalid shape/dtype/device; "
            f"observed {tuple(active.shape)}/{active.dtype}/{active.device}."
        )
    if active.numel() == 0:
        raise ValueError("SpotEdit sparse K/V delta requires at least one active generated token.")
    if not bool(torch.all(active[1:] > active[:-1])):
        raise ValueError("SpotEdit sparse K/V delta active indices must be sorted and unique.")
    if int(active[0]) < 0 or int(active[-1]) >= generated_tokens:
        raise ValueError("SpotEdit sparse K/V delta active indices are out of range.")
    global_active = active + text_tokens

    for accepted_layer, reference, layer_delta in zip(
        accepted.layers,
        delta.reference_layers,
        delta.layers,
    ):
        identity = (accepted_layer.block_type, accepted_layer.block_index)
        if (layer_delta.block_type, layer_delta.block_index) != identity:
            raise ValueError(
                "SpotEdit sparse K/V delta layer order changed before promotion; "
                f"expected {identity}, observed "
                f"{(layer_delta.block_type, layer_delta.block_index)}."
            )
        if reference is not accepted_layer.reference:
            raise ValueError(
                f"SpotEdit sparse K/V delta reference identity changed for {identity}."
            )
        dynamic = accepted_layer.dynamic
        expected_text = (
            dynamic.key.shape[0],
            dynamic.key.shape[1],
            text_tokens,
            dynamic.key.shape[3],
        )
        expected_active = (
            dynamic.key.shape[0],
            dynamic.key.shape[1],
            active.numel(),
            dynamic.key.shape[3],
        )
        if dynamic.key.shape[2] != text_tokens + generated_tokens:
            raise ValueError(f"SpotEdit accepted dynamic K/V shape changed for {identity}.")
        for name, segment, expected in (
            ("text", layer_delta.text, expected_text),
            ("active", layer_delta.active, expected_active),
        ):
            if segment.key.shape != expected or segment.value.shape != expected:
                raise ValueError(
                    f"SpotEdit sparse K/V delta {name} shape is invalid for {identity}; "
                    f"expected {expected}, observed "
                    f"{tuple(segment.key.shape)}/{tuple(segment.value.shape)}."
                )
            for tensor_name, tensor in (("key", segment.key), ("value", segment.value)):
                if tensor.dtype != dynamic.key.dtype or tensor.device != dynamic.key.device:
                    raise ValueError(
                        f"SpotEdit sparse K/V delta {name} {tensor_name} dtype/device "
                        f"is invalid for {identity}."
                    )
                if tensor.untyped_storage().data_ptr() in (
                    dynamic.key.untyped_storage().data_ptr(),
                    dynamic.value.untyped_storage().data_ptr(),
                    reference.key.untyped_storage().data_ptr(),
                    reference.value.untyped_storage().data_ptr(),
                ):
                    raise ValueError(
                        f"SpotEdit sparse K/V delta {name} {tensor_name} is not owned for {identity}."
                    )
    return text_tokens, global_active


def _build_sparse_rollback_journal(
    accepted: Flux2KVCache,
    global_active: torch.Tensor,
    text_tokens: int,
) -> tuple[Flux2LayerKVDelta, ...]:
    return tuple(
        Flux2LayerKVDelta(
            layer.block_type,
            layer.block_index,
            Flux2KVSegment(
                layer.dynamic.key[:, :, :text_tokens].detach().clone(),
                layer.dynamic.value[:, :, :text_tokens].detach().clone(),
            ),
            Flux2KVSegment(
                layer.dynamic.key.index_select(2, global_active).detach().clone(),
                layer.dynamic.value.index_select(2, global_active).detach().clone(),
            ),
        )
        for layer in accepted.layers
    )


def _write_sparse_delta_layer(
    accepted_layer: Flux2LayerKV,
    layer_delta: Flux2LayerKVDelta,
    global_active: torch.Tensor,
    text_tokens: int,
) -> None:
    accepted_layer.dynamic.key[:, :, :text_tokens].copy_(layer_delta.text.key)
    accepted_layer.dynamic.value[:, :, :text_tokens].copy_(layer_delta.text.value)
    accepted_layer.dynamic.key.index_copy_(2, global_active, layer_delta.active.key)
    accepted_layer.dynamic.value.index_copy_(2, global_active, layer_delta.active.value)


def _restore_sparse_delta_layer(
    accepted_layer: Flux2LayerKV,
    journal_layer: Flux2LayerKVDelta,
    global_active: torch.Tensor,
    text_tokens: int,
) -> None:
    _write_sparse_delta_layer(
        accepted_layer,
        journal_layer,
        global_active,
        text_tokens,
    )


def _synchronize_sparse_commit(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def commit_sparse_kv_delta(
    accepted: Flux2KVCache,
    delta: Flux2SparseKVDelta,
    accepted_generation: int,
) -> Flux2KVCache:
    text_tokens, global_active = _sparse_delta_preflight(
        accepted,
        delta,
        accepted_generation,
    )
    journal = _build_sparse_rollback_journal(accepted, global_active, text_tokens)
    try:
        for accepted_layer, layer_delta in zip(accepted.layers, delta.layers):
            _write_sparse_delta_layer(
                accepted_layer,
                layer_delta,
                global_active,
                text_tokens,
            )
        _synchronize_sparse_commit(accepted.metadata.device)
    except Exception:
        try:
            for accepted_layer, journal_layer in zip(accepted.layers, journal):
                _restore_sparse_delta_layer(
                    accepted_layer,
                    journal_layer,
                    global_active,
                    text_tokens,
                )
            _synchronize_sparse_commit(accepted.metadata.device)
        except Exception as rollback_error:
            raise Flux2SparseCommitFatal(
                "SpotEdit sparse K/V delta commit failed and rollback could not restore "
                "the accepted cache."
            ) from rollback_error
        raise
    return accepted


@dataclass(frozen=True)
class Flux2FullPassInputs:
    image_tokens: torch.Tensor
    image_ids: torch.Tensor
    text_ids: torch.Tensor
    generated_token_count: int
    reference_token_counts: tuple[int, ...]
    generated_height: int
    generated_width: int
    original_height: int
    original_width: int
    transformer_options: dict[str, Any]


def _cache_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pe: torch.Tensor | None,
    attn_mask,
    transformer_options: dict,
    layers: list[Flux2LayerKV],
    block_type: str,
    block_index: int,
    dynamic_token_count: int,
) -> torch.Tensor:
    if pe is not None:
        q, k = flux_math.apply_rope(q, k, pe)
    layers.append(
        Flux2LayerKV(
            block_type=block_type,
            block_index=block_index,
            dynamic=Flux2KVSegment(
                key=k[:, :, :dynamic_token_count].detach().clone(),
                value=v[:, :, :dynamic_token_count].detach().clone(),
            ),
            reference=Flux2KVSegment(
                key=k[:, :, dynamic_token_count:].detach().clone(),
                value=v[:, :, dynamic_token_count:].detach().clone(),
            ),
        )
    )
    return flux_math.optimized_attention(
        q,
        k,
        v,
        q.shape[1],
        skip_reshape=True,
        mask=attn_mask,
        transformer_options=transformer_options,
    )


def _double_block_full_with_cache(
    block,
    img: torch.Tensor,
    txt: torch.Tensor,
    vec,
    pe,
    attn_mask,
    transformer_options,
    layers,
    block_index,
    dynamic_token_count,
    **extra_kwargs,
):
    modulation_dims_img = extra_kwargs.get("modulation_dims_img")
    modulation_dims_txt = extra_kwargs.get("modulation_dims_txt")
    if block.modulation:
        img_mod1, img_mod2 = block.img_mod(vec)
        txt_mod1, txt_mod2 = block.txt_mod(vec)
    else:
        (img_mod1, img_mod2), (txt_mod1, txt_mod2) = vec

    transformer_patches = transformer_options.get("patches", {})
    extra_options = transformer_options.copy()
    img_modulated = apply_mod(
        block.img_norm1(img),
        1 + img_mod1.scale,
        img_mod1.shift,
        modulation_dims_img,
    )
    img_qkv = block.img_attn.qkv(img_modulated)
    img_q, img_k, img_v = img_qkv.view(
        img_qkv.shape[0], img_qkv.shape[1], 3, block.num_heads, -1
    ).permute(2, 0, 3, 1, 4)
    img_q, img_k = block.img_attn.norm(img_q, img_k, img_v)

    txt_modulated = apply_mod(
        block.txt_norm1(txt),
        1 + txt_mod1.scale,
        txt_mod1.shift,
        modulation_dims_txt,
    )
    txt_qkv = block.txt_attn.qkv(txt_modulated)
    txt_q, txt_k, txt_v = txt_qkv.view(
        txt_qkv.shape[0], txt_qkv.shape[1], 3, block.num_heads, -1
    ).permute(2, 0, 3, 1, 4)
    txt_q, txt_k = block.txt_attn.norm(txt_q, txt_k, txt_v)

    q = torch.cat((txt_q, img_q), dim=2)
    k = torch.cat((txt_k, img_k), dim=2)
    v = torch.cat((txt_v, img_v), dim=2)
    extra_options["img_slice"] = [txt.shape[1], q.shape[2]]
    for patch in transformer_patches.get("attn1_patch", ()):
        output = patch(
            q,
            k,
            v,
            pe=pe,
            attn_mask=attn_mask,
            extra_options=extra_options,
        )
        q = output.get("q", q)
        k = output.get("k", k)
        v = output.get("v", v)
        pe = output.get("pe", pe)
        attn_mask = output.get("attn_mask", attn_mask)

    attn = _cache_attention(
        q,
        k,
        v,
        pe,
        attn_mask,
        transformer_options,
        layers,
        "double",
        block_index,
        dynamic_token_count,
    )
    for patch in transformer_patches.get("attn1_output_patch", ()):
        attn = patch(attn, extra_options)

    txt_attn, img_attn = attn[:, : txt.shape[1]], attn[:, txt.shape[1] :]
    img += apply_mod(
        block.img_attn.proj(img_attn),
        img_mod1.gate,
        None,
        modulation_dims_img,
    )
    img += apply_mod(
        block.img_mlp(
            apply_mod(
                block.img_norm2(img),
                1 + img_mod2.scale,
                img_mod2.shift,
                modulation_dims_img,
            )
        ),
        img_mod2.gate,
        None,
        modulation_dims_img,
    )
    txt += apply_mod(
        block.txt_attn.proj(txt_attn),
        txt_mod1.gate,
        None,
        modulation_dims_txt,
    )
    txt += apply_mod(
        block.txt_mlp(
            apply_mod(
                block.txt_norm2(txt),
                1 + txt_mod2.scale,
                txt_mod2.shift,
                modulation_dims_txt,
            )
        ),
        txt_mod2.gate,
        None,
        modulation_dims_txt,
    )
    if txt.dtype == torch.float16:
        txt = torch.nan_to_num(txt, nan=0.0, posinf=65504, neginf=-65504)
    return {"img": img, "txt": txt}


def _single_block_full_with_cache(
    block,
    img: torch.Tensor,
    vec,
    pe,
    attn_mask,
    transformer_options,
    layers,
    block_index,
    dynamic_token_count,
    **extra_kwargs,
):
    modulation_dims = extra_kwargs.get("modulation_dims")
    if block.modulation:
        mod, _ = block.modulation(vec)
    else:
        mod = vec
    transformer_patches = transformer_options.get("patches", {})
    extra_options = transformer_options.copy()
    qkv, mlp = torch.split(
        block.linear1(
            apply_mod(
                block.pre_norm(img),
                1 + mod.scale,
                mod.shift,
                modulation_dims,
            )
        ),
        [3 * block.hidden_size, block.mlp_hidden_dim_first],
        dim=-1,
    )
    q, k, v = qkv.view(
        qkv.shape[0], qkv.shape[1], 3, block.num_heads, -1
    ).permute(2, 0, 3, 1, 4)
    q, k = block.norm(q, k, v)
    for patch in transformer_patches.get("attn1_patch", ()):
        output = patch(
            q,
            k,
            v,
            pe=pe,
            attn_mask=attn_mask,
            extra_options=extra_options,
        )
        q = output.get("q", q)
        k = output.get("k", k)
        v = output.get("v", v)
        pe = output.get("pe", pe)
        attn_mask = output.get("attn_mask", attn_mask)

    attn = _cache_attention(
        q,
        k,
        v,
        pe,
        attn_mask,
        transformer_options,
        layers,
        "single",
        block_index,
        dynamic_token_count,
    )
    for patch in transformer_patches.get("attn1_output_patch", ()):
        attn = patch(attn, extra_options)
    if block.yak_mlp:
        half = block.mlp_hidden_dim_first // 2
        mlp = block.mlp_act(mlp[..., half:]) * mlp[..., :half]
    else:
        mlp = block.mlp_act(mlp)
    output = block.linear2(torch.cat((attn, mlp), dim=2))
    img += apply_mod(output, mod.gate, None, modulation_dims)
    if img.dtype == torch.float16:
        img = torch.nan_to_num(img, nan=0.0, posinf=65504, neginf=-65504)
    return {"img": img}


def _normalize_active_indices(
    active_indices,
    generated_token_count: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(active_indices, torch.Tensor):
        if active_indices.ndim != 1 or active_indices.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "SpotEdit active generated indices must be a one-dimensional integer tensor."
            )
        values = active_indices.detach().cpu().tolist()
    else:
        values = list(active_indices)
    if not values:
        raise ValueError("SpotEdit sparse double blocks require at least one active generated token.")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError("SpotEdit active generated indices must contain only integers.")
    if values != sorted(values) or len(values) != len(set(values)):
        raise ValueError("SpotEdit active generated indices must be sorted and unique.")
    if values[0] < 0 or values[-1] >= generated_token_count:
        raise ValueError(
            "SpotEdit active generated indices are outside the generated token range; "
            f"range=[0,{generated_token_count}), observed {values}."
        )
    return torch.tensor(values, device=device, dtype=torch.long)


def _validate_sparse_accepted_cache(
    model,
    prepared: Flux2FullPassInputs,
    x: torch.Tensor,
    context: torch.Tensor,
    ref_latents,
    run_state: SpotEditRunState,
    reference_method: str,
) -> Flux2KVCache:
    accepted = run_state.accepted_cache
    if not isinstance(accepted, Flux2KVCache):
        raise Flux2CacheMismatch("SpotEdit sparse double blocks require an accepted full K/V cache.")
    metadata = accepted.metadata
    observed_profile = (
        model.hidden_size,
        model.num_heads,
        len(model.double_blocks),
        len(model.single_blocks),
    )
    observed_references = tuple(
        (int(reference.shape[-2]), int(reference.shape[-1]))
        for reference in (ref_latents or ())
    )
    failures = []
    checks = (
        (metadata.run_id == run_state.run_id, "run identity"),
        (metadata.model_id == id(model), "model identity"),
        (metadata.model_profile == observed_profile, "model profile"),
        (metadata.batch == x.shape[0], "batch"),
        (metadata.dtype == x.dtype, "dtype"),
        (metadata.device == x.device, "device"),
        (metadata.text_token_count == context.shape[1], "text token count"),
        (metadata.generated_token_count == prepared.generated_token_count, "generated token count"),
        (metadata.reference_token_counts == prepared.reference_token_counts, "reference token counts"),
        (
            metadata.generated_geometry
            == (prepared.generated_height, prepared.generated_width),
            "generated geometry",
        ),
        (metadata.reference_geometries == observed_references, "reference geometry"),
        (
            len(metadata.reference_snapshots) == len(ref_latents or ())
            and all(
                snapshot.shape == reference.shape
                and snapshot.dtype == reference.dtype
                and snapshot.device == reference.device
                and torch.equal(snapshot, reference)
                for snapshot, reference in zip(
                    metadata.reference_snapshots,
                    ref_latents or (),
                )
            ),
            "reference identity/content",
        ),
        (metadata.reference_method == reference_method, "reference placement"),
        (metadata.source_shape == run_state.source_shape, "source shape"),
        (
            metadata.source_id == run_state.run_metadata.get("source_id"),
            "source identity",
        ),
        (torch.equal(metadata.image_ids, prepared.image_ids), "image positional IDs"),
        (torch.equal(metadata.text_ids, prepared.text_ids), "text positional IDs"),
    )
    failures.extend(name for matches, name in checks if not matches)
    expected_layers = len(model.double_blocks) + len(model.single_blocks)
    if len(accepted.layers) != expected_layers:
        failures.append("layer count")
    dynamic_tokens = context.shape[1] + prepared.generated_token_count
    reference_tokens = sum(prepared.reference_token_counts)
    for layer in accepted.layers:
        expected_dynamic_shape = (
            x.shape[0],
            model.num_heads,
            dynamic_tokens,
            model.hidden_size // model.num_heads,
        )
        expected_reference_shape = (
            x.shape[0],
            model.num_heads,
            reference_tokens,
            model.hidden_size // model.num_heads,
        )
        if (
            layer.dynamic.key.shape != expected_dynamic_shape
            or layer.dynamic.value.shape != expected_dynamic_shape
        ):
            failures.append(
                f"{layer.block_type} block {layer.block_index} dynamic K/V shape"
            )
        if (
            layer.reference.key.shape != expected_reference_shape
            or layer.reference.value.shape != expected_reference_shape
        ):
            failures.append(
                f"{layer.block_type} block {layer.block_index} reference K/V shape"
            )
    if failures:
        raise Flux2CacheMismatch(
            "SpotEdit accepted K/V cache is incompatible with the sparse call: "
            + ", ".join(failures)
            + "."
        )
    return accepted


def _reconstruct_sparse_dynamic_kv(
    accepted_layer: Flux2LayerKV,
    layer_delta: Flux2LayerKVDelta,
    global_active: torch.Tensor,
) -> Flux2KVSegment:
    dynamic_k = accepted_layer.dynamic.key.detach().clone()
    dynamic_v = accepted_layer.dynamic.value.detach().clone()
    text_tokens = layer_delta.text.key.shape[2]
    dynamic_k[:, :, :text_tokens] = layer_delta.text.key
    dynamic_v[:, :, :text_tokens] = layer_delta.text.value
    dynamic_k.index_copy_(2, global_active, layer_delta.active.key)
    dynamic_v.index_copy_(2, global_active, layer_delta.active.value)
    return Flux2KVSegment(dynamic_k, dynamic_v)


def _sparse_double_block(
    block,
    img: torch.Tensor,
    txt: torch.Tensor,
    vec,
    query_pe: torch.Tensor,
    attn_mask,
    transformer_options,
    accepted_layer: Flux2LayerKV,
    text_tokens: int,
    active_indices: torch.Tensor,
    block_index: int,
    stats: dict[str, list[int]],
    modulation_dims_img=None,
    modulation_dims_txt=None,
):
    if block.modulation:
        img_mod1, img_mod2 = block.img_mod(vec)
        txt_mod1, txt_mod2 = block.txt_mod(vec)
    else:
        (img_mod1, img_mod2), (txt_mod1, txt_mod2) = vec
    transformer_patches = transformer_options.get("patches", {})
    extra_options = transformer_options.copy()

    img_modulated = apply_mod(
        block.img_norm1(img),
        1 + img_mod1.scale,
        img_mod1.shift,
        modulation_dims_img,
    )
    img_qkv = block.img_attn.qkv(img_modulated)
    stats["image_qkv_tokens"].append(img_qkv.shape[1])
    img_q, img_k, img_v = img_qkv.view(
        img_qkv.shape[0], img_qkv.shape[1], 3, block.num_heads, -1
    ).permute(2, 0, 3, 1, 4)
    img_q, img_k = block.img_attn.norm(img_q, img_k, img_v)

    txt_modulated = apply_mod(
        block.txt_norm1(txt),
        1 + txt_mod1.scale,
        txt_mod1.shift,
        modulation_dims_txt,
    )
    txt_qkv = block.txt_attn.qkv(txt_modulated)
    txt_q, txt_k, txt_v = txt_qkv.view(
        txt_qkv.shape[0], txt_qkv.shape[1], 3, block.num_heads, -1
    ).permute(2, 0, 3, 1, 4)
    txt_q, txt_k = block.txt_attn.norm(txt_q, txt_k, txt_v)

    q = torch.cat((txt_q, img_q), dim=2)
    fresh_k = torch.cat((txt_k, img_k), dim=2)
    fresh_v = torch.cat((txt_v, img_v), dim=2)
    extra_options["img_slice"] = [text_tokens, text_tokens + img.shape[1]]
    for patch in transformer_patches.get("attn1_patch", ()):
        output = patch(
            q,
            fresh_k,
            fresh_v,
            pe=query_pe,
            attn_mask=attn_mask,
            extra_options=extra_options,
        )
        q = output.get("q", q)
        fresh_k = output.get("k", fresh_k)
        fresh_v = output.get("v", fresh_v)
        query_pe = output.get("pe", query_pe)
        attn_mask = output.get("attn_mask", attn_mask)

    q = flux_math.apply_rope1(q, query_pe)
    fresh_k = flux_math.apply_rope1(fresh_k, query_pe)
    global_active = active_indices + text_tokens
    layer_delta = Flux2LayerKVDelta(
        "double",
        block_index,
        Flux2KVSegment(
            fresh_k[:, :, :text_tokens].detach().clone(),
            fresh_v[:, :, :text_tokens].detach().clone(),
        ),
        Flux2KVSegment(
            fresh_k[:, :, text_tokens:].detach().clone(),
            fresh_v[:, :, text_tokens:].detach().clone(),
        ),
    )
    dynamic = _reconstruct_sparse_dynamic_kv(
        accepted_layer,
        layer_delta,
        global_active,
    )
    full_k = torch.cat((dynamic.key, accepted_layer.reference.key), dim=2)
    full_v = torch.cat((dynamic.value, accepted_layer.reference.value), dim=2)

    stats["query_lengths"].append(q.shape[2])
    stats["key_value_lengths"].append(full_k.shape[2])
    attn = flux_math.optimized_attention(
        q,
        full_k,
        full_v,
        q.shape[1],
        skip_reshape=True,
        mask=attn_mask,
        transformer_options=transformer_options,
    )
    for patch in transformer_patches.get("attn1_output_patch", ()):
        attn = patch(attn, extra_options)

    txt_attn, img_attn = attn[:, :text_tokens], attn[:, text_tokens:]
    projected = block.img_attn.proj(img_attn)
    stats["image_projection_tokens"].append(projected.shape[1])
    img += apply_mod(projected, img_mod1.gate, None, modulation_dims_img)
    img_mlp = block.img_mlp(
        apply_mod(
            block.img_norm2(img),
            1 + img_mod2.scale,
            img_mod2.shift,
            modulation_dims_img,
        )
    )
    stats["image_mlp_tokens"].append(img_mlp.shape[1])
    img += apply_mod(img_mlp, img_mod2.gate, None, modulation_dims_img)
    txt += apply_mod(
        block.txt_attn.proj(txt_attn),
        txt_mod1.gate,
        None,
        modulation_dims_txt,
    )
    txt += apply_mod(
        block.txt_mlp(
            apply_mod(
                block.txt_norm2(txt),
                1 + txt_mod2.scale,
                txt_mod2.shift,
                modulation_dims_txt,
            )
        ),
        txt_mod2.gate,
        None,
        modulation_dims_txt,
    )
    if txt.dtype == torch.float16:
        txt = torch.nan_to_num(txt, nan=0.0, posinf=65504, neginf=-65504)
    return img, txt, layer_delta


def prepare_flux2_full_pass_inputs(
    model: comfy.ldm.flux.model.Flux,
    x: torch.Tensor,
    context: torch.Tensor,
    ref_latents: list[torch.Tensor] | None,
    transformer_options: dict,
    ref_latents_method: str,
) -> Flux2FullPassInputs:
    if ref_latents_method != "index":
        raise ValueError(
            "SpotEdit full-pass FLUX.2 executor requires ref_latents_method='index'; "
            f"observed {ref_latents_method!r}."
        )

    batch, _, original_height, original_width = x.shape
    patch_size = model.patch_size
    generated_height = (original_height + patch_size // 2) // patch_size
    generated_width = (original_width + patch_size // 2) // patch_size
    image_tokens, image_ids = model.process_img(
        x,
        transformer_options=transformer_options,
    )
    generated_token_count = image_tokens.shape[1]
    reference_token_counts = []
    reference_index = 0

    if ref_latents is not None:
        for reference in ref_latents:
            reference_index += model.params.ref_index_scale
            reference_tokens, reference_ids = model.process_img(
                reference,
                index=reference_index,
                h_offset=0,
                w_offset=0,
                transformer_options=transformer_options,
            )
            image_tokens = torch.cat((image_tokens, reference_tokens), dim=1)
            image_ids = torch.cat((image_ids, reference_ids), dim=1)
            reference_token_counts.append(reference_tokens.shape[1])

        transformer_options = transformer_options.copy()
        transformer_options["reference_image_num_tokens"] = reference_token_counts

    text_ids = torch.zeros(
        (batch, context.shape[1], len(model.params.axes_dim)),
        device=x.device,
        dtype=torch.float32,
    )
    for axis in model.params.txt_ids_dims:
        text_ids[:, :, axis] = torch.linspace(
            0,
            context.shape[1] - 1,
            steps=context.shape[1],
            device=x.device,
            dtype=torch.float32,
        )

    return Flux2FullPassInputs(
        image_tokens=image_tokens,
        image_ids=image_ids,
        text_ids=text_ids,
        generated_token_count=generated_token_count,
        reference_token_counts=tuple(reference_token_counts),
        generated_height=generated_height,
        generated_width=generated_width,
        original_height=original_height,
        original_width=original_width,
        transformer_options=transformer_options,
    )


def sparse_double_blocks_forward(
    model: comfy.ldm.flux.model.Flux,
    x: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    active_indices,
    run_state: SpotEditRunState,
    y: torch.Tensor | None = None,
    guidance: torch.Tensor | None = None,
    ref_latents: list[torch.Tensor] | None = None,
    control=None,
    transformer_options: dict | None = None,
    **kwargs,
) -> Flux2SparseDoubleResult:
    if not isinstance(model, comfy.ldm.flux.model.Flux):
        raise TypeError(
            "SpotEdit sparse double blocks require comfy.ldm.flux.model.Flux; "
            f"observed {type(model).__name__}."
        )
    if control is not None:
        raise ValueError("SpotEdit sparse double-block qualification does not support control residuals.")
    if kwargs.get("attention_mask") is not None:
        raise ValueError("SpotEdit sparse double-block qualification does not support attention masks.")
    if not isinstance(run_state, SpotEditRunState) or run_state.cleared:
        raise ValueError("SpotEdit sparse double blocks require a live run-local state.")
    if transformer_options is None:
        transformer_options = {}
    reference_method = kwargs.get("ref_latents_method", model.params.default_ref_method)
    prepared = prepare_flux2_full_pass_inputs(
        model,
        x,
        context,
        ref_latents,
        transformer_options,
        reference_method,
    )
    transformer_options = prepared.transformer_options
    accepted = _validate_sparse_accepted_cache(
        model,
        prepared,
        x,
        context,
        ref_latents,
        run_state,
        reference_method,
    )
    active = _normalize_active_indices(
        active_indices,
        prepared.generated_token_count,
        x.device,
    )
    active_raw = prepared.image_tokens[:, : prepared.generated_token_count].index_select(
        1,
        active,
    )
    img = model.img_in(active_raw)
    vec = model.time_in(timestep_embedding(timestep, 256).to(img.dtype))
    if model.params.guidance_embed and guidance is not None:
        vec = vec + model.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))
    if model.vector_in is not None:
        if y is None:
            y = torch.zeros(
                (img.shape[0], model.params.vec_in_dim),
                device=img.device,
                dtype=img.dtype,
            )
        vec = vec + model.vector_in(y[:, : model.params.vec_in_dim])
    vector = vec
    txt = model.txt_norm(context) if model.txt_norm is not None else context
    txt = model.txt_in(txt)

    active_image_ids = prepared.image_ids[:, : prepared.generated_token_count].index_select(
        1,
        active,
    )
    text_ids = prepared.text_ids
    for patch in transformer_options.get("patches", {}).get("post_input", ()):
        output = patch(
            {
                "img": img,
                "txt": txt,
                "img_ids": active_image_ids,
                "txt_ids": text_ids,
                "transformer_options": transformer_options,
            }
        )
        img = output["img"]
        txt = output["txt"]
        active_image_ids = output["img_ids"]
        text_ids = output["txt_ids"]
    expected_active_ids = accepted.metadata.image_ids[:, : prepared.generated_token_count].index_select(
        1,
        active,
    )
    if not torch.equal(active_image_ids, expected_active_ids) or not torch.equal(
        text_ids,
        accepted.metadata.text_ids,
    ):
        raise ValueError(
            "SpotEdit sparse post-input patches changed positional IDs relative to the accepted cache."
        )

    full_ids = torch.cat((accepted.metadata.text_ids, accepted.metadata.image_ids), dim=1)
    full_pe = model.pe_embedder(full_ids)
    query_positions = torch.cat(
        (
            torch.arange(context.shape[1], device=x.device),
            active + context.shape[1],
        )
    )
    query_pe = full_pe.index_select(2, query_positions)
    if model.params.global_modulation:
        vec = (
            model.double_stream_modulation_img(vec),
            model.double_stream_modulation_txt(vec),
        )

    accepted_by_identity = {
        (layer.block_type, layer.block_index): layer for layer in accepted.layers
    }
    replacement_blocks = transformer_options.get("patches_replace", {}).get("dit", {})
    candidate_double = []
    stats = {
        "image_qkv_tokens": [],
        "image_projection_tokens": [],
        "image_mlp_tokens": [],
        "query_lengths": [],
        "key_value_lengths": [],
    }
    transformer_options = transformer_options.copy()
    transformer_options["total_blocks"] = len(model.double_blocks)
    transformer_options["block_type"] = "double"
    for index, block in enumerate(model.double_blocks):
        transformer_options["block_index"] = index
        accepted_layer = accepted_by_identity.get(("double", index))
        if accepted_layer is None:
            raise ValueError(f"SpotEdit accepted cache is missing double block {index}.")

        def original(args, block=block, index=index, accepted_layer=accepted_layer):
            sparse_img, sparse_txt, cache_layer = _sparse_double_block(
                block,
                img=args["img"],
                txt=args["txt"],
                vec=args["vec"],
                query_pe=args["pe"],
                attn_mask=args.get("attn_mask"),
                transformer_options=args["transformer_options"],
                accepted_layer=accepted_layer,
                text_tokens=context.shape[1],
                active_indices=active,
                block_index=index,
                stats=stats,
            )
            candidate_double.append(cache_layer)
            return {"img": sparse_img, "txt": sparse_txt}

        args = {
            "img": img,
            "txt": txt,
            "vec": vec,
            "pe": query_pe,
            "attn_mask": None,
            "transformer_options": transformer_options,
        }
        replacement = replacement_blocks.get(("double_block", index))
        output = replacement(args, {"original_block": original}) if replacement else original(args)
        img, txt = output["img"], output["txt"]

    if len(candidate_double) != len(model.double_blocks):
        raise RuntimeError(
            "SpotEdit sparse double cache is incomplete; "
            f"expected {len(model.double_blocks)}, observed {len(candidate_double)}."
        )
    candidate_cache = Flux2SparseKVDelta(
        metadata=accepted.metadata,
        base_cache=accepted,
        base_generation=run_state.accepted_cache_generation,
        active_indices=active,
        reference_layers=tuple(layer.reference for layer in accepted.layers),
        layers=tuple(candidate_double),
    )
    reference_tokens = sum(prepared.reference_token_counts)
    return Flux2SparseDoubleResult(
        text_hidden=txt,
        active_image_hidden=img,
        active_indices=active,
        candidate_cache=candidate_cache,
        stats=Flux2SparseDoubleStats(
            generated_tokens=prepared.generated_token_count,
            active_generated_tokens=active.numel(),
            reference_tokens=reference_tokens,
            img_in_tokens=active_raw.shape[1],
            image_qkv_tokens=tuple(stats["image_qkv_tokens"]),
            image_projection_tokens=tuple(stats["image_projection_tokens"]),
            image_mlp_tokens=tuple(stats["image_mlp_tokens"]),
            query_lengths=tuple(stats["query_lengths"]),
            key_value_lengths=tuple(stats["key_value_lengths"]),
        ),
        vector=vector,
        query_pe=query_pe,
    )


def _sparse_single_block(
    block,
    hidden: torch.Tensor,
    vec,
    query_pe: torch.Tensor,
    attn_mask,
    transformer_options,
    accepted_layer: Flux2LayerKV,
    text_tokens: int,
    active_indices: torch.Tensor,
    block_index: int,
    stats: dict[str, list[int]],
    modulation_dims=None,
):
    if block.modulation:
        mod, _ = block.modulation(vec)
    else:
        mod = vec
    transformer_patches = transformer_options.get("patches", {})
    extra_options = transformer_options.copy()
    qkv, mlp = torch.split(
        block.linear1(
            apply_mod(
                block.pre_norm(hidden),
                1 + mod.scale,
                mod.shift,
                modulation_dims,
            )
        ),
        [3 * block.hidden_size, block.mlp_hidden_dim_first],
        dim=-1,
    )
    stats["linear1_tokens"].append(hidden.shape[1])
    q, fresh_k, fresh_v = qkv.view(
        qkv.shape[0], qkv.shape[1], 3, block.num_heads, -1
    ).permute(2, 0, 3, 1, 4)
    q, fresh_k = block.norm(q, fresh_k, fresh_v)
    for patch in transformer_patches.get("attn1_patch", ()):
        output = patch(
            q,
            fresh_k,
            fresh_v,
            pe=query_pe,
            attn_mask=attn_mask,
            extra_options=extra_options,
        )
        q = output.get("q", q)
        fresh_k = output.get("k", fresh_k)
        fresh_v = output.get("v", fresh_v)
        query_pe = output.get("pe", query_pe)
        attn_mask = output.get("attn_mask", attn_mask)

    q = flux_math.apply_rope1(q, query_pe)
    fresh_k = flux_math.apply_rope1(fresh_k, query_pe)
    global_active = active_indices + text_tokens
    layer_delta = Flux2LayerKVDelta(
        "single",
        block_index,
        Flux2KVSegment(
            fresh_k[:, :, :text_tokens].detach().clone(),
            fresh_v[:, :, :text_tokens].detach().clone(),
        ),
        Flux2KVSegment(
            fresh_k[:, :, text_tokens:].detach().clone(),
            fresh_v[:, :, text_tokens:].detach().clone(),
        ),
    )
    dynamic = _reconstruct_sparse_dynamic_kv(
        accepted_layer,
        layer_delta,
        global_active,
    )
    full_k = torch.cat((dynamic.key, accepted_layer.reference.key), dim=2)
    full_v = torch.cat((dynamic.value, accepted_layer.reference.value), dim=2)

    stats["query_lengths"].append(q.shape[2])
    stats["key_value_lengths"].append(full_k.shape[2])
    attn = flux_math.optimized_attention(
        q,
        full_k,
        full_v,
        q.shape[1],
        skip_reshape=True,
        mask=attn_mask,
        transformer_options=transformer_options,
    )
    for patch in transformer_patches.get("attn1_output_patch", ()):
        attn = patch(attn, extra_options)
    if block.yak_mlp:
        half = block.mlp_hidden_dim_first // 2
        mlp = block.mlp_act(mlp[..., half:]) * mlp[..., :half]
    else:
        mlp = block.mlp_act(mlp)
    stats["mlp_tokens"].append(mlp.shape[1])
    output = block.linear2(torch.cat((attn, mlp), dim=2))
    stats["linear2_tokens"].append(output.shape[1])
    hidden += apply_mod(output, mod.gate, None, modulation_dims)
    if hidden.dtype == torch.float16:
        hidden = torch.nan_to_num(hidden, nan=0.0, posinf=65504, neginf=-65504)
    return hidden, layer_delta


def sparse_transformer_forward(
    model: comfy.ldm.flux.model.Flux,
    x: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    active_indices,
    run_state: SpotEditRunState,
    y: torch.Tensor | None = None,
    guidance: torch.Tensor | None = None,
    ref_latents: list[torch.Tensor] | None = None,
    control=None,
    transformer_options: dict | None = None,
    **kwargs,
) -> Flux2SparseTransformerResult:
    """Run a complete sparse transformer without publishing or scattering its result."""
    if transformer_options is None:
        transformer_options = {}
    double_result = sparse_double_blocks_forward(
        model,
        x,
        timestep,
        context,
        active_indices,
        run_state,
        y=y,
        guidance=guidance,
        ref_latents=ref_latents,
        control=control,
        transformer_options=transformer_options,
        **kwargs,
    )
    accepted = run_state.accepted_cache
    accepted_by_identity = {
        (layer.block_type, layer.block_index): layer for layer in accepted.layers
    }
    hidden = torch.cat(
        (double_result.text_hidden, double_result.active_image_hidden), dim=1
    )
    vec = double_result.vector
    if model.params.global_modulation:
        vec, _ = model.single_stream_modulation(vec)

    replacement_blocks = transformer_options.get("patches_replace", {}).get("dit", {})
    candidate_single = []
    stats = {
        "linear1_tokens": [],
        "mlp_tokens": [],
        "linear2_tokens": [],
        "query_lengths": [],
        "key_value_lengths": [],
    }
    execution_options = transformer_options.copy()
    execution_options["total_blocks"] = len(model.single_blocks)
    execution_options["block_type"] = "single"
    execution_options["img_slice"] = [context.shape[1], hidden.shape[1]]
    for index, block in enumerate(model.single_blocks):
        execution_options["block_index"] = index
        accepted_layer = accepted_by_identity.get(("single", index))
        if accepted_layer is None:
            raise ValueError(f"SpotEdit accepted cache is missing single block {index}.")

        def original(args, block=block, index=index, accepted_layer=accepted_layer):
            sparse_hidden, cache_layer = _sparse_single_block(
                block,
                hidden=args["img"],
                vec=args["vec"],
                query_pe=args["pe"],
                attn_mask=args.get("attn_mask"),
                transformer_options=args["transformer_options"],
                accepted_layer=accepted_layer,
                text_tokens=context.shape[1],
                active_indices=double_result.active_indices,
                block_index=index,
                stats=stats,
            )
            candidate_single.append(cache_layer)
            return {"img": sparse_hidden}

        args = {
            "img": hidden,
            "vec": vec,
            "pe": double_result.query_pe,
            "attn_mask": None,
            "transformer_options": execution_options,
        }
        replacement = replacement_blocks.get(("single_block", index))
        output = replacement(args, {"original_block": original}) if replacement else original(args)
        hidden = output["img"]

    if len(candidate_single) != len(model.single_blocks):
        raise RuntimeError(
            "SpotEdit sparse single cache is incomplete; "
            f"expected {len(model.single_blocks)}, observed {len(candidate_single)}. "
            "A dit replacement must compose the supplied original_block."
        )
    double_layers = double_result.candidate_cache.layers
    candidate_layers = double_layers + tuple(candidate_single)
    expected_layers = len(model.double_blocks) + len(model.single_blocks)
    if len(candidate_layers) != expected_layers:
        raise RuntimeError(
            "SpotEdit complete sparse cache is incomplete; "
            f"expected {expected_layers}, observed {len(candidate_layers)}."
        )
    candidate_cache = Flux2SparseKVDelta(
        metadata=accepted.metadata,
        base_cache=accepted,
        base_generation=run_state.accepted_cache_generation,
        active_indices=double_result.active_indices,
        reference_layers=double_result.candidate_cache.reference_layers,
        layers=candidate_layers,
    )
    active_hidden = hidden[:, context.shape[1] :]
    active_velocity = model.final_layer(active_hidden, double_result.vector)
    single_stats = Flux2SparseSingleStats(
        linear1_tokens=tuple(stats["linear1_tokens"]),
        mlp_tokens=tuple(stats["mlp_tokens"]),
        linear2_tokens=tuple(stats["linear2_tokens"]),
        query_lengths=tuple(stats["query_lengths"]),
        key_value_lengths=tuple(stats["key_value_lengths"]),
        final_layer_tokens=active_hidden.shape[1],
    )
    return Flux2SparseTransformerResult(
        active_indices=double_result.active_indices,
        active_velocity_tokens=active_velocity,
        candidate_cache=candidate_cache,
        double_stats=double_result.stats,
        single_stats=single_stats,
    )


def reconstruct_sparse_flux2_output(
    sparse: Flux2SparseTransformerResult,
    model_input: torch.Tensor,
    source: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Form the complete native velocity output from active and reused tokens."""
    if model_input.ndim != 4 or source.shape != model_input.shape:
        raise ValueError(
            "SpotEdit velocity reconstruction requires aligned [B,128,H,W] model input and source; "
            f"input={tuple(model_input.shape)}, source={tuple(source.shape)}."
        )
    if model_input.shape[0] != 1:
        raise ValueError(
            "SpotEdit velocity reconstruction requires batch one; "
            f"observed {tuple(model_input.shape)}."
        )
    if not isinstance(sigma, torch.Tensor) or sigma.numel() != model_input.shape[0]:
        raise ValueError(
            "SpotEdit velocity reconstruction requires one sigma per batch item; "
            f"observed {getattr(sigma, 'shape', None)}."
        )
    output_dtype = sparse.active_velocity_tokens.dtype
    output_device = sparse.active_velocity_tokens.device
    sigma = sigma.to(device=output_device, dtype=output_dtype).view(-1, 1, 1)
    if not bool(torch.isfinite(sigma).all()) or bool((sigma == 0).any()):
        raise ValueError(
            "SpotEdit sparse velocity reconstruction requires finite nonzero sigma; "
            f"observed {sigma.flatten().tolist()}."
        )
    height, width = model_input.shape[-2:]
    generated_tokens = height * width
    if sparse.active_indices.ndim != 1 or sparse.active_velocity_tokens.shape != (
        model_input.shape[0], sparse.active_indices.numel(), model_input.shape[1]
    ):
        raise ValueError(
            "SpotEdit sparse active velocity shape does not match active indices; "
            f"indices={tuple(sparse.active_indices.shape)}, velocity={tuple(sparse.active_velocity_tokens.shape)}."
        )
    if sparse.active_indices.numel() > generated_tokens:
        raise ValueError("SpotEdit sparse active-token count exceeds the generated grid.")
    current_tokens = model_input.to(device=output_device, dtype=output_dtype).permute(
        0, 2, 3, 1
    ).reshape(model_input.shape[0], generated_tokens, model_input.shape[1])
    source_tokens = source.to(device=output_device, dtype=output_dtype).permute(
        0, 2, 3, 1
    ).reshape(model_input.shape[0], generated_tokens, model_input.shape[1])
    full_velocity = (current_tokens - source_tokens) / sigma
    active = sparse.active_indices.to(device=output_device, dtype=torch.long)
    full_velocity.index_copy_(1, active, sparse.active_velocity_tokens)
    output = full_velocity.reshape(
        model_input.shape[0], height, width, model_input.shape[1]
    ).permute(0, 3, 1, 2).contiguous()
    if output.shape != model_input.shape or output.device != output_device or output.dtype != output_dtype:
        raise RuntimeError(
            "SpotEdit sparse output validation failed; "
            f"output={tuple(output.shape)}/{output.device}/{output.dtype}."
        )
    if not bool(torch.isfinite(output).all()):
        raise ValueError("SpotEdit sparse output contains NaN or Inf values.")
    return output


def full_pass_flux2_forward(
    model: comfy.ldm.flux.model.Flux,
    x: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    y: torch.Tensor | None = None,
    guidance: torch.Tensor | None = None,
    ref_latents: list[torch.Tensor] | None = None,
    control=None,
    transformer_options: dict | None = None,
    run_state: SpotEditRunState | None = None,
    **kwargs,
) -> torch.Tensor:
    if not isinstance(model, comfy.ldm.flux.model.Flux):
        raise TypeError(
            "SpotEdit full-pass executor requires comfy.ldm.flux.model.Flux; "
            f"observed {type(model).__name__}."
        )
    if transformer_options is None:
        transformer_options = {}
    ref_latents_method = kwargs.get(
        "ref_latents_method",
        model.params.default_ref_method,
    )
    prepared = prepare_flux2_full_pass_inputs(
        model,
        x,
        context,
        ref_latents,
        transformer_options,
        ref_latents_method,
    )
    cache_layers: list[Flux2LayerKV] = []
    execution_options = prepared.transformer_options.copy()
    patches_replace = execution_options.get("patches_replace", {}).copy()
    existing_dit = patches_replace.get("dit", {})
    cache_dit = existing_dit.copy()

    def double_replacement(block, block_index, existing):
        def replacement(args, wrappers):
            def original(current):
                return _double_block_full_with_cache(
                    block,
                    img=current["img"],
                    txt=current["txt"],
                    vec=current["vec"],
                    pe=current["pe"],
                    attn_mask=current.get("attn_mask"),
                    transformer_options=current.get("transformer_options", {}),
                    layers=cache_layers,
                    block_index=block_index,
                    dynamic_token_count=context.shape[1] + prepared.generated_token_count,
                )

            if existing is not None:
                return existing(args, {"original_block": original})
            return original(args)

        return replacement

    def single_replacement(block, block_index, existing):
        def replacement(args, wrappers):
            def original(current):
                return _single_block_full_with_cache(
                    block,
                    img=current["img"],
                    vec=current["vec"],
                    pe=current["pe"],
                    attn_mask=current.get("attn_mask"),
                    transformer_options=current.get("transformer_options", {}),
                    layers=cache_layers,
                    block_index=block_index,
                    dynamic_token_count=context.shape[1] + prepared.generated_token_count,
                )

            if existing is not None:
                return existing(args, {"original_block": original})
            return original(args)

        return replacement

    for index, block in enumerate(model.double_blocks):
        identity = ("double_block", index)
        cache_dit[identity] = double_replacement(
            block,
            index,
            existing_dit.get(identity),
        )
    for index, block in enumerate(model.single_blocks):
        identity = ("single_block", index)
        cache_dit[identity] = single_replacement(
            block,
            index,
            existing_dit.get(identity),
        )
    patches_replace["dit"] = cache_dit
    execution_options["patches_replace"] = patches_replace

    output = model.forward_orig(
        prepared.image_tokens,
        prepared.image_ids,
        context,
        prepared.text_ids,
        timestep,
        y,
        guidance,
        control,
        timestep_zero_index=None,
        transformer_options=execution_options,
        attn_mask=kwargs.get("attention_mask"),
    )
    expected_layers = len(model.double_blocks) + len(model.single_blocks)
    if len(cache_layers) != expected_layers:
        raise RuntimeError(
            "SpotEdit full-pass K/V cache is incomplete; "
            f"expected {expected_layers} layers, observed {len(cache_layers)}."
        )
    generated = output[:, : prepared.generated_token_count]
    result = rearrange(
        generated,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=prepared.generated_height,
        w=prepared.generated_width,
        ph=model.patch_size,
        pw=model.patch_size,
    )[:, :, : prepared.original_height, : prepared.original_width]
    if run_state is not None:
        first_key = cache_layers[0].dynamic.key
        metadata = Flux2KVMetadata(
            run_id=run_state.run_id,
            model_id=id(model),
            model_profile=(
                model.hidden_size,
                model.num_heads,
                len(model.double_blocks),
                len(model.single_blocks),
            ),
            batch=x.shape[0],
            dtype=first_key.dtype,
            device=first_key.device,
            text_token_count=context.shape[1],
            generated_token_count=prepared.generated_token_count,
            reference_token_counts=prepared.reference_token_counts,
            generated_geometry=(prepared.generated_height, prepared.generated_width),
            reference_geometries=tuple(
                (int(reference.shape[-2]), int(reference.shape[-1]))
                for reference in (ref_latents or ())
            ),
            reference_snapshots=tuple(
                reference.detach().clone()
                for reference in (ref_latents or ())
            ),
            reference_method=ref_latents_method,
            image_ids=prepared.image_ids.detach().clone(),
            text_ids=prepared.text_ids.detach().clone(),
            source_shape=run_state.source_shape,
            source_id=run_state.run_metadata.get("source_id"),
        )
        run_state.set_candidate_cache(
            Flux2KVCache(metadata=metadata, layers=tuple(cache_layers))
        )
    return result
