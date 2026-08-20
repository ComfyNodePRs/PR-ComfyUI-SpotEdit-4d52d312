from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import torch
from einops import rearrange

import comfy.ldm.flux.model
import comfy.ldm.flux.math as flux_math
from comfy.ldm.flux.layers import apply_mod

from .state import SpotEditRunState


@dataclass(frozen=True)
class Flux2LayerKV:
    block_type: str
    block_index: int
    key: torch.Tensor
    value: torch.Tensor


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
) -> torch.Tensor:
    if pe is not None:
        q, k = flux_math.apply_rope(q, k, pe)
    layers.append(
        Flux2LayerKV(
            block_type=block_type,
            block_index=block_index,
            key=k.detach().clone(),
            value=v.detach().clone(),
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
        first_key = cache_layers[0].key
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
