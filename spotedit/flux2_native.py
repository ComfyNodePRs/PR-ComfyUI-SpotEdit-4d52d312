from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from einops import rearrange

import comfy.ldm.flux.model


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
        transformer_options=prepared.transformer_options,
        attn_mask=kwargs.get("attention_mask"),
    )
    generated = output[:, : prepared.generated_token_count]
    return rearrange(
        generated,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=prepared.generated_height,
        w=prepared.generated_width,
        ph=model.patch_size,
        pw=model.patch_size,
    )[:, :, : prepared.original_height, : prepared.original_width]
