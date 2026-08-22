from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

import comfy.ldm.models.autoencoder
import comfy.model_management
import comfy.sd

from .state import SpotEditRunState


@dataclass(frozen=True)
class Flux2VAEFeatures:
    conv_in: torch.Tensor
    mid_block: torch.Tensor
    up_block_0: torch.Tensor

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.conv_in, self.mid_block, self.up_block_0


def validate_native_flux2_vae(vae: Any) -> None:
    if not isinstance(vae, comfy.sd.VAE):
        raise ValueError(
            "SpotEdit token-LPIPS requires a native comfy.sd.VAE; "
            f"observed {type(vae).__name__}."
        )
    if getattr(vae, "latent_channels", None) != 128:
        raise ValueError(
            "SpotEdit token-LPIPS requires a FLUX.2 VAE with 128 packed latent channels; "
            f"observed {getattr(vae, 'latent_channels', None)}."
        )
    first_stage = getattr(vae, "first_stage_model", None)
    if not isinstance(first_stage, comfy.ldm.models.autoencoder.AutoencoderKL):
        raise ValueError(
            "SpotEdit token-LPIPS requires native AutoencoderKL first-stage structure; "
            f"observed {type(first_stage).__name__}."
        )

    bn = getattr(first_stage, "bn", None)
    decoder = getattr(first_stage, "decoder", None)
    missing = []
    if not isinstance(bn, torch.nn.BatchNorm2d) or tuple(bn.running_mean.shape) != (128,):
        missing.append("bn[128]")
    if list(getattr(first_stage, "ps", ())) != [2, 2]:
        missing.append("2x2 latent packing")
    if not hasattr(first_stage, "post_quant_conv"):
        missing.append("post_quant_conv")
    if decoder is None or not hasattr(decoder, "conv_in"):
        missing.append("decoder.conv_in")
    mid = getattr(decoder, "mid", None)
    for name in ("block_1", "attn_1", "block_2"):
        if mid is None or not hasattr(mid, name):
            missing.append(f"decoder.mid.{name}")
    up = getattr(decoder, "up", ())
    if len(up) < 4:
        missing.append("decoder.up[0:4]")
    else:
        stage = up[3]
        if not hasattr(stage, "block"):
            missing.append("decoder.up[3].block")
        if not hasattr(stage, "attn"):
            missing.append("decoder.up[3].attn")
        if not hasattr(stage, "upsample"):
            missing.append("decoder.up[3].upsample")
    if missing:
        raise ValueError(
            "SpotEdit token-LPIPS requires the qualified native FLUX.2 VAE structure; "
            f"missing {missing}."
        )


def _validate_latent(name: str, latent: torch.Tensor) -> tuple[int, int]:
    if not isinstance(latent, torch.Tensor):
        raise TypeError(
            f"SpotEdit token-LPIPS {name} must be a torch.Tensor; observed {type(latent).__name__}."
        )
    if latent.ndim != 4 or latent.shape[0] != 1 or latent.shape[1] != 128:
        raise ValueError(
            f"SpotEdit token-LPIPS {name} must have shape [1,128,H,W]; "
            f"observed {tuple(latent.shape)}."
        )
    if latent.shape[2] < 1 or latent.shape[3] < 1:
        raise ValueError(
            f"SpotEdit token-LPIPS {name} requires positive rectangular geometry; "
            f"observed {tuple(latent.shape[2:])}."
        )
    return int(latent.shape[2]), int(latent.shape[3])


def _unpack_flux2_latent(packed: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = packed.shape
    latent_channels = channels // 4
    unpacked = packed.reshape(batch, latent_channels, 2, 2, height, width)
    unpacked = unpacked.permute(0, 1, 4, 2, 5, 3)
    return unpacked.reshape(batch, latent_channels, height * 2, width * 2)


def _run_first_up_stage(decoder, hidden: torch.Tensor) -> torch.Tensor:
    stage = decoder.up[3]
    temb = None
    for index, block in enumerate(stage.block):
        hidden = block(hidden, temb, None, None)
        if index < len(stage.attn):
            hidden = stage.attn[index](hidden)
    return stage.upsample(hidden, None, None)


@torch.no_grad()
def extract_native_flux2_vae_features(
    vae: comfy.sd.VAE,
    latent: torch.Tensor,
) -> Flux2VAEFeatures:
    validate_native_flux2_vae(vae)
    _validate_latent("latent", latent)

    with comfy.model_management.cuda_device_context(vae.device):
        memory_required = vae.memory_used_decode(latent.shape, vae.vae_dtype)
        comfy.model_management.load_models_gpu(
            [vae.patcher],
            memory_required=memory_required,
            force_full_load=vae.disable_offload,
        )

        first_stage = vae.first_stage_model
        decoder = first_stage.decoder
        packed = latent.to(device=vae.device, dtype=vae.vae_dtype)
        mean = first_stage.bn.running_mean.view(1, -1, 1, 1).to(
            device=vae.device,
            dtype=vae.vae_dtype,
        )
        variance = first_stage.bn.running_var.view(1, -1, 1, 1).to(
            device=vae.device,
            dtype=vae.vae_dtype,
        )
        epsilon = getattr(first_stage, "bn_eps", first_stage.bn.eps)
        packed = packed * torch.sqrt(variance + epsilon) + mean
        unpacked = _unpack_flux2_latent(packed)

        conv_in = decoder.conv_in(unpacked)
        hidden = decoder.mid.block_1(conv_in, None)
        hidden = decoder.mid.attn_1(hidden)
        mid_block = decoder.mid.block_2(hidden, None)
        up_block_0 = _run_first_up_stage(decoder, mid_block)
        return Flux2VAEFeatures(conv_in, mid_block, up_block_0)


def _source_cache_key(
    state: SpotEditRunState,
    vae: comfy.sd.VAE,
    source: torch.Tensor,
) -> tuple[Any, ...]:
    source_id = id(source)
    owned_source_id = state.run_metadata.get("source_id")
    if owned_source_id is not None and owned_source_id != source_id:
        raise ValueError(
            "SpotEdit token-LPIPS source does not match the owned source snapshot "
            f"for this run; expected identity {owned_source_id}, observed {source_id}."
        )
    source_version = None if source.is_inference() else source._version
    return (
        state.run_id,
        source_id,
        source.untyped_storage().data_ptr(),
        source_version,
        tuple(source.shape),
        source.dtype,
        str(source.device),
        id(vae),
        str(vae.device),
        vae.vae_dtype,
    )


@torch.no_grad()
def get_run_source_features(
    state: SpotEditRunState,
    vae: comfy.sd.VAE,
    source: torch.Tensor,
) -> Flux2VAEFeatures:
    if state.cleared:
        raise RuntimeError("SpotEdit token-LPIPS cannot use a cleared sampling-run state.")
    _validate_latent("source", source)
    if tuple(source.shape) != state.source_shape:
        raise ValueError(
            "SpotEdit token-LPIPS source shape does not match the current run; "
            f"run={state.source_shape}, source={tuple(source.shape)}."
        )
    key = _source_cache_key(state, vae, source)
    if state.source_feature_cache_key == key and isinstance(
        state.source_feature_cache, Flux2VAEFeatures
    ):
        return state.source_feature_cache

    state.clear_source_feature_cache()
    features = extract_native_flux2_vae_features(vae, source)
    state.source_feature_cache_key = key
    state.source_feature_cache = features
    return features


@torch.no_grad()
def native_flux2_token_lpips(
    vae: comfy.sd.VAE,
    source: torch.Tensor,
    candidate: torch.Tensor,
    state: SpotEditRunState | None = None,
) -> torch.Tensor:
    source_hw = _validate_latent("source", source)
    candidate_hw = _validate_latent("candidate", candidate)
    if candidate.shape != source.shape:
        raise ValueError(
            "SpotEdit token-LPIPS requires token-aligned source and candidate latents; "
            f"source={tuple(source.shape)}, candidate={tuple(candidate.shape)}."
        )
    if source_hw != candidate_hw:
        raise ValueError(
            f"SpotEdit token-LPIPS geometry mismatch: source={source_hw}, candidate={candidate_hw}."
        )

    candidate_features = extract_native_flux2_vae_features(vae, candidate)
    if state is None:
        source_features = extract_native_flux2_vae_features(vae, source)
    else:
        source_features = get_run_source_features(state, vae, source)

    target_hw = (source_hw[0] * 2, source_hw[1] * 2)
    differences = []
    for candidate_feature, source_feature in zip(
        candidate_features.tensors(), source_features.tensors()
    ):
        candidate_normalized = F.normalize(candidate_feature, dim=1)
        source_normalized = F.normalize(source_feature, dim=1)
        difference = (candidate_normalized - source_normalized).pow(2).sum(
            dim=1,
            keepdim=True,
        )
        if difference.shape[-2:] != target_hw:
            difference = F.interpolate(
                difference,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
        differences.append(difference)

    score_map = torch.stack(differences).mean(dim=0)
    pooled = F.avg_pool2d(score_map, kernel_size=2, stride=2)
    return pooled.flatten(start_dim=1)
