from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import torch

import comfy.k_diffusion.sampling
import comfy.ldm.flux.model
import comfy.ldm.models.autoencoder
import comfy.model_base
import comfy.model_sampling
import comfy.samplers
import comfy.sd

from .policy import SpotEditSetup
from .state import SpotEditRunState


SPOTEDIT_WRAPPER_KEY = "native_flux2_spotedit_slice1"
SETUP_KEY = "spotedit_setup"
RUN_STATE_KEY = "spotedit_run_state"

_QUALIFIED_PROFILES = {
    (3072, 24, 5, 20, 7680),
    (4096, 32, 8, 24, 12288),
}


def _fail(constraint: str, observed: Any) -> None:
    raise ValueError(
        f"SpotEdit first-slice constraint failed: {constraint}; observed {observed}."
    )


def _get_transformer_options(model_options: dict) -> dict:
    return model_options.setdefault("transformer_options", {})


def _get_setup(model_options: dict) -> SpotEditSetup:
    setup = _get_transformer_options(model_options).get(SETUP_KEY)
    if not isinstance(setup, SpotEditSetup):
        _fail("immutable SpotEdit setup must be present", type(setup).__name__)
    return setup


def _validate_flux2_model(model_patcher) -> None:
    base_model = getattr(model_patcher, "model", None)
    if not isinstance(base_model, comfy.model_base.Flux2):
        _fail("model must be native comfy.model_base.Flux2", type(base_model).__name__)

    transformer = getattr(base_model, "diffusion_model", None)
    if not isinstance(transformer, comfy.ldm.flux.model.Flux):
        _fail("underlying diffusion model must be comfy.ldm.flux.model.Flux", type(transformer).__name__)

    params = getattr(transformer, "params", SimpleNamespace())
    profile = (
        getattr(transformer, "hidden_size", None),
        getattr(transformer, "num_heads", None),
        len(getattr(transformer, "double_blocks", ())),
        len(getattr(transformer, "single_blocks", ())),
        getattr(params, "context_in_dim", None),
    )
    if profile not in _QUALIFIED_PROFILES:
        _fail(
            "FLUX.2 topology must match qualified Klein 4B or 9B",
            f"(hidden,heads,double,single,context)={profile}",
        )

    expected = {
        "patch_size": 1,
        "in_channels": 128,
        "out_channels": 128,
        "axes_dim": [32, 32, 32, 32],
        "theta": 2000,
        "global_modulation": True,
        "guidance_embed": False,
        "default_ref_method": "index",
        "ref_index_scale": 10.0,
        "txt_ids_dims": [3],
    }
    observed = {
        "patch_size": getattr(transformer, "patch_size", None),
        "in_channels": getattr(transformer, "in_channels", None),
        "out_channels": getattr(transformer, "out_channels", None),
        "axes_dim": getattr(params, "axes_dim", None),
        "theta": getattr(params, "theta", None),
        "global_modulation": getattr(params, "global_modulation", None),
        "guidance_embed": getattr(params, "guidance_embed", None),
        "default_ref_method": getattr(params, "default_ref_method", None),
        "ref_index_scale": getattr(params, "ref_index_scale", None),
        "txt_ids_dims": getattr(params, "txt_ids_dims", None),
    }
    if observed != expected:
        _fail("FLUX.2 positional/topology contract must match the qualified native layout", observed)

    sampling = getattr(base_model, "model_sampling", None)
    if not isinstance(sampling, comfy.model_sampling.ModelSamplingFlux) or not isinstance(
        sampling, comfy.model_sampling.CONST
    ):
        _fail("model sampling must be native ModelSamplingFlux with CONST prediction", type(sampling).__name__)


def _validate_vae(vae) -> None:
    if not isinstance(vae, comfy.sd.VAE):
        _fail("VAE must be a native comfy.sd.VAE", type(vae).__name__)
    if getattr(vae, "latent_channels", None) != 128:
        _fail("VAE latent channels must be 128", getattr(vae, "latent_channels", None))
    first_stage = getattr(vae, "first_stage_model", None)
    if not isinstance(first_stage, comfy.ldm.models.autoencoder.AutoencoderKL):
        _fail("VAE first stage must be native AutoencoderKL", type(first_stage).__name__)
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
    if decoder is None or not hasattr(decoder, "mid"):
        missing.append("decoder.mid")
    if decoder is None or len(getattr(decoder, "up", ())) < 4:
        missing.append("decoder.up[0:4]")
    if missing:
        _fail("VAE must expose the qualified native FLUX.2 structure", missing)


def validate_setup_contract(model_patcher, setup: SpotEditSetup) -> None:
    _validate_flux2_model(model_patcher)
    _validate_vae(setup.vae)
    if setup.source_samples.shape[0] != 1:
        _fail("source batch must be exactly 1", setup.source_samples.shape[0])
    if setup.source_samples.shape[1] != 128:
        _fail("source latent channels must be 128", setup.source_samples.shape[1])


def _iter_condition_entries(guider) -> Iterable[dict]:
    for entries in getattr(guider, "original_conds", {}).values():
        if entries is not None:
            yield from entries


def _validate_sampling_contract(guider, noise, sampler, denoise_mask, latent_shapes) -> SpotEditSetup:
    setup = _get_setup(guider.model_options)
    validate_setup_contract(guider.model_patcher, setup)

    if not isinstance(sampler, comfy.samplers.KSAMPLER):
        _fail("sampler must be native comfy.samplers.KSAMPLER", type(sampler).__name__)
    if sampler.sampler_function is not comfy.k_diffusion.sampling.sample_euler:
        _fail(
            "sampler function must be exactly comfy.k_diffusion.sampling.sample_euler",
            getattr(sampler.sampler_function, "__name__", repr(sampler.sampler_function)),
        )
    churn = sampler.extra_options.get("s_churn", 0.0)
    if churn != 0 and churn != 0.0:
        _fail("Euler churn must be zero", churn)
    if sampler.inpaint_options:
        _fail("sampler inpainting options must be empty", sampler.inpaint_options)
    if guider.cfg != 1.0:
        _fail("CFG must be exactly 1.0", guider.cfg)
    if not isinstance(noise, torch.Tensor) or noise.is_nested:
        _fail("sampling latent must be one ordinary tensor", type(noise).__name__)
    if noise.ndim != 4 or noise.shape[0] != 1:
        _fail("sampling batch must be exactly 1 with [B,C,H,W] layout", tuple(noise.shape))
    if tuple(noise.shape) != tuple(setup.source_samples.shape):
        _fail(
            "source geometry/channels must match the generated sampling latent",
            f"source={tuple(setup.source_samples.shape)}, generated={tuple(noise.shape)}",
        )
    if denoise_mask is not None:
        _fail("denoise mask and inpainting compositing are unsupported", tuple(denoise_mask.shape))
    if latent_shapes is not None and len(latent_shapes) != 1:
        _fail("nested/context-window latent behavior is unsupported", latent_shapes)
    if guider.model_options.get("context_handler") is not None:
        _fail("context-window sampling is unsupported", type(guider.model_options["context_handler"]).__name__)

    positives = getattr(guider, "original_conds", {}).get("positive")
    if positives is None or len(positives) != 1:
        _fail("exactly one positive conditioning branch is required", 0 if positives is None else len(positives))
    for cond in _iter_condition_entries(guider):
        if cond.get("control") is not None:
            _fail("control residuals are unsupported", type(cond["control"]).__name__)
        for key in ("reference_latents_method", "ref_latents_method"):
            if key in cond and cond[key] != "index":
                _fail("reference placement method must be 'index'", f"{key}={cond[key]!r}")
    return setup


def spotedit_outer_sample_wrapper(executor, *args, **kwargs):
    guider = executor.class_obj
    noise = args[0]
    sampler = args[2]
    denoise_mask = args[4] if len(args) > 4 else kwargs.get("denoise_mask")
    latent_shapes = kwargs.get("latent_shapes")
    setup = _validate_sampling_contract(guider, noise, sampler, denoise_mask, latent_shapes)

    transformer_options = _get_transformer_options(guider.model_options)
    if RUN_STATE_KEY in transformer_options:
        _fail("run-local state must not pre-exist at sampling start", transformer_options[RUN_STATE_KEY].run_id)
    state = SpotEditRunState(
        source_shape=tuple(setup.source_samples.shape),
        run_metadata={"model_id": id(guider.model_patcher.model)},
    )
    transformer_options[RUN_STATE_KEY] = state
    try:
        result = executor(*args, **kwargs)
        if state.accepted_callback_count != state.model_call_count:
            _fail(
                "qualified Euler run must produce one accepted callback per model evaluation",
                f"callbacks={state.accepted_callback_count}, model_calls={state.model_call_count}",
            )
        return result
    finally:
        transformer_options.pop(RUN_STATE_KEY, None)
        state.clear()


def spotedit_sampler_sample_wrapper(executor, *args, **kwargs):
    sampler = executor.class_obj
    if not isinstance(sampler, comfy.samplers.KSAMPLER):
        _fail("sampler must remain native KSAMPLER at SAMPLER_SAMPLE", type(sampler).__name__)
    if sampler.sampler_function is not comfy.k_diffusion.sampling.sample_euler:
        _fail(
            "sampler function must remain exact sample_euler at SAMPLER_SAMPLE",
            getattr(sampler.sampler_function, "__name__", repr(sampler.sampler_function)),
        )

    call_args = list(args)
    extra_args = call_args[2]
    transformer_options = _get_transformer_options(extra_args["model_options"])
    state = transformer_options.get(RUN_STATE_KEY)
    if not isinstance(state, SpotEditRunState):
        _fail("fresh run-local state must reach SAMPLER_SAMPLE", type(state).__name__)

    existing_callback = call_args[3]

    def accepted_callback(step, x0, x, total_steps):
        state.record_accepted_step(step, x0)
        if existing_callback is not None:
            return existing_callback(step, x0, x, total_steps)
        return None

    call_args[3] = accepted_callback
    return executor(*call_args, **kwargs)


def spotedit_diffusion_model_wrapper(executor, *args, **kwargs):
    transformer_options = kwargs.get("transformer_options")
    if transformer_options is None and args and isinstance(args[-1], dict):
        transformer_options = args[-1]
    if not isinstance(transformer_options, dict):
        _fail("diffusion call must provide transformer_options", type(transformer_options).__name__)
    state = transformer_options.get(RUN_STATE_KEY)
    if not isinstance(state, SpotEditRunState):
        _fail("diffusion call must be owned by a fresh SpotEdit run state", type(state).__name__)
    state.record_model_call()
    return executor(*args, **kwargs)
