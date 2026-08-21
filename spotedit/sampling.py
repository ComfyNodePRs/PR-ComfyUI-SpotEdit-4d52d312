from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import torch

import comfy.k_diffusion.sampling
import comfy.ldm.flux.model
import comfy.model_base
import comfy.model_sampling
import comfy.samplers

from .policy import SpotEditSetup, select_reuse_mask
from .state import SpotEditRunState
from .flux2_native import (
    Flux2CacheMismatch,
    full_pass_flux2_forward,
    reconstruct_sparse_flux2_output,
    sparse_transformer_forward,
)
from .vae_lpips import native_flux2_token_lpips, validate_native_flux2_vae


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
    try:
        validate_native_flux2_vae(vae)
    except ValueError as exc:
        _fail("VAE must expose the qualified native FLUX.2 structure", str(exc))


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
        run_metadata={
            "model_id": id(guider.model_patcher.model),
            "source_id": id(setup.source_samples),
        },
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


def spotedit_apply_model_wrapper(executor, *args, **kwargs):
    transformer_options = args[5] if len(args) > 5 else kwargs.get("transformer_options")
    if not isinstance(transformer_options, dict):
        _fail("apply-model call must provide transformer_options", type(transformer_options).__name__)
    state = transformer_options.get(RUN_STATE_KEY)
    if not isinstance(state, SpotEditRunState):
        _fail("apply-model call must be owned by a fresh SpotEdit run state", type(state).__name__)
    model_input = args[0] if args else kwargs.get("x")
    sigma = args[1] if len(args) > 1 else kwargs.get("t")
    if not isinstance(model_input, torch.Tensor) or not isinstance(sigma, torch.Tensor):
        _fail("apply-model must expose sampler input and sigma tensors", (type(model_input).__name__, type(sigma).__name__))
    state.current_model_input = model_input
    state.current_sigma = sigma
    try:
        return executor(*args, **kwargs)
    finally:
        state.current_model_input = None
        state.current_sigma = None


def _compute_reuse_mask(setup: SpotEditSetup, state: SpotEditRunState, height: int, width: int):
    score = native_flux2_token_lpips(
        setup.vae,
        setup.source_samples,
        state.previous_accepted_x0,
        state,
    )
    return select_reuse_mask(
        score,
        height,
        width,
        setup.config.threshold,
        setup.config.dilation_radius,
    )


def _diffusion_arguments(args, kwargs):
    names = ("x", "timestep", "context", "y", "guidance", "ref_latents", "control", "transformer_options")
    values = {name: args[index] for index, name in enumerate(names) if index < len(args)}
    values.update({name: kwargs[name] for name in names if name in kwargs})
    missing = [name for name in names[:3] if name not in values]
    if missing:
        _fail("diffusion call is missing required arguments", missing)
    return values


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
    state.begin_model_evaluation()
    setup = transformer_options.get(SETUP_KEY)
    if not isinstance(setup, SpotEditSetup):
        _fail("immutable SpotEdit setup must reach the diffusion call", type(setup).__name__)
    x = args[0] if args else kwargs.get("x")
    if not isinstance(x, torch.Tensor) or x.ndim != 4:
        _fail("diffusion input must be a [B,C,H,W] tensor", getattr(x, "shape", None))
    height, width = int(x.shape[-2]), int(x.shape[-1])
    generated_tokens = height * width
    step_index = 0 if state.accepted_step_index is None else state.accepted_step_index + 1

    def full():
        output = full_pass_flux2_forward(executor.class_obj, *args, run_state=state, **kwargs)
        if state.candidate_cache is not None:
            state.record_evaluation(step_index, "FULL", generated_tokens, generated_tokens)
        return output

    if setup.config.requires_full_compute(
        step_index,
        state.previous_accepted_x0 is not None,
    ) or state.accepted_cache is None:
        return full()

    call = _diffusion_arguments(args, kwargs)
    reuse_mask = _compute_reuse_mask(setup, state, height, width)
    if reuse_mask.shape != (generated_tokens,) or reuse_mask.dtype != torch.bool:
        raise ValueError(
            "SpotEdit selector returned an invalid reuse mask; "
            f"observed shape={tuple(reuse_mask.shape)}, dtype={reuse_mask.dtype}."
        )
    active_indices = torch.nonzero(~reuse_mask, as_tuple=False).flatten()
    if active_indices.numel() == 0 or active_indices.numel() == generated_tokens:
        return full()
    try:
        sparse = sparse_transformer_forward(
            executor.class_obj,
            x,
            call["timestep"],
            call["context"],
            active_indices,
            state,
            y=call.get("y"),
            guidance=call.get("guidance"),
            ref_latents=call.get("ref_latents"),
            control=call.get("control"),
            transformer_options=transformer_options,
            **{
                key: value for key, value in kwargs.items()
                if key not in ("x", "timestep", "context", "y", "guidance", "ref_latents", "control", "transformer_options")
            },
        )
    except Flux2CacheMismatch:
        return full()
    if state.current_model_input is None or state.current_sigma is None:
        raise RuntimeError(
            "SpotEdit sparse velocity reconstruction requires the live APPLY_MODEL input and sigma."
        )
    output = reconstruct_sparse_flux2_output(
        sparse,
        state.current_model_input,
        setup.source_samples,
        state.current_sigma,
    )
    state.set_candidate_cache(sparse.candidate_cache)
    state.record_evaluation(
        step_index,
        "SPARSE",
        generated_tokens,
        active_indices.numel(),
    )
    return output
