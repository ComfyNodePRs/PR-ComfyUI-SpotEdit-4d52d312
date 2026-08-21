from __future__ import annotations

import comfy.patcher_extension

from .spotedit.policy import SpotEditConfig, SpotEditSetup, parse_reset_steps
from .spotedit.sampling import (
    SPOTEDIT_WRAPPER_KEY,
    spotedit_apply_model_wrapper,
    spotedit_diffusion_model_wrapper,
    spotedit_outer_sample_wrapper,
    spotedit_sampler_sample_wrapper,
    validate_setup_contract,
)


class ApplyNativeFlux2SpotEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "source": ("LATENT",),
                "threshold": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 100.0, "step": 0.01}),
                "initial_steps": ("INT", {"default": 4, "min": 0, "max": 10000}),
                "reset_steps": ("STRING", {"default": "13,22,31"}),
                "dilation_radius": ("INT", {"default": 1, "min": 0, "max": 100}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "SpotEdit/native"
    DESCRIPTION = (
        "Installs the qualified native FLUX.2 SpotEdit sampling lifecycle. "
        "Supports dynamic token-LPIPS selection and sparse velocity-mode execution "
        "on the qualified native Euler/CFG1/batch1 path."
    )

    def apply(self, model, vae, source, threshold, initial_steps, reset_steps, dilation_radius):
        config = SpotEditConfig(
            threshold=float(threshold),
            initial_steps=int(initial_steps),
            reset_steps=parse_reset_steps(reset_steps),
            dilation_radius=int(dilation_radius),
        )
        setup = SpotEditSetup.create(config=config, vae=vae, source=source)
        validate_setup_contract(model, setup)

        patched = model.clone()
        transformer_options = patched.model_options.setdefault("transformer_options", {})
        transformer_options["spotedit_setup"] = setup
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.APPLY_MODEL,
            SPOTEDIT_WRAPPER_KEY,
            spotedit_apply_model_wrapper,
        )
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            SPOTEDIT_WRAPPER_KEY,
            spotedit_outer_sample_wrapper,
        )
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE,
            SPOTEDIT_WRAPPER_KEY,
            spotedit_sampler_sample_wrapper,
        )
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            SPOTEDIT_WRAPPER_KEY,
            spotedit_diffusion_model_wrapper,
        )
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "ApplyNativeFlux2SpotEdit": ApplyNativeFlux2SpotEdit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ApplyNativeFlux2SpotEdit": "Apply Native FLUX.2 SpotEdit",
}
