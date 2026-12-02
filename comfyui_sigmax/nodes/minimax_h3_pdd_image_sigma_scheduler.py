"""Thin sigma-only node for the three fixed MiniMax H3 PDD image recipes."""

from __future__ import annotations

import json
from typing import Final

from comfyui_sigmax.adapters.minimax_h3_pdd_image import build_comfyui_pdd_image_schedule
from comfyui_sigmax.core import numerical_fingerprint
from comfyui_sigmax.profiles.minimax_h3_pdd_image import PDDImageProfileId

MINIMAX_H3_PDD_IMAGE_NODE_ID: Final = "Sigmax.MiniMaxH3PDDImageSigmaScheduler"
MINIMAX_H3_PDD_IMAGE_SIGMA_NODE_SCHEMA_ID: Final = "sigmax.minimax-h3-pdd-image-sigma-node/1"
_RECIPES: Final = tuple(profile.value for profile in PDDImageProfileId)


class MiniMaxH3PDDImageSigmaScheduler:
    """Build complete verified image sigma grids without changing the MODEL or sampler."""

    DESCRIPTION = (
        "Builds one fixed MiniMax H3 image sigma grid. H3-Image requires its native PDD MODEL. "
        "P-Image-OSS requires both MiniMax H3 shifts at 1.0 and a separately selected P-Image LoRA."
    )
    CATEGORY = "Sigmax/scheduling"
    FUNCTION = "build"
    RETURN_TYPES = ("SIGMAS", "STRING")
    RETURN_NAMES = ("sigmas", "schedule_info")
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple[object, ...]]]:
        return {
            "required": {
                "recipe": (_RECIPES, {"default": PDDImageProfileId.H3_OFFICIAL.value}),
                "model": ("MODEL",),
            }
        }

    def build(self, recipe: object, model: object = None) -> tuple[object, str]:
        tensor, schedule, host_version = build_comfyui_pdd_image_schedule(recipe, model)
        provenance = schedule.request.provenance
        ownership: dict[str, object] = {"verified": True, "mode": "checkpoint_native_pdd"}
        if recipe == PDDImageProfileId.P_IMAGE_OFFICIAL.value:
            ownership = {
                "verified": True,
                "mode": "paired_unit_shift",
                "lora_identity": "user_asserted",
                "shift_audio": 1.0,
                "shift_video": 1.0,
            }
        info = {
            "schema": MINIMAX_H3_PDD_IMAGE_SIGMA_NODE_SCHEMA_ID,
            "recipe": recipe,
            "counts": {"steps": schedule.effective_inputs.steps, "points": len(schedule.sigmas)},
            "fingerprints": {
                "output": numerical_fingerprint(
                    schedule.sigmas, domain=schedule.final_domain, precision="float32"
                )
            },
            "host_version": host_version,
            "ownership": ownership,
            "profile": {
                "id": provenance.profile_id,
                "version": provenance.profile_version,
                "evidence": provenance.evidence.value,
                "source_revision": provenance.source_revision,
            },
        }
        return tensor, json.dumps(info, allow_nan=False, sort_keys=True, separators=(",", ":"))
