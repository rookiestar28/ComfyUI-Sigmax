"""Thin MiniMax H3 Base video-SIGMAS node."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, replace
from typing import Final

from comfyui_sigmax.adapters.minimax_h3_scheduler import (
    MiniMaxH3NativeScheduleResult,
    build_minimax_h3_native_schedule,
)
from comfyui_sigmax.core import (
    ScheduleContractError,
    SigmaDomain,
    numerical_fingerprint,
    slice_step_range,
    validate_sigma_schedule,
)
from comfyui_sigmax.nodes.krea2_sigma_scheduler import sigma_output_fingerprint
from comfyui_sigmax.profiles.minimax_h3 import (
    MINIMAX_H3_AUDIO_SHIFT,
    MINIMAX_H3_BASE_FL2VA_PROFILE,
    MINIMAX_H3_BASE_REF2VA_PROFILE,
    MINIMAX_H3_DEFAULT_STEPS,
    MINIMAX_H3_MAX_STEPS,
    MINIMAX_H3_VIDEO_SHIFT,
    MiniMaxH3Profile,
    MiniMaxH3Variant,
    build_minimax_h3_schedule,
)
from comfyui_sigmax.profiles.minimax_h3_custom import (
    MINIMAX_H3_CUSTOM_DEFAULT_KNOTS,
    MINIMAX_H3_CUSTOM_DEFAULT_VIDEO_SHIFT,
    MINIMAX_H3_CUSTOM_MAX_VIDEO_SHIFT,
    MINIMAX_H3_CUSTOM_MIN_VIDEO_SHIFT,
    MINIMAX_H3_CUSTOM_SCHEMA_ID,
    MINIMAX_H3_CUSTOM_SELECTOR,
    MINIMAX_H3_TURBO_PRESET_IDS,
    MiniMaxH3CustomDeclaration,
    MiniMaxH3CustomError,
    MiniMaxH3CustomReasonCode,
    build_minimax_h3_custom_schedule,
    declare_minimax_h3_custom_schedule,
    declare_minimax_h3_preset_schedule,
    get_minimax_h3_turbo_preset,
    require_minimax_h3_custom_inputs_unused,
)
from comfyui_sigmax.profiles.minimax_h3_scheduler_contract import (
    MINIMAX_H3_DEFAULT_SCHEDULER,
    MINIMAX_H3_SCHEDULER_CHOICES,
    MiniMaxH3SchedulerContractError,
    MiniMaxH3SchedulerReasonCode,
)
from comfyui_sigmax.profiles.minimax_h3_turbo import (
    MiniMaxH3TurboError,
    MiniMaxH3TurboProfile,
    MiniMaxH3TurboReasonCode,
    build_minimax_h3_turbo_schedule,
    get_minimax_h3_turbo_profile,
)
from comfyui_sigmax.profiles.minimax_h3_turbo_public import (
    MINIMAX_H3_TURBO_PUBLIC_SCHEMA_ID,
    MINIMAX_H3_TURBO_RECIPE_IDS,
    build_minimax_h3_turbo_public_receipt,
    deserialize_minimax_h3_turbo_public_receipt,
)

MINIMAX_H3_SIGMA_NODE_ID: Final = "Sigmax.MiniMaxH3SigmaScheduler"
MINIMAX_H3_SIGMA_NODE_SCHEMA_ID: Final = "sigmax.minimax-h3-sigma-node/1"
_FL2VA_MODE: Final = "H3 Base FL2VA"
_REF2VA_MODE: Final = "H3 Base Ref2VA"
_MODES: Final = (_FL2VA_MODE, _REF2VA_MODE)
MINIMAX_H3_TURBO_RECIPE_CHOICES: Final = ("disabled", *MINIMAX_H3_TURBO_RECIPE_IDS)
# IMPORTANT: the legacy tuple stays an exact prefix and `recipe_id` keeps the legacy tuple.
# Saved workflows store combo strings, but reordering would still reshuffle existing menus.
MINIMAX_H3_TURBO_SELECTOR_CHOICES: Final = (
    *MINIMAX_H3_TURBO_RECIPE_CHOICES,
    *MINIMAX_H3_TURBO_PRESET_IDS,
    MINIMAX_H3_CUSTOM_SELECTOR,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class MiniMaxH3SigmaNodeResult:
    """Pure node output before conversion to the host tensor type."""

    variant: str
    domain: SigmaDomain
    sigmas: tuple[float, ...]
    schedule_info_json: str
    recipe_id: str | None = None
    declaration: MiniMaxH3CustomDeclaration | None = None

    def __post_init__(self) -> None:
        if self.variant not in _MODES:
            raise ScheduleContractError("MiniMax H3 node variant is unsupported")
        if self.domain is not SigmaDomain.UNIT_FLOW:
            raise ScheduleContractError("MiniMax H3 node requires UNIT_FLOW")
        if len(self.sigmas) < 2 or not self.schedule_info_json:
            raise ScheduleContractError("MiniMax H3 node result is incomplete")


def _variant(value: object) -> tuple[str, MiniMaxH3Variant, MiniMaxH3Profile]:
    if value == _FL2VA_MODE:
        return _FL2VA_MODE, MiniMaxH3Variant.BASE_FL2VA, MINIMAX_H3_BASE_FL2VA_PROFILE
    if value == _REF2VA_MODE:
        return _REF2VA_MODE, MiniMaxH3Variant.BASE_REF2VA, MINIMAX_H3_BASE_REF2VA_PROFILE
    raise ScheduleContractError("MiniMax H3 variant must be selected explicitly")


def _steps(value: object) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= MINIMAX_H3_MAX_STEPS
    ):
        raise ScheduleContractError(
            f"steps must be an integer between 1 and {MINIMAX_H3_MAX_STEPS}"
        )
    return value


def _slice_bounds(
    *, start_step: object, end_step: object, available_steps: int
) -> tuple[int, int | None]:
    if not isinstance(start_step, int) or isinstance(start_step, bool) or start_step < 0:
        raise ScheduleContractError("start_step must be a non-negative integer")
    if not isinstance(end_step, int) or isinstance(end_step, bool) or end_step < -1:
        raise ScheduleContractError("end_step must be -1 or a non-negative integer")
    end = None if end_step == -1 else end_step
    if start_step >= available_steps:
        raise ScheduleContractError("start_step must be below the constructed step count")
    if end is not None and (end <= start_step or end > available_steps):
        raise ScheduleContractError(
            "end_step must exceed start_step and not exceed the constructed step count"
        )
    return start_step, end


def _canonical_info(value: dict[str, object]) -> str:
    try:
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
    except (TypeError, ValueError) as exc:
        raise ScheduleContractError(
            "MiniMax H3 schedule information must be canonical JSON"
        ) from exc


def _turbo_profile(
    *, public_variant: str, selector: object
) -> tuple[str, MiniMaxH3TurboProfile] | None:
    if selector is None:
        return None
    if not isinstance(selector, str):
        raise ScheduleContractError("MiniMax H3 Turbo selector must be selected explicitly")
    if selector in {"", "disabled"}:
        return None
    try:
        profile = get_minimax_h3_turbo_profile(selector)
    except MiniMaxH3TurboError:
        raise
    expected_task = "fl2va" if public_variant == _FL2VA_MODE else "ref2va"
    if profile.task != expected_task:
        raise MiniMaxH3TurboError(
            MiniMaxH3TurboReasonCode.WRONG_TASK,
            "recipe task does not match the selected H3 variant",
        )
    return selector, profile


def _resolve_turbo_profile(
    *, public_variant: str, turbo: object, recipe_id: object
) -> tuple[str, MiniMaxH3TurboProfile, str] | None:
    """Resolve the new selector and the legacy alias through one fail-closed path."""

    selected: list[tuple[str, MiniMaxH3TurboProfile, str]] = []
    for source, value in (("turbo", turbo), ("recipe_id", recipe_id)):
        resolved = _turbo_profile(public_variant=public_variant, selector=value)
        if resolved is not None:
            selected_recipe, profile = resolved
            selected.append((selected_recipe, profile, source))
    if len(selected) == 2:
        first_recipe, first_profile, first_source = selected[0]
        second_recipe, _second_profile, second_source = selected[1]
        if first_recipe != second_recipe:
            raise ScheduleContractError(
                "MiniMax H3 Turbo selectors conflict: "
                f"{first_source}={first_recipe!r} and {second_source}={second_recipe!r}"
            )
        return first_recipe, first_profile, "turbo+recipe_id"
    if selected:
        return selected[0]
    return None


def _build_base_schedule(
    *,
    public_variant: str,
    selected_variant: MiniMaxH3Variant,
    profile: MiniMaxH3Profile,
    requested_steps: int,
    start_step: object,
    end_step: object,
) -> MiniMaxH3SigmaNodeResult:
    requested_points = requested_steps + 1
    complete = build_minimax_h3_schedule(
        variant=selected_variant,
        grid_points=requested_points,
        precision="float32",
    )
    available_steps = complete.effective_inputs.steps
    start, end = _slice_bounds(
        start_step=start_step,
        end_step=end_step,
        available_steps=available_steps,
    )
    output = slice_step_range(complete.sigmas, start_step=start, end_step=end)
    effective_end = available_steps if end is None else end
    provenance = complete.request.provenance
    info: dict[str, object] = {
        "audio": {
            "derivative": "model_native",
            "ownership": "model_native",
            "shift": MINIMAX_H3_AUDIO_SHIFT,
            "video_mapping": "paired_coordinate_inversion",
        },
        "counts": {
            "effective_grid_points": len(complete.sigmas),
            "effective_model_evaluations": available_steps,
            "effective_steps": available_steps,
            "effective_transitions": available_steps,
            "requested_grid_points": requested_points,
            "requested_model_evaluations": requested_steps,
            "requested_steps": requested_steps,
            "requested_transitions": requested_steps,
        },
        "fingerprints": {
            "complete": numerical_fingerprint(
                complete.sigmas, domain=complete.final_domain, precision="float64"
            ),
            "output": sigma_output_fingerprint(output, domain=complete.final_domain),
        },
        "lane": "diffusers_endpoint_inclusive",
        "license_boundary": "code_only_no_weight_redistribution",
        "profile": {
            "evidence": provenance.evidence.value,
            "id": profile.profile_id,
            "variant": profile.schema.model_variant,
            "version": profile.profile_version,
        },
        "schema": MINIMAX_H3_SIGMA_NODE_SCHEMA_ID,
        "shift": {
            "audio": MINIMAX_H3_AUDIO_SHIFT,
            "kind": "direct_ratio",
            "transform_order": "endpoint_grid_then_video_shift_then_terminal",
            "video": MINIMAX_H3_VIDEO_SHIFT,
        },
        "slicing": {
            "available_steps": available_steps,
            "end_step": effective_end,
            "output_steps": len(output) - 1,
            "start_step": start,
        },
        "timestep": {
            "clean": 1.0,
            "convention": "t_equals_one_minus_sigma",
            "terminal_sigma": 0.0,
        },
        "velocity": {
            "direction": "data_ward",
            "sign_adapter": "explicit_only",
        },
        "warnings": list(complete.warnings),
    }
    return MiniMaxH3SigmaNodeResult(
        variant=public_variant,
        domain=complete.final_domain,
        sigmas=output,
        schedule_info_json=_canonical_info(info),
    )


def _build_turbo_schedule(
    *,
    public_variant: str,
    profile: MiniMaxH3TurboProfile,
    recipe_id: str,
    selector_source: str,
    requested_steps: int,
    start_step: object,
    end_step: object,
) -> MiniMaxH3SigmaNodeResult:
    complete = build_minimax_h3_turbo_schedule(
        recipe_id,
        nfe=requested_steps,
        precision="float64",
        task=profile.task,
    )
    available_steps = complete.nfe
    start, end = _slice_bounds(
        start_step=start_step,
        end_step=end_step,
        available_steps=available_steps,
    )
    output = slice_step_range(complete.video_sigmas, start_step=start, end_step=end)
    effective_end = available_steps if end is None else end
    receipt = build_minimax_h3_turbo_public_receipt(
        recipe_id=recipe_id,
        task=profile.task,
        nfe=requested_steps,
        schedule_fingerprint=sigma_output_fingerprint(output, domain=SigmaDomain.UNIT_FLOW),
    )
    info: dict[str, object] = {
        "audio": {
            "derivative": "model_native",
            "ownership": "model_native",
            "shift": profile.audio_shift,
            "video_mapping": "paired_coordinate_inversion",
        },
        "counts": {
            "effective_grid_points": len(complete.video_sigmas),
            "effective_model_evaluations": available_steps,
            "effective_steps": available_steps,
            "effective_transitions": available_steps,
            "requested_grid_points": requested_steps + 1,
            "requested_model_evaluations": requested_steps,
            "requested_steps": requested_steps,
            "requested_transitions": requested_steps,
        },
        "fingerprints": {
            "complete": complete.fingerprint,
            "output": sigma_output_fingerprint(output, domain=SigmaDomain.UNIT_FLOW),
        },
        "lane": "m6_13_recipe_owned_endpoint_inclusive_readiness",
        "license_boundary": "code_only_no_weight_or_lora_redistribution",
        "mode": "turbo_experimental_community",
        "experimental": {
            "enabled": True,
            "evidence": "experimental",
            "promotion": "not_claimed",
            "scope": "community_unofficial_turbo_lora",
            "selector": selector_source,
        },
        "profile": {
            "id": profile.profile_id,
            "recipe_id": recipe_id,
            "version": profile.profile_version,
        },
        "schema": MINIMAX_H3_TURBO_PUBLIC_SCHEMA_ID,
        "shift": {
            "audio": profile.audio_shift,
            "kind": "direct_ratio",
            "transform_order": "endpoint_grid_then_video_audio_direct_ratio_then_terminal_zero",
            "video": profile.video_shift,
        },
        "slicing": {
            "available_steps": available_steps,
            "end_step": effective_end,
            "output_steps": len(output) - 1,
            "start_step": start,
        },
        "timestep": {
            "clean": 1.0,
            "convention": "t_equals_one_minus_sigma",
            "terminal_sigma": 0.0,
        },
        "turbo_receipt": receipt.projection(),
        "warnings": [
            "readiness_only_no_eligible_artifact",
            "model_bound_workflow_requires_caller_verified_artifact",
        ],
    }
    return MiniMaxH3SigmaNodeResult(
        variant=public_variant,
        domain=SigmaDomain.UNIT_FLOW,
        sigmas=output,
        schedule_info_json=_canonical_info(info),
        recipe_id=recipe_id,
    )


def _task_for(public_variant: str) -> str:
    return "fl2va" if public_variant == _FL2VA_MODE else "ref2va"


def _is_declared_selector(value: object) -> bool:
    return value == MINIMAX_H3_CUSTOM_SELECTOR or value in MINIMAX_H3_TURBO_PRESET_IDS


def _resolve_declaration(
    *,
    public_variant: str,
    steps: int,
    turbo: object,
    recipe_id: object,
    custom_video_shift: object,
    custom_sigma_knots: object,
) -> MiniMaxH3CustomDeclaration | None:
    """Resolve the M4-25 custom/preset lanes; legacy selections return None unchanged."""

    if not _is_declared_selector(turbo):
        require_minimax_h3_custom_inputs_unused(
            video_shift=custom_video_shift, knots=custom_sigma_knots
        )
        return None
    legacy = _turbo_profile(public_variant=public_variant, selector=recipe_id)
    if legacy is not None:
        raise ScheduleContractError(
            f"MiniMax H3 Turbo selectors conflict: turbo={turbo!r} and recipe_id={legacy[0]!r}"
        )
    task = _task_for(public_variant)
    if turbo == MINIMAX_H3_CUSTOM_SELECTOR:
        return declare_minimax_h3_custom_schedule(
            task=task,
            steps=steps,
            video_shift=custom_video_shift,
            knots=custom_sigma_knots,
        )
    require_minimax_h3_custom_inputs_unused(
        video_shift=custom_video_shift, knots=custom_sigma_knots
    )
    return declare_minimax_h3_preset_schedule(preset_id=turbo, task=task, steps=steps)


def _build_declared_schedule(
    *,
    public_variant: str,
    declaration: MiniMaxH3CustomDeclaration,
    start_step: object,
    end_step: object,
) -> MiniMaxH3SigmaNodeResult:
    complete = build_minimax_h3_custom_schedule(declaration)
    available_steps = declaration.steps
    start, end = _slice_bounds(
        start_step=start_step,
        end_step=end_step,
        available_steps=available_steps,
    )
    output = slice_step_range(complete.video_sigmas, start_step=start, end_step=end)
    effective_end = available_steps if end is None else end
    is_preset = declaration.lane == "preset"
    declared: dict[str, object] = {
        "audio_shift": declaration.audio_shift,
        "audio_shift_ownership": "model_owned_fixed",
        "evidence_level": "community_recommended" if is_preset else "modified",
        "grid": declaration.grid,
        "host_shift_verified": False,
        "id": declaration.declaration_id,
        "knots": None if declaration.knots is None else list(declaration.knots),
        "lane": declaration.lane,
        "lora_identity": "unverified",
        "provenance": "publisher_declared" if is_preset else "user_declared",
        "required_host_patch": {
            "host_default_matches": declaration.video_shift == MINIMAX_H3_VIDEO_SHIFT,
            "node": "MiniMaxH3SigmaShift",
            "shift_audio": declaration.audio_shift,
            "shift_video": declaration.video_shift,
        },
        "schema": MINIMAX_H3_CUSTOM_SCHEMA_ID,
        "steps": declaration.steps,
        "task": declaration.task,
        "video_shift": declaration.video_shift,
    }
    if is_preset:
        preset = get_minimax_h3_turbo_preset(declaration.declaration_id)
        declared["publisher_sampler_note"] = preset.publisher_sampler
        declared["sources"] = [
            {"revision": source.revision, "statement": source.statement, "url": source.url}
            for source in preset.sources
        ]
    info: dict[str, object] = {
        "audio": {
            "derivative": "model_native",
            "ownership": "model_native",
            "shift": declaration.audio_shift,
            "video_mapping": "paired_coordinate_inversion",
        },
        "counts": {
            "effective_grid_points": len(complete.video_sigmas),
            "effective_model_evaluations": available_steps,
            "effective_steps": available_steps,
            "effective_transitions": available_steps,
            "requested_grid_points": declaration.steps + 1,
            "requested_model_evaluations": declaration.steps,
            "requested_steps": declaration.steps,
            "requested_transitions": declaration.steps,
        },
        "declared_schedule": declared,
        "experimental": {
            "enabled": True,
            "evidence": declared["evidence_level"],
            "promotion": "not_claimed",
            "scope": "community_unofficial_turbo_lora",
            "selector": "turbo",
        },
        "fingerprints": {
            "complete": complete.fingerprint,
            "output": sigma_output_fingerprint(output, domain=SigmaDomain.UNIT_FLOW),
        },
        "lane": (
            "publisher_declared_direct_ratio_endpoint_inclusive"
            if is_preset
            else "user_declared_direct_ratio_endpoint_inclusive"
        ),
        "license_boundary": "code_only_no_weight_or_lora_redistribution",
        "mode": "turbo_preset_publisher_declared" if is_preset else "turbo_custom_user_declared",
        "schema": MINIMAX_H3_SIGMA_NODE_SCHEMA_ID,
        "shift": {
            "audio": declaration.audio_shift,
            "kind": "direct_ratio",
            "transform_order": "unshifted_grid_then_single_video_audio_direct_ratio_then_terminal_zero",
            "video": declaration.video_shift,
        },
        "slicing": {
            "available_steps": available_steps,
            "end_step": effective_end,
            "output_steps": len(output) - 1,
            "start_step": start,
        },
        "timestep": {
            "clean": 1.0,
            "convention": "t_equals_one_minus_sigma",
            "terminal_sigma": 0.0,
        },
        "warnings": [
            "publisher_declared_schedule_not_artifact_verified"
            if is_preset
            else "user_declared_schedule_not_source_qualified",
            "lora_identity_not_checked",
            "audio_schedule_follows_host_video_shift",
            "sampler_is_user_selected",
        ],
    }
    return MiniMaxH3SigmaNodeResult(
        variant=public_variant,
        domain=SigmaDomain.UNIT_FLOW,
        sigmas=output,
        schedule_info_json=_canonical_info(info),
        declaration=declaration,
    )


def build_minimax_h3_sigma_schedule(
    *,
    variant: object,
    steps: object,
    start_step: object,
    end_step: object,
    recipe_id: object = None,
    turbo: object = None,
    custom_video_shift: object = None,
    custom_sigma_knots: object = None,
) -> MiniMaxH3SigmaNodeResult:
    """Build and slice the explicit Diffusers endpoint lane without host imports.

    ``steps`` is the number of sigma transitions.  The source-facing parity builder retains its
    ``grid_points`` vocabulary, so this adapter deliberately maps public ``N`` to ``N + 1``.
    """

    public_variant, selected_variant, base_profile = _variant(variant)
    requested_steps = _steps(steps)
    declaration = _resolve_declaration(
        public_variant=public_variant,
        steps=requested_steps,
        turbo=turbo,
        recipe_id=recipe_id,
        custom_video_shift=custom_video_shift,
        custom_sigma_knots=custom_sigma_knots,
    )
    if declaration is not None:
        return _build_declared_schedule(
            public_variant=public_variant,
            declaration=declaration,
            start_step=start_step,
            end_step=end_step,
        )
    selected_turbo = _resolve_turbo_profile(
        public_variant=public_variant,
        turbo=turbo,
        recipe_id=recipe_id,
    )
    if selected_turbo is not None:
        selected_recipe, turbo_profile, selector_source = selected_turbo
        return _build_turbo_schedule(
            public_variant=public_variant,
            profile=turbo_profile,
            recipe_id=selected_recipe,
            selector_source=selector_source,
            requested_steps=requested_steps,
            start_step=start_step,
            end_step=end_step,
        )
    return _build_base_schedule(
        public_variant=public_variant,
        selected_variant=selected_variant,
        profile=base_profile,
        requested_steps=requested_steps,
        start_step=start_step,
        end_step=end_step,
    )


def bind_minimax_h3_sigma_output_info(
    result: MiniMaxH3SigmaNodeResult, *, output_sigmas: tuple[float, ...]
) -> str:
    """Bind metadata to the exact values crossing the host tensor boundary."""

    if not isinstance(result, MiniMaxH3SigmaNodeResult) or len(output_sigmas) != len(result.sigmas):
        raise ScheduleContractError("MiniMax H3 output binding is inconsistent")
    values = validate_sigma_schedule(
        output_sigmas,
        domain=result.domain,
        expected_steps=len(output_sigmas) - 1,
        require_terminal_zero=False,
    )
    info = json.loads(result.schedule_info_json)
    if not isinstance(info, dict) or not isinstance(info.get("fingerprints"), dict):
        raise ScheduleContractError("MiniMax H3 schedule information is malformed")
    info["fingerprints"]["output"] = sigma_output_fingerprint(values, domain=result.domain)
    if result.recipe_id is not None:
        receipt_projection = info.get("turbo_receipt")
        receipt = deserialize_minimax_h3_turbo_public_receipt(
            json.dumps(
                receipt_projection, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
        )
        info["turbo_receipt"] = replace(
            receipt,
            schedule_fingerprint=sigma_output_fingerprint(values, domain=result.domain),
        ).projection()
    return _canonical_info(info)


def _native_node_result(
    *,
    compatibility_result: MiniMaxH3SigmaNodeResult,
    native_result: MiniMaxH3NativeScheduleResult,
) -> MiniMaxH3SigmaNodeResult:
    """Replace only the schedule-owned fields of accepted Base/Turbo metadata."""

    validation = native_result.validation
    info = json.loads(compatibility_result.schedule_info_json)
    if not isinstance(info, dict):
        raise ScheduleContractError("MiniMax H3 compatibility metadata is malformed")
    info["lane"] = "m4_17_comfyui_native_scheduler"
    info["mode"] = "experimental_comfyui_native_scheduler"
    info["scheduler"] = native_result.projection()
    info["license_boundary"] = "delegation_only_installed_comfyui_gpl"
    counts = info.get("counts")
    if not isinstance(counts, dict):
        raise ScheduleContractError("MiniMax H3 count metadata is malformed")
    counts.update(
        {
            "effective_grid_points": len(validation.output_sigmas),
            "effective_model_evaluations": validation.output_transitions,
            "effective_steps": validation.output_transitions,
            "effective_transitions": validation.output_transitions,
            "native_raw_sigmas": validation.raw_count,
            "native_basic_scheduler_sigmas": validation.basic_scheduler_count,
        }
    )
    slicing = info.get("slicing")
    if not isinstance(slicing, dict):
        raise ScheduleContractError("MiniMax H3 slicing metadata is malformed")
    slicing.update(
        {
            "available_steps": validation.basic_scheduler_count - 1,
            "end_step": validation.end_step,
            "output_steps": validation.output_transitions,
            "start_step": validation.start_step,
        }
    )
    shift = info.get("shift")
    if not isinstance(shift, dict):
        raise ScheduleContractError("MiniMax H3 shift metadata is malformed")
    shift["transform_order"] = "model_native_shift_then_host_scheduler_then_basic_tail"
    fingerprints = info.get("fingerprints")
    if not isinstance(fingerprints, dict):
        raise ScheduleContractError("MiniMax H3 fingerprint metadata is malformed")
    fingerprints["complete"] = sigma_output_fingerprint(
        validation.basic_scheduler_sigmas,
        domain=SigmaDomain.UNIT_FLOW,
    )
    fingerprints["output"] = validation.output_fingerprint
    warnings = info.get("warnings")
    if not isinstance(warnings, list):
        raise ScheduleContractError("MiniMax H3 warning metadata is malformed")
    warnings.append("experimental_comfyui_native_scheduler_not_official_minimax")
    declared = info.get("declared_schedule")
    if compatibility_result.declaration is not None:
        if not isinstance(declared, dict):
            raise ScheduleContractError("MiniMax H3 declared metadata is malformed")
        declared["host_shift_verified"] = True
    return MiniMaxH3SigmaNodeResult(
        variant=compatibility_result.variant,
        domain=SigmaDomain.UNIT_FLOW,
        sigmas=validation.output_sigmas,
        schedule_info_json=_canonical_info(info),
        recipe_id=compatibility_result.recipe_id,
        declaration=compatibility_result.declaration,
    )


class MiniMaxH3SigmaScheduler:
    """Construct pure or delegated MiniMax H3 video sigmas without model patching."""

    DESCRIPTION = (
        "Builds an explicit MiniMax H3 Base FL2VA or Ref2VA video sigma schedule; "
        "the scheduler selector includes experimental ComfyUI-native alternatives that require "
        "an already-shifted H3 MODEL; "
        "the optional turbo selector is Experimental — community, unsupported and only "
        "constructs sigmas. Load any matching community LoRA separately in the host workflow."
    )
    CATEGORY = "Sigmax/scheduling"
    FUNCTION = "build"
    RETURN_TYPES = ("SIGMAS", "STRING")
    RETURN_NAMES = ("sigmas", "schedule_info")
    OUTPUT_NODE = False
    EXPERIMENTAL = False

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple[object, ...]]]:
        return {
            "required": {
                "variant": (_MODES,),
                "steps": (
                    "INT",
                    {
                        "default": MINIMAX_H3_DEFAULT_STEPS,
                        "min": 1,
                        "max": MINIMAX_H3_MAX_STEPS,
                        "step": 1,
                    },
                ),
                "start_step": (
                    "INT",
                    {"default": 0, "min": 0, "max": MINIMAX_H3_MAX_STEPS - 1},
                ),
                "end_step": (
                    "INT",
                    {"default": -1, "min": -1, "max": MINIMAX_H3_MAX_STEPS},
                ),
            },
            "optional": {
                "turbo": (
                    MINIMAX_H3_TURBO_SELECTOR_CHOICES,
                    {
                        "default": "disabled",
                        "tooltip": (
                            "Turbo LoRA (Experimental — community, unsupported). "
                            "Select an exact recipe, a publisher preset, or custom to enter the "
                            "LoRA's steps, video shift and optional knots; the Scheduler does not "
                            "load or patch a LoRA."
                        ),
                    },
                ),
                "recipe_id": (
                    MINIMAX_H3_TURBO_RECIPE_CHOICES,
                    {
                        "default": "disabled",
                        "advanced": True,
                        "tooltip": (
                            "Legacy recipe_id compatibility alias for the experimental turbo "
                            "selector; prefer turbo."
                        ),
                    },
                ),
                "scheduler": (
                    MINIMAX_H3_SCHEDULER_CHOICES,
                    {
                        "default": MINIMAX_H3_DEFAULT_SCHEDULER,
                        "tooltip": (
                            "Scheduler (Experimental for native choices). h3_endpoint preserves "
                            "the Sigmax compatibility schedule; all other choices require an "
                            "already-shifted MiniMax H3 MODEL and delegate to ComfyUI."
                        ),
                    },
                ),
                "model": ("MODEL",),
                # IMPORTANT: append-only. Widget values are positional in saved UI workflows, so
                # new widgets must stay after every existing input.
                "custom_video_shift": (
                    "FLOAT",
                    {
                        "default": MINIMAX_H3_CUSTOM_DEFAULT_VIDEO_SHIFT,
                        "min": MINIMAX_H3_CUSTOM_MIN_VIDEO_SHIFT,
                        "max": MINIMAX_H3_CUSTOM_MAX_VIDEO_SHIFT,
                        "step": 0.01,
                        "tooltip": (
                            "Custom only: the LoRA publisher's video shift. Set the same value in "
                            "ModelSamplingMiniMaxH3 (shift_video, shift_audio 3)."
                        ),
                    },
                ),
                "custom_sigma_knots": (
                    "STRING",
                    {
                        "default": MINIMAX_H3_CUSTOM_DEFAULT_KNOTS,
                        "multiline": False,
                        "tooltip": (
                            "Custom only: optional unshifted knots from 1 to 0, comma-separated "
                            "(steps + 1 values). Empty uses the uniform grid."
                        ),
                    },
                ),
            },
        }

    def build(
        self,
        variant: object,
        steps: object,
        start_step: object,
        end_step: object,
        recipe_id: object = None,
        turbo: object = None,
        scheduler: object = MINIMAX_H3_DEFAULT_SCHEDULER,
        model: object = None,
        custom_video_shift: object = MINIMAX_H3_CUSTOM_DEFAULT_VIDEO_SHIFT,
        custom_sigma_knots: object = MINIMAX_H3_CUSTOM_DEFAULT_KNOTS,
    ) -> tuple[object, str]:
        compatibility_result = build_minimax_h3_sigma_schedule(
            variant=variant,
            steps=steps,
            start_step=start_step,
            end_step=end_step,
            recipe_id=recipe_id,
            turbo=turbo,
            custom_video_shift=custom_video_shift,
            custom_sigma_knots=custom_sigma_knots,
        )
        if scheduler == MINIMAX_H3_DEFAULT_SCHEDULER:
            if model is not None:
                raise MiniMaxH3SchedulerContractError(
                    MiniMaxH3SchedulerReasonCode.MODEL_FORBIDDEN,
                    "MODEL input is inert and therefore forbidden for h3_endpoint",
                )
            result = compatibility_result
        else:
            declaration = compatibility_result.declaration
            if declaration is not None and declaration.knots is not None:
                raise MiniMaxH3CustomError(
                    MiniMaxH3CustomReasonCode.CUSTOM_KNOTS_NATIVE_FORBIDDEN,
                    "explicit knots cannot be honored by a ComfyUI-native scheduler; "
                    "use h3_endpoint",
                )
            native_result = build_minimax_h3_native_schedule(
                model=model,
                scheduler=scheduler,
                variant=compatibility_result.variant,
                steps=steps,
                start_step=start_step,
                end_step=end_step,
                recipe_id=compatibility_result.recipe_id,
                declared_lane=None if declaration is None else declaration.declaration_id,
                declared_video_shift=None if declaration is None else declaration.video_shift,
            )
            result = _native_node_result(
                compatibility_result=compatibility_result,
                native_result=native_result,
            )
        try:
            torch = importlib.import_module("torch")
            tensor = torch.__dict__["tensor"]
            float32 = torch.__dict__["float32"]
        except (ImportError, KeyError) as exc:
            # CRITICAL: keep Torch execution-only; package imports remain dependency-free.
            raise RuntimeError(
                "ComfyUI host execution requires Torch float32 tensor support"
            ) from exc
        tensor = tensor(result.sigmas, dtype=float32)
        try:
            host_values = tuple(float(value) for value in tensor.tolist())
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError("ComfyUI host tensor must expose numeric tolist output") from exc
        return tensor, bind_minimax_h3_sigma_output_info(result, output_sigmas=host_values)


__all__ = [
    "MINIMAX_H3_SCHEDULER_CHOICES",
    "MINIMAX_H3_SIGMA_NODE_ID",
    "MINIMAX_H3_SIGMA_NODE_SCHEMA_ID",
    "MINIMAX_H3_TURBO_RECIPE_CHOICES",
    "MINIMAX_H3_TURBO_SELECTOR_CHOICES",
    "MiniMaxH3SigmaNodeResult",
    "MiniMaxH3SigmaScheduler",
    "bind_minimax_h3_sigma_output_info",
    "build_minimax_h3_sigma_schedule",
]
