"""Check MiniMax H3 PDD image ownership and qualify the native simple schedule."""

from __future__ import annotations

import importlib
import inspect
import struct
from enum import Enum
from types import ModuleType
from typing import Any, Final, cast

from comfyui_sigmax.core import ScheduleContractError, ScheduleResult
from comfyui_sigmax.profiles.minimax_h3_pdd_image import (
    PDDImageContractError,
    PDDImageProfileId,
    build_pdd_image_schedule,
    validate_pdd_grid,
)

_VIDEO_SHIFT: Final = "minimax_h3_sigma_shift_video"
_AUDIO_SHIFT: Final = "minimax_h3_sigma_shift_audio"
_MISSING: Final = object()


class PDDImageNodeReason(str, Enum):
    """Stable failures at the ComfyUI MODEL and scheduler boundaries."""

    INVALID_RECIPE = "invalid_recipe"
    MODEL_REQUIRED = "model_required"
    WRONG_FAMILY = "wrong_family"
    OWNERSHIP_CONFLICT = "ownership_conflict"
    PDD_GRID_MISMATCH = "pdd_grid_mismatch"
    SHIFT_MISMATCH = "shift_mismatch"
    UNSUPPORTED_HOST = "unsupported_host"
    DELEGATE_MISMATCH = "delegate_mismatch"


class PDDImageNodeError(ScheduleContractError):
    def __init__(self, reason: PDDImageNodeReason, message: str) -> None:
        self.reason = reason
        super().__init__(f"minimax_h3_pdd_image.{reason.value}: {message}")


def _field(instance: object, name: str) -> object:
    # ComfyUI and Torch use descriptors and registered submodules. Static reads avoid MODEL getters.
    return inspect.getattr_static(instance, name, _MISSING)


def _entry(table: object, name: str, reason: PDDImageNodeReason) -> object:
    if table is _MISSING:
        return _MISSING
    if type(table) is not dict:
        raise PDDImageNodeError(reason, "MODEL metadata must use a plain dictionary")
    # Ignore non-string keys without invoking equality on checkpoint metadata objects.
    for key, value in cast(dict[object, object], table).items():
        if type(key) is str and key == name:
            return value
    return _MISSING


def _host_module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise PDDImageNodeError(
            PDDImageNodeReason.UNSUPPORTED_HOST, "required ComfyUI or Torch module is unavailable"
        ) from exc


def _host_class(module: ModuleType, name: str) -> type:
    kind = getattr(module, name, None)
    if not isinstance(kind, type):
        raise PDDImageNodeError(
            PDDImageNodeReason.UNSUPPORTED_HOST,
            "required ComfyUI sampling or model type is unavailable",
        )
    return kind


def _packed(values: tuple[float, ...]) -> bytes:
    return struct.pack(f">{len(values)}f", *values)


def _tensor_values(
    torch: ModuleType, tensor: object, count: int, reason: PDDImageNodeReason
) -> tuple[float, ...]:
    if (
        type(tensor) is torch.Tensor
        and getattr(tensor, "shape", None) == (count,)
        and getattr(tensor, "dtype", None) is torch.float32
        and getattr(tensor, "layout", None) is torch.strided
    ):
        # Bind to the trusted Tensor class, even when the instance has extra attributes.
        tensor_api = cast(Any, torch.Tensor)
        try:
            values = tensor_api.tolist(tensor_api.cpu(tensor_api.detach(tensor)))
        except (RuntimeError, TypeError, ValueError) as exc:
            raise PDDImageNodeError(reason, "float32 schedule could not be read") from exc
        if type(values) is list and len(values) == count and all(type(x) is float for x in values):
            return tuple(values)
    raise PDDImageNodeError(reason, "expected a bounded, one-dimensional float32 schedule tensor")


def _sampling_and_markers(
    model: object, base: object, *, is_image: bool
) -> tuple[object, object, object]:
    conflict = PDDImageNodeReason.OWNERSHIP_CONFLICT
    active = _entry(_field(model, "object_patches"), "model_sampling", conflict)
    backup = _entry(_field(model, "object_patches_backup"), "model_sampling", conflict)
    options = _entry(_field(model, "model_options"), "transformer_options", conflict)
    video = _entry(options, _VIDEO_SHIFT, conflict)
    audio = _entry(options, _AUDIO_SHIFT, conflict)
    if is_image and any(value is not _MISSING for value in (active, backup, video, audio)):
        raise PDDImageNodeError(conflict, "H3-Image requires its unpatched PDD sampling object")

    # Match ModelPatcher's active/backup precedence. Torch registers native sampling in _modules.
    for sampling in (active, backup, _field(base, "model_sampling")):
        if sampling is not _MISSING:
            return sampling, video, audio
    sampling = _entry(_field(base, "_modules"), "model_sampling", conflict)
    return sampling, video, audio


def _verify_image(
    torch: ModuleType,
    sampling: object,
    config: object,
    profile: PDDImageProfileId,
    steps: int,
) -> None:
    native_kind = _host_class(
        _host_module("comfy.ldm.minimax.sampling"), "MiniMaxH3ImageModelSampling"
    )
    if type(sampling) is not native_kind:
        raise PDDImageNodeError(
            PDDImageNodeReason.OWNERSHIP_CONFLICT, "H3-Image sampling must be checkpoint-native PDD"
        )
    reason = PDDImageNodeReason.PDD_GRID_MISMATCH
    declared_steps = _entry(config, "pdd_steps", reason)
    if type(declared_steps) is not int or declared_steps != steps:
        raise PDDImageNodeError(reason, "H3-Image does not declare the selected fixed step count")
    try:
        declared = validate_pdd_grid(_entry(config, "pdd_sigmas", reason), profile)
    except PDDImageContractError as exc:
        raise PDDImageNodeError(
            reason, "H3-Image checkpoint grid differs from the fixed profile"
        ) from exc
    # The native grid is stored ascending and can diverge from the checkpoint metadata.
    grid = _entry(_field(sampling, "_buffers"), "grid", reason)
    actual = _tensor_values(torch, grid, steps + 1, reason)
    if _packed(actual) != _packed(tuple(reversed(declared))):
        raise PDDImageNodeError(
            reason, "H3-Image effective grid differs from its checkpoint metadata"
        )


def _verify_p_image(sampling: object, video: object, audio: object) -> None:
    native_kind = _host_class(_host_module("comfy.model_sampling"), "ModelSamplingAV")
    shifts = (video, audio, _field(sampling, "shift"), _field(sampling, "audio_shift"))
    if native_kind not in type.__getattribute__(type(sampling), "__mro__") or not all(
        type(shift) in (int, float) and shift == 1.0 for shift in shifts
    ):
        raise PDDImageNodeError(
            PDDImageNodeReason.SHIFT_MISMATCH,
            "P-Image requires paired native and marked shifts of 1.0",
        )


def _delegate_simple(torch: ModuleType, sampling: object, schedule: ScheduleResult) -> str:
    version = getattr(_host_module("comfyui_version"), "__version__", None)
    reason = PDDImageNodeReason.UNSUPPORTED_HOST
    if type(version) is not str or version != "0.47.0":
        raise PDDImageNodeError(reason, "PDD image simple is qualified for ComfyUI 0.47.0")
    calculate = getattr(_host_module("comfy.samplers"), "calculate_sigmas", None)
    if not callable(calculate):
        raise PDDImageNodeError(reason, "ComfyUI does not expose the simple scheduler dispatcher")
    steps = schedule.effective_inputs.steps
    reason = PDDImageNodeReason.DELEGATE_MISMATCH
    try:
        result = calculate(sampling, "simple", steps)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise PDDImageNodeError(
            reason, "ComfyUI could not execute the fixed simple schedule"
        ) from exc
    actual = _tensor_values(torch, result, len(schedule.sigmas), reason)
    if _packed(actual) != _packed(schedule.sigmas):
        raise PDDImageNodeError(
            reason, "ComfyUI simple output differs from the qualified float32 grid"
        )
    return version


def build_comfyui_pdd_image_schedule(
    recipe: object, model: object
) -> tuple[object, ScheduleResult, str | None]:
    """Construct one fixed sigma schedule after checking its actual MODEL owner."""
    if type(recipe) is not str:
        raise PDDImageNodeError(PDDImageNodeReason.INVALID_RECIPE, "select one fixed image recipe")
    try:
        profile = PDDImageProfileId(recipe)
    except ValueError as exc:
        raise PDDImageNodeError(
            PDDImageNodeReason.INVALID_RECIPE, "select one fixed image recipe"
        ) from exc
    if model is None:
        raise PDDImageNodeError(PDDImageNodeReason.MODEL_REQUIRED, "connect the recipe's MODEL")

    # Import host dependencies during execution only. Registration also runs on the older host.
    supported_models = _host_module("comfy.supported_models")
    is_image = profile is not PDDImageProfileId.P_IMAGE_OFFICIAL
    kind = _host_class(supported_models, "MiniMaxH3Image" if is_image else "MiniMaxH3")
    base = _field(model, "model")
    config = _field(base, "model_config")
    unet = _field(config, "unet_config")
    reason = PDDImageNodeReason.WRONG_FAMILY
    family = _entry(unet, "image_model", reason)
    expected_family = "minimax_h3_image" if is_image else "minimax_h3"
    if type(config) is not kind or type(family) is not str or family != expected_family:
        raise PDDImageNodeError(reason, "MODEL family differs from the selected image recipe")

    sampling, video, audio = _sampling_and_markers(model, base, is_image=is_image)
    torch = _host_module("torch")
    steps = 6 if is_image else 8
    if is_image:
        _verify_image(torch, sampling, unet, profile, steps)
    else:
        _verify_p_image(sampling, video, audio)

    schedule = build_pdd_image_schedule(profile=profile, steps=steps, precision="float32")
    version = None
    if profile is PDDImageProfileId.H3_COMFYUI_SIMPLE:
        version = _delegate_simple(torch, sampling, schedule)
    return torch.tensor(schedule.sigmas, dtype=torch.float32, device="cpu"), schedule, version
