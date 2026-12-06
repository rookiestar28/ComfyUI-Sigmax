"""Pure user-declared and publisher-declared MiniMax H3 Turbo schedules.

Every published H3 Turbo or distilled LoRA schedule (REF-45) is fully determined by two values:
an endpoint-inclusive unshifted grid (uniform ``N`` or an explicit knot list) and one direct-ratio
video shift applied once.  The audio shift is model-owned and fixed at 3.0.  A *custom*
declaration takes both values from the user; a *preset* is a pinned publisher declaration of the
same shape.  Nothing here loads, identifies or scales a LoRA, selects a sampler, or imports a host.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from typing import Final, Literal

from comfyui_sigmax.core import (
    ScheduleContractError,
    ScheduleOwnership,
    SigmaDomain,
    TransformContract,
    TransformStage,
    validate_transform_chain,
)
from comfyui_sigmax.profiles.minimax_h3 import MINIMAX_H3_AUDIO_SHIFT, MINIMAX_H3_MAX_STEPS

MINIMAX_H3_CUSTOM_SCHEMA_ID: Final = "sigmax.minimax-h3-custom-turbo/1"
MINIMAX_H3_CUSTOM_SELECTOR: Final = "custom"
MINIMAX_H3_CUSTOM_DEFAULT_VIDEO_SHIFT: Final = 12.0
MINIMAX_H3_CUSTOM_MIN_VIDEO_SHIFT: Final = 0.01
MINIMAX_H3_CUSTOM_MAX_VIDEO_SHIFT: Final = 100.0
MINIMAX_H3_CUSTOM_DEFAULT_KNOTS: Final = ""
MINIMAX_H3_CUSTOM_MAX_KNOT_CHARS: Final = 4096

MiniMaxH3CustomTask = Literal["fl2va", "ref2va"]
MiniMaxH3CustomLane = Literal["custom", "preset"]
MiniMaxH3CustomGrid = Literal["uniform", "explicit_knots"]

_TASKS: Final = ("fl2va", "ref2va")
_TRANSFORMS: Final = (
    TransformContract(
        name="minimax_h3_direct_ratio_video_shift",
        stage=TransformStage.PRIMARY_TIME_SHIFT,
        input_domain=SigmaDomain.UNIT_FLOW,
        output_domain=SigmaDomain.UNIT_FLOW,
    ),
    TransformContract(
        name="preserve_exact_terminal_zero",
        stage=TransformStage.TERMINAL,
        input_domain=SigmaDomain.UNIT_FLOW,
        output_domain=SigmaDomain.UNIT_FLOW,
    ),
)


class MiniMaxH3CustomReasonCode(str, Enum):
    """Stable fail-closed reasons for custom and preset declarations."""

    INVALID_SHIFT = "INVALID_SHIFT"
    INVALID_KNOTS = "INVALID_KNOTS"
    INVALID_STEPS = "INVALID_STEPS"
    INVALID_TASK = "INVALID_TASK"
    UNKNOWN_PRESET = "UNKNOWN_PRESET"
    CUSTOM_KNOTS_STEPS_MISMATCH = "CUSTOM_KNOTS_STEPS_MISMATCH"
    CUSTOM_INPUT_WITHOUT_CUSTOM_MODE = "CUSTOM_INPUT_WITHOUT_CUSTOM_MODE"
    CUSTOM_KNOTS_NATIVE_FORBIDDEN = "CUSTOM_KNOTS_NATIVE_FORBIDDEN"
    PRESET_STEPS_MISMATCH = "PRESET_STEPS_MISMATCH"
    PRESET_WRONG_TASK = "PRESET_WRONG_TASK"
    INVALID_SCHEDULE = "INVALID_SCHEDULE"


class MiniMaxH3CustomError(ScheduleContractError):
    """Contract error carrying a stable custom/preset reason code."""

    def __init__(self, reason_code: MiniMaxH3CustomReasonCode, message: str) -> None:
        self.reason_code = reason_code
        super().__init__(f"{reason_code.value}: {message}")


def _error(reason: MiniMaxH3CustomReasonCode, message: str) -> MiniMaxH3CustomError:
    return MiniMaxH3CustomError(reason, message)


@dataclass(frozen=True, slots=True, kw_only=True)
class MiniMaxH3TurboPresetSource:
    """One pinned primary source that states a preset's values."""

    url: str
    revision: str | None
    statement: str


@dataclass(frozen=True, slots=True, kw_only=True)
class MiniMaxH3TurboPreset:
    """A publisher-declared schedule of the custom shape, pinned to its sources."""

    preset_id: str
    tasks: tuple[MiniMaxH3CustomTask, ...]
    steps: int
    knots: tuple[float, ...] | None
    video_shift: float
    audio_shift: float
    publisher_sampler: str
    sources: tuple[MiniMaxH3TurboPresetSource, ...]

    def __post_init__(self) -> None:
        if not self.tasks or any(task not in _TASKS for task in self.tasks):
            raise ScheduleContractError("preset tasks must be explicit MiniMax H3 tasks")
        if self.knots is not None:
            _validate_knots(self.knots)
            if len(self.knots) != self.steps + 1:
                raise ScheduleContractError("preset knots must match the preset steps")
        _require_video_shift(self.video_shift)
        if self.audio_shift != MINIMAX_H3_AUDIO_SHIFT or not self.sources:
            raise ScheduleContractError("preset audio shift and sources must be explicit")


@dataclass(frozen=True, slots=True, kw_only=True)
class MiniMaxH3CustomDeclaration:
    """A validated custom or preset declaration before vector construction."""

    lane: MiniMaxH3CustomLane
    declaration_id: str
    task: MiniMaxH3CustomTask
    steps: int
    grid: MiniMaxH3CustomGrid
    knots: tuple[float, ...] | None
    video_shift: float
    audio_shift: float = MINIMAX_H3_AUDIO_SHIFT

    def projection(self) -> dict[str, object]:
        return {
            "audio_shift": self.audio_shift,
            "declaration_id": self.declaration_id,
            "grid": self.grid,
            "knots": None if self.knots is None else list(self.knots),
            "lane": self.lane,
            "steps": self.steps,
            "task": self.task,
            "video_shift": self.video_shift,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class MiniMaxH3CustomSchedule:
    """Float64 video/audio vectors for one declaration."""

    declaration: MiniMaxH3CustomDeclaration
    video_sigmas: tuple[float, ...]
    audio_sigmas: tuple[float, ...]

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            {
                "audio_sigmas": list(self.audio_sigmas),
                "declaration": self.declaration.projection(),
                "precision": "float64",
                "schema": MINIMAX_H3_CUSTOM_SCHEMA_ID,
                "video_sigmas": list(self.video_sigmas),
            },
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _require_task(task: object) -> MiniMaxH3CustomTask:
    if task == "fl2va":
        return "fl2va"
    if task == "ref2va":
        return "ref2va"
    raise _error(MiniMaxH3CustomReasonCode.INVALID_TASK, "task must be fl2va or ref2va")


def _require_steps(steps: object) -> int:
    if (
        not isinstance(steps, int)
        or isinstance(steps, bool)
        or not 1 <= steps <= MINIMAX_H3_MAX_STEPS
    ):
        raise _error(
            MiniMaxH3CustomReasonCode.INVALID_STEPS,
            f"steps must be an integer between 1 and {MINIMAX_H3_MAX_STEPS}",
        )
    return steps


def _require_video_shift(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _error(MiniMaxH3CustomReasonCode.INVALID_SHIFT, "video shift must be numeric")
    shift = float(value)
    if (
        not math.isfinite(shift)
        or not MINIMAX_H3_CUSTOM_MIN_VIDEO_SHIFT <= shift <= MINIMAX_H3_CUSTOM_MAX_VIDEO_SHIFT
    ):
        raise _error(
            MiniMaxH3CustomReasonCode.INVALID_SHIFT,
            f"video shift must be finite and between {MINIMAX_H3_CUSTOM_MIN_VIDEO_SHIFT} "
            f"and {MINIMAX_H3_CUSTOM_MAX_VIDEO_SHIFT}",
        )
    return shift


def _validate_knots(values: tuple[float, ...]) -> tuple[float, ...]:
    if len(values) < 2:
        raise _error(MiniMaxH3CustomReasonCode.INVALID_KNOTS, "knots need at least two values")
    if not all(math.isfinite(value) for value in values):
        raise _error(MiniMaxH3CustomReasonCode.INVALID_KNOTS, "knots must be finite")
    if values[0] != 1.0 or values[-1] != 0.0:
        raise _error(
            MiniMaxH3CustomReasonCode.INVALID_KNOTS, "knots must start at 1.0 and end at 0.0"
        )
    if not all(left > right for left, right in pairwise(values)):
        raise _error(MiniMaxH3CustomReasonCode.INVALID_KNOTS, "knots must strictly descend")
    return values


_PIKA_KNOTS: Final = (1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0)

MINIMAX_H3_TURBO_PRESETS: Final[tuple[MiniMaxH3TurboPreset, ...]] = (
    MiniMaxH3TurboPreset(
        preset_id="h3.ref2va.lightx2v-turbo-8-v1.0-768p",
        tasks=("ref2va",),
        steps=8,
        knots=None,
        video_shift=12.0,
        audio_shift=MINIMAX_H3_AUDIO_SHIFT,
        publisher_sampler="euler",
        sources=(
            MiniMaxH3TurboPresetSource(
                url="https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/51",
                revision=None,
                statement="publisher release post 2026-09-03: steps 8, video 12, audio 3, Euler",
            ),
            MiniMaxH3TurboPresetSource(
                url=(
                    "https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/main/"
                    "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
                ),
                revision="0eebcc7e79f9cb200927c80b8e7595265b770e34",  # pragma: allowlist secret
                statement="publisher ComfyUI LoRA release named by the post",
            ),
        ),
    ),
    MiniMaxH3TurboPreset(
        preset_id="h3.pika-h3-flex-6-v1",
        tasks=("fl2va", "ref2va"),
        steps=6,
        knots=_PIKA_KNOTS,
        video_shift=12.0,
        audio_shift=MINIMAX_H3_AUDIO_SHIFT,
        publisher_sampler="lcm",
        sources=(
            MiniMaxH3TurboPresetSource(
                url="https://huggingface.co/Pika-Labs/Pika-H3-Flex/blob/main/fl2va/manifest.json",
                revision="0ddf55ad7067ca1e76812253bd7b4600df87f759",  # pragma: allowlist secret
                statement="knots 1000/750/500/250/100/40/0, video 12, audio 3, method renoise",
            ),
            MiniMaxH3TurboPresetSource(
                url=(
                    "https://github.com/ModelTC/LightX2V/blob/main/configs/minimax_h3/distill/"
                    "6steps/minimax_h3_pika_ref2av_6step.json"
                ),
                revision="0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62",  # pragma: allowlist secret
                statement="infer_steps 6, lcm, distilled_sigma_values, video 12, audio 3",
            ),
        ),
    ),
)
MINIMAX_H3_TURBO_PRESET_IDS: Final = tuple(preset.preset_id for preset in MINIMAX_H3_TURBO_PRESETS)
_PRESETS_BY_ID: Final = {preset.preset_id: preset for preset in MINIMAX_H3_TURBO_PRESETS}


def parse_minimax_h3_sigma_knots(text: object) -> tuple[float, ...] | None:
    """Parse an unshifted knot list; an empty string selects the uniform grid."""

    if text is None:
        return None
    if not isinstance(text, str):
        raise _error(MiniMaxH3CustomReasonCode.INVALID_KNOTS, "knots must be text")
    if len(text) > MINIMAX_H3_CUSTOM_MAX_KNOT_CHARS:
        raise _error(
            MiniMaxH3CustomReasonCode.INVALID_KNOTS,
            f"knots must not exceed {MINIMAX_H3_CUSTOM_MAX_KNOT_CHARS} characters",
        )
    body = text.strip()
    if not body:
        return None
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    values: list[float] = []
    for item in body.split(","):
        token = item.strip()
        if not token:
            raise _error(MiniMaxH3CustomReasonCode.INVALID_KNOTS, "knots contain an empty item")
        try:
            values.append(float(token))
        except ValueError as exc:
            raise _error(
                MiniMaxH3CustomReasonCode.INVALID_KNOTS, "knots must be decimal numbers"
            ) from exc
    return _validate_knots(tuple(values))


def require_minimax_h3_custom_inputs_unused(*, video_shift: object, knots: object) -> None:
    """Reject custom-only inputs outside custom mode instead of silently ignoring them."""

    shift_is_default = video_shift is None or (
        not isinstance(video_shift, bool)
        and isinstance(video_shift, (int, float))
        and float(video_shift) == MINIMAX_H3_CUSTOM_DEFAULT_VIDEO_SHIFT
    )
    knots_are_default = knots is None or knots == MINIMAX_H3_CUSTOM_DEFAULT_KNOTS
    if not shift_is_default or not knots_are_default:
        raise _error(
            MiniMaxH3CustomReasonCode.CUSTOM_INPUT_WITHOUT_CUSTOM_MODE,
            "custom_video_shift and custom_sigma_knots apply only when turbo is 'custom'; "
            "reset them to 12.0 and empty or select 'custom'",
        )


def declare_minimax_h3_custom_schedule(
    *, task: object, steps: object, video_shift: object, knots: object
) -> MiniMaxH3CustomDeclaration:
    """Validate a user declaration of grid and video shift."""

    selected_task = _require_task(task)
    selected_steps = _require_steps(steps)
    shift = _require_video_shift(
        MINIMAX_H3_CUSTOM_DEFAULT_VIDEO_SHIFT if video_shift is None else video_shift
    )
    parsed = parse_minimax_h3_sigma_knots(knots)
    if parsed is not None and len(parsed) != selected_steps + 1:
        raise _error(
            MiniMaxH3CustomReasonCode.CUSTOM_KNOTS_STEPS_MISMATCH,
            f"{len(parsed)} knots define {len(parsed) - 1} steps, but steps is {selected_steps}",
        )
    return MiniMaxH3CustomDeclaration(
        lane="custom",
        declaration_id=MINIMAX_H3_CUSTOM_SELECTOR,
        task=selected_task,
        steps=selected_steps,
        grid="uniform" if parsed is None else "explicit_knots",
        knots=parsed,
        video_shift=shift,
    )


def get_minimax_h3_turbo_preset(preset_id: object) -> MiniMaxH3TurboPreset:
    preset = _PRESETS_BY_ID.get(preset_id) if isinstance(preset_id, str) else None
    if preset is None:
        raise _error(MiniMaxH3CustomReasonCode.UNKNOWN_PRESET, "preset is not declared")
    return preset


def declare_minimax_h3_preset_schedule(
    *, preset_id: object, task: object, steps: object
) -> MiniMaxH3CustomDeclaration:
    """Validate a pinned publisher preset against the selected task and steps."""

    preset = get_minimax_h3_turbo_preset(preset_id)
    selected_task = _require_task(task)
    selected_steps = _require_steps(steps)
    if selected_task not in preset.tasks:
        raise _error(
            MiniMaxH3CustomReasonCode.PRESET_WRONG_TASK,
            f"preset {preset.preset_id!r} applies to {', '.join(preset.tasks)}",
        )
    if selected_steps != preset.steps:
        raise _error(
            MiniMaxH3CustomReasonCode.PRESET_STEPS_MISMATCH,
            f"preset {preset.preset_id!r} requires steps={preset.steps}",
        )
    return MiniMaxH3CustomDeclaration(
        lane="preset",
        declaration_id=preset.preset_id,
        task=selected_task,
        steps=preset.steps,
        grid="uniform" if preset.knots is None else "explicit_knots",
        knots=preset.knots,
        video_shift=preset.video_shift,
        audio_shift=preset.audio_shift,
    )


def _base_grid(declaration: MiniMaxH3CustomDeclaration) -> tuple[float, ...]:
    if declaration.knots is not None:
        return declaration.knots
    steps = declaration.steps
    # IMPORTANT: keep the accepted M6-13 expression `(N - i) / N`; `linspace`-style accumulation
    # would move float64 ulps and break bit equality with the four qualified recipe vectors.
    return (*((steps - index) / steps for index in range(steps)), 0.0)


def _direct_ratio(value: float, shift: float) -> float:
    if value in (0.0, 1.0):
        return value
    # IMPORTANT: same operation order as the M6-13 recipe lane; the shift is applied exactly once
    # to an unshifted base value.  Never feed already-shifted sigmas back through this function.
    return shift * value / (1.0 + (shift - 1.0) * value)


def build_minimax_h3_custom_schedule(
    declaration: MiniMaxH3CustomDeclaration,
) -> MiniMaxH3CustomSchedule:
    """Construct float64 paired vectors with one shift per modality and an exact terminal zero."""

    if not isinstance(declaration, MiniMaxH3CustomDeclaration):
        raise ScheduleContractError("custom schedule requires a validated declaration")
    validate_transform_chain(ScheduleOwnership.EXTERNAL_SIGMAS, SigmaDomain.UNIT_FLOW, _TRANSFORMS)
    base = _base_grid(declaration)
    video = tuple(_direct_ratio(value, declaration.video_shift) for value in base)
    audio = tuple(_direct_ratio(value, declaration.audio_shift) for value in base)
    for vector in (video, audio):
        if (
            len(vector) != declaration.steps + 1
            or not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in vector)
            or not all(left > right for left, right in pairwise(vector))
            or vector[0] != 1.0
            or vector[-1] != 0.0
        ):
            raise _error(
                MiniMaxH3CustomReasonCode.INVALID_SCHEDULE,
                "constructed schedule violates length, domain, order or endpoints",
            )
    return MiniMaxH3CustomSchedule(declaration=declaration, video_sigmas=video, audio_sigmas=audio)


__all__ = [
    "MINIMAX_H3_CUSTOM_DEFAULT_KNOTS",
    "MINIMAX_H3_CUSTOM_DEFAULT_VIDEO_SHIFT",
    "MINIMAX_H3_CUSTOM_MAX_KNOT_CHARS",
    "MINIMAX_H3_CUSTOM_MAX_VIDEO_SHIFT",
    "MINIMAX_H3_CUSTOM_MIN_VIDEO_SHIFT",
    "MINIMAX_H3_CUSTOM_SCHEMA_ID",
    "MINIMAX_H3_CUSTOM_SELECTOR",
    "MINIMAX_H3_TURBO_PRESETS",
    "MINIMAX_H3_TURBO_PRESET_IDS",
    "MiniMaxH3CustomDeclaration",
    "MiniMaxH3CustomError",
    "MiniMaxH3CustomReasonCode",
    "MiniMaxH3CustomSchedule",
    "MiniMaxH3TurboPreset",
    "MiniMaxH3TurboPresetSource",
    "build_minimax_h3_custom_schedule",
    "declare_minimax_h3_custom_schedule",
    "declare_minimax_h3_preset_schedule",
    "get_minimax_h3_turbo_preset",
    "parse_minimax_h3_sigma_knots",
    "require_minimax_h3_custom_inputs_unused",
]
