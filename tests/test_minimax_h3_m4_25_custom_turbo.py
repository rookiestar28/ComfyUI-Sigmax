"""M4-25 user-declared and publisher-preset MiniMax H3 Turbo schedule contracts."""

from __future__ import annotations

import importlib
import json
import math
import struct
from fractions import Fraction
from itertools import pairwise
from types import SimpleNamespace
from typing import ClassVar, cast

import pytest
from comfyui_sigmax.adapters import minimax_h3_scheduler as adapter
from comfyui_sigmax.core import ScheduleContractError
from comfyui_sigmax.nodes.minimax_h3_sigma_scheduler import (
    MINIMAX_H3_TURBO_RECIPE_CHOICES,
    MINIMAX_H3_TURBO_SELECTOR_CHOICES,
    MiniMaxH3SigmaScheduler,
    build_minimax_h3_sigma_schedule,
)
from comfyui_sigmax.profiles.minimax_h3_custom import (
    MINIMAX_H3_CUSTOM_MAX_KNOT_CHARS,
    MINIMAX_H3_TURBO_PRESET_IDS,
    MINIMAX_H3_TURBO_PRESETS,
    MiniMaxH3CustomError,
    build_minimax_h3_custom_schedule,
    declare_minimax_h3_custom_schedule,
    declare_minimax_h3_preset_schedule,
    parse_minimax_h3_sigma_knots,
)
from comfyui_sigmax.profiles.minimax_h3_scheduler_contract import (
    MINIMAX_H3_NATIVE_SCHEDULERS,
    MiniMaxH3SchedulerContractError,
    minimax_h3_scheduler_contract_fingerprint,
)
from comfyui_sigmax.profiles.minimax_h3_turbo import build_minimax_h3_turbo_schedule
from comfyui_sigmax.profiles.minimax_h3_turbo_public import MINIMAX_H3_TURBO_RECIPE_IDS

_FL2VA = "H3 Base FL2VA"
_REF2VA = "H3 Base Ref2VA"
_PIKA = "h3.pika-h3-flex-6-v1"
_REF2V_8 = "h3.ref2va.lightx2v-turbo-8-v1.0-768p"
_PIKA_KNOTS_TEXT = "1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0"
_RECIPES = (
    ("h3.fl2va.lightx2v-turbo-4-v0.1-544p", "fl2va", 4, 12.0),
    ("h3.fl2va.lightx2v-turbo-8-v1.0-544p", "fl2va", 8, 12.0),
    ("h3.fl2va.lightx2v-turbo-4-v1.0-768p", "fl2va", 4, 6.0),
    ("h3.ref2va.lightx2v-turbo-4-v0.1-544p", "ref2va", 4, 12.0),
)
# REF-45 Section 4: every release whose publisher states its steps and video shift.
_REF45_STATED = (
    ("FL2V 4-step v0.1 544p", "fl2va", 4, 12.0, None),
    ("FL2V 4-step v1.0 768p", "fl2va", 4, 6.0, None),
    ("FL2V 4-step v1.1 768p", "fl2va", 4, 6.0, None),
    ("FL2V 4-step v1.2 768p", "fl2va", 4, 6.0, None),
    ("FL2V 4-step v1.3 768p", "fl2va", 4, 6.0, None),
    ("FL2V 8-step v1.0 544p", "fl2va", 8, 12.0, None),
    ("FL2V 8-step v1.0 768p", "fl2va", 8, 6.0, None),
    ("FL2V 8-step v1.1 768p", "fl2va", 8, 6.0, None),
    ("FL2V 8-step v1.2 768p", "fl2va", 8, 12.0, None),
    ("REF2V 4-step v0.1", "ref2va", 4, 12.0, None),
    ("REF2V 8-step v1.0 768p", "ref2va", 8, 12.0, None),
    ("Pika H3 Flex FL2VA", "fl2va", 6, 12.0, _PIKA_KNOTS_TEXT),
    ("Pika H3 Flex Ref2VA", "ref2va", 6, 12.0, _PIKA_KNOTS_TEXT),
)


def _exact(base: Fraction, shift: float) -> float:
    value = Fraction(shift) * base / (1 + (Fraction(shift) - 1) * base)
    return float(value)


def _f32(value: float) -> float:
    return float(struct.unpack(">f", struct.pack(">f", value))[0])


def _info(result: object) -> dict[str, object]:
    return cast(dict[str, object], json.loads(cast(str, result.schedule_info_json)))  # type: ignore[attr-defined]


def _reason(exc: pytest.ExceptionInfo[MiniMaxH3CustomError]) -> str:
    return exc.value.reason_code.value


# --- pure builder -------------------------------------------------------------------------------


@pytest.mark.parametrize(("recipe_id", "task", "steps", "shift"), _RECIPES)
def test_custom_uniform_equals_each_qualified_recipe_bit_for_bit(
    recipe_id: str, task: str, steps: int, shift: float
) -> None:
    recipe = build_minimax_h3_turbo_schedule(recipe_id, nfe=steps, precision="float64", task=task)
    custom = build_minimax_h3_custom_schedule(
        declare_minimax_h3_custom_schedule(task=task, steps=steps, video_shift=shift, knots="")
    )
    assert custom.video_sigmas == recipe.video_sigmas
    assert custom.audio_sigmas == recipe.audio_sigmas
    assert [_f32(value) for value in custom.video_sigmas] == [
        _f32(value) for value in recipe.video_sigmas
    ]


@pytest.mark.parametrize(("label", "task", "steps", "shift", "knots"), _REF45_STATED)
def test_every_ref45_stated_release_is_reproduced(
    label: str, task: str, steps: int, shift: float, knots: str | None
) -> None:
    schedule = build_minimax_h3_custom_schedule(
        declare_minimax_h3_custom_schedule(
            task=task, steps=steps, video_shift=shift, knots=knots or ""
        )
    )
    base = (
        [Fraction(value) for value in parse_minimax_h3_sigma_knots(knots) or ()]
        if knots
        else [Fraction(steps - index, steps) for index in range(steps + 1)]
    )
    expected = [_exact(value, shift) for value in base]
    assert len(schedule.video_sigmas) == steps + 1, label
    assert schedule.video_sigmas[0] == 1.0 and schedule.video_sigmas[-1] == 0.0, label
    errors = [abs(a - b) for a, b in zip(schedule.video_sigmas, expected, strict=True)]
    assert max(errors) <= 2.3e-16, label
    assert all(left > right for left, right in pairwise(schedule.video_sigmas))


def test_pika_preset_matches_ref45_vectors_and_publisher_values() -> None:
    preset = build_minimax_h3_custom_schedule(
        declare_minimax_h3_preset_schedule(preset_id=_PIKA, task="fl2va", steps=6)
    )
    custom = build_minimax_h3_custom_schedule(
        declare_minimax_h3_custom_schedule(
            task="fl2va", steps=6, video_shift=12.0, knots=_PIKA_KNOTS_TEXT
        )
    )
    assert preset.video_sigmas == custom.video_sigmas
    assert [round(value, 6) for value in preset.video_sigmas] == [
        1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0,
    ]  # fmt: skip
    assert [round(value, 6) for value in preset.audio_sigmas] == [
        1.0, 0.9, 0.75, 0.5, 0.25, 0.111111, 0.0,
    ]  # fmt: skip
    template = (1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0)
    assert max(abs(a - b) for a, b in zip(preset.video_sigmas, template, strict=True)) < 5e-7


def test_ref2v_preset_matches_its_publisher_values_and_the_8_step_recipe_vector() -> None:
    preset = build_minimax_h3_custom_schedule(
        declare_minimax_h3_preset_schedule(preset_id=_REF2V_8, task="ref2va", steps=8)
    )
    recipe = build_minimax_h3_turbo_schedule(
        "h3.fl2va.lightx2v-turbo-8-v1.0-544p", nfe=8, precision="float64", task="fl2va"
    )
    assert preset.declaration.video_shift == 12.0 and preset.declaration.audio_shift == 3.0
    assert preset.video_sigmas == recipe.video_sigmas


def test_preset_table_is_pinned_and_disjoint_from_recipes() -> None:
    assert MINIMAX_H3_TURBO_PRESET_IDS == (_REF2V_8, _PIKA)
    assert not set(MINIMAX_H3_TURBO_PRESET_IDS) & set(MINIMAX_H3_TURBO_RECIPE_IDS)
    by_id = {preset.preset_id: preset for preset in MINIMAX_H3_TURBO_PRESETS}
    assert by_id[_REF2V_8].tasks == ("ref2va",) and by_id[_REF2V_8].steps == 8
    assert by_id[_REF2V_8].knots is None and by_id[_REF2V_8].publisher_sampler == "euler"
    assert by_id[_PIKA].tasks == ("fl2va", "ref2va") and by_id[_PIKA].steps == 6
    assert by_id[_PIKA].knots == (1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0)
    assert by_id[_PIKA].publisher_sampler == "lcm"
    for preset in MINIMAX_H3_TURBO_PRESETS:
        assert preset.video_shift == 12.0 and preset.audio_shift == 3.0
        assert all(source.url.startswith("https://") for source in preset.sources)


def test_fingerprints_are_deterministic_and_identity_bound() -> None:
    def fingerprint(**kwargs: object) -> str:
        return build_minimax_h3_custom_schedule(
            declare_minimax_h3_custom_schedule(**kwargs)
        ).fingerprint

    first = fingerprint(task="fl2va", steps=8, video_shift=6.0, knots="")
    assert first == fingerprint(task="fl2va", steps=8, video_shift=6.0, knots="")
    assert first != fingerprint(task="fl2va", steps=8, video_shift=6.01, knots="")
    assert first != fingerprint(task="ref2va", steps=8, video_shift=6.0, knots="")
    preset = build_minimax_h3_custom_schedule(
        declare_minimax_h3_preset_schedule(preset_id=_REF2V_8, task="ref2va", steps=8)
    )
    custom = build_minimax_h3_custom_schedule(
        declare_minimax_h3_custom_schedule(task="ref2va", steps=8, video_shift=12.0, knots="")
    )
    assert preset.video_sigmas == custom.video_sigmas
    assert preset.fingerprint != custom.fingerprint


@pytest.mark.parametrize(
    ("knots", "steps"),
    [
        ("0.9, 0.5, 0.0", 2),
        ("1.0, 0.5, 0.1", 2),
        ("1.0, 0.5, 0.5, 0.0", 3),
        ("1.0, 0.6, 0.7, 0.0", 3),
        ("1.0, nan, 0.0", 2),
        ("1.0, inf, 0.0", 2),
        ("1.0, abc, 0.0", 2),
        ("1.0,, 0.0", 2),
        ("1.0", 1),
        ("[1.0, 0.5, 0.0", 2),
        ("1e400, 0.5, 0.0", 2),
    ],
)
def test_malformed_knots_fail_closed(knots: str, steps: int) -> None:
    with pytest.raises(MiniMaxH3CustomError) as exc:
        declare_minimax_h3_custom_schedule(task="fl2va", steps=steps, video_shift=12.0, knots=knots)
    assert _reason(exc) == "INVALID_KNOTS"


def test_knot_parser_accepts_brackets_and_whitespace_and_bounds_length() -> None:
    assert parse_minimax_h3_sigma_knots(" [1, 0.5 ,0] ") == (1.0, 0.5, 0.0)
    assert parse_minimax_h3_sigma_knots("   ") is None
    with pytest.raises(MiniMaxH3CustomError) as exc:
        parse_minimax_h3_sigma_knots("1," + " " * MINIMAX_H3_CUSTOM_MAX_KNOT_CHARS + "0")
    assert _reason(exc) == "INVALID_KNOTS"


def test_knot_count_must_match_steps() -> None:
    with pytest.raises(MiniMaxH3CustomError) as exc:
        declare_minimax_h3_custom_schedule(
            task="fl2va", steps=8, video_shift=12.0, knots=_PIKA_KNOTS_TEXT
        )
    assert _reason(exc) == "CUSTOM_KNOTS_STEPS_MISMATCH"


@pytest.mark.parametrize("shift", [0.0, 0.009, 100.01, -1.0, math.inf, math.nan, True, "6"])
def test_invalid_video_shift_fails_closed(shift: object) -> None:
    with pytest.raises(MiniMaxH3CustomError) as exc:
        declare_minimax_h3_custom_schedule(task="fl2va", steps=4, video_shift=shift, knots="")
    assert _reason(exc) == "INVALID_SHIFT"


def test_shift_bounds_are_inclusive() -> None:
    for shift in (0.01, 100.0):
        schedule = build_minimax_h3_custom_schedule(
            declare_minimax_h3_custom_schedule(task="fl2va", steps=4, video_shift=shift, knots="")
        )
        assert schedule.video_sigmas[0] == 1.0 and schedule.video_sigmas[-1] == 0.0


def test_preset_steps_and_task_fail_closed() -> None:
    with pytest.raises(MiniMaxH3CustomError) as exc:
        declare_minimax_h3_preset_schedule(preset_id=_REF2V_8, task="ref2va", steps=4)
    assert _reason(exc) == "PRESET_STEPS_MISMATCH"
    with pytest.raises(MiniMaxH3CustomError) as exc:
        declare_minimax_h3_preset_schedule(preset_id=_REF2V_8, task="fl2va", steps=8)
    assert _reason(exc) == "PRESET_WRONG_TASK"
    with pytest.raises(MiniMaxH3CustomError) as exc:
        declare_minimax_h3_preset_schedule(preset_id="h3.unknown", task="fl2va", steps=8)
    assert _reason(exc) == "UNKNOWN_PRESET"


# --- node ---------------------------------------------------------------------------------------


def test_schema_appends_custom_inputs_and_extends_only_turbo() -> None:
    inputs = MiniMaxH3SigmaScheduler.INPUT_TYPES()
    assert tuple(inputs["required"]) == ("variant", "steps", "start_step", "end_step")
    optional = inputs["optional"]
    assert tuple(optional) == (
        "turbo",
        "recipe_id",
        "scheduler",
        "model",
        "custom_video_shift",
        "custom_sigma_knots",
    )
    assert (
        *MINIMAX_H3_TURBO_RECIPE_CHOICES,
        _REF2V_8,
        _PIKA,
        "custom",
    ) == MINIMAX_H3_TURBO_SELECTOR_CHOICES
    assert optional["turbo"][0] == MINIMAX_H3_TURBO_SELECTOR_CHOICES
    assert optional["recipe_id"][0] == MINIMAX_H3_TURBO_RECIPE_CHOICES
    shift = cast(tuple[str, dict[str, object]], optional["custom_video_shift"])
    knots = cast(tuple[str, dict[str, object]], optional["custom_sigma_knots"])
    assert shift[0] == "FLOAT"
    assert (shift[1]["default"], shift[1]["min"], shift[1]["max"], shift[1]["step"]) == (
        12.0,
        0.01,
        100.0,
        0.01,
    )
    assert knots[0] == "STRING" and knots[1]["default"] == "" and knots[1]["multiline"] is False


def test_legacy_positional_widget_values_map_unchanged() -> None:
    inputs = MiniMaxH3SigmaScheduler.INPUT_TYPES()
    widgets = [
        name
        for section in ("required", "optional")
        for name, spec in inputs[section].items()
        if spec[0] != "MODEL"
    ]
    legacy = ["variant", "steps", "start_step", "end_step", "turbo", "recipe_id", "scheduler"]
    assert widgets[: len(legacy)] == legacy
    assert widgets[len(legacy) :] == ["custom_video_shift", "custom_sigma_knots"]
    saved = [_FL2VA, 4, 0, -1, "h3.fl2va.lightx2v-turbo-4-v1.0-768p", "disabled", "h3_endpoint"]
    mapped = dict(zip(widgets, saved, strict=False))
    mapped["custom_video_shift"] = inputs["optional"]["custom_video_shift"][1]["default"]  # type: ignore[index]
    mapped["custom_sigma_knots"] = inputs["optional"]["custom_sigma_knots"][1]["default"]  # type: ignore[index]
    mapped.pop("scheduler")
    reloaded = build_minimax_h3_sigma_schedule(**mapped)
    original = build_minimax_h3_sigma_schedule(
        variant=_FL2VA,
        steps=4,
        start_step=0,
        end_step=-1,
        turbo="h3.fl2va.lightx2v-turbo-4-v1.0-768p",
        recipe_id="disabled",
    )
    assert reloaded == original


@pytest.mark.parametrize(("recipe_id", "task", "steps", "shift"), _RECIPES)
def test_node_custom_lane_emits_recipe_values_with_a_distinct_identity(
    recipe_id: str, task: str, steps: int, shift: float
) -> None:
    variant = _FL2VA if task == "fl2va" else _REF2VA
    recipe = build_minimax_h3_sigma_schedule(
        variant=variant, steps=steps, start_step=0, end_step=-1, turbo=recipe_id
    )
    custom = build_minimax_h3_sigma_schedule(
        variant=variant,
        steps=steps,
        start_step=0,
        end_step=-1,
        turbo="custom",
        custom_video_shift=shift,
    )
    assert custom.sigmas == recipe.sigmas
    assert custom.recipe_id is None and custom.declaration is not None
    info = _info(custom)
    assert info["mode"] == "turbo_custom_user_declared"
    assert info["lane"] == "user_declared_direct_ratio_endpoint_inclusive"
    declared = cast(dict[str, object], info["declared_schedule"])
    assert declared["evidence_level"] == "modified"
    assert declared["provenance"] == "user_declared"
    assert declared["lora_identity"] == "unverified"
    assert declared["host_shift_verified"] is False
    assert declared["required_host_patch"] == {
        "host_default_matches": shift == 12.0,
        "node": "MiniMaxH3SigmaShift",
        "shift_audio": 3.0,
        "shift_video": shift,
    }
    fingerprints = cast(dict[str, str], info["fingerprints"])
    recipe_fingerprints = cast(dict[str, str], _info(recipe)["fingerprints"])
    assert fingerprints["complete"] != recipe_fingerprints["complete"]


def test_node_preset_lanes_record_publisher_sources() -> None:
    for variant in (_FL2VA, _REF2VA):
        result = build_minimax_h3_sigma_schedule(
            variant=variant, steps=6, start_step=0, end_step=-1, turbo=_PIKA
        )
        info = _info(result)
        assert info["mode"] == "turbo_preset_publisher_declared"
        declared = cast(dict[str, object], info["declared_schedule"])
        assert declared["id"] == _PIKA and declared["grid"] == "explicit_knots"
        assert declared["evidence_level"] == "community_recommended"
        assert declared["publisher_sampler_note"] == "lcm"
        assert len(cast(list[object], declared["sources"])) == 2
    ref2v = build_minimax_h3_sigma_schedule(
        variant=_REF2VA, steps=8, start_step=2, end_step=6, turbo=_REF2V_8
    )
    assert len(ref2v.sigmas) == 5
    assert _info(ref2v)["slicing"] == {
        "available_steps": 8,
        "end_step": 6,
        "output_steps": 4,
        "start_step": 2,
    }


def test_node_selector_conflicts_and_inert_custom_inputs_fail_closed() -> None:
    with pytest.raises(ScheduleContractError, match="selectors conflict"):
        build_minimax_h3_sigma_schedule(
            variant=_FL2VA,
            steps=4,
            start_step=0,
            end_step=-1,
            turbo="custom",
            recipe_id="h3.fl2va.lightx2v-turbo-4-v1.0-768p",
        )
    with pytest.raises(ScheduleContractError, match="selectors conflict"):
        build_minimax_h3_sigma_schedule(
            variant=_FL2VA,
            steps=6,
            start_step=0,
            end_step=-1,
            turbo=_PIKA,
            recipe_id="h3.fl2va.lightx2v-turbo-4-v1.0-768p",
        )
    for turbo in ("disabled", "h3.fl2va.lightx2v-turbo-4-v1.0-768p", _PIKA):
        for extra in ({"custom_video_shift": 6.0}, {"custom_sigma_knots": "1, 0.5, 0"}):
            with pytest.raises(MiniMaxH3CustomError) as exc:
                build_minimax_h3_sigma_schedule(
                    variant=_FL2VA,
                    steps=6 if turbo == _PIKA else 4,
                    start_step=0,
                    end_step=-1,
                    turbo=turbo,
                    **extra,
                )
            assert _reason(exc) == "CUSTOM_INPUT_WITHOUT_CUSTOM_MODE"
    with pytest.raises(ScheduleContractError):
        build_minimax_h3_sigma_schedule(
            variant=_FL2VA, steps=4, start_step=0, end_step=-1, recipe_id="custom"
        )


def test_defaulted_custom_inputs_keep_base_and_recipe_results_identical() -> None:
    for turbo in (None, "disabled", "h3.fl2va.lightx2v-turbo-4-v1.0-768p"):
        plain = build_minimax_h3_sigma_schedule(
            variant=_FL2VA, steps=4, start_step=0, end_step=-1, turbo=turbo
        )
        defaulted = build_minimax_h3_sigma_schedule(
            variant=_FL2VA,
            steps=4,
            start_step=0,
            end_step=-1,
            turbo=turbo,
            custom_video_shift=12,
            custom_sigma_knots="",
        )
        assert plain == defaulted


# --- native scheduler path ----------------------------------------------------------------------


class _H3Config:
    unet_config: ClassVar[dict[str, str]] = {"image_model": "minimax_h3"}


class _ModelSamplingAV:
    pass


class _Tensor:
    dtype = "torch.float32"

    def __init__(self, values: tuple[float, ...]) -> None:
        self._values = values

    def detach(self) -> _Tensor:
        return self

    def cpu(self) -> _Tensor:
        return self

    def tolist(self) -> list[float]:
        return list(self._values)


class _Model:
    def __init__(self, *, video: float, audio: float = 3.0) -> None:
        sampling = _ModelSamplingAV()
        sampling.shift = video  # type: ignore[attr-defined]
        sampling.audio_shift = audio  # type: ignore[attr-defined]
        self._sampling = sampling
        self.model = SimpleNamespace(model_config=_H3Config())
        self.model_options = {
            "transformer_options": {
                "minimax_h3_sigma_shift_video": video,
                "minimax_h3_sigma_shift_audio": audio,
            }
        }

    def get_model_object(self, name: str) -> object:
        assert name == "model_sampling"
        return self._sampling


def _install_host(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, str, int]]:
    calls: list[tuple[object, str, int]] = []

    def calculate_sigmas(model_sampling: object, scheduler: str, steps: int) -> _Tensor:
        calls.append((model_sampling, scheduler, steps))
        return _Tensor(tuple((steps - index) / steps for index in range(steps + 1)))

    modules = {
        "comfyui_version": SimpleNamespace(__version__="0.47.0"),
        "comfy.samplers": SimpleNamespace(
            SCHEDULER_NAMES=list(MINIMAX_H3_NATIVE_SCHEDULERS),
            SCHEDULER_HANDLERS={name: object() for name in MINIMAX_H3_NATIVE_SCHEDULERS},
            calculate_sigmas=calculate_sigmas,
        ),
        "comfy.model_sampling": SimpleNamespace(ModelSamplingAV=_ModelSamplingAV),
        "comfy.supported_models": SimpleNamespace(MiniMaxH3=_H3Config),
        "torch": SimpleNamespace(
            float32="torch.float32",
            tensor=lambda values, *, dtype: _Tensor(tuple(float(value) for value in values)),
        ),
    }

    def import_module(name: str) -> object:
        try:
            return modules[name]
        except KeyError as exc:  # pragma: no cover - catches an unexpected production import
            raise AssertionError(f"unexpected host import: {name}") from exc

    monkeypatch.setattr(importlib, "import_module", import_module)
    return calls


@pytest.mark.parametrize("scheduler", MINIMAX_H3_NATIVE_SCHEDULERS)
def test_native_custom_uniform_requires_a_model_shifted_to_the_declared_value(
    monkeypatch: pytest.MonkeyPatch, scheduler: str
) -> None:
    calls = _install_host(monkeypatch)
    contract = minimax_h3_scheduler_contract_fingerprint()
    model = _Model(video=6.0)
    _tensor, info_json = MiniMaxH3SigmaScheduler().build(
        variant=_FL2VA,
        steps=8,
        start_step=0,
        end_step=-1,
        turbo="custom",
        scheduler=scheduler,
        model=model,
        custom_video_shift=6.0,
    )
    assert calls == [(model._sampling, scheduler, 8)]
    info = json.loads(info_json)
    assert info["mode"] == "experimental_comfyui_native_scheduler"
    assert info["declared_schedule"]["host_shift_verified"] is True
    assert info["scheduler"]["declared_lane"] == "custom"
    assert info["scheduler"]["shift"] == {"already_applied": True, "audio": 3.0, "video": 6.0}
    assert minimax_h3_scheduler_contract_fingerprint() == contract

    with pytest.raises(MiniMaxH3SchedulerContractError) as exc:
        MiniMaxH3SigmaScheduler().build(
            variant=_FL2VA,
            steps=8,
            start_step=0,
            end_step=-1,
            turbo="custom",
            scheduler=scheduler,
            model=_Model(video=12.0),
            custom_video_shift=6.0,
        )
    assert exc.value.reason_code.value == "SHIFT_MISMATCH"


def test_native_ref2v_preset_accepts_the_host_default_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_host(monkeypatch)
    _tensor, info_json = MiniMaxH3SigmaScheduler().build(
        variant=_REF2VA,
        steps=8,
        start_step=0,
        end_step=-1,
        turbo=_REF2V_8,
        scheduler="simple",
        model=_Model(video=12.0),
    )
    info = json.loads(info_json)
    assert info["scheduler"]["declared_lane"] == _REF2V_8
    assert info["declared_schedule"]["host_shift_verified"] is True


@pytest.mark.parametrize(
    ("turbo", "extra"),
    [(_PIKA, {}), ("custom", {"custom_sigma_knots": _PIKA_KNOTS_TEXT})],
)
def test_native_scheduler_rejects_explicit_knots_before_delegation(
    monkeypatch: pytest.MonkeyPatch, turbo: str, extra: dict[str, object]
) -> None:
    calls = _install_host(monkeypatch)
    with pytest.raises(MiniMaxH3CustomError) as exc:
        MiniMaxH3SigmaScheduler().build(
            variant=_FL2VA,
            steps=6,
            start_step=0,
            end_step=-1,
            turbo=turbo,
            scheduler="simple",
            model=_Model(video=12.0),
            **extra,
        )
    assert _reason(exc) == "CUSTOM_KNOTS_NATIVE_FORBIDDEN"
    assert calls == []


def test_native_base_projection_and_fingerprint_keep_their_accepted_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_host(monkeypatch)
    result = adapter.build_minimax_h3_native_schedule(
        model=_Model(video=12.0),
        scheduler="simple",
        variant=_FL2VA,
        steps=4,
        start_step=0,
        end_step=-1,
        recipe_id=None,
    )
    assert "declared_lane" not in result.projection()
    assert result.validation.declared_lane is None


def test_h3_endpoint_custom_and_preset_still_forbid_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_host(monkeypatch)
    with pytest.raises(MiniMaxH3SchedulerContractError) as exc:
        MiniMaxH3SigmaScheduler().build(
            variant=_FL2VA,
            steps=8,
            start_step=0,
            end_step=-1,
            turbo="custom",
            model=_Model(video=6.0),
            custom_video_shift=6.0,
        )
    assert exc.value.reason_code.value == "MODEL_FORBIDDEN"
