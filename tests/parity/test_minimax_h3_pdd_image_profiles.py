from __future__ import annotations

import struct
from typing import Any, cast

import pytest
from comfyui_sigmax.core import EvidenceLevel, SigmaDomain, SliceSpec
from comfyui_sigmax.core.fingerprints import FloatPrecision, numerical_fingerprint
from comfyui_sigmax.profiles import minimax_h3_pdd_image as pdd
from comfyui_sigmax.profiles.minimax_h3 import MiniMaxH3Variant, build_minimax_h3_schedule
from comfyui_sigmax.profiles.registry import builtin_profile_registry

_H3 = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
_P_IMAGE = (1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0)
_HOST_FLOAT32 = (
    1.0,
    0.9676535725593567,
    0.8877084255218506,
    0.75,
    0.5336428284645081,
    0.23261038959026337,
    0.0,
)
_HOST_FLOAT64 = (
    1.0,
    0.9676535992622375,
    0.8877084566354753,
    0.75,
    0.5336428163051605,
    0.23261040449142456,
    0.0,
)
_OFFICIAL_ID = "minimax_h3_image.official_pdd6"
_HOST_ID = "minimax_h3_image.comfyui_simple_pdd6"
_P_IMAGE_ID = "p_image_oss.official_grid8"


def _single(value: float) -> float:
    return float(struct.unpack(">f", struct.pack(">f", value))[0])


@pytest.mark.parity
@pytest.mark.parametrize(
    ("profile_id", "precision", "expected", "evidence"),
    [
        (_OFFICIAL_ID, "float64", _H3, EvidenceLevel.OFFICIAL),
        (
            _OFFICIAL_ID,
            "float32",
            tuple(_single(1 - _single(1 - v)) for v in _H3),
            EvidenceLevel.OFFICIAL,
        ),
        (_HOST_ID, "float64", _HOST_FLOAT64, EvidenceLevel.FRAMEWORK_REFERENCE),
        (_HOST_ID, "float32", _HOST_FLOAT32, EvidenceLevel.FRAMEWORK_REFERENCE),
        (_P_IMAGE_ID, "float64", _P_IMAGE, EvidenceLevel.OFFICIAL),
        (_P_IMAGE_ID, "float32", tuple(map(_single, _P_IMAGE)), EvidenceLevel.OFFICIAL),
    ],
)
def test_fixed_grid_parity(
    profile_id: str, precision: FloatPrecision, expected: tuple[float, ...], evidence: EvidenceLevel
) -> None:
    profile = pdd.PDDImageProfileId(profile_id)
    result = pdd.build_pdd_image_schedule(
        profile=profile, steps=len(expected) - 1, precision=precision
    )
    assert result.sigmas == expected
    assert result.final_domain is SigmaDomain.UNIT_FLOW
    assert result.request.provenance.evidence is evidence
    assert result.request.provenance.profile_id == profile_id
    assert tuple(item.name for item in result.request.transforms) == ("terminal.append_zero",)
    assert result.effective_inputs.steps == len(expected) - 1
    expected_id = numerical_fingerprint(expected, domain=SigmaDomain.UNIT_FLOW, precision=precision)
    assert (
        numerical_fingerprint(result.sigmas, domain=result.final_domain, precision=precision)
        == expected_id
    )
    assert (
        pdd.build_pdd_image_schedule(profile=profile, steps=len(expected) - 1, precision=precision)
        == result
    )


def test_registry_adds_three_versioned_full_grid_profiles_with_distinct_host_lane() -> None:
    expected = {_OFFICIAL_ID, _HOST_ID, _P_IMAGE_ID}
    profiles = {
        entry.schema.profile_id: entry.schema
        for entry in builtin_profile_registry().entries
        if entry.schema.profile_id in expected
    }
    assert set(profiles) == expected
    for schema in profiles.values():
        assert schema.profile_version == "1"
        assert tuple(item.identifier for item in schema.transforms) == ("terminal.append_zero",)
        assert schema.terminal.value == 0.0
        assert not schema.slicing.supports_step_range
        assert not schema.slicing.supports_denoise_tail
        assert not schema.profile_capabilities.supports_partial_denoise
        assert schema.recipes[0].steps.minimum == schema.recipes[0].steps.maximum
        assert schema.recipes[0].guidance.host_value == 1.0
    assert profiles[_P_IMAGE_ID].reference_sampler_capabilities.sampler_id == "comfyui.er_sde"
    official = pdd.build_pdd_image_schedule(profile=pdd.PDDImageProfileId(_OFFICIAL_ID), steps=6)
    host = pdd.build_pdd_image_schedule(profile=pdd.PDDImageProfileId(_HOST_ID), steps=6)
    assert numerical_fingerprint(
        official.sigmas, domain=SigmaDomain.UNIT_FLOW, precision="float32"
    ) != numerical_fingerprint(host.sigmas, domain=SigmaDomain.UNIT_FLOW, precision="float32")


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"steps": 5}, "steps"),
        ({"steps": True}, "steps"),
        ({"profile": _OFFICIAL_ID}, "profile"),
        ({"precision": "half"}, "precision"),
        ({"precision": []}, "precision"),
        ({"slicing": SliceSpec(start_step=1)}, "slice"),
        ({"slicing": SliceSpec(end_step=6)}, "slice"),
        ({"slicing": SliceSpec(denoise=0.5)}, "slice"),
        ({"slicing": None}, "slice"),
        ({"shift": 1.0}, "shift"),
        ({"already_shifted": True}, "shift"),
        ({"already_shifted": 0}, "shift"),
    ],
)
def test_build_rejects_outside_fixed_grid_contract(updates: dict[str, object], reason: str) -> None:
    args = {"profile": pdd.PDDImageProfileId(_OFFICIAL_ID), "steps": 6} | updates
    with pytest.raises(pdd.PDDImageContractError) as error:
        pdd.build_pdd_image_schedule(**cast(Any, args))
    assert error.value.reason is pdd.PDDImageReason(reason)


@pytest.mark.parametrize(
    ("grid", "reason"),
    [
        (_H3[:-1], "grid_length"),
        (None, "grid_values"),
        ("invalid", "grid_values"),
        ((_H3[0], 10**900, *_H3[2:]), "grid_values"),
        ((_H3[0], float("nan"), *_H3[2:]), "grid_values"),
        ((_H3[0], float("inf"), *_H3[2:]), "grid_values"),
        ((_H3[0], True, *_H3[2:]), "grid_values"),
        ((1 - 1e-9, *_H3[1:]), "grid_endpoints"),
        ((*_H3[:-1], -1e-9), "grid_endpoints"),
        ((_H3[0], _H3[2], *_H3[2:]), "grid_order"),
        ((_H3[0], _H3[3], *_H3[2:]), "grid_order"),
        ((_H3[0], _H3[1] + 2e-7, *_H3[2:]), "grid_mismatch"),
        (_HOST_FLOAT32, "grid_mismatch"),
    ],
)
def test_checkpoint_grid_rejects_invalid_evidence(grid: object, reason: str) -> None:
    with pytest.raises(pdd.PDDImageContractError) as error:
        pdd.validate_pdd_grid(grid, pdd.PDDImageProfileId(_HOST_ID))
    assert error.value.reason is pdd.PDDImageReason(reason)


def test_checkpoint_grid_rejects_object_hooks_without_calling_them() -> None:
    class CustomList(list[float]):
        def __len__(self) -> int:
            raise AssertionError("metadata length hook must stay inactive")

    class CustomFloat(float):
        def __float__(self) -> float:
            raise AssertionError("metadata conversion hook must stay inactive")

    profile = pdd.PDDImageProfileId(_OFFICIAL_ID)
    for grid in (CustomList(_H3), (_H3[0], CustomFloat(_H3[1]), *_H3[2:])):
        with pytest.raises(pdd.PDDImageContractError) as error:
            pdd.validate_pdd_grid(grid, profile)
        assert error.value.reason is pdd.PDDImageReason.GRID_VALUES


def test_checkpoint_grid_uses_publisher_values_for_both_h3_lanes() -> None:
    for profile_id, expected in ((_HOST_ID, _H3), (_OFFICIAL_ID, _H3), (_P_IMAGE_ID, _P_IMAGE)):
        candidate = list(expected)
        candidate[1] += 5e-8
        assert pdd.validate_pdd_grid(candidate, pdd.PDDImageProfileId(profile_id)) == tuple(
            candidate
        )


@pytest.mark.parity
@pytest.mark.parametrize("variant", list(MiniMaxH3Variant))
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_h3_video_endpoint_grid_is_dyadic_subset_but_keeps_nondivisor_boundary(
    variant: MiniMaxH3Variant, precision: FloatPrecision
) -> None:
    # Independent ComfyUI 0.47.0 pdd_grid calculation. Binary dyadic indices keep
    # the numerator and denominator exact up to the final division at both precisions.
    grid = tuple(12 * (k / 32) / (1 + 11 * (k / 32)) for k in range(32, -1, -1))
    if precision == "float32":
        grid = tuple(map(_single, grid))
    for steps in (1, 2, 4, 8, 16, 32):
        result = build_minimax_h3_schedule(
            variant=variant, grid_points=steps + 1, precision=precision
        )
        assert result.sigmas == grid[:: 32 // steps]

    # A non-divisor is not an equivalent set of head boundaries. Selection and
    # weighted blending across PDD intervals remain the checkpoint's operation.
    nondivisor = build_minimax_h3_schedule(variant=variant, grid_points=7, precision=precision)
    assert nondivisor.sigmas[0] == grid[0]
    assert nondivisor.sigmas[-1] == grid[-1]
    assert any(sigma not in grid for sigma in nondivisor.sigmas[1:-1])
