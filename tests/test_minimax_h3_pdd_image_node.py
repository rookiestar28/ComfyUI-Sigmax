from __future__ import annotations

import json
import struct
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from comfyui_sigmax import NODE_CLASS_MAPPINGS
from comfyui_sigmax.core import ScheduleContractError

_NODE_ID = "Sigmax.MiniMaxH3PDDImageSigmaScheduler"
_OFFICIAL = "minimax_h3_image.official_pdd6"
_SIMPLE = "minimax_h3_image.comfyui_simple_pdd6"
_P_IMAGE = "p_image_oss.official_grid8"
_H3_GRID = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
_SIMPLE_GRID = (
    1.0,
    0.9676535725593567,
    0.8877084255218506,
    0.75,
    0.5336428284645081,
    0.23261038959026337,
    0.0,
)
_P_IMAGE_GRID = (1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0)
_FLOAT32 = object()
_STRIDED = object()


class _Tensor:
    dtype = _FLOAT32
    layout = _STRIDED

    def __init__(self, values: tuple[float, ...]) -> None:
        self.values = struct.unpack(f">{len(values)}f", _bytes(values))
        self.shape = (len(values),)

    def detach(self) -> _Tensor:
        return self

    def cpu(self) -> _Tensor:
        return self

    def tolist(self) -> list[float]:
        return list(self.values)


class _H3Config:
    def __init__(self) -> None:
        self.unet_config: dict[str, object] = {"image_model": "minimax_h3"}


class _ImageConfig(_H3Config):
    def __init__(self) -> None:
        self.unet_config = {
            "image_model": "minimax_h3_image",
            "pdd_steps": 6,
            "pdd_sigmas": list(_H3_GRID),
        }


class _ImageSampling:
    def __init__(self) -> None:
        self._buffers = {"grid": _Tensor(tuple(reversed(_H3_GRID)))}


class _AVSampling:
    def __init__(self) -> None:
        self.shift = 1.0
        self.audio_shift = 1.0


def _bytes(values: tuple[float, ...]) -> bytes:
    return struct.pack(f">{len(values)}f", *values)


def _image() -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(
            model_config=_ImageConfig(), _modules={"model_sampling": _ImageSampling()}
        ),
        object_patches={},
        object_patches_backup={},
        model_options={},
    )


def _p_image() -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(model_config=_H3Config(), _modules={"model_sampling": _AVSampling()}),
        object_patches={"model_sampling": _AVSampling()},
        object_patches_backup={},
        model_options={
            "transformer_options": {
                "minimax_h3_sigma_shift_video": 1.0,
                "minimax_h3_sigma_shift_audio": 1.0,
            }
        },
    )


def _node() -> Any:
    assert _NODE_ID in NODE_CLASS_MAPPINGS, "required PDD image scheduler is not registered"
    return NODE_CLASS_MAPPINGS[_NODE_ID]()


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    calls: list[tuple[object, str, int]] = []
    controls = SimpleNamespace(version="0.47.0", result=_Tensor(_SIMPLE_GRID), calls=calls)

    def calculate(sampling: object, scheduler: str, steps: int) -> _Tensor:
        calls.append((sampling, scheduler, steps))
        assert isinstance(controls.result, _Tensor)
        return controls.result

    def tensor(values: tuple[float, ...], **_options: object) -> _Tensor:
        return _Tensor(tuple(values))

    version = SimpleNamespace(__version__=controls.version)
    controls.version_module = version
    modules = {
        "comfyui_version": version,
        "comfy.samplers": SimpleNamespace(calculate_sigmas=calculate),
        "comfy.ldm.minimax.sampling": SimpleNamespace(MiniMaxH3ImageModelSampling=_ImageSampling),
        "comfy.model_sampling": SimpleNamespace(ModelSamplingAV=_AVSampling),
        "comfy.supported_models": SimpleNamespace(MiniMaxH3Image=_ImageConfig, MiniMaxH3=_H3Config),
        "torch": SimpleNamespace(Tensor=_Tensor, float32=_FLOAT32, strided=_STRIDED, tensor=tensor),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return controls


def test_registration_exposes_three_fixed_recipes_and_required_model() -> None:
    node = _node()
    inputs = node.INPUT_TYPES()
    assert list(inputs) == ["required"]
    assert list(inputs["required"]) == ["recipe", "model"]
    selector = inputs["required"]["recipe"]
    assert selector[0] == (_OFFICIAL, _SIMPLE, _P_IMAGE)
    assert selector[1]["default"] == _OFFICIAL
    assert inputs["required"]["model"] == ("MODEL",)
    assert node.RETURN_TYPES == ("SIGMAS", "STRING")
    assert node.RETURN_NAMES == ("sigmas", "schedule_info")


def test_all_recipes_return_exact_grids_and_distinct_stable_fingerprints(
    host: SimpleNamespace,
) -> None:
    node = _node()
    image = _image()
    fingerprints = set()
    for recipe, model, expected in (
        (_OFFICIAL, image, _H3_GRID),
        (_SIMPLE, image, _SIMPLE_GRID),
        (_P_IMAGE, _p_image(), _P_IMAGE_GRID),
    ):
        output, raw_info = node.build(recipe, model)
        assert _bytes(output.values) == _bytes(expected)
        assert node.build(recipe, model)[1] == raw_info
        info = json.loads(raw_info)
        assert info["recipe"] == recipe
        assert info["profile"]["id"] == recipe
        assert info["counts"] == {"steps": len(expected) - 1, "points": len(expected)}
        fingerprints.add(info["fingerprints"]["output"])
        if recipe == _P_IMAGE:
            assert info["ownership"]["lora_identity"] == "user_asserted"
        if recipe == _SIMPLE:
            assert info["host_version"] == "0.47.0"
    assert len(fingerprints) == 3
    assert host.calls == [(image.model._modules["model_sampling"], "simple", 6)] * 2


@pytest.mark.parametrize("patch_table", ["object_patches", "object_patches_backup"])
def test_image_rejects_sampling_override_before_delegation(
    host: SimpleNamespace, patch_table: str
) -> None:
    node = _node()
    image = _image()
    getattr(image, patch_table)["model_sampling"] = _AVSampling()
    with pytest.raises(ScheduleContractError, match="ownership_conflict"):
        node.build(_SIMPLE, image)
    assert host.calls == []


@pytest.mark.parametrize("invalid", ["count", "metadata", "buffer", "buffer_type"])
def test_image_rejects_changed_checkpoint_or_effective_grid(
    host: SimpleNamespace, invalid: str
) -> None:
    node = _node()
    image = _image()
    config = image.model.model_config.unet_config
    buffers = image.model._modules["model_sampling"]._buffers
    if invalid == "count":
        config["pdd_steps"] = True
    elif invalid == "metadata":
        config["pdd_sigmas"] = list(_SIMPLE_GRID)
    elif invalid == "buffer":
        buffers["grid"] = _Tensor(tuple(reversed(_SIMPLE_GRID)))
    else:
        buffers["grid"] = object()
    with pytest.raises(ScheduleContractError, match="pdd_grid_mismatch"):
        node.build(_OFFICIAL, image)
    assert host.calls == []


def test_image_rejects_marker_even_when_unit(host: SimpleNamespace) -> None:
    node = _node()
    image = _image()
    image.model_options["transformer_options"] = {"minimax_h3_sigma_shift_audio": 1.0}
    with pytest.raises(ScheduleContractError, match="ownership_conflict"):
        node.build(_OFFICIAL, image)
    assert host.calls == []


@pytest.mark.parametrize("invalid", ["missing_marker", "non_unit_marker", "non_unit_sampling"])
def test_p_image_rejects_unproven_unit_shift(host: SimpleNamespace, invalid: str) -> None:
    node = _node()
    model = _p_image()
    markers = model.model_options["transformer_options"]
    if invalid == "missing_marker":
        del markers["minimax_h3_sigma_shift_audio"]
    elif invalid == "non_unit_marker":
        markers["minimax_h3_sigma_shift_video"] = True
    else:
        model.object_patches["model_sampling"].audio_shift = 3.0
    with pytest.raises(ScheduleContractError, match="shift_mismatch"):
        node.build(_P_IMAGE, model)
    assert host.calls == []


def test_missing_wrong_family_and_descriptor_trap_are_rejected(host: SimpleNamespace) -> None:
    node = _node()

    class Trap:
        @property
        def model(self) -> object:
            pytest.fail("MODEL probe ran an untrusted property")

    for model, reason in (
        (None, "model_required"),
        (_p_image(), "wrong_family"),
        (Trap(), "wrong_family"),
    ):
        with pytest.raises(ScheduleContractError, match=reason):
            node.build(_SIMPLE, model)
    with pytest.raises(ScheduleContractError, match="invalid_recipe"):
        node.build([], _image())
    assert host.calls == []


def test_delegate_stops_on_unknown_host_or_changed_native_vector(host: SimpleNamespace) -> None:
    node = _node()
    model = _image()
    host.version_module.__version__ = "0.47.1"
    with pytest.raises(ScheduleContractError, match="unsupported_host"):
        node.build(_SIMPLE, model)
    assert host.calls == []
    host.version_module.__version__ = "0.47.0"
    host.result = _Tensor(_H3_GRID)
    with pytest.raises(ScheduleContractError, match="delegate_mismatch"):
        node.build(_SIMPLE, model)
    assert len(host.calls) == 1
