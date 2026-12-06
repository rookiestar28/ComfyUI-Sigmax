"""Safety and evidence contracts for the real ComfyUI H1/H2 harness."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import struct
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from comfyui_sigmax.adapters.registration import builtin_node_registry
from comfyui_sigmax.core import ScheduleContractError, SigmaDomain
from comfyui_sigmax.nodes.aura_flow_sigma_scheduler import build_aura_flow_sigma_schedule
from comfyui_sigmax.nodes.hunyuan_image21_sigma_scheduler import (
    build_hunyuan_image21_sigma_schedule,
)
from comfyui_sigmax.nodes.inspectors import build_schedule_inspection
from comfyui_sigmax.nodes.krea2_sigma_scheduler import (
    build_krea2_sigma_schedule,
    sigma_output_fingerprint,
)
from comfyui_sigmax.nodes.lumina2_sigma_scheduler import build_lumina2_sigma_schedule
from comfyui_sigmax.nodes.minimax_h3_sigma_scheduler import (
    MINIMAX_H3_TURBO_SELECTOR_CHOICES,
    build_minimax_h3_sigma_schedule,
)
from comfyui_sigmax.nodes.raw_workflow_output import build_raw_workflow_output
from comfyui_sigmax.nodes.sd3_sigma_scheduler import build_sd3_sigma_schedule
from comfyui_sigmax.nodes.turbo_workflow_output import build_turbo_workflow_output
from comfyui_sigmax.profiles.minimax_h3 import MINIMAX_H3_COMFYUI_REVISION
from comfyui_sigmax.profiles.minimax_h3_scheduler_contract import (
    MINIMAX_H3_NATIVE_SCHEDULERS,
    MINIMAX_H3_SCHEDULER_CHOICES,
)

ROOT = Path(__file__).resolve().parents[1]
HARNESS_PATH = ROOT / "scripts" / "run_comfyui_e2e.py"
H3_TEST_PACK = ROOT / "tests" / "fixtures" / "comfyui_h3_nodes" / "__init__.py"
NATIVE_EULER_FIXTURE = ROOT / "tests" / "parity" / "fixtures" / "krea2_native_euler_parity_v1.json"


def _harness() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sigmax_comfyui_e2e", HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("ComfyUI E2E harness is not importable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bundle_json() -> str:
    schedule = build_krea2_sigma_schedule(
        variant="Turbo",
        steps=8,
        width=1024,
        height=1024,
        strict_official=True,
        start_step=0,
        end_step=-1,
    )
    inspection = build_schedule_inspection(
        sigmas=schedule.sigmas,
        schedule_info=schedule.schedule_info_json,
    )
    return build_turbo_workflow_output(
        sigmas=schedule.sigmas,
        schedule_info=schedule.schedule_info_json,
        schedule_report=inspection.report_json,
    ).bundle_json


def _raw_bundle_json(
    *,
    steps: int,
    width: int,
    height: int,
    strict_official: bool,
) -> str:
    schedule = build_krea2_sigma_schedule(
        variant="RAW",
        steps=steps,
        width=width,
        height=height,
        strict_official=strict_official,
        start_step=0,
        end_step=-1,
    )
    inspection = build_schedule_inspection(
        sigmas=schedule.sigmas,
        schedule_info=schedule.schedule_info_json,
    )
    return build_raw_workflow_output(
        sigmas=schedule.sigmas,
        schedule_info=schedule.schedule_info_json,
        schedule_report=inspection.report_json,
    ).bundle_json


def _native_euler_case() -> dict[str, Any]:
    report = cast(
        dict[str, Any],
        json.loads(NATIVE_EULER_FIXTURE.read_text(encoding="utf-8")),
    )
    return cast(dict[str, Any], report["case"])


def test_harness_defaults_to_pinned_known_good_validation() -> None:
    harness = _harness()
    arguments = harness._parser().parse_args([])

    assert arguments.conditioning_only is False
    assert arguments.host_version == "0.29.0"
    assert arguments.validation_lane == "known_good"


def test_harness_latest_host_mode_requires_explicit_version_and_lane() -> None:
    harness = _harness()
    arguments = harness._parser().parse_args(
        [
            "--host-version",
            "0.29.2",
            "--validation-lane",
            "latest_host",
        ]
    )

    assert arguments.host_version == "0.29.2"
    assert arguments.validation_lane == "latest_host"


def test_harness_exposes_a_separate_m4_12_conditioning_lane() -> None:
    harness = _harness()
    arguments = harness._parser().parse_args(["--conditioning-only"])

    assert arguments.conditioning_only is True


def test_harness_exposes_a_separate_minimax_h3_host_contract_lane() -> None:
    harness = _harness()
    arguments = harness._parser().parse_args(["--minimax-h3-only"])

    assert arguments.minimax_h3_only is True
    assert arguments.minimax_h3_host_version == "0.30.0"
    assert arguments.minimax_h3_expected_revision == MINIMAX_H3_COMFYUI_REVISION


def test_minimax_h3_latest_alias_is_explicit_and_separate() -> None:
    harness = _harness()
    arguments = harness._parser().parse_args(
        [
            "--minimax-h3-only",
            "--validation-lane",
            "latest",
            "--minimax-h3-host-version",
            "0.32.0",
            "--minimax-h3-expected-revision",
            "b323a345bbbfb2f3a95b5b73b68eb7919a26515e",  # pragma: allowlist secret
        ]
    )

    assert harness._minimax_h3_validation_lane(arguments.validation_lane) is (
        harness.WorkflowValidationLane.LATEST_HOST
    )


def test_minimax_h3_host_identity_guard_keeps_pinned_and_latest_lanes_fail_closed() -> None:
    harness = _harness()
    latest = harness.WorkflowValidationLane.LATEST_HOST
    known_good = harness.WorkflowValidationLane.KNOWN_GOOD
    current_revision = "b323a345bbbfb2f3a95b5b73b68eb7919a26515e"  # pragma: allowlist secret

    harness._validate_minimax_h3_host_identity(
        lane=latest,
        host_version="0.32.0",
        expected_revision=current_revision,
        actual_revision=current_revision,
    )
    harness._validate_minimax_h3_host_identity(
        lane=known_good,
        host_version="0.30.0",
        expected_revision=MINIMAX_H3_COMFYUI_REVISION,
        actual_revision=MINIMAX_H3_COMFYUI_REVISION,
    )
    with pytest.raises(ScheduleContractError, match="semantic"):
        harness._validate_minimax_h3_host_identity(
            lane=latest,
            host_version="0.32",
            expected_revision=current_revision,
            actual_revision=current_revision,
        )
    with pytest.raises(ScheduleContractError, match="revision"):
        harness._validate_minimax_h3_host_identity(
            lane=latest,
            host_version="0.32.0",
            expected_revision=current_revision,
            actual_revision="0" * 40,
        )
    with pytest.raises(ScheduleContractError, match=r"0\.31\.0"):
        harness._validate_minimax_h3_host_identity(
            lane=latest,
            host_version="0.30.0",
            expected_revision=current_revision,
            actual_revision=current_revision,
        )


def test_minimax_h3_live_host_version_is_verified_without_retaining_system_stats() -> None:
    harness = _harness()

    assert (
        harness._verify_minimax_h3_live_host_version(
            {"system": {"comfyui_version": "0.32.0", "argv": ["private"]}},
            expected_version="0.32.0",
        )
        == "0.32.0"
    )
    with pytest.raises(ScheduleContractError, match="version"):
        harness._verify_minimax_h3_live_host_version(
            {"system": {"comfyui_version": "0.31.0"}},
            expected_version="0.32.0",
        )


def test_harness_stages_frontend_extension_with_custom_node(tmp_path: Path) -> None:
    staged = _harness()._stage_extension(tmp_path / "run")

    for name in (
        "krea2_strict_official_extension.js",
        "krea2_strict_official_policy.js",
    ):
        assert (staged / "web" / name).read_bytes() == (ROOT / "web" / name).read_bytes()


def test_api_prompt_executes_scheduler_inspector_and_output_chain() -> None:
    prompt = _harness().build_turbo_api_prompt()

    assert prompt == {
        "1": {
            "class_type": "Sigmax.Krea2SigmaScheduler",
            "inputs": {
                "variant": "Turbo",
                "steps": 8,
                "width": 1024,
                "height": 1024,
                "strict_official": True,
                "start_step": 0,
                "end_step": -1,
            },
        },
        "2": {
            "class_type": "Sigmax.ScheduleInspector",
            "inputs": {
                "sigmas": ["1", 0],
                "schedule_info": ["1", 1],
            },
        },
        "3": {
            "class_type": "Sigmax.TurboWorkflowOutput",
            "inputs": {
                "sigmas": ["1", 0],
                "schedule_info": ["1", 1],
                "schedule_report": ["2", 0],
            },
        },
    }


def test_schedule_algebra_h2_prompt_executes_every_operation_and_probe() -> None:
    prompt = _harness().build_schedule_algebra_h2_api_prompt()

    assert [prompt[str(index)]["class_type"] for index in range(1, 8)] == [
        "Sigmax.Krea2SigmaScheduler",
        "Sigmax.ScheduleSlice",
        "Sigmax.ScheduleSlice",
        "Sigmax.ScheduleConcatenate",
        "Sigmax.ScheduleResample",
        "Sigmax.ScheduleInspector",
        "SigmaxTest.ScheduleAlgebraProbe",
    ]
    assert prompt["4"]["inputs"]["sigmas_left"] == ["2", 0]
    assert prompt["4"]["inputs"]["sigmas_right"] == ["3", 0]
    assert prompt["7"]["inputs"]["schedule_report"] == ["6", 0]


def test_checkpoint_evidence_h2_fixture_and_prompt_are_bounded(
    tmp_path: Path,
) -> None:
    harness = _harness()
    run_path = tmp_path / "owned-run"
    (run_path / "base" / "models" / "checkpoints").mkdir(parents=True)

    staged = harness._stage_checkpoint_evidence_fixture(run_path)
    raw = staged.read_bytes()
    header_size = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_size])

    assert staged.name == "sigmax-m6-08-fixture.safetensors"
    assert len(raw) == 8 + header_size + 8
    assert header["__metadata__"] == {"is_distilled": "true"}
    assert len(header) == 5
    assert harness.build_checkpoint_evidence_h2_api_prompt() == {
        "1": {
            "class_type": "Sigmax.CheckpointEvidenceInspector",
            "inputs": {"checkpoint": "checkpoints::sigmax-m6-08-fixture.safetensors"},
        },
        "2": {
            "class_type": "SigmaxTest.CheckpointEvidenceProbe",
            "inputs": {"checkpoint_evidence": ["1", 0]},
        },
    }


def test_checkpoint_evidence_h2_history_requires_path_free_suggestion_only_report() -> None:
    harness = _harness()
    report = {
        "model_identity": {
            "confidence": "corroborating",
            "confirmed_variant": None,
            "decisive_source": None,
            "family": "krea2",
            "reason_codes": [
                "header.is_distilled.turbo",
                "tensor.krea2_family",
                "non_authoritative_variant_suggestion",
            ],
            "resolution_status": "suggested",
            "suggested_variant": "turbo",
        },
        "reason_codes": [
            "header.is_distilled.turbo",
            "tensor.krea2_family",
            "non_authoritative_variant_suggestion",
        ],
        "schema": "sigmax.checkpoint-evidence-inspection/1",
        "source": {
            "display_name": "checkpoints::sigmax-m6-08-fixture.safetensors",
            "file_bytes": 512,
            "format": "safetensors",
            "header_bytes": 496,
            "payload_bytes_read": 0,
        },
        "status": "inspected",
        "structure": {
            "data_bytes": 8,
            "dtype_counts": {"F16": 4},
            "rank_counts": {"1": 4},
            "structure_fingerprint": "sha256:" + "a" * 64,
            "tensor_count": 4,
        },
    }
    encoded = json.dumps(report, sort_keys=True, separators=(",", ":"))
    prompt = harness.build_checkpoint_evidence_h2_api_prompt()
    history = {
        "prompt-checkpoint": {
            "prompt": [0, "prompt-checkpoint", prompt, {}, ["2"], {}],
            "outputs": {"2": {"sigmax_checkpoint_evidence": [encoded]}},
            "status": {"completed": True, "status_str": "success"},
        }
    }

    summary = harness.verify_checkpoint_evidence_h2_history(
        history,
        prompt_id="prompt-checkpoint",
    )

    assert summary == {
        "confidence": "corroborating",
        "confirmed_variant": None,
        "payload_bytes_read": 0,
        "reason_codes": report["reason_codes"],
        "status": "succeeded",
        "suggested_variant": "turbo",
        "tensor_count": 4,
    }

    tampered = cast(dict[str, Any], copy.deepcopy(history))
    decoded = json.loads(
        tampered["prompt-checkpoint"]["outputs"]["2"]["sigmax_checkpoint_evidence"][0]
    )
    decoded["model_identity"]["confirmed_variant"] = "turbo"
    tampered["prompt-checkpoint"]["outputs"]["2"]["sigmax_checkpoint_evidence"] = [
        json.dumps(decoded, sort_keys=True, separators=(",", ":"))
    ]
    with pytest.raises(ScheduleContractError):
        harness.verify_checkpoint_evidence_h2_history(
            tampered,
            prompt_id="prompt-checkpoint",
        )


@pytest.mark.parametrize(("variant", "steps"), (("Base", 50), ("Turbo", 8)))
def test_z_image_h2_prompt_and_history_are_variant_bound(variant: str, steps: int) -> None:
    harness = _harness()
    prompt = harness.build_z_image_h2_api_prompt(variant)
    assert prompt["1"] == {
        "class_type": "Sigmax.ZImageSigmaScheduler",
        "inputs": {
            "end_step": -1,
            "start_step": 0,
            "steps": steps,
            "strict_official": True,
            "variant": variant,
        },
    }
    info = {
        "fingerprints": {"complete": "sha256:" + "a" * 64, "output": "sha256:" + "b" * 64},
        "profile": {
            "evidence": "official",
            "id": f"z_image.{variant.casefold()}.official",
            "recipe": f"z_image.{variant.casefold()}.official",
            "variant": variant.casefold(),
            "version": "1",
        },
        "schema": "sigmax.z-image-sigma-node/1",
        "shift": {
            "dynamic": False,
            "kind": "fixed_direct_ratio",
            "ratio": 6.0 if variant == "Base" else 3.0,
        },
        "slicing": {
            "available_steps": steps,
            "end_step": steps,
            "output_steps": steps,
            "start_step": 0,
        },
        "strict_official": True,
        "warnings": [],
    }
    sigmas = [1.0 - index / steps for index in range(steps)] + [0.0]
    trace = json.dumps(
        {"schedule_info": info, "sigmas": sigmas}, sort_keys=True, separators=(",", ":")
    )
    history = {
        "prompt-z": {
            "outputs": {"2": {"sigmax_z_image_schedule": [trace]}},
            "status": {"completed": True, "status_str": "success"},
        }
    }
    summary = harness.verify_z_image_h2_history(history, prompt_id="prompt-z", variant=variant)
    assert summary["profile_id"] == f"z_image.{variant.casefold()}.official"
    assert summary["ratio"] == (6.0 if variant == "Base" else 3.0)
    assert summary["requested_transitions"] == steps
    assert summary["status"] == "succeeded"


@pytest.mark.parametrize(
    ("mode", "steps"),
    (("Publisher Reference (1.0)", 50), ("Comfy/Diffusers Fixed (3.0)", 28)),
)
def test_sd3_h2_prompt_and_history_are_source_mode_bound(mode: str, steps: int) -> None:
    harness = _harness()
    prompt = harness.build_sd3_h2_api_prompt(mode)
    assert prompt["1"] == {
        "class_type": "Sigmax.SD3SigmaScheduler",
        "inputs": {
            "already_shifted": False,
            "end_step": -1,
            "mode": mode,
            "start_step": 0,
            "steps": steps,
            "strict_source": True,
        },
    }
    result = build_sd3_sigma_schedule(
        mode=mode,
        steps=steps,
        strict_source=True,
        start_step=0,
        end_step=-1,
    )
    trace = json.dumps(
        {
            "schedule_info": json.loads(result.schedule_info_json),
            "sigmas": list(result.sigmas),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    history = {
        "prompt-sd3": {
            "outputs": {"2": {"sigmax_sd3_schedule": [trace]}},
            "status": {"completed": True, "status_str": "success"},
        }
    }
    summary = harness.verify_sd3_h2_history(
        history,
        prompt_id="prompt-sd3",
        mode=mode,
    )
    assert summary == {
        "mode": mode,
        "numerical_fingerprint": json.loads(result.schedule_info_json)["fingerprints"]["complete"],
        "profile_id": (
            "sd3.publisher-reference.official"
            if mode == "Publisher Reference (1.0)"
            else "sd3.comfy-diffusers-fixed.framework-reference"
        ),
        "ratio": 1.0 if mode == "Publisher Reference (1.0)" else 3.0,
        "requested_transitions": steps,
        "status": "succeeded",
    }


@pytest.mark.parametrize(
    ("variant", "mu_source", "mu"),
    (
        ("LoRA Experimental (RAW mu)", "raw", 0.90625),
        ("LoRA Experimental (Turbo mu)", "turbo", 1.15),
    ),
)
def test_krea2_lora_experimental_h2_prompt_and_history_prove_mu_control(
    variant: str,
    mu_source: str,
    mu: float,
) -> None:
    harness = _harness()
    prompt = harness.build_krea2_lora_experimental_h2_api_prompt(variant)
    assert prompt["1"] == {
        "class_type": "Sigmax.Krea2SigmaScheduler",
        "inputs": {
            "end_step": -1,
            "height": 1024,
            "start_step": 0,
            "steps": 12,
            "strict_official": True,
            "variant": variant,
            "width": 1024,
        },
    }
    schedule = build_krea2_sigma_schedule(
        variant=variant,
        steps=12,
        width=1024,
        height=1024,
        strict_official=True,
        start_step=0,
        end_step=-1,
    )
    sigmas = [struct.unpack(">f", struct.pack(">f", value))[0] for value in schedule.sigmas]
    info = json.loads(schedule.schedule_info_json)
    info["fingerprints"]["output"] = sigma_output_fingerprint(
        tuple(sigmas), domain=SigmaDomain.UNIT_FLOW
    )
    trace = json.dumps(
        {"schedule_info": info, "sigmas": sigmas}, sort_keys=True, separators=(",", ":")
    )
    history = {
        "prompt-experimental": {
            "outputs": {"2": {"sigmax_krea2_lora_experimental": [trace]}},
            "status": {"completed": True, "status_str": "success"},
        }
    }

    summary = harness.verify_krea2_lora_experimental_h2_history(
        history,
        prompt_id="prompt-experimental",
        variant=variant,
    )

    assert summary["mu_source"] == mu_source
    assert summary["mu"] == mu
    assert summary["requested_transitions"] == 12
    assert summary["status"] == "succeeded"


def test_auraflow_h2_prompt_and_history_are_source_bound() -> None:
    harness = _harness()
    prompt = harness.build_aura_flow_h2_api_prompt()
    assert prompt["1"] == {
        "class_type": "Sigmax.AuraFlowSigmaScheduler",
        "inputs": {
            "already_shifted": False,
            "end_step": -1,
            "mode": "Official Fixed (1.73)",
            "start_step": 0,
            "steps": 50,
            "strict_source": True,
        },
    }
    result = build_aura_flow_sigma_schedule(
        mode="Official Fixed (1.73)",
        steps=50,
        strict_source=True,
        start_step=0,
        end_step=-1,
    )
    trace = json.dumps(
        {"schedule_info": json.loads(result.schedule_info_json), "sigmas": list(result.sigmas)},
        sort_keys=True,
        separators=(",", ":"),
    )
    history = {
        "prompt-aura": {
            "outputs": {"2": {"sigmax_auraflow_schedule": [trace]}},
            "status": {"completed": True, "status_str": "success"},
        }
    }
    summary = harness.verify_aura_flow_h2_history(history, prompt_id="prompt-aura")
    assert summary["profile_id"] == "auraflow.v0-2.official"
    assert summary["ratio"] == 1.73
    assert summary["requested_transitions"] == 50
    assert summary["status"] == "succeeded"


def test_lumina2_h2_prompt_and_history_are_source_bound() -> None:
    harness = _harness()
    prompt = harness.build_lumina2_h2_api_prompt()
    assert prompt["1"] == {
        "class_type": "Sigmax.Lumina2SigmaScheduler",
        "inputs": {
            "already_shifted": False,
            "end_step": -1,
            "mode": "Official Fixed (6.0)",
            "start_step": 0,
            "steps": 50,
            "strict_source": True,
        },
    }
    result = build_lumina2_sigma_schedule(
        mode="Official Fixed (6.0)",
        steps=50,
        strict_source=True,
        start_step=0,
        end_step=-1,
    )
    trace = json.dumps(
        {"schedule_info": json.loads(result.schedule_info_json), "sigmas": list(result.sigmas)},
        sort_keys=True,
        separators=(",", ":"),
    )
    history = {
        "prompt-lumina2": {
            "outputs": {"2": {"sigmax_lumina2_schedule": [trace]}},
            "status": {"completed": True, "status_str": "success"},
        }
    }
    summary = harness.verify_lumina2_h2_history(history, prompt_id="prompt-lumina2")
    assert summary["profile_id"] == "lumina2.v2.official"
    assert summary["ratio"] == 6.0
    assert summary["requested_transitions"] == 50
    assert summary["status"] == "succeeded"


@pytest.mark.parametrize(
    ("variant", "steps", "profile_id", "ratio"),
    [
        ("Base (5.0)", 50, "hunyuan-image-2-1.base.official", 5.0),
        ("Distilled (4.0)", 8, "hunyuan-image-2-1.distilled.official", 4.0),
    ],
)
def test_hunyuan_image21_h2_prompt_and_history_are_variant_bound(
    variant: str, steps: int, profile_id: str, ratio: float
) -> None:
    harness = _harness()
    prompt = harness.build_hunyuan_image21_h2_api_prompt(variant)
    assert prompt["1"] == {
        "class_type": "Sigmax.HunyuanImage21SigmaScheduler",
        "inputs": {
            "already_shifted": False,
            "end_step": -1,
            "start_step": 0,
            "steps": steps,
            "strict_source": True,
            "variant": variant,
        },
    }
    result = build_hunyuan_image21_sigma_schedule(
        variant=variant, steps=steps, strict_source=True, start_step=0, end_step=-1
    )
    trace = json.dumps(
        {"schedule_info": json.loads(result.schedule_info_json), "sigmas": list(result.sigmas)},
        sort_keys=True,
        separators=(",", ":"),
    )
    history = {
        "prompt-hunyuan": {
            "outputs": {"2": {"sigmax_hunyuan_image21_schedule": [trace]}},
            "status": {"completed": True, "status_str": "success"},
        }
    }
    summary = harness.verify_hunyuan_image21_h2_history(
        history, prompt_id="prompt-hunyuan", variant=variant
    )
    assert summary["profile_id"] == profile_id
    assert summary["ratio"] == ratio
    assert summary["requested_transitions"] == steps
    assert summary["status"] == "succeeded"


@pytest.mark.parametrize("variant", ["RAW", "Turbo"])
def test_krea2_conditioning_h2_prompt_and_history_prove_long_metadata_path(
    variant: str,
) -> None:
    harness = _harness()
    prompt = harness.build_krea2_conditioning_h2_api_prompt(variant)
    assert prompt == {
        "1": {
            "class_type": "SigmaxTest.Krea2ConditioningSource",
            "inputs": {"sequence_length": 97, "variant": variant},
        },
        "2": {
            "class_type": "Sigmax.Krea2ConditioningRebalance",
            "inputs": {
                "conditioning": ["1", 0],
                "profile": "Subtle Experimental",
                "strength": 0.5,
                "variant": variant,
            },
        },
        "3": {
            "class_type": "SigmaxTest.Krea2ConditioningProbe",
            "inputs": {
                "conditioning": ["2", 0],
                "modifier_info": ["2", 1],
                "variant": variant,
            },
        },
    }
    trace = {
        "metadata_keys": [
            "area",
            "attention_mask",
            "pooled_output",
            "reference_latents",
            "source_marker",
        ],
        "report_fingerprint": "sha256:" + "a" * 64,
        "rms": 1.25,
        "shape": [1, 97, 30720],
        "variant": variant,
    }
    history = {
        "prompt-conditioning": {
            "outputs": {
                "3": {
                    "sigmax_krea2_conditioning": [
                        json.dumps(trace, separators=(",", ":"), sort_keys=True)
                    ]
                }
            },
            "status": {"completed": True, "status_str": "success"},
        }
    }
    summary = harness.verify_krea2_conditioning_h2_history(
        history,
        prompt_id="prompt-conditioning",
        variant=variant,
    )
    assert summary == {
        "metadata_keys": trace["metadata_keys"],
        "report_fingerprint": trace["report_fingerprint"],
        "rms": 1.25,
        "shape": [1, 97, 30720],
        "status": "succeeded",
        "variant": variant,
    }


def test_flux1_schnell_h2_prompt_and_history_pin_unshifted_four_step_recipe() -> None:
    harness = _harness()
    prompt = harness.build_flux1_schnell_h2_api_prompt()
    assert prompt["1"] == {
        "class_type": "Sigmax.Flux1SchnellSigmaScheduler",
        "inputs": {
            "end_step": -1,
            "start_step": 0,
            "steps": 4,
            "strict_official": True,
        },
    }
    info = {
        "fingerprints": {"complete": "sha256:" + "a" * 64, "output": "sha256:" + "b" * 64},
        "guidance": {"host_cfg": 1.0, "model_guidance": 0.0},
        "profile": {
            "evidence": "official",
            "id": "flux1.schnell.official",
            "recipe": "flux1.schnell.official",
            "variant": "schnell",
            "version": "1",
        },
        "schema": "sigmax.flux1-schnell-sigma-node/1",
        "shift": {"dynamic": False, "kind": "none"},
        "slicing": {
            "available_steps": 4,
            "end_step": 4,
            "output_steps": 4,
            "start_step": 0,
        },
        "strict_official": True,
        "warnings": [],
    }
    trace = json.dumps(
        {"schedule_info": info, "sigmas": [1.0, 0.75, 0.5, 0.25, 0.0]},
        sort_keys=True,
        separators=(",", ":"),
    )
    history = {
        "prompt-flux": {
            "outputs": {"2": {"sigmax_flux1_schnell_schedule": [trace]}},
            "status": {"completed": True, "status_str": "success"},
        }
    }
    summary = harness.verify_flux1_schnell_h2_history(history, prompt_id="prompt-flux")
    assert summary == {
        "numerical_fingerprint": "sha256:" + "a" * 64,
        "profile_id": "flux1.schnell.official",
        "requested_transitions": 4,
        "status": "succeeded",
    }


def _schedule_algebra_history() -> dict[str, Any]:
    source = build_krea2_sigma_schedule(
        variant="Turbo",
        steps=8,
        width=1024,
        height=1024,
        strict_official=True,
        start_step=0,
        end_step=-1,
    )
    values = [
        struct.unpack(">f", struct.pack(">f", source.sigmas[index]))[0] for index in range(0, 9, 2)
    ]
    fingerprint = sigma_output_fingerprint(tuple(values), domain=SigmaDomain.UNIT_FLOW)
    trace = {
        "schedule_info": {
            "evidence": "modified",
            "fingerprints": {"complete": fingerprint, "output": fingerprint},
            "operation": "resample",
            "parameters": {
                "input_steps": 8,
                "method": "index_linear_v1",
                "output_steps": 4,
            },
            "schema": "sigmax.schedule-resample-node/1",
        },
        "schedule_report": {
            "fingerprints": {
                "computed_output": fingerprint,
                "verified": True,
            },
            "source_schema": "sigmax.schedule-resample-node/1",
        },
        "sigmas": values,
    }
    return {
        "prompt-algebra": {
            "outputs": {
                "7": {
                    "sigmax_schedule_algebra": [
                        json.dumps(trace, separators=(",", ":"), sort_keys=True)
                    ]
                }
            },
            "status": {"completed": True, "status_str": "success"},
        }
    }


def test_schedule_algebra_h2_history_requires_exact_host_values_and_verified_identity() -> None:
    harness = _harness()
    history = _schedule_algebra_history()

    summary = harness.verify_schedule_algebra_h2_history(
        history,
        prompt_id="prompt-algebra",
    )

    assert summary["status"] == "succeeded"
    assert summary["evidence"] == "modified"
    assert summary["operations"] == ["slice", "concatenate", "resample", "inspect"]

    tampered = copy.deepcopy(history)
    encoded = tampered["prompt-algebra"]["outputs"]["7"]["sigmax_schedule_algebra"][0]
    trace = json.loads(encoded)
    trace["sigmas"][1] -= 0.01
    tampered["prompt-algebra"]["outputs"]["7"]["sigmax_schedule_algebra"][0] = json.dumps(trace)
    with pytest.raises(ScheduleContractError, match="sigma values drifted"):
        harness.verify_schedule_algebra_h2_history(tampered, prompt_id="prompt-algebra")


def test_schedule_algebra_h2_noop_resample_is_a_terminal_runtime_rejection() -> None:
    harness = _harness()
    prompt = harness.build_schedule_algebra_h2_noop_rejection_prompt()
    assert prompt["5"]["inputs"]["output_steps"] == 8
    history = {
        "prompt-algebra-noop": {
            "outputs": {},
            "prompt": [0, "prompt-algebra-noop", prompt, {}, ["7"], {}],
            "status": {
                "completed": False,
                "messages": [
                    [
                        "execution_error",
                        {
                            "current_outputs": [],
                            "exception_message": "resampling must change the transition count\n",
                            "exception_type": (
                                "comfyui_sigmax.core.schedule_contracts.ScheduleContractError"
                            ),
                            "executed": ["1", "2", "3", "4"],
                            "node_id": "5",
                            "node_type": "Sigmax.ScheduleResample",
                            "prompt_id": "prompt-algebra-noop",
                        },
                    ]
                ],
                "status_str": "error",
            },
        }
    }

    summary = harness.verify_schedule_algebra_h2_noop_rejection(
        history,
        prompt_id="prompt-algebra-noop",
    )

    assert summary == {
        "boundary": "runtime_execution",
        "case_id": "algebra-noop-resample",
        "exception_type": "comfyui_sigmax.core.schedule_contracts.ScheduleContractError",
        "partial_output": False,
        "prompt_created": True,
        "reason_code": "input.algebra_noop",
        "status": "error",
    }


def test_h3_prompt_connects_one_schedule_to_native_probe_and_artifact_output() -> None:
    prompt = _harness().build_native_euler_h3_api_prompt()

    assert prompt == {
        "1": {
            "class_type": "Sigmax.Krea2SigmaScheduler",
            "inputs": {
                "variant": "Turbo",
                "steps": 8,
                "width": 1024,
                "height": 1024,
                "strict_official": True,
                "start_step": 0,
                "end_step": -1,
            },
        },
        "2": {
            "class_type": "Sigmax.ScheduleInspector",
            "inputs": {
                "sigmas": ["1", 0],
                "schedule_info": ["1", 1],
            },
        },
        "3": {
            "class_type": "Sigmax.TurboWorkflowOutput",
            "inputs": {
                "sigmas": ["1", 0],
                "schedule_info": ["1", 1],
                "schedule_report": ["2", 0],
            },
        },
        "4": {
            "class_type": "SigmaxTest.NativeEulerProbe",
            "inputs": {
                "sigmas": ["1", 0],
                "schedule_info": ["1", 1],
            },
        },
    }


@pytest.mark.parametrize("variant", ["H3 Base FL2VA", "H3 Base Ref2VA"])
def test_minimax_h3_h2_prompt_connects_explicit_scheduler_to_probe(variant: str) -> None:
    prompt = _harness().build_minimax_h3_h2_api_prompt(variant)

    assert prompt == {
        "1": {
            "class_type": "Sigmax.MiniMaxH3SigmaScheduler",
            "inputs": {
                "end_step": -1,
                "steps": 20,
                "start_step": 0,
                "variant": variant,
            },
        },
        "5": {
            "class_type": "SigmaxTest.MiniMaxH3ScheduleProbe",
            "inputs": {
                "schedule_info": ["1", 1],
                "sigmas": ["1", 0],
            },
        },
    }


def _minimax_h3_h2_history(*, variant: str = "H3 Base FL2VA") -> dict[str, Any]:
    schedule = build_minimax_h3_sigma_schedule(
        variant=variant,
        steps=20,
        start_step=0,
        end_step=-1,
    )
    trace = {
        "schedule_info": json.loads(schedule.schedule_info_json),
        "sigmas": list(schedule.sigmas),
    }
    prompt = _harness().build_minimax_h3_h2_api_prompt(variant)
    return {
        "prompt-minimax-h3": {
            "prompt": [0, "prompt-minimax-h3", prompt, {}, ["5"]],
            "outputs": {
                "5": {
                    "sigmax_minimax_h3_h2": [
                        json.dumps(
                            trace,
                            allow_nan=False,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            sort_keys=True,
                        )
                    ]
                }
            },
            "status": {
                "completed": True,
                "status_str": "success",
                "messages": [],
            },
        }
    }


@pytest.mark.parametrize("variant", ["H3 Base FL2VA", "H3 Base Ref2VA"])
def test_minimax_h3_h2_history_verifier_requires_explicit_variant(variant: str) -> None:
    summary = _harness().verify_minimax_h3_h2_history(
        _minimax_h3_h2_history(variant=variant),
        prompt_id="prompt-minimax-h3",
        variant=variant,
    )

    assert summary == {
        "audio_ownership": "model_native",
        "effective_steps": 20,
        "effective_transitions": 20,
        "lane": "diffusers_endpoint_inclusive",
        "numerical_fingerprint": json.loads(
            build_minimax_h3_sigma_schedule(
                variant=variant,
                steps=20,
                start_step=0,
                end_step=-1,
            ).schedule_info_json
        )["fingerprints"]["complete"],
        "profile_id": "minimax-h3.base_fl2va"
        if variant == "H3 Base FL2VA"
        else "minimax-h3.base_ref2va",
        "requested_grid_points": 21,
        "requested_steps": 20,
        "requested_transitions": 20,
        "status": "succeeded",
        "variant": variant,
    }


def test_minimax_h3_h2_history_verifier_rejects_variant_mismatch() -> None:
    with pytest.raises(ScheduleContractError, match="variant"):
        _harness().verify_minimax_h3_h2_history(
            _minimax_h3_h2_history(variant="H3 Base FL2VA"),
            prompt_id="prompt-minimax-h3",
            variant="H3 Base Ref2VA",
        )


@pytest.mark.parametrize("variant", ["H3 Base FL2VA", "H3 Base Ref2VA"])
def test_minimax_h3_native_h2_prompt_connects_weight_free_model_and_probe(
    variant: str,
) -> None:
    assert _harness().build_minimax_h3_native_h2_api_prompt(variant) == {
        "1": {"class_type": "SigmaxTest.MiniMaxH3NativeModelSource", "inputs": {}},
        "2": {
            "class_type": "Sigmax.MiniMaxH3SigmaScheduler",
            "inputs": {
                "end_step": -1,
                "model": ["1", 0],
                "scheduler": "simple",
                "steps": 4,
                "start_step": 0,
                "variant": variant,
            },
        },
        "5": {
            "class_type": "SigmaxTest.MiniMaxH3NativeScheduleProbe",
            "inputs": {
                "model": ["1", 0],
                "schedule_info": ["2", 1],
                "scheduler": "simple",
                "sigmas": ["2", 0],
                "steps": 4,
            },
        },
    }


def _minimax_h3_native_h2_history(*, variant: str = "H3 Base FL2VA") -> dict[str, Any]:
    task = "fl2va" if variant == "H3 Base FL2VA" else "ref2va"
    sigmas = [0.8, 0.6, 0.4, 0.2, 0.0]
    trace = {
        "max_abs_error": 0.0,
        "reference_sigmas": sigmas,
        "schedule_info": {
            "lane": "m4_17_comfyui_native_scheduler",
            "scheduler": {
                "counts": {
                    "actual_sigmas": 5,
                    "actual_transitions": 4,
                    "raw_sigmas": 5,
                    "requested_steps": 4,
                },
                "fingerprints": {
                    "contract": "sha256:" + "a" * 64,
                    "output": "sha256:" + "b" * 64,
                },
                "host": {"observed_version": "0.32.0"},
                "model_task": task,
                "owner": "comfyui_native",
                "sampling_api": "model_sampling_av_v032",
                "scheduler": "simple",
                "terminal": {"included": True, "value": 0.0},
            },
        },
        "scheduler": "simple",
        "sigmas": sigmas,
        "steps": 4,
    }
    prompt = _harness().build_minimax_h3_native_h2_api_prompt(variant)
    return {
        "prompt-minimax-h3-native": {
            "prompt": [0, "prompt-minimax-h3-native", prompt, {}, ["5"]],
            "outputs": {
                "5": {
                    "sigmax_minimax_h3_native_h2": [
                        json.dumps(
                            trace,
                            allow_nan=False,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            sort_keys=True,
                        )
                    ]
                }
            },
            "status": {"completed": True, "status_str": "success", "messages": []},
        }
    }


@pytest.mark.parametrize("variant", ["H3 Base FL2VA", "H3 Base Ref2VA"])
def test_minimax_h3_native_h2_history_verifier_requires_exact_differential(
    variant: str,
) -> None:
    task = "fl2va" if variant == "H3 Base FL2VA" else "ref2va"
    assert _harness().verify_minimax_h3_native_h2_history(
        _minimax_h3_native_h2_history(variant=variant),
        prompt_id="prompt-minimax-h3-native",
        variant=variant,
    ) == {
        "actual_sigmas": 5,
        "actual_transitions": 4,
        "contract_fingerprint": "sha256:" + "a" * 64,
        "max_abs_error": 0.0,
        "model_task": task,
        "output_fingerprint": "sha256:" + "b" * 64,
        "sampling_api": "model_sampling_av_v032",
        "scheduler": "simple",
        "status": "succeeded",
        "variant": variant,
    }


def test_minimax_h3_native_h2_history_rejects_nonzero_difference() -> None:
    history = _minimax_h3_native_h2_history()
    output = history["prompt-minimax-h3-native"]["outputs"]["5"]
    trace = json.loads(output["sigmax_minimax_h3_native_h2"][0])
    trace["max_abs_error"] = 0.01
    output["sigmax_minimax_h3_native_h2"][0] = json.dumps(
        trace, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    with pytest.raises(ScheduleContractError, match="drifted"):
        _harness().verify_minimax_h3_native_h2_history(
            history,
            prompt_id="prompt-minimax-h3-native",
            variant="H3 Base FL2VA",
        )


def test_minimax_h3_live_schema_requires_exact_ten_scheduler_addition() -> None:
    choices = [
        "h3_endpoint",
        "simple",
        "sgm_uniform",
        "karras",
        "exponential",
        "ddim_uniform",
        "beta",
        "normal",
        "linear_quadratic",
        "kl_optimal",
    ]
    object_info = _h3_live_object_info(choices)
    assert _harness()._verify_minimax_h3_scheduler_live_schema(object_info) == {
        "custom_inputs": ["custom_video_shift", "custom_sigma_knots"],
        "model_type": "MODEL",
        "scheduler_choices": choices,
        "scheduler_default": "h3_endpoint",
        "turbo_choices": list(MINIMAX_H3_TURBO_SELECTOR_CHOICES),
    }


def _h3_live_object_info(choices: list[str]) -> dict[str, object]:
    return {
        "Sigmax.MiniMaxH3SigmaScheduler": {
            "input": {
                "optional": {
                    "turbo": [list(MINIMAX_H3_TURBO_SELECTOR_CHOICES), {"default": "disabled"}],
                    "recipe_id": [["disabled"], {"default": "disabled"}],
                    "scheduler": [
                        choices,
                        {"default": "h3_endpoint", "tooltip": "Experimental native choices"},
                    ],
                    "model": ["MODEL"],
                    "custom_video_shift": [
                        "FLOAT",
                        {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01},
                    ],
                    "custom_sigma_knots": ["STRING", {"default": "", "multiline": False}],
                }
            }
        }
    }


@pytest.mark.parametrize(
    "mutation",
    ["legacy_order", "turbo_without_custom", "shift_default", "knots_type"],
)
def test_minimax_h3_live_schema_rejects_m4_25_drift(mutation: str) -> None:
    choices = list(MINIMAX_H3_SCHEDULER_CHOICES)
    object_info = _h3_live_object_info(choices)
    node = cast(dict[str, Any], object_info["Sigmax.MiniMaxH3SigmaScheduler"])
    optional = node["input"]["optional"]
    if mutation == "legacy_order":
        node["input"]["optional"] = {
            key: optional[key] for key in ("turbo", "recipe_id", "scheduler", "model")
        }
    elif mutation == "turbo_without_custom":
        optional["turbo"][0] = list(MINIMAX_H3_TURBO_SELECTOR_CHOICES[:-1])
    elif mutation == "shift_default":
        optional["custom_video_shift"][1]["default"] = 6.0
    else:
        optional["custom_sigma_knots"][0] = "INT"
    with pytest.raises(ScheduleContractError, match="drifted"):
        _harness()._verify_minimax_h3_scheduler_live_schema(object_info)


def test_minimax_h3_custom_host_cases_are_exact_per_host() -> None:
    harness = _harness()
    pinned = harness.build_minimax_h3_custom_host_cases("0.30.0")
    current = harness.build_minimax_h3_custom_host_cases("0.47.0")
    assert [case.case_id for case in pinned] == [
        "custom-uniform-fl2va-8-s6",
        "preset-ref2v-8",
        "preset-pika-fl2va",
        "preset-pika-ref2va",
        "custom-knots-ref2va-4",
        "custom-slice-fl2va-8-s6",
        "reject-custom-input-without-custom",
    ]
    assert all(case.model_video_shift is None for case in pinned)
    assert current[: len(pinned)] == pinned
    native = [case for case in current if case.scheduler != "h3_endpoint" and not case.reason]
    assert len(native) == 2 * len(MINIMAX_H3_NATIVE_SCHEDULERS)
    assert {case.scheduler for case in native} == set(MINIMAX_H3_NATIVE_SCHEDULERS)
    assert [case.reason for case in current if case.reason] == [
        "CUSTOM_INPUT_WITHOUT_CUSTOM_MODE",
        "CUSTOM_KNOTS_NATIVE_FORBIDDEN",
        "SHIFT_MISMATCH",
    ]
    for case in current:
        prompt = harness.build_minimax_h3_custom_host_prompt(case)
        inputs = cast(dict[str, Any], prompt["2"])["inputs"]
        assert ("model" in inputs) is (case.model_video_shift is not None)
        assert ("1" in prompt) is (case.model_video_shift is not None)


def _declared_history(
    harness: ModuleType, case: Any, *, sigmas: list[float], info: str
) -> dict[str, object]:
    trace = json.dumps(
        {"dtype": "torch.float32", "schedule_info": info, "sigmas": sigmas},
        separators=(",", ":"),
        sort_keys=True,
    )
    return {
        "prompt-1": {
            "prompt": [0, "prompt-1", harness.build_minimax_h3_custom_host_prompt(case), {}, []],
            "status": {"completed": True, "status_str": "success", "messages": []},
            "outputs": {"5": {"sigmax_minimax_h3_declared_h2": [trace]}},
        }
    }


def test_minimax_h3_custom_endpoint_history_binds_exact_float32_and_metadata() -> None:
    harness = _harness()
    case = harness.build_minimax_h3_custom_host_cases("0.47.0")[4]
    expected = harness._expected_declared_result(case)
    values = list(harness._float32_values(expected.sigmas))
    info = harness.bind_minimax_h3_sigma_output_info(expected, output_sigmas=tuple(values))
    summary = harness.verify_minimax_h3_custom_host_history(
        _declared_history(harness, case, sigmas=values, info=info),
        prompt_id="prompt-1",
        case=case,
    )
    assert summary["status"] == "succeeded"
    assert summary["grid"] == "explicit_knots" and summary["mode"] == "turbo_custom_user_declared"
    drifted = [*values[:-2], values[-2] + 1e-6, values[-1]]
    with pytest.raises(ScheduleContractError, match="diverges"):
        harness.verify_minimax_h3_custom_host_history(
            _declared_history(harness, case, sigmas=drifted, info=info),
            prompt_id="prompt-1",
            case=case,
        )


def test_minimax_h3_custom_rejection_history_requires_exact_reason() -> None:
    harness = _harness()
    case = next(
        item
        for item in harness.build_minimax_h3_custom_host_cases("0.47.0")
        if item.reason == "SHIFT_MISMATCH"
    )

    def history(message: str) -> dict[str, object]:
        return {
            "prompt-1": {
                "prompt": [0, "prompt-1", harness.build_minimax_h3_custom_host_prompt(case)],
                "status": {
                    "completed": False,
                    "status_str": "error",
                    "messages": [
                        [
                            "execution_error",
                            {
                                "node_id": "2",
                                "node_type": "Sigmax.MiniMaxH3SigmaScheduler",
                                "exception_message": message,
                            },
                        ]
                    ],
                },
            }
        }

    summary = harness.verify_minimax_h3_custom_host_history(
        history("SHIFT_MISMATCH: expected 6"), prompt_id="prompt-1", case=case
    )
    # The host lane feeds this summary to the receipt validator; R1 failed on its format.
    harness.build_verified_host_repeat_transition(
        lane="H2_MINIMAX_H3_CUSTOM_TURBO_REJECTION_M4_25",
        first_summary=summary,
        repeat_summary=summary,
    )
    assert summary == {
        "case_id": "reject-native-shift-mismatch",
        "production_reason": "SHIFT_MISMATCH",
        "reason_code": "minimax_h3.shift_mismatch",
        "status": "rejected",
    }
    with pytest.raises(ScheduleContractError, match="wrong reason"):
        harness.verify_minimax_h3_custom_host_history(
            history("MODEL_REQUIRED: none"), prompt_id="prompt-1", case=case
        )


def test_minimax_h3_custom_cli_is_an_exclusive_lane() -> None:
    harness = _harness()
    args = harness._parser().parse_args(["--minimax-h3-custom-only"])
    assert args.minimax_h3_custom_only is True
    with pytest.raises(SystemExit):
        harness.main(
            [
                "--minimax-h3-custom-only",
                "--minimax-h3-pdd-image-only",
                "--comfyui-root",
                ".",
                "--host-python",
                "python",
            ]
        )


def test_h3_partial_schedule_prompt_targets_explicit_runtime_rejection() -> None:
    prompt = _harness().build_native_euler_h3_partial_rejection_prompt()

    assert prompt == {
        "1": {
            "class_type": "Sigmax.Krea2SigmaScheduler",
            "inputs": {
                "variant": "Turbo",
                "steps": 8,
                "width": 1024,
                "height": 1024,
                "strict_official": True,
                "start_step": 1,
                "end_step": -1,
            },
        },
        "4": {
            "class_type": "SigmaxTest.NativeEulerProbe",
            "inputs": {
                "sigmas": ["1", 0],
                "schedule_info": ["1", 1],
            },
        },
    }


def test_h3_test_pack_is_namespaced_staged_only_and_not_public(
    tmp_path: Path,
) -> None:
    harness = _harness()
    run_path = tmp_path / "owned-run"
    (run_path / "base" / "custom_nodes").mkdir(parents=True)

    staged = harness._stage_h3_test_pack(run_path)

    assert H3_TEST_PACK.is_file()
    assert staged == (run_path / "base" / "custom_nodes" / "ComfyUI-Sigmax-H3" / "__init__.py")
    assert staged.read_bytes() == H3_TEST_PACK.read_bytes()
    assert "SigmaxTest.NativeEulerProbe" not in builtin_node_registry().class_mappings()
    assert "SigmaxTest.MiniMaxH3ScheduleProbe" not in builtin_node_registry().class_mappings()
    assert "SigmaxTest.MiniMaxH3NativeModelSource" not in builtin_node_registry().class_mappings()
    assert "SigmaxTest.MiniMaxH3NativeScheduleProbe" not in builtin_node_registry().class_mappings()


def test_h3_test_pack_exports_minimax_h3_schedule_probe() -> None:
    fixture_ast = ast.parse(H3_TEST_PACK.read_text(encoding="utf-8"))
    mapping = next(
        node.value
        for node in fixture_ast.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "NODE_CLASS_MAPPINGS"
            for target in node.targets
        )
    )

    assert isinstance(mapping, ast.Dict)
    exported_ids = {
        key.value
        for key in mapping.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    assert "SigmaxTest.MiniMaxH3ScheduleProbe" in exported_ids
    assert "SigmaxTest.MiniMaxH3NativeModelSource" in exported_ids
    assert "SigmaxTest.MiniMaxH3NativeScheduleProbe" in exported_ids


def _native_euler_h3_history(*, case: dict[str, Any] | None = None) -> dict[str, Any]:
    complete = case or _native_euler_case()
    trace = {
        field: complete[field]
        for field in (
            "counts",
            "deterministic_rerun",
            "initial_state",
            "native_final",
            "native_steps",
            "rerun_final",
            "sigmas",
            "steps",
        )
    }
    return {
        "prompt-h3": {
            "prompt": [
                0,
                "prompt-h3",
                _harness().build_native_euler_h3_api_prompt(),
                {},
                ["3", "4"],
                {},
            ],
            "outputs": {
                "3": {"sigmax_execution_bundle": [_bundle_json()]},
                "4": {
                    "sigmax_native_euler_trace": [
                        json.dumps(
                            trace,
                            allow_nan=False,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            sort_keys=True,
                        )
                    ]
                },
            },
            "status": {
                "completed": True,
                "status_str": "success",
                "messages": [],
            },
        }
    }


def test_h3_history_builds_success_receipt_only_after_complete_native_trace() -> None:
    summary = _harness().verify_native_euler_h3_history(
        _native_euler_h3_history(),
        prompt_id="prompt-h3",
    )

    assert summary["status"] == "succeeded"
    assert summary["sampler_id"] == "comfy.euler"
    assert summary["counts"] == {
        "effective_model_evaluations": 8,
        "effective_transitions": 8,
        "requested_model_evaluations": 8,
        "requested_transitions": 8,
    }
    assert summary["native_step_count"] == 8
    assert summary["deterministic_rerun"] is True
    assert summary["final_state"] == _native_euler_case()["native_final"]
    assert summary["shift_count"] == 1
    assert summary["schedule_ownership"] == "external_sigmas"
    assert summary["noise_ownership"] == {
        "model": "none",
        "sampler": "none",
        "schedule": "none",
    }
    assert summary["unsupported_features"] == [
        "advanced_workflows",
        "partial_denoise_execution",
        "resume",
        "stochastic_euler",
    ]
    receipt = cast(dict[str, Any], summary["receipt"])
    assert receipt["execution"] == {"reason_code": None, "status": "succeeded"}
    assert receipt["counts"] == summary["counts"]
    assert receipt["artifact"]["numerical_fingerprint"] == (
        "sha256:24984ad4412a3c47103a52cfe3af16bb9df8789f98401d9fc281b3f6ca0892ac"
    )


def test_h3_partial_schedule_is_terminal_rejection_without_receipt() -> None:
    prompt = _harness().build_native_euler_h3_partial_rejection_prompt()
    history = {
        "prompt-h3-partial": {
            "prompt": [0, "prompt-h3-partial", prompt, {}, ["4"]],
            "outputs": {},
            "status": {
                "completed": False,
                "status_str": "error",
                "messages": [
                    [
                        "execution_start",
                        {"prompt_id": "prompt-h3-partial", "timestamp": 0},
                    ],
                    [
                        "execution_cached",
                        {
                            "nodes": [],
                            "prompt_id": "prompt-h3-partial",
                            "timestamp": 0,
                        },
                    ],
                    [
                        "execution_error",
                        {
                            "prompt_id": "prompt-h3-partial",
                            "node_id": "4",
                            "node_type": "SigmaxTest.NativeEulerProbe",
                            "executed": ["1"],
                            "exception_message": (
                                "H3 sigmas must be one float32 eight-transition schedule\n"
                            ),
                            "exception_type": "ValueError",
                            "traceback": ["bounded"],
                            "current_inputs": {},
                            "current_outputs": ["4"],
                            "timestamp": 1,
                        },
                    ],
                ],
            },
        }
    }

    expected = {
        "case_id": "partial_denoise_execution",
        "exception_type": "ValueError",
        "node_id": "4",
        "partial_output": False,
        "reason_code": "execution.partial_denoise_unsupported",
        "receipt_created": False,
        "status": "error",
    }
    assert (
        _harness().verify_native_euler_h3_partial_rejection(
            history,
            prompt_id="prompt-h3-partial",
        )
        == expected
    )

    cached_history = copy.deepcopy(history)
    cached_entry = cast(dict[str, Any], cached_history["prompt-h3-partial"])
    cached_status = cast(dict[str, Any], cached_entry["status"])
    cached_messages = cast(list[Any], cached_status["messages"])
    cast(dict[str, Any], cached_messages[1][1])["nodes"] = ["1"]
    cast(dict[str, Any], cached_messages[2][1])["executed"] = []
    assert (
        _harness().verify_native_euler_h3_partial_rejection(
            cached_history,
            prompt_id="prompt-h3-partial",
        )
        == expected
    )

    for cached_nodes, executed_nodes in (
        ([], []),
        (["1"], ["1"]),
        (["2"], []),
    ):
        invalid_history = copy.deepcopy(history)
        invalid_entry = cast(dict[str, Any], invalid_history["prompt-h3-partial"])
        invalid_status = cast(dict[str, Any], invalid_entry["status"])
        invalid_messages = cast(list[Any], invalid_status["messages"])
        cast(dict[str, Any], invalid_messages[1][1])["nodes"] = cached_nodes
        cast(dict[str, Any], invalid_messages[2][1])["executed"] = executed_nodes
        with pytest.raises(ScheduleContractError):
            _harness().verify_native_euler_h3_partial_rejection(
                invalid_history,
                prompt_id="prompt-h3-partial",
            )


def test_host_repeat_transition_retains_attempts_and_stable_rejection_reason() -> None:
    summary = {
        "case_id": "partial_denoise_execution",
        "partial_output": False,
        "reason_code": "execution.partial_denoise_unsupported",
        "receipt_created": False,
        "status": "error",
    }

    transition = _harness().build_verified_host_repeat_transition(
        lane="H3_EULER_M5_01",
        first_summary=summary,
        repeat_summary=copy.deepcopy(summary),
    )

    assert transition["accepted"] is True
    assert transition["transition"] == "pass_to_pass"
    assert transition["first"]["ordinal"] == 1
    assert transition["repeat"]["ordinal"] == 2
    assert transition["first"]["observed_status"] == "error"
    assert transition["first"]["reason_code"] == "execution.partial_denoise_unsupported"
    assert transition["first"]["result_fingerprint"] == (transition["repeat"]["result_fingerprint"])


def test_host_repeat_transition_types_finite_float_evidence() -> None:
    summary = {
        "mu": 1.15,
        "status": "not_executed",
    }

    transition = _harness().build_verified_host_repeat_transition(
        lane="H2_RAW_M3_06",
        first_summary=summary,
        repeat_summary=copy.deepcopy(summary),
    )

    assert transition["accepted"] is True
    assert transition["first"]["result_fingerprint"] == (transition["repeat"]["result_fingerprint"])

    summary["mu"] = float("nan")
    with pytest.raises(ScheduleContractError):
        _harness().build_verified_host_repeat_transition(
            lane="H2_RAW_M3_06",
            first_summary=summary,
            repeat_summary=copy.deepcopy(summary),
        )


@pytest.mark.parametrize(
    "mutation",
    ("changed_result", "missing_status", "missing_reason"),
)
def test_host_repeat_transition_fails_closed_on_drift_or_incomplete_summary(
    mutation: str,
) -> None:
    first = {
        "case_id": "partial_denoise_execution",
        "reason_code": "execution.partial_denoise_unsupported",
        "status": "error",
    }
    repeat = copy.deepcopy(first)
    if mutation == "changed_result":
        repeat["case_id"] = "changed"
    elif mutation == "missing_status":
        repeat.pop("status")
    else:
        repeat.pop("reason_code")

    with pytest.raises(ScheduleContractError):
        _harness().build_verified_host_repeat_transition(
            lane="H3_EULER_M5_01",
            first_summary=first,
            repeat_summary=repeat,
        )


def test_verified_host_lane_executes_two_explicit_nonretry_attempts() -> None:
    submissions: list[int] = []

    def submit(ordinal: int) -> tuple[str, dict[str, object]]:
        submissions.append(ordinal)
        return f"prompt-{ordinal}", {"ordinal": ordinal}

    def verify(history: object, prompt_id: str) -> dict[str, object]:
        assert history == {"ordinal": int(prompt_id[-1])}
        return {"fingerprint": "stable", "status": "succeeded"}

    first, transition = _harness().execute_verified_host_repeat(
        lane="H2_TURBO_M2_05",
        submit=submit,
        verify=verify,
    )

    assert submissions == [1, 2]
    assert first == {"fingerprint": "stable", "status": "succeeded"}
    assert transition["accepted"] is True
    assert transition["first"]["ordinal"] == 1
    assert transition["repeat"]["ordinal"] == 2


def test_verified_host_lane_does_not_retry_a_failed_first_attempt() -> None:
    submissions: list[int] = []

    def submit(ordinal: int) -> tuple[str, dict[str, object]]:
        submissions.append(ordinal)
        return f"prompt-{ordinal}", {}

    def verify(history: object, prompt_id: str) -> dict[str, object]:
        raise ScheduleContractError(f"first attempt failed: {prompt_id}")

    with pytest.raises(ScheduleContractError, match="first attempt"):
        _harness().execute_verified_host_repeat(
            lane="H3_EULER_M5_01",
            submit=submit,
            verify=verify,
        )
    assert submissions == [1]


@pytest.mark.parametrize(
    "mutation",
    (
        "incomplete",
        "stale_prompt",
        "missing_artifact",
        "missing_trace",
        "short_trace",
        "wrong_count",
        "wrong_output",
        "nondeterministic",
    ),
)
def test_h3_history_rejects_partial_stale_or_tampered_execution(
    mutation: str,
) -> None:
    history = _native_euler_h3_history(case=copy.deepcopy(_native_euler_case()))
    entry = cast(dict[str, Any], history["prompt-h3"])
    if mutation == "incomplete":
        cast(dict[str, Any], entry["status"])["completed"] = False
    elif mutation == "stale_prompt":
        cast(list[Any], entry["prompt"])[2] = {}
    elif mutation == "missing_artifact":
        cast(dict[str, Any], entry["outputs"]).pop("3")
    elif mutation == "missing_trace":
        cast(dict[str, Any], entry["outputs"]).pop("4")
    else:
        outputs = cast(dict[str, Any], entry["outputs"])
        trace_text = cast(
            list[str], cast(dict[str, Any], outputs["4"])["sigmax_native_euler_trace"]
        )[0]
        trace = cast(dict[str, Any], json.loads(trace_text))
        if mutation == "short_trace":
            cast(list[Any], trace["native_steps"]).pop()
        elif mutation == "wrong_count":
            cast(dict[str, Any], trace["counts"])["effective_transitions"] = 7
        elif mutation == "wrong_output":
            cast(list[Any], cast(list[Any], trace["native_steps"])[3]["output_state"])[0] = 99
        else:
            trace["deterministic_rerun"] = False
        cast(dict[str, Any], outputs["4"])["sigmax_native_euler_trace"] = [
            json.dumps(trace, separators=(",", ":"), sort_keys=True)
        ]

    with pytest.raises(ScheduleContractError):
        _harness().verify_native_euler_h3_history(
            history,
            prompt_id="prompt-h3",
        )


@pytest.mark.parametrize(
    ("case_id", "steps", "width", "height", "strict_official"),
    (
        ("krea2-raw-official-square-1024", 52, 1024, 1024, True),
        ("krea2-raw-official-landscape-1353x761", 52, 1353, 761, True),
        ("krea2-raw-diffusers-portrait-761x1353", 28, 761, 1353, False),
    ),
)
def test_raw_api_prompts_execute_each_published_graph(
    case_id: str,
    steps: int,
    width: int,
    height: int,
    strict_official: bool,
) -> None:
    prompt = _harness().build_raw_api_prompt(case_id)

    assert prompt["1"] == {
        "class_type": "Sigmax.Krea2SigmaScheduler",
        "inputs": {
            "variant": "RAW",
            "steps": steps,
            "width": width,
            "height": height,
            "strict_official": strict_official,
            "start_step": 0,
            "end_step": -1,
        },
    }
    assert prompt["2"] == {
        "class_type": "Sigmax.ScheduleInspector",
        "inputs": {
            "sigmas": ["1", 0],
            "schedule_info": ["1", 1],
        },
    }
    assert prompt["3"] == {
        "class_type": "Sigmax.RawWorkflowOutput",
        "inputs": {
            "sigmas": ["1", 0],
            "schedule_info": ["1", 1],
            "schedule_report": ["2", 0],
        },
    }


@pytest.mark.parametrize(
    (
        "case_id",
        "steps",
        "width",
        "height",
        "strict_official",
        "effective_width",
        "effective_height",
        "image_seq_len",
        "mu",
        "numerical_fingerprint",
    ),
    (
        (
            "krea2-raw-official-square-1024",
            52,
            1024,
            1024,
            True,
            1024,
            1024,
            4096,
            0.90625,
            "sha256:5ff69c30df41c7f37eae14502155b31f23724d32427180f69118cabcd6a3ac61",
        ),
        (
            "krea2-raw-official-landscape-1353x761",
            52,
            1353,
            761,
            True,
            1360,
            768,
            4080,
            0.9045572916666667,
            "sha256:01352f42660bd3b31bbaf7548a9891273899afd375adeb68c7f7c93fd2a4f0d4",
        ),
        (
            "krea2-raw-diffusers-portrait-761x1353",
            28,
            761,
            1353,
            False,
            768,
            1360,
            4080,
            0.9045572916666667,
            "sha256:52208c5fa3780c95cce399b1f842f3fea56503e76fdf5ef4abc3069cf3108f01",
        ),
    ),
)
def test_raw_history_verifier_requires_geometry_bundle_and_metadata_reload(
    case_id: str,
    steps: int,
    width: int,
    height: int,
    strict_official: bool,
    effective_width: int,
    effective_height: int,
    image_seq_len: int,
    mu: float,
    numerical_fingerprint: str,
) -> None:
    workflow = {"version": 0.4, "extra": {"case_id": case_id}}
    history = {
        "prompt-raw": {
            "prompt": [
                0,
                "prompt-raw",
                _harness().build_raw_api_prompt(case_id),
                {"extra_pnginfo": {"workflow": workflow}},
                ["3"],
                {},
            ],
            "outputs": {
                "3": {
                    "sigmax_execution_bundle": [
                        _raw_bundle_json(
                            steps=steps,
                            width=width,
                            height=height,
                            strict_official=strict_official,
                        )
                    ],
                }
            },
            "status": {
                "completed": True,
                "status_str": "success",
                "messages": [],
            },
        }
    }

    summary = _harness().verify_raw_history(
        history,
        prompt_id="prompt-raw",
        case_id=case_id,
        submitted_workflow=workflow,
    )

    assert summary["requested"] == {"width": width, "height": height}
    assert summary["effective"] == {
        "width": effective_width,
        "height": effective_height,
    }
    assert summary["image_seq_len"] == image_seq_len
    assert summary["mu"] == mu
    assert summary["requested_transitions"] == steps
    assert summary["numerical_fingerprint"] == numerical_fingerprint
    assert summary["metadata_reloaded"] is True
    assert summary["shift_count"] == 1
    assert summary["schedule_ownership"] == "external_sigmas"
    assert summary["status"] == "not_executed"


@pytest.mark.parametrize(
    "mutation",
    ("missing_prompt_tuple", "stale_workflow", "missing_output", "incomplete"),
)
def test_raw_history_verifier_rejects_incomplete_or_stale_evidence(mutation: str) -> None:
    harness = _harness()
    case_id = "krea2-raw-official-square-1024"
    workflow = {"version": 0.4, "extra": {"case_id": case_id}}
    entry: dict[str, Any] = {
        "prompt": [
            0,
            "prompt-raw",
            harness.build_raw_api_prompt(case_id),
            {"extra_pnginfo": {"workflow": workflow}},
            ["3"],
            {},
        ],
        "outputs": {
            "3": {
                "sigmax_execution_bundle": [
                    _raw_bundle_json(
                        steps=52,
                        width=1024,
                        height=1024,
                        strict_official=True,
                    )
                ]
            }
        },
        "status": {"completed": True, "status_str": "success", "messages": []},
    }
    if mutation == "missing_prompt_tuple":
        entry.pop("prompt")
    elif mutation == "stale_workflow":
        cast(dict[str, Any], cast(list[Any], entry["prompt"])[3])["extra_pnginfo"] = {
            "workflow": {"version": 0.4, "extra": {"case_id": "stale"}}
        }
    elif mutation == "missing_output":
        entry["outputs"] = {}
    else:
        cast(dict[str, Any], entry["status"])["completed"] = False

    with pytest.raises(ScheduleContractError):
        harness.verify_raw_history(
            {"prompt-raw": entry},
            prompt_id="prompt-raw",
            case_id=case_id,
            submitted_workflow=workflow,
        )


@pytest.mark.parametrize(
    ("case_id", "expected_message", "reason_code"),
    (
        (
            "raw-auto-variant",
            "variant must be a supported explicit Krea 2 variant",
            "input.variant_selection_required",
        ),
        (
            "raw-invalid-steps",
            "steps must be an integer between 1 and 10000",
            "input.steps_out_of_range",
        ),
    ),
)
def test_rejected_raw_prompts_require_terminal_error_without_partial_output(
    case_id: str,
    expected_message: str,
    reason_code: str,
) -> None:
    harness = _harness()
    prompt = harness.build_raw_api_prompt("krea2-raw-official-square-1024")
    scheduler = cast(dict[str, Any], prompt["1"])
    inputs = cast(dict[str, Any], scheduler["inputs"])
    inputs["variant" if case_id == "raw-auto-variant" else "steps"] = (
        "auto" if case_id == "raw-auto-variant" else 0
    )
    history = {
        "prompt-rejected": {
            "prompt": [0, "prompt-rejected", prompt, {}, ["3"]],
            "outputs": {},
            "status": {
                "completed": False,
                "status_str": "error",
                "messages": [
                    [
                        "execution_start",
                        {
                            "prompt_id": "prompt-rejected",
                            "timestamp": 0,
                        },
                    ],
                    [
                        "execution_cached",
                        {
                            "nodes": [],
                            "prompt_id": "prompt-rejected",
                            "timestamp": 0,
                        },
                    ],
                    [
                        "execution_error",
                        {
                            "prompt_id": "prompt-rejected",
                            "node_id": "1",
                            "node_type": "Sigmax.Krea2SigmaScheduler",
                            "executed": [],
                            "exception_message": f"{expected_message}\n",
                            "exception_type": (
                                "comfyui_sigmax.core.schedule_contracts.ScheduleContractError"
                            ),
                            "traceback": ["bounded"],
                            "current_inputs": {},
                            "current_outputs": ["1", "2", "3"],
                            "timestamp": 1,
                        },
                    ],
                ],
            },
        }
    }

    summary = harness.verify_rejected_history(
        history,
        prompt_id="prompt-rejected",
        case_id=case_id,
        expected_message=expected_message,
    )

    assert summary == {
        "boundary": "runtime_execution",
        "case_id": case_id,
        "exception_type": ("comfyui_sigmax.core.schedule_contracts.ScheduleContractError"),
        "partial_output": False,
        "prompt_created": True,
        "reason_code": reason_code,
        "status": "error",
    }


def _invalid_steps_prequeue_response() -> dict[str, Any]:
    return {
        "error": {
            "type": "prompt_outputs_failed_validation",
            "message": "Prompt outputs failed validation",
            "details": "",
            "extra_info": {},
        },
        "node_errors": {
            "1": {
                "class_type": "Sigmax.Krea2SigmaScheduler",
                "dependent_outputs": ["3"],
                "errors": [
                    {
                        "type": "value_smaller_than_min",
                        "message": "Value 0 smaller than min of 1",
                        "details": "steps",
                        "extra_info": {
                            "input_name": "steps",
                            "input_config": [
                                "INT",
                                {
                                    "default": 8,
                                    "min": 1,
                                    "max": 10000,
                                },
                            ],
                            "received_value": 0,
                        },
                    }
                ],
            }
        },
    }


def test_invalid_steps_prequeue_rejection_requires_structured_node_error() -> None:
    summary = _harness().verify_prequeue_rejection(
        _invalid_steps_prequeue_response(),
        case_id="raw-invalid-steps",
    )

    assert summary == {
        "boundary": "prequeue_validation",
        "case_id": "raw-invalid-steps",
        "http_status": 400,
        "node_id": "1",
        "node_type": "Sigmax.Krea2SigmaScheduler",
        "partial_output": False,
        "prompt_created": False,
        "reason_code": "input.steps_below_minimum",
        "reason_type": "value_smaller_than_min",
        "status": "rejected",
    }


@pytest.mark.parametrize(
    "mutation",
    (
        "prompt_id",
        "top_error",
        "missing_node_error",
        "wrong_node",
        "wrong_output",
        "wrong_reason",
        "wrong_input",
        "wrong_received",
        "wrong_min",
    ),
)
def test_invalid_steps_prequeue_rejection_fails_closed_on_drift(
    mutation: str,
) -> None:
    response = _invalid_steps_prequeue_response()
    root_error = cast(dict[str, Any], response["error"])
    node_errors = cast(dict[str, Any], response["node_errors"])
    node_error = cast(dict[str, Any], node_errors["1"])
    reason = cast(dict[str, Any], cast(list[Any], node_error["errors"])[0])
    extra_info = cast(dict[str, Any], reason["extra_info"])
    input_config = cast(list[Any], extra_info["input_config"])
    constraints = cast(dict[str, Any], input_config[1])
    if mutation == "prompt_id":
        response["prompt_id"] = "unexpected"
    elif mutation == "top_error":
        root_error["type"] = "stale"
    elif mutation == "missing_node_error":
        response["node_errors"] = {}
    elif mutation == "wrong_node":
        node_error["class_type"] = "stale"
    elif mutation == "wrong_output":
        node_error["dependent_outputs"] = ["2"]
    elif mutation == "wrong_reason":
        reason["type"] = "stale"
    elif mutation == "wrong_input":
        extra_info["input_name"] = "width"
    elif mutation == "wrong_received":
        extra_info["received_value"] = 1
    else:
        constraints["min"] = 0

    with pytest.raises(ScheduleContractError):
        _harness().verify_prequeue_rejection(
            response,
            case_id="raw-invalid-steps",
        )


@pytest.mark.parametrize(
    "mutation",
    (
        "completed",
        "missing_cached_detail",
        "wrong_cached_prompt",
        "wrong_cached_nodes",
        "wrong_current_outputs",
        "wrong_node",
        "partial_output",
        "wrong_message",
        "missing_event",
    ),
)
def test_rejected_raw_history_fails_closed_on_stale_or_partial_evidence(
    mutation: str,
) -> None:
    harness = _harness()
    case_id = "raw-auto-variant"
    prompt = harness.build_raw_api_prompt("krea2-raw-official-square-1024")
    scheduler = cast(dict[str, Any], prompt["1"])
    cast(dict[str, Any], scheduler["inputs"])["variant"] = "auto"
    message: list[Any] = [
        "execution_error",
        {
            "prompt_id": "prompt-rejected",
            "node_id": "1",
            "node_type": "Sigmax.Krea2SigmaScheduler",
            "executed": [],
            "exception_message": ("variant must be a supported explicit Krea 2 variant\n"),
            "exception_type": ("comfyui_sigmax.core.schedule_contracts.ScheduleContractError"),
            "traceback": ["bounded"],
            "current_inputs": {},
            "current_outputs": ["1", "2", "3"],
            "timestamp": 1,
        },
    ]
    entry: dict[str, Any] = {
        "prompt": [0, "prompt-rejected", prompt, {}, ["3"]],
        "outputs": {},
        "status": {
            "completed": False,
            "status_str": "error",
            "messages": [
                [
                    "execution_start",
                    {
                        "prompt_id": "prompt-rejected",
                        "timestamp": 0,
                    },
                ],
                [
                    "execution_cached",
                    {
                        "nodes": [],
                        "prompt_id": "prompt-rejected",
                        "timestamp": 0,
                    },
                ],
                message,
            ],
        },
    }
    if mutation == "completed":
        cast(dict[str, Any], entry["status"])["completed"] = True
    elif mutation == "missing_cached_detail":
        messages = cast(dict[str, Any], entry["status"])["messages"]
        cast(list[Any], messages)[1] = ["execution_cached"]
    elif mutation == "wrong_cached_prompt":
        messages = cast(dict[str, Any], entry["status"])["messages"]
        cast(dict[str, Any], cast(list[Any], messages)[1][1])["prompt_id"] = "stale"
    elif mutation == "wrong_cached_nodes":
        messages = cast(dict[str, Any], entry["status"])["messages"]
        cast(dict[str, Any], cast(list[Any], messages)[1][1])["nodes"] = "stale"
    elif mutation == "wrong_current_outputs":
        cast(dict[str, Any], message[1])["current_outputs"] = "stale"
    elif mutation == "wrong_node":
        cast(dict[str, Any], message[1])["node_id"] = "2"
    elif mutation == "partial_output":
        entry["outputs"] = {
            "3": {
                "sigmax_execution_bundle": [
                    "unexpected",
                ]
            }
        }
    elif mutation == "wrong_message":
        cast(dict[str, Any], message[1])["exception_message"] = "stale"
    else:
        cast(dict[str, Any], entry["status"])["messages"] = [
            [
                "execution_start",
                {
                    "prompt_id": "prompt-rejected",
                    "timestamp": 0,
                },
            ],
            [
                "execution_cached",
                {
                    "nodes": [],
                    "prompt_id": "prompt-rejected",
                    "timestamp": 0,
                },
            ],
        ]

    with pytest.raises(ScheduleContractError):
        harness.verify_rejected_history(
            {"prompt-rejected": entry},
            prompt_id="prompt-rejected",
            case_id=case_id,
            expected_message="variant must be a supported explicit Krea 2 variant",
        )


def test_history_verifier_requires_completed_output_and_truthful_bundle() -> None:
    history = {
        "prompt-1": {
            "outputs": {
                "3": {
                    "sigmax_execution_bundle": [_bundle_json()],
                }
            },
            "status": {
                "completed": True,
                "status_str": "success",
                "messages": [],
            },
        }
    }

    summary = _harness().verify_turbo_history(history, prompt_id="prompt-1")

    assert summary["status"] == "not_executed"
    assert summary["requested_transitions"] == 8
    assert summary["effective_transitions"] == 0
    assert summary["effective_model_evaluations"] == 0
    assert summary["shift_count"] == 1
    assert summary["schedule_ownership"] == "external_sigmas"
    assert summary["numerical_fingerprint"] == (
        "sha256:24984ad4412a3c47103a52cfe3af16bb9df8789f98401d9fc281b3f6ca0892ac"
    )


@pytest.mark.parametrize(
    "mutation",
    ("missing_prompt", "incomplete", "missing_output", "queue_only"),
)
def test_history_verifier_rejects_queue_only_or_incomplete_evidence(mutation: str) -> None:
    history: dict[str, Any] = {
        "prompt-1": {
            "outputs": {"3": {"sigmax_execution_bundle": [_bundle_json()]}},
            "status": {"completed": True, "status_str": "success", "messages": []},
        }
    }
    if mutation == "missing_prompt":
        history = {}
    elif mutation == "incomplete":
        cast(dict[str, Any], history["prompt-1"]["status"])["completed"] = False
    elif mutation == "missing_output":
        history["prompt-1"]["outputs"] = {}
    else:
        history["prompt-1"] = {"prompt_id": "prompt-1"}

    with pytest.raises(ScheduleContractError):
        _harness().verify_turbo_history(history, prompt_id="prompt-1")


def test_owned_temp_guard_and_redaction_fail_closed(tmp_path: Path) -> None:
    harness = _harness()
    repository = tmp_path / "repo"
    owned_root = repository / ".tmp" / "e2e"
    run_path = owned_root / "run-1"
    run_path.mkdir(parents=True)

    assert (
        harness.require_owned_run_path(
            repository_root=repository,
            owned_root=owned_root,
            candidate=run_path,
        )
        == run_path.resolve()
    )
    with pytest.raises(ScheduleContractError):
        harness.require_owned_run_path(
            repository_root=repository,
            owned_root=owned_root,
            candidate=repository,
        )

    rendered = harness.redact_text(
        f"root={repository} token=secret-value Authorization: Bearer abc.def",
        sensitive_paths=(repository,),
    )
    assert str(repository) not in rendered
    assert "secret-value" not in rendered
    assert "abc.def" not in rendered
    assert "<redacted-path>" in rendered


@pytest.mark.parametrize(
    ("host_python", "environment_root"),
    [
        (Path(r"C:\envs\comfyui\python.exe"), Path(r"C:\envs\comfyui")),
        (Path(r"C:\venvs\comfyui\Scripts\python.exe"), Path(r"C:\venvs\comfyui")),
        (Path("/opt/venvs/comfyui/bin/python"), Path("/opt/venvs/comfyui")),
    ],
)
def test_host_python_redaction_paths_cover_environment_root(
    host_python: Path,
    environment_root: Path,
) -> None:
    harness = _harness()

    assert harness._host_python_redaction_paths(host_python) == (
        host_python,
        environment_root,
    )


@pytest.mark.parametrize(
    "url",
    (
        "file:///tmp/host",
        "https://127.0.0.1:8188/object_info",
        "http://localhost:8188/object_info",
        "http://user@127.0.0.1:8188/object_info",
        "http://127.0.0.1:8188/object_info#fragment",
        "http://127.0.0.1/object_info",
    ),
)
def test_http_guard_rejects_urls_outside_exact_loopback_boundary(url: str) -> None:
    with pytest.raises(ScheduleContractError):
        _harness()._require_loopback_http_url(url)

    assert (
        _harness()._require_loopback_http_url("http://127.0.0.1:8188/object_info")
        == "http://127.0.0.1:8188/object_info"
    )


def test_canonical_wrappers_require_explicit_host_configuration() -> None:
    windows = (ROOT / "scripts" / "run_comfyui_e2e_windows.ps1").read_text(encoding="utf-8")
    linux = (ROOT / "scripts" / "run_comfyui_e2e_linux.sh").read_text(encoding="utf-8")

    for source in (windows, linux):
        assert "COMFYUI_ROOT" in source
        assert "SIGMAX_COMFYUI_PYTHON" in source
        assert "run_comfyui_e2e.py" in source
        assert "127.0.0.1" not in source or "--listen" not in source
