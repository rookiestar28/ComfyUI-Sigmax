"""Fixed MiniMax H3 and P-Image publisher grids and their qualified scheduling lanes."""

from __future__ import annotations

import math
import struct
from enum import Enum
from itertools import pairwise
from typing import Final, cast

from comfyui_sigmax.core import (
    BaseGridSpec,
    EvidenceLevel,
    ExecutionBehavior,
    ModelCapabilities,
    NoiseOwnership,
    PredictionType,
    ProfileCapabilities,
    Provenance,
    SamplerCapabilities,
    ScheduleContractError,
    ScheduleInputs,
    ScheduleOwnership,
    ScheduleRequest,
    ScheduleResult,
    SigmaDomain,
    SliceSpec,
    TerminalPolicy,
    TerminalRequirement,
    TerminalSigma,
    TransformStage,
    apply_terminal_policy,
    validate_sigma_schedule,
)
from comfyui_sigmax.core.artifacts import (
    NUMERICAL_SCHEDULE_SCHEMA,
    SCHEDULE_ARTIFACT_ENVELOPE_SCHEMA,
    SCHEDULE_ARTIFACT_SCHEMA,
)
from comfyui_sigmax.core.fingerprints import FloatPrecision
from comfyui_sigmax.profiles.schema_v1 import (
    PROFILE_SCHEMA_ID,
    PROFILE_SCHEMA_VERSION,
    ArtifactVersionDeclaration,
    BaseGridDeclaration,
    DetectionDeclaration,
    FrameworkProvenance,
    GuidanceDeclaration,
    InferenceRecipe,
    LicenseDeclaration,
    ModelWeightProvenance,
    ProfileField,
    ProfileSchemaV1,
    SlicingDeclaration,
    SoftwareSourceProvenance,
    StepRangeDeclaration,
    TerminalDeclaration,
    TransformDeclaration,
)
from comfyui_sigmax.version import VERSION

_GRID_TOLERANCE: Final = 1e-7
_H3_GRID: Final = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
_P_IMAGE_GRID: Final = (
    1.0,
    0.984753,
    0.967905,
    0.951688,
    0.925372,
    0.881923,
    0.810083,
    0.528718,
    0.0,
)
_DOMAIN = SigmaDomain.UNIT_FLOW
_PREDICTION = PredictionType.FLOW_VELOCITY
_OWNERSHIP = ScheduleOwnership.EXTERNAL_SIGMAS
_FULL_GRID = SliceSpec()
_TERMINAL = TerminalDeclaration(
    policy=TerminalPolicy.APPEND_ZERO, sigma=TerminalSigma.ZERO, value=0.0
)
_APPEND_ZERO = TransformDeclaration(
    identifier="terminal.append_zero",
    stage=TransformStage.TERMINAL,
    input_domain=_DOMAIN,
    output_domain=_DOMAIN,
)


class PDDImageProfileId(str, Enum):
    """Explicit choices for the publisher and ComfyUI fixed-grid lanes."""

    H3_OFFICIAL = "minimax_h3_image.official_pdd6"
    H3_COMFYUI_SIMPLE = "minimax_h3_image.comfyui_simple_pdd6"
    P_IMAGE_OFFICIAL = "p_image_oss.official_grid8"


class PDDImageReason(str, Enum):
    """Stable failures for schedule inputs and checkpoint grid evidence."""

    PROFILE = "profile"
    STEPS = "steps"
    PRECISION = "precision"
    SLICE = "slice"
    SHIFT = "shift"
    GRID_LENGTH = "grid_length"
    GRID_VALUES = "grid_values"
    GRID_ENDPOINTS = "grid_endpoints"
    GRID_ORDER = "grid_order"
    GRID_MISMATCH = "grid_mismatch"


class PDDImageContractError(ScheduleContractError):
    """A fixed-grid request failed without exposing checkpoint values."""

    def __init__(self, reason: PDDImageReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _publisher_grid(profile: PDDImageProfileId) -> tuple[float, ...]:
    if not isinstance(profile, PDDImageProfileId):
        raise PDDImageContractError(
            PDDImageReason.PROFILE, "select a fixed image profile explicitly"
        )
    return _P_IMAGE_GRID if profile is PDDImageProfileId.P_IMAGE_OFFICIAL else _H3_GRID


def validate_pdd_grid(candidate: object, profile: PDDImageProfileId) -> tuple[float, ...]:
    """Validate declared checkpoint sigmas against their publisher-owned grid."""

    expected = _publisher_grid(profile)
    # Only plain metadata containers are read here; container or scalar hooks could run model code.
    if type(candidate) not in (list, tuple):
        raise PDDImageContractError(PDDImageReason.GRID_VALUES, "grid must be a numeric sequence")
    raw = cast(list[object] | tuple[object, ...], candidate)
    if len(raw) != len(expected):
        raise PDDImageContractError(PDDImageReason.GRID_LENGTH, "grid has the wrong fixed length")
    values: list[float] = []
    for value in raw:
        if type(value) not in (int, float):
            raise PDDImageContractError(
                PDDImageReason.GRID_VALUES, "grid must contain finite numbers"
            )
        try:
            sigma = float(cast(int | float, value))
        except OverflowError as exc:
            raise PDDImageContractError(
                PDDImageReason.GRID_VALUES, "grid must contain finite numbers"
            ) from exc
        if not math.isfinite(sigma):
            raise PDDImageContractError(
                PDDImageReason.GRID_VALUES, "grid must contain finite numbers"
            )
        values.append(sigma)
    if values[0] != 1.0 or values[-1] != 0.0:
        raise PDDImageContractError(
            PDDImageReason.GRID_ENDPOINTS, "grid must start at 1 and end at 0"
        )
    if any(left <= right for left, right in pairwise(values)):
        raise PDDImageContractError(PDDImageReason.GRID_ORDER, "grid must descend strictly")
    if any(
        abs(actual - target) > _GRID_TOLERANCE
        for actual, target in zip(values, expected, strict=True)
    ):
        raise PDDImageContractError(
            PDDImageReason.GRID_MISMATCH, "grid differs from the publisher grid"
        )
    return tuple(values)


def _float32(value: float) -> float:
    return float(struct.unpack(">f", struct.pack(">f", value))[0])


def _sample_comfyui_simple(precision: FloatPrecision) -> tuple[float, ...]:
    round_value = _float32 if precision == "float32" else float
    grid = tuple(map(round_value, reversed(_H3_GRID)))
    transitions = len(grid) - 1
    table_length = 1000
    stride = table_length / transitions
    values: list[float] = []
    for step in range(transitions):
        sample = table_length - int(step * stride)
        # The native table rounds on both sides of its timestep multiplier.
        timestep = round_value(round_value(sample / table_length) * table_length)
        position = round_value(round_value(timestep / table_length) * transitions)
        interval = min(int(position), transitions - 1)
        weight = round_value(position - interval)
        low, high = grid[interval : interval + 2]
        difference = round_value(high - low)
        if weight < 0.5:
            value = low + round_value(weight * difference)
        else:
            value = high - round_value(round_value(1.0 - weight) * difference)
        values.append(round_value(value))
    return tuple(values)


def build_pdd_image_schedule(
    *,
    profile: PDDImageProfileId,
    steps: int,
    precision: FloatPrecision = "float32",
    slicing: SliceSpec = _FULL_GRID,
    shift: float | None = None,
    already_shifted: bool = False,
) -> ScheduleResult:
    """Build a terminal-inclusive fixed grid without loading a checkpoint or host."""

    publisher = _publisher_grid(profile)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps != len(publisher) - 1:
        raise PDDImageContractError(PDDImageReason.STEPS, "step count must equal the fixed recipe")
    if precision not in ("float32", "float64"):
        raise PDDImageContractError(
            PDDImageReason.PRECISION, "precision must be float32 or float64"
        )
    if not isinstance(slicing, SliceSpec) or slicing != _FULL_GRID:
        raise PDDImageContractError(
            PDDImageReason.SLICE, "fixed image grids require the full schedule"
        )
    if shift is not None or already_shifted is not False:
        raise PDDImageContractError(PDDImageReason.SHIFT, "fixed image grids cannot be shifted")
    schema = _SCHEMAS[profile]
    source = (
        schema.frameworks[0]
        if profile is PDDImageProfileId.H3_COMFYUI_SIMPLE
        else schema.software_sources[0]
    )
    if profile is PDDImageProfileId.H3_COMFYUI_SIMPLE:
        base_sigmas = _sample_comfyui_simple(precision)
    elif precision == "float32":
        # The verified H3 timestep round trip is bit-identical to direct rounding
        # for these pinned values, including the final nonzero sigma.
        base_sigmas = tuple(map(_float32, publisher[:-1]))
    else:
        base_sigmas = publisher[:-1]
    sigmas = validate_sigma_schedule(
        apply_terminal_policy(base_sigmas, policy=_TERMINAL.policy, domain=_DOMAIN),
        domain=_DOMAIN,
        expected_steps=steps,
        require_terminal_zero=True,
    )
    inputs = ScheduleInputs(steps=steps)
    grid = cast(BaseGridDeclaration, schema.base_grid)  # Required for external schedules.
    request = ScheduleRequest(
        ownership=_OWNERSHIP,
        requested_inputs=inputs,
        sigma_domain=_DOMAIN,
        provenance=Provenance(
            engine_version=VERSION,
            evidence=schema.evidence,
            source=source.url,
            source_revision=source.revision,
            profile_id=schema.profile_id,
            profile_version=schema.profile_version,
        ),
        base_grid=BaseGridSpec(identifier=grid.identifier, output_domain=_DOMAIN),
        transforms=(_APPEND_ZERO.contract(),),
        terminal_policy=_TERMINAL.policy,
        slicing=slicing,
    )
    return ScheduleResult(
        request=request, effective_inputs=inputs, sigmas=sigmas, final_domain=_DOMAIN
    )


_H3_REPO = "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image"
_H3_REVISION = "8ced60068623def5b74b4d10558117cb61d6482d"  # pragma: allowlist secret
_P_IMAGE_REPO = "https://huggingface.co/PrunaAI/P-Image-OSS"
_P_IMAGE_REVISION = "e6030847022639fea1ca0a52cf7f945ba5ae8d07"  # pragma: allowlist secret
_COMFYUI_REPO = "https://github.com/Comfy-Org/ComfyUI"
_COMFYUI_REVISION = "3b9177116cf537d4b31b5d09662743767dc60fa6"  # pragma: allowlist secret
_DIFFUSERS_REPO = "https://github.com/huggingface/diffusers"
_DIFFUSERS_REVISION = "facc812ea3c686f9a3d5d0503a4650d3ed0ff432"  # pragma: allowlist secret

_H3_SOURCE = SoftwareSourceProvenance(
    record_version="1",
    source_id="minimax-h3-image.pdd-config",
    resource_version=None,
    revision=_H3_REVISION,
    url=f"{_H3_REPO}/blob/{_H3_REVISION}/pdd_config.json",
    license=LicenseDeclaration(
        declaration_version="1",
        identifier="LicenseRef-MiniMax-H3-Image-Community",
        name="MiniMax-H3-Image Community License",
        url=f"{_H3_REPO}/blob/{_H3_REVISION}/LICENSE",
    ),
    locators=("pdd_config.json", "scheduler_config.json"),
)
_P_IMAGE_SOURCE = SoftwareSourceProvenance(
    record_version="1",
    source_id="p-image-oss.modular-index",
    resource_version=None,
    revision=_P_IMAGE_REVISION,
    url=f"{_P_IMAGE_REPO}/blob/{_P_IMAGE_REVISION}/modular_model_index.json",
    license=LicenseDeclaration(
        declaration_version="1",
        identifier="LicenseRef-MiniMax-H3-Community",
        name="MiniMax H3 Community License",
        url=f"{_P_IMAGE_REPO}/blob/{_P_IMAGE_REVISION}/LICENSE",
    ),
    locators=("NOTICE", "modular_model_index.json"),
)
_H3_SHARD = ModelWeightProvenance(
    record_version="1",
    weight_id="minimax-h3-image.transformer-shard-1",
    resource_version="transformer/model-00001-of-00012.safetensors",
    revision=_H3_REVISION,
    sha256="200667b632a6004bb8442008c4a8e975d64a7dbbc3d5569ed482650c3d61ff7b",  # pragma: allowlist secret
    url=f"{_H3_REPO}/blob/{_H3_REVISION}/transformer/model-00001-of-00012.safetensors",
    license=_H3_SOURCE.license,
)
_P_IMAGE_SHARD = ModelWeightProvenance(
    record_version="1",
    weight_id="p-image-oss.transformer-shard-1",
    resource_version="transformer/diffusion_pytorch_model-00001-of-00007.safetensors",
    revision=_P_IMAGE_REVISION,
    sha256="b689c640d136d19bf342bf0f8244c54a2943df4accb447873734a006329d4720",  # pragma: allowlist secret
    url=f"{_P_IMAGE_REPO}/blob/{_P_IMAGE_REVISION}/transformer/diffusion_pytorch_model-00001-of-00007.safetensors",
    license=_P_IMAGE_SOURCE.license,
)
_COMFYUI = FrameworkProvenance(
    record_version="1",
    framework_id="comfyui",
    resource_version="0.47.0",
    revision=_COMFYUI_REVISION,
    url=f"{_COMFYUI_REPO}/blob/{_COMFYUI_REVISION}/comfy/samplers.py",
    license=LicenseDeclaration(
        declaration_version="1",
        identifier="GPL-3.0-only",
        name="GNU General Public License v3.0",
        url=f"{_COMFYUI_REPO}/blob/{_COMFYUI_REVISION}/LICENSE",
    ),
    locators=("comfy/ldm/minimax/sampling.py", "comfy/model_sampling.py", "comfy/samplers.py"),
)
_DIFFUSERS = FrameworkProvenance(
    record_version="1",
    framework_id="diffusers",
    resource_version=None,
    revision=_DIFFUSERS_REVISION,
    url=f"{_DIFFUSERS_REPO}/blob/{_DIFFUSERS_REVISION}/src/diffusers/schedulers/scheduling_minimax_h3.py",
    license=LicenseDeclaration(
        declaration_version="1",
        identifier="Apache-2.0",
        name="Apache License 2.0",
        url=f"{_DIFFUSERS_REPO}/blob/{_DIFFUSERS_REVISION}/LICENSE",
    ),
    locators=(
        "src/diffusers/modular_pipelines/minimax_h3_image/before_denoise.py",
        "src/diffusers/modular_pipelines/minimax_h3_image/denoise.py",
        "src/diffusers/schedulers/scheduling_minimax_h3.py",
    ),
)
_H3_LIMITATIONS = (
    "Use the complete six-step grid. The checkpoint was distilled with one head per interval.",
    "The model license restricts territory and requires prior authorization above USD 1 million in annualized affiliated revenue or for third-party hosted services.",
    "Model use and distribution are governed by the linked license, including applicable notice and commercial display obligations.",
)
_P_IMAGE_LIMITATIONS = (
    "Use the complete eight-step publisher grid. The ComfyUI reference recipe uses BasicGuider and er_sde.",
    "The model license restricts territory and requires prior written authorization above USD 20 million in yearly commercial product or service revenue.",
    "The publisher NOTICE identifies separately licensed Apache-2.0 Qwen components. Model use and distribution follow the linked license.",
)


def _schema(profile: PDDImageProfileId, display_name: str) -> ProfileSchemaV1:
    is_p_image = profile is PDDImageProfileId.P_IMAGE_OFFICIAL
    is_host_schedule = profile is PDDImageProfileId.H3_COMFYUI_SIMPLE
    family = "p_image_oss" if is_p_image else "minimax_h3_image"
    variant = "oss" if is_p_image else "pdd"
    source = _P_IMAGE_SOURCE if is_p_image else _H3_SOURCE
    framework = _COMFYUI if is_host_schedule or is_p_image else _DIFFUSERS
    primary_source_id = framework.framework_id if is_host_schedule else source.source_id
    evidence = EvidenceLevel.FRAMEWORK_REFERENCE if is_host_schedule else EvidenceLevel.OFFICIAL
    steps = len(_publisher_grid(profile)) - 1
    grid_id = "comfyui.simple-pdd-table" if is_host_schedule else "pdd.publisher-grid"
    sampler_id = "comfyui.er_sde" if is_p_image else "flowmatch.euler"
    execution = ExecutionBehavior.STOCHASTIC if is_p_image else ExecutionBehavior.DETERMINISTIC
    noise = NoiseOwnership.SAMPLER if is_p_image else NoiseOwnership.NONE
    limitations: tuple[str, ...] = _P_IMAGE_LIMITATIONS if is_p_image else _H3_LIMITATIONS
    if is_host_schedule:
        limitations = (
            *limitations,
            "ComfyUI simple samples the native table and uses different step sizes from the published grid.",
        )
    return ProfileSchemaV1(
        schema_id=PROFILE_SCHEMA_ID,
        schema_version=PROFILE_SCHEMA_VERSION,
        profile_id=profile.value,
        profile_version="1",
        display_name=display_name,
        model_family=family,
        model_variant=variant,
        evidence=evidence,
        primary_source_id=primary_source_id,
        prediction_type=_PREDICTION,
        sigma_domain=_DOMAIN,
        ownership=_OWNERSHIP,
        base_grid=BaseGridDeclaration(
            identifier=grid_id,
            output_domain=_DOMAIN,
            terminal_included=False,
        ),
        transforms=(_APPEND_ZERO,),
        terminal=_TERMINAL,
        slicing=SlicingDeclaration(
            supports_step_range=False, supports_denoise_tail=False, zero_denoise_is_empty=False
        ),
        recipes=(
            InferenceRecipe(
                recipe_id=profile.value,
                evidence=evidence,
                source_id=primary_source_id,
                steps=StepRangeDeclaration(
                    minimum=steps,
                    maximum=steps,
                    default=steps,
                    reference_steps=(steps,),
                    allow_modified=False,
                ),
                guidance=GuidanceDeclaration(
                    model_convention="distilled_unit_guidance",
                    host_convention="basic_guider" if is_p_image else "cfg_scale",
                    model_value=1.0,
                    host_value=1.0,
                ),
            ),
        ),
        detection=DetectionDeclaration(
            strategy_id="pdd.explicit-profile-v1",
            strict_default=True,
            ambiguity_requires_explicit=True,
            resolving_sources=("explicit_profile",),
            suggestion_sources=(),
            family_only_sources=(),
        ),
        model_capabilities=ModelCapabilities(
            model_family=family,
            model_variant=variant,
            accepted_prediction_types=(_PREDICTION,),
            accepted_sigma_domains=(_DOMAIN,),
            accepted_ownerships=(_OWNERSHIP,),
            supports_partial_denoise=False,
            supports_per_token_timesteps=False,
        ),
        profile_capabilities=ProfileCapabilities(
            profile_id=profile.value,
            profile_version="1",
            model_family=family,
            model_variant=variant,
            prediction_type=_PREDICTION,
            sigma_domain=_DOMAIN,
            ownership=_OWNERSHIP,
            terminal_sigma=TerminalSigma.ZERO,
            allowed_execution_behaviors=(execution,),
            allowed_noise_ownerships=(noise,),
            allowed_sampler_state=(),
            supports_partial_denoise=False,
            supports_per_token_timesteps=False,
            reference_sampler_ids=(sampler_id,),
        ),
        reference_sampler_capabilities=SamplerCapabilities(
            sampler_id=sampler_id,
            sampler_version=framework.revision,
            accepted_prediction_types=(_PREDICTION,),
            accepted_sigma_domains=(_DOMAIN,),
            accepted_ownerships=(_OWNERSHIP,),
            terminal_requirement=TerminalRequirement.REQUIRES_ZERO,
            execution_behavior=execution,
            noise_ownership=noise,
            required_state=(),
            supports_partial_denoise=False,
            supports_per_token_timesteps=False,
        ),
        artifact_versions=ArtifactVersionDeclaration(
            numerical_schema=NUMERICAL_SCHEDULE_SCHEMA,
            construction_schema=SCHEDULE_ARTIFACT_SCHEMA,
            envelope_schema=SCHEDULE_ARTIFACT_ENVELOPE_SCHEMA,
        ),
        software_sources=(source,),
        frameworks=(framework,),
        model_weights=(_P_IMAGE_SHARD if is_p_image else _H3_SHARD,),
        parameters=(
            ProfileField(name="checkpoint_grid_absolute_tolerance", value=_GRID_TOLERANCE),
            ProfileField(name="shift", value="none"),
        ),
        known_limitations=limitations,
    )


MINIMAX_H3_IMAGE_OFFICIAL_SCHEMA: Final = _schema(
    PDDImageProfileId.H3_OFFICIAL, "MiniMax H3 Image Official PDD Grid"
)
MINIMAX_H3_IMAGE_COMFYUI_SIMPLE_SCHEMA: Final = _schema(
    PDDImageProfileId.H3_COMFYUI_SIMPLE, "MiniMax H3 Image ComfyUI Simple PDD Grid"
)
P_IMAGE_OSS_OFFICIAL_SCHEMA: Final = _schema(
    PDDImageProfileId.P_IMAGE_OFFICIAL, "P-Image-OSS Official Grid"
)
_SCHEMAS: Final = {
    PDDImageProfileId.H3_OFFICIAL: MINIMAX_H3_IMAGE_OFFICIAL_SCHEMA,
    PDDImageProfileId.H3_COMFYUI_SIMPLE: MINIMAX_H3_IMAGE_COMFYUI_SIMPLE_SCHEMA,
    PDDImageProfileId.P_IMAGE_OFFICIAL: P_IMAGE_OSS_OFFICIAL_SCHEMA,
}
