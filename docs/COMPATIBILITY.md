# Compatibility

This page records the supported profiles and validated hosts for ComfyUI-Sigmax 1.1.8.
Historical workflow fixtures retain the package and host versions recorded when they were built.

## Environment

| Component | Supported boundary |
| --- | --- |
| Python | 3.10 or newer |
| ComfyUI package requirement | 0.29.0 or newer |
| General validated host baseline | ComfyUI 0.29.0 (pinned known-good lane) |
| ComfyUI 0.47.0 qualification | Exact 0.47.0 on Windows CPU covers node registration, model-free schedule and conditioning workflows, MiniMax H3 AV native schedulers, H3 Image and P-Image-OSS, and both Qwen Image nodes |
| Prior Wan qualification lane | ComfyUI 0.32.0 on Windows (model-free H1/H2 registration, schema, schedule, and metadata checks) |
| MiniMax H3 AV qualified host roles | Exact 0.47.0 and known-good 0.30.0 have first/repeat model-free matrix evidence for all nine native schedulers. Prior qualification on 0.32.0 and 0.39.0 is retained. The custom and preset Turbo schedules have first/repeat model-free evidence on exact 0.47.0 (endpoint and all nine native schedulers) and 0.30.0 (endpoint). |
| MiniMax H3 PDD Image qualified host roles | Exact 0.47.0 on Windows CPU covers all three model-free schedule recipes and ownership rejection checks. Exact 0.30.0 covers node registration only. |
| Qwen Image qualified host roles | Original Qwen Image on exact 0.47.0, 0.39.0 and 0.30.0. Qwen Image 2.1 native and dynamic modes on exact 0.47.0 and 0.39.0. All are model-free Windows CPU checks. |
| Operating systems covered by project gates | Windows and Linux/WSL |
| Mandatory additional Python packages | None |
| Host runtime dependency policy | Record the selected host's compatible package versions; current ComfyUI-recommended `comfy-aimdo` versions (including 0.4.13) are accepted without an exact-version gate |

A newer ComfyUI version may work, but is not automatically promoted to the validated host baseline; reproduce workflows on that baseline first after an update.

The 0.47.0 checks use the exact [ComfyUI source revision](https://github.com/Comfy-Org/ComfyUI/tree/3b9177116cf537d4b31b5d09662743767dc60fa6)
and its required `comfyui-frontend-package` 1.59.15. Separate inspection of frontend 1.61.11+35
source and Node.js policy tests cover the widget and workbench logic. These checks cover loaded
graph hooks, JavaScript policy, and loopback API workflows using synthetic CPU fixtures.
Model inference, image and video quality, and rendered browser behavior are outside the scope
of this qualification.

## Supported model profiles

| Profile | Supported schedule | User selection |
| --- | --- | --- |
| Krea 2 Turbo | Fixed-shift external sigma schedule, 8-step official recipe | Select `Turbo` explicitly when model evidence is ambiguous |
| Krea 2 RAW | Resolution-aware external sigma schedule, official 52-step and framework-reference 28-step recipes | Select `RAW` explicitly and provide the actual width and height |
| Z-Image Base | Fixed-ratio external sigma schedule, 28-50 steps | Select `Base` explicitly |
| Z-Image Turbo | Fixed-ratio external sigma schedule, 8-step official recipe | Select `Turbo` explicitly |
| FLUX.1-schnell | Unshifted external sigma schedule, 1-4 steps | Use the dedicated FLUX.1-schnell node |
| Original Qwen Image | Explicit `Comfy Native`: exponential mu 1.15, simple 10000 table; preserved legacy direct-ratio fixed and packed-token dynamic choices | Use `Sigmax.QwenImageSigmaScheduler`; old default/order/values remain; migrate explicitly and do not shift external sigmas again |
| Qwen Image 2.1 | Separate native mu 0.69/25-step and dynamic 40-step profiles, true CFG 1; dynamic target-only VAE16 tokens, aligned32 dimensions, unclamped affine shift and terminal stretch .02 | Use `Sigmax.QwenImage21SigmaScheduler`; explicit Dimensions or Target Tokens authority; model-free validation on the exact hosts listed above; publisher Qwen Research model-use license applies separately |
| Original Stable Diffusion 3 | Original SD3 Medium T2I only; explicit publisher-reference `1.0` or ComfyUI/Diffusers fixed `3.0` shift | Use `Sigmax.SD3SigmaScheduler`; select the source mode explicitly |
| Original AuraFlow v0.2 | Fixed unit-flow `1.73` ratio shift, original 50-step recipe | Use `Sigmax.AuraFlowSigmaScheduler`; select `Official Fixed (1.73)` explicitly |
| Lumina-Image 2.0 | Fixed unit-flow `6.0` ratio shift, original 50-step recipe | Use `Sigmax.Lumina2SigmaScheduler`; select `Official Fixed (6.0)` explicitly |
| HunyuanImage 2.1 Base | Fixed unit-flow `5.0` ratio shift, official 50-step recipe; schedule-only | Use `Sigmax.HunyuanImage21SigmaScheduler`; select `Base (5.0)` explicitly |
| HunyuanImage 2.1 Distilled | Fixed unit-flow `4.0` ratio shift, official 8-step publisher recipe; native host path unqualified | Use `Sigmax.HunyuanImage21SigmaScheduler`; select `Distilled (4.0)` explicitly |
| MiniMax H3 Base FL2VA/Ref2VA | Pure endpoint-inclusive `h3_endpoint` default plus nine experimental ComfyUI-native scheduler choices; optional community Turbo recipes, two publisher-declared presets and a user-declared `custom` grid/shift are readiness-only; Base video/audio shifts remain `12.0`/`3.0` | Use `Sigmax.MiniMaxH3SigmaScheduler`; native choices require an already-shifted H3 `MODEL`; use upstream `MiniMaxH3SigmaShift` when explicit shift configuration is needed; Turbo requires an exact recipe, preset or `custom` selector; explicit knots require `h3_endpoint` |
| MiniMax H3 Image / P-Image-OSS | Six-step publisher PDD and ComfyUI Simple H3-Image variants, plus the eight-step P-Image-OSS publisher PDD recipe | Use `Sigmax.MiniMaxH3PDDImageSigmaScheduler`. Connect unpatched native H3-Image for either six-step recipe. For P-Image-OSS, supply the correct LoRA and both 1.0 shifts. |
| Anima Base / Aesthetic | Fixed unit-flow rational `3.0` shift, 30-50 step framework-reference recipe; schedule-only | Use `Sigmax.AnimaSigmaScheduler`; select `Base` or `Aesthetic` explicitly |
| Anima Turbo | Fixed unit-flow rational `3.0` shift, 8-12 step framework-reference recipe; schedule-only | Use `Sigmax.AnimaSigmaScheduler`; select `Turbo` explicitly |
| Wan 2.1 T2V | Source-qualified unit-flow direct-ratio shift (`5.0` official, `8.0` ComfyUI-native, `3.0` Diffusers reference), 50-step recipes | Use `Sigmax.WanSigmaScheduler`; select generation, task, source, and `None` resolution explicitly |
| Wan 2.1 I2V | Resolution-qualified official/Diffusers-reference paths: 480P `3.0` and 720P `5.0`, 40-step recipes | Use `Sigmax.WanSigmaScheduler`; select `I2V` and the actual `480P` or `720P` class |
| Wan 2.2 TI2V 5B | Native and Diffusers-reference unit-flow `5.0` shift, 50-step recipes | Use `Sigmax.WanSigmaScheduler`; select `TI2V` and the source explicitly |
| Wan 2.2 A14B T2V/I2V | Source-qualified unit-flow paths with caller-owned boundaries; native T2V/I2V `12.0`/`5.0`, Diffusers references `3.0` | Use `Sigmax.WanSigmaScheduler`; boundary output is metadata only and never routes experts |
| Wan 2.1 FLF2V 14B 720P | Official-native unit-flow `16.0` shift, 50-step recipe | Use `Sigmax.WanSigmaScheduler`; select `FLF2V`, `Official native`, and `720P` explicitly |
| Wan 2.1 VACE 1.3B / 14B | Official-native unit-flow `16.0` shift, 50-step recipes | Use `Sigmax.WanSigmaScheduler`; select the VACE model size and `Official native` explicitly |
| Wan 2.2 S2V 14B | Official-native unit-flow `3.0` shift, 40-step recipe | Use `Sigmax.WanSigmaScheduler`; select `S2V` and `Official native` explicitly |
| Wan 2.2 Animate 14B | Official-native unit-flow `5.0` shift, 20-step recipe | Use `Sigmax.WanSigmaScheduler`; select `Animate` and `Official native` explicitly |
| Wan Animate 2 Base / Distilled 14B | Official-native unit-flow `5.0` shift, 40-step Base or 10-step Distilled recipes | Use `Sigmax.WanSigmaScheduler`; select `Wan Animate 2` and the explicit Base/Distilled task |
| Wan Animate 2 Comfy optimized 14B | Framework-reference 480P `LCM + simple + 6` recipe, CFG 1.0 and unit-flow `5.0` shift, coupled to the exact Comfy-hosted model and step-distilled LoRA | Use `Sigmax.WanSigmaScheduler`; select `Animate Optimized`, `ComfyUI native`, and `480P`; 81 frames is tested chunk guidance, not a hard maximum |
| LTXV 0.9.8 / LTX-2 19B / LTX-2.3 22B | Dev token-count adaptive shift; LTX-2/LTX-2.3 distilled Stage 1/2 immutable vectors; schedule-only | Use `Sigmax.LTXSigmaScheduler`; select generation and stage explicitly |

### Profile evidence ledger

The `known_limitations` stored in a versioned profile schema are part of that profile's immutable,
fingerprinted identity. They preserve the declaration made when that profile revision was frozen;
they are not a mutable ledger of every later repository acceptance result. Current evidence is
tracked separately by the roadmap and executable test matrix.

For Krea 2, the current repository evidence includes complete Turbo/RAW golden and framework-parity
lanes, native/real-host schedule contracts, and one bounded local H4 execution/provenance lane. The
H4 scoring and threshold review were waived, so this evidence does not add a quality or profile-
promotion claim. Updating the frozen profile text would require an explicit versioned migration,
not an in-place wording correction.

The experimental `Sigmax.Krea2ConditioningRebalance` node accepts explicit RAW or Turbo
`CONDITIONING` tensors with shape `(batch, sequence, 30720)`. It preserves standard ComfyUI
metadata and performs no scheduler or model mutation. Its profiles are community-derived and
experimental; this boundary does not claim prompt adherence or image-quality improvement.

The generic advanced FlowMatch node constructs explicit schedule math only. It is experimental
and does not establish compatibility with an arbitrary model.

MiniMax H3 Base FL2VA/Ref2VA uses `steps` to count transitions and produces `steps + 1`
endpoint-inclusive video sigmas. Sigmax supplies the external video schedule. ComfyUI's H3 model
registration or an upstream `MiniMaxH3SigmaShift` supplies the model's matching video/audio
shifts and leaves audio remapping with the model.

The same node now exposes a BasicScheduler-style selector with the fixed order `h3_endpoint`,
`simple`, `sgm_uniform`, `karras`, `exponential`, `ddim_uniform`, `beta`, `normal`,
`linear_quadratic`, and `kl_optimal`. `h3_endpoint` preserves the dependency-free compatibility
path. The other nine values delegate to the installed ComfyUI scheduler using a validated,
already-shifted H3 model and are explicitly experimental. This support means that the dispatch
path is executable; it is not an official MiniMax recommendation and makes no image-quality,
speed, memory, NFE, or acceleration claim. On exact ComfyUI 0.47.0 and 0.30.0, all nine
choices matched the host's native scheduler in CPU float32 checks. Earlier exact 0.32.0 and
0.39.0 qualification is retained. The 0.39.0 source pin is
`87c32827017c50c6a629da941439015b4ad656e6` with frontend package 1.55.14 and a separate
1.57.0 frontend source and JavaScript policy check. Exact 0.47.0 uses the same AV sampling
generation identifier, `model_sampling_av_v032`, while receipts identify the actual host revision.
The native AV branch rejects unqualified host versions and the separate H3 Image sampling path.

The optional `turbo` selector exposes four source-qualified community recipes: 544p FL2VA at 4 or
8 NFE, 768p FL2VA at 4 NFE, and 544p Ref2VA at 4 NFE. The 544p recipes use video/audio shifts
`12.0`/`3.0`; the 768p recipe uses `6.0`/`3.0`. The selector constructs recipe-owned sigmas and
readiness receipts only. It does not load or patch a LoRA, attention backend, or model, and it
does not claim an official MiniMax method, quality, speed, memory, NFE, or acceleration result.

The current source tree also contains the dependency-free M5-02 sampler-state schema-v1 contract.
It represents a sampler capability declaration, scheduler/begin cursor, solver order, timestep
spacing, random-source ownership, optional per-token time, requested/effective counts, immutable
step history, lifecycle status, and exact execution-receipt binding. This is a pure portable
contract and has no production ComfyUI node.

The source tree adds internal, experimental deterministic and stochastic Flow Euler controllers
over that state contract. The deterministic path supports full, partial, interrupt-boundary, and
in-process resume probes; the stochastic path preserves the pinned Diffusers v0.39.0 expression
order and parity boundary. Both keep the Torch/Comfy adapter optional and remain model-free
contracts: they do not add a public `SAMPLER` node, replace the native `euler` workflow path,
persist latent/RNG state, or claim real-model quality or acceleration.

## Usage boundary

- Public Sigmax nodes produce sigma schedules; they do not replace the workflow's numerical
  sampler. The internal experimental M5-03 controller is not registered as a public node.
- External Sigmax sigmas must not be shifted or scheduled a second time.
- Krea 2 `Auto` selection fails closed when evidence identifies the family but not RAW versus
  Turbo.
- Checkpoint header inspection does not load weights and cannot confirm a model variant from weak
  filename or structural evidence.
- Slicing, concatenating, or resampling a schedule changes its evidence status to modified.
- Model weights must be obtained separately under their own licenses and access terms.
- Qwen Image dynamic mode requires an explicit packed image sequence length; it never falls back
  to the fixed mode when that input is absent.
- SD3 source modes are intentionally non-composable. The publisher 1.0 and ComfyUI/Diffusers 3.0
  values are separate evidence lanes, not a silent default selection.
- AuraFlow v0.2 uses one fixed model-native ratio shift. Do not apply a second shift or pass
  already-shifted sigmas to the node.
- Lumina-Image 2.0 uses one fixed model-native ratio shift. Do not apply a second shift or pass
  already-shifted sigmas to the node.
- HunyuanImage 2.1 uses one direct-ratio shift per explicit variant. The Base lane is host-compatible
  at the pinned baseline; Distilled is schedule-only and must not be presented as native host parity.
- HunyuanImage 2.1 model weights remain under Tencent's community license and are not distributed by
  Sigmax; this package does not include model code, weights, encoders, or conditioning.
- MiniMax H3 `h3_endpoint` workflows use the Sigmax external video schedule without a `MODEL`
  input. For any native choice, connect a model whose effective video/audio shifts match Base
  `12.0`/`3.0`, the selected experimental Turbo recipe or preset, or the declared `custom` video
  shift with audio `3.0`. On 0.47.0, the native Base model
  supplies those defaults. When the recipe requires different values, place `MiniMaxH3SigmaShift`
  after the final model or LoRA selection. Use a single scheduler and let the recipe determine
  the effective shifts. Missing and incompatible models are rejected. With `h3_endpoint` there is no
  `MODEL` to check, so a `custom` shift other than `12.0` needs the same value in
  `MiniMaxH3SigmaShift`; `schedule_info` records it.
- The PDD image node requires checkpoint-native H3-Image sampling for either six-step recipe. Its
  Simple option checks the 0.47.0 host output against the fixed reference vector. The eight-step
  P-Image-OSS option requires the user-selected LoRA and an explicit pair of `1.0` shifts. The
  node validates sampling ownership and records the LoRA identity as user-asserted.
- Anima applies one fixed rational `3.0` shift and rejects already-shifted composition. The node
  does not load Anima weights, run conditioning, or establish image-quality or prompt-adherence claims;
  Anima weight files remain under CircleStone Labs and applicable derivative licenses.
- Wan profiles keep ComfyUI-native, official-native, and Diffusers-reference shift ownership
  separate. A Wan 2.1 I2V resolution is mandatory, and unsupported derivatives fail closed.
  The released FLF2V, VACE, S2V, Wan 2.2 Animate, and Wan Animate 2 Base/Distilled rows are
  official-native schedule lanes only. The Comfy optimized Wan Animate 2 row is a separate
  framework-reference lane coupled to its exact model and LoRA; Sigmax supplies its external
  sigmas but does not load those weights. None of these lanes implies model execution,
  conditioning, expert routing, automatic chunking, or quality parity.
- Wan 2.2 A14B boundaries are descriptive caller-owned split metadata; Sigmax does not select high
  or low experts, load video weights, patch the model, or implement a video sampler.
- Automatic Wan 2.2 A14B expert dispatch and controlled shift/quality experiments remain outside
  the current supported schedule-only boundary.
- Wan Diffusers-reference rows document scheduler sigma/timestep construction only; they do not
  claim UniPC solver parity when consumed by an Euler sampler.
- LTX generation and stage are explicit; Dev token shifting and distilled vectors are separate
  lanes. LTX profiles do not load video weights or claim video-quality parity.
- Host E2E receipts record ComfyUI, Python, PyTorch, and runtime package versions for diagnosis;
  historical parity pins are reproducibility metadata, not a blocker for a current recommended host.

## Not currently claimed

### Qwen migration and rollback

Original Qwen saved workflows retain their legacy `Comfy Fixed` and `Diffusers Dynamic` values,
default and widget order. Selecting `Comfy Native` is an explicit migration to exponential mu 1.15.
To restore legacy behavior, select the prior mode and its original inputs; keep one external-sigma
source and remove any extra time-shift patch. Qwen 2.1 uses a separate node/profile identity. Before
removing that node or rolling back this extension, replace its schedule connection with a supported
upstream 2.1 schedule and save the workflow; old Sigmax versions cannot deserialize the new node ID.
The three Qwen examples are model-free schedule construction resources, indexed separately from
the 34 frozen predecessor workflows. Their presence does not establish model or image-quality parity.

### Evidence boundaries

- General real-model GPU compatibility or image-quality parity. One bounded local Krea 2 H4
  execution/provenance lane completed, but blind scoring and threshold review were explicitly
  waived, so it does not support a quality or profile-promotion claim.
- Executed model-backed stochastic sampling, persisted latent/RNG state, host interruption
  plumbing, or cross-process resume. M5-03/M5-04 prove only model-free state/controller and
  Diffusers-expression parity boundaries over supplied state.
- General partial-denoise execution or advanced model-patch compatibility beyond the explicitly
  documented MiniMax H3 host workflow.
- Automatic compatibility with unlisted model families.
- Guaranteed compatibility with every future ComfyUI release.
- AuraFlow v0.1/v0.3, PonyFlow, unsupported Wan derivatives (including Fun-Control and community
  finetunes), or real-model image-quality parity.

If a workflow falls outside these boundaries, treat it as unvalidated rather than silently
substituting another profile or schedule.
