# Model Implementation Guide

This guide defines the engineering and architectural conventions for adding or refactoring model packages under `ofoldx/models/`.
The goal is to expose a uniform, predictable OFoldX API across all biomolecular structure-prediction, design, scoring, docking, and ensemble-generation models, matching MultiMolecule's implementation bar while accommodating OFoldX's multi-file package layout (`config.py`, `model.py`, `processor.py`, `pipeline.py`, `convert.py`, `objective.py`, `training.py`, `README.md`).

Most models originate from external research repositories, but upstream code layout, naming quirks, precision hacks, and vocabulary tables must never dictate downstream OFoldX code structure or public APIs.

## Core Principles

- Ship all model implementations and documentation under OFoldX's AGPL-3.0-or-later license header with `from __future__ import annotations`.
- Preserve exact checkpoint mathematical semantics and repository `state_dict` compatibility while rewriting model code in clean OFoldX style.
- Compose genuinely general architectural layers and stateless operators from `ofoldx.modules` and `ofoldx.functions` instead of re-implementing local duplicates inside `model.py`.
- Keep upstream checkpoint quirks, parameter key names, tensor transposes, and vocabulary remapping inside `convert.py`; runtime model code operates strictly on canonical `ofoldx.data.tokenization.TOKENS` (72 classes) and `ofoldx.chemistry` / `ofoldx.data` structures.
- Maintain strict sibling consistency: models in the same architectural series (for example, `alphafold3` / `openfold3` / `mol1` / `protenix` / `ofold` / `ofoldna` / `opendde1` / `opendde2`; `boltz1` / `boltz2` / `boltzgen`; `rosettafold2` / `rosettafoldna` / `rosettafoldaa`; `rfdiffusion` / `rfdiffusionaa` / `rfdiffusion2`; `proteinmpnn` / `ligandmpnn` / `membranempnn` / `nampnn` / `mpnn_packer`; `bioemu` / `bioemu2`; `rosettafold3` / `rfdiffusion3`) must share identical file organization, class ordering, naming conventions, and shared module usage so name-normalized `diff` isolates only genuine architectural differences.
- Trust user-provided numerical precision end-to-end: never babysit or override floating-point dtypes in `convert.py`, `model.py`, `processor.py`, or `pipeline.py`, while preserving explicit `torch.autocast(..., enabled=False)` boundaries around architecturally sensitive coordinate-diffusion and rigid-frame blocks.
- Prefer small, explicit `nn.Module` classes with readable `forward` methods over opaque wrappers or deeply nested helper closures.

## Boundary Between `ofoldx.modules` And Model Series

Following the lessons of Hugging Face `transformers`, `diffusers`, and `multimolecule`:

- `ofoldx.modules` and `ofoldx.functions` hold **only genuinely general, multi-family building blocks** — standard architectural primitives whose mathematical contract is independent of any single research repository or model series:
  - Representation trunks and pair/MSA primitives: `PairformerStack`, `PairformerBlock`, `EvoformerPairBlock`, `TriangleMultiplication`, `TriangleAttention`, `BiasedAxialAttention`, `BiasedUntiedAxialAttention`, `AxialMsaRowAttentionWithBias`, `AxialMsaColumnAttention`, `OuterProductMean`, `PostProjectionOuterProductMean`, `MsaModule`.
  - Attention, feed-forward, transition, and normalization layers: `MultiheadAttention`, `PairBiasedSelfAttention`, `FeedForward`, `SwiGluFeedForward`, `Transition`, `ConditionedTransition`, `FeedForwardTransition`, `LayerNorm`, `AdaptiveLayerNorm`, `StructuredDropout`, `AxialDropout`.
  - Atom/token windowing, diffusion, equivariant, and general readout modules: `AtomConditioner`, `AtomToTokenMean`, `TokenToAtomBroadcast`, `LocalAtomWindowing`, `ClampedLocalAtomWindowing`, `CoordinateDenoiser`, `EdmPreconditioner`, `CoordinateEdmSampler`, `Se3Transformer`, `Gvp`, `Irreps` / `TensorProduct`, `MpnnEncoderBlock` / `MpnnDecoderBlock`, `DistogramHead`, `ConfidenceHead`.
- **Same-series variants do NOT belong in `ofoldx.modules` and must NOT couple sibling packages through cross-package inheritance**:
  - Do not place series-specific input embedders, series-specific residue frame tables, or series-specific NCHW auxiliary heads inside `ofoldx/modules/`, and do not create `_shared` subpackages under `ofoldx/models/`.
  - Do not subclass one model family's `Model` from another sibling package's `Model` (for example, `MembraneMpnnModel` must not inherit from `ProteinMpnnModel`). Cross-sibling inheritance creates fragile coupling when one sibling evolves.
  - Instead, each model package owns a self-contained, readable `model.py` composed from general `ofoldx.modules` primitives, written with **identical class ordering, attribute naming, method signatures, and control flow** across siblings in the series so running a name-normalized `diff` (`FamilyA` -> `FamilyX`, `FamilyB` -> `FamilyX`) yields near-zero noise outside real architectural differences.
- Multi-model composite workflows (such as backbone generation + sequence design + structure scoring, e.g. `bindcraft`, `rfantibody`, `ProteinMpnnDesignAndPackPipeline`) must compose registered child models/pipelines or general `ofoldx.modules` blocks rather than copy-pasting thousands of lines of duplicate `FeedForward` / `Attention` / `TriangleMultiplication` re-implementations.

## Numerical Precision And Autocast Discipline

Never babysit or second-guess the user's chosen numerical precision:

- **In `convert.py`**:
  - Preserve the source checkpoint's floating-point tensor dtypes verbatim. Never explicitly cast checkpoint weights or buffers with `.float()`, `.double()`, `.bfloat16()`, `.half()`, or `dtype=torch.float32`.
  - When synthesizing derived conversion tensors (such as vocabulary projection matrices or fused bias vectors), derive `dtype` from the corresponding source checkpoint tensor rather than hardcoding `torch.float32` or `torch.float64`.
  - Never reject a valid floating-point checkpoint tensor simply because its floating `dtype` differs from the default `torch.float32` dtype of a meta-device `Model(Config())`; `load_state_dict(..., strict=True, assign=True)` preserves the checkpoint's exact dtype, and `load_model(..., dtype=...)` / `model.to(dtype=...)` applies user-requested casts explicitly.
- **In `model.py`, `processor.py`, and `pipeline.py`**:
  - Never secretly cast user floating-point activations or weights to another precision (no hidden `query.bfloat16()`, `self.esm.half()`, `source = source.float()`, `.double()`, `single.to(dtype=confidence_dtype)`, `token_embedding.to(dtype=trunk_dtype)`, or `mixed_trunk` / `mixed_confidence` dtype-juggling wrappers).
  - Never secretly turn on lower-precision autocast (`with torch.autocast(..., dtype=torch.bfloat16):`) inside model blocks when the caller did not enable autocast.
  - When creating floating-point tensors from integer indices, boolean masks, or config constants during execution (`F.one_hot(...)`, mask indicators, noise schedules, zero initializers), always derive `dtype` from the active floating activation/parameter tensor (or `self.dtype` in `Processor`) rather than hardcoding `torch.float32`.
  - **Preserve architectural `autocast(..., enabled=False)` boundaries**: blocks whose mathematical formulation requires disabling ambient low-precision AMP — specifically coordinate-diffusion denoisers/samplers in AF3-class and EDM/DDPM/flow architectures, SE(3) rigid-frame / quaternion updates, and running-moment EMA buffers — must retain `with torch.autocast(device_type=..., enabled=False):`. For linear-algebra kernels that PyTorch/CUDA LAPACK does not implement in half/bfloat16 (`torch.linalg.svd`, `eigh`, `qr`, `inv`), promote only the linalg call input via `torch.promote_types(x.dtype, torch.float32)` and cast the result back to `x.dtype` immediately.

## Provenance And Licensing

- Record upstream paper citations, checkpoint provenance, and non-code asset provenance in `README.md` and `convert.py`.
- Do not copy upstream source code, upstream chemical constant tables (such as `_ChemicalData`, `NBTYPES`, `NHEAVYPROT`, `ljlk_parameters`, `aa2long`, `num2aa`), or upstream license headers into runtime model files.
- If the upstream paper, code, and released checkpoint disagree, match the released checkpoint behavior and document the discrepancy concisely.

## Package File Layout

Each model family lives in `ofoldx/models/<family>/` with a consistent file division:

- `config.py`: `chanfig.Config` subclasses (`<Family>Config`, `<Family>ProcessorConfig`, and focused sub-configs) plus `validate()` checks. Never place static JSON blobs inside `ofoldx/models/<family>/` (reference assets belong in `ofoldx/reference/`).
- `model.py`: `<Family>Model(Model)` class(es), genuinely family-specific `nn.Module` blocks, minimal module-private helpers, and `<Family>Input` / `<Family>*Target` / `<Family>*Output` tensor containers.
- `processor.py`: `<Family>Processor(Processor)` implementing `prepare_input`, optional `prepare_target`, `from_model` (when model config alters input layout), and `validate_model_input_layout`.
- `pipeline.py`: `<Family>Pipeline` (and composite task pipelines) binding `Processor`, `Model`, and scientific postprocessing.
- `convert.py`: Checkpoint conversion (`convert_<family>_checkpoint`, `convert_<family>_model`, `translate_<family>_state`, `main`). Prefix internal rule/key helpers with `_` so module-level public exports remain minimal and uniform.
- `objective.py` and `training.py` (when training supervision is supported): task loss modules/functions and `TrainingSpec` / batch-collation helpers.
- `README.md`: Model card and usage documentation consumed by `docs/gen_pages.py`.
- `__init__.py`: Explicit `__all__` exporting public `Config`, `Model`, `Processor`, `Pipeline`, `Input`, `Target`, `Output`, `TemplateFeatures`, and `Loss` symbols, alongside `MODELS.register(...)` and `PIPELINES.register(...)`.

## Configuration

- Inherit model and processor configs from `chanfig.Config` (reusing shared blocks in `ofoldx.models.config` such as `InputEmbeddingsConfig`, `DenoiserConfig`, `DistogramConfig`, and `SamplerConfig` where applicable).
- Validate architectural invariants (divisibility of hidden widths by attention head counts, positive block/step counts, matching cross-block dimensions, supported enum strings) in `validate(self) -> None` using `fail("value_invalid", RequestRef(...))`.
- Keep config attribute names explicit and aligned across sibling families (`single_size`, `pair_size`, `msa_size`, `hidden_size`, `num_blocks`, `num_attention_heads`, `head_size`, `expansion`, `dropout`, `num_recycles`).

## Naming

- Name public model classes `<Family>Model` (or `<Family><Variant>Model` when multiple distinct architectures share a family package).
- Name major architectural submodules consistently across families:
  - `<Family>InputEmbeddings`, `<Family>TemplateEmbedder`, `<Family>MsaTrunk` / `<Family>MsaEmbeddings`, `<Family>RecyclingEmbeddings`
  - `<Family>Trunk`, `<Family>Encoder`, `<Family>Decoder`, `<Family>CoordinateDenoiser`
  - `<Family>*Stack` for homogeneous `nn.ModuleList` containers (`self.blocks = nn.ModuleList(...)`)
  - `<Family>*Block` for repeated residual units
  - `<Family>ConfidenceHead`, `<Family>DistogramHead`, `<Family>*Head` for prediction heads
- Use clear, unabbreviated attribute names (`input_norm`, `output_norm`, `query_projection`, `key_projection`, `value_projection`, `gate_projection`, `output_projection`, `pair_bias_projection`, `transition`, `triangle_multiplication_outgoing`, `triangle_multiplication_incoming`, `triangle_attention_starting_node`, `triangle_attention_ending_node`).
- Avoid upstream abbreviations (`ib_res`, `iL`, `iU`, `nbox`, `pairnew`, `countnew`, `seqsep`, `aa_emb`, `templ`, `xyz_t`) in module attributes, method signatures, and local variables.
- When refactoring an existing model with published OFoldX checkpoints (`oteam/*`), keep serialized `state_dict` parameter paths aligned with `convert.py` (updating `convert.py` only when canonicalizing unpublished or internal-only keys).

## Code Organization In `model.py`

Order definitions top-to-bottom by execution order:

1. Public `<Family>Model` class(es) (with any shared private family base class `_<Family>BaseModel` immediately preceding its subclasses).
2. Top-level internal trunk, denoiser, or composite module classes.
3. Input, MSA, recycling, and template embedding modules.
4. Main encoder, decoder, or stack modules.
5. Repeated block / layer modules.
6. Family-specific attention, geometric, or conditioning submodules (only when not covered by `ofoldx.modules`).
7. Output and confidence heads.
8. Module-local helper functions (`_*` private helpers and documented family scoring helpers).
9. Data containers (`@tensorclass` `Input` / `Target` / `TemplateFeatures` and `TensorCollection` `Output` / `SamplingOutput` classes) — always placed at the bottom of `model.py`, never interleaved between `nn.Module` classes.

Within every `nn.Module.__init__`, define child modules in the exact order they are called in `forward`.

## Public `Model` Interface, Initialization, And Checkpointing

- Every concrete `Model` subclass must implement `forward(...)` (never leave `nn.Module.forward` unimplemented) and return a typed `TensorCollection` / `@tensorclass` container (never a raw `Tensor` or untyped `dict`).
  - Diffusion / coordinate-denoising models expose `forward(...)` (training or differentiable denoising pass), `sample(...)` (`@torch.inference_mode()`), and `denoise(...)` where explicit step denoising is part of the family contract.
  - Sequence design / inverse-folding / side-chain packing models expose `forward(...)` (differentiable teacher-forced / scoring pass) and `sample(...)` / `design(...)` / `score(...)` as appropriate to the family task.
- Call `self.post_init()` at the end of every root `Model.__init__`.
- Consolidate custom weight initialization inside `Model.initialize_parameters(self) -> None` (or shared `ofoldx.modules` constructors). Avoid scattering `nn.init.*` calls inline inside block `__init__` methods or adding redundant `reset_parameters()` methods on model-local blocks.
- Register deterministic tensors computable from `config` (distance bin edges, ideal residue frames, masks, token lookup tables) via `register_buffer(..., persistent=False)`, handling `meta`-device construction cleanly so `with torch.device("meta"): Model(Config())` always succeeds.
- Support activation checkpointing on repeated block stacks (`self.gradient_checkpointing = False`, `_gradient_checkpointing_func: Callable[..., Any]`), executing `_gradient_checkpointing_func(block.__call__, ...)` only when `self.gradient_checkpointing and self.training and torch.is_grad_enabled()` so `model.gradient_checkpointing_enable()` works uniformly.
- Thread `backend` to backend-aware `ofoldx.modules` and `ofoldx.functions` operators so `model.set_backend(...)` propagates cleanly.

## Shared Modules And Native `NestedTensor` Discipline

- Never duplicate shared layers (`LayerNorm`, `AdaptiveLayerNorm`, `FeedForward`, `SwiGluFeedForward`, `FeedForwardTransition`, `Transition`, `ConditionedTransition`, `TriangleMultiplication`, `TriangleAttention`, `BiasedAxialAttention`, `OuterProductMean`, `PostProjectionOuterProductMean`, `PairformerStack`, `EvoformerPairBlock`, `AtomToTokenMean`, `TokenToAtomBroadcast`, `LocalAtomWindowing`, `ClampedLocalAtomWindowing`, `EdmPreconditioner`, `CoordinateEdmSampler`, `Se3Transformer`, `DistogramHead`, `ConfidenceHead`) inside `model.py`.
- Variable-length batches collated via `ofoldx.models.training.collate` pass `danling.NestedTensor` directly into `Model` methods. Keep `NestedTensor` execution native end-to-end:
  - Never materialize padded dense tensors via `.tensor` inside `NestedTensor` execution paths or fall back to zero-padded `(B, L_max, L_max, C)` intermediates.
  - Avoid per-sample or per-template Python loops over `NestedTensor` elements in tensor compute paths; operate directly on `NestedTensor` or vectorized packed `.values()` / `packed_offsets()` / `packed_batch_indices()`.
  - Use `.unflatten(-1, ...)` and `.flatten(-2)` instead of `.reshape(batch_size, num_tokens, ...)` on ragged tensors, and `torch.zeros_like(...)` / `torch.ones_like(pair[..., 0], dtype=torch.bool)` instead of `pair.new_ones(pair.shape[:-1])`.
  - Do not invent model-private ragged metadata frameworks (`_TokenLayout`, `_flat_batch_metadata`, `_pair_nodes`) inside individual `model.py` files; rely on `NestedTensor`-native shared modules and `ofoldx.functions.batch` helpers (`repeat_batch`, `flatten_batch`, `unflatten_batch`, `nested_gather`, `nested_like`).

## Testing And Doctests

Keep model-package tests minimal, readable, and usage-oriented — practice beats purity (Zen of Python):

- **Scope**: This section applies to model packages under `ofoldx/models/`. Tests for shared `ofoldx.modules` / `ofoldx.functions` operators follow the conventions of those packages and are not governed by this model guide.
- **Model test organization**: Model-package tests live under `tests/models/<family>/` and map to the public model-package behavior they exercise; not every module needs a dedicated test file.
- **Doctests as living examples**: Use concise `Examples:` doctests (`>>>`) in public docstrings to demonstrate and verify canonical usage without extra test files.
- **Usage over implementation**: Test public model behavior and user-facing workflows (config construction, meta-device initialization, forward/sample contracts, dtype preservation, ragged batch usage) rather than private helpers, internal attribute layouts, or defensive edge-case permutations.
- **Structure and naming**: Group related checks with `Test*` classes, `conftest.py` fixtures, and `@pytest.mark.parametrize`. Keep test names short (typically at most five words after `test_`); a longer name usually indicates testing excessive implementation detail.
- **No cross-backend or `NestedTensor`-vs-dense parity suites**: Do not write `"eager"` vs `"oops"` backend comparisons or `NestedTensor` vs padded-dense parity tests inside OFoldX; operator backends (`oops`) and ragged tensor containers (`danling`) own and test those guarantees themselves. Model tests may exercise a ragged `NestedTensor` input to verify a model-facing contract, without comparing it to a dense implementation.

## Static Quality And Review Checklist

- `with torch.device("meta"): Model(Config())` succeeds for every registered architecture and config variant.
- Sibling models in the same series produce a minimal name-normalized `diff` limited to true architectural differences, without cross-sibling inheritance or series-specific `ofoldx.modules` pollution.
- Models, processors, pipelines, and converters preserve caller/checkpoint dtypes without hidden floating-point casts or forced low-precision autocast.
- `NestedTensor` ragged batches (`B >= 2`, `L_0 != L_1`) match single-sample execution without padded fallbacks or Python sample loops.
- `model.gradient_checkpointing_enable()` succeeds on models with repeated stacks and remains inactive in `.eval()` mode.
- Every registered buffer in `nn.Module` has an explicit class-level type annotation (`buffer_name: Tensor`), `@tensorclass` fields place non-default fields before default fields, and both `flake8` and `mypy` pass with zero errors on all touched files.
- `docs/gen_pages.py` and `tests/docs/test_gen_pages.py` pass without broken API references or unexpected public exports.
