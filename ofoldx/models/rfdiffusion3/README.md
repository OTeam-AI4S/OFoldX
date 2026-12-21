---
tags:
  - Biology
  - Protein Design
  - All-Atom Design
  - Diffusion
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RFdiffusion3

Unofficial OFoldX implementation of the RFdiffusion3 all-atom diffusion model for de novo biomolecular structure and sequence design.

## Disclaimer

This is an UNOFFICIAL implementation of the [Atomic functional site scaffolding in biopolymers with RFdiffusion3](https://doi.org/10.1126/science.aeh2982) by Jasper Butcher, Rohith Krishna, Raktim Mitra, Seth M. Woodbury, Donghyo Kim, Rafael I. Brent, Yanjing Li, and Nathaniel Corley.

The OFFICIAL repository of RFdiffusion3 is at [RosettaCommons/Foundry](https://github.com/RosettaCommons/Foundry), under `models/rfd3` at commit `9bb95da2defaf4c690d18b5e710d59fb17ae1f1b`.

**The team releasing RFdiffusion3 did not write this model card for this model so this model card has been written by the OFoldX team.**

> [!WARNING]
> Numerical parity with the released upstream checkpoint has not been independently verified across the full feature matrix. Treat converted weights and generated designs as a research implementation and validate against upstream Foundry before production use.

## Model Details

RFdiffusion3 combines an atom-and-token feature initializer with a compact all-atom diffusion network, sparse pair-biased local attention, EDM/AF3 reverse-diffusion sampling, motif and partial-diffusion controls, symmetry projection, and optional classifier-free guidance.
The model predicts denoised atom coordinates together with sequence logits and sequence indices, supporting protein, RNA, DNA, ligand, atomized, and mixed-system design, motif scaffolding, unindexed guideposts, point-group symmetry, covalent bond conditioning, length sampling, cyclic-chain positional encoding, and partial diffusion. The processor uses the dense atom14 association scheme and virtual-atom padding for diffused protein tokens, variable per-token heavy-atom slots for fixed motifs, nucleic acids, ligands, and both non-polymer and non-standard polymer atomized tokens, validity and topology masks, unindexing pair masks and motif breakpoints, and non-protein-only shared-conformer reference features. Token-bond features include only known covalent edges. The OFoldX pipeline wraps the processor and model sampling APIs to prepare placements, sample candidates, and decode generated coordinates back onto the realized target.

Input preparation exposes model-semantic conditioning features: residue/atom-level hotspots, pLDDT enhancement, non-loopy conditioning, cyclic-chain positional encoding, unindexed guideposts, token bonds, partial diffusion, and classifier-free guidance over RASA/H-bond/hotspot feature channels. RASA, donor, and acceptor channels carry explicit zero defaults when annotations are absent. Dense pair-biased attention and SwiGLU transitions use the shared `ofoldx.functions.backend` dispatch (`eager`, `sdpa`, `oops`, and `auto` selection); indexed sparse attention is ordinary PyTorch tensor orchestration over the same shared transition/feed-forward modules. No model-local fused kernels or custom batching modules are included.

The model input token features and output sequence head use the OFoldX canonical 72 token classes of `ofoldx.data.tokenization.TOKENS`. Preparation emits canonical sequence one-hot features directly (masked or generated sequence positions use the canonical `<mask>` class), and checkpoint conversion translates the 32-class AF3 sequence-head logits and `residue_type_features` token projection onto those canonical classes. Upstream AF3 sequence masking allows 30 classes (20 standard amino acids, the four standard RNA and DNA bases, and the unknown `RNA_N`/`DNA_N` classes) while disallowing unknown protein `UNK`/`X` and the `<G>` gap. OFoldX deliberately uses a 28-class canonical sequence mask excluding both unknown nucleotide classes; converter aliases map upstream `UNK -> X` and `<G> -> <mask>`, and source mask entries for `RNA_N`/`DNA_N` are mapped to `False` before checking equality with the canonical mask.

Pairformer blocks operate directly in the active model dtype instead of applying hidden autocast.

Classifier-free guidance validates `sampler.guidance_features` against the canonical input feature schema and rejects `use_classifier_free_guidance=True` when `sampler.kind="symmetry"` because the symmetry sampler does not implement classifier-free guidance.

Templates, secondary structure, block adjacency, secondary-structure overrides, and guidance potentials are not represented by upstream RFdiffusion3 9bb95da and are therefore rejected explicitly by the processor with `model_capacity` (or `value_invalid` for more than one template) rather than silently ignored. Residue hotspots, cyclic-chain positional encoding, pLDDT enhancement, non-loopy conditioning, and unindexed guideposts are accepted and lowered to canonical features.

Architecture and preparation defaults are defined by [`RfDiffusion3Config`][ofoldx.models.rfdiffusion3.RfDiffusion3Config], [`RfDiffusion3ProcessorConfig`][ofoldx.models.rfdiffusion3.RfDiffusion3ProcessorConfig], [`RFDIFFUSION3_LAYOUT`][ofoldx.models.rfdiffusion3.RFDIFFUSION3_LAYOUT], [`RFDIFFUSION3_GATING`][ofoldx.models.rfdiffusion3.RFDIFFUSION3_GATING], and [`RFDIFFUSION3_RESIDUE_SLOTS`][ofoldx.models.rfdiffusion3.RFDIFFUSION3_RESIDUE_SLOTS]. Internal module classes keep the RFdiffusion family convention of descriptive `RfDiffusion3*` wrappers around the checkpoint-compatible initializer, diffusion module, transformer, decoder, and sampler stacks.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

One architecture variant is exposed under the `rfdiffusion3` model family.

### Model Specification

| Pairformer Blocks | Denoiser Pairformer Blocks | Diffusion Transformer Blocks | Atom Encoder Blocks | Atom Decoder Blocks | Single Size | Pair Size | Atom Size | Atom Pair Size | Sampling Steps (edm default) | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | -------------------------- | ---------------------------- | ------------------- | ------------------- | ----------- | --------- | --------- | -------------- | ---------------------------- | ------------------ | --------- | -------- |
| 2                 | 2                          | 18                           | 3                   | 3                   | 384         | 128       | 128       | 16             | 100                          | 168.086            | 0.695     | 0.347    |

The parameters column reports total parameters, including the non-trainable frozen Fourier time-embedding parameters: `168,086,138` total parameters (`168.086M`) and `168,085,114` trainable parameters (`168.085M`). FLOPs and MACs are single-forward estimates for a three-residue tripeptide with one non-recycled denoising pass (`num_recycles=0`; the default configuration uses `num_recycles=2`), measured with `count_parameters`, `calculate_flops`, and `calculate_macs`; the utility hooks do not explicitly count raw attention/einsum/fused SwiGLU internals. Symmetry sampler configuration defaults match upstream `symmetry.yaml` (`num_sampling_steps=200`, `initial_stochasticity=0.6`); base EDM defaults are `100` and `0.8`. Shared `ofoldx.functions.backend` selection (`model.set_backend(...)`) controls dense attention and transition providers, and no custom model-local kernel files are used.

### Links

- **Code**: [RFdiffusion3 model directory](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfdiffusion3)
- **Paper**: [Atomic functional site scaffolding in biopolymers with RFdiffusion3](https://doi.org/10.1126/science.aeh2982)
- **Developed by**: Jasper Butcher, Rohith Krishna, Raktim Mitra, Seth M. Woodbury, Donghyo Kim, Rafael I. Brent, Yanjing Li, Nathaniel Corley, Andrew Favor, Anqi Chen, Paul T. Kim, Jonathan Funk, Gabriela Bastidas Reinoso, Kejia Wu, Aiko Muraishi, Helen E. Eisenach, Saman Salike, Simon Mathis, Tuscan Rock Thompson, Antonia Ruder, Enisha Sehgal, Andrew Kubaney, Jie Chen, Yuliya Politanska, Brian Coventry, Odin Zhang, Florence J. Hardy, Bo Qiang, Kieran Didi, Maxwell Kazman, Lars L. Schaaf, Frank DiMaio, and David Baker
- **Model type**: All-atom diffusion model for biomolecular structure and sequence design
- **Original Repository**: [RosettaCommons/Foundry](https://github.com/RosettaCommons/Foundry)

The OFoldX implementation is an idiomatic typed PyTorch reimplementation of RFdiffusion3 adapted to OFoldX model, preparation, and design-result contracts. Diffused protein tokens use upstream atom14 association slots with virtual-atom padding; fixed motif tokens and non-protein components retain their observed/variable atom slots, and atomized ligand components contribute one token per atom. Unindexed guideposts form a suffix of the realized target, carry atom/token unindexed masks and motif breakpoints, and are removed from classifier-free guidance reference features.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### All-Atom Structure and Sequence Design

Run all-atom design through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("design", model="./rfdiffusion3")
result = pipeline(protein, num_candidates=2)
design = result.best
print(design.structure)
```

[`RfDiffusion3Pipeline`][ofoldx.models.rfdiffusion3.RfDiffusion3Pipeline] returns an [`RfDiffusion3DesignResult`][ofoldx.models.rfdiffusion3.RfDiffusion3DesignResult] whose [`RfDiffusion3DesignCandidate`][ofoldx.models.rfdiffusion3.RfDiffusion3DesignCandidate] entries contain:

- `structure`: decoded all-atom coordinates on the prepared target. Fixed motifs retain their input coordinates and evidence; regenerated atoms carry generated evidence.
- `sequence_indices`: sampled canonical token-class indices per token (indices into `ofoldx.data.tokenization.TOKENS`).
- `scores["mean_sequence_probability"]`: mean maximum sequence probability on the `0--1` scale.
- `metrics["sequence_probability"]`: per-token sequence probability when token correspondence is available.
- `placement_map`: placement correspondence for the realized candidate.
- `trajectory`: optional stacked sampling trajectory tensors when `return_trajectory=True`.

Use motif, unindex guidepost, inpaint, symmetry, bond, length, partial-diffusion (`partial_t` in angstroms), cyclic-chain, hotspot, pLDDT-enhanced, and non-loopy controls to tailor designs. Unindexed guideposts are selected from source components with `unindex=PositionSelection(...)` or a sequence of component references/author-address strings, with optional `unindex_breaks` to control which guideposts share relative-position context; guidepost rows are appended after the realization and isolated from indexed positions by `unindexing_pair_mask`. [`RfDiffusion3PointGroupSymmetry`][ofoldx.models.rfdiffusion3.RfDiffusion3PointGroupSymmetry] declares a supported point group for symmetric outputs. Templates, secondary structure, block adjacency, secondary-structure overrides, and guidance potentials are explicitly unsupported and fail with `model_capacity` (or `value_invalid` for more than one template) when supplied.

Motif and receptor placements can be built directly with [`RfDiffusion3Placements`][ofoldx.models.rfdiffusion3.RfDiffusion3Placements] and existing spans, or parsed from the contig grammar with [`from_contig_string`][ofoldx.models.rfdiffusion3.from_contig_string] and serialized with [`to_contig_string`][ofoldx.models.rfdiffusion3.to_contig_string]. Contig fragments address source residues by author numbering: supply a structure that carries known author numbering (for example read from mmCIF/PDB or normalized with `ofoldx.io.assign_author_identifiers`) or pass an explicit `author_numbering` mapping.

```python
from ofoldx.io import assign_author_identifiers
from ofoldx.models.rfdiffusion3 import from_contig_string

numbered = assign_author_identifiers(target)  # target read from mmCIF/PDB or built from a recipe
placement = from_contig_string("8-8/A1-12", source=numbered)
result = pipeline(numbered, placement=placement, num_candidates=2)
```

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs. The model is [`RfDiffusion3Model`][ofoldx.models.rfdiffusion3.RfDiffusion3Model], the processor is [`RfDiffusion3Processor`][ofoldx.models.rfdiffusion3.RfDiffusion3Processor], raw tensors are carried by [`RfDiffusion3Input`][ofoldx.models.rfdiffusion3.RfDiffusion3Input] and [`RfDiffusion3Output`][ofoldx.models.rfdiffusion3.RfDiffusion3Output], sampling returns an [`RfDiffusion3SamplingOutput`][ofoldx.models.rfdiffusion3.RfDiffusion3SamplingOutput], and [`RfDiffusion3PipelineInput`][ofoldx.models.rfdiffusion3.RfDiffusion3PipelineInput] carries the source, design controls, and random stream of one request.

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.rfdiffusion3 import RfDiffusion3Pipeline, RfDiffusion3Processor
from ofoldx.models.rfdiffusion3.convert import convert_rfdiffusion3_model

model = convert_rfdiffusion3_model("rfdiffusion3.pt")
processor = RfDiffusion3Processor.from_model(model)
pipeline = RfDiffusion3Pipeline(model=model, processor=processor)

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
prepared = processor.prepare_input(protein)
with torch.inference_mode():
    denoised = model(prepared.features)
    sample = model.sample(prepared.features, num_samples=1)
result = pipeline.design(protein, num_candidates=1)
```

[`RfDiffusion3Processor`][ofoldx.models.rfdiffusion3.RfDiffusion3Processor] builds a typed [`RfDiffusion3Input`][ofoldx.models.rfdiffusion3.RfDiffusion3Input] from the shared canonical all-atom layout for protein, RNA, DNA, ligand, and atomized components, reference coordinates, elements, charges, and masks, motif and inpainting masks, canonical residue-type features, token bonds, partial-diffusion timesteps, and public symmetry rotation and translation tensors. Its [`RfDiffusion3ProcessorConfig`][ofoldx.models.rfdiffusion3.RfDiffusion3ProcessorConfig] bounds the atom-name, element, and RASA feature widths, carries the reference-conformer embedding `seed` (overridable with the processor constructor `seed=` argument), and is derived from the model configuration by `from_model`. Setting `diffusion_module.num_recycles=0` runs a single non-recycled denoising pass for reduced configurations.

Prepared features are ordinary batched tensors with a leading example axis `B` and `RfDiffusion3Input.batch_size == [1]`: atom features start with `(B, L)` (fixed-motif slots are compacted and absent slots are excluded), token features start with `(B, I)`, pair features have shape `(B, I, I)`, `noisy_coordinates` has shape `(B, D, L, 3)` with `D = 1`, and `timestep` has shape `(B, D)` in floating-point dtype. Features include explicit `atom_mask`, `token_mask`, `slot_valid`, `representative_atom`, `atom_slots`, `atom_slot_inverse`, `unindexing_pair_mask`, `is_motif_atom_unindexed_motif_breakpoint`, `partial_t`, and `cyclic_asym_ids`; validity masks are ordinary model inputs. Equal-shaped examples stack into dense batches with `torch.cat`/`torch.stack`; variable-length examples are collated with `ofoldx.models.training.collate` into batch-first `NestedTensor` fields using the field ragged-axis metadata. `forward` and `sample` consume typed input fields directly and operate natively on these `(B, ...)` dense or batch-first `NestedTensor`/packed fields without a dense padding/unpadding bridge: one denoising pass or rollout is shared by all examples and diffusion samples, invalid slots are masked, and outputs preserve dense or nested layout together with `batch_size` metadata. `RfDiffusion3Model.sample` exposes diffusion samples on axis `D` (`(B, D, L, 3)`), stores batch-first trajectories `(B, T, D, L, 3)` and timesteps `(B, T)`, and accepts an optional random `generator` consumed directly in packed token order. Reference features follow non-protein-only conformer semantics: protein `reference_mask`, `reference_elements`, `reference_charges`, `reference_positions`, and `reference_positions_ground_truth` stay zero, while visible non-protein sequence atoms receive shared reference-conformer elements, charges, component-centred positions, and a boolean mask for every referenced slot, including partial, inpainted, and missing-conformer ligand atoms; missing conformers are embedded deterministically with the processor `seed`. Features and diffusion schedules follow the active model dtype after `pipeline.to(dtype=...)` or model `.to(dtype)` without promoting activations to float32. Sampling temporarily restores evaluation mode and the caller's training flags, supports `return_trajectory=True`, and consumes the supplied `generator` directly; CFG with scale 1 is handled as a no-op and unindexed atom/token suffixes are invalidated in the CFG reference features while cyclic IDs are preserved. `RfDiffusion3Pipeline.forward` samples the prepared target with `num_samples=num_candidates` and decodes each sample index onto the prepared target. `timestep` defaults to `0.0` and partial diffusion noise is specified in angstroms with `partial_t`.

```python
from ofoldx.models.rfdiffusion3 import RfDiffusion3Pipeline, RfDiffusion3Processor

processor = RfDiffusion3Processor.from_model(model)
pipeline = RfDiffusion3Pipeline(model=model, processor=processor)
features = processor.prepare_input(polymer_sequence("AC", MonomerType.PROTEIN)).features
with torch.inference_mode():
    denoised = model(features)                    # coordinates: (B=1, D=1, L, 3)
    samples = model.sample(features, num_samples=2)  # coordinates: (B=1, D=2, L, 3)
result = pipeline.design(polymer_sequence("AC", MonomerType.PROTEIN), num_candidates=2)
```

#### Checkpoint Conversion

Convert an RFdiffusion3 checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rfdiffusion3.convert \
  --checkpoint_path rfdiffusion3.pt \
  --output_dir rfdiffusion3
```

Conversion validates every source and target tensor, requires exact integer/boolean dtypes, and preserves the checkpoint's exact floating-point dtype and values: loading uses `assign=True` so the model adopts the source precision without silent casts.

## Training Details

RFdiffusion3 is an all-atom diffusion model trained for biomolecular structure and sequence design across proteins, nucleic acids, and small molecules.

### Training Data

RFdiffusion3 trains on PDB structures deposited through December 2024 using AtomWorks chain-like (`pn_units`) and interacting-chain (`interfaces`) datasets, sampled about 20% and 80% respectively and totaling about 6.95 million examples.
It supplements PDB data with about 7.60 million AlphaFold2 monomer distillation structures, 585,000 interdomain distillation examples, 38,300 DNA-complex distillation structures, 27,100 protein–DNA interfaces, and 16,400 free DNA structures built with DeepDNAshape and X3DNA, plus RosettaFold3-predicted RNA structures for nucleic-acid design.
Stage 1 samples 20% PDB, 70% AFDB distillation, and 10% interdomain data; stage 2 shifts to 20% PDB, 50% AFDB distillation, 10% interdomain, 14% DNA distillation, 4% DNA interfaces, and 1% free DNA, upsampling DNA-binding and protein–protein interaction tasks.
Training tasks cover protein–protein, protein–small molecule, protein–nucleic acid, RNA–small molecule, motif scaffolding, and related design problems, with conditioning for motif atoms, hydrogen-bond donors and acceptors, relative SASA, binding sites, and token-level base pairing.

### Training Procedure

RFdiffusion3 uses an EDM diffusion framework over explicit atoms, with each residue represented by 14 atom slots (4 backbone and 10 side-chain slots, with virtual atoms on Cβ for unused slots) and a transformer U-Net denoiser conditioned by a 2-layer Pairformer; predictions are not rigid-aligned after denoising steps.
The loss combines weighted coordinate MSE with smooth lDDT: `L = α(σ) · (1 / (3|w_l|)) Σ_l w_l ||x̂₀,l − x₀,l^gt||² + 0.25 · L_smooth_lDDT`, with `σ_data = 16` and `α(σ) = (1 + (σ/σ_data)²) / (σ · σ_data)²`.
Per-atom weights are zero for unresolved atoms, 10× for ligand tokens, and further upweighted for unindexed tokens at low noise (`γ = 0.75`); training noise follows `σ = σ_data exp(−1.2 + 1.5 N(0, 1))`.
Crops use 384 tokens and 5,000 atoms with contiguous or spatial selection; protein–protein examples use a full-binder crop with probability 0.75 (maximum binder length 256), and DNA-contact crops cover 15–40 protein residues and 3–10 DNA bases.
Optimization uses AdamW with learning rate `1.8e-3` (`β1 = 0.9`, `β2 = 0.95`), EMA decay `0.999`, 1,000 linear warmup steps, and 10% dropout on processed attention outputs; training ran on 16 NVIDIA H200 GPUs for about 7 days.
Training is hierarchical: pre-training mixes PDB and AlphaFold2 distillation across protein design tasks, then fine-tuning increases the fraction of DNA-binding, RNA-design, and protein–protein interaction tasks; a separate RNA-tuned checkpoint is produced. Sampling uses classifier-free guidance and the EDM noise schedule with `σ_min = 4×10⁻⁴`, `σ_max = 160`, and `ρ = 7`.

## Citation

```bibtex
@article{butcher2025rfdiffusion3,
  author = {Butcher, Jasper and Krishna, Rohith and Mitra, Raktim and others},
  title = {De novo Design of All-atom Biomolecular Interactions with RFdiffusion3},
  journal = {bioRxiv},
  year = {2025},
  doi = {10.1101/2025.09.18.676967}
}
```

```bibtex
@article{butcher2026rfdiffusion3,
  author = {Butcher, Jasper and Krishna, Rohith and Mitra, Raktim and others},
  title = {Atomic functional site scaffolding in biopolymers with RFdiffusion3},
  journal = {Science},
  volume = {394},
  number = {6827},
  pages = {eaeh2982},
  year = {2026},
  doi = {10.1126/science.aeh2982}
}
```

> [!NOTE]
> The artifacts distributed by OFoldX are part of the OFoldX project.
> If OFoldX supports your research, please cite the OFoldX project as follows:

```bibtex
@software{chen2026ofoldx,
  author = {Chen, Zhiyuan},
  title  = {OFoldX},
  year   = {2026},
  url    = {https://github.com/OTeam-AI4S/OFoldX},
}
```

## Contact

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for any questions or comments on the model card. Please contact the RFdiffusion3 authors for questions about the upstream model and paper.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

The OFoldX implementation is an original reimplementation of RFdiffusion3 in the OFoldX model interface. Upstream model weights, source code, and documentation are distributed by the [RosettaCommons Foundry](https://github.com/RosettaCommons/Foundry) project under their own terms.

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfdiffusion3.RfDiffusion3Config]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Config
[ofoldx.models.rfdiffusion3.RfDiffusion3DesignCandidate]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3DesignCandidate
[ofoldx.models.rfdiffusion3.RfDiffusion3DesignResult]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3DesignResult
[ofoldx.models.rfdiffusion3.RfDiffusion3Input]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Input
[ofoldx.models.rfdiffusion3.RfDiffusion3Model]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Model
[ofoldx.models.rfdiffusion3.RfDiffusion3Output]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Output
[ofoldx.models.rfdiffusion3.RfDiffusion3Pipeline]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Pipeline
[ofoldx.models.rfdiffusion3.RfDiffusion3PipelineInput]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3PipelineInput
[ofoldx.models.rfdiffusion3.RfDiffusion3Placements]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Placements
[ofoldx.models.rfdiffusion3.RfDiffusion3PointGroupSymmetry]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3PointGroupSymmetry
[ofoldx.models.rfdiffusion3.RfDiffusion3Processor]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Processor
[ofoldx.models.rfdiffusion3.RfDiffusion3ProcessorConfig]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3ProcessorConfig
[ofoldx.models.rfdiffusion3.RfDiffusion3SamplingOutput]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3SamplingOutput
[ofoldx.models.rfdiffusion3.RFDIFFUSION3_GATING]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RFDIFFUSION3_GATING
[ofoldx.models.rfdiffusion3.RFDIFFUSION3_LAYOUT]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RFDIFFUSION3_LAYOUT
[ofoldx.models.rfdiffusion3.RFDIFFUSION3_RESIDUE_SLOTS]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RFDIFFUSION3_RESIDUE_SLOTS
[ofoldx.models.rfdiffusion3.from_contig_string]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.from_contig_string
[ofoldx.models.rfdiffusion3.to_contig_string]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.to_contig_string
