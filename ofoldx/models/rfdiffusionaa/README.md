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

# RFdiffusion All-Atom

Pre-trained all-atom diffusion model for de novo protein and small-molecule biomolecular design.

## Disclaimer

This is an UNOFFICIAL implementation of the [Generalized biomolecular modeling and design with RoseTTAFold All-Atom](https://www.science.org/doi/10.1126/science.adl2528) by Rohith Krishna, Jue Wang, and Woody Ahern.

The OFFICIAL repository of RFdiffusion All-Atom is at [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion).

**The team releasing RFdiffusion All-Atom did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RFdiffusion All-Atom combines a RoseTTAFold All-Atom three-track trunk (latent MSA, extra MSA, and pair representations) with a per-token SE(3) structure and torsion track and an all-atom diffusion objective. The released inference weights, `RFD_AA` (`RFDdiffusionAA_paper_weights.pt`), predict all-atom coordinates and residue sequences for proteins and protein-small-molecule complexes under motif and ligand conditioning. Ligands are represented as per-atom tokens carrying element chemical identities and local atom frames; the target protein is represented as residue tokens with the 36-slot all-atom representation.

The OFoldX implementation uses a canonical module tree with readable module names (`msa_embeddings`, `extra_msa_embeddings`, `bond_embeddings`, `template_embeddings`, `recycling`, `trunk`, `distogram_head`, `sequence_head`, `plddt_head`, `pae_head`, `pde_head`, and `binder_head`). Checkpoint conversion translates the released RoseTTAFold All-Atom parameter names and tensor layouts onto that tree while preserving all 47 element token identities: combined token embeddings carry 72 canonical sequence classes plus 47 element rows with companion per-element projection weights, while the sequence head and public sequence channel remain on the canonical 72 classes and canonical MSA/template feature widths (148/75/73/68/60) are retained. Inference features include 72-class canonical token sequence channels, a canonical per-token element index field (`element_ids`) for the 47 element/ATM classes, full per-token 80-row chemistry-table indices (`chemistry_rows`) used by the structure trunk and Lennard-Jones refinement, 73-channel canonical template single features, 68-channel template pair features, template torsions computed from template coordinates, all-atom atom frames, aromatic-aware bond classes, topological bond distances, and exact checkpoint chiral constraints. Architecture and preparation defaults are defined by [`RfDiffusionAAConfig`][ofoldx.models.rfdiffusionaa.RfDiffusionAAConfig], [`RfDiffusionAAProcessorConfig`][ofoldx.models.rfdiffusionaa.RfDiffusionAAProcessorConfig], [`RFDIFFUSIONAA_LAYOUT`][ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_LAYOUT], [`RFDIFFUSIONAA_GATING`][ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_GATING], and [`RFDIFFUSIONAA_RESIDUE_SLOTS`][ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_RESIDUE_SLOTS]. Checkpoint metadata is recovered and validated across the `model`/`diffuser`/`seq_diffuser`/`preprocess` categories, including `coordinate_scale=0.25`, `amino_acid_decode_steps=0`, `prob_self_cond=0.5`, and canonical 73/68 template widths; legacy preprocessing widths `d_t1d=22`/`d_t2d=44` are not treated as template feature widths.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

One released architecture variant is exposed under the `rfdiffusionaa` model family.

### Model Specification

| Extra Blocks | Main Blocks | Refinement Blocks | MSA Width | Extra-MSA Width | Pair Width | Template Width | Template 1D Channels | Template 2D Channels | Atom Slots | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | ----------- | ----------------- | --------- | --------------- | ---------- | -------------- | -------------------- | -------------------- | ---------- | ------------------ | --------- | -------- |
| 4            | 32          | 4                 | 256       | 64              | 192        | 64             | 73                   | 68                   | 36         | 82.952             | 0.457     | 0.226    |

FLOPs and MACs are single-forward estimates for a two-residue peptide (`AG`) with one recycle, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [RFdiffusion All-Atom model directory](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfdiffusionaa)
- **Paper**: [Generalized biomolecular modeling and design with RoseTTAFold All-Atom](https://www.science.org/doi/10.1126/science.adl2528)
- **Developed by**: Rohith Krishna, Jue Wang, Woody Ahern, Pascal Sturmfels, Preetham Venkatesh, Indrek Kalvet, Gyu Rie Lee, Felix S. Morey-Burrows, Ivan Anishchenko, Ian R. Humphreys, Ryan McHugh, Dionne Vafeados, Xinting Li, George A. Sutherland, Andrew Hitchcock, C. Neil Hunter, Alex Kang, Evans Brackenbrough, Asim K. Bera, Minkyung Baek, Frank DiMaio, and David Baker
- **Model type**: RoseTTAFold All-Atom three-track trunk with all-atom diffusion
- **Original Repository**: [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion)

The OFoldX implementation is an idiomatic typed PyTorch reimplementation of the upstream RFdiffusion All-Atom release adapted to OFoldX model, preparation, and design-result contracts. Preparation uses OFoldX canonical structures, layouts, and slot correspondences, representing proteins as residue tokens and ligands as per-atom tokens whose coordinates occupy slot 1.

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
pipeline = ofoldx.pipeline("design", model="./rfdiffusionaa")
result = pipeline(protein, num_candidates=2)
design = result.best
print(design.scores["mean_plddt"])
print(design.structure)
```

[`RfDiffusionAAPipeline`][ofoldx.models.rfdiffusionaa.RfDiffusionAAPipeline] returns an [`RfDiffusionAADesignResult`][ofoldx.models.rfdiffusionaa.RfDiffusionAADesignResult] whose [`RfDiffusionAADesignCandidate`][ofoldx.models.rfdiffusionaa.RfDiffusionAADesignCandidate] entries contain:

- `structure`: decoded all-atom coordinates on the prepared target. Fixed motifs and ligand conditioning retain their input coordinates and evidence; regenerated atoms carry generated evidence.
- `scores["mean_plddt"]`: mean per-token predicted lDDT on the `0--100` scale.
- `metrics["plddt"]`: per-token predicted lDDT on the `0--100` scale, computed from logits with `linspace(1/n, 1, n)` bin centers.
- `sequence` and `sequence_indices`: the decoded designed sequence string and canonical 72-class token indices carried on the canonical candidate output; the model sampling output separately exposes `sequence` as 72-class one-hot features and `sequence_indices` as token indices.
- `placement_map`: nonempty per-instance mapping with `tokens`, `motif`, `generated`, and `small_molecule` token-index spans for the realised candidate.
- `trajectory`: optional per-step reverse-sampling trajectory when `return_trajectory=True`.

Use `motif_mask` to fix selected tokens, `inpaint_sequence` to hide residue identities while retaining structure, and `inpaint_structure` to regenerate coordinates. Supplying a structure with observed backbone atoms fixes those tokens as a motif by default; observed ligand atoms are represented as atom-framed small-molecule tokens.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs. The model is [`RfDiffusionAAModel`][ofoldx.models.rfdiffusionaa.RfDiffusionAAModel], the processor is [`RfDiffusionAAProcessor`][ofoldx.models.rfdiffusionaa.RfDiffusionAAProcessor], and raw tensors are carried by [`RfDiffusionAAInput`][ofoldx.models.rfdiffusionaa.RfDiffusionAAInput] and [`RfDiffusionAAOutput`][ofoldx.models.rfdiffusionaa.RfDiffusionAAOutput]; sampling returns an [`RfDiffusionAASamplingOutput`][ofoldx.models.rfdiffusionaa.RfDiffusionAASamplingOutput] with an optional [`RfDiffusionAATrajectory`][ofoldx.models.rfdiffusionaa.RfDiffusionAATrajectory].

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.rfdiffusionaa import RfDiffusionAAPipeline, RfDiffusionAAProcessor
from ofoldx.models.rfdiffusionaa.convert import convert_rfdiffusionaa_model

model = convert_rfdiffusionaa_model("RFD_AA.pt")
processor = RfDiffusionAAProcessor.from_model(model)
pipeline = RfDiffusionAAPipeline(model=model, processor=processor)

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
prepared = processor.prepare_input(protein)
with torch.inference_mode():
    output = model.forward(prepared.features)
    sample = model.sample(prepared.features, num_sampling_steps=100)
result = pipeline.design(protein, num_candidates=1)
```

[`RfDiffusionAAProcessor`][ofoldx.models.rfdiffusionaa.RfDiffusionAAProcessor] builds an [`RfDiffusionAAInput`][ofoldx.models.rfdiffusionaa.RfDiffusionAAInput] using the OFoldX layout table [`RFDIFFUSIONAA_LAYOUT`][ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_LAYOUT], slot mapping, gating [`RFDIFFUSIONAA_GATING`][ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_GATING], reference-conformer preparation, per-token element indices and full chemistry-table row indices (`chemistry_rows`), aromatic-aware ligand bond and atom-frame features, template torsions from template coordinates, and exact checkpoint chiral constraints. Generated positions are sequence-masked in preparation (`is_seq_masked=is_diffused`), so direct forward calls do not leak generated identities. Prepared features are dense batch-one tensors with a leading batch axis. Dense batches stack equal-shaped tensors along that axis; variable-length batches use batch-first `NestedTensor` fields produced by `ofoldx.models.training.collate`. `forward` and `sample` execute batched dense and ragged nested inputs natively and return outputs in the same dense or nested layout. Sequence logits stay on the canonical 72-class vocabulary, and sampling outputs separate decoded 72-class one-hot features (`sequence`) from token indices (`sequence_indices`, `0..71`) while keeping dense `(B, S)` trajectory timesteps. `decode_candidate` decodes a batch-one sampling output for the pipeline path, surfacing the sequence and placement spans. A shared generator draws random values for the packed batch, so the stream advances with batch composition and layout. [`decode_sequence_indices`][ofoldx.models.rfdiffusionaa.decode_sequence_indices] converts token indices into a one-letter sequence string using the same sampler fallbacks: `<pad>`, `<unk>`, `X`, and `<mask>` decode to `A`, while non-letter and out-of-range classes decode to `X`.

#### Checkpoint Conversion

Convert a released `RFD_AA` checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rfdiffusionaa.convert \
  --checkpoint_path RFD_AA.pt \
  --output_dir rfdiffusionaa
```

The conversion helpers in `ofoldx.models.rfdiffusionaa.convert` unwrap `model_state_dict`, `final_state_dict`, `state_dict`, or `model` containers, strip distributed `module.` and wrapper prefixes, translate released RoseTTAFold All-Atom parameter names onto the canonical OFoldX module tree, regenerate combined embedding rows onto the 72 canonical sequence classes while preserving all 47 source element rows and companion element projections, regenerate the sequence head onto the 72 canonical sequence classes, preserve tensor precision, and require an exact one-to-one match between translated and OFoldX state keys. Missing, unexpected, duplicate, or non-tensor entries are rejected as `checkpoint_invalid`. `convert_rfdiffusionaa_checkpoint` converts a checkpoint into an OFoldX repository, `convert_rfdiffusionaa_model` returns the loaded model directly, `load_rfdiffusionaa_checkpoint` and `load_reference_state` load raw checkpoints, `convert_rfdiffusionaa_state_dict_key` translates a single key, `translate_rfdiffusionaa_state` validates and translates flat state tensors, `rfdiffusionaa_config_from_checkpoint` recovers and validates `model`/`diffuser`/`seq_diffuser`/`preprocess` metadata with canonical 73/68 template widths, and `RfDiffusionAAConvertConfig` configures command-line conversion.

## Training Details

RFdiffusion All-Atom is fine-tuned from RoseTTAFold All-Atom (RFAA) for conditional all-atom structure design with proteins, small molecules, metals, and covalent modifications.

### Training Data

RFAA was trained on a curated PDB protein–biomolecule dataset: 121,800 protein–small-molecule structures in 5,662 sequence clusters, 112,546 protein–metal complexes in 5,324 clusters, and 12,689 covalently modified proteins in 1,099 clusters, clustered at 30% sequence identity and filtered to remove solvents and crystallization additives.
The training set was supplemented with small-molecule crystal structures from the Cambridge Structural Database (CSD v5.43, November 2021; resolution below 5 Å, 5–100 resolved atoms, non-polymeric).
Protein-only examples used PDB monomers and complexes deposited before 30 April 2020 with resolution below 4.5 Å; nucleic-acid examples followed the RoseTTAFoldNA training setup; AlphaFold2 distillation used UniRef50 predictions with mean pLDDT > 70, with side-chain losses applied only to residues with pLDDT > 90.
Random subsets of 3–5 contiguous protein residues were atomized, and negative protein–protein and protein–nucleic acid examples were included; 10% of protein sequence clusters were held out for validation.
For RFdiffusion All-Atom, training used 50% PDB protein monomers and 50% protein–small-molecule complexes (unresolved ligands and chains longer than 384 residues removed); 20% of examples were unconditional and 80% were motif-conditional, split among middle motifs (40%), terminal motifs (40%), and sparse contacts (20%).

### Training Procedure

RFAA uses a RoseTTAFold2-based three-track architecture and was trained in three phases with changing dataset mixtures: initial (crop 256, batch 64, about 35,000 steps, learning rate `0.001`), expanded-modality (crop 256, batch 64, about 40,000 steps, learning rate `0.001`), and fine-tuning (crop 375, batch 128, about 15,000 steps, learning rate `0.0002`), with learning rate decayed by 0.95 every 5,000 steps and no warmup.
Its objective combines all-atom FAPE (`10 × L_fape_fullatom + 5 × L_fape_backbone + 10 × L_fape_intra_ligand + 2.5 × L_fape_interprotein_ligand`, with backbone FAPE decayed across layers by 0.99 in phases 1–2 and `1.0` in phase 3), distogram/orientation cross-entropy (`1.0 × L_c6d`), masked-token recovery (`3.0 × L_msamask`), torsion loss (`10 × L_torsion`), pLDDT/PAE/PDE confidence losses (`0.1/0.5/0.5`), and, in phase 3, binding, protein–nucleic-acid geometry, atom geometry, and clash losses (`0.5`, `0.02`, `0.02`, `0.02`).
RFdiffusion All-Atom was initialized from RFAA structure-prediction weights and trained with the RFdiffusion DDPM objective: Cα translations are noised with Gaussian noise using a linear variance schedule from 0.01 to 0.07, and rotations are noised by Brownian motion on SO(3) with `σ_min = 0.02`, `σ_max = 1.5`, `β_r,min = 1.5`, and `β_r,max = 2.5` over `T = 200` timesteps (the released checkpoint defaults, with `crd_scale = 0.25`, `aa_decode_steps = 0`, and `chi_type = interp`).
Its loss is `LFrame + w2D L2D`, with motif residues excluded from `L2D`, exponentially weighted structure-iteration outputs (`γ = 0.99`), translation weight 0.5, rotation weight 1.0, clamp distance 10 Å (`p_clamp = 0.9`), coordinate scaling 0.25, and self-conditioning in 50% of examples.
RFdiffusion All-Atom trained for 10 epochs of 25,600 examples with crop size 256, pseudo-batch size 48, learning rate `5e-4` decayed by 0.95 every 10,000 steps, and no warmup (about 8 days on 8 NVIDIA A6000 GPUs).

## Citation

```bibtex
@article{krishna2024rfdiffusionaa,
  author = {Krishna, Rohith and Wang, Jue and Ahern, Woody and others},
  title = {Generalized biomolecular modeling and design with RoseTTAFold All-Atom},
  journal = {Science},
  volume = {384},
  number = {6693},
  pages = {eadl2528},
  year = {2024},
  doi = {10.1126/science.adl2528}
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the RFdiffusion All-Atom authors for questions about the upstream model and paper.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

The upstream RosettaCommons RFdiffusion and Foundry repositories, including the RFdiffusion All-Atom implementation and weights, are distributed under the BSD 3-Clause License, Copyright (c) 2024 University of Washington. The OFoldX implementation is an original reimplementation in the OFoldX model interface derived from [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) commit `86507b6538f51fce57b5a72477165f03999ed7ae` and [RosettaCommons/Foundry](https://github.com/RosettaCommons/Foundry) commit `9bb95da2defaf4c690d18b5e710d59fb17ae1f1b`.

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_GATING]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_GATING
[ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_LAYOUT]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_LAYOUT
[ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_RESIDUE_SLOTS]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RFDIFFUSIONAA_RESIDUE_SLOTS
[ofoldx.models.rfdiffusionaa.RfDiffusionAAConfig]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAAConfig
[ofoldx.models.rfdiffusionaa.RfDiffusionAADesignCandidate]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAADesignCandidate
[ofoldx.models.rfdiffusionaa.RfDiffusionAADesignResult]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAADesignResult
[ofoldx.models.rfdiffusionaa.RfDiffusionAAInput]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAAInput
[ofoldx.models.rfdiffusionaa.RfDiffusionAAModel]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAAModel
[ofoldx.models.rfdiffusionaa.RfDiffusionAAOutput]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAAOutput
[ofoldx.models.rfdiffusionaa.RfDiffusionAAPipeline]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAAPipeline
[ofoldx.models.rfdiffusionaa.RfDiffusionAAProcessor]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAAProcessor
[ofoldx.models.rfdiffusionaa.RfDiffusionAAProcessorConfig]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAAProcessorConfig
[ofoldx.models.rfdiffusionaa.RfDiffusionAASamplingOutput]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAASamplingOutput
[ofoldx.models.rfdiffusionaa.RfDiffusionAATrajectory]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAATrajectory
[ofoldx.models.rfdiffusionaa.decode_sequence_indices]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.decode_sequence_indices
