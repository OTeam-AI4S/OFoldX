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

Pre-trained all-atom diffusion model for de novo biomolecular structure and sequence design.

## Disclaimer

This is an UNOFFICIAL implementation of RFdiffusion3, as described in [Atomic functional site scaffolding in biopolymers with RFdiffusion3](https://doi.org/10.1126/science.aeh2982) by Jasper Butcher, Rohith Krishna, Raktim Mitra, Seth M. Woodbury, Donghyo Kim, Rafael I. Brent, Yanjing Li, and Nathaniel Corley.

The OFFICIAL repository of RFdiffusion3 is at [RosettaCommons/Foundry](https://github.com/RosettaCommons/Foundry).

**The team releasing RFdiffusion3 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RFdiffusion3 combines an atom-and-token feature initializer with a compact all-atom diffusion network, sparse pair-biased local attention, EDM/AF3 reverse-diffusion sampling, motif and partial-diffusion controls, symmetry projection, and optional classifier-free guidance.
It supports protein, RNA, DNA, ligand, atomized, and mixed-system design, motif scaffolding, unindexed guideposts, point-group symmetry, covalent bond conditioning, cyclic-chain positional encoding, and partial diffusion.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rfdiffusion3](https://huggingface.co/oteam/rfdiffusion3)**: Released all-atom RFdiffusion3 checkpoint (`rfd3_latest.ckpt`).

### Model Specification

| Pairformer Blocks | Denoiser Pairformer Blocks | Diffusion Transformer Blocks | Atom Encoder Blocks | Atom Decoder Blocks | Single Size | Pair Size | Atom Size | Atom Pair Size | Noise Levels (EDM) | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | -------------------------- | ---------------------------- | ------------------- | ------------------- | ----------- | --------- | --------- | -------------- | ------------------ | ------------------ | --------- | -------- |
| 2                 | 2                          | 18                           | 3                   | 3                   | 384         | 128       | 128       | 16             | 200                | 168.086            | 0.695     | 0.347    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rfdiffusion3](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfdiffusion3)
- **Paper**: [Atomic functional site scaffolding in biopolymers with RFdiffusion3](https://doi.org/10.1126/science.aeh2982)
- **Developed by**: Jasper Butcher, Rohith Krishna, Raktim Mitra, Seth M. Woodbury, Donghyo Kim, Rafael I. Brent, Yanjing Li, Nathaniel Corley, Andrew Favor, Anqi Chen, Paul T. Kim, Jonathan Funk, Gabriela Bastidas Reinoso, Kejia Wu, Aiko Muraishi, Helen E. Eisenach, Saman Salike, Simon Mathis, Tuscan Rock Thompson, Antonia Ruder, Enisha Sehgal, Andrew Kubaney, Jie Chen, Yuliya Politanska, Brian Coventry, Odin Zhang, Florence J. Hardy, Bo Qiang, Kieran Didi, Maxwell Kazman, Lars L. Schaaf, Frank DiMaio, and David Baker
- **Model type**: All-atom diffusion model for biomolecular structure and sequence design
- **Original Repository**: [RosettaCommons/Foundry](https://github.com/RosettaCommons/Foundry)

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
pipeline = ofoldx.pipeline("design", model="oteam/rfdiffusion3")
result = pipeline(protein, num_candidates=2, seed=1016)
design = result.best
print(design.structure)
```

Motif and receptor placements can be built directly with [`RfDiffusion3Placements`][ofoldx.models.rfdiffusion3.RfDiffusion3Placements] or parsed from contig strings with [`from_contig_string`][ofoldx.models.rfdiffusion3.from_contig_string].

## Training Details

RFdiffusion3 is an all-atom diffusion model trained for biomolecular structure and sequence design across proteins, nucleic acids, and small molecules.

### Training Data

RFdiffusion3 trains on PDB structures deposited through December 2024 (approximately 6.95 million examples) supplemented with AlphaFold2 monomer distillation (7.60M), interdomain distillation (585k), DNA-complex distillation (38.3k), protein–DNA interfaces (27.1k), free DNA structures (16.4k), and RosettaFold3-predicted RNA structures.

### Training Procedure

RFdiffusion3 uses an EDM diffusion framework over explicit atoms with weighted coordinate MSE and smooth lDDT losses, trained on 16 NVIDIA H200 GPUs with AdamW (learning rate `1.8e-3`, EMA decay `0.999`) for about 7 days.

OFoldX exposes this training objective through [`RfDiffusion3Loss`][ofoldx.models.rfdiffusion3.RfDiffusion3Loss], [`rfdiffusion3_loss`][ofoldx.models.rfdiffusion3.rfdiffusion3_loss], and [`RfDiffusion3StructureTarget`][ofoldx.models.rfdiffusion3.RfDiffusion3StructureTarget], matching Foundry `DiffusionLoss` (weighted EDM coordinate MSE clamped at `2.0` plus smooth atom lDDT) and `SequenceLoss` (clamped masked token-level sequence cross-entropy). Passing `target` with `noisy_coordinates=None` to `RfDiffusion3Model.forward` samples a log-normal EDM noise level, centers and randomly rotates the target, noises diffused atoms, and attaches `augmented_target_coordinates` and `noise_level` to the output.

## Citation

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
> The artifacts distributed in this repository are part of the OFoldX project.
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for any questions or comments on the model card.

Please contact the authors of the [RFdiffusion3 paper](https://doi.org/10.1126/science.aeh2982) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfdiffusion3.RfDiffusion3Placements]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Placements
[ofoldx.models.rfdiffusion3.from_contig_string]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.from_contig_string
[ofoldx.models.rfdiffusion3.RfDiffusion3Loss]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3Loss
[ofoldx.models.rfdiffusion3.rfdiffusion3_loss]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.rfdiffusion3_loss
[ofoldx.models.rfdiffusion3.RfDiffusion3StructureTarget]: https://ofoldx.valtech.ai/models/rfdiffusion3/#ofoldx.models.rfdiffusion3.RfDiffusion3StructureTarget
