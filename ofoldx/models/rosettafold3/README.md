---
tags:
  - Biology
  - Protein
  - RNA
  - DNA
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RoseTTAFold3

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of RoseTTAFold3, as described in [Accelerating Biomolecular Modeling with AtomWorks and RF3](https://doi.org/10.1101/2025.08.14.670328) by Nathaniel Corley, Simon Mathis, and Rohith Krishna.

The OFFICIAL repository of RoseTTAFold3 is at [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry).

**The team releasing RoseTTAFold3 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RoseTTAFold3 combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, noised ground-truth distogram conditioning, AF3-style atom attention diffusion, and distogram and confidence heads.
It predicts atomic coordinates, pair distances, pLDDT, PAE, PDE, pTM, and ipTM across proteins, nucleic acids, small molecules, and their complexes, with implicit chirality features and atom-level conformational conditioning.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rosettafold3](https://huggingface.co/oteam/rosettafold3)**: Latest 01/24 checkpoint (`rf3_foundry_01_24_latest_remapped.ckpt`).
- **[oteam/rosettafold3-preprint](https://huggingface.co/oteam/rosettafold3-preprint)**: Original 01/24 preprint checkpoint (`rf3_foundry_01_24_preprint_remapped.ckpt`).

### Model Specification

| Variant              | Pairformer Blocks | MSA Stages | Template Blocks | Denoiser Blocks | Single Size | Pair Size | Trunk Passes | Noise Levels | Num Parameters (M) | FLOPs (G) | MACs (G) |
| -------------------- | ----------------- | ---------- | --------------- | --------------- | ----------- | --------- | ------------ | ------------ | ------------------ | --------- | -------- |
| RoseTTAFold3 (01_24) | 48                | 4          | 2               | 24              | 384         | 128       | 10           | 50           | 366.549            | 1.075     | 0.535    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rosettafold3](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rosettafold3)
- **Paper**: [Accelerating Biomolecular Modeling with AtomWorks and RF3](https://doi.org/10.1101/2025.08.14.670328)
- **Developed by**: Nathaniel Corley, Simon Mathis, Rohith Krishna, Magnus S. Bauer, Tuscan R. Thompson, Woody Ahern, Maxwell W. Kazman, Rafael I. Brent, Kieran Didi, Andrew Kubaney, Lilian McHugh, Arnav Nagle, Andrew Favor, Meghana Kshirsagar, Pascal Sturmfels, Yanjing Li, Jasper Butcher, Bo Qiang, Lars L. Schaaf, Raktim Mitra, Katelyn Campbell, Odin Zhang, Roni Weissman, Ian R. Humphreys, Qian Cong, Jonathan Funk, Shreyash Sonthalia, Pietro Liò, David Baker, and Frank DiMaio
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with diffusion coordinate generation
- **Original Repository**: [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

You can use this model directly with a pipeline for all-atom structure prediction:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("input.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/rosettafold3")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.
Supply MSA pools with `msa=` and optional conformer embeddings with `atom_level_embedding=`.

## Training Details

RoseTTAFold3 is trained for all-atom biomolecular structure prediction with diffusion, distogram, and confidence objectives.

### Training Data

RoseTTAFold3 uses PDB structures (01/2024 cutoff) mixed with monomer distillation (46%), nucleic-acid complex distillation (2%), and disorder distillation (2%), with chirality inversion and atomization augmentations.

### Training Procedure

RF3 uses Adam (`β1 = 0.9`, `β2 = 0.95`, `ε = 1e-8`, learning rate `1.8e-3`) with diffusion (weight `4.0`, EDM weighting, smooth LDDT), distogram (weight `0.03`), and confidence (pLDDT, PAE, PDE, experimentally resolved) losses in bf16 mixed precision.

[`RosettaFold3Loss`][ofoldx.models.rosettafold3.RosettaFold3Loss] and [`rosettafold3_loss`][ofoldx.models.rosettafold3.rosettafold3_loss] combine these terms with optional bond-length and stereocentre chiral-dihedral penalties, detaching trunk and coordinate inputs entering the confidence head (Algorithm 31).

## Citation

```bibtex
@article{corley2025accelerating,
  author = {Corley, Nathaniel and Mathis, Simon and Krishna, Rohith and others},
  title = {Accelerating Biomolecular Modeling with AtomWorks and RF3},
  journal = {bioRxiv},
  year = {2025},
  doi = {10.1101/2025.08.14.670328}
}

@article{abramson2024accurate,
  author = {Abramson, Josh and Adler, Jonas and Dunger, Jack and others},
  title = {Accurate structure prediction of biomolecular interactions with AlphaFold 3},
  journal = {Nature},
  volume = {630},
  pages = {493--500},
  year = {2024},
  doi = {10.1038/s41586-024-07487-w}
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

Please contact the authors of the [RoseTTAFold3 paper](https://github.com/RosettaCommons/foundry) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rosettafold3.RosettaFold3Loss]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3Loss
[ofoldx.models.rosettafold3.rosettafold3_loss]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.rosettafold3_loss
