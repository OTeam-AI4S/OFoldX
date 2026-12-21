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

This is an UNOFFICIAL implementation of RFdiffusion All-Atom, as described in [Generalized biomolecular modeling and design with RoseTTAFold All-Atom](https://www.science.org/doi/10.1126/science.adl2528) by Rohith Krishna, Jue Wang, and Woody Ahern.

The OFFICIAL repository of RFdiffusion All-Atom is at [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion).

**The team releasing RFdiffusion All-Atom did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RFdiffusion All-Atom combines a RoseTTAFold All-Atom three-track trunk (latent MSA, extra MSA, and pair representations) with a per-token SE(3) structure and torsion track and an all-atom diffusion objective.
It predicts all-atom coordinates and residue sequences for proteins and protein–small-molecule complexes under motif and ligand conditioning.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rfdiffusionaa](https://huggingface.co/oteam/rfdiffusionaa)**: Released RFdiffusion All-Atom checkpoint (`RFDiffusionAA_paper_weights.pt`).

### Model Specification

| Extra Blocks | Main Blocks | Refinement Blocks | MSA Width | Extra-MSA Width | Pair Width | Template Width | Atom Slots | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | ----------- | ----------------- | --------- | --------------- | ---------- | -------------- | ---------- | ------------------ | --------- | -------- |
| 4            | 32          | 4                 | 256       | 64              | 192        | 64             | 36         | 82.952             | 0.457     | 0.226    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rfdiffusionaa](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfdiffusionaa)
- **Paper**: [Generalized biomolecular modeling and design with RoseTTAFold All-Atom](https://www.science.org/doi/10.1126/science.adl2528)
- **Developed by**: Rohith Krishna, Jue Wang, Woody Ahern, Pascal Sturmfels, Preetham Venkatesh, Indrek Kalvet, Gyu Rie Lee, Felix S. Morey-Burrows, Ivan Anishchenko, Ian R. Humphreys, Ryan McHugh, Dionne Vafeados, Xinting Li, George A. Sutherland, Andrew Hitchcock, C. Neil Hunter, Alex Kang, Evans Brackenbrough, Asim K. Bera, Minkyung Baek, Frank DiMaio, and David Baker
- **Model type**: RoseTTAFold All-Atom three-track trunk with all-atom diffusion
- **Original Repository**: [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion)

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
pipeline = ofoldx.pipeline("design", model="oteam/rfdiffusionaa")
result = pipeline(protein, num_candidates=2, seed=1016)
design = result.best
print(design.scores["mean_plddt"], design.structure)
```

Use `motif_mask` to fix selected tokens, `inpaint_sequence` to hide residue identities while retaining structure, and `inpaint_structure` to regenerate coordinates.

## Training Details

RFdiffusion All-Atom is fine-tuned from RoseTTAFold All-Atom (RFAA) for conditional all-atom structure design with proteins, small molecules, metals, and covalent modifications.

### Training Data

Training used 50% PDB protein monomers and 50% protein–small-molecule complexes (unresolved ligands and chains longer than 384 residues removed), with 20% unconditional and 80% motif-conditional examples.
The underlying RFAA weights were pretrained on PDB protein–biomolecule complexes (30 April 2020 cutoff) and Cambridge Structural Database small molecules.

### Training Procedure

RFdiffusion All-Atom was initialized from RFAA weights and trained with the RFdiffusion DDPM objective (`T = 200`, coordinate scaling `0.25`, self-conditioning in 50% of examples) using `LFrame + w2D L2D` for 10 epochs of 25,600 examples with crop size 256, pseudo-batch size 48, and learning rate `5e-4`.

> **Training provenance:** Upstream `RosettaCommons/RFdiffusion` did not release training scripts for RFdiffusion All-Atom. OFoldX provides a paper-based training implementation via [`RfDiffusionAALoss`][ofoldx.models.rfdiffusionaa.RfDiffusionAALoss], [`rfdiffusionaa_loss`][ofoldx.models.rfdiffusionaa.rfdiffusionaa_loss], and [`RfDiffusionAAStructureTarget`][ofoldx.models.rfdiffusionaa.RfDiffusionAAStructureTarget] following Krishna et al. (2024): Cα denoising MSE, rotation-matrix frame MSE, `c6d` distogram/orientation cross-entropy, and auxiliary sequence, bond geometry, and chirality terms.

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

Please contact the authors of the [RFdiffusion All-Atom paper](https://www.science.org/doi/10.1126/science.adl2528) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfdiffusionaa.RfDiffusionAALoss]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAALoss
[ofoldx.models.rfdiffusionaa.rfdiffusionaa_loss]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.rfdiffusionaa_loss
[ofoldx.models.rfdiffusionaa.RfDiffusionAAStructureTarget]: https://ofoldx.valtech.ai/models/rfdiffusionaa/#ofoldx.models.rfdiffusionaa.RfDiffusionAAStructureTarget
