---
tags:
  - Biology
  - Protein
  - RNA
  - DNA
  - Small Molecule
  - Structure Prediction
  - Biomolecular Complex
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RoseTTAFold All-Atom

Pre-trained model for three-dimensional structure prediction of proteins, nucleic acids, small molecules, metals, and covalent modifications.

## Disclaimer

This is an UNOFFICIAL implementation of RoseTTAFold All-Atom, as described in [Generalized biomolecular modeling and design with RoseTTAFold All-Atom](https://www.science.org/doi/10.1126/science.adl2528) by Rohith Krishna, Jue Wang, and Woody Ahern.

The OFFICIAL repository of RoseTTAFold All-Atom is at [baker-laboratory/RoseTTAFold-All-Atom](https://github.com/baker-laboratory/RoseTTAFold-All-Atom).

**The team releasing RoseTTAFold All-Atom did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RoseTTAFold All-Atom predicts all-atom structures of biomolecular complexes from sequence, small-molecule identity, and optional paired sequence alignments and templates.
It embeds clustered latent and extra MSA tracks, recycles predictions over multiple passes, mixes aligned template features, updates backbone frames through iterative SE(3) transformer blocks, and refines all-atom geometry with differentiable chiral and Lennard-Jones gradient features.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rosettafoldaa](https://huggingface.co/oteam/rosettafoldaa)**: Released RoseTTAFold All-Atom checkpoint (`RFAA_paper_weights.pt`).

### Model Specification

| Extra Blocks | Main Blocks | Refinement Blocks | Latent MSA Width | Extra MSA Width | Pair Width | State Width | Template Slots | Atom Slots | Torsion DOFs | Distance Bins | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | ----------- | ----------------- | ---------------- | --------------- | ---------- | ----------- | -------------- | ---------- | ------------ | ------------- | ------------------ | --------- | -------- |
| 4            | 32          | 4                 | 256              | 64              | 192        | 64          | 4              | 36         | 20           | 61            | 82.888             | 0.923     | 0.457    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rosettafoldaa](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rosettafoldaa)
- **Paper**: [Generalized biomolecular modeling and design with RoseTTAFold All-Atom](https://www.science.org/doi/10.1126/science.adl2528)
- **Developed by**: Rohith Krishna, Jue Wang, Woody Ahern, Pascal Sturmfels, Preetham Venkatesh, Indrek Kalvet, Gyu Rie Lee, Felix S. Morey-Burrows, Ivan Anishchenko, Ian R. Humphreys, Ryan McHugh, Dionne Vafeados, Xinting Li, George A. Sutherland, Andrew Hitchcock, C. Neil Hunter, Alex Kang, Evans Brackenbrough, Asim K. Bera, Minkyung Baek, Frank DiMaio, and David Baker
- **Model type**: Three-track RoseTTAFold All-Atom with iterative SE(3) backbone updates and all-atom refinement
- **Original Repository**: [baker-laboratory/RoseTTAFold-All-Atom](https://github.com/baker-laboratory/RoseTTAFold-All-Atom)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

Run all-atom complex structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="oteam/rosettafoldaa")
result = pipeline(protein)
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"], prediction.structure)
```

Pass a canonical OFoldX `Structure` to include RNA, DNA, small-molecule, metal, or modified components, and supply optional alignments with `msa=` or templates with `templates=`.

## Training Details

### Training Data

RoseTTAFold All-Atom was trained on curated PDB protein–biomolecule complexes (30 April 2020 cutoff, <4.5 Å resolution) covering protein–small-molecule, protein–metal, and covalently modified protein systems, supplemented with Cambridge Structural Database small-molecule crystal structures (CSD v5.43), RoseTTAFold2/RoseTTAFoldNA datasets, and AlphaFold2 UniRef50 distillation predictions.

### Training Procedure

RFAA was trained in three phases (35,000 and 40,000 steps at crop 256 followed by 15,000 steps at crop 375) combining all-atom, backbone, intra-ligand, and inter-protein–ligand FAPE losses with distogram, masked-token recovery, torsion, pLDDT, PAE, PDE, binding, geometry, and clash losses.

OFoldX exposes this multitask objective through [`RosettaFoldAALoss`][ofoldx.models.rosettafoldaa.RosettaFoldAALoss], [`rosettafoldaa_loss`][ofoldx.models.rosettafoldaa.rosettafoldaa_loss], and [`RosettaFoldAAStructureTarget`][ofoldx.models.rosettafoldaa.RosettaFoldAAStructureTarget]: masked-token cross-entropy, `c6d` distogram/orientogram cross-entropy, backbone FAPE, polymer and atomized-ligand generalized FAPE, PAE, PDE, torsion angle loss, all-atom lDDT loss, backbone bond geometry, chirality restraint, and Rosetta-style Lennard-Jones energy.

## Citation

```bibtex
@article{krishna2024generalized,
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

Please contact the authors of the [RoseTTAFold All-Atom paper](https://www.science.org/doi/10.1126/science.adl2528) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rosettafoldaa.RosettaFoldAALoss]: https://ofoldx.valtech.ai/models/rosettafoldaa/#ofoldx.models.rosettafoldaa.RosettaFoldAALoss
[ofoldx.models.rosettafoldaa.rosettafoldaa_loss]: https://ofoldx.valtech.ai/models/rosettafoldaa/#ofoldx.models.rosettafoldaa.rosettafoldaa_loss
[ofoldx.models.rosettafoldaa.RosettaFoldAAStructureTarget]: https://ofoldx.valtech.ai/models/rosettafoldaa/#ofoldx.models.rosettafoldaa.RosettaFoldAAStructureTarget
