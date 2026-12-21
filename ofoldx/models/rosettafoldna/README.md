---
tags:
  - Biology
  - Protein
  - RNA
  - DNA
  - Structure Prediction
  - Protein-Nucleic Acid Complex
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RoseTTAFold2NA

Pre-trained model for three-dimensional structure prediction of protein–RNA–DNA complexes.

## Disclaimer

This is an UNOFFICIAL implementation of RoseTTAFold2NA, as described in [Accurate prediction of protein-nucleic acid complexes using RoseTTAFoldNA](https://www.nature.com/articles/s41592-023-02086-5) by Minkyung Baek.

The OFFICIAL repository of RoseTTAFold2NA is at [uw-ipd/RoseTTAFold2NA](https://github.com/uw-ipd/RoseTTAFold2NA).

**The team releasing RoseTTAFold2NA did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RoseTTAFold2NA predicts all-atom structures of protein, RNA, and DNA complexes from sequence and optional paired sequence alignments.
It embeds clustered latent and extra MSA tracks, recycles predictions over multiple passes, mixes aligned template features, updates backbone frames through iterative SE(3) transformer blocks, and refines all-atom geometry with differentiable bond and Lennard-Jones gradient features.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rosettafoldna](https://huggingface.co/oteam/rosettafoldna)**: Released RoseTTAFold2NA checkpoint (`RF2NA_apr23.pt`).

### Model Specification

| Extra Blocks | Main Blocks | Refinement Blocks | Latent MSA Width | Extra MSA Width | Pair Width | State Width | Template Slots | Atom Slots | Torsion DOFs | Distance Bins | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | ----------- | ----------------- | ---------------- | --------------- | ---------- | ----------- | -------------- | ---------- | ------------ | ------------- | ------------------ | --------- | -------- |
| 4            | 32          | 4                 | 256              | 64              | 128        | 64          | 4              | 36         | 20           | 37            | 67.993             | 0.632     | 0.314    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rosettafoldna](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rosettafoldna)
- **Paper**: [Accurate prediction of protein-nucleic acid complexes using RoseTTAFoldNA](https://www.nature.com/articles/s41592-023-02086-5)
- **Developed by**: Minkyung Baek, Ryan McHugh, Ivan Anishchenko, Hanlun Jiang, David Baker, and Frank DiMaio
- **Model type**: Three-track RoseTTAFold2NA with iterative SE(3) backbone updates and all-atom refinement
- **Original Repository**: [uw-ipd/RoseTTAFold2NA](https://github.com/uw-ipd/RoseTTAFold2NA)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Complex Structure Prediction

Run protein–RNA–DNA complex structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
rna = polymer_sequence("ACGUACGU", MonomerType.RNA)
pipeline = ofoldx.pipeline("fold", model="oteam/rosettafoldna")
result = pipeline([protein, rna])
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"], prediction.structure)
```

Pass MSAs with `msa=` and aligned protein templates with `templates=`.

## Training Details

### Training Data

RoseTTAFold2NA reused the RoseTTAFold2 protein datasets and added nucleic-acid structures from the PDB (published before 30 April 2020, <4.5 Å resolution), yielding 7,396 RNA chains and 23,583 protein–nucleic acid complexes clustered at 1e-3 HHblits E-value for proteins and 80% sequence identity for RNA.

### Training Procedure

The model was trained on 64 GPUs combining masked amino-acid recovery, six-dimensional distogram/orientation, FAPE, torsion, and pLDDT losses with Adam for about 100,000 steps at crop 256, followed by 30,000 fine-tuning steps at crop 384 with Lennard-Jones, hydrogen-bond, geometry, and pair-error terms.

## Citation

```bibtex
@article{baek2024rosettafoldna,
  author = {Baek, Minkyung and McHugh, Ryan and Anishchenko, Ivan and others},
  title = {Accurate prediction of protein--nucleic acid complexes using RoseTTAFoldNA},
  journal = {Nature Methods},
  year = {2024},
  doi = {10.1038/s41592-023-02086-5}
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

Please contact the authors of the [RoseTTAFold2NA paper](https://www.nature.com/articles/s41592-023-02086-5) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
