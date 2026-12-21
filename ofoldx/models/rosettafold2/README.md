---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RoseTTAFold2

Pre-trained model for protein three-dimensional structure prediction.

## Disclaimer

This is an UNOFFICIAL implementation of RoseTTAFold2, as described in [Efficient and accurate prediction of protein structure using RoseTTAFold2](https://www.biorxiv.org/content/10.1101/2023.05.24.542179v1) by Minkyung Baek.

The OFFICIAL repository of RoseTTAFold2 is at [uw-ipd/RoseTTAFold2](https://github.com/uw-ipd/RoseTTAFold2).

**The team releasing RoseTTAFold2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RoseTTAFold2 embeds clustered and extra MSA tracks, recycles predictions over multiple passes, mixes aligned template features, updates backbone frames through iterative SE(3) blocks, and refines all-atom geometry from predicted torsion angles.
Auxiliary heads predict distograms, orientograms, masked token identities, aligned error, lDDT, experimentally resolved residues, and binder probability.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rosettafold2](https://huggingface.co/oteam/rosettafold2)**: Released RoseTTAFold2 checkpoint (`RF2_jan24.pt`).

### Model Specification

| Extra-MSA Blocks | Main Blocks | Refinement Blocks | MSA Width | Extra-MSA Width | Pair Width | Template Width | State Width | Folding Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------------- | ----------- | ----------------- | --------- | --------------- | ---------- | -------------- | ----------- | -------------- | ------------------ | --------- | -------- |
| 4                | 36          | 4                 | 256       | 64              | 128        | 64             | 64          | 4              | 72.990             | 0.659     | 0.326    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rosettafold2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rosettafold2)
- **Paper**: [Efficient and accurate prediction of protein structure using RoseTTAFold2](https://www.biorxiv.org/content/10.1101/2023.05.24.542179v1)
- **Developed by**: Minkyung Baek, Ivan Anishchenko, Ian R. Humphreys, Qian Cong, David Baker, and Frank DiMaio
- **Model type**: Three-track RoseTTAFold2 MSA/pair trunk with iterative SE(3) structure refinement
- **Original Repository**: [uw-ipd/RoseTTAFold2](https://github.com/uw-ipd/RoseTTAFold2)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

Run protein structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="oteam/rosettafold2")
result = pipeline(protein)
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"], prediction.structure)
```

Pass protein MSAs with `msa=` and aligned templates with `templates=`.

## Training Details

### Training Data

RoseTTAFold2 was trained on PDB protein structures published before 30 April 2020 (approximately 280,000 structures in 20,000 clusters) together with 3.6M high-confidence AlphaFold2-predicted UniRef50 monomer distillation structures.

### Training Procedure

RoseTTAFold2 trains with distogram, masked amino-acid recovery, backbone and all-atom FAPE, PAE, pLDDT, binding probability, bond geometry, and Lennard-Jones clash losses in two phases (100,000 steps at crop 256 followed by 50,000 steps at crop 384 with bond and clash terms).

OFoldX exposes this multitask objective through [`RosettaFold2Loss`][ofoldx.models.rosettafold2.RosettaFold2Loss], [`rosettafold2_loss`][ofoldx.models.rosettafold2.rosettafold2_loss], and [`RosettaFold2StructureTarget`][ofoldx.models.rosettafold2.RosettaFold2StructureTarget]: masked MSA query-token cross-entropy (`3.0`), `c6d` distogram/orientogram cross-entropy (`1.0`), backbone FAPE (`10.0`), all-atom FAPE (`10.0`), PAE (`0.1`), torsion angle (`10.0`), all-atom lDDT (`0.1`), Lennard-Jones (`0.02`), hydrogen-bond (`0.05`), and backbone bond geometry (`0.1`).

## Citation

```bibtex
@article{baek2023rosettafold2,
  author = {Baek, Minkyung and Anishchenko, Ivan and Humphreys, Ian R. and others},
  title = {Efficient and accurate prediction of protein structure using RoseTTAFold2},
  journal = {bioRxiv},
  year = {2023},
  doi = {10.1101/2023.05.24.542179}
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

Please contact the authors of the [RoseTTAFold2 paper](https://www.biorxiv.org/content/10.1101/2023.05.24.542179v1) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rosettafold2.RosettaFold2Loss]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2Loss
[ofoldx.models.rosettafold2.rosettafold2_loss]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.rosettafold2_loss
[ofoldx.models.rosettafold2.RosettaFold2StructureTarget]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2StructureTarget
