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

# OpenDDE v2

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of the [OpenDDE-v2: Closing the Loop for Recursive Learning on Biologics at Scale](https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf) by Aureka AI Research.

The OFFICIAL repository of OpenDDE v2 is at [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE).

**The team releasing OpenDDE v2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

OpenDDE v2 combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, structural-token expansion and refinement, EDM coordinate diffusion, and distogram and confidence heads.
The pipeline predicts coordinates from fixed input molecules and can use aligned structural templates and distance constraints.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Model Specification

| Pairformer Blocks | MSA Stages | Single Size | Pair Size | Trunk Passes | Num Parameters (M) |
| ----------------- | ---------- | ----------- | --------- | ------------ | ------------------ |
| 48                | 4          | 512         | 512       | 10           | 1021.018           |

### Links

- **Code**: [ofoldx.models.opendde2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/opendde2)
- **Paper**: [OpenDDE-v2: Closing the Loop for Recursive Learning on Biologics at Scale](https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf)
- **Developed by**: Aureka AI Research
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with structural-token refinement
- **Original Repository**: [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE)

## Weights Availability

The OpenDDE 2 model weights and parameters are proprietary to Aureka Biotechnologies, Inc. and are not licensed under an Open Source license approved by the Open Source Initiative (OSI).

Accordingly, the OFoldX project does not host or redistribute these model weights.

To use this model with OFoldX, you must independently obtain the parameters directly from Aureka Biotechnologies, Inc. subject to the OpenDDE-v2 Community License, and convert them locally using `ofoldx.models.opendde2.convert`.
Your use of the converted weights remains strictly governed by the upstream license terms.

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
pipeline = ofoldx.pipeline("fold", model="./opendde2")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

Atoms must have known elements and formal charges.

### Downstream Use

#### Distance Constraints

Pass pair and site distance constraints to condition structure prediction:

```python
from ofoldx.data import ComponentRef
from ofoldx.models.opendde2 import OpenDDE2PairDistanceConstraint, OpenDDE2SiteDistanceConstraint

pair = OpenDDE2PairDistanceConstraint((ComponentRef("A", 0),), (ComponentRef("B", 0),), max_distance=10.0)
site = OpenDDE2SiteDistanceConstraint(("A",), (ComponentRef("B", 1),), max_distance=12.0)
result = pipeline(structure, pair_constraints=[pair], site_constraints=[site], seed=1016)
```

Constraint endpoints can select a chain, component, or token-centre atom.
Distances are in angstroms.

## Training Details

OpenDDE v2 is trained for biomolecular structure prediction.

### Training Data

OpenDDE v2 was trained on [PDB](https://www.rcsb.org/) structures released through 30 June 2025, together with AFDB-multimer, Teddymer, MGnify, Swiss-Prot, disordered-motif, and antibody–antigen datasets.
The released checkpoint also used a limited subset of distilled structures derived from Aureka's internal experiments.

### Training Procedure

Training used a warmup followed by five stages with different data mixtures and crop sizes.
Antibody–antigen data were introduced during the later stages, and the final stage included de novo design training.

## Citation

```bibtex
@techreport{aureka2026openddev2,
  author = {{Aureka AI Research}},
  title = {OpenDDE-v2: Closing the Loop for Recursive Learning on Biologics at Scale},
  institution = {Aureka AI Research},
  year = {2026},
  url = {https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf},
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

Please contact the authors of the [OpenDDE v2 technical report](https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf) for questions or comments on the paper/model.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
