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

# OpenDDE v1

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of the [Folding, Reasoning, and Scaling with Open-source Drug Discovery Engine](https://arxiv.org/abs/2607.03787) by the OpenDDE Project, Aureka AI Research.

The OFFICIAL repository of OpenDDE v1 is at [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE).

**The team releasing OpenDDE v1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

OpenDDE v1 combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, structural-token expansion and refinement, EDM coordinate diffusion, and distogram and confidence heads.
The pipeline predicts coordinates from fixed input molecules and can use aligned structural templates.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Model Specification

| Pairformer Blocks | MSA Stages | Single Size | Pair Size | Trunk Passes | Num Parameters (M) |
| ----------------- | ---------- | ----------- | --------- | ------------ | ------------------ |
| 48                | 4          | 384         | 384       | 10           | 655.709            |

### Links

- **Code**: [ofoldx.models.opendde1](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/opendde1)
- **Paper**: [Folding, Reasoning, and Scaling with Open-source Drug Discovery Engine](https://arxiv.org/abs/2607.03787)
- **Developed by**: OpenDDE Project, Aureka AI Research
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with structural-token refinement
- **Original Repository**: [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

The example assumes a local OFoldX repository converted from the original checkpoint.

You can use this model directly with a pipeline for all-atom structure prediction:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("input.cif")
pipeline = ofoldx.pipeline("fold", model="./opendde1")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

Atoms must have known elements and formal charges.

## Training Details

OpenDDE v1 is trained for biomolecular structure prediction.

### Training Data

OpenDDE v1 was trained on weighted [PDB](https://www.rcsb.org/) structures, AlphaFold Database multimer predictions, reproduced Teddymer structures, MGnify monomers, Swiss-Prot entries, disordered motifs, and SAbDab antibody structures.
Ground-truth structures and template databases were filtered to a September 2021 cutoff.

### Training Procedure

OpenDDE v1 was trained with coordinate denoising and confidence objectives, together with smooth lDDT and shape-complementarity losses.
Training used a warmup followed by four stages, shifting from experimental structures toward distilled data and then back toward experimental and task-specific data while increasing crop size.
The final stage included a confidence-only branch and a full-model branch with a larger crop.
Training used 400 NVIDIA Ampere GPUs for six weeks and 64 NVIDIA Hopper GPUs for one additional week.

## Citation

```bibtex
@article{opendde2026,
  author = {{OpenDDE Project, Aureka AI Research}},
  title = {Folding, Reasoning, and Scaling with Open-source Drug Discovery Engine},
  journal = {arXiv preprint arXiv:2607.03787},
  year = {2026},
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

Please contact the authors of the [OpenDDE v1 paper](https://arxiv.org/abs/2607.03787) for questions or comments on the paper/model.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The original OpenDDE v1 checkpoint is licensed under the [Apache License 2.0](https://github.com/aurekaresearch/OpenDDE/blob/main/LICENSE).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
