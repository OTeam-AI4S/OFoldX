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

# Mol-1

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of the [Mol-1: Open Frontier Biomolecular Intelligence](https://github.com/molence/Mol-1/blob/main/assets/report.pdf) by Molence Bio.

The OFFICIAL repository of Mol-1 is at [molence/Mol-1](https://github.com/molence/Mol-1).

**The team releasing Mol-1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

Mol-1 combines atom and token embeddings with an MSA-conditioned recycled PairMixer and Pairformer trunk, EDM coordinate diffusion, and distogram and confidence heads.
The first eight trunk blocks update the pair representation at width 448.
The remaining 40 blocks operate at width 320, with learned projections between widths.
The released checkpoint also supports aligned structural templates.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Model Specification

| PairMixer Blocks | Pairformer Blocks | MSA Stages | Template Blocks | Confidence Blocks | Single Size | Pair Sizes | Trunk Passes | Sampling Steps | Num Parameters (M) |
| ---------------- | ----------------- | ---------- | --------------- | ----------------- | ----------- | ---------- | ------------ | -------------- | ------------------ |
| 8                | 40                | 4          | 2               | 4                 | 384         | 448, 320   | 20           | 200            | 576.949            |

### Links

- **Code**: [ofoldx.models.mol1](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/mol1)
- **Paper**: [Mol-1: Open Frontier Biomolecular Intelligence](https://github.com/molence/Mol-1/blob/main/assets/report.pdf)
- **Developed by**: Molence Bio
- **Model type**: PairMixer- and Pairformer-based all-atom biomolecular structure predictor with EDM coordinate diffusion
- **Original Repository**: [molence/Mol-1](https://github.com/molence/Mol-1)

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
pipeline = ofoldx.pipeline("fold", model="./mol-1-base")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

Atoms must have known elements and formal charges.

### Downstream Use

#### Alignment and Template Evidence

Pass prepared protein or RNA alignments as `msa=` and aligned protein templates as `templates=` in the pipeline call.

## Training Details

Mol-1 is trained for biomolecular structure prediction with coordinate denoising, distogram, and confidence objectives.

### Training Data

Mol-1 was trained on experimentally determined [PDB](https://www.rcsb.org/) structures released before 30 September 2021 and curated synthetic data.
The training data were filtered for quality and molecular coverage.

### Training Procedure

Training jointly increased the structural crop size and shifted the distribution of recycling iterations toward deeper trajectories.
This allowed the model to learn from larger structural contexts and greater iterative refinement.

## Citation

```bibtex
@techreport{molence2026mol1,
  author = {{Molence Bio}},
  title = {Mol-1: Open Frontier Biomolecular Intelligence},
  institution = {Molence Bio},
  year = {2026},
  url = {https://github.com/molence/Mol-1/blob/main/assets/report.pdf},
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

Please contact the authors of the [Mol-1 paper](https://github.com/molence/Mol-1/blob/main/assets/report.pdf) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
