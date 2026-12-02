---
tags:
  - Biology
  - RNA
  - DNA
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# OFoldNA

Pre-trained model for all-atom structure prediction of nucleic acids and protein–nucleic acid complexes.

## Disclaimer

This is the **Official Release** of OFoldNA by the Valhalla Technology.

The model is described in [Leveraging secondary-structure information for accurate nucleic acid structure prediction with OFoldNA](https://arxiv.org/abs/2609.37414) by Yuntao Yu, et al.

The OFFICIAL repository of OFoldNA is at [OTeam-AI4S/OFoldNA](https://github.com/OTeam-AI4S/OFoldNA).

## Model Details

OFoldNA uses a recycled Pairformer trunk with nucleic-acid secondary-structure conditioning and coordinate diffusion.
The model accepts optional base-pairing evidence and returns all-atom coordinates and confidence values.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Model Specification

| Pairformer Blocks | Template Blocks | Secondary-Structure Blocks | Single Size | Pair Size | Trunk Passes | Sampling Steps | Num Parameters (M) |
| ----------------- | --------------- | -------------------------- | ----------- | --------- | ------------ | -------------- | ------------------ |
| 48                | 2               | 2                          | 384         | 128       | 10           | 200            | 369.085            |

### Links

- **Code**: [ofoldx.models.ofoldna](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/ofoldna)
- **Paper**: [Leveraging secondary-structure information for accurate nucleic acid structure prediction with OFoldNA](https://arxiv.org/abs/2609.37414)
- **Developed by**: Yuntao Yu, Heqin Zhu, Zhiyuan Chen, Kejun Yin, Jianmin Wang, Weibo Zhao, Qinghan Wang, Ziyi You, Gang Du, Lijun Lang, and Odin Zhang
- **Model type**: Pairformer-based all-atom nucleic-acid structure predictor with secondary-structure conditioning
- **Original Repository**: [OTeam-AI4S/OFoldNA](https://github.com/OTeam-AI4S/OFoldNA)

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
pipeline = ofoldx.pipeline("fold", model="oteam/ofoldna")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

The `secondary_structure` argument takes dot-bracket notation for a single nucleic-acid instance, a mapping from instance identifiers to dot-bracket strings, or numerical pair maps on the prepared token axis.
Omit this argument to predict without external secondary-structure evidence.
The staged forward call also returns raw secondary-structure logits.

## Training Details

OFoldNA was trained with coordinate denoising and auxiliary secondary-structure prediction objectives for nucleic-acid structure prediction and protein–nucleic acid co-folding.

### Training Data

OFoldNA was trained on [PDB](https://www.rcsb.org/) structures containing DNA or RNA and released before 30 September 2021, with 11,758 mmCIF files in the data index.
The authors also trained a distillation-augmented variant using predicted protein–DNA, protein–RNA, and RNA structures.

### Training Procedure

All model parameters were trained jointly with a structure prediction objective and an auxiliary secondary-structure prediction loss.
Training used Adam for 40,000 steps on 16 NVIDIA A800 GPUs, with an exponential moving average of the model parameters.

## Citation

```bibtex
@article{valhallateam2026ofoldna,
  author = {Valhalla Technology},
  title = {Leveraging secondary-structure information for accurate nucleic acid structure prediction with OFoldNA},
  journal = {arXiv preprint arXiv:2609.37414},
  year = {2026},
  doi = {10.48550/arXiv.2609.37414},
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

Please contact the authors of the [OFoldNA paper](https://arxiv.org/abs/2609.37414) for questions or comments on the paper/model.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
