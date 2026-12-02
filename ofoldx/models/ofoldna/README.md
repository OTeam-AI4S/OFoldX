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

This is the **Official Release** of OFoldNA by Valhalla Technology.

The model is described in [Leveraging secondary-structure information for accurate nucleic acid structure prediction with OFoldNA](https://arxiv.org/abs/2609.37414) by the Valhalla Team.

The OFFICIAL repository of OFoldNA is at [OTeam-AI4S/OFoldNA](https://github.com/OTeam-AI4S/OFoldNA).

## Model Details

OFoldNA uses a recycled Pairformer trunk with nucleic-acid secondary-structure conditioning and coordinate diffusion.
The model accepts optional base-pairing evidence and returns all-atom coordinates and confidence values.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Model Specification

| Pairformer Blocks | Template Blocks | Secondary-Structure Blocks | Single Size | Pair Size | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | --------------- | -------------------------- | ----------- | --------- | ------------ | -------------- | ------------------ | --------- | -------- |
| 48                | 2               | 2                          | 384         | 128       | 10           | 200            | 369.085            | 2.673     | 1.333    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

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

OFoldNA is trained for nucleic-acid and protein–nucleic acid structure prediction with coordinate diffusion and an auxiliary secondary-structure prediction objective.

### Training Data

OFoldNA was trained on experimental [PDB](https://www.rcsb.org/) structures released before 30 September 2021 with resolution 9.0 Å or better and at least one DNA or RNA chain; the data index contained 11,758 mmCIF files.
A distillation-augmented variant adds pseudo-labeled examples from three sources: protein–DNA complexes built from 10 single-stranded DNA motifs per protein using JASPAR 2024 CORE profiles matched to two SELEX datasets, predicted with Boltz-1 and filtered to PDE ≤ 2.0, maximum interface PDE ≤ 1.0, and ipTM ≥ 0.70; protein–RNA pairs from CISBP-RNA and additional sequence-defined pairs predicted with OFoldNA, excluding clashes and requiring ranking score and ipTM ≥ 0.70, mean interface PAE ≤ 5.0 Å, 90th-percentile interface PAE ≤ 8.0 Å, and at least three protein–RNA residue contacts; and RNA monomers from CHANRG sequences and secondary structures predicted with OFoldNA-SS2TS, requiring pLDDT > 0.60 and base-pair F1 > 0.70.

### Training Procedure

All model parameters were trained jointly for 40,000 steps on 16 NVIDIA A800 GPUs (about 6 days) using Adam with learning rate 1e-3, β1 = 0.9, β2 = 0.95, weight decay 1e-8, the AlphaFold 3 learning-rate schedule with 1,000 warm-up steps, gradient-norm clipping at 10, and an exponential moving average with decay 0.999. The objective is L = L_base + λ_SS L_SS, where the auxiliary SS head applies masked binary cross-entropy to base-pairing states from the final recycling pair representation, excluding UNKNOWN entries; conditioning maps are randomly masked during training to support absent or partial SS input.
The same trained network supports three settings: OFoldNA (no externally supplied pairing map), OFoldNA-SS2TS (structure generation conditioned on a complete or partial pairing map, optionally with SS classifier-free guidance), and OFoldNA-SS (standalone RNA secondary-structure prediction from the auxiliary head). Ablations show the SS loss and SS embedder contribute to mean lDDT, and the distilled data add a further gain.

## Citation

```bibtex
@article{valhallateam2026ofoldna,
  author = {{Valhalla Team}},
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

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
