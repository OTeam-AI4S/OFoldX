---
tags:
  - Biology
  - Inverse Folding
  - Protein Design
  - Nucleic Acid Design
  - Ligand Design
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# OInvFold

Pre-trained models for polymer inverse folding and provisional ligand atom-element assignment from fixed coordinates.

## Disclaimer

This is the **Official Release** of OInvFold by Valhalla Technology.

The model is described in [ODesign: A World Model for Biomolecular Interaction Design](https://arxiv.org/abs/2510.22304) by Odin Zhang, Xujun Zhang, Haitao Lin, Cheng Tan, Qinghan Wang, Yuanle Mo, and Qiantai Feng.

The OFFICIAL repository of OInvFold is at [The-Institute-for-AI-Molecular-Design/ODesign](https://github.com/The-Institute-for-AI-Molecular-Design/ODesign).

## Model Details

OInvFold predicts protein, DNA, or RNA identities, or ligand atom elements, from fixed coordinates.
Polymer and ligand checkpoints use separate graph models with geometric message passing.
Polymer decoding produces molecular sequence designs; ligand decoding produces ordered element assignments with unresolved bonds, formal charges, and chemical component identities.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/oinvfold-protein](https://huggingface.co/oteam/oinvfold-protein)**: Protein sequence design.
- **[oteam/oinvfold-dna](https://huggingface.co/oteam/oinvfold-dna)**: DNA sequence design.
- **[oteam/oinvfold-rna](https://huggingface.co/oteam/oinvfold-rna)**: RNA sequence design.
- **[oteam/oinvfold-ligand](https://huggingface.co/oteam/oinvfold-ligand)**: Provisional ligand atom-element assignment.

### Model Specification

| Variant | Hidden Size | Encoder Blocks | Attention Heads | Virtual Atoms | Released Output Classes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------- | ----------- | -------------- | --------------- | ------------- | ----------------------- | ------------------ | --------- | -------- |
| Polymer | 128         | 12             | 4               | 32            | 25                      | 8.374              | —         | —        |
| Ligand  | 128         | 12             | 4               | 32            | 37                      | 6.429              | 0.201     | 0.100    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.oinvfold](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/oinvfold)
- **Paper**: [ODesign: A World Model for Biomolecular Interaction Design](https://arxiv.org/abs/2510.22304)
- **Developed by**: Odin Zhang, Xujun Zhang, Haitao Lin, Cheng Tan, Qinghan Wang, Yuanle Mo, Qiantai Feng, Gang Du, Yuntao Yu, Zichang Jin, Ziyi You, Peicong Lin, Yijie Zhang, Yuyang Tao, Shicheng Chen, Jack Xiaoyu Chen, Chenqing Hua, Weibo Zhao, Runze Ma, Yunpeng Xia, Kejun Ying, Jun Li, Yundian Zeng, Lijun Lang, Peichen Pan, Hanqun Cao, Zihao Song, Bo Qiang, Jiaqi Wang, Pengfei Ji, Lei Bai, Jian Zhang, Chang-yu Hsieh, Pheng Ann Heng, Siqi Sun, Tingjun Hou, and Shuangjia Zheng
- **Model type**: Geometric graph models for polymer inverse folding and ligand atom-element assignment
- **Original Repository**: [The-Institute-for-AI-Molecular-Design/ODesign](https://github.com/The-Institute-for-AI-Molecular-Design/ODesign)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Polymer Inverse Folding

You can use this model directly with a pipeline for protein inverse folding:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("backbone.cif")
pipeline = ofoldx.pipeline("design", model="oteam/oinvfold-protein")
result = pipeline(structure, use_beam=True, num_beams=4)
```

Each candidate contains its molecular target, design record, and total and mean log probabilities.
Greedy decoding returns one candidate; beam decoding returns candidates in rank order.

#### Ligand Element Assignment

You can use this model directly with a pipeline for ligand element assignment:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("ligand.cif")
pipeline = ofoldx.pipeline("design", model="oteam/oinvfold-ligand")
result = pipeline(structure)
```

Candidates retain atom identifiers and coordinates with predicted elements and probabilities.
Bond topology, formal charge, and canonical component identity remain unresolved; the output is a provisional atom assignment.

### Downstream Use

#### Provisional Atom Coordinates

Call [`OInvFoldLigandPipeline.design`][ofoldx.models.oinvfold.OInvFoldLigandPipeline.design] with provisional coordinates and caller-defined `slot_ids` when the atoms do not yet belong to a canonical molecular graph.
The returned assignments keep those identifiers and unresolved connectivity.

## Training Details

OInvFold is trained to assign polymer residue identities or ligand atom elements from fixed molecular coordinates.

### Training Data

OInvFold is described in the ODesign technical report as the inverse-folding module of the ODesign framework (Appendix A.2.5).
The report describes the ODesign training corpus of experimentally determined PDB crystal structures and AlphaFold2/OpenFold distilled structures, but it does not separately specify the datasets used to train OInvFold.

### Training Procedure

OInvFold converts global Cartesian coordinates into modality-specific local coordinate frames and processes them with a shared SE(3)-equivariant graph neural network and PCA-derived virtual global frames.
It autoregressively decodes protein, DNA, and RNA sequences and performs non-autoregressive parallel element and chemical-property prediction for ligands.
The paper does not report a separate OInvFold training objective, optimizer, step count, or schedule; in ODesign, OInvFold is applied after backbone generation to assign sequences or element types.

## Citation

```bibtex
@misc{zhang2025odesign,
  title={ODesign: A World Model for Biomolecular Interaction Design},
  author={Zhang, Odin and Zhang, Xujun and Lin, Haitao and others},
  year={2025},
  eprint={2510.22304},
  archivePrefix={arXiv},
  primaryClass={q-bio.BM}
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

Please contact the authors of the [ODesign paper](https://arxiv.org/abs/2510.22304) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream ODesign repository and its OInvFold checkpoints are released under the [Apache License 2.0](https://github.com/The-Institute-for-AI-Molecular-Design/ODesign/blob/main/LICENSE).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.oinvfold.OInvFoldLigandPipeline.design]: https://ofoldx.valtech.ai/models/oinvfold/#ofoldx.models.oinvfold.OInvFoldLigandPipeline.design
