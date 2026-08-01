---
tags:
  - Biology
  - Protein Design
  - Nucleic Acid Design
  - Ligand Design
  - Biomolecular Structure
  - Diffusion
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# ODesign

Pre-trained model for biomolecular interaction design through coordinate diffusion followed by sequence or element assignment.

## Disclaimer

This is the **Official Release** of ODesign by the Valhalla Technology.

The model is described in [ODesign: A World Model for Biomolecular Interaction Design](https://arxiv.org/abs/2510.22304) by Odin Zhang, et al.

The OFFICIAL repository of ODesign is at [The-Institute-for-AI-Molecular-Design/ODesign](https://github.com/The-Institute-for-AI-Molecular-Design/ODesign).

## Model Details

ODesign uses an all-atom diffusion model for biomolecular interaction design.
Its variants support different designed molecules and either rigid or flexible receptor context.
Inverse-folding models assign sequences or elements to the generated structures.

The protein routes use ProteinMPNN without ligand atom context and LigandMPNN otherwise.
The released DNA route uses OInvFold, the RNA route uses gRNAde, and the provisional ligand route uses ligand OInvFold.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/odesign-protein-flex](https://huggingface.co/oteam/odesign-protein-flex)**: Protein backbone generation with flexible receptor context and MPNN sequence assignment.
- **[oteam/odesign-protein-rigid](https://huggingface.co/oteam/odesign-protein-rigid)**: Protein backbone generation with rigid receptor context and the same context-selected MPNN assignment.
- **[oteam/odesign-dna-rigid](https://huggingface.co/oteam/odesign-dna-rigid)** and **[oteam/odesign-rna-rigid](https://huggingface.co/oteam/odesign-rna-rigid)**: Nucleic-acid generation with the same rigid-receptor backbone weights.
  The DNA pipeline uses OInvFold for sequence assignment, and the RNA pipeline uses gRNAde.
- **[oteam/odesign-ligand-rigid](https://huggingface.co/oteam/odesign-ligand-rigid)**: Provisional ligand coordinate generation with rigid context and element assignment.

### Model Specification

| Single Size | Pair Size | Pairformer Blocks | MSA Stages | Token Denoiser Blocks | Atom Encoder Blocks | Atom Decoder Blocks | Num Parameters (M) |
| ----------- | --------- | ----------------- | ---------- | --------------------- | ------------------- | ------------------- | ------------------ |
| 384         | 128       | 48                | 4          | 24                    | 3                   | 3                   | 355.717            |

The parameter count is for the coordinate-generation model.

### Links

- **Code**: [ofoldx.models.odesign](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/odesign)
- **Paper**: [ODesign: A World Model for Biomolecular Interaction Design](https://arxiv.org/abs/2510.22304)
- **Developed by**: Odin Zhang, Xujun Zhang, Haitao Lin, Cheng Tan, Qinghan Wang, Yuanle Mo, Qiantai Feng, Gang Du, Yuntao Yu, Zichang Jin, Ziyi You, Peicong Lin, Yijie Zhang, Yuyang Tao, Shicheng Chen, Jack Xiaoyu Chen, Chenqing Hua, Weibo Zhao, Runze Ma, Yunpeng Xia, Kejun Ying, Jun Li, Yundian Zeng, Lijun Lang, Peichen Pan, Hanqun Cao, Zihao Song, Bo Qiang, Jiaqi Wang, Pengfei Ji, Lei Bai, Jian Zhang, Chang-yu Hsieh, Pheng Ann Heng, Siqi Sun, Tingjun Hou, and Shuangjia Zheng
- **Model type**: All-atom coordinate diffusion with sequence or element assignment
- **Original Repository**: [The-Institute-for-AI-Molecular-Design/ODesign](https://github.com/The-Institute-for-AI-Molecular-Design/ODesign)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Polymer Design

You can use this model directly with a pipeline for polymer design:

```python
import ofoldx
from ofoldx.io import read_structure
from ofoldx.models.design import PositionSelection

structure, _ = read_structure("complex.cif")
pipeline = ofoldx.pipeline("design", model="oteam/odesign-protein-flex")
result = pipeline(structure, design=PositionSelection(instances=("B",)), num_backbones=2, num_sequences=4, seed=1016)
```

Protein, DNA and RNA candidates contain canonical `Structure` predictions and the inverse folder's named scores.
Without a `design` selection, every position of the route's monomer type is generated.
For de novo generation, supply a typed `PolymerSequence` of unknown residues; the [chemistry guide](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/chemistry/README.md) describes these inputs.

Rigid context remains fixed, while flexible context can move.

#### Provisional Ligand Design

You can use this model directly with a pipeline for provisional ligand design:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("pocket.cif")
pipeline = ofoldx.pipeline("design", model="oteam/odesign-ligand-rigid")
result = pipeline(structure, generated_atoms=range(8, 17), seed=1016)
```

Ligand candidates contain ordered coordinates, predicted elements, per-atom probabilities and pair bond logits.
Their bonds, formal charges and chemical-component identities remain undetermined; they are provisional designs.

### Downstream Use

#### Alternative Inverse Folding

`ODesignOInvFoldProteinPipeline` and `ODesignOInvFoldRnaPipeline` combine ODesign generation with OInvFold for protein and RNA sequence design.
The backbone component can also be used independently for coordinate generation.
See the [pipeline guide](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/pipelines/README.md) for component loading and staged execution.

## Training Details

ODesign was trained with coordinate denoising and auxiliary bond and distance reconstruction objectives.

### Training Data

ODesign was trained on [PDB](https://www.rcsb.org/) crystal structures released before 30 September 2021 and distilled structures predicted by AlphaFold 2 and OpenFold.
The [official repository](https://github.com/The-Institute-for-AI-Molecular-Design/ODesign#training) provides the training data.

### Training Procedure

ODesign was trained with coordinate denoising, distogram, bond-length, local distance, and ligand-bond reconstruction losses.
Training used masking at multiple structural levels to represent different molecular design tasks.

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

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
