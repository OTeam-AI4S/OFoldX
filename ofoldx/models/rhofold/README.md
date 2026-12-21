---
tags:
  - Biology
  - RNA
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RhoFold+

Pre-trained model for single-RNA three-dimensional structure prediction.

## Disclaimer

This is an UNOFFICIAL implementation of RhoFold+, as described in [Accurate RNA 3D structure prediction using a language model-based deep learning approach](https://www.nature.com/articles/s41592-024-02487-0) by Tao Shen, Zhihang Hu, Siqi Sun, Di Liu, and Yu Li.

The OFFICIAL repository of RhoFold+ is at [ml4bio/RhoFold](https://github.com/ml4bio/RhoFold).

**The team releasing RhoFold+ did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RhoFold+ embeds a single standard RNA query (A, C, G, U) and optional RNA MSA with a frozen MultiMolecule RNA-FM representation, refines the MSA and pair representations through a recycled Evoformer-style trunk, and predicts backbone frames, torsion angles, all-atom residue coordinates, per-residue pLDDT, secondary-structure probabilities, and pairwise distance maps.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rhofold](https://huggingface.co/oteam/rhofold)**: Released RhoFold+ model bundled with its frozen RNA-FM encoder.

### Model Specification

| MSA Depth | Trunk Blocks | Recycling Cycles | Pair Width | MSA Width | Single Width | Structure Module Blocks | Residue Coordinate Slots | Distance Bins | Num Parameters (M) | FLOPs (G) | MACs (G) |
| --------- | ------------ | ---------------- | ---------- | --------- | ------------ | ----------------------- | ------------------------ | ------------- | ------------------ | --------- | -------- |
| 128       | 12           | 10               | 128        | 256       | 384          | 8                       | 23                       | 40            | 126.552            | 16.940    | 8.433    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rhofold](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rhofold)
- **Paper**: [Accurate RNA 3D structure prediction using a language model-based deep learning approach](https://www.nature.com/articles/s41592-024-02487-0)
- **Developed by**: Tao Shen, Zhihang Hu, Siqi Sun, Di Liu, Felix Wong, Jiuming Wang, Jiayang Chen, Yixuan Wang, Liang Hong, Jin Xiao, Liangzhen Zheng, Tejas Krishnamoorthi, Irwin King, Sheng Wang, Peng Yin, James J. Collins, and Yu Li
- **Model type**: RNA-FM-conditioned Evoformer and invariant-point-attention RNA structure predictor
- **Original Repository**: [ml4bio/RhoFold](https://github.com/ml4bio/RhoFold)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

Run single-RNA structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

rna = polymer_sequence("ACGUACGU", MonomerType.RNA)
pipeline = ofoldx.pipeline("fold", model="oteam/rhofold")
result = pipeline(rna)
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"], prediction.structure)
```

Pass RNA MSAs with `msa=`. Optional Amber relaxation is disabled by default and can be enabled via [`RhoFoldProcessorConfig`][ofoldx.models.rhofold.RhoFoldProcessorConfig] (`relax=True`).

## Training Details

### Training Data

RhoFold+ was trained on 5,583 single-chain RNA structures curated from the PDB (BGSU 2022-04-13; 782 clusters at 80% identity) together with 27,732 self-distillation sequences from RNAStralign and bpRNA-1M.
Its RNA-FM encoder was pretrained on over 23.7 million non-coding RNA sequences from RNAcentral100.

### Training Procedure

RNA-FM (12 blocks, width 640, 20 heads) was pretrained with masked language modeling for one month on eight A100 GPUs.
RhoFold+ trains with masked-token recovery, 40-bin P/C4/N distance distributions, secondary-structure, FAPE, base-pair distance, clash, and pLDDT losses using Adam (learning rate `0.0003`) for 300,000 iterations with batch size 16.
Training objectives are exposed as [`RhoFoldLoss`][ofoldx.models.rhofold.RhoFoldLoss], [`rhofold_loss`][ofoldx.models.rhofold.rhofold_loss], and [`RhoFoldStructureTarget`][ofoldx.models.rhofold.RhoFoldStructureTarget].

## Citation

```bibtex
@article{shen2024rhofold,
  author = {Shen, Tao and Hu, Zhihang and Sun, Siqi and others},
  title = {Accurate RNA 3D structure prediction using a language model-based deep learning approach},
  journal = {Nature Methods},
  volume = {21},
  number = {12},
  pages = {2287--2298},
  year = {2024},
  doi = {10.1038/s41592-024-02487-0}
}

@article{chen2022rnafm,
  author = {Chen, Jiayang and Hu, Zhihang and Sun, Siqi and others},
  title = {Interpretable RNA Foundation Model from Unannotated Data for Highly Accurate RNA Structure and Function Predictions},
  journal = {arXiv preprint arXiv:2204.00300},
  year = {2022},
  doi = {10.48550/arXiv.2204.00300}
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

Please contact the authors of the [RhoFold+ paper](https://www.nature.com/articles/s41592-024-02487-0) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rhofold.RhoFoldLoss]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldLoss
[ofoldx.models.rhofold.RhoFoldProcessorConfig]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldProcessorConfig
[ofoldx.models.rhofold.RhoFoldStructureTarget]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldStructureTarget
[ofoldx.models.rhofold.rhofold_loss]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.rhofold_loss
