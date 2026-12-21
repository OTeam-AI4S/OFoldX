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

# OpenFold3

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of OpenFold3, as described in [OpenFold3-preview](https://github.com/aqlaboratory/openfold-3) by The OpenFold3 Team.

The OFFICIAL repository of OpenFold3 is at [aqlaboratory/openfold-3](https://github.com/aqlaboratory/openfold-3).

**The team releasing OpenFold3 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

OpenFold3 combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, template embeddings, coordinate diffusion, and distogram and confidence heads.
The model predicts atomic coordinates, pair distances, pLDDT, PAE, PDE, pTM, and ipTM.
Supported inputs include standard and non-canonical protein, RNA, and DNA chains, small molecules, and their complexes, with structural templates for protein chains.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/openfold3](https://huggingface.co/oteam/openfold3)**: OpenBind-0 parameters (`of3-ob-2025-06-30-174k.pt`), trained for 174,000 steps with a June 2025 training cutoff.
- **[oteam/openfold3-p2-155k](https://huggingface.co/oteam/openfold3-p2-155k)**: OpenFold3-preview2 parameters (`of3-p2-155k.pt`), trained for 155,000 steps.
- **[oteam/openfold3-p2-145k](https://huggingface.co/oteam/openfold3-p2-145k)**: Earlier OpenFold3-preview2 parameters (`of3-p2-145k.pt`).
- **[oteam/openfold3-p1](https://huggingface.co/oteam/openfold3-p1)**: Legacy OpenFold3-preview parameters (`of3_ft3_v1.pt`), trained for 78,000 steps.

### Model Specification

| Variant    | Pairformer Blocks | MSA Stages | Template Blocks | Denoiser Blocks | Single Size | Pair Size | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------- | ----------------- | ---------- | --------------- | --------------- | ----------- | --------- | ------------ | -------------- | ------------------ | --------- | -------- |
| OpenBind-0 | 48                | 4          | 2               | 24              | 384         | 128       | 4            | 200            | 368.297            | 1.360     | 0.678    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.openfold3](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/openfold3)
- **Paper**: [OpenFold3-preview2 Technical Report](https://portal.openfold.omsf.io/reports/of3p2_technical_report.pdf), [OpenBind-0 announcement](https://openbind.uk/news/blog-openbind-0-advancing-open-molecular-structure-prediction/)
- **Developed by**: The OpenFold3 Team
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with diffusion coordinate generation
- **Original Repository**: [aqlaboratory/openfold-3](https://github.com/aqlaboratory/openfold-3)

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
pipeline = ofoldx.pipeline("fold", model="oteam/openfold3")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.
Supply MSA pools with `msa=` and aligned structural templates with `templates=`.

## Training Details

OpenFold3 is trained for all-atom structure prediction with diffusion, distogram, and confidence objectives.

### Training Data

OpenFold3 uses biomolecular structures from the [PDB](https://www.rcsb.org/) together with monomer and RNA self-distillation datasets (MGnify 2025_03 and Rfam v15.1).
The preview2 recipe follows a 30 September 2021 cutoff; OpenBind-0 was trained on PDB data through 30 June 2025.

### Training Procedure

OpenFold3-preview2 follows the AlphaFold 3 supplementary training recipe (131,500 initial steps at 384 tokens, 8,000 steps at 640 tokens, and 15,500 steps at 768 tokens) on 256 NVIDIA H100 GPUs with bf16 mixed precision.
OpenBind-0 trained for 174,000 steps with a June 2025 cutoff and updated diffusion-transformer pair layer normalization.

[`OpenFold3Loss`][ofoldx.models.openfold3.OpenFold3Loss] and [`openfold3_loss`][ofoldx.models.openfold3.openfold3_loss] implement the AlphaFold 3 Section 3.7 objective following OpenFold3's reference `core/loss` defaults, with stop-gradients applied to trunk and coordinate inputs entering the confidence head (Algorithm 31).

## Citation

```bibtex
@software{openfold3-preview,
  title = {OpenFold3-preview},
  author = {{The OpenFold3 Team}},
  year = {2026},
  version = {0.5.0},
  doi = {10.5281/zenodo.17485509},
  url = {https://github.com/aqlaboratory/openfold-3},
}

@article{abramson2024accurate,
  author = {Abramson, Josh and Adler, Jonas and Dunger, Jack and others},
  title = {Accurate structure prediction of biomolecular interactions with AlphaFold 3},
  journal = {Nature},
  volume = {630},
  pages = {493--500},
  year = {2024},
  doi = {10.1038/s41586-024-07487-w}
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

Please contact the authors of the [OpenFold3 paper](https://github.com/aqlaboratory/openfold-3) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.openfold3.OpenFold3Loss]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3Loss
[ofoldx.models.openfold3.openfold3_loss]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.openfold3_loss
