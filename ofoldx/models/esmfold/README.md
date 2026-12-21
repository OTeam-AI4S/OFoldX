---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# ESMFold v1

Pre-trained model for single-sequence protein three-dimensional structure prediction.

## Disclaimer

This is an UNOFFICIAL implementation of ESMFold v1, as described in [Evolutionary-scale prediction of atomic-level protein structure with a language model](https://www.science.org/doi/10.1126/science.ade2574) by Zeming Lin, Halil Akin, Roshan Rao, and Brian Hie.

The OFFICIAL repository of ESMFold v1 is at [Biohub/esm-archive](https://github.com/Biohub/esm-archive).

**The team releasing ESMFold v1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

ESMFold v1 predicts protein structure directly from a single amino-acid sequence.
An ESM-2 protein language-model stem supplies sequence representations that condition a recycled folding trunk, an invariant-point-attention structure module, and distogram, predicted-TM, language-model, and per-atom pLDDT heads.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/esmfold](https://huggingface.co/oteam/esmfold)**: ESMFold v1 model with its 3B-parameter ESM-2 stem.

### Model Specification

| ESM-2 Layers | ESM-2 Embedding Width | ESM-2 Attention Heads | Trunk Blocks | Structure Module Blocks | IPA Heads | Recycling Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | --------------------- | --------------------- | ------------ | ----------------------- | --------- | ---------------- | ------------------ | --------- | -------- |
| 36           | 2560                  | 40                    | 48           | 8                       | 12        | 4                | 3525.238           | 131.659   | 65.763   |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.esmfold](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/esmfold)
- **Paper**: [Evolutionary-scale prediction of atomic-level protein structure with a language model](https://www.science.org/doi/10.1126/science.ade2574)
- **Developed by**: Zeming Lin, Halil Akin, Roshan Rao, Brian Hie, Zhongkai Zhu, Wenting Lu, Nikita Smetanin, Robert Verkuil, Ori Kabeli, Yaniv Shmueli, Allan dos Santos Costa, Maryam Fazel-Zarandi, Tom Sercu, Salvatore Candido, and Alexander Rives
- **Model type**: Single-sequence protein language model with recycled folding trunk and invariant-point-attention structure module
- **Original Repository**: [Biohub/esm-archive](https://github.com/Biohub/esm-archive)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

You can use this model directly with a pipeline for single-sequence protein structure prediction:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="oteam/esmfold")
result = pipeline(protein)
```

The result contains the decoded structure and available confidence values (`mean_plddt`, `ptm`, `plddt`, `plddt_per_atom`, `pae`, and `distogram`).

## Training Details

ESMFold trains a folding module on top of a frozen ESM-2 protein language model using structure prediction losses.

### Training Data

The 3B-parameter ESM-2 stem was pretrained on UniRef50 (September 2021 release) and is frozen during ESMFold training.
ESMFold was trained on PDB chains released up to 1 May 2020 with resolution 9 Å or better and length greater than 20 residues, clustered at 40% sequence identity (25,450 clusters covering 325,498 single chains), together with 13,477,259 AlphaFold2-predicted structures filtered to mean pLDDT > 70.

### Training Procedure

ESMFold uses 48 folding blocks and pools ESM-2 hidden states with learned layer weights before the folding blocks.
Training uses AlphaFold 2 FAPE and distogram losses together with pLDDT and pTM heads, training for 125,000 steps on 256-residue crops and fine-tuning for 25,000 steps on 384-residue crops with structural violation loss.
Training objectives are exposed as [`EsmFoldLoss`][ofoldx.models.esmfold.EsmFoldLoss], [`esmfold_loss`][ofoldx.models.esmfold.esmfold_loss], and [`EsmFoldStructureTarget`][ofoldx.models.esmfold.EsmFoldStructureTarget] (following Lin et al., _Science_ 2023, and OpenFold `openfold/utils/loss.py`, Apache-2.0).

## Citation

```bibtex
@article{lin2023evolutionary,
  author = {Lin, Zeming and Akin, Halil and Rao, Roshan and others},
  title = {Evolutionary-scale prediction of atomic-level protein structure with a language model},
  journal = {Science},
  volume = {379},
  number = {6637},
  pages = {1123--1130},
  year = {2023},
  doi = {10.1126/science.ade2574}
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

Please contact the authors of the [ESMFold v1 paper](https://www.science.org/doi/10.1126/science.ade2574) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.esmfold.EsmFoldLoss]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldLoss
[ofoldx.models.esmfold.EsmFoldStructureTarget]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldStructureTarget
[ofoldx.models.esmfold.esmfold_loss]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.esmfold_loss
