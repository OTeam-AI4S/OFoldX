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

# Protenix

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of the [Protenix - Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction](https://doi.org/10.1101/2025.01.08.631967) by ByteDance AML AI4Science Team, Xinshi Chen, et al.

The OFFICIAL repository of Protenix is at [bytedance/Protenix](https://github.com/bytedance/Protenix).

**The team releasing Protenix did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

Protenix combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, EDM coordinate diffusion, and distogram and confidence heads.
Both v1.0 checkpoints and Protenix-v2 also support aligned structural templates.
Separate structure-conditioned and constraint variants provide additional structural evidence.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/protenix](https://huggingface.co/oteam/protenix)**: The default v1.0 all-atom structure predictor.
- **[oteam/protenix-20250630](https://huggingface.co/oteam/protenix-20250630)**: The v1.0 model trained on a later data cutoff.
- **[oteam/protenix-v0.5](https://huggingface.co/oteam/protenix-v0.5)**: The v0.5 base model, also available as [oteam/protenix-base](https://huggingface.co/oteam/protenix-base).
- **[oteam/protenix-constraint](https://huggingface.co/oteam/protenix-constraint)**: The v0.5 model with constraint conditioning.
- **[oteam/protenix-mini-tmpl](https://huggingface.co/oteam/protenix-mini-tmpl)**: The v0.5 mini model with structure conditioning.

Protenix-v2, Mini, Tiny, Mini ESM, and Mini ISM require a local OFoldX repository converted from the original checkpoint.
The Mini ESM and Mini ISM variants also require the ESM2 checkpoint.

### Model Specification

| Variant                  | Pairformer Blocks | MSA Stages | Single Size | Pair Size | Trunk Passes | Num Parameters (M) |
| ------------------------ | ----------------- | ---------- | ----------- | --------- | ------------ | ------------------ |
| Base v0.5                | 48                | 4          | 384         | 128       | 10           | 368.153            |
| Constraint v0.5          | 48                | 4          | 384         | 128       | 10           | 368.369            |
| Base v1.0                | 48                | 4          | 384         | 128       | 10           | 368.579            |
| Mini v0.5                | 16                | 1          | 384         | 128       | 4            | 134.132            |
| Mini ESM / ISM v0.5      | 16                | 1          | 384         | 128       | 4            | 2968.029           |
| Structure condition v0.5 | 16                | 1          | 384         | 128       | 4            | 134.242            |
| Tiny v0.5                | 8                 | 1          | 384         | 128       | 4            | 109.565            |
| Protenix-v2              | 48                | 4          | 384         | 256       | 10           | 464.564            |

Parameter counts include the frozen ESM2 encoder for the Mini ESM and ISM variants.

### Links

- **Code**: [ofoldx.models.protenix](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/protenix)
- **Paper**: [Protenix - Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction](https://doi.org/10.1101/2025.01.08.631967), [Protenix-Mini: Efficient Structure Predictor via Compact Architecture, Few-Step Diffusion and Switchable pLM](https://arxiv.org/abs/2507.11839), [Protenix-v1: Toward High-Accuracy Open-Source Biomolecular Structure Prediction](https://doi.org/10.64898/2026.02.05.703733), [Protenix-v2: Broadening the Reach of Structure Prediction and Biomolecular Design](https://doi.org/10.64898/2026.04.10.717613)
- **Developed by**: ByteDance AML AI4Science Team, Xinshi Chen, Yuxuan Zhang, Chan Lu, Wenzhi Ma, Jiaqi Guan, Chengyue Gong, Jincai Yang, Hanyu Zhang, Ke Zhang, Shenghao Wu, Kuangqi Zhou, Yanping Yang, Zhenyu Liu, Lan Wang, Bo Shi, Shaochen Shi, and Wenzhi Xiao
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with optional learned constraints
- **Original Repository**: [bytedance/Protenix](https://github.com/bytedance/Protenix)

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
pipeline = ofoldx.pipeline("fold", model="oteam/protenix")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

Atoms must have known elements and formal charges.

### Downstream Use

#### Chemical Guidance

You can enable training-free chemical guidance during sampling:

```python
import ofoldx
from ofoldx.io import read_structure
from ofoldx.models.protenix import ProtenixTfgGuidance

structure, report = read_structure("input.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/protenix")
result = pipeline(structure, tfg_guidance=ProtenixTfgGuidance(), seed=1016)
```

Guidance is disabled by default and can be configured through `ProtenixTfgGuidance`.

The v1.0 and v2 checkpoints accept `templates=`.
Structure-conditioned repositories accept `structure_condition=` with an in-memory structure.
Constraint repositories accept [`ProtenixAtomContact`][ofoldx.models.protenix.ProtenixAtomContact] records for `atom_contacts`, [`ProtenixTokenContact`][ofoldx.models.protenix.ProtenixTokenContact] records for `token_contacts`, and [`ProtenixPocket`][ofoldx.models.protenix.ProtenixPocket] for `pocket`.
They also accept `substructure=`.
The upstream Mini Template checkpoint uses the structure-conditioned graph.

## Training Details

Protenix is trained with coordinate, geometric, distogram, and confidence objectives in a staged training program.

### Training Data

The Protenix training data includes biomolecular structures from the [PDB](https://www.rcsb.org/) and AlphaFold 2 protein monomer predictions used for distillation.
The [upstream training guide](https://github.com/bytedance/Protenix/blob/main/docs/training_inference_instructions.md) describes data preparation.

### Training Procedure

Protenix was trained with coordinate denoising, geometric, distogram, and confidence objectives.
In the original training, the authors trained the structure model initially and then fine-tuned it with larger crops, followed by a confidence-head fine-tuning stage.
The three stages used 75,000, 15,000, and 4,000 steps, respectively.

## Citation

```bibtex
@article{protenix2025advancing,
  author = {{ByteDance AML AI4Science Team} and Chen, Xinshi and Zhang, Yuxuan and others},
  title = {Protenix - Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction},
  year = {2025},
  doi = {10.1101/2025.01.08.631967},
  journal = {bioRxiv}
}

@misc{gong2025protenixmini,
  author = {Gong, Chengyue and Chen, Xinshi and Zhang, Yuxuan and Song, Yuxuan and Zhou, Hao and Xiao, Wenzhi},
  title = {Protenix-Mini: Efficient Structure Predictor via Compact Architecture, Few-Step Diffusion and Switchable pLM},
  year = {2025},
  eprint = {2507.11839},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2507.11839}
}

@article{zhang2026protenixv1,
  author = {{Protenix Team} and Zhang, Yuxuan and Gong, Chengyue and Zhang, Hanyu and others},
  title = {Protenix-v1: Toward High-Accuracy Open-Source Biomolecular Structure Prediction},
  year = {2026},
  doi = {10.64898/2026.02.05.703733},
  journal = {bioRxiv}
}

@article{zhang2026protenixv2,
  author = {Zhang, Yuxuan and Gong, Chengyue and Sun, Jinyuan and others},
  title = {Protenix-v2: Broadening the Reach of Structure Prediction and Biomolecular Design},
  year = {2026},
  doi = {10.64898/2026.04.10.717613},
  journal = {bioRxiv}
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

Please contact the authors of the [Protenix paper](https://doi.org/10.1101/2025.01.08.631967) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.protenix.ProtenixAtomContact]: https://ofoldx.valtech.ai/models/protenix/#ofoldx.models.protenix.ProtenixAtomContact
[ofoldx.models.protenix.ProtenixPocket]: https://ofoldx.valtech.ai/models/protenix/#ofoldx.models.protenix.ProtenixPocket
[ofoldx.models.protenix.ProtenixTokenContact]: https://ofoldx.valtech.ai/models/protenix/#ofoldx.models.protenix.ProtenixTokenContact
