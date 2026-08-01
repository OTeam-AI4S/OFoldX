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

This is an UNOFFICIAL implementation of Protenix, as described in [Protenix - Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction](https://doi.org/10.1101/2025.01.08.631967) by ByteDance AML AI4Science Team, Xinshi Chen, and Yuxuan Zhang.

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
- **[oteam/protenix-mini](https://huggingface.co/oteam/protenix-mini)**: The compact v0.5 mini model.
- **[oteam/protenix-tiny](https://huggingface.co/oteam/protenix-tiny)**: The pruned v0.5 tiny model.
- **[oteam/protenix-mini-esm](https://huggingface.co/oteam/protenix-mini-esm)**: The v0.5 mini model with a frozen ESM2 encoder.
- **[oteam/protenix-mini-ism](https://huggingface.co/oteam/protenix-mini-ism)**: The v0.5 mini model with a frozen ISM encoder.
- **[oteam/protenix-mini-tmpl](https://huggingface.co/oteam/protenix-mini-tmpl)**: The v0.5 mini model with structure conditioning.

Protenix-v2 requires a local OFoldX repository converted from weights obtained from the rights holder; see [Weights Availability](#weights-availability).

### Model Specification

| Variant                  | Pairformer Blocks | MSA Stages | Single Size | Pair Size | Trunk Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------------------ | ----------------- | ---------- | ----------- | --------- | ------------ | ------------------ | --------- | -------- |
| Base v0.5                | 48                | 4          | 384         | 128       | 10           | 368.153            | 2.615     | 1.304    |
| Constraint v0.5          | 48                | 4          | 384         | 128       | 10           | 368.369            | —         | —        |
| Base v1.0                | 48                | 4          | 384         | 128       | 10           | 368.579            | —         | —        |
| Mini v0.5                | 16                | 1          | 384         | 128       | 4            | 134.132            | —         | —        |
| Mini ESM / ISM v0.5      | 16                | 1          | 384         | 128       | 4            | 2968.029           | —         | —        |
| Structure condition v0.5 | 16                | 1          | 384         | 128       | 4            | 134.242            | —         | —        |
| Tiny v0.5                | 8                 | 1          | 384         | 128       | 4            | 109.565            | —         | —        |
| Protenix-v2              | 48                | 4          | 384         | 256       | 10           | 464.564            | —         | —        |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

Parameter counts include the frozen ESM2 encoder for the Mini ESM and ISM variants.

### Links

- **Code**: [ofoldx.models.protenix](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/protenix)
- **Paper**: [Protenix - Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction](https://doi.org/10.1101/2025.01.08.631967), [Protenix-Mini: Efficient Structure Predictor via Compact Architecture, Few-Step Diffusion and Switchable pLM](https://arxiv.org/abs/2507.11839), [Protenix-v1: Toward High-Accuracy Open-Source Biomolecular Structure Prediction](https://doi.org/10.64898/2026.02.05.703733), [Protenix-v2: Broadening the Reach of Structure Prediction and Biomolecular Design](https://doi.org/10.64898/2026.04.10.717613)
- **Developed by**: ByteDance AML AI4Science Team, Xinshi Chen, Yuxuan Zhang, Chan Lu, Wenzhi Ma, Jiaqi Guan, Chengyue Gong, Jincai Yang, Hanyu Zhang, Ke Zhang, Shenghao Wu, Kuangqi Zhou, Yanping Yang, Zhenyu Liu, Lan Wang, Bo Shi, Shaochen Shi, and Wenzhi Xiao
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with optional learned constraints
- **Original Repository**: [bytedance/Protenix](https://github.com/bytedance/Protenix)

## Weights Availability

The Protenix-v2 model weights are proprietary and confidential information of the rights holder, are not released under an open-source license, and may not be reproduced, distributed, sublicensed, disclosed, or transferred without prior written consent. The OFoldX project does not host or redistribute the Protenix-v2 weights.

To use Protenix-v2 with OFoldX, obtain the weights from the rights holder subject to its terms, and convert them locally using `ofoldx.models.protenix.convert`.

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

Sampling enables recycling dropout with probability `mc_dropout_apply_rate` (0.4) once per call. When enabled, each trunk pass drops `mc_dropout_rate` (0.4) of the entries in the recycled pair update on average. The structure-conditioned release disables this dropout.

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

Protenix is trained for all-atom biomolecular structure prediction with diffusion, distogram, bond, and confidence objectives across several model variants.

### Training Data

Protenix trains on weighted PDB structures with a 30 September 2021 cutoff and AlphaFold 2 protein-monomer distillation data. The original Protenix release used MGnify monomer predictions (long sequences over 200 residues; one-model and five-model sets) plus an OpenProteinSet subset, all pLDDT-filtered, with mixture weights of 0.60 weighted PDB, 0.35 one-model distillation, 0.03 five-model distillation, and 0.02 OpenProteinSet.
Protenix-v1 uses about 150,000 curated PDB structures released by 30 September 2021, about 13 million MGnify monomer distillation structures (MGnify clustered release 2019-05, clusters with at least 10 sequences, predicted with all five AlphaFold 2 parameter sets and the highest-pLDDT structure retained), and roughly 14,000 PDB disorder-distillation structures. It adds protein templates (up to four per chain, with training templates released at least 60 days before the target) and RNA MSAs. Protenix-v1-20250630 uses a larger dataset with a 30 June 2025 data cutoff and the Protenix-v1 recipe. Protenix-v2 is trained without wwPDB entries released on or after 30 September 2021 and incorporates architectural refinements and training optimizations without changing the input-output setting.
Protenix-Mini and Protenix-Tiny use the Protenix training framework with reduced architectures; Mini has 16 Pairformer blocks, 8 diffusion transformer blocks, and one MSA block, while Tiny prunes the first 8 Pairformer blocks from Mini. Mini ESM and Mini ISM replace MSA inputs with ESM2-3B-derived embeddings.

### Training Procedure

Protenix follows an AlphaFold 3-style diffusion and confidence training setup with the corrections documented in the technical report (including diffusion-loss weighting, symmetrization, distogram bins, and confidence-head changes). The original model was trained on 192 GPUs for about two weeks in three stages: initial training at 384-token crops for 75,000 steps with diffusion batch 48 and distillation data, fine-tuning stage 1 at 640-token crops for 15,000 steps with diffusion batch 32 and bond loss, and a 4,000-step 640-token stage that trains only the PAE head. BF16 mixed precision, custom kernels, gradient checkpointing, and the official training schedule are used.
Protenix-v1 trains with crop sizes of 384, 640, and 768 tokens on 256 GPUs, with the confidence head trained together with the structure predictor. Protenix-Mini was trained with batch size 64, 200,000 iterations, and learning rate 1e-3; Protenix-Tiny was fine-tuned from Mini for 100,000 iterations with batch size 64 after pruning; Mini ESM and Mini ISM were initialized from Mini with empty MSA inputs and trained for an additional 100,000 iterations with MSA or ESM features selected with 50% probability.

In OFoldX, the built-in training contract uses [`ProtenixLoss`][ofoldx.models.protenix.ProtenixLoss] (or [`protenix_loss`][ofoldx.models.protenix.protenix_loss]) aligned with upstream `ProtenixLoss`: `alpha_diffusion = 4.0` (entity-weighted EDM MSE with DNA/RNA weight 5.0 and ligand weight 10.0, smooth lDDT weight 1.0, and optional bond loss), `alpha_distogram = 0.03`, and resolution-gated `alpha_confidence = 1e-4` (pLDDT, PDE, resolved, and PAE with stop-gradient on trunk representations and coordinates).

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
[ofoldx.models.protenix.ProtenixLoss]: https://ofoldx.valtech.ai/models/protenix/#ofoldx.models.protenix.ProtenixLoss
[ofoldx.models.protenix.ProtenixPocket]: https://ofoldx.valtech.ai/models/protenix/#ofoldx.models.protenix.ProtenixPocket
[ofoldx.models.protenix.ProtenixTokenContact]: https://ofoldx.valtech.ai/models/protenix/#ofoldx.models.protenix.ProtenixTokenContact
[ofoldx.models.protenix.protenix_loss]: https://ofoldx.valtech.ai/models/protenix/#ofoldx.models.protenix.protenix_loss
