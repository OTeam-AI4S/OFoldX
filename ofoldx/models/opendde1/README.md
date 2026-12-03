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

# OpenDDE v1

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of OpenDDE v1, as described in [Folding, Reasoning, and Scaling with Open-source Drug Discovery Engine](https://arxiv.org/abs/2607.03787) by the OpenDDE Project, Aureka AI Research.

The OFFICIAL repository of OpenDDE v1 is at [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE).

**The team releasing OpenDDE v1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

OpenDDE v1 combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, structural-token expansion and refinement, EDM coordinate diffusion, and distogram and confidence heads.
The pipeline predicts coordinates from fixed input molecules and can use aligned structural templates.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/opendde1](https://huggingface.co/oteam/opendde1)**: All-atom structure prediction model.

### Model Specification

| Pairformer Blocks | MSA Stages | Single Size | Pair Size | Trunk Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | ---------- | ----------- | --------- | ------------ | ------------------ | --------- | -------- |
| 48                | 4          | 384         | 384       | 10           | 655.709            | 8.229     | 4.106    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.opendde1](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/opendde1)
- **Paper**: [Folding, Reasoning, and Scaling with Open-source Drug Discovery Engine](https://arxiv.org/abs/2607.03787)
- **Developed by**: OpenDDE Project, Aureka AI Research
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with structural-token refinement
- **Original Repository**: [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE)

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
pipeline = ofoldx.pipeline("fold", model="oteam/opendde1")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

Atoms must have known elements and formal charges.

## Training Details

OpenDDE v1 is trained for all-atom biomolecular structure prediction and conditional design with diffusion, distogram, confidence, and geometry-aware objectives.

### Training Data

OpenDDE v1 uses weighted PDB structures and multiple public and distilled resources, all with ground-truth structures and template databases filtered to a September 2021 cutoff: weighted PDB data from Protenix, AFDB-multimer data, a reproduced Teddymer dataset, MGnify long and short monomers, Swiss-Prot entries from AlphaFold DB, disordered motifs, and SAbDab antibody structures. The stage-wise data mixture shifts from 70% weighted PDB in warmup to 50%, 35%, 40%, 50%, and 40% weighted PDB across Stages I–III and Stage IV(a)/(b), with the remainder drawn from the distillation, Swiss-Prot, disordered-motif, and SAbDab sets.

### Training Procedure

Training begins with a 10,000-step warmup at learning rate 0.0012, followed by Stage I (60,000 steps), Stage II (15,000), Stage III (15,000), and two Stage IV branches: Stage IV(a) (10,000 steps) freezes the main modules and trains only the confidence head, while Stage IV(b) (10,000 steps) trains the full model at a larger 768-token crop. Crops grow from 384 to 544 and 768 tokens, diffusion batch size is 64 in warmup and Stage I and 32 thereafter, and the learning rate decays by 0.95 every 60,000 steps. Training uses smooth-LDDT and shape-complementarity losses in addition to coordinate denoising and confidence objectives; Stage III and IV(b) enable de novo design training with probability 0.1 and 0.2, using a unified conditional diffusion objective that fixes a subset of chains or atoms and denoises the remainder.
OpenDDE v1 was trained on 50 × 8 NVIDIA 80GB Ampere GPUs for six weeks, followed by one week on 8 × 8 NVIDIA 141GB Hopper GPUs, for about 414K GPU-hours; a further 5 × 8 Ampere GPUs performed online validation.

Because upstream OpenDDE v1 did not release training scripts or exact loss weights, OFoldX's built-in training contract uses [`OpenDDE1Loss`][ofoldx.models.opendde1.OpenDDE1Loss] (or [`opendde1_loss`][ofoldx.models.opendde1.opendde1_loss]) following the Protenix / AlphaFold 3 composite formulation: `alpha_diffusion = 4.0` (entity-weighted EDM MSE with DNA/RNA weight 5.0 and ligand weight 10.0, smooth lDDT weight 1.0, and optional bond loss), `alpha_distogram = 0.03`, and resolution-gated `alpha_confidence = 1e-4` (pLDDT, PDE, resolved, and PAE with stop-gradient on trunk representations and coordinates). `OpenDDE1Output` emits no structural-token auxiliary loss field during `forward`.

## Citation

```bibtex
@article{opendde2026,
  author = {{OpenDDE Project, Aureka AI Research}},
  title = {Folding, Reasoning, and Scaling with Open-source Drug Discovery Engine},
  journal = {arXiv preprint arXiv:2607.03787},
  year = {2026},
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

Please contact the authors of the [OpenDDE v1 paper](https://arxiv.org/abs/2607.03787) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.opendde1.OpenDDE1Loss]: https://ofoldx.valtech.ai/models/opendde1/#ofoldx.models.opendde1.OpenDDE1Loss
[ofoldx.models.opendde1.opendde1_loss]: https://ofoldx.valtech.ai/models/opendde1/#ofoldx.models.opendde1.opendde1_loss
