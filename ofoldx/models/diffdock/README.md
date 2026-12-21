---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# DiffDock-L

Pre-trained model for protein–ligand blind docking with equivariant diffusion.

## Disclaimer

This is an UNOFFICIAL implementation of DiffDock-L, as described in [DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking](https://arxiv.org/abs/2210.01776) by Gabriele Corso, Hannes Stärk, and Bowen Jing and [Deep Confident Steps to New Pockets: Strategies for Docking Generalization](https://arxiv.org/abs/2402.18396) by Gabriele Corso and Arthur Deng.

The OFFICIAL repository of DiffDock-L is at [gcorso/DiffDock](https://github.com/gcorso/DiffDock).

**The team releasing DiffDock-L did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

DiffDock-L docks a small-molecule ligand into a protein receptor by reverse diffusion over ligand translation, rigid-body rotation, and torsion angles.
The score module is a coarse-grained equivariant graph neural network over receptor residues and ligand heavy atoms that predicts translation, rotation, and torsion scores.
The confidence module is an all-atom equivariant graph neural network that classifies docked poses by ligand RMSD and ranks sampled poses.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/diffdock](https://huggingface.co/oteam/diffdock)**: Confidence-ranked DiffDock-L docking model combining the released score, confidence, and ESM-2 t33/650M components.

### Model Specification

| Variant    | Score Layers | Confidence Layers | Atom Mode         | Inference Steps | Samples | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------- | ------------ | ----------------- | ----------------- | --------------- | ------- | ------------------ | --------- | -------- |
| DiffDock-L | 11 + 3       | 5                 | Coarse + all-atom | 20 (19 actual)  | 10      | 34.996             | 1.379     | 0.686    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.diffdock](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/diffdock)
- **Paper**: [DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking](https://arxiv.org/abs/2210.01776), [Deep Confident Steps to New Pockets: Strategies for Docking Generalization](https://arxiv.org/abs/2402.18396)
- **Developed by**: Gabriele Corso, Hannes Stärk, Bowen Jing, Arthur Deng, Benjamin Fry, Nicholas Polizzi, Regina Barzilay, and Tommi Jaakkola
- **Model type**: Equivariant graph neural network diffusion model for protein-ligand docking
- **Original Repository**: [gcorso/DiffDock](https://github.com/gcorso/DiffDock)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Protein-Ligand Docking

You can use this model directly with the docking fold pipeline:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("complex.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/diffdock")
result = pipeline(structure, num_samples=10, seed=1016)
best = result.best_by("confidence")
```

The input structure must contain a protein receptor and a small-molecule ligand.
Pass precomputed receptor embeddings via `lm_embeddings` or let the bundled ESM-2 encoder compute them automatically.

## Training Details

### Training Data

DiffDock was trained on protein–ligand complexes from PDBBind using a temporal split (approximately 17,000 complexes from 2018 or earlier for training and validation, 363 complexes from 2019 for testing).
DiffDock-L augments PDBBind with 20,012 ligand poses bound to 14,214 Binding MOAD biological units released before 2019 and synthetic van der Mer-inspired examples generated from ProteinMPNN training structures.

### Training Procedure

DiffDock's score model is an SE(3)-equivariant graph neural network trained with denoising score matching over ligand translation, rotation, and torsion angles; its confidence model is trained with cross-entropy on binary RMSD < 2 Å labels over candidate poses.
DiffDock-L scales the score network to approximately 30M parameters and introduces confidence bootstrapping over 60 iterations alternating reverse-diffusion rollouts with SGD updates.

## Citation

```bibtex
@inproceedings{corso2023diffdock,
  title = {DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking},
  author = {Corso, Gabriele and St{\"a}rk, Hannes and Jing, Bowen and Barzilay, Regina and Jaakkola, Tommi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2023}
}

@inproceedings{corso2024discovery,
  title = {Deep Confident Steps to New Pockets: Strategies for Docking Generalization},
  author = {Corso, Gabriele and Deng, Arthur and Fry, Benjamin and Polizzi, Nicholas and Barzilay, Regina and Jaakkola, Tommi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2024}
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

Please contact the authors of the [DiffDock paper](https://arxiv.org/abs/2210.01776) and the [DiffDock-L paper](https://arxiv.org/abs/2402.18396) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
