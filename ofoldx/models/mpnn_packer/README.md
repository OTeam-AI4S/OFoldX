---
tags:
  - Biology
  - Protein Design
  - Side-Chain Packing
  - Protein-Ligand
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# MPNN Packer

Pre-trained model for protein side-chain packing conditioned on a fixed backbone, sequence, and optional atomic context.

## Disclaimer

This is an UNOFFICIAL implementation of MPNN Packer, as described in [Atomic context-conditioned protein sequence design using LigandMPNN](https://doi.org/10.1038/s41592-025-02626-1) by Justas Dauparas.

The OFFICIAL repository of MPNN Packer is at [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN).

**The team releasing MPNN Packer did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

MPNN Packer predicts protein side-chain conformations on a fixed backbone.
It uses LigandMPNN's local atomic-context representation to predict a three-component von Mises mixture for each side-chain chi angle, followed by iterative coordinate refinement.
The backbone and sequence remain fixed while selected side chains are rebuilt.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/mpnn-packer](https://huggingface.co/oteam/mpnn-packer)**: Side-chain packing model conditioned on a fixed backbone, sequence, and optional atomic context.

### Model Specification

| Hidden Size | Encoder Blocks | Atom-Context Blocks | Context Blocks | Decoder Blocks | Neighbors | Context Atoms | Mixture Components | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------- | -------------- | ------------------- | -------------- | -------------- | --------- | ------------- | ------------------ | ------------------ | --------- | -------- |
| 128         | 3              | 2                   | 2              | 3              | 32        | 16            | 3                  | 3.591              | 0.361     | 0.180    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.mpnn_packer](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/mpnn_packer)
- **Paper**: [Atomic context-conditioned protein sequence design using LigandMPNN](https://doi.org/10.1038/s41592-025-02626-1)
- **Developed by**: Justas Dauparas, Gyu Rie Lee, Robert Pecoraro, Linna An, Ivan Anishchenko, Cameron Glasscock, and David Baker
- **Model type**: Message-passing side-chain torsion predictor with iterative coordinate refinement
- **Original Repository**: [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Side-Chain Packing

You can use this model directly with a pipeline for protein side-chain packing:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("backbone.cif")
pipeline = ofoldx.pipeline("pack", model="oteam/mpnn-packer")
result = pipeline(structure)
```

Each prediction contains the packed structure and chi log-density metrics.
To pack a designed sequence, pass the candidate's final `target`.

### Downstream Use

#### Sequence Design and Packing

Use MPNN Packer as the packing stage of a fixed-backbone sequence designer such as [ProteinMPNN](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/models/proteinmpnn/README.md) or [LigandMPNN](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/models/ligandmpnn/README.md).
Call [`MpnnPackerPipeline.pack`][ofoldx.models.mpnn_packer.MpnnPackerPipeline.pack] directly when the sequence is already fixed.
See the [pipeline guide](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/pipelines/README.md) for composition.

## Training Details

MPNN Packer is trained to model side-chain torsion distributions conditioned on protein structure, sequence, and optional atomic context.

### Training Data

The side-chain packing model uses the same training dataset as LigandMPNN sequence design: protein assemblies in the [PDB](https://www.rcsb.org/) as of 16 December 2022 determined by X-ray crystallography or cryo-EM to better than 3.5 Å resolution and with fewer than 6,000 residues, clustered at 30% sequence identity.
The paper reports that the same data and 3.5 Å resolution cutoff were used for side-chain modeling and notes that higher-resolution cutoffs reduce the number of nucleotide–protein structures available for training.

### Training Procedure

The model uses the LigandMPNN architecture and predicts a three-component mixture of circular normal distributions for each side-chain torsion angle (chi1–chi4).
Training maximizes the log probability of the observed side-chain conformations.
The training objective accounting for $\pi$-periodic symmetric side chains is exposed as [`MpnnPackerLoss`][ofoldx.models.mpnn_packer.MpnnPackerLoss] and [`mpnn_packer_loss`][ofoldx.models.mpnn_packer.mpnn_packer_loss].
The joint residue–chi distribution is factorized autoregressively: all chi1 angles are predicted first, followed by chi2, chi3, and chi4, with each sampled angle's sine/cosine values and resulting atom coordinates supplied as input for the next step.
The released side-chain checkpoint is `ligandmpnn_sc_v_32_002_16.pt`; its name follows the upstream convention of 32 neighbors, 0.02 Å coordinate noise, and 16 context atoms.
The paper does not report a separate optimizer, step count, or hardware configuration for the side-chain model.

## Citation

```bibtex
@article{dauparas2025atomic,
  author = {Dauparas, Justas and Lee, Gyu Rie and Pecoraro, Robert and others},
  title = {Atomic context-conditioned protein sequence design using LigandMPNN},
  journal = {Nature Methods},
  year = {2025},
  doi = {10.1038/s41592-025-02626-1}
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

Please contact the authors of the [MPNN Packer paper](https://doi.org/10.1038/s41592-025-02626-1) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.mpnn_packer.MpnnPackerLoss]: https://ofoldx.valtech.ai/models/mpnn_packer/#ofoldx.models.mpnn_packer.MpnnPackerLoss
[ofoldx.models.mpnn_packer.MpnnPackerPipeline.pack]: https://ofoldx.valtech.ai/models/mpnn_packer/#ofoldx.models.mpnn_packer.MpnnPackerPipeline.pack
[ofoldx.models.mpnn_packer.mpnn_packer_loss]: https://ofoldx.valtech.ai/models/mpnn_packer/#ofoldx.models.mpnn_packer.mpnn_packer_loss
