---
tags:
  - Biology
  - Protein Design
  - Inverse Folding
  - Membrane Protein
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# MembraneMPNN

Pre-trained model for protein sequence design and scoring conditioned on a fixed backbone and membrane labels.

## Disclaimer

This is an UNOFFICIAL implementation of the membrane-conditioned ProteinMPNN models released in the [LigandMPNN repository](https://github.com/dauparas/LigandMPNN) and based on [Robust deep learning-based protein sequence design using ProteinMPNN](https://doi.org/10.1126/science.add2187) by Justas Dauparas.

The OFFICIAL repository of MembraneMPNN is at [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN).

**The team releasing MembraneMPNN did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

MembraneMPNN is an autoregressive inverse-folding model for membrane-conditioned protein sequence design.
It encodes N, CA, C, and O backbone geometry as a spatial residue graph and predicts amino-acid identities with a message-passing decoder.
Global or per-residue membrane labels supply additional conditioning.
Generation supports fixed positions, tied identities, position-specific amino-acid constraints, and logit biases.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

[`MembraneLabelMode`][ofoldx.models.membranempnn.MembraneLabelMode] identifies the two checkpoint modes.

- **[oteam/membranempnn-global](https://huggingface.co/oteam/membranempnn-global)**: Global label `0` denotes soluble proteins and `1` denotes transmembrane proteins.
- **[oteam/membranempnn-per-residue](https://huggingface.co/oteam/membranempnn-per-residue)**: Residue labels `0`, `1`, and `2` denote exposed/other, membrane-interface, and membrane-buried environments, respectively.

### Model Specification

| Backbone Atoms | Hidden Size | Encoder Blocks | Decoder Blocks | Neighbors | Num Parameters (M) | FLOPs (G) | MACs (G) |
| -------------- | ----------- | -------------- | -------------- | --------- | ------------------ | --------- | -------- |
| N, CA, C, O    | 128         | 3              | 3              | 48        | 1.691              | 0.168     | 0.084    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.membranempnn](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/membranempnn)
- **Paper**: [Robust deep learning-based protein sequence design using ProteinMPNN](https://doi.org/10.1126/science.add2187) (base architecture), [Atomic context-conditioned protein sequence design using LigandMPNN](https://doi.org/10.1038/s41592-025-02626-1) (release project)
- **Developed by**: Justas Dauparas, Gyu Rie Lee, Robert Pecoraro, Linna An, Ivan Anishchenko, Cameron Glasscock, David Baker, Nathaniel Bennett, Hua Bai, Robert J. Ragotte, Lukas F. Milles, Basile I. M. Wicky, Alexis Courbet, Rob J. de Haas, Neville Bethel, Philip J. Y. Leung, Timothy F. Huddy, Sam Pellock, Doug Tischer, Frederick Chan, Brian Koepnick, Hannah Nguyen, Alex Kang, Banumathi Sankaran, Asim K. Bera, and Neil P. King
- **Model type**: Membrane-conditioned autoregressive fixed-backbone protein sequence design
- **Original Repository**: [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Global Sequence Design

You can use this model directly with a pipeline for fixed-backbone protein sequence design with a global membrane label:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("backbone.cif")
pipeline = ofoldx.pipeline("design", model="oteam/membranempnn-global")
result = pipeline(structure, membrane_labels=1)
```

Each candidate contains the designed molecular target and named sequence scores.

A scalar label applies to every retained protein residue.

#### Per-Residue Sequence Design

You can use this model directly with a pipeline for fixed-backbone protein sequence design with per-residue membrane labels:

```python
import ofoldx
from ofoldx.data.molecular import ComponentRef
from ofoldx.io import read_structure

structure, _ = read_structure("backbone.cif")
pipeline = ofoldx.pipeline("design", model="oteam/membranempnn-per-residue")
labels = {ComponentRef("A", 0): 2, ComponentRef("A", 1): 1}
result = pipeline(structure, membrane_labels=labels)
```

Each candidate contains the designed molecular target and named sequence scores.

`ComponentRef` addresses an instance and its zero-based component position.
Unspecified residues receive label `0`.

#### Sequence Scoring

You can use this model directly with a pipeline for fixed-backbone protein sequence scoring with membrane labels:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("backbone.cif")
pipeline = ofoldx.pipeline("score", model="oteam/membranempnn-global")
result = pipeline(structure, membrane_labels=1, num_decoding_orders=8, seed=1016)
```

The result contains designed and global sequence negative log likelihood (NLL) in nats per residue.

### Downstream Use

#### Design and Packing

Combine a designer and an independently loaded [MPNN Packer](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/models/mpnn_packer/README.md) with [`MembraneMpnnDesignAndPackPipeline`][ofoldx.models.membranempnn.MembraneMpnnDesignAndPackPipeline] to generate side-chain coordinates after sequence design.
See the [pipeline guide](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/pipelines/README.md) for composition.

## Training Details

MembraneMPNN is trained to recover protein sequences from backbone geometry and membrane-environment labels.

### Training Data

The upstream [LigandMPNN repository](https://github.com/dauparas/LigandMPNN) releases these checkpoints as ProteinMPNN models trained with membrane labels, but it does not publish a separate training dataset or split for them.
The labels are either a global binary soluble/transmembrane label or a per-residue three-class exposed/other, membrane-interface, and membrane-buried label.

### Training Procedure

The models follow the ProteinMPNN autoregressive message-passing architecture and sequence-recovery objective.
The released `v_48_020` checkpoints use 48 nearest-neighbor edges and 0.20 Å Gaussian backbone noise and condition the node features on the membrane labels.
The upstream release does not document a separate loss, optimizer schedule, training-step count, or hardware configuration for the membrane-conditioned models.

## Citation

For the LigandMPNN project that released the weights:

```bibtex
@article{dauparas2025atomic,
  author = {Dauparas, Justas and Lee, Gyu Rie and Pecoraro, Robert and others},
  title = {Atomic context-conditioned protein sequence design using LigandMPNN},
  journal = {Nature Methods},
  year = {2025},
  doi = {10.1038/s41592-025-02626-1}
}
```

For the underlying ProteinMPNN architecture:

```bibtex
@article{dauparas2022robust,
  author = {Dauparas, Justas and Anishchenko, Ivan and Bennett, Nathaniel and others},
  title = {Robust deep learning-based protein sequence design using ProteinMPNN},
  journal = {Science},
  volume = {378},
  number = {6615},
  pages = {49--56},
  year = {2022},
  doi = {10.1126/science.add2187}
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

Please contact the authors of the [LigandMPNN paper](https://doi.org/10.1038/s41592-025-02626-1) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream repository states that its code and model parameters are available under the [MIT license](https://github.com/dauparas/LigandMPNN/blob/26ec57ac976ade5379920dbd43c7f97a91cf82de/LICENSE).
Retain the upstream copyright and permission notice when distributing those artifacts.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.membranempnn.MembraneLabelMode]: https://ofoldx.valtech.ai/models/membranempnn/#ofoldx.models.membranempnn.MembraneLabelMode
[ofoldx.models.membranempnn.MembraneMpnnDesignAndPackPipeline]: https://ofoldx.valtech.ai/models/membranempnn/#ofoldx.models.membranempnn.MembraneMpnnDesignAndPackPipeline
