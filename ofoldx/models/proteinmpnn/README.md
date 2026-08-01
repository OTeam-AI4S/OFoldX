---
tags:
  - Biology
  - Protein Design
  - Inverse Folding
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# ProteinMPNN

Pre-trained model for protein sequence design and scoring conditioned on a fixed backbone.

## Disclaimer

This is an UNOFFICIAL implementation of the [Robust deep learning-based protein sequence design using ProteinMPNN](https://doi.org/10.1126/science.add2187) by Justas Dauparas.

The OFFICIAL repository of ProteinMPNN is at [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN).

**The team releasing ProteinMPNN did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

ProteinMPNN is an autoregressive inverse-folding model for fixed-backbone protein sequence design.
It represents residues as a spatial nearest-neighbor graph, encodes backbone geometry with message-passing blocks, and decodes residues in a sampled causal order.
Generation supports fixed positions, tied identities, position-specific amino-acid constraints, and sequence profiles.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/proteinmpnn](https://huggingface.co/oteam/proteinmpnn)**: Full-backbone model.
- **[oteam/proteinmpnn-noise002](https://huggingface.co/oteam/proteinmpnn-noise002)**: Full-backbone model with 0.02 &Aring; training coordinate noise.
- **[oteam/proteinmpnn-noise010](https://huggingface.co/oteam/proteinmpnn-noise010)**: Full-backbone model with 0.10 &Aring; training coordinate noise.
- **[oteam/proteinmpnn-noise020](https://huggingface.co/oteam/proteinmpnn-noise020)**: Full-backbone model with 0.20 &Aring; training coordinate noise.
- **[oteam/proteinmpnn-noise030](https://huggingface.co/oteam/proteinmpnn-noise030)**: Full-backbone model with 0.30 &Aring; training coordinate noise.
- **[oteam/solublempnn](https://huggingface.co/oteam/solublempnn)**: Soluble-protein model.
- **[oteam/solublempnn-noise002](https://huggingface.co/oteam/solublempnn-noise002)**: Soluble-protein model with 0.02 &Aring; training coordinate noise.
- **[oteam/solublempnn-noise010](https://huggingface.co/oteam/solublempnn-noise010)**: Soluble-protein model with 0.10 &Aring; training coordinate noise.
- **[oteam/solublempnn-noise020](https://huggingface.co/oteam/solublempnn-noise020)**: Soluble-protein model with 0.20 &Aring; training coordinate noise.
- **[oteam/solublempnn-noise030](https://huggingface.co/oteam/solublempnn-noise030)**: Soluble-protein model with 0.30 &Aring; training coordinate noise.
- **[oteam/proteinmpnn-ca-only](https://huggingface.co/oteam/proteinmpnn-ca-only)**: CA-only model with 0.20 &Aring; training coordinate noise.
- **[oteam/proteinmpnn-ca-only-noise002](https://huggingface.co/oteam/proteinmpnn-ca-only-noise002)**: CA-only model with 0.02 &Aring; training coordinate noise.
- **[oteam/proteinmpnn-ca-only-noise010](https://huggingface.co/oteam/proteinmpnn-ca-only-noise010)**: CA-only model with 0.10 &Aring; training coordinate noise.
- **[oteam/proteinmpnn-training-example](https://huggingface.co/oteam/proteinmpnn-training-example)**: Checkpoint from the official training example.

### Model Specification

| Variant  | Backbone Atoms | Hidden Size | Encoder Blocks | Decoder Blocks | Neighbors | Num Parameters (M) | FLOPs (G) | MACs (G) |
| -------- | -------------- | ----------- | -------------- | -------------- | --------- | ------------------ | --------- | -------- |
| Standard | N, CA, C, O    | 128         | 3              | 3              | 48        | 1.674              | 0.168     | 0.084    |
| Soluble  | N, CA, C, O    | 128         | 3              | 3              | 48        | 1.674              | —         | —        |
| CA-only  | CA             | 128         | 3              | 3              | 48        | 1.642              | —         | —        |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.proteinmpnn](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/proteinmpnn)
- **Paper**: [Robust deep learning-based protein sequence design using ProteinMPNN](https://doi.org/10.1126/science.add2187)
- **Developed by**: Justas Dauparas, Ivan Anishchenko, Nathaniel Bennett, Hua Bai, Robert J. Ragotte, Lukas F. Milles, Basile I. M. Wicky, Alexis Courbet, Rob J. de Haas, Neville Bethel, Philip J. Y. Leung, Timothy F. Huddy, Sam Pellock, Doug Tischer, Frederick Chan, Brian Koepnick, Hannah Nguyen, Alex Kang, Banumathi Sankaran, Asim K. Bera, Neil P. King, and David Baker
- **Model type**: Autoregressive message-passing neural network for fixed-backbone protein sequence design
- **Original Repository**: [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Sequence Design

You can use this model directly with a pipeline for fixed-backbone protein sequence design:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("backbone.cif")
pipeline = ofoldx.pipeline("design", model="oteam/proteinmpnn")
result = pipeline(structure)
```

Each candidate contains the designed molecular target and named sequence scores.

#### Sequence Scoring

You can use this model directly with a pipeline for fixed-backbone protein sequence scoring:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("backbone.cif")
pipeline = ofoldx.pipeline("score", model="oteam/proteinmpnn")
result = pipeline(structure, num_decoding_orders=8, seed=1016)
```

The result contains designed and global sequence negative log likelihood (NLL) in nats per residue.

### Downstream Use

#### Design and Packing

Combine a designer and an independently loaded [MPNN Packer](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/models/mpnn_packer/README.md) with [`ProteinMpnnDesignAndPackPipeline`][ofoldx.models.proteinmpnn.ProteinMpnnDesignAndPackPipeline] to generate side-chain coordinates after sequence design.
See the [pipeline guide](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/pipelines/README.md) for composition.

## Training Details

ProteinMPNN is trained to recover protein sequences from backbone geometry.

### Training Data

The multi-chain models were trained on protein assemblies in the [PDB](https://www.rcsb.org/) as of 2 August 2021 determined by X-ray crystallography or cryo-EM to better than 3.5 Å resolution and with fewer than 10,000 residues.
Sequences were clustered at 30% sequence identity with MMseqs2, producing 25,361 clusters split into 23,358 training, 1,464 validation, and 1,539 test clusters, with chains and assemblies from other splits excluded.
Each epoch sampled a random sequence member and conformation per cluster and reconstructed a biological assembly, masking the query-chain sequence for hetero-oligomers and all copies for homo-oligomers defined at >70% aligned sequence identity.
The single-chain architecture ablations used the CATH 4.2 40% non-redundant set with 30 nearest-neighbor edges and 6,000-token batches.
SolubleMPNN checkpoints were trained only on soluble proteins, and CA-only checkpoints use Cα coordinates as input.

### Training Procedure

ProteinMPNN uses autoregressive sequence recovery with a random decoding order and Gaussian backbone coordinate noise during training.
The multi-chain models were optimized with Adam (β1 = 0.9, β2 = 0.98, ε = 1e-9), a Transformer learning-rate schedule, token-budgeted batches of 10,000 tokens, automatic mixed precision, and gradient checkpointing on a single NVIDIA A100 GPU.
The loss was categorical cross-entropy per token with 10% label smoothing and 10% dropout; validation loss converged after about 150,000 optimizer steps (about 100 epochs).
The released `v_48` checkpoints use 48 nearest-neighbor edges and were trained with backbone noise levels of 0.02, 0.10, 0.20, and 0.30 Å; the documented 0.02, 0.10, and 0.20 Å vanilla models were trained for 150 epochs.
The CA-only model adds Cα-triplet distance features to the same architecture.

## Citation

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

Please contact the authors of the [ProteinMPNN paper](https://doi.org/10.1126/science.add2187) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream ProteinMPNN source code and model parameters are distributed by Justas Dauparas through [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) under the MIT License. Retain the upstream copyright and permission notice when distributing those artifacts.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.proteinmpnn.ProteinMpnnDesignAndPackPipeline]: https://ofoldx.valtech.ai/models/proteinmpnn/#ofoldx.models.proteinmpnn.ProteinMpnnDesignAndPackPipeline
