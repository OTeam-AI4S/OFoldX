---
tags:
  - Biology
  - Inverse Folding
  - Protein Design
  - DNA Design
  - RNA Design
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# NA-MPNN

Pre-trained model for joint protein, DNA, and RNA sequence design and scoring from molecular backbones.

## Disclaimer

This is an UNOFFICIAL implementation of the [Nucleic acid sequence design and protein–DNA specificity prediction with NA-MPNN](https://doi.org/10.1038/s41592-026-03313-5) by Andrew Kubaney.

The OFFICIAL repository of NA-MPNN is at [baker-laboratory/NA-MPNN](https://github.com/baker-laboratory/NA-MPNN).

**The team releasing NA-MPNN did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

NA-MPNN is an autoregressive inverse-folding model for fixed-backbone sequence design in protein, DNA, RNA, and mixed-polymer assemblies.
A geometric message-passing graph represents polymer residues, and generation restricts identities to the residue's polymer type.
Separate checkpoints support joint sequence design and protein-DNA specificity prediction.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/nampnn](https://huggingface.co/oteam/nampnn)**: Sequence-design model for protein and nucleic-acid assemblies.
- **[oteam/nampnn-specificity](https://huggingface.co/oteam/nampnn-specificity)**: Protein-DNA specificity model.

### Model Specification

| Vocabulary Size | Hidden Size | Encoder Blocks | Decoder Blocks | Neighbors | Atom Slots per Residue | Num Parameters (M) | FLOPs (G) | MACs (G) |
| --------------- | ----------- | -------------- | -------------- | --------- | ---------------------- | ------------------ | --------- | -------- |
| 72              | 128         | 3              | 3              | 32        | 16                     | 2.303              | 0.192     | 0.096    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.nampnn](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/nampnn)
- **Paper**: [Nucleic acid sequence design and protein–DNA specificity prediction with NA-MPNN](https://doi.org/10.1038/s41592-026-03313-5) (preprint: [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.10.03.679414v2))
- **Developed by**: Andrew Kubaney, Andrew Favor, Raktim Mitra, Lilian McHugh, Robert J. Pecoraro, Justas Dauparas, Cameron Glasscock, and David Baker
- **Model type**: Autoregressive message-passing neural network for protein and nucleic-acid sequence design
- **Original Repository**: [baker-laboratory/NA-MPNN](https://github.com/baker-laboratory/NA-MPNN)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Sequence Design

You can use this model directly with a pipeline for joint protein and nucleic-acid sequence design:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("complex.cif")
pipeline = ofoldx.pipeline("design", model="oteam/nampnn")
result = pipeline(structure)
```

Each candidate contains the designed molecular target and named sequence scores.
Shared nucleic tokens are the released default: RNA bases use DNA output classes during prediction and are reconstructed as RNA residues.

> [!NOTE]
> With shared nucleic tokens, `global_omit_tokens` uses DNA class names for both DNA and RNA: `"DNA_T"` excludes T and U,
> respectively. `RNA_` names are rejected in this mode.

#### Sequence Scoring

You can use this model directly with a pipeline for sequence scoring on a mixed-polymer backbone:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("complex.cif")
pipeline = ofoldx.pipeline("score", model="oteam/nampnn")
result = pipeline(structure, num_decoding_orders=8, seed=1016)
```

The result contains designed and global sequence negative log likelihood (NLL) in nats per residue.

#### Protein-DNA Specificity

You can use this model directly with a pipeline for protein-DNA specificity prediction:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("complex.cif")
pipeline = ofoldx.pipeline("design", model="oteam/nampnn-specificity")
result = pipeline.specificity_profile(structure, num_samples=30, seed=1016)
```

The result contains a probability for each DNA base at each selected nucleotide position.

### Downstream Use

#### Protein Side-Chain Packing

Pass a designed candidate's final `target` from [`NaMpnnPipeline`][ofoldx.models.nampnn.NaMpnnPipeline] to an independently loaded [MPNN Packer](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/models/mpnn_packer/README.md) to generate protein side-chain coordinates after sequence design.
See the [pipeline guide](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/pipelines/README.md) for composition.

## Training Details

NA-MPNN is trained for structure-conditioned recovery of protein and nucleic-acid sequences and for fixed-dock protein–DNA specificity prediction.

### Training Data

The design dataset was assembled from [PDB](https://www.rcsb.org/) entries available as of 21 January 2025 that contained at least one DNA, RNA, or DNA–RNA hybrid chain and passed filters of at least 100 heavy atoms, at most 6,000 polymer residues, sequence coverage ≥0.9, occupancy >0.8 for at least one nucleic-acid residue, and resolution ≤3.5 Å (or no resolution reported for NMR).
This yielded 15,657 preprocessed examples and a 15,633-entry design set split by nucleic-acid chain clusters into 4,864 training, 609 validation, and 619 test clusters.
A pseudoknot evaluation set (PDB IDs 1DRZ, 2M8K, 2MIY, 3Q3Z, 4OQU, 4PLX, 4ZNP, 7KD1, 7KGA, and 7QR4) was held out.
The specificity dataset combined the RCSB structures with 29,460 protein–DNA complexes distilled from RoseTTAFoldNA and RoseTTAFold All-Atom predictions; experimental PPMs were obtained through the DeepPBS mapping to JASPAR and HOCOMOCO and aligned to the structures, forming a 45,093-entry dataset split by protein clusters into 5,328 training, 665 validation, and 665 test clusters.
Protein chains were clustered at 40% sequence identity with CD-HIT, and nucleic-acid chains at 80% identity with CD-HIT-EST.
The upstream repository provides the [training and evaluation splits](https://github.com/baker-laboratory/NA-MPNN/tree/main/splits).

### Training Procedure

NA-MPNN uses a ProteinMPNN/LigandMPNN-style encoder and random-order autoregressive decoder with 32 nearest-neighbor edges and 0.1 Å Gaussian coordinate noise during training.
The loss is cross-entropy over designed residues with 0.1 label smoothing redistributed within polymer classes; during specificity training, experimental PPM columns replace the one-hot target where available, and three augmentations emphasize protein context and handle complexes without experimental motifs (assigning uniform PPMs to nucleic-acid-only complexes or when dropping protein chains with probability 0.5, and uniformizing non-interface positions without experimental PPMs while retaining label-smoothed one-hot PPMs from the crystal sequence at the interface).
Both models were trained with Adam (β1 = 0.9, β2 = 0.98, ε = 1e-9), token-budgeted batches of 6,000 tokens, automatic mixed precision, gradient-norm clipping of 1.0, and gradient checkpointing on a single NVIDIA A100 GPU for 100,000 batches each.
Sampling upweighted examples containing rare protein or nucleic-acid sequence clusters, and the final checkpoints were selected before the maximum training step based on validation behavior.

## Citation

```bibtex
@article{kubaney2026nampnn,
  author = {Kubaney, Andrew and Favor, Andrew and Mitra, Raktim and McHugh, Lilian and Pecoraro, Robert J. and Dauparas, Justas and Glasscock, Cameron and Baker, David},
  title = {Nucleic acid sequence design and protein–DNA specificity prediction with NA-MPNN},
  journal = {Nature Methods},
  year = {2026},
  doi = {10.1038/s41592-026-03313-5},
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

Please contact the authors of the [NA-MPNN paper](https://doi.org/10.1038/s41592-026-03313-5) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream NA-MPNN source code and model parameters are distributed by Andrew Kubaney through [baker-laboratory/NA-MPNN](https://github.com/baker-laboratory/NA-MPNN) under the MIT License. Retain the upstream copyright and permission notice when distributing those artifacts.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.nampnn.NaMpnnPipeline]: https://ofoldx.valtech.ai/models/nampnn/#ofoldx.models.nampnn.NaMpnnPipeline
