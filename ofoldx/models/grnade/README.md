---
tags:
  - Biology
  - RNA Design
  - Inverse Folding
  - Geometric Deep Learning
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# gRNAde

Pre-trained models for RNA inverse folding from one or more backbone conformations.

## Disclaimer

This is an UNOFFICIAL implementation of the [gRNAde: Geometric Deep Learning for 3D RNA inverse design](https://arxiv.org/abs/2305.14749) by Chaitanya K. Joshi.

The OFFICIAL repository of gRNAde is at [chaitjo/geometric-rna-design](https://github.com/chaitjo/geometric-rna-design).

**The team releasing gRNAde did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

gRNAde uses a geometric-vector perceptron (GVP) encoder and an autoregressive nucleotide decoder for RNA inverse folding.
The encoder combines one or more aligned conformations before predicting RNA identities.
Both versions use a three-bead P, C4', and N1/N9 backbone representation.
The v1 graph connects nucleotides through 1D backbone-order edges, 2D secondary-structure base-pair and pseudoknot edges, and optional 3D spatial edges; the v0.3.2 graph uses 3D nearest-neighbor edges with distance and backbone-offset positional encodings, without explicit base-pair edges.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/grnade](https://huggingface.co/oteam/grnade)**: gRNAde v1.
- **[oteam/grnade-odesign](https://huggingface.co/oteam/grnade-odesign)**: gRNAde v1 released with ODesign.
- **[oteam/grnade-v0.3.2-1state-all](https://huggingface.co/oteam/grnade-v0.3.2-1state-all)**: v0.3.2, 1 state (`all`).
- **[oteam/grnade-v0.3.2-1state-das](https://huggingface.co/oteam/grnade-v0.3.2-1state-das)**: v0.3.2, 1 state (`das`).
- **[oteam/grnade-v0.3.2-1state-multi](https://huggingface.co/oteam/grnade-v0.3.2-1state-multi)**: v0.3.2, 1 state (`multi`).
- **[oteam/grnade-v0.3.2-2state-all](https://huggingface.co/oteam/grnade-v0.3.2-2state-all)**: v0.3.2, 2 states (`all`).
- **[oteam/grnade-v0.3.2-3state-all](https://huggingface.co/oteam/grnade-v0.3.2-3state-all)**: v0.3.2, 3 states (`all`).
- **[oteam/grnade-v0.3.2-3state-das](https://huggingface.co/oteam/grnade-v0.3.2-3state-das)**: v0.3.2, 3 states (`das`).
- **[oteam/grnade-v0.3.2-3state-multi](https://huggingface.co/oteam/grnade-v0.3.2-3state-multi)**: v0.3.2, 3 states (`multi`).
- **[oteam/grnade-v0.3.2-5state-all](https://huggingface.co/oteam/grnade-v0.3.2-5state-all)**: v0.3.2, 5 states (`all`).
- **[oteam/grnade-v0.3.2-5state-das](https://huggingface.co/oteam/grnade-v0.3.2-5state-das)**: v0.3.2, 5 states (`das`).
- **[oteam/grnade-v0.3.2-5state-multi](https://huggingface.co/oteam/grnade-v0.3.2-5state-multi)**: v0.3.2, 5 states (`multi`).

### Model Specification

| Variant | Encoder Blocks | Decoder Blocks | Node Scalar / Vector Size | Edge Scalar / Vector Size | Input Edge Channels | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------- | -------------- | -------------- | ------------------------- | ------------------------- | ------------------- | ------------------ | --------- | -------- |
| v1      | 4              | 4              | 128 / 16                  | 64 / 4                    | 132                 | 2.157              | 0.009006  | 0.004482 |
| v0.3.2  | 4              | 4              | 128 / 16                  | 64 / 4                    | 131                 | 2.157              | —         | —        |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.grnade](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/grnade)
- **Paper**: [gRNAde: Geometric Deep Learning for 3D RNA inverse design](https://arxiv.org/abs/2305.14749), [Generative inverse design of RNA structure and function with gRNAde](https://www.biorxiv.org/content/10.1101/2025.11.29.691298)
- **Developed by**: Chaitanya K. Joshi, Arian R. Jamasb, Ramon Viñas, Charles Harris, Simon V. Mathis, Alex Morehead, Rishabh Anand, Pietro Liò, Edoardo Gianni, Samantha L. Y. Kwok, and Philipp Holliger
- **Model type**: Multi-conformation GVP encoder with an autoregressive RNA sequence decoder
- **Original Repository**: [chaitjo/geometric-rna-design](https://github.com/chaitjo/geometric-rna-design)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### RNA Sequence Design

You can use this model directly with a pipeline for RNA sequence design from a backbone and secondary structure:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("rna.cif")
pipeline = ofoldx.pipeline("design", model="oteam/grnade")
result = pipeline(structure, secondary_structure="((((....))))", num_candidates=4, temperature=0.2)
```

The dot-bracket string covers the selected RNA chain; use `instance_id` when the structure contains several RNA instances.
Each candidate contains the designed molecular target and named sequence scores.
The corresponding design records are available in `result.records`.

### Downstream Use

#### Multi-Conformation Design

You can condition one sequence design on multiple aligned conformations of the same RNA:

```python
import ofoldx
from ofoldx.io import read_structure

open_structure, _ = read_structure("rna_open.cif")
closed_structure, _ = read_structure("rna_closed.cif")
pipeline = ofoldx.pipeline("design", model="oteam/grnade")
result = pipeline((open_structure, closed_structure), secondary_structure="((((....))))")
```

The conformations must contain the same RNA sequence.
The first is the design target; later conformations supply structural context.

## Training Details

gRNAde is trained to recover RNA nucleotide identities from one or more backbone conformations and, in v1, from secondary-structure and partial-sequence constraints.

### Training Data

The ICLR 2025 methodology used RNASolo, a curated set of RNA 3D structures from the [PDB](https://www.rcsb.org/) at 4.0 Å resolution or better with a 31 October 2023 cutoff, comprising 4,223 unique RNA sequences, 12,011 structures, and over 2.8 million nucleotides.
RNAs were clustered structurally with US-align at a TM-score threshold of 0.45, with separate single-state and multi-state splits; very short RNAs (<10 nt) were excluded and RNAs longer than 1,000 nt were added directly to training.
The v1.0.0 model described in the 2025 bioRxiv paper was trained on 4,211 RNASolo structures up to 500 nucleotides at ≤4.0 Å with the same 31 October 2023 cutoff.
The upstream authors provide the [RNASolo dataset](https://huggingface.co/datasets/chaitjo/gRNAde_datasets).

### Training Procedure

gRNAde uses autoregressive sequence recovery; the v0.3.2 paper reports cross-entropy with label smoothing 0.05 and teacher forcing during training.
The v0.3.2 model uses a 4-layer encoder and 4-layer decoder GVP-GNN with 128 scalar/16 vector node features, 64 scalar/4 vector edge features, 32 spatial neighbors, 0.1 Å Gaussian coordinate noise, and dropout 0.5; it was trained for up to 50 epochs with Adam (learning rate 1e-4, ×0.9 decay on plateau with patience 5), and training from scratch takes roughly 2–6 hours on a single NVIDIA A100 GPU.
The v1.0.0 model adds explicit 1D/2D/3D graph edges and sequence-constraint logit biasing, and drops the 3D backbone coordinates and 3D edges for 50% of training examples each epoch; its paper does not report a separate optimizer, step count, or GPU configuration.

## Citation

```bibtex
@inproceedings{joshi2025grnade,
  title={g{RNA}de: Geometric Deep Learning for 3D RNA inverse design},
  author={Joshi, Chaitanya K and Jamasb, Arian R and Vi{\~n}as, Ramon and
          Harris, Charles and Mathis, Simon V and Morehead, Alex and
          Anand, Rishabh and Li{\`o}, Pietro},
  booktitle={International Conference on Learning Representations},
  year={2025}
}

@article{joshi2025generative,
  author = {Joshi, Chaitanya K. and Gianni, Edoardo and Kwok, Samantha L. Y. and Mathis, Simon V. and Liò, Pietro and Holliger, Philipp},
  title = {Generative inverse design of RNA structure and function with g{RNA}de},
  year = {2025},
  doi = {10.1101/2025.11.29.691298},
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

Please contact the authors of the [gRNAde paper](https://arxiv.org/abs/2305.14749) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream gRNAde source code and model checkpoints are distributed under the MIT License.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```
