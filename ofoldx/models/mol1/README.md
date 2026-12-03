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

# Mol-1

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of Mol-1, as described in [Mol-1: Open Frontier Biomolecular Intelligence](https://github.com/molence/Mol-1/blob/main/assets/report.pdf) by Molence Bio.

The OFFICIAL repository of Mol-1 is at [molence/Mol-1](https://github.com/molence/Mol-1).

**The team releasing Mol-1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

Mol-1 combines atom and token embeddings with an MSA-conditioned recycled PairMixer and Pairformer trunk, EDM coordinate diffusion, and distogram and confidence heads.
The first eight trunk blocks update the pair representation at width 448.
The remaining 40 blocks operate at width 320, with learned projections between widths.
Both checkpoints support aligned structural templates. [Mol-1-constraint](https://github.com/molence/Mol-1/tree/constraint) also embeds site, exclusion, and contact masks into the initial pair representation.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/mol1](https://huggingface.co/oteam/mol1)**: Base all-atom structure prediction model.
- **[oteam/mol1-constraint](https://huggingface.co/oteam/mol1-constraint)**: Constraint-conditioned variant with site, exclusion, and contact masks.

### Model Specification

| PairMixer Blocks | Pairformer Blocks | MSA Stages | Template Blocks | Confidence Blocks | Single Size | Pair Sizes | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------------- | ----------------- | ---------- | --------------- | ----------------- | ----------- | ---------- | ------------ | -------------- | ------------------ | --------- | -------- |
| 8                | 40                | 4          | 2               | 4                 | 384         | 448, 320   | 20           | 200            | 576.949            | 11.427    | 5.701    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.mol1](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/mol1)
- **Paper**: [Mol-1: Open Frontier Biomolecular Intelligence](https://github.com/molence/Mol-1/blob/main/assets/report.pdf)
- **Developed by**: Molence Bio
- **Model type**: PairMixer- and Pairformer-based all-atom biomolecular structure predictor with EDM coordinate diffusion
- **Original Repository**: [molence/Mol-1](https://github.com/molence/Mol-1)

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
pipeline = ofoldx.pipeline("fold", model="oteam/mol1")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

Atoms must have known elements and formal charges.

### Downstream Use

#### Alignment and Template Evidence

Pass prepared protein or RNA alignments as `msa=` and aligned protein templates as `templates=` in the pipeline call.
For `oteam/mol1-constraint`, `constraint_features=` accepts three binary masks of shape `(N, N, 3)` in token order. The site and exclusion channels point from partner to residue. The contact channel is symmetric.

## Training Details

Mol-1 is trained for all-atom biomolecular structure prediction with coordinate-diffusion, distogram, and confidence objectives, and a constraint-conditioned variant is fine-tuned from the base model.

### Training Data

Mol-1 was trained on experimentally determined [PDB](https://www.rcsb.org/) structures released before 30 September 2021, together with curated synthetic data. The report describes data sourcing, systematic quality filtering, and synthetic data generation across drug-discovery modalities, including antibodies, small molecules, peptides, and molecular glues. The upstream release also provides preprocessing scripts that apply AlphaFold 3-style structure filters and 40% sequence-identity cluster weighting to user-provided CIF files.
The base checkpoint supports aligned structural templates. Mol-1-constraint is fine-tuned from Mol-1 using structures from protein–protein (50%), protein–ligand (40%), protein–DNA (5%), and protein–RNA (5%) interfaces.

### Training Procedure

Mol-1 uses a heterogeneous 48-block trunk (8 PairMixer blocks at 448 pair channels followed by 40 Pairformer blocks at 320 pair channels, with learned projections; 577M parameters), an all-atom diffusion transformer, and confidence heads. Training jointly schedules crop size and recycling depth: recycling cycles are sampled from a discretized Beta distribution with a cap of K = 4 (Beta(1, 1), uniform 1–4 cycles) at the start, then Beta(2, 2) and finally Beta(2, 1) to shift toward deeper trajectories as crops grow. The native structural objective is 4.0 × (MSE + smooth LDDT) + 0.03 × distogram, together with confidence-head training.
Mol-1-constraint trains constraint conditioners and the last 8 Pairformer blocks (48.7M of 577.4M parameters) on online-sampled SITE, EXCLUSION, and CONTACT constraints, while the confidence head is frozen with stop-gradient. It adds 0.6 × L_site + 0.1 × L_excl + 0.1 × L_contact to the native loss, uses Adam (β1=0.9, β2=0.95, weight decay 1e-8, gradient clipping 10), peak learning rates 6e-3 for the conditioners and 3e-4 for the unfrozen trunk blocks with 101-step warm-up and cosine decay over 2,000 iterations, 384-token crops, 32 diffusion samples per structure, bfloat16 precision, and an EMA checkpoint with decay 0.999.

In OFoldX, the built-in training contract uses [`Mol1Loss`][ofoldx.models.mol1.Mol1Loss] (or [`mol1_loss`][ofoldx.models.mol1.mol1_loss]) aligned with upstream `MolLoss`: `alpha_diffusion = 4.0` (entity-weighted EDM MSE with DNA/RNA weight 5.0 and ligand weight 10.0, smooth lDDT weight 1.0, and optional bond loss), `alpha_distogram = 0.03`, and resolution-gated `alpha_confidence = 1e-4` (pLDDT, PDE, resolved, and PAE with stop-gradient on trunk representations and coordinates when `config.confidence.stop_gradient` is enabled).

## Citation

```bibtex
@techreport{molence2026mol1,
  author = {{Molence Bio}},
  title = {Mol-1: Open Frontier Biomolecular Intelligence},
  institution = {Molence Bio},
  year = {2026},
  url = {https://github.com/molence/Mol-1/blob/main/assets/report.pdf},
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

Please contact the authors of the [Mol-1 paper](https://github.com/molence/Mol-1/blob/main/assets/report.pdf) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.mol1.Mol1Loss]: https://ofoldx.valtech.ai/models/mol1/#ofoldx.models.mol1.Mol1Loss
[ofoldx.models.mol1.mol1_loss]: https://ofoldx.valtech.ai/models/mol1/#ofoldx.models.mol1.mol1_loss
