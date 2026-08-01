---
tags:
  - Biology
  - Protein
  - Protein Design
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RFdiffusion

Pre-trained model for protein backbone generation from placement specifications and optional structural motifs.

## Disclaimer

This is an UNOFFICIAL implementation of RFdiffusion, as described in [De novo design of protein structure and function with RFdiffusion](https://doi.org/10.1038/s41586-023-06415-8) by Joseph L. Watson, David Juergens, Nathaniel R. Bennett, Brian L. Trippe, Jason Yim, Helen E. Eisenach, and Woody Ahern.

The OFFICIAL repository of RFdiffusion is at [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion).

**The team releasing RFdiffusion did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RFdiffusion reverses diffusion over protein residue frames with a RoseTTAFold-style denoiser and SE(3)-equivariant structure updates.
Its sampler couples Gaussian C-alpha translation diffusion with IGSO(3) rotation diffusion.
Sequence, MSA, pair, template, and timestep features provide model-specific conditioning.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rfdiffusion-base](https://huggingface.co/oteam/rfdiffusion-base)**: De novo generation and motif scaffolding (`Base_ckpt.pt`).
- **[oteam/rfdiffusion-base-epoch8](https://huggingface.co/oteam/rfdiffusion-base-epoch8)**: The earlier base checkpoint (`Base_epoch8_ckpt.pt`).
- **[oteam/rfdiffusion-complex-base](https://huggingface.co/oteam/rfdiffusion-complex-base)**: Complex and binder design (`Complex_base_ckpt.pt`).
- **[oteam/rfdiffusion-complex-beta](https://huggingface.co/oteam/rfdiffusion-complex-beta)**: Topology-diverse, beta-rich binder design (`Complex_beta_ckpt.pt`).
- **[oteam/rfdiffusion-complex-fold-base](https://huggingface.co/oteam/rfdiffusion-complex-fold-base)**: Fold-conditioned complex design (`Complex_Fold_base_ckpt.pt`).
- **[oteam/rfdiffusion-inpaint-seq](https://huggingface.co/oteam/rfdiffusion-inpaint-seq)**: Sequence-conditioned inpainting (`InpaintSeq_ckpt.pt`).
- **[oteam/rfdiffusion-inpaint-seq-fold](https://huggingface.co/oteam/rfdiffusion-inpaint-seq-fold)**: Fold-conditioned inpainting (`InpaintSeq_Fold_ckpt.pt`).
- **[oteam/rfdiffusion-active-site](https://huggingface.co/oteam/rfdiffusion-active-site)**: Active-site motif scaffolding (`ActiveSite_ckpt.pt`).

### Model Specification

| Variant                                | Main Blocks | Extra Blocks | Refinement Blocks | MSA Size | Pair Size | Diffusion Timesteps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| -------------------------------------- | ----------- | ------------ | ----------------- | -------- | --------- | ------------------- | ------------------ | --------- | -------- |
| Base, complex, inpaint and active-site | 32          | 4            | 4                 | 256      | 128       | 50                  | 59.892             | 0.849     | 0.421    |
| Fold-conditioned                       | 32          | 4            | 4                 | 256      | 128       | 50                  | 59.893             | 0.849     | 0.421    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rfdiffusion](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfdiffusion)
- **Paper**: [De novo design of protein structure and function with RFdiffusion](https://doi.org/10.1038/s41586-023-06415-8)
- **Developed by**: Joseph L. Watson, David Juergens, Nathaniel R. Bennett, Brian L. Trippe, Jason Yim, Helen E. Eisenach, Woody Ahern, Andrew J. Borst, Robert J. Ragotte, Lukas F. Milles, Basile I. M. Wicky, Nikita Hanikel, Samuel J. Pellock, Alexis Courbet, William Sheffler, Jue Wang, Preetham Venkatesh, Isaac Sappington, Susana Vázquez Torres, Anna Lauko, Valentin De Bortoli, Emile Mathieu, Sergey Ovchinnikov, Regina Barzilay, Tommi S. Jaakkola, Frank DiMaio, Minkyung Baek, and David Baker
- **Model type**: SE(3)-equivariant protein backbone diffusion model
- **Original Repository**: [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Backbone Design

You can use this model directly with a pipeline for 100-residue protein backbone generation:

```python
import ofoldx
from ofoldx.models.conditions import GeneratedSegment
from ofoldx.models.rfdiffusion import RfDiffusionPlacements

placement = RfDiffusionPlacements({"binder": {"binder": GeneratedSegment("protein", 100, 100)}})
pipeline = ofoldx.pipeline("design", model="oteam/rfdiffusion-base")
result = pipeline(None, placement=placement, seed=1016)
```

Generated residues have the unknown identity `UNK`.
Use a sequence-design model such as ProteinMPNN to assign amino acids.

## Training Details

RFdiffusion is a denoising diffusion model over protein residue frames, initialized from RoseTTAFold structure-prediction weights and fine-tuned for conditional backbone design.

### Training Data

The base RFdiffusion model was trained on monomer structures from the PDB dataset used to train RoseTTAFold (at most 384 residues; 20% unconditional and 80% contiguous motif scaffolding).
Fine-tuned variants add enzyme active-site motifs, protein complexes with hotspot conditioning, and DSSP secondary-structure and block-adjacency conditioning.

### Training Procedure

Forward noising adds Gaussian noise to Cα coordinates and Brownian motion on SO(3) over `T = 200` training timesteps, with structure self-conditioning in 50% of examples.
The base objective combines clamped frame MSE (`LFrame`) and cross-entropy distogram/anglegram loss (`L2D`), trained with crop size 384, pseudo-batch size 64, and learning rate `5e-4`.

> **Training provenance:** Upstream `RosettaCommons/RFdiffusion` did not release training scripts. OFoldX provides a paper-based training implementation via [`RfDiffusionLoss`][ofoldx.models.rfdiffusion.RfDiffusionLoss], [`rfdiffusion_loss`][ofoldx.models.rfdiffusion.rfdiffusion_loss], and [`RfDiffusionStructureTarget`][ofoldx.models.rfdiffusion.RfDiffusionStructureTarget] following Watson et al. (2023): Cα denoising MSE, rotation-matrix frame MSE, `c6d` distogram/orientation cross-entropy, and auxiliary masked sequence cross-entropy.

## Citation

```bibtex
@article{watson2023denovo,
  author = {Watson, Joseph L. and Juergens, David and Bennett, Nathaniel R. and others},
  title = {De novo design of protein structure and function with RFdiffusion},
  journal = {Nature},
  volume = {620},
  number = {7976},
  pages = {1089--1100},
  year = {2023},
  doi = {10.1038/s41586-023-06415-8}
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

Please contact the authors of the [RFdiffusion paper](https://doi.org/10.1038/s41586-023-06415-8) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfdiffusion.RfDiffusionLoss]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionLoss
[ofoldx.models.rfdiffusion.rfdiffusion_loss]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.rfdiffusion_loss
[ofoldx.models.rfdiffusion.RfDiffusionStructureTarget]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionStructureTarget
