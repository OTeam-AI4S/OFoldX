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

This is an UNOFFICIAL implementation of the [De novo design of protein structure and function with RFdiffusion](https://doi.org/10.1038/s41586-023-06415-8) by Joseph L. Watson, David Juergens, Nathaniel R. Bennett, Brian L. Trippe, Jason Yim, Helen E. Eisenach, and Woody Ahern.

The OFFICIAL repository of RFdiffusion is at [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion).

**The team releasing RFdiffusion did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RFdiffusion reverses diffusion over protein residue frames with a RoseTTAFold-style denoiser and SE(3)-equivariant structure updates.
Its sampler couples Gaussian C-alpha translation diffusion with IGSO(3) rotation diffusion.
Sequence, MSA, pair, template, and timestep features provide model-specific conditioning.

Architecture and preparation defaults are defined by [`RfDiffusionConfig`][ofoldx.models.rfdiffusion.RfDiffusionConfig] and [`RfDiffusionProcessorConfig`][ofoldx.models.rfdiffusion.RfDiffusionProcessorConfig]. The model is [`RfDiffusionModel`][ofoldx.models.rfdiffusion.RfDiffusionModel], the processor is [`RfDiffusionProcessor`][ofoldx.models.rfdiffusion.RfDiffusionProcessor], and the pipeline is [`RfDiffusionPipeline`][ofoldx.models.rfdiffusion.RfDiffusionPipeline]. Raw tensors are carried by [`RfDiffusionInput`][ofoldx.models.rfdiffusion.RfDiffusionInput], [`RfDiffusionOutput`][ofoldx.models.rfdiffusion.RfDiffusionOutput], and [`RfDiffusionSamplingOutput`][ofoldx.models.rfdiffusion.RfDiffusionSamplingOutput].

Please refer to the [Training Details](#training-details) section for more information on the training process.

> [!WARNING]
> Numerical parity with released RFdiffusion checkpoints has not been independently verified for every converted variant.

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

Parameter counts use the OFoldX token vocabulary (72 residue classes). The fold-conditioned variants enable hotspot, secondary-structure, and block-adjacency inputs, giving 79 template-single channels and 47 template-pair channels and adding 1,344 parameters. FLOPs and MACs are single-forward estimates for a batch of one three-residue protein at diffusion timestep 50 with one non-recycled denoising pass, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`: base 848,633,691 FLOPs and 420,713,664 MACs; fold-conditioned 848,653,275 FLOPs and 420,723,456 MACs. Sampling multiplies the denoiser cost by the number of reverse-diffusion steps.

### Batched Inputs

`RfDiffusionModel.forward` and `RfDiffusionModel.sample` accept dense batched tensors with a leading batch axis (`B >= 1`) and ragged batches whose residue-axis fields are `danling.tensors.NestedTensor` values. Ragged tensors are consumed directly through the model path with packed values and canonical nested helpers, without padding or a custom batching API: residue-axis fields use `ragged_dims=(0,)`, pair fields use `ragged_dims=(0, 1)`, per-item symmetry and guidance programs are packed by batch item, and outputs preserve the batch axis as nested tensors with matching element order. `ofoldx.models.training.collate` builds a dense or ragged nested batch from single-item prepared features using the field metadata on `RfDiffusionInput`, and `RfDiffusionPipeline.forward` batches candidates with that helper into one sampling call while preserving candidate order and generator reproducibility. Incompatible feature layouts or malformed potential programs raise explicit request errors instead of falling back to per-candidate sampling.

### Links

- **Code**: [ofoldx.models.rfdiffusion](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfdiffusion)
- **Paper**: [De novo design of protein structure and function with RFdiffusion](https://doi.org/10.1038/s41586-023-06415-8)
- **Developed by**: Joseph L. Watson, David Juergens, Nathaniel R. Bennett, Brian L. Trippe, Jason Yim, Helen E. Eisenach, Woody Ahern, Andrew J. Borst, Robert J. Ragotte, Lukas F. Milles, Basile I. M. Wicky, Nikita Hanikel, Samuel J. Pellock, Alexis Courbet, William Sheffler, Jue Wang, Preetham Venkatesh, Isaac Sappington, Susana Vázquez Torres, Anna Lauko, Valentin De Bortoli, Emile Mathieu, Sergey Ovchinnikov, Regina Barzilay, Tommi S. Jaakkola, Frank DiMaio, Minkyung Baek, and David Baker
- **Model type**: SE(3)-equivariant protein backbone diffusion model
- **Original Repository**: [RosettaCommons/RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) (revision `2d0c003df46b9db41d119321f15403dec3716cd9`)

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

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs:

```python
import torch

from ofoldx.models.conditions import GeneratedSegment
from ofoldx.models.rfdiffusion import (
    RfDiffusionPipeline,
    RfDiffusionPlacements,
    RfDiffusionProcessor,
)
from ofoldx.models.rfdiffusion.convert import convert_rfdiffusion_model

model = convert_rfdiffusion_model("Base_ckpt.pt")
processor = RfDiffusionProcessor.from_model(model)
pipeline = RfDiffusionPipeline(model=model, processor=processor)
placement = RfDiffusionPlacements({"binder": {"binder": GeneratedSegment("protein", 100, 100)}})
prepared = processor.prepare_input(None, placement=placement)
with torch.inference_mode():
    sampled = model.sample(prepared.features, num_sampling_steps=50)
result = pipeline(None, placement=placement, seed=1016)
```

`model.sample` initializes generated coordinates before reverse diffusion. `model.forward` runs one differentiable denoising pass and therefore requires a prepared input whose observed N/CA/C backbone is complete (for example an observed source structure or a motif-only input); generated placements without coordinates are intended for `model.sample`.

[`RfDiffusionProcessor`][ofoldx.models.rfdiffusion.RfDiffusionProcessor] builds an [`RfDiffusionInput`][ofoldx.models.rfdiffusion.RfDiffusionInput] from a source structure or generated placement specification, a canonical protein atom14 layout, residue identities, motif and sequence-visibility masks, secondary-structure and block-adjacency features, symmetry declarations, and optional guidance potentials. Its [`RfDiffusionProcessorConfig`][ofoldx.models.rfdiffusion.RfDiffusionProcessorConfig] carries the supported preprocessing schema; `from_model` derives it from the checkpoint widths, `validate_model_input_layout` rejects processor/model schema mismatches, and unsupported conditioning arguments raise `model_capacity` instead of being ignored.

#### Checkpoint Conversion

Convert a released `Base_ckpt.pt` or variant checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rfdiffusion.convert \
  --checkpoint_path Base_ckpt.pt \
  --output_dir rfdiffusion
```

The conversion helpers in `ofoldx.models.rfdiffusion.convert` (`convert_rfdiffusion_checkpoint`, `convert_rfdiffusion_model`, `translate_rfdiffusion_state`, `convert_rfdiffusion_state_dict_key`, `load_rfdiffusion_checkpoint`, `rfdiffusion_schedule`, and `rfdiffusion_config_from_checkpoint`) map released parameter names onto the canonical OFoldX module tree, regenerate token-dependent weights onto the 72 canonical token classes, and optionally retain the IGSO(3) schedule in persistent model buffers. `RfDiffusionConvertConfig` configures the command line. State translation and repository loading preserve exact source tensor dtypes and values without downcasting or widening floating precision; integral and boolean tensors retain their exact types.

The released IGSO(3) lookup table is read from `schedules/T_50_omega_1000_min_sigma_0_02_min_b_1_5_max_b_2_5_schedule_linear.pkl` at RosettaCommons/RFdiffusion revision `2d0c003df46b9db41d119321f15403dec3716cd9` (source SHA-256 `cd79d3b77b3dc80d727ae0295f932b88cdfc0e5805e0ced29ce3c719518a1e23`; value-preserving NPZ SHA-256 `89f97b26604e875e05907d465856d9b5ae5f9375482cc463dfa8d007d6e05db8`). Conversion copies the five float64 arrays into persistent `igso3_*` model buffers as float64 without precision loss; inference does not read a separate schedule file.

## Training Details

RFdiffusion is a denoising diffusion model over protein residue frames, initialized from RoseTTAFold structure-prediction weights and fine-tuned for conditional backbone design.

### Training Data

The base RFdiffusion model was trained on monomer structures from the PDB dataset used to train RoseTTAFold, restricted to structures with at most 384 residues; 20% of examples were unconditional and 80% contained a contiguous motif with known sequence and structure.
The RoseTTAFold training mixture underlying these structures included PDB monomers and homo-oligomers, PDB hetero-oligomers released before 2 August 2021, AlphaFold2-predicted structures, and negative protein–protein pairs.
Fine-tuned variants add conditional tasks: the enzyme active-site model mixes 30% base tasks with 70% triple-contact active-site motifs (three residues more than 10 positions apart with pairwise Cβ–Cβ distances below 6 Å and optional flanking residues) and trains for 5 epochs; the complex model trains from the base model on 50% monomers and 50% protein complexes with one side noised and 0–20% target hotspot residues; a separate fold-conditioned model adds DSSP secondary-structure and block-adjacency features.

### Training Procedure

Forward noising adds Gaussian noise to Cα coordinates with a linear variance schedule `β(t)` from 0.01 to 0.07 and Brownian motion on SO(3) with `σ_t = σ_min + (t/T)β_r,min + ½(t/T)²(β_r,max − β_r,min)`, where `σ_min = 0.02`, `β_r,min = 1.5`, and `β_r,max = 2.5`; training uses `T = 200` diffusion timesteps.
The model predicts clean residue frames (Cα position and N-Cα-C rotation) and uses structure self-conditioning in 50% of training examples.
The base objective is `LFrame + L2D`: `LFrame` is a clamped frame MSE (`w_trans = 0.5`, `w_rot = 1.0`, `d_clamp = 10 Å`, `p_clamp = 0.9`) exponentially weighted across the network's structure-iteration outputs (`γ = 0.99`), and `L2D` is a cross-entropy distogram and anglegram loss (`w2D = 1.0`).
Base training used crop size 384, pseudo-batch size 64, 5 epochs of 25,600 structures, learning rate `5e-4` decayed by 0.95 every 10,000 steps, coordinate scaling 0.25, and motif masks covering 20–100% of residues; the active-site fine-tune upweights motif displacement loss by 10×.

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

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

The OFoldX implementation is an original reimplementation of RFdiffusion in the OFoldX model interface. Upstream model weights, source code, and documentation are distributed by the [RosettaCommons RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) project under their own terms.

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfdiffusion.RfDiffusionConfig]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionConfig
[ofoldx.models.rfdiffusion.RfDiffusionInput]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionInput
[ofoldx.models.rfdiffusion.RfDiffusionModel]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionModel
[ofoldx.models.rfdiffusion.RfDiffusionOutput]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionOutput
[ofoldx.models.rfdiffusion.RfDiffusionPipeline]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionPipeline
[ofoldx.models.rfdiffusion.RfDiffusionProcessor]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionProcessor
[ofoldx.models.rfdiffusion.RfDiffusionProcessorConfig]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionProcessorConfig
[ofoldx.models.rfdiffusion.RfDiffusionSamplingOutput]: https://ofoldx.valtech.ai/models/rfdiffusion/#ofoldx.models.rfdiffusion.RfDiffusionSamplingOutput
