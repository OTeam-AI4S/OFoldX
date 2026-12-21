---
tags:
  - Biology
  - Protein Design
  - All-Atom Design
  - Flow Matching
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RFdiffusion2

Pre-trained all-atom flow-matching model for de novo protein, nucleic-acid, and small-molecule biomolecular design.

## Disclaimer

This is an UNOFFICIAL implementation of the [Atom-level enzyme active site scaffolding using RFdiffusion2](https://doi.org/10.1038/s41592-025-02975-x) by Woody Ahern, Jason Yim, and Doug Tischer.

The OFFICIAL repository of RFdiffusion2 is at [RosettaCommons/RFdiffusion2](https://github.com/RosettaCommons/RFdiffusion2).

**The team releasing RFdiffusion2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RFdiffusion2 combines a three-track all-atom trunk (latent MSA, extra MSA, and pair representations) with a per-token SE(3) structure and torsion track and a flow-matching objective over residue rigid frames. The released inference variants, `RFD_140.pt` (all-atom with nucleic acids and small molecules) and `RFD_173.pt` (protein-focused), predict all-atom coordinates and sequences under motif, secondary-structure, or ligand conditioning.

The OFoldX implementation uses a canonical module tree (`latent_msa_embedding`, `full_msa_embedding`, `bond_embedding`, `template_embedding`, `recycling`, `trunk`, `distance_head`, `token_head`, `lddt_head`, `pae_head`, `pde_head`, and `bind_head`) and converts released RFdiffusion2 checkpoints onto it. Like the canonical OFoldX all-atom design family, tokens use the 72 canonical sequence classes plus a companion `element_ids` field over 47 element/ATM classes: token embeddings and linear feature inputs preserve element identities through 119-row token tables and companion element projections, while the sequence head predicts the 72 canonical classes in token-first order with untrained classes masked. The three-track trunk uses depth-one latent/extra MSA tracks, canonical template token channels, and shared all-atom coordinate conversion. Inference features include radius-of-gyration, relative-SASA, and sinusoidal-timestep channels concatenated to the 72-class canonical token template features and confidence channel, giving 107 single-template channels, with 68 pair-template channels.

Checkpoint conversion preserves the released tensor precision and values exactly (no floating dtype casting), regenerates source 80-class token and 79-class template weights onto canonical token channels, and factors source element columns into companion `element_projection` parameters. Sampling integrates reverse flow matching over residue frames with IGSO(3) rotation noise and OT-aligned translation noise, restores fixed motifs, and supports dense or ragged `NestedTensor` batches; per-block trajectory scores are returned in final-first order and sequences are surfaced through the pipeline.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

One released architecture variant is exposed under the `rfdiffusion2` model family.

### Model Specification

| Extra Blocks | Main Blocks | Refinement Blocks | MSA Width | Extra-MSA Width | Pair Width | Template Width | Template Single Channels | Template Pair Channels | Atom Slots | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | ----------- | ----------------- | --------- | --------------- | ---------- | -------------- | ------------------------ | ---------------------- | ---------- | ------------------ | --------- | -------- |
| 4            | 32          | 4                 | 256       | 64              | 192        | 64             | 107                      | 68                     | 36         | 82.897             | 1.144     | 0.567    |

Parameter count uses `count_parameters` from `multimolecule.utils`. FLOPs and MACs are single-forward estimates for a three-residue protein with one recycle, measured with `calculate_flops` and `calculate_macs` from the same package.

### Batched Inputs

`RfDiffusion2Processor.prepare_input` returns a single-item dense input with leading batch axis `B=1`. Batch prepared items with `ofoldx.models.training.collate`, which uses the input field metadata to build batch-first `NestedTensor` fields over the ragged token, pair, and ligand frame/chiral axes while keeping `timestep` dense `(B,)`. Dense `Tensor` batches with a leading `B` axis are also accepted.

`model.forward` and `model.sample` execute full dense or nested batches through the embeddings, trunk, template embedder, refinement block, and prediction heads, preserving masks and batch order. Dense outputs stay batch-first tensors; ragged token and pair outputs stay batch-first `NestedTensor` values. Sampling uses one continuous generator stream across the batch. `RfDiffusion2Pipeline.forward` collates realised candidates with `training.collate`, samples them in one call, and `decode_candidate(..., index=...)` decodes each candidate onto its own target. Lennard-Jones and chiral refinement features are normalized per item and support both dense and ragged batches; self-conditioning defaults to the configured checkpoint value (`False`) and can be enabled explicitly per call.

### Links

- **Code**: [RFdiffusion2 model directory](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfdiffusion2)
- **Paper**: [Atom-level enzyme active site scaffolding using RFdiffusion2](https://doi.org/10.1038/s41592-025-02975-x)
- **Developed by**: Woody Ahern, Jason Yim, Doug Tischer, Saman Salike, Seth M. Woodbury, Donghyo Kim, Indrek Kalvet, Yakov Kipnis, Brian Coventry, Han Raut Altae-Tran, Magnus S. Bauer, Regina Barzilay, Tommi S. Jaakkola, Rohith Krishna, and David Baker
- **Model type**: Three-track all-atom trunk with flow-matching rigid-frame diffusion
- **Original Repository**: [RosettaCommons/RFdiffusion2](https://github.com/RosettaCommons/RFdiffusion2)

The OFoldX implementation is an independently written typed PyTorch reimplementation of the upstream RFdiffusion2 release adapted to OFoldX model, preparation, and design-result contracts. Preparation uses OFoldX canonical structures, layouts, and slot correspondences. Converted checkpoints preserve the released parameter set, but numerical parity should be validated with the parity harness for the target checkpoint and runtime configuration.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### All-Atom Structure and Sequence Design

Run all-atom design through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("design", model="./rfdiffusion2")
result = pipeline(protein, num_candidates=2)
design = result.best
print(design.scores["mean_plddt"])
print(design.structure)
```

[`RfDiffusion2Pipeline`][ofoldx.models.rfdiffusion2.RfDiffusion2Pipeline] returns an [`RfDiffusion2DesignResult`][ofoldx.models.rfdiffusion2.RfDiffusion2DesignResult] whose [`RfDiffusion2DesignCandidate`][ofoldx.models.rfdiffusion2.RfDiffusion2DesignCandidate] entries contain:

- `structure`: decoded all-atom coordinates on the prepared target. Fixed motifs retain their input coordinates and evidence; regenerated atoms carry generated evidence.
- `scores["mean_plddt"]`: mean per-token predicted lDDT on the `0--100` scale.
- `metrics["plddt"]`: per-token predicted lDDT on the `0--100` scale.
- `trajectory`: optional per-step reverse-sampling trajectory when `return_trajectory=True`, ordered final-first.
- `sequence` and `sequence_indices`: decoded canonical sequence string and token indices for each candidate.

Use `motif_mask` to fix selected tokens (including explicit partial ligand or atomized motifs), `inpaint_sequence` to hide residue identities while retaining structure, and `inpaint_structure` to regenerate coordinates. Supplying a structure with observed backbone or ligand atoms fixes those present tokens as a motif by default.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs:

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.rfdiffusion2 import RfDiffusion2Pipeline, RfDiffusion2Processor
from ofoldx.models.rfdiffusion2.convert import convert_rfdiffusion2_model

model = convert_rfdiffusion2_model("RFD_140.pt")
processor = RfDiffusion2Processor.from_model(model)
pipeline = RfDiffusion2Pipeline(model=model, processor=processor)

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
prepared = processor.prepare_input(protein)
with torch.inference_mode():
    output = model.forward(prepared.features)
sample = model.sample(prepared.features, num_sampling_steps=100)
result = pipeline.design(protein, num_candidates=1)
```

[`RfDiffusion2Processor`][ofoldx.models.rfdiffusion2.RfDiffusion2Processor] builds an [`RfDiffusion2Input`][ofoldx.models.rfdiffusion2.RfDiffusion2Input] using the OFoldX layout table [`RFDIFFUSION2_LAYOUT`][ofoldx.models.rfdiffusion2.RFDIFFUSION2_LAYOUT] and shared slot mapping. Prepared features contain one-hot canonical `residue_type_features`, `sequence_visible_mask`, `element_ids`, `small_molecule_mask`, `chemistry_rows`, `terminus_types`, `chain_index`, `motif_mask`, `residue_index`, `token_bond_types`, `topological_bond_distances`, `frame_atom_index`, `chiral_atom_index`, all-atom slot coordinates and availability, and the initial flow time; optional `extra_token_features` and `self_condition` tensors can be supplied directly. Ligand atom tokens occupy slot one, preserve intra-ligand bond orders, use distinct element chemistry rows, derive per-atom frame indices from the molecular graph, and derive chiral constraints from ligand stereo rows. [`RfDiffusion2ProcessorConfig`][ofoldx.models.rfdiffusion2.RfDiffusion2ProcessorConfig] carries the preprocessing schema and default flow time and is matched to the model by `from_model`.

#### Checkpoint Conversion

Convert a released `RFD_140.pt` or `RFD_173.pt` checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rfdiffusion2.convert \
  --checkpoint_path RFD_140.pt \
  --output_dir rfdiffusion2
```

The conversion helpers in `ofoldx.models.rfdiffusion2.convert` (`convert_rfdiffusion2_checkpoint`, `convert_rfdiffusion2_model`, `translate_rfdiffusion2_state`, `convert_rfdiffusion2_state_dict_key`, `load_rfdiffusion2_checkpoint`, `load_reference_state`, and `rfdiffusion2_config_from_checkpoint`) unwrap `model_state_dict`, `final_state_dict`, `state_dict`, or `model` containers, strip distributed `module.` and wrapper prefixes, map released parameter names onto the canonical OFoldX module tree, regenerate token-dependent weights onto the 72 canonical sequence classes plus 47 element classes, and require an exact one-to-one match between translated and OFoldX state keys. Floating tensors keep their exact source dtype and values (the model adopts them with `assign=True`); integer and boolean tensors must already match their expected dtype. Missing, unexpected, duplicate, non-tensor, or shape-mismatched entries are rejected as `checkpoint_invalid`; `RfDiffusion2ConvertConfig` configures the command line.

## Training Details

RFdiffusion2 trains a flow-matching model over hybrid residue-frame and atom representations from random initialization, with no structure-prediction pre-training.

### Training Data

RFdiffusion2 uses the same structure sets as the released all-atom model, including protein monomer (13,872 clusters; 203,101 examples; sampled 40%), protein heteromer (14,307 clusters; 193,257 examples; sampled 20%), protein–small molecule (5,475 clusters; 114,782 examples; sampled 15%), protein–metal complex, protein–multi-residue ligand, protein–small-molecule assembly, and covalent-modification categories.
Each training example is generated by sampling a biomolecule category and a sequence cluster (cluster sizes clipped to 256–512 and divided by 512), cropping features, and randomly sampling a motif and residue representation: tip-atom motif, backbone-only motif, partial or whole ligand, free ligand, unindexed residues, and atomized residues.
The final base-model configuration uses 80% unindexed motif residues and provides ligand atom RASA labels in 50% of examples, while the ablation model uses 50% unindexed residues and broader motif sampling; stochastic centering prevents the model from inferring the motif offset.

### Training Procedure

RFdiffusion2 represents indexed residues as SE(3) frames, atomized residues as 14-atom coordinate sets, and ligand atoms as coordinates, and trains with a conditional flow-matching objective between `t = 0` (Gaussian translations and uniform SO(3) rotations) and `t = 1` (data).
For frames, translations follow a linear flow and rotations follow geodesic flow on SO(3); atomized residues and ligands follow Euclidean linear flows, and unindexed residues are paired with random indexed residues at each step.
The loss sums flow-matching terms over the SE(3)-transformer layers with layer decay `0.95`, upweights atomized-residue and ligand losses by a factor of 10, truncates the flow time to `ε = 0.9` during training (`ε = 1.0` at sampling), and scales coordinates by 0.25; no auxiliary losses are added.
Training uses Adam with learning rate `0.001`, 500 warmup steps, 0.95 decay every 5,000 steps, L2 regularization `0.01`, and 140 epochs of 25,600 steps in three stages: epochs 0–63 with batch size 24, `P_unindexed = 0.5`, and atom loss weight 1; epochs 64–108 with batch size 72, `P_unindexed = 0.8`, and atom loss weight 10; and epochs 109–140 with batch size 144, using gradient accumulation.

## Citation

```bibtex
@article{ahern2026rfdiffusion2,
  author = {Ahern, Woody and Yim, Jason and Tischer, Doug and others},
  title = {Atom-level enzyme active site scaffolding using RFdiffusion2},
  journal = {Nature Methods},
  volume = {23},
  number = {1},
  pages = {96--105},
  year = {2026},
  doi = {10.1038/s41592-025-02975-x}
}
```

> [!NOTE]
> The artifacts distributed by OFoldX are part of the OFoldX project.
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the RFdiffusion2 authors for questions about the upstream model and paper.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfdiffusion2.RFDIFFUSION2_LAYOUT]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RFDIFFUSION2_LAYOUT
[ofoldx.models.rfdiffusion2.RfDiffusion2DesignCandidate]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RfDiffusion2DesignCandidate
[ofoldx.models.rfdiffusion2.RfDiffusion2DesignResult]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RfDiffusion2DesignResult
[ofoldx.models.rfdiffusion2.RfDiffusion2Input]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RfDiffusion2Input
[ofoldx.models.rfdiffusion2.RfDiffusion2Pipeline]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RfDiffusion2Pipeline
[ofoldx.models.rfdiffusion2.RfDiffusion2Processor]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RfDiffusion2Processor
[ofoldx.models.rfdiffusion2.RfDiffusion2ProcessorConfig]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RfDiffusion2ProcessorConfig
