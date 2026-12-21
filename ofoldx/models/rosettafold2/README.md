---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RoseTTAFold2

Pre-trained model for protein three-dimensional structure prediction.

## Disclaimer

This is an UNOFFICIAL implementation of RoseTTAFold2, based on the released RoseTTAFold2 code and the paper [Efficient and accurate prediction of protein structure using RoseTTAFold2](https://www.biorxiv.org/content/10.1101/2023.05.24.542179v1) by Minkyung Baek.

The OFFICIAL repository of RoseTTAFold2 is at [uw-ipd/RoseTTAFold2](https://github.com/uw-ipd/RoseTTAFold2).

**The team releasing RoseTTAFold2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RoseTTAFold2 embeds clustered and extra MSA tracks, recycles predictions over multiple passes, mixes aligned template features, updates backbone frames through iterative SE(3) blocks, and refines all-atom geometry from predicted torsion angles. Auxiliary heads predict distograms, orientograms, masked token identities, aligned error, lDDT, experimentally resolved residues, and binder probability.

The OFoldX implementation translates the released `RF2_jan24.pt` checkpoint from [uw-ipd/RoseTTAFold2](https://github.com/uw-ipd/RoseTTAFold2) commit `4b273b95ba05ce7524d225bfe1711b8fa76a6a11` onto canonical OFoldX modules and maps the released 22-class protein MSA vocabulary (twenty amino acids, unknown/gap, and mask) and 21-class template vocabulary onto the 72 canonical token classes. [`RosettaFold2Config`][ofoldx.models.rosettafold2.RosettaFold2Config] defines the architecture, and [`RosettaFold2Model`][ofoldx.models.rosettafold2.RosettaFold2Model] exposes the native forward and sampling interfaces.

The OFoldX implementation accepts protein polymer chains. Non-protein polymer chains are refused during preparation. Non-polymer components other than water are excluded from the residue token axis and lose their coordinates when predictions are decoded. Water is excluded by the layout. [`RosettaFold2Processor`][ofoldx.models.rosettafold2.RosettaFold2Processor] builds a [`RosettaFold2Input`][ofoldx.models.rosettafold2.RosettaFold2Input] using the OFoldX layout table [`ROSETTAFOLD2_LAYOUT`][ofoldx.models.rosettafold2.ROSETTAFOLD2_LAYOUT], the exact per-residue 27-slot table [`ROSETTAFOLD2_RESIDUE_SLOTS`][ofoldx.models.rosettafold2.ROSETTAFOLD2_RESIDUE_SLOTS], slot mapping, gating [`ROSETTAFOLD2_GATING`][ofoldx.models.rosettafold2.ROSETTAFOLD2_GATING], reference-conformer preparation, cycle-stacked MSA cluster-profile/deletion/insertion/terminal/masking features controlled by `num_msa_resampling_cycles`, and canonical template features. Initial coordinates use observed target atoms where available, the shared reference conformer for missing heavy atoms, and zeros for unavailable slots. Supplied template evidence uses canonical `Template` alignments resolved per protein chain; the processor always emits the configured template slot count (default four), with unfilled slots populated as centered noise-amplified blanks. The first template pair mask initializes the first-cycle recycle mask. Template 1D features carry 73 channels (72 canonical token classes plus confidence), template 2D features carry 44 channels from `xyz_to_t2d`, and template torsions carry 30 channels. Optional symmetry-group preparation expands the asymmetric unit with diagonal homomer MSA blocks and supplies `symmetry_ids`, `symmetry_subunit_map`, `symmetry_rotations`, and `symmetry_metadata`; non-C1 symmetry requires a dense batch and is rejected for ragged `NestedTensor` inputs.

Prepared dense batches use batch-leading tensors, while ragged variable-length batches use `danling.tensors.NestedTensor` fields over the batch axis. Equal-extent and variable-extent prepared inputs are combined with the shared `ofoldx.models.training.collate` using [`RosettaFold2Input`][ofoldx.models.rosettafold2.RosettaFold2Input] cycle-aware field metadata. `RosettaFold2Pipeline.fold` predicts one target structure or complex at a time; dense and ragged batches run through `RosettaFold2Model.forward` or `sample` on collated inputs. The model runs one native dense or ragged forward path: dense batches are evaluated on their caller-supplied shapes without padding scans, and ragged batches propagate `NestedTensor` values through every track, template stack, structure update, and prediction head with shared backend operators and without per-target splitting. Ragged outputs preserve their natural token and pair axes as nested fields, while `binder_probability` remains dense `(B, 1)`. All-atom coordinates are rebuilt from predicted backbone frames and torsions before each subsequent recycle; the default configuration runs four total folding passes (one initial pass plus three recycles). Pipeline postprocessing requires dense batch-of-one output shapes matching the prepared token axis exactly (or the explicit symmetry-expanded token count, from which the asymmetric unit is decoded).

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

One released architecture variant is exposed under the `rosettafold2` model family.

### Model Specification

| Extra-MSA Blocks | Main Blocks | Refinement Blocks | MSA Width | Extra-MSA Width | Pair Width | Template Width | State Width | Template Single Channels | Template Pair Channels | Torsion Channels | Folding Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------------- | ----------- | ----------------- | --------- | --------------- | ---------- | -------------- | ----------- | ------------------------ | ---------------------- | ---------------- | -------------- | ------------------ | --------- | -------- |
| 4                | 36          | 4                 | 256       | 64              | 128        | 64             | 64          | 73                       | 44                     | 30               | 4              | 72.990             | 0.659     | 0.326    |

Parameter counts are for the default architecture. Single-forward FLOPs and MACs are measured for a three-residue `ACD` single chain with query-only MSA, no templates, and one recycling pass using `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [RoseTTAFold2 model directory](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rosettafold2)
- **Paper**: [Efficient and accurate prediction of protein structure using RoseTTAFold2](https://www.biorxiv.org/content/10.1101/2023.05.24.542179v1)
- **Developed by**: Minkyung Baek, Ivan Anishchenko, Ian R. Humphreys, Qian Cong, David Baker, and Frank DiMaio
- **Model type**: Three-track RoseTTAFold2 MSA/pair trunk with iterative SE(3) structure refinement
- **Original Repository**: [uw-ipd/RoseTTAFold2](https://github.com/uw-ipd/RoseTTAFold2)
- **Upstream commit**: `4b273b95ba05ce7524d225bfe1711b8fa76a6a11`

The OFoldX implementation is an idiomatic typed PyTorch reimplementation of the upstream RoseTTAFold2 release adapted to OFoldX model, preparation, and result contracts. Preparation uses OFoldX canonical structures, layouts, slot correspondences, MSA pairing, and template features.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

Run protein structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="./rosettafold2")
result = pipeline(protein)
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"])
print(prediction.structure)
```

Pass protein MSA pools by instance, an exact `MsaCollection`, or an A3M/aligned FASTA path with the `msa` keyword argument. Optional canonical `Template` evidence aligned per chain is supplied with the `templates` keyword argument. Supplying an MSA whose query row does not match the target sequence is refused. Prediction is deterministic; optional `seed` or `generator` keywords control preparation randomness (missing-reference conformer embedding, cycle-stacked MSA row sampling/masking, and blank-template noise).

[`RosettaFold2Pipeline`][ofoldx.models.rosettafold2.RosettaFold2Pipeline] returns a [`FoldResult`][ofoldx.results.FoldResult] with one [`FoldPrediction`][ofoldx.results.FoldPrediction]:

- `structure`: decoded coordinates on the prepared target in a new frame. Unpredicted atoms have unavailable coordinates.
- `scores["mean_plddt"]`: mean per-residue pLDDT on the `0--100` scale.
- `metrics["plddt"]`: per-residue pLDDT on the `0--100` scale.
- `pair_metrics["pae"]`: predicted aligned error in angstroms.
- `pair_metrics["distogram"]`: softmax probabilities over the configured distance bins in the final axis (37 by default).

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs:

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.rosettafold2 import RosettaFold2Pipeline, RosettaFold2Processor
from ofoldx.models.rosettafold2.convert import convert_rosettafold2_model

model = convert_rosettafold2_model("RF2_jan24.pt")
processor = RosettaFold2Processor.from_model(model)
pipeline = RosettaFold2Pipeline(model=model, processor=processor)

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
prepared = pipeline.prepare(protein)
with torch.no_grad():
    output = model.sample(prepared.features)
decoded = pipeline.postprocess(prepared, output)
```

#### Checkpoint Conversion

Convert the released `RF2_jan24.pt` checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rosettafold2.convert \
  --checkpoint_path RF2_jan24.pt \
  --output_dir rosettafold2
```

The conversion helpers in `ofoldx.models.rosettafold2.convert` (`convert_rosettafold2_checkpoint`, `convert_rosettafold2_model`, and `translate_rosettafold2_state`) load raw source tensors with `load_reference_state` (unwrapping `model_state_dict`, `final_state_dict`, `state_dict`, `model`, `net`, or `network` containers), strip distributed `module.` and compiled `_orig_mod.` prefixes during translation, map released parameter names onto the canonical OFoldX module tree, regenerate token-dependent embeddings and template blocks onto the canonical 72-class vocabulary with the released `<mask>` class preserved, and require an exact one-to-one match between translated and OFoldX state keys and shapes. Conditional extra/main/template/refiner blocks follow the model configuration; absent configured blocks are excluded from the translated state. Missing, unexpected, duplicate, non-string, non-tensor, or shape-mismatched entries are rejected as `checkpoint_invalid`, and `RosettaFold2ConvertConfig` configures the command line. The prepared features and network predictions are typed as [`RosettaFold2Input`][ofoldx.models.rosettafold2.RosettaFold2Input] and [`RosettaFold2Output`][ofoldx.models.rosettafold2.RosettaFold2Output], with preparation limits controlled by [`RosettaFold2LoaderConfig`][ofoldx.models.rosettafold2.RosettaFold2LoaderConfig], [`RosettaFold2ProcessorConfig`][ofoldx.models.rosettafold2.RosettaFold2ProcessorConfig], and [`RosettaFold2Se3Config`][ofoldx.models.rosettafold2.RosettaFold2Se3Config].

## Training Details

### Training Data

RoseTTAFold2 was trained on all protein structures in the PDB published before 30 April 2020, including crystallographic and cryo-EM structures solved to 4.5 Å resolution or better and all NMR structures. Structures were split into chains and clustered at an HHblits E-value cutoff of 1e-3, yielding approximately 280,000 structures in 20,000 clusters. A distillation set was created by folding 12M UniRef50 sequences with AlphaFold2 and selecting high-confidence (>0.8 pLDDT), long (>200-residue) predictions, yielding 3.6M sequence/structure pairs in 1.0M clusters; chains sharing more than 30% sequence identity with PDB training chains were excluded. Multimer training examples were derived from biological assemblies by pairing contacting chains for homomeric and heteromeric training. MSA generation used HHblits against UniRef30 and BFD, and templates used HHsearch with up to 500 templates at >5% probability.

### Training Procedure

RoseTTAFold2 was trained with weighted losses for the distogram (1.0), masked amino-acid recovery (3.0), structure (10.0, split equally between average backbone FAPE over all 44 structure updates and final all-atom FAPE), predicted aligned error (1.0), pLDDT (1.0), binding probability (1.0), bond geometry (0.02), and Lennard-Jones clash (0.02), sampling a 50%/25%/25% mixture of distillation data, PDB monomers/homooligomers, and PDB heterooligomers. Recycling used 0–3 random passes before the final backpropagated pass; MSAs were masked in 15% of sequences (70% mask token, 30% random amino acid), and large examples were cropped (continuous crops for monomers, structure-aware interface crops for heterooligomers). Training used Adam in two phases: an initial phase with bond and Lennard-Jones weights set to 0, crop size 256, learning rate 1e-3, and about 100,000 steps at batch size 64, followed by a second phase with bond and Lennard-Jones weights 0.02, crop size 384, learning rate 5e-4, and 50,000 additional steps.

## Citation

```bibtex
@article{baek2023rosettafold2,
  author = {Baek, Minkyung and Anishchenko, Ivan and Humphreys, Ian R. and Cong, Qian and Baker, David and DiMaio, Frank},
  title = {Efficient and accurate prediction of protein structure using RoseTTAFold2},
  journal = {bioRxiv},
  year = {2023},
  doi = {10.1101/2023.05.24.542179},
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the RoseTTAFold2 authors for questions about the upstream model and paper.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rosettafold2.ROSETTAFOLD2_GATING]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.ROSETTAFOLD2_GATING
[ofoldx.models.rosettafold2.ROSETTAFOLD2_LAYOUT]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.ROSETTAFOLD2_LAYOUT
[ofoldx.models.rosettafold2.ROSETTAFOLD2_RESIDUE_SLOTS]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.ROSETTAFOLD2_RESIDUE_SLOTS
[ofoldx.models.rosettafold2.RosettaFold2Config]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2Config
[ofoldx.models.rosettafold2.RosettaFold2Input]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2Input
[ofoldx.models.rosettafold2.RosettaFold2LoaderConfig]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2LoaderConfig
[ofoldx.models.rosettafold2.RosettaFold2Model]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2Model
[ofoldx.models.rosettafold2.RosettaFold2Output]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2Output
[ofoldx.models.rosettafold2.RosettaFold2Pipeline]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2Pipeline
[ofoldx.models.rosettafold2.RosettaFold2Processor]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2Processor
[ofoldx.models.rosettafold2.RosettaFold2ProcessorConfig]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2ProcessorConfig
[ofoldx.models.rosettafold2.RosettaFold2Se3Config]: https://ofoldx.valtech.ai/models/rosettafold2/#ofoldx.models.rosettafold2.RosettaFold2Se3Config
[ofoldx.results.FoldPrediction]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldPrediction
[ofoldx.results.FoldResult]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldResult
