---
tags:
  - Biology
  - Protein
  - RNA
  - DNA
  - Structure Prediction
  - Protein-Nucleic Acid Complex
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RoseTTAFold2NA

Pre-trained model for three-dimensional structure prediction of protein-RNA-DNA complexes.

## Disclaimer

This is an UNOFFICIAL implementation of [Accurate prediction of protein-nucleic acid complexes using RoseTTAFoldNA](https://www.nature.com/articles/s41592-023-02086-5) by Minkyung Baek.

The OFFICIAL repository of RoseTTAFold2NA is at [uw-ipd/RoseTTAFold2NA](https://github.com/uw-ipd/RoseTTAFold2NA).

**The team releasing RoseTTAFold2NA did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RoseTTAFold2NA predicts all-atom structures of protein, RNA, and DNA complexes from sequence and optional paired sequence alignments. It embeds clustered latent and extra MSA tracks, recycles predictions over multiple passes, mixes aligned template features, updates backbone frames through iterative SE(3) transformer blocks, and refines all-atom geometry with differentiable bond and Lennard-Jones gradient features. Auxiliary heads predict distograms, orientograms, masked token identities, predicted aligned error, per-token lDDT, and binder probability.

The OFoldX implementation accepts polymer residues from protein, RNA, and DNA chains in one complex through the canonical OFoldX structure, layout, and slot-map APIs. Non-polymer components and non-standard per-atom components are excluded from the model residue token axis and lose their coordinates when predictions are decoded. Water is excluded by the layout.

Dense tensors run directly on their supplied shapes. Ragged batches use batch-first `danling.tensors.NestedTensor` fields for ragged token, MSA, template, and pair axes through `ofoldx.models.training.collate`; the single-target pipeline uses one prepared input. Nested predictions keep nested ragged fields while per-target scalar fields remain dense `(B, ...)`.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

One released architecture variant is exposed under the `rosettafoldna` model family.

### Model Specification

| Extra Blocks | Main Blocks | Refinement Blocks | Latent MSA Width | Extra MSA Width | Pair Width | State Width | Template Slots | Template 1D Channels | Template 2D Channels | Atom Slots | Torsion DOFs | Distance Bins | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | ----------- | ----------------- | ---------------- | --------------- | ---------- | ----------- | -------------- | -------------------- | -------------------- | ---------- | ------------ | ------------- | ------------------ | --------- | -------- |
| 4            | 32          | 4                 | 256              | 64              | 128        | 64          | 4              | 73                   | 44                   | 36         | 20           | 37            | 67.993             | 0.632     | 0.314    |

FLOPs and MACs are single-forward estimates for a three-residue tripeptide with one recycle, measured with `count_parameters`, `calculate_flops`, and `calculate_macs`. Template 1D features contain 72 token classes plus one confidence channel (73 total). The confidence channel is the canonical residue-backbone availability mask (the canonical `Template` protocol carries coordinates and alignments, not upstream alignment scores). Without template evidence preparation emits one canonical blank template slot, matching upstream's no-template `maxtmpl=1` path; `max_templates` bounds supplied evidence slots per chain. Protein template evidence is accepted through `templates` on processor/pipeline preparation using the canonical `Template` API, `resolve_template`, and `template_alignment_frames`; without templates one blank slot is emitted.

### Links

- **Code**: [RoseTTAFold2NA model directory](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rosettafoldna)
- **Paper**: [Accurate prediction of protein-nucleic acid complexes using RoseTTAFoldNA](https://www.nature.com/articles/s41592-023-02086-5)
- **Developed by**: Minkyung Baek, Ryan McHugh, Ivan Anishchenko, Hanlun Jiang, David Baker, and Frank DiMaio
- **Model type**: Three-track RoseTTAFold2NA with iterative SE(3) backbone updates and all-atom refinement
- **Original Repository**: [uw-ipd/RoseTTAFold2NA](https://github.com/uw-ipd/RoseTTAFold2NA)

The OFoldX implementation is an idiomatic typed PyTorch reimplementation of the released RoseTTAFold2NA model adapted to OFoldX model, preparation, and fold-result contracts. Checkpoint conversion translates released module names and token-dependent tensors onto the canonical OFoldX model tree and token axis while preserving released feature layouts, including the template confidence channel, and upstream single-target decode conventions.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Complex Structure Prediction

Run protein-RNA-DNA complex structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
rna = polymer_sequence("ACGUACGU", MonomerType.RNA)
pipeline = ofoldx.pipeline("fold", model="./rosettafoldna")
result = pipeline([protein, rna])
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"])
print(prediction.structure)
```

Pass MSA pools by instance, an exact `MsaCollection`, or an A3M/aligned FASTA path with the `msa` keyword argument. Each pool's query row must match the target polymer sequence. Supplying no MSA folds the query sequence alone as a single latent and extra MSA row. The network is deterministic; optional `templates` keyword supplies aligned protein template evidence, and optional `seed` or `generator` arguments to `fold` (mutually exclusive) control preparation randomization (MSA row sampling, template realignment noise, and blank-template coordinate noise). When no generator is supplied, the configured processor seed initializes a deterministic local preparation stream.

[`RosettaFoldNAPipeline`][ofoldx.models.rosettafoldna.RosettaFoldNAPipeline] returns a [`FoldResult`][ofoldx.results.FoldResult] with one [`FoldPrediction`][ofoldx.results.FoldPrediction]:

- `structure`: decoded all-atom coordinates on the prepared target in a new frame. Unpredicted atoms have unavailable coordinates.
- `scores["mean_plddt"]`: mean per-token predicted lDDT on the `0--100` scale.
- `scores["binder_probability"]`: predicted binder probability in `[0, 1]`.
- `metrics["plddt"]`: per-token predicted lDDT on the `0--100` scale.
- `pair_metrics["pae"]`: predicted aligned error in angstroms over the residue token axis.
- `pair_metrics["distogram"]`: softmax distance-bin probabilities over the final axis.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs:

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.rosettafoldna import RosettaFoldNAModel, RosettaFoldNAPipeline, RosettaFoldNAProcessor
from ofoldx.models.rosettafoldna.convert import convert_rosettafoldna_model

model = convert_rosettafoldna_model("RF2NA_apr23.pt")
processor = RosettaFoldNAProcessor.from_model(model)
pipeline = RosettaFoldNAPipeline(model=model, processor=processor)

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
prepared = pipeline.prepare(protein)
with torch.no_grad():
    output = model.sample(prepared.features)
decoded = pipeline.postprocess(prepared, output)
```

[`RosettaFoldNAProcessor`][ofoldx.models.rosettafoldna.RosettaFoldNAProcessor] builds a [`RosettaFoldNAInput`][ofoldx.models.rosettafoldna.RosettaFoldNAInput] using the OFoldX layout table [`ROSETTAFOLD_NA_LAYOUT`][ofoldx.models.rosettafoldna.ROSETTAFOLD_NA_LAYOUT], slot mapping, gating, reference-conformer preparation, and MSA row spreading. The resulting features include ten-cycle 148-channel clustered MSA features, 75-channel extra MSA features, cycle-stacked canonical token indices, canonical residue indices, same-chain indicators, `initial_coordinates` and `initial_torsions` initialized from template slot zero and zeros, and template feature slots with 73-channel 1D features (72 token classes plus backbone-availability confidence); supplied canonical `Template` evidence is realigned with atom masks, centering, placement-frame pair masks, 2D geometry, and torsion features, while omitted templates use one canonical blank slot. MSA preparation applies canonical token aliases, chain eligibility masking, query-row forcing, all-gap non-protein query fill, per-cycle MSA row sampling, per-chain terminal flags, cleared ineligible deletion counts, and the 10-cycle stack. Its `prepare_input` method accepts an optional NumPy or PyTorch generator for reproducible preparation randomness (MSA sampling/masking, template realignment, and blank-template noise). The loader `msa_mask` defaults to `0.0` for deterministic prediction; set it to `0.15` to reproduce upstream training masking. The processor has no custom collate method; use `ofoldx.models.training.collate` directly. `RosettaFoldNAPipeline.forward`, `postprocess`, and `fold` operate on one prepared target.

#### Checkpoint Conversion

Convert the released `RF2NA_apr23.pt` checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rosettafoldna.convert \
  --checkpoint_path RF2NA_apr23.pt \
  --output_dir rosettafoldna
```

The conversion helpers in `ofoldx.models.rosettafoldna.convert` (`convert_rosettafoldna_checkpoint`, `convert_rosettafoldna_model`, `translate_rosettafoldna_state`, `load_reference_state`, and `convert_rosettafoldna_state_dict_key`) load released aggregate checkpoints with a restricted allowlisted unpickler (supporting the released top-level NumPy training-history arrays while rejecting unsafe globals), preserve exact source tensor dtypes and values without widening or casting, unwrap `model_state_dict`, `final_state_dict`, `state_dict`, `model`, `net`, or `network` containers, strip distributed/wrapper prefixes including `module.`, `_orig_mod.`, `network.`, and `net.`, translate released module names onto the canonical OFoldX model tree, regenerate token-dependent tensors onto the 72 canonical token classes, preserve template confidence channels separately from the 31 token classes (mapping template 1D and 2D/torsion feature widths to the canonical 73-channel contract), and validate released geometry-table buffers semantically against the model's known non-persistent converter buffers (released 32-row source vocabulary or canonical 72-row vocabulary with matching trailing dimensions and floating/non-floating dtype kind, preserving floating checkpoint dtypes without widening or rejection) before ignoring them. `load_reference_state` returns the unwrapped source-keyed tensors before module-tree and vocabulary translation. Every translated model key must be present with a matching shape and every remaining source tensor must be consumed; missing, unexpected, duplicate, non-string, non-tensor, or shape-mismatched entries are rejected as `checkpoint_invalid`. `RosettaFoldNAConvertConfig` configures the command line.

## Training Details

### Training Data

RoseTTAFoldNA reused the RoseTTAFold2 protein and protein-complex training data and added nucleic-acid data from PDB structures solved by NMR, crystallography, or cryo-EM at better than 4.5 Å resolution and published on or before 30 April 2020. The nucleic-acid set comprised all RNA single chains and RNA duplexes (at least 10 hydrogen bonds) and all interacting protein–nucleic-acid pairs (more than 16 contacts within 7 Å between protein Cα atoms and nucleic-acid atoms), including DNA or RNA duplexes with at least 10 hydrogen bonds; non-standard bases and amino acids were converted to backbone-only unknown residues. This yielded 7,396 RNA chains and 23,583 complexes, clustered at an HHblits E-value of 1e-3 for proteins and 80% sequence identity for RNA, giving 1,632 non-redundant RNA clusters and 1,556 protein–NA clusters, with 116 RNA and 199 protein–NA clusters held out for validation. Protein MSAs used HHblits against UniRef30 and BFD, and RNA MSAs used rMSA-derived BLASTN/NHMMER searches against RNAcentral, Rfam, and nt. For 580 protein–DNA complexes, 0–6 random terminal nucleotides were added outside the loss calculation, and negative examples were generated by mutating base-specific contact bases while preserving Watson–Crick pairing.

### Training Procedure

The OFoldX `rosettafoldna` package exposes the canonical training contract (`RosettaFoldNAStructureTarget`, `prepare_target`, `training.py`, and `MODELS.register(..., training=TRAINING)`) in addition to single-target inference. The released network was trained on 64 GPUs with a weighted loss combining masked amino-acid recovery (3.0; nucleotide sequences were not masked), six-dimensional distogram/orientation (1.0), structure loss (10.0, the average backbone FAPE over all 40 structure layers plus final all-atom FAPE), torsion prediction (10.0), and pLDDT (0.1), using Adam with L2 regularization (0.01). The five training pools—protein monomers, AlphaFold2-distilled proteins, protein complexes, protein–NA complexes, and RNA—were sampled with equal probability initially, later shifting to 25% protein–NA and 15% RNA; complex pools used equal positive and negative examples. Examples were cropped to 256 residues or nucleotides using a graph-based procedure that preserved sequence, base-pair, and protein–NA contact connectivity; training used batch size 64 and learning rate 1e-3 decayed every 5,000 steps for about 100,000 optimization steps. A subsequent fine-tuning stage increased the crop to 384, effective batch size to 128, and learning rate to 5e-4, added Lennard-Jones (0.02), hydrogen-bond (0.05), geometry (0.1), and pair-error (0.1) terms, and ran for 30,000 additional steps.

## Citation

```bibtex
@article{baek2024rosettafoldna,
  author = {Baek, Minkyung and McHugh, Ryan and Anishchenko, Ivan and Jiang, Hanlun and Baker, David and DiMaio, Frank},
  title = {Accurate prediction of protein--nucleic acid complexes using RoseTTAFoldNA},
  journal = {Nature Methods},
  year = {2024},
  doi = {10.1038/s41592-023-02086-5},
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the RoseTTAFold2NA authors for questions about the upstream model and paper.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream RoseTTAFold2NA release is distributed under the MIT License through [uw-ipd/RoseTTAFold2NA](https://github.com/uw-ipd/RoseTTAFold2NA) at commit `f761af286729ea08a6ddab149023c1b73458fbe2`. The OFoldX implementation is an original reimplementation in the OFoldX model interface rather than a copy of the upstream source.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rosettafoldna.ROSETTAFOLD_NA_LAYOUT]: https://ofoldx.valtech.ai/models/rosettafoldna/#ofoldx.models.rosettafoldna.ROSETTAFOLD_NA_LAYOUT
[ofoldx.models.rosettafoldna.RosettaFoldNAInput]: https://ofoldx.valtech.ai/models/rosettafoldna/#ofoldx.models.rosettafoldna.RosettaFoldNAInput
[ofoldx.models.rosettafoldna.RosettaFoldNAPipeline]: https://ofoldx.valtech.ai/models/rosettafoldna/#ofoldx.models.rosettafoldna.RosettaFoldNAPipeline
[ofoldx.models.rosettafoldna.RosettaFoldNAProcessor]: https://ofoldx.valtech.ai/models/rosettafoldna/#ofoldx.models.rosettafoldna.RosettaFoldNAProcessor
[ofoldx.results.FoldPrediction]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldPrediction
[ofoldx.results.FoldResult]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldResult
