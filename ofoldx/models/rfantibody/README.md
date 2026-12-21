---
tags:
  - Biology
  - Protein
  - Protein Design
  - Structure Prediction
  - Antibody
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RFantibody

Pre-trained model family for structure-based de novo antibody and nanobody design, combining antibody-conditioned
RFdiffusion backbone generation, ProteinMPNN CDR sequence design, and antibody-conditioned RF2 structure prediction.

## Disclaimer

This is an UNOFFICIAL implementation of the [Atomically accurate de novo design of antibodies with RFdiffusion](https://doi.org/10.1038/s41586-025-09721-5) by Nathaniel R. Bennett, Joseph L. Watson, Robert J. Ragotte, Andrew J. Borst, DéJenaé L. See, Connor Weidle, Riti Biswas, and Yutong Yu.

The OFFICIAL repository of RFantibody is at
[RosettaCommons/RFantibody](https://github.com/RosettaCommons/RFantibody).

**The team releasing RFantibody did not write this model card for this model so this model card has been written by the
OFoldX team.**

## Model Details

RFantibody couples three models:

1. **Antibody RFdiffusion** generates HLT antibody or nanobody docks against a target from a framework scaffold,
   target structure, CDR loop length directives, and optional target hotspots.
2. **ProteinMPNN** designs the CDR loop sequences on the generated backbone while keeping framework and target
   residues fixed.
3. **Antibody RF2** predicts the antibody-target complex structure and reports per-residue pLDDT, pairwise PAE,
   interface PAE, and binder probability for in-silico filtering.

All three components are exposed through [`RfAntibodyModel`][ofoldx.models.rfantibody.RfAntibodyModel] and
[`RfAntibodyProcessor`][ofoldx.models.rfantibody.RfAntibodyProcessor]. Chain conventions follow upstream RFantibody:
heavy (`H`), light (`L`), and target (`T`) chains with Chothia CDR annotation lines in HLT order.

### Variants

One released architecture variant is exposed under the `rfantibody` model family.

### Model Specification

The default configuration reproduces the released RFantibody component sizes:

| Component            | Architecture                                                                                |
| -------------------- | ------------------------------------------------------------------------------------------- |
| Antibody RFdiffusion | RoseTTAFold denoiser with 4 extra, 32 main, and 4 refinement blocks; 50 diffusion timesteps |
| Antibody RF2         | 4 extra, 36 main, and 4 refinement blocks; 10 recycles; pair-attention binder head          |
| ProteinMPNN          | 128 hidden channels, 3 encoder and 3 decoder blocks, 48 neighbors, noise 0.2                |
| Total parameters (M) | 134.464697                                                                                  |
| FLOPs (G)            | 0.232                                                                                       |
| MACs (G)             | 0.115                                                                                       |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [RFantibody model directory](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfantibody)
- **Paper**: [Atomically accurate de novo design of antibodies with RFdiffusion](https://doi.org/10.1038/s41586-025-09721-5)
- **Developed by**: Nathaniel R. Bennett, Joseph L. Watson, Robert J. Ragotte, Andrew J. Borst, DéJenaé L. See, Connor Weidle, Riti Biswas, Yutong Yu, Ellen L. Shrock, Russell Ault, Philip J. Y. Leung, Buwei Huang, Inna Goreshnik, John Tam, Kenneth D. Carr, Benedikt Singer, Cameron Criswell, Basile I. M. Wicky, Dionne Vafeados, Mariana Garcia Sanchez, Ho Min Kim, Susana Vázquez Torres, Sidney Chan, Shirley M. Sun, Timothy T. Spear, Yi Sun, Keelan O'Reilly, John M. Maris, Nikolaos G. Sgourakis, Roman A. Melnyk, Chang C. Liu, and David Baker
- **Model type**: Antibody-conditioned RFdiffusion backbone generation, ProteinMPNN CDR sequence design, and RF2 structure prediction
- **Original Repository**: [RosettaCommons/RFantibody](https://github.com/RosettaCommons/RFantibody)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Antibody Design Workflow

Load the antibody pipeline and run the complete generate-design-refold workflow on an HLT
antibody-target complex. Inputs follow the upstream convention: heavy chain `H`, light chain `L`,
target chain `T`, and Chothia CDR numbering (for example via a remarked PDB or an RF2 pose).
Loop directives use `LOOP:length_spec` entries; an empty specification keeps the input loop
length and `H3:5|8-10` samples a new length.

```python
import ofoldx

pipeline = ofoldx.pipeline("design", model="oteam/rfantibody")
result = pipeline.design_antibody(
    "complex_remark.pdb",
    design_loops="H1:,H2:,H3:5|8-10,L1:,L2:,L3:",
    hotspots=[("T", 42), ("T", 43)],
    num_candidates=4,
    num_sequences=4,
    num_recycles=10,
    seed=1016,
)
candidate = result.best
print(candidate.metrics["mean_plddt"], candidate.metrics["mean_pae"])
print(candidate.structure)
```

For a structure that already carries CDR masks in memory, pass `cdr_masks` mapping loop names
to boolean masks over its protein components. The pipeline preserves the generic RFdiffusion
`prepare` / `forward` / `postprocess` / `design` interface in addition to the antibody methods:

- `pipeline.prepare_antibody_complex(structure, design_loops=..., hotspots=..., cdr_masks=...)`
  returns the canonical RFdiffusion input and its structure correspondence.
- `pipeline.design_antibody(...)` samples backbones with antibody-conditioned RFdiffusion,
  designs CDR sequences with ProteinMPNN, and optionally refolds and scores candidates with RF2.
- `pipeline.predict_antibody_complex(structure, pose=..., num_recycles=10)` returns an
  [`RfAntibodyComplexPrediction`][ofoldx.models.rfantibody.RfAntibodyComplexPrediction] with the
  predicted structure, pose, raw RF2 output, and pLDDT/PAE/binder-probability scores.
- `pipeline.design_antibody_sequences(structure, design_loops=..., fixed_residues=...)` designs
  CDR sequences while keeping framework and target residues fixed, returning
  [`RfAntibodySequenceCandidate`][ofoldx.models.rfantibody.RfAntibodySequenceCandidate] entries.

#### Backbone Design

Antibody RFdiffusion can also be used through the generic RFdiffusion placement API:

```python
import ofoldx
from ofoldx.models.conditions import GeneratedSegment
from ofoldx.models.rfantibody import RfAntibodyPlacements

placement = RfAntibodyPlacements({"binder": {"binder": GeneratedSegment("protein", 100, 100)}})
pipeline = ofoldx.pipeline("design", model="oteam/rfantibody")
result = pipeline(None, placement=placement, seed=1016)
```

### Downstream Use

#### Processor and Model API

[`RfAntibodyProcessor`][ofoldx.models.rfantibody.RfAntibodyProcessor] prepares canonical
72-token RFdiffusion and RF2 inputs together with ProteinMPNN inputs for a complex:

```python
import ofoldx
from ofoldx.models.rfantibody import RfAntibodyProcessor

pipeline = ofoldx.pipeline("design", model="oteam/rfantibody")
model = pipeline.model
processor = RfAntibodyProcessor.from_model(model)

prepared = processor.prepare_antibody_input(
    "complex_remark.pdb",
    design_loops="H3:",
    hotspots=[("T", 42)],
)
sample = model.sample(
    prepared.features,
    num_sampling_steps=50,
    return_trajectory=True,
)
```

#### Structure Prediction and Scoring

Use [`RfAntibodyModel.predict_rf2`][ofoldx.models.rfantibody.RfAntibodyModel.predict_rf2] with
[`RfAntibodyRf2Input`][ofoldx.models.rfantibody.RfAntibodyRf2Input] prepared by
`processor.prepare_rf2(...)`. The returned
[`RfAntibodyRf2Output`][ofoldx.models.rfantibody.RfAntibodyRf2Output] includes predicted
coordinates, pLDDT, PAE, interface PAE, binder probability, and canonical 72-class sequence logits.

```python
rf2_prepared = processor.prepare_rf2("complex_remark.pdb", hotspots=[("T", 42)])
rf2_output = model.predict_rf2(rf2_prepared.features, num_recycles=10)
```

#### Sequence Design

[`RfAntibodyModel.predict_mpnn`][ofoldx.models.rfantibody.RfAntibodyModel.predict_mpnn],
[`score_sequences`][ofoldx.models.rfantibody.RfAntibodyModel.score_sequences],
[`sample_sequences`][ofoldx.models.rfantibody.RfAntibodyModel.sample_sequences], and
[`design_sequences`][ofoldx.models.rfantibody.RfAntibodyModel.design_sequences] delegate to the
embedded ProteinMPNN model using the same typed input and output contracts as the standalone
ProteinMPNN family. Prepare inputs with `processor.prepare_mpnn(...)`; pass an explicit
`ofoldx.models.design.PositionSelection` when CDR masks are not encoded in Chothia remarks.

```python
from ofoldx.models.design import PositionSelection

mpnn_prepared = processor.prepare_mpnn(
    "complex_remark.pdb",
    design_loops=["H3"],
    fixed_residues={"H": [1, 2, 3]},
)
design = model.design_sequences(mpnn_prepared.features, num_candidates=4)
```

#### Checkpoint Conversion

Released checkpoints are converted into OFoldX repositories with `ofoldx.models.rfantibody.convert`, including
`convert_rfantibody_checkpoint`, passing the RFdiffusion checkpoint plus the optional RF2 and ProteinMPNN
checkpoints and IGSO(3) schedule. Checkpoint key and vocabulary translation lives in
`ofoldx/models/rfantibody/convert.py`; released RFdiffusion and RF2 token axes are expanded onto the canonical
72-class `ofoldx.data.tokenization.TOKENS` vocabulary.

## Training Details

RFantibody combines three independently trained models: an antibody-conditioned RFdiffusion backbone generator, a fine-tuned RoseTTAFold2 (RF2) structure predictor, and the pretrained ProteinMPNN inverse-folding model.

### Training Data

Antibody RFdiffusion and RF2 were fine-tuned on three structure sets: SAbDab antibody structures deposited before 13 January 2023 with resolution 5 Å or better (6,205 structures; CDR sequences clustered at 70% identity into 2,235 training and 245 test clusters; 4,936 structures with antigen); TCR–pMHC complexes from VDJdb modeled with TCRdock, combining 129 crystal structures and 2,574 AlphaFold2 predictions across 39 MHC subtypes (35 training and 4 test clusters, with only crystal structures in the test set); and PDB heterodimeric loop-mediated interfaces deposited before 2 August 2021 with resolution below 5 Å, more than 70% of interface residues in loops, more than 10 loop residues, more than 40% non-loop secondary structure, and binder chains of at most 250 residues (2,010 training and 254 test clusters covering 18,767 complexes).
RFdiffusion sampled these data as 50% SAbDab, 10% TCR, and 40% PDB interfaces; RF2 stage 1 used 45% SAbDab, 10% TCR, and 45% PDB interfaces, and stage 2 added 35% in-house de novo miniprotein binder/yeast-display examples.
ProteinMPNN uses the released pretrained inverse-folding model trained on PDB protein backbones with coordinate noise.

### Training Procedure

Antibody RFdiffusion was fine-tuned from the sequence-self-conditioning variant of vanilla RFdiffusion (the complex-trained starting model used sequence self-conditioning in 50% of examples and a masked-sequence cross-entropy loss weighted toward timesteps below 50, training for 5 epochs of 25,600 examples).
It conditions on the non-CDR framework structure through the template pair track, the fixed target structure, and 0–100% epitope hotspot residues; the antibody/TCR/loop region is noised while framework and target are held fixed.
It uses `LFrame`, `L2D`, and a masked-sequence cross-entropy loss (`LMLM`, weight 1.0 each), crop size 768, pseudo-batch size 16, 70 epochs of 512 examples, and a learning rate warmed up to `5e-4` over 100 steps (about 3 days on two 80 GB A100 GPUs).

Antibody RF2 was fine-tuned from published RF2 weights in two stages with an updated pBind head, target structure supplied without side chains, 0–100% epitope hotspots, and 50% positive and 50% stochastically generated negative examples (mismatched binder/target chains, swapped CDR loops, and de novo miniprotein binders).
Losses are distogram (`1.0`), FAPE (`10.0`, split 50:50 between backbone and all-atom), pLDDT (`1.0`), bond geometry (`0.02`), van der Waals (`0.02`), masked language modeling (`3.0`), PAE (`0.01`), and pBind (`1.0`).
Stage 1 trained on 45% SAbDab, 10% TCR, and 45% PDB interfaces with pseudo-batch size 64, learning rate `0.001` decayed by 0.95 every 10,000 steps, and 400 epochs of 512 examples (about 7 days on eight NVIDIA L40S GPUs); stage 2 trained on 45% SAbDab, 10% TCR, 10% PDB interfaces, and 35% de novo miniprotein binders with pseudo-batch size 32 and 207 epochs of 512 examples (about 3 days on four NVIDIA L40S GPUs).
ProteinMPNN designs CDR sequences on the generated backbone using its default settings while keeping framework and target residues fixed.

## Citation

```bibtex
@article{bennett2025atomically,
  author = {Bennett, Nathaniel R. and Watson, Joseph L. and Ragotte, Robert J. and others},
  title = {Atomically accurate de novo design of antibodies with RFdiffusion},
  journal = {Nature},
  volume = {649},
  number = {8095},
  pages = {183--193},
  year = {2025},
  doi = {10.1038/s41586-025-09721-5}
}
```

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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for any questions or comments on the
model card.

Please contact the authors of the [RFantibody paper](https://doi.org/10.1101/2024.03.14.585103v1) for questions or
comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the
[GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our
[License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream RFantibody source and model weights are released under the MIT License, Copyright (c) 2025 Nathaniel Bennett and Joseph Watson. The OFoldX implementation is an original reimplementation in the OFoldX model interface derived from upstream commit `efe4b9040f051edc229e9318ead586ff76236c9b`. The upstream RFantibody architecture builds on RFdiffusion, RoseTTAFold2, and ProteinMPNN; see their publications and licenses in addition to the RFantibody license.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfantibody.RfAntibodyComplexPrediction]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyComplexPrediction
[ofoldx.models.rfantibody.RfAntibodyModel]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyModel
[ofoldx.models.rfantibody.RfAntibodyModel.design_sequences]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyModel.design_sequences
[ofoldx.models.rfantibody.RfAntibodyModel.predict_mpnn]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyModel.predict_mpnn
[ofoldx.models.rfantibody.RfAntibodyModel.predict_rf2]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyModel.predict_rf2
[ofoldx.models.rfantibody.RfAntibodyModel.sample_sequences]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyModel.sample_sequences
[ofoldx.models.rfantibody.RfAntibodyModel.score_sequences]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyModel.score_sequences
[ofoldx.models.rfantibody.RfAntibodyProcessor]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyProcessor
[ofoldx.models.rfantibody.RfAntibodyRf2Input]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyRf2Input
[ofoldx.models.rfantibody.RfAntibodyRf2Output]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyRf2Output
[ofoldx.models.rfantibody.RfAntibodySequenceCandidate]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodySequenceCandidate
