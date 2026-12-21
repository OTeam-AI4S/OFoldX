---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# ImmuneBuilder

Pre-trained model family for all-atom structure prediction of antibodies, nanobodies, and T-cell receptors,
including ABodyBuilder2, NanoBodyBuilder2, TCRBuilder2, and TCRBuilder2+.

## Disclaimer

This is an UNOFFICIAL implementation of [ImmuneBuilder: Deep-Learning models for predicting the structures of immune proteins](https://doi.org/10.1038/s42003-023-04927-7) by Brennan Abanades and [T-cell receptor structures and predictive models reveal comparable alpha and beta chain structural diversity despite differing genetic complexity](https://doi.org/10.1038/s42003-025-07708-6) by Nele P. Quast.

The OFFICIAL repository of ImmuneBuilder is at [oxpig/ImmuneBuilder](https://github.com/oxpig/ImmuneBuilder).

**The team releasing ImmuneBuilder did not write this model card for this model so this model card has been written by
the OFoldX team.**

## Model Details

ImmuneBuilder predicts all-atom immune-receptor structures from amino-acid sequences without templates or multiple
sequence alignments. Each variant is an ensemble of four independently trained invariant-point-attention structure
modules. Every ensemble member predicts 14 atom slots per residue from a 74-channel canonical token sequence
encoding (the 72 canonical `TOKENS` classes and two chain-region channels). All 14-slot atom coordinates follow the
shared OFoldX atom14 order `N, CA, C, O, CB, ...` from `ofoldx.data.residue_constants`; trace alignment, ranking,
and error estimates use the `CA` slot. Member Cα traces are aligned to the first member, per-residue squared
disagreement is used as an ensemble error estimate, and members are ranked by mean squared per-residue error (the
same order as increasing `ensemble_error`). Missing atom slots are represented as NaN and excluded when producing
the predicted structure.

Optional OpenMM and PDBFixer refinement is controlled by the model configuration under `refinement.enabled`, which
defaults to `False`. When enabled, postprocessing refines each decoded ensemble member structure with the released
restrained minimization and stereochemistry, cis-peptide, clash, and strained-side-chain checks; when the optional
dependencies are unavailable, OFoldX returns the decoded coordinates unchanged without importing them. Preparation,
prediction, and optional refinement are deterministic.

All four variants expose the generic `fold` task through [`ImmuneBuilderPipeline`][ofoldx.models.immunebuilder.ImmuneBuilderPipeline]
and variant-specific pipeline classes, with model and processor classes registered under `immunebuilder` and each
variant architecture ID. Checkpoint parameter and member key translation from the released per-model `StructureModule` state dictionaries to the canonical `members.{i}.*` keys lives exclusively in `ofoldx/models/immunebuilder/convert.py`.

### Variants

- **[oteam/abodybuilder2](https://huggingface.co/oteam/abodybuilder2)**: ABodyBuilder2 antibody structure prediction for
  heavy (`H`) and light (`L`) chains.
- **[oteam/nanobodybuilder2](https://huggingface.co/oteam/nanobodybuilder2)**: NanoBodyBuilder2 nanobody structure
  prediction for a single heavy (`H`) chain.
- **[oteam/tcrbuilder2](https://huggingface.co/oteam/tcrbuilder2)**: TCRBuilder2 T-cell receptor structure prediction
  with the original weights for beta (`B`) and alpha (`A`) chains.
- **[oteam/tcrbuilder2-plus](https://huggingface.co/oteam/tcrbuilder2-plus)**: TCRBuilder2+ T-cell receptor structure
  prediction with updated weights for beta (`B`) and alpha (`A`) chains.

### Model Specification

| Variant          | Registry ID        | Chains | Ensemble Members | Member Embedding Sizes | Input Size | Num Layers | Num Attention Heads | Attention Head Size | Num Query Points | Num Value Points | Relative Position Size | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------------- | ------------------ | ------ | ---------------- | ---------------------- | ---------- | ---------- | ------------------- | ------------------- | ---------------- | ---------------- | ---------------------- | ------------------ | --------- | -------- |
| ABodyBuilder2    | `abodybuilder2`    | H, L   | 4                | 128, 256, 256, 256     | 74         | 8          | 12                  | 16                  | 4                | 8                | 64                     | 87.973624          | 0.315     | 0.157    |
| NanoBodyBuilder2 | `nanobodybuilder2` | H      | 4                | 128, 256, 256, 256     | 74         | 8          | 12                  | 16                  | 4                | 8                | 64                     | 87.973624          | 0.315     | 0.157    |
| TCRBuilder2      | `tcrbuilder2`      | B, A   | 4                | 128, 128, 256, 256     | 74         | 8          | 12                  | 16                  | 4                | 8                | 64                     | 68.814968          | 0.249     | 0.124    |
| TCRBuilder2+     | `tcrbuilder2_plus` | B, A   | 4                | 256, 256, 128, 128     | 74         | 8          | 12                  | 16                  | 4                | 8                | 64                     | 68.814968          | 0.249     | 0.124    |

Parameter counts include all four ensemble members. FLOPs and MACs are single-forward estimates for a three-residue
single-chain input with four ensemble members in evaluation mode, measured with `count_parameters`, `calculate_flops`,
and `calculate_macs` from `multimolecule.utils`.

Each ensemble member is a closed-form rigid-frame structure module with invariant point attention, backbone updates,
side-chain torsion prediction, and 14-slot all-atom reconstruction. The generic `immunebuilder` architecture ID accepts
the variant configuration explicitly. Prediction is deterministic at inference. This package is inference-only and
does not register a training objective.

### Links

- **Code**: [ofoldx.models.immunebuilder](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/immunebuilder)
- **Paper**: [ImmuneBuilder: Deep-Learning models for predicting the structures of immune proteins](https://doi.org/10.1038/s42003-023-04927-7)
- **Paper (TCRBuilder2+)**: [T-cell receptor structures and predictive models reveal comparable alpha and beta chain structural diversity despite differing genetic complexity](https://doi.org/10.1038/s42003-025-07708-6)
- **Developed by**: Brennan Abanades, Wing Ki Wong, Fergus Boyles, Guy Georges, Alexander Bujotzek, Charlotte M. Deane, Nele P. Quast, Bora Guloglu, Vijaykumar Karuppiah, Stephen Harper, and Matthew I. J. Raybould
- **Model type**: Ensemble invariant-point-attention all-atom immune-receptor structure prediction
- **Original Repository**: [oxpig/ImmuneBuilder](https://github.com/oxpig/ImmuneBuilder)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

You can use this model directly with a pipeline for immune-receptor all-atom structure prediction. Antibody FASTA
inputs use `>H` and `>L` records, nanobody inputs use one `>H` record, and TCR inputs use `>B` and `>A` records.

```python
import ofoldx
import ofoldx.models.immunebuilder  # registers the ImmuneBuilder variant architectures and pipelines

pipeline = ofoldx.pipeline("fold", model="oteam/abodybuilder2")
result = pipeline("antibody.fasta")
prediction = result.predictions[0]
print(prediction.structure)
print(prediction.scores["ensemble_error"], prediction.metrics["error_estimate"].values)
```

The pipeline returns a `FoldResult` with one `FoldPrediction` per ensemble member in ranked order. `fold` retains the
shared `seed`/`generator` interface (mutually exclusive) for canonical folding pipelines and the generic Runner;
prediction remains deterministic and draws no reference conformers. Continue to write a returned structure with
canonical I/O:

```python
from ofoldx.io import write_structure

write_structure(prediction.structure, "antibody.pdb", identity="assign")
```

Predictions are ordered by increasing mean squared per-residue Cα-trace disagreement from the ensemble mean; the
`ensemble_error` score is the square root of that mean squared error for the member in angstroms, and `rank` is its
zero-based position in that order. The `error_estimate` metric stores the per-residue 3D root-mean-square Cα-trace
disagreement across ensemble members in angstroms, and `model_error_estimate` stores the member's per-residue
Euclidean Cα-trace disagreement from the ensemble mean in angstroms.

Input preparation selects the protein chains in canonical output-chain order and excludes non-polymer components from
the token axis. Optional postprocessing refinement is configured in the model configuration.

The equivalent repositories for the other variants are `oteam/nanobodybuilder2`, `oteam/tcrbuilder2`, and
`oteam/tcrbuilder2-plus`:

```python
import ofoldx
import ofoldx.models.immunebuilder

nanobody = ofoldx.pipeline("fold", model="oteam/nanobodybuilder2")("nanobody.fasta")
tcr = ofoldx.pipeline("fold", model="oteam/tcrbuilder2-plus")("tcr.fasta")
```

### Downstream Use

#### Processor and Model API

Use [`ImmuneBuilderProcessor`][ofoldx.models.immunebuilder.ImmuneBuilderProcessor] and its variant subclasses to
prepare structures, and [`ImmuneBuilderModel`][ofoldx.models.immunebuilder.ImmuneBuilderModel] to run every ensemble
member:

```python
import torch

from ofoldx.io import read_structure
from ofoldx.models.immunebuilder import (
    ABodyBuilder2Config,
    ABodyBuilder2Model,
    ABodyBuilder2Pipeline,
    ABodyBuilder2Processor,
)

model = ABodyBuilder2Model(ABodyBuilder2Config())
processor = ABodyBuilder2Processor.from_model(model)
pipeline = ABodyBuilder2Pipeline(model=model, processor=processor)
structure, _ = read_structure("antibody.pdb")
prepared = pipeline.prepare(structure)
with torch.no_grad():
    output = model.sample(prepared.features)
decoded = pipeline.postprocess(prepared, output)
```

The raw output contains batch-leading dense ensemble coordinates with shape `(B, M, N, 14, 3)` and per-member node
representations padded to the widest member with shape `(B, M, N, C_max)`. The pipeline's private decoding helper maps
aligned coordinates onto the prepared target; non-polymer components excluded from the token axis keep unavailable
coordinates.

Batching uses `ofoldx.models.training.collate` through `pipeline.forward` / `pipeline.postprocess` with a prepared
sequence, or `pipeline.fold` with a sequence of `Structure` targets. Nested input fields carry `ragged_dims=(0,)` and
`batch_first=True`; nested outputs carry batch-leading ensemble coordinates with per-target elements
`(M, N_i, 14, 3)` and `ragged_dims=(1,)`, plus a nested node-representation field with per-target elements
`(M, N_i, C_max)` and `ragged_dims=(1,)`. Batch `fold` returns ranked ensemble predictions per target; write returned
structures with `ofoldx.io.write_structure`.

#### Checkpoint Conversion

Released checkpoints are converted into OFoldX repositories with
`ofoldx.models.immunebuilder.convert.convert_immunebuilder_checkpoint`, or loaded
directly with `ofoldx.models.immunebuilder.convert.convert_immunebuilder_model`.
Use `ofoldx.models.immunebuilder.convert.load_checkpoint` and
`ofoldx.models.immunebuilder.convert.translate_immunebuilder_state` for strict raw per-model state validation.
Missing files, zero-byte files, and upstream `EMPTY` placeholder checkpoints
are rejected, as are missing, unexpected, or wrongly shaped parameters. Conversion translates the released parameter
names to the canonical model hierarchy and expands the released 23-channel node projection onto the canonical
74-channel token axis while preserving the two chain-region channels. For a checkpoint directory, the optional

## Training Details

### Training Data

The ABodyBuilder2 training set comprised 7,084 antibody structures extracted from SAbDab on 31 July 2021, filtered to structures containing both VH and VL chains, no missing residues other than at chain termini, and resolution 3.5 Å or better; duplicate sequences were retained. Validation used the 49 antibodies of the Rosetta Antibody Benchmark, with matching sequences removed from training. The 34-structure test set consisted of X-ray antibody Fv structures added to SAbDab between 1 August 2021 and 1 June 2022 with resolution better than 2.3 Å, CDR-H3 length at most 22 residues, no missing residues, non-redundant sequences, and no sequence overlap with training or validation. NanoBodyBuilder2 used 1,935 nanobody structures extracted from SAbDab on 10 July 2022 (50 randomly selected for validation). TCRBuilder2 used 704 TCR variable domains extracted from STCRDab on 20 May 2022 (50 for validation); TCRBuilder2+ extended this set with 204 Immunocore TCR structures (201 unique; 6 overlapping), yielding 881 alpha/beta TCR structures (524 unique sequences) for training, and was evaluated on 45 new paired alpha-beta STCRDab structures below 3.5 Å resolution.

### Training Procedure

ABodyBuilder2 uses an antibody-specific variant of the AlphaFold-Multimer structure module: eight update blocks with Invariant Point Attention, backbone frame updates, and side-chain torsion prediction, with each of the four ensemble members trained independently. The main loss is FAPE, clamped at 30 Å between framework and CDR residues and 10 Å otherwise, summed over average backbone FAPE after every backbone update and final all-atom FAPE, plus a structural-violation term (reduced tenfold relative to AlphaFold2) and backbone/side-chain torsion losses. Training used two stages with RAdam, batch size 64, cosine annealing with warm restarts every 50 epochs (learning rates 1e-3 to 1e-4, weight decay 1e-3), and 10% dropout in stage one, followed by a stage adding structural violations, zero dropout, fixed learning rate 1e-4, and gradient clipping to 0.1; training stopped after 100 epochs without validation improvement. NanoBodyBuilder2 and TCRBuilder2 used the same architecture and procedure. For TCRBuilder2+, ten models were trained with partially randomized validation sets (30 constant plus 20 random TCRs), and the four models with lowest combined alpha/beta-chain RMSD were selected; the upstream predictions can be refined with OpenMM and the AMBER14 force field. In OFoldX this refinement is optional, runs during postprocessing when `refinement.enabled=True`, and is disabled by default (`refinement.enabled=False`).

## Citation

```bibtex
@article{abanades2023immunebuilder,
  author = {Abanades, Brennan and Wong, Wing Ki and Boyles, Fergus and Georges, Guy and Bujotzek, Alexander and Deane, Charlotte M.},
  title = {ImmuneBuilder: Deep-Learning models for predicting the structures of immune proteins},
  journal = {Communications Biology},
  volume = {6},
  number = {1},
  pages = {575},
  year = {2023},
  doi = {10.1038/s42003-023-04927-7}
}
```

```bibtex
@article{quast2025tcr,
  author = {Quast, Nele P. and Abanades, Brennan and Guloglu, Bora and Karuppiah, Vijaykumar and Harper, Stephen and Raybould, Matthew I. J. and Deane, Charlotte M.},
  title = {T-cell receptor structures and predictive models reveal comparable alpha and beta chain structural diversity despite differing genetic complexity},
  journal = {Communications Biology},
  volume = {8},
  number = {1},
  pages = {362},
  year = {2025},
  doi = {10.1038/s42003-025-07708-6}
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

Please contact the authors of the [ImmuneBuilder paper](https://doi.org/10.1038/s42003-023-04927-7) and [TCRBuilder2+ paper](https://doi.org/10.1038/s42003-025-07708-6) for questions or
comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the
[GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our
[License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream ImmuneBuilder source is released under the BSD 3-Clause License, Copyright (c) 2022 Brennan Abanades Kenyon. The OFoldX implementation is an original reimplementation in the OFoldX model interface derived from upstream commit `0df4e2ad82a1aa60f37ea9dae335d1198159ef78`; see [oxpig/ImmuneBuilder](https://github.com/oxpig/ImmuneBuilder/blob/main/LICENSE) for the full upstream license text.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.immunebuilder.ImmuneBuilderModel]: https://ofoldx.valtech.ai/models/immunebuilder/#ofoldx.models.immunebuilder.ImmuneBuilderModel
[ofoldx.models.immunebuilder.ImmuneBuilderPipeline]: https://ofoldx.valtech.ai/models/immunebuilder/#ofoldx.models.immunebuilder.ImmuneBuilderPipeline
[ofoldx.models.immunebuilder.ImmuneBuilderProcessor]: https://ofoldx.valtech.ai/models/immunebuilder/#ofoldx.models.immunebuilder.ImmuneBuilderProcessor
