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

This is an UNOFFICIAL implementation of RFdiffusion2, as described in [Atom-level enzyme active site scaffolding using RFdiffusion2](https://doi.org/10.1038/s41592-025-02975-x) by Woody Ahern, Jason Yim, and Doug Tischer.

The OFFICIAL repository of RFdiffusion2 is at [RosettaCommons/RFdiffusion2](https://github.com/RosettaCommons/RFdiffusion2).

**The team releasing RFdiffusion2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RFdiffusion2 combines a three-track all-atom trunk (latent MSA, extra MSA, and pair representations) with a per-token SE(3) structure and torsion track and a flow-matching objective over residue rigid frames.
The released inference variants support motif, secondary-structure, and ligand conditioning for all-atom biomolecular design.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rfdiffusion2-140](https://huggingface.co/oteam/rfdiffusion2-140)**: All-atom variant supporting proteins, nucleic acids, and small molecules (`RFD_140.pt`).
- **[oteam/rfdiffusion2-173](https://huggingface.co/oteam/rfdiffusion2-173)**: Protein-focused variant (`RFD_173.pt`).

### Model Specification

| Extra Blocks | Main Blocks | Refinement Blocks | MSA Width | Extra-MSA Width | Pair Width | Template Width | Atom Slots | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | ----------- | ----------------- | --------- | --------------- | ---------- | -------------- | ---------- | ------------------ | --------- | -------- |
| 4            | 32          | 4                 | 256       | 64              | 192        | 64             | 36         | 82.897             | 1.144     | 0.567    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rfdiffusion2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfdiffusion2)
- **Paper**: [Atom-level enzyme active site scaffolding using RFdiffusion2](https://doi.org/10.1038/s41592-025-02975-x)
- **Developed by**: Woody Ahern, Jason Yim, Doug Tischer, Saman Salike, Seth M. Woodbury, Donghyo Kim, Indrek Kalvet, Yakov Kipnis, Brian Coventry, Han Raut Altae-Tran, Magnus S. Bauer, Regina Barzilay, Tommi S. Jaakkola, Rohith Krishna, and David Baker
- **Model type**: Three-track all-atom trunk with flow-matching rigid-frame diffusion
- **Original Repository**: [RosettaCommons/RFdiffusion2](https://github.com/RosettaCommons/RFdiffusion2)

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
pipeline = ofoldx.pipeline("design", model="oteam/rfdiffusion2-140")
result = pipeline(protein, num_candidates=2, seed=1016)
design = result.best
print(design.scores["mean_plddt"], design.structure)
```

Use `motif_mask` to fix selected tokens, `inpaint_sequence` to hide residue identities while retaining structure, and `inpaint_structure` to regenerate coordinates.

## Training Details

RFdiffusion2 trains a flow-matching model over hybrid residue-frame and atom representations from random initialization, with no structure-prediction pre-training.

### Training Data

RFdiffusion2 uses protein monomer, protein heteromer, protein–small molecule, protein–metal complex, protein–multi-residue ligand, protein–small-molecule assembly, and covalent-modification structure sets with randomized tip-atom, backbone-only, ligand, unindexed, and atomized motif conditioning.

### Training Procedure

RFdiffusion2 trains conditional flow matching over indexed SE(3) frames, atomized residues, and ligand atoms with Adam (learning rate `0.001`) for 140 epochs across three batch-size and atom-loss-weight stages.

OFoldX exposes this training objective through [`RfDiffusion2Loss`][ofoldx.models.rfdiffusion2.RfDiffusion2Loss], [`rfdiffusion2_loss`][ofoldx.models.rfdiffusion2.rfdiffusion2_loss], and [`RfDiffusion2StructureTarget`][ofoldx.models.rfdiffusion2.RfDiffusion2StructureTarget]: backbone FAPE and PAE, coordinate displacement MSE, `c6d` distogram/orientogram cross-entropy, masked sequence cross-entropy, PDE, all-atom lDDT, backbone bond geometry, and chirality restraint. Passing `target` with `time=None` to `RfDiffusion2Model.forward` samples flow time `t` in `(0, 1)` and corrupts unmasked diffused tokens before denoising.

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

Please contact the authors of the [RFdiffusion2 paper](https://doi.org/10.1038/s41592-025-02975-x) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfdiffusion2.RfDiffusion2Loss]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RfDiffusion2Loss
[ofoldx.models.rfdiffusion2.rfdiffusion2_loss]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.rfdiffusion2_loss
[ofoldx.models.rfdiffusion2.RfDiffusion2StructureTarget]: https://ofoldx.valtech.ai/models/rfdiffusion2/#ofoldx.models.rfdiffusion2.RfDiffusion2StructureTarget
