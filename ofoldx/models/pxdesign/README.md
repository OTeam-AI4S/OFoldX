---
tags:
  - Biology
  - Protein
  - Protein Design
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# PXDesign

Pre-trained model for protein backbone generation and binder evaluation through Preview and Extended workflows.

## Disclaimer

This is an UNOFFICIAL implementation of PXDesign, as described in [PXDesign: Fast, Modular, and Accurate De Novo Design of Protein Binders](https://doi.org/10.1101/2025.08.15.670450) by Protenix Team, Milong Ren, Jinyuan Sun, Jiaqi Guan, Cong Liu, and Chengyue Gong.

The OFFICIAL repository of PXDesign is at [bytedance/PXDesign](https://github.com/bytedance/PXDesign).

**The team releasing PXDesign did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

PXDesign-d is an all-atom diffusion model for de novo and target-conditioned protein backbone generation.
The complete workflow assigns a ProteinMPNN sequence to each backbone, evaluates the complex and unbound binder with AlphaFold 2, and filters and ranks the candidates.

Extended evaluation additionally uses Protenix base or the structure-conditioned Protenix mini model, following the released [PXDesignBench](https://github.com/bytedance/PXDesignBench) composition.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/pxdesign](https://huggingface.co/oteam/pxdesign)**: Composite protein binder design workflow with Preview and Extended evaluation.

### Model Specification

| Single Size | Pair Size | Token Denoiser Blocks | Atom Encoder Blocks | Atom Decoder Blocks | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------- | --------- | --------------------- | ------------------- | ------------------- | ------------------ | --------- | -------- |
| 384         | 128       | 16                    | 4                   | 4                   | 139.024            | 0.398     | 0.198    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

The parameter count is for PXDesign-d.

### Links

- **Code**: [ofoldx.models.pxdesign](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/pxdesign)
- **Paper**: [PXDesign: Fast, Modular, and Accurate De Novo Design of Protein Binders](https://doi.org/10.1101/2025.08.15.670450)
- **Developed by**: Protenix Team, Milong Ren, Jinyuan Sun, Jiaqi Guan, Cong Liu, Chengyue Gong, Yuzhe Wang, Lan Wang, Qixu Cai, Wenzhi Ma, Yuxuan Zhang, Zhenyu Liu, Hanyu Zhang, Xinshi Chen, and Wenzhi Xiao
- **Model type**: Target-conditioned all-atom protein backbone diffusion model
- **Original Repository**: [bytedance/PXDesign](https://github.com/bytedance/PXDesign)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Preview Design

You can use this model directly with a pipeline for 100-residue binder design with Preview evaluation:

```python
import ofoldx
from ofoldx.io import read_structure
from ofoldx.models.pxdesign import from_binder

structure, _ = read_structure("target.cif")
pipeline = ofoldx.pipeline("design", model="oteam/pxdesign")
result = pipeline(structure, placement=from_binder(100, [("target", [(0, 150)])]), seed=1016)
```

The result contains the generated candidates and ranked selections.
`from_binder` specifies the target instances and zero-based component spans.
Preview designs 100 backbones by default, assigns sequences with ProteinMPNN, and evaluates candidates with AlphaFold 2.

#### Extended Design

You can use this model directly with a pipeline for binder design with Extended evaluation and full-target MSA evidence:

```python
import ofoldx
from ofoldx.io import read_structure
from ofoldx.models.pxdesign import from_binder
from ofoldx.msa import read_msa

structure, _ = read_structure("target.cif")
msa = {"target": read_msa("target.a3m", entity_id="1")}
pipeline = ofoldx.pipeline("design", model="oteam/pxdesign")
result = pipeline(
    structure,
    placement=from_binder(100, [("target", [(0, 150)])]),
    msa=msa,
    mode="extended",
    seed=1016,
)
best = result.ranked_candidates[0]
```

Here `target` is the target instance ID and `1` is its entity ID; use the IDs in your input structure.
Extended designs 500 backbones by default and adds Protenix evaluation and screening.

### Downstream Use

#### Backbone Generation

Use `PxDesignBackbonePipeline` to generate backbones without sequence assignment or evaluation.
See the [pipeline guide](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/pipelines/README.md) and [`PxDesignPipeline`][ofoldx.models.pxdesign.PxDesignPipeline] for component loading and workflow options.

## Training Details

PXDesign-d is an all-atom coordinate diffusion model trained for de novo and target-conditioned protein backbone generation.

### Training Data

PXDesign-d was trained on a subset of the [PDB](https://www.rcsb.org/) up to 1 May 2021, categorized by molecular context into protein monomers and complexes with proteins, ligands, DNA, or RNA, with task-specific residue-design masks.
The experimental structures were supplemented with high-confidence AlphaFold2 predictions: monomer structures from the [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/) and [MGnify](https://www.ebi.ac.uk/metagenomics/).

### Training Procedure

PXDesign-d is trained from scratch in two stages: the first upweights monomer-only distillation data to learn unconditional protein backbone geometry, and the second gradually shifts sampling toward experimentally resolved PDB complexes and target-conditioned design tasks.
The model denoises Cartesian atom coordinates through a prior module and a diffusion module (4 atom-attention encoder layers, 16 token-transformer layers, and 4 atom-attention decoder layers), using the Protenix diffusion noise schedule.
The objective combines heavy-atom MSE (weight 4.0), smooth lDDT (weight 1.0), and token-embedding distogram (weight 0.03) losses; the distogram and smooth lDDT terms are gated by a 4 Å noise-scale mask.
Training used crop size 640 residues, batch size 64, diffusion batch size 8, and Adam with learning rate 0.0005; the report does not state the training GPU count or total optimizer steps.

### Training Objectives in OFoldX

In OFoldX, [`PxDesignLoss`][ofoldx.models.pxdesign.PxDesignLoss] / [`pxdesign_loss`][ofoldx.models.pxdesign.pxdesign_loss] align PXDesign's diffusion training entry point with the PXDesign paper and Protenix diffusion objective via `ofoldx.functions.diffusion.loss`: rigidly aligned weighted EDM MSE (default weight `4.0`), smooth atom lDDT (default weight `1.0`), and covalent bond-length MSE (default weight `4.0`) over designed/scored atoms prepared by `PxDesignProcessor.prepare_target` ([`PxDesignStructureTarget`][ofoldx.models.pxdesign.PxDesignStructureTarget]).
Note that because `PxDesignModel` does not expose a separate distogram prediction head in its OFoldX graph, the distogram term from the paper is omitted from `PxDesignLoss`.

## Citation

```bibtex
@article{ren2025pxdesign,
  author = {{Protenix Team} and Ren, Milong and Sun, Jinyuan and Guan, Jiaqi and others},
  title = {PXDesign: Fast, Modular, and Accurate De Novo Design of Protein Binders},
  year = {2025},
  doi = {10.1101/2025.08.15.670450},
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

Please contact the authors of the [PXDesign paper](https://doi.org/10.1101/2025.08.15.670450) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.pxdesign.PxDesignLoss]: https://ofoldx.valtech.ai/models/pxdesign/#ofoldx.models.pxdesign.PxDesignLoss
[ofoldx.models.pxdesign.PxDesignPipeline]: https://ofoldx.valtech.ai/models/pxdesign/#ofoldx.models.pxdesign.PxDesignPipeline
[ofoldx.models.pxdesign.PxDesignStructureTarget]: https://ofoldx.valtech.ai/models/pxdesign/#ofoldx.models.pxdesign.PxDesignStructureTarget
[ofoldx.models.pxdesign.pxdesign_loss]: https://ofoldx.valtech.ai/models/pxdesign/#ofoldx.models.pxdesign.pxdesign_loss
