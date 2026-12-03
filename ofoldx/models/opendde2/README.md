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

# OpenDDE v2

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of OpenDDE v2, as described in [OpenDDE-v2: Closing the Loop for Recursive Learning on Biologics at Scale](https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf) by Aureka AI Research.

The OFFICIAL repository of OpenDDE v2 is at [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE).

**The team releasing OpenDDE v2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

OpenDDE v2 combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, structural-token expansion and refinement, EDM coordinate diffusion, and distogram and confidence heads.
The pipeline predicts coordinates from fixed input molecules and can use aligned structural templates and distance constraints.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Model Specification

| Pairformer Blocks | MSA Stages | Single Size | Pair Size | Trunk Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | ---------- | ----------- | --------- | ------------ | ------------------ | --------- | -------- |
| 48                | 4          | 512         | 512       | 10           | 1021.018           | 14.239    | 7.109    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.opendde2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/opendde2)
- **Paper**: [OpenDDE-v2: Closing the Loop for Recursive Learning on Biologics at Scale](https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf)
- **Developed by**: Aureka AI Research
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with structural-token refinement
- **Original Repository**: [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE)

## Weights Availability

The OpenDDE-v2 model weights and parameters are proprietary to Aureka Biotechnologies, Inc. and are not licensed under an Open Source license approved by the Open Source Initiative (OSI).

Accordingly, the OFoldX project does not host or redistribute these model weights.

To use this model with OFoldX, you must independently obtain the parameters directly from Aureka Biotechnologies, Inc. subject to the OpenDDE-v2 Community License, and convert them locally using `ofoldx.models.opendde2.convert`.
Your use of the converted weights remains strictly governed by the upstream license terms.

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
pipeline = ofoldx.pipeline("fold", model="./opendde2")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

Atoms must have known elements and formal charges.

### Downstream Use

#### Distance Constraints

Pass pair and site distance constraints to condition structure prediction:

```python
from ofoldx.data import ComponentRef
from ofoldx.models.opendde2 import OpenDDE2PairDistanceConstraint, OpenDDE2SiteDistanceConstraint

pair = OpenDDE2PairDistanceConstraint((ComponentRef("A", 0),), (ComponentRef("B", 0),), max_distance=10.0)
site = OpenDDE2SiteDistanceConstraint(("A",), (ComponentRef("B", 1),), max_distance=12.0)
result = pipeline(structure, pair_constraints=[pair], site_constraints=[site], seed=1016)
```

Constraint endpoints can select a chain, component, or token-centre atom.
Distances are in angstroms.

## Training Details

OpenDDE-v2 is trained for all-atom structure prediction, constraint-conditioned co-folding, and binder design as a 1B-parameter coarse-to-fine structural-token diffusion model with a 48-block Pairformer, 4-block MSA module, 24-block diffusion transformer, distogram head, and confidence head.

### Training Data

OpenDDE-v2 uses ground-truth PDB structures and template databases filtered to a 30 June 2025 cutoff on RCSB, together with AFDB-multimer data, a reproduced Teddymer dataset, MGnify long and short monomers, Swiss-Prot entries from AlphaFold DB, disordered motifs, and in-house antibody–antigen co-evolution data produced by NGS. The released training recipe combines these in a staged mixture: warmup and Stages I–V use crop sizes of 384, 544, 544, 544, 768, and 544 tokens, with weighted PDB at 70%, 50%, 35%, 35%, 50%, and 50%; SAbDab at 0%, 0%, 5%, 5%, 8%, and 8%; and Aureka Co-evolve data at 0%, 0%, 0%, 5%, 8%, and 8%. De novo design training is enabled only in Stage V.
The released checkpoint uses only a limited subset of distilled structural data derived from Aureka's internal experiments, incorporated during mid-training and post-training; experimental binding and functional labels are not used to train this checkpoint. The report's closed-loop data pipeline uses high-throughput antibody–antigen binding measurements, curates and normalizes them, folds retained pairs with OpenDDE-v1, and admits predicted complexes to the internal data hub when ranking score and ipTM both exceed 0.8.

### Training Procedure

OpenDDE-v2 builds residue-token representations with a Pairformer-style trunk, expands and refines them with a structural-token refiner, and generates all-atom coordinates with a diffusion transformer conditioned on the refined representations, alongside distogram and confidence heads. The technical report lists the model and sampling hyperparameters (`N_cycle` 4, `sample_diffusion.N_step` 20, diffusion batch size 48, noise sampler `p_mean` -1.2 and `p_std` 1.5, `sigma_data` 16.0, `gamma0` 0.8, `gamma_min` 1.0, `noise_scale_lambda` 1.003, and `step_scale_eta` 1.5) and the warmup plus five-stage training schedule.
Training follows a recursive/looped program that alternates pretraining on public structural data with post-training on curated in-house data; the report does not separately publish optimizer settings or loss weights for the released checkpoint.

Because upstream OpenDDE v2 did not release training scripts or exact loss weights, OFoldX's built-in training contract uses [`OpenDDE2Loss`][ofoldx.models.opendde2.OpenDDE2Loss] (or [`opendde2_loss`][ofoldx.models.opendde2.opendde2_loss]) following the Protenix / AlphaFold 3 composite formulation: `alpha_diffusion = 4.0` (entity-weighted EDM MSE with DNA/RNA weight 5.0 and ligand weight 10.0, smooth lDDT weight 1.0, and optional bond loss), `alpha_distogram = 0.03`, and resolution-gated `alpha_confidence = 1e-4` (pLDDT, PDE, resolved, and PAE with stop-gradient on trunk representations and coordinates). `OpenDDE2Output` emits no structural-token auxiliary loss field during `forward`.

## Citation

```bibtex
@techreport{aureka2026openddev2,
  author = {{Aureka AI Research}},
  title = {OpenDDE-v2: Closing the Loop for Recursive Learning on Biologics at Scale},
  institution = {Aureka AI Research},
  year = {2026},
  url = {https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf},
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

Please contact the authors of the [OpenDDE v2 paper](https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf) for questions or comments on the paper/model.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.opendde2.OpenDDE2Loss]: https://ofoldx.valtech.ai/models/opendde2/#ofoldx.models.opendde2.OpenDDE2Loss
[ofoldx.models.opendde2.opendde2_loss]: https://ofoldx.valtech.ai/models/opendde2/#ofoldx.models.opendde2.opendde2_loss
