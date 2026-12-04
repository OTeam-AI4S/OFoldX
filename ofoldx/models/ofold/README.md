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

# OFold

Pre-trained models for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is the **Official Release** of OFold by Valhalla Technology.

## Model Details

OFold combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, template embeddings, coordinate diffusion, and confidence heads.
OFold-Medium and OFold-High share the same architecture and parameter count, using shared and routed experts in the trunk and diffusion model.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **OFold-Medium**: [oteam/ofold-medium](https://huggingface.co/oteam/ofold-medium)
- **OFold-High**: [oteam/ofold-high](https://huggingface.co/oteam/ofold-high)
- **OFold-High-Constraint**: [oteam/ofold-high-constraint](https://huggingface.co/oteam/ofold-high-constraint)

### Model Specification

| Variant                   | Pairformer Blocks | Single Size | Pair Size | Routed Experts | Active Experts | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------------------- | ----------------- | ----------- | --------- | -------------- | -------------- | ------------ | -------------- | ------------------ | --------- | -------- |
| OFold-Medium / OFold-High | 32                | 384         | 512       | 64             | 7              | 10           | 200            | 532.332            | 4.797     | 2.391    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

Each variant uses one shared expert per routed layer.

### Links

- **Code**: [ofoldx.models.ofold](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/ofold)
- **Developed by**: Valhalla Technology
- **Model type**: Pairformer-based all-atom biomolecular structure predictor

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

structure, report = read_structure("examples/data/tripeptide.pdb")
pipeline = ofoldx.pipeline("fold", model="oteam/ofold-medium")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

`msa` accepts instance-keyed MSA pools, an exact `MsaCollection`, or `None`.
The processor ignores pools for unknown instance IDs.
An exact `MsaCollection` keeps all of its rows in the prepared input, but the model draws rows from it again on every recycle, so the rows used can differ from pass to pass.

## Training Details

OFold is trained with coordinate denoising, geometric, and distogram objectives for all-atom structure prediction.

### Training Data

Training uses PDB biomolecular structures and distillation structures from MGnify, BindingDB, and AlphaFold DB.

### Training Procedure

OFold-Medium and OFold-High use crops of 512 tokens and 64 diffusion samples per structure.
Training uses Muon and AdamW with a learning rate warmed up to 0.001 over 1,000 steps and then held constant.
Both variants use modality-aware expert routing, exponential moving averages of the model parameters, and ERMA domain weighting with `gamma1=0.01` and `gamma2=0.05`.

In OFoldX, the built-in training contract uses [`OFoldLoss`][ofoldx.models.ofold.OFoldLoss] (or [`ofold_loss`][ofoldx.models.ofold.ofold_loss]) following the Protenix / AlphaFold 3 composite formulation: `alpha_diffusion = 4.0` (entity-weighted EDM MSE with DNA/RNA weight 5.0 and ligand weight 10.0, smooth lDDT weight 1.0, and optional bond loss), `alpha_distogram = 0.03`, and resolution-gated `alpha_confidence = 1e-4` (pLDDT, PDE, resolved, and PAE with stop-gradient on trunk representations and coordinates).

## Citation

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

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.ofold.OFoldLoss]: https://ofoldx.valtech.ai/models/ofold/#ofoldx.models.ofold.OFoldLoss
[ofoldx.models.ofold.ofold_loss]: https://ofoldx.valtech.ai/models/ofold/#ofoldx.models.ofold.ofold_loss
