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

This is the **Official Release** of OFold by the Valhalla Technology.

## Model Details

OFold combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, template embeddings, coordinate diffusion, and confidence heads.
OFold-Medium and OFold-High share the same architecture and parameter count, using shared and routed experts in the trunk and diffusion model.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **OFold-Medium**: [oteam/ofold-medium](https://huggingface.co/oteam/ofold-medium)
- **OFold-High**: [oteam/ofold-high](https://huggingface.co/oteam/ofold-high)

### Model Specification

| Variant                   | Pairformer Blocks | Single Size | Pair Size | Routed Experts | Active Experts | Trunk Passes | Sampling Steps |
| ------------------------- | ----------------- | ----------- | --------- | -------------- | -------------- | ------------ | -------------- |
| OFold-Medium / OFold-High | 32                | 384         | 512       | 64             | 7              | 10           | 200            |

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

structure, report = read_structure("input.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/ofold-medium")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

## Training Details

OFold is trained with coordinate denoising, geometric, and distogram objectives for all-atom structure prediction.

### Training Data

Training uses PDB biomolecular structures and distillation structures from MGnify, BindingDB, and AlphaFold DB.

### Training Procedure

OFold-Medium and OFold-High use crops of 512 tokens and 64 diffusion samples per structure.
Training uses Muon and AdamW with a learning rate warmed up to 0.001 over 1,000 steps and then held constant.
Both variants use modality-aware expert routing, exponential moving averages of the model parameters, and ERMA domain weighting with `gamma1=0.01` and `gamma2=0.05`.

## Citation

```bibtex
@software{chen2026ofoldx,
  author = {Chen, Zhiyuan},
  title = {OFoldX},
  year = {2026},
  url = {https://github.com/OTeam-AI4S/OFoldX},
}
```

## Contact

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for any questions or comments on the model card.
