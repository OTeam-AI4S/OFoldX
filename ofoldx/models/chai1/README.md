---
tags:
  - Biology
  - Protein
  - RNA
  - DNA
  - Small Molecule
  - Structure Prediction
  - Biomolecular Complex
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# Chai-1

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, ions, and covalent modifications.

## Disclaimer

This is an UNOFFICIAL implementation of Chai-1, based on the paper [Chai-1: Decoding the molecular interactions of life](https://www.biorxiv.org/content/10.1101/2024.10.10.615955) by the Chai Discovery team and the released [chai-lab](https://github.com/chaidiscovery/chai-lab) code.

The OFFICIAL repository of Chai-1 is at [chaidiscovery/chai-lab](https://github.com/chaidiscovery/chai-lab).

**The team releasing Chai-1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

Chai-1 predicts all-atom biomolecular structures from sequences, small-molecule identities, ions, and modifications. A feature-embedding projection and local atom encoder build token and atom representations, a recycled MSA and pairformer trunk refines them with template conditioning, an all-atom diffusion module samples atomic coordinates, and a confidence head predicts pLDDT, predicted aligned error, predicted distance error, and atom-distance bins.

The OFoldX model reconstructs the released Chai-1 architecture from the structure of the published TorchScript checkpoints without importing or executing the upstream `chai_lab` package at runtime. The public [`Chai1Model`][ofoldx.models.chai1.Chai1Model] exposes the canonical `input_embeddings` (`feature_embedding` and `encoder`), `trunk`, `denoiser`, and `confidence` submodule tree. Feature generation is implemented natively in OFoldX using canonical structures, layouts, slot correspondences, and reference-based confidence frames. Preparation assigns each atom a canonical pLDDT atom-row index through the model-local `chai1_plddt_atom_rows` layout, and local atom attention runs over the configured overlapping atom windows. Water is excluded by the layout. Non-polymer components such as small molecules and ions are represented through the canonical atom-slot layout, and polymer modifications are represented through the prepared chemical graph.

Architecture and preparation defaults are defined by [`Chai1Config`][ofoldx.models.chai1.Chai1Config] and [`Chai1ProcessorConfig`][ofoldx.models.chai1.Chai1ProcessorConfig]. The model is [`Chai1Model`][ofoldx.models.chai1.Chai1Model], the processor is [`Chai1Processor`][ofoldx.models.chai1.Chai1Processor], and the pipeline is [`Chai1Pipeline`][ofoldx.models.chai1.Chai1Pipeline]. Raw tensors are carried by [`Chai1Input`][ofoldx.models.chai1.Chai1Input], [`Chai1SamplingOutput`][ofoldx.models.chai1.Chai1SamplingOutput], and [`Chai1Output`][ofoldx.models.chai1.Chai1Output]. OFoldX MSA pools do not retain database source identifiers, so prepared MSA source features use the released `NONE` class; query rows are also mapped to `NONE` as in the released feature generator.

Dense `Tensor` inputs and ragged `danling.tensors.NestedTensor` inputs are both supported directly by the model. Batch preparations with `ofoldx.models.training.collate` use the `Chai1Input` field metadata to build batch-first `NestedTensor` fields for variable-extent examples, processed natively in one model pass; dense `Tensor` batches with a leading batch axis are also accepted directly, with padding and masks owned by the caller. The model `forward` method is the diffusion-training entry point and requires a coordinate target; `sample` is the inference entry point. The pipeline `prepare`, `forward`, `postprocess`, and `fold` operations handle one target per call.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **chai1**: Chai-1 network with the standard 48-block pairformer trunk, 16-block diffusion module, and confidence head.

### Model Specification

| Trunk Blocks | Template Blocks | MSA Stages | Diffusion Blocks | Confidence Blocks | Token Crop | MSA Depth | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | --------------- | ---------- | ---------------- | ----------------- | ---------- | --------- | ------------------ | --------- | -------- |
| 48           | 2               | 4          | 16               | 4                 | 768        | 16384     | 322.971            | 1.426     | 0.710    |

FLOPs and MACs are single-sample hook-counted estimates measured with `multimolecule.utils.calculate_flops` and `multimolecule.utils.calculate_macs` on `Chai1Model.sample` using the default architecture for a three-token protein (`ACD`, 20 atoms, 4 template slots, 1 MSA row) with one trunk recycle, one first-order diffusion transition (`num_sampling_steps=2`, `denoiser.second_order=False`), one sample, and the eager backend (`1,426,211,264` FLOPs and `710,122,944` MACs); the parameter count is measured with `multimolecule.utils.count_parameters` (`322,970,560` parameters). The utility hooks count dense projections and standard module operations; raw `torch.einsum` contractions and fused SwiGLU internals are not separately instrumented.

### Links

- **Code**: [ofoldx.models.chai1](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/chai1)
- **Paper**: [Chai-1: Decoding the molecular interactions of life](https://www.biorxiv.org/content/10.1101/2024.10.10.615955)
- **Developed by**: Chai Discovery (Jacques Boitreaud, Jack Dent, Matthew McPartlon, Joshua Meier, Vinicius Reis, Alex Rogozhnikov, and Kevin Wu)
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with coordinate diffusion and confidence heads
- **Original Repository**: [chaidiscovery/chai-lab](https://github.com/chaidiscovery/chai-lab)

The OFoldX implementation provides a typed PyTorch reconstruction of the Chai-1 graph adapted to OFoldX model, preparation, and fold-result contracts. The model uses the canonical OFoldX module tree and shared transformer, triangle, transition, normalization, and attention-dispatch modules; checkpoint conversion translates and splits the released component weights onto that tree with strict key, shape, and token-axis validation. Backend requests propagate to every backend-aware submodule through `Chai1Model.set_backend`. The released Chai-1 outer-product-mean head contraction and per-row MSA-masked pair-weighted averaging retain explicit Chai-1 math because the shared operators do not expose those exact equations or masks.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Biomolecular Complex Structure Prediction

Run all-atom structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="./chai1")
result = pipeline(protein)
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"])
print(prediction.scores["ptm"])
print(prediction.structure)
```

Pass a canonical OFoldX `Structure` to include RNA, DNA, small-molecule, ion, or modified components alongside protein chains. Supply MSA evidence with the `msa` argument and aligned templates with the `templates` argument to the pipeline or processor.

[`Chai1Pipeline`][ofoldx.models.chai1.Chai1Pipeline] returns a [`FoldResult`][ofoldx.results.FoldResult] with [`FoldPrediction`][ofoldx.results.FoldPrediction] entries:

- `structure`: decoded all-atom coordinates on the prepared target in a new frame. Unpredicted atoms have unavailable coordinates.
- `scores["mean_plddt"]`: mean per-token pLDDT on the `0--100` scale.
- `scores["ptm"]`: predicted TM score.
- `metrics["plddt"]`: per-token pLDDT on the `0--100` scale.
- `pair_metrics["pae"]`: predicted aligned error in angstroms over the token axis.
- `pair_metrics["pde"]`: predicted distance error in angstroms over the token axis.
- `pair_metrics["distogram"]`: synthetic softmax distance-bin probabilities over token representative atoms.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs:

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.chai1 import (
    Chai1Pipeline,
    Chai1Processor,
)
from ofoldx.models.chai1.convert import convert_chai1_model

model = convert_chai1_model("chai1_weights")
processor = Chai1Processor.from_model(model)
pipeline = Chai1Pipeline(model=model, processor=processor)

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
prepared = pipeline.prepare(protein)
with torch.no_grad():
    output = model.sample(prepared.features)
decoded = pipeline.postprocess(prepared, output)
```

[`Chai1Config`][ofoldx.models.chai1.Chai1Config] defines the architecture, [`Chai1ProcessorConfig`][ofoldx.models.chai1.Chai1ProcessorConfig] configures preparation, and [`Chai1Model`][ofoldx.models.chai1.Chai1Model] exposes the native training `forward` and inference `sample` interfaces. `ofoldx.models.chai1.convert.convert_chai1_model` returns a strictly loaded model in evaluation mode.

#### Checkpoint Conversion

Convert the released Chai-1 checkpoint directory into an OFoldX repository:

```bash
python -m ofoldx.models.chai1.convert \
  --checkpoint_path chai1_weights \
  --output_dir chai1
```

The converter reads each TorchScript component archive with `torch.load(..., weights_only=False)` and extracts its state dictionary, validates every tensor shape and root name, strips distributed `module.` and package `chai.` wrappers, and maps component-local keys onto canonical `Chai1Model` parameters. Fused projections are split into shared-module parameters, shared triangle projections are expanded onto both directions, and deterministic constants are validated before being rebuilt by the model. Token-dependent tensors — the token input projection's MSA-profile and residue-type blocks, the MSA one-hot block, and the template residue-type embedding — are expanded from the released 33-class vocabulary onto the canonical 72-class OFoldX token axis with `canonical_word_embeddings`. The atom-feature input projection is canonicalized onto the configured atom-name and element vocabularies. The pLDDT projection rows are permuted from the released per-residue slot order into the canonical row layout defined by the model-local `CHAI1_PLDDT_ATOM_ROWS` helper, validated against `plddt_bins`, and zero-padded to the configured `plddt_atom_types`; preparation emits matching canonical pLDDT atom-row indices that the confidence head consumes directly. The optional `bond_loss_input_proj` tensor is a training-objective projection: its `(512, 1)` shape is validated and the tensor is ignored. Missing, unexpected, duplicate, or mis-shaped keys are rejected as `checkpoint_invalid`. `ofoldx.models.chai1.convert.translate_chai1_state`, `ofoldx.models.chai1.convert.load_chai1_reference_state`, and `ofoldx.models.chai1.convert.convert_chai1_checkpoint` expose the same loading, translation, and repository-writing stages directly.

## Training Details

Chai-1 is trained for all-atom biomolecular structure prediction with diffusion, distogram, and confidence objectives following the AlphaFold 3 training strategy.

### Training Data

Chai-1 was trained on PDB structures with a release-date cutoff of 12 January 2021 and on AlphaFoldDB structures; it did not use the AlphaFold 3 distillation datasets other than AlphaFoldDB. Templates were generated from PDB70 with the same cutoff, and data preprocessing and clustering largely follow AlphaFold 3. MSAs were taken from OpenProteinSet (UniRef90, UniProt, MGnify, and UniClust30+BFD) where available or generated with jackhmmer on UniRef90, UniProt, MGnify, and reduced BFD.
The model adds a 3B-parameter protein language model embedding track (ESM-2) and constraint features for pockets (threshold sampled from 6–20 Å), contacts (6–30 Å), and docking distances (four bins from 0–4 Å to >16 Å). Constraint features are trained with chain- and token-wise dropout, independent feature inclusion probability 0.1, and geometric sampling of restraint counts (p = 1/3); each feature uses a learnable mask when absent.

### Training Procedure

Chai-1 was trained as a single model on 128 NVIDIA A100 GPUs with batch size 128 for 30 days. It follows the AlphaFold 3 architecture and training strategy, with diffusion coordinate denoising and supervised distogram and confidence heads, and uses 3 recycles by default and 5 diffusion samples per run at inference. The same model is used for all evaluation sets because the 12 January 2021 training cutoff does not overlap the evaluation data.

## Citation

```bibtex
@article{Chai-1-Technical-Report,
  title = {Chai-1: Decoding the molecular interactions of life},
  author = {{Chai Discovery}},
  year = {2024},
  journal = {bioRxiv},
  publisher = {Cold Spring Harbor Laboratory},
  doi = {10.1101/2024.10.10.615955},
  url = {https://www.biorxiv.org/content/early/2024/10/11/2024.10.10.615955},
  elocation-id = {2024.10.10.615955},
  eprint = {https://www.biorxiv.org/content/early/2024/10/11/2024.10.10.615955.full.pdf}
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the Chai Discovery authors for questions about the upstream model and paper.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream Chai-1 source code and released checkpoint artifacts are distributed by Chai Discovery through [chaidiscovery/chai-lab](https://github.com/chaidiscovery/chai-lab) at commit `27e6055bed9e2abeb455674108aaec453a42d84e`; the upstream source code is licensed under the Apache License 2.0, and use of the released weights remains subject to the upstream terms. The OFoldX implementation is an original reimplementation in the OFoldX model interface rather than a copy of the upstream source.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.chai1.Chai1Config]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Config
[ofoldx.models.chai1.Chai1Input]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Input
[ofoldx.models.chai1.Chai1Model]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Model
[ofoldx.models.chai1.Chai1Output]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Output
[ofoldx.models.chai1.Chai1Pipeline]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Pipeline
[ofoldx.models.chai1.Chai1Processor]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Processor
[ofoldx.models.chai1.Chai1ProcessorConfig]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1ProcessorConfig
[ofoldx.models.chai1.Chai1SamplingOutput]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1SamplingOutput
[ofoldx.results.FoldPrediction]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldPrediction
[ofoldx.results.FoldResult]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldResult
[ofoldx.models.chai1.Chai1Pipeline.forward]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Pipeline.forward
