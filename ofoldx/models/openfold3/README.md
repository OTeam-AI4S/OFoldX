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

# OpenFold3

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of [OpenFold3-preview](https://github.com/aqlaboratory/openfold-3) by The OpenFold3 Team.

The OFFICIAL repository of OpenFold3 is at [aqlaboratory/openfold-3](https://github.com/aqlaboratory/openfold-3).

**The team releasing OpenFold3 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

OpenFold3 combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, template embeddings, coordinate diffusion, and distogram and confidence heads.
The model predicts atomic coordinates, pair distances, pLDDT, PAE, PDE, pTM, and ipTM.
The pipeline combines confidence, structure-derived disorder, and clashes into ranking scores.
Supported inputs include standard and non-canonical protein, RNA, and DNA chains, small molecules, and their complexes, with structural templates for protein chains.

Architecture and preparation defaults are defined by [`OpenFold3Config`][ofoldx.models.openfold3.OpenFold3Config] and [`OpenFold3ProcessorConfig`][ofoldx.models.openfold3.OpenFold3ProcessorConfig]. The model is [`OpenFold3Model`][ofoldx.models.openfold3.OpenFold3Model], the processor is [`OpenFold3Processor`][ofoldx.models.openfold3.OpenFold3Processor], and the pipeline is [`OpenFold3Pipeline`][ofoldx.models.openfold3.OpenFold3Pipeline]. Raw tensors are carried by [`OpenFold3Input`][ofoldx.models.openfold3.OpenFold3Input], [`OpenFold3SamplingOutput`][ofoldx.models.openfold3.OpenFold3SamplingOutput], and [`OpenFold3Output`][ofoldx.models.openfold3.OpenFold3Output]; supervised training uses [`OpenFold3StructureTarget`][ofoldx.models.openfold3.OpenFold3StructureTarget], and templates are represented by [`OpenFold3TemplateFeatures`][ofoldx.models.openfold3.OpenFold3TemplateFeatures].

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **openbind-2025-06-30-174k** (default for OpenFold3 `>=0.5.0`): OpenBind-0 parameters (`of3-ob-2025-06-30-174k.pt`), trained for 174,000 steps with a June 2025 training cutoff.
- **openfold3-p2-155k**: OpenFold3-preview2 parameters (`of3-p2-155k.pt`), trained for 155,000 steps and compatible with OpenFold3 `>=0.4,<0.4.4dev0`.
- **openfold3-p2-145k**: earlier OpenFold3-preview2 parameters (`of3-p2-145k.pt`), compatible with OpenFold3 `>=0.4,<0.4.4dev0`.
- **openfold3-p1**: legacy OpenFold3-preview parameters (`of3_ft3_v1.pt`), trained for 78,000 steps and compatible with OpenFold3 `<0.4`.

### Model Specification

| Variant    | Pairformer Blocks | MSA Stages | Template Blocks | Denoiser Blocks | Single Size | Pair Size | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------- | ----------------- | ---------- | --------------- | --------------- | ----------- | --------- | ------------ | -------------- | ------------------ | --------- | -------- |
| OpenBind-0 | 48                | 4          | 2               | 24              | 384         | 128       | 4            | 200            | 368.297            | 1.360     | 0.678    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

The OFoldX architecture and converter target the current OpenFold3 model version (`[2, 0, 0]`).

### Links

- **Code**: [ofoldx.models.openfold3](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/openfold3)
- **Paper**: [OpenFold3-preview2 Technical Report](https://portal.openfold.omsf.io/reports/of3p2_technical_report.pdf), [OpenBind-0 announcement](https://openbind.uk/news/blog-openbind-0-advancing-open-molecular-structure-prediction/)
- **Developed by**: The OpenFold3 Team (contributing institutions: Columbia University, Lawrence Livermore National Laboratory, Novo Nordisk, AWS, Seoul National University, Chan Zuckerberg Initiative, Absci, SandboxAQ, AMD, NVIDIA, University of Bristol, and OpenFold Consortium members; the technical report lists team members and contributors alphabetically)
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with diffusion coordinate generation
- **Original Repository**: [aqlaboratory/openfold-3](https://github.com/aqlaboratory/openfold-3)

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
pipeline = ofoldx.pipeline("fold", model="./openfold3")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.
Atoms must have known atomic numbers; unresolved formal charges are recorded and encoded as zero.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs. The model is [`OpenFold3Model`][ofoldx.models.openfold3.OpenFold3Model], the processor is [`OpenFold3Processor`][ofoldx.models.openfold3.OpenFold3Processor], and raw tensors are carried by [`OpenFold3Input`][ofoldx.models.openfold3.OpenFold3Input], [`OpenFold3SamplingOutput`][ofoldx.models.openfold3.OpenFold3SamplingOutput], and [`OpenFold3Output`][ofoldx.models.openfold3.OpenFold3Output]. Checkpoint conversion is provided by `ofoldx.models.openfold3.convert`, including `convert_openfold3_checkpoint` and `convert_openfold3_model`, which load parameter records obtained from the official OpenFold3 distribution.

#### MSA and Template Evidence

Pass MSA pools by instance or an exact `MsaCollection` with `msa=`, and aligned structural `Template` evidence with `templates=`:

```python
from ofoldx.msa import read_msa

msa = read_msa("query.a3m", entity_id="protein")
result = pipeline(structure, msa={"A": msa}, templates=templates, seed=1016)
```

Protein and RNA chains longer than four residues use MSA rows.
Only protein chains longer than four tokens consume up to four structural templates.

## Training Details

OpenFold3 is trained for all-atom biomolecular structure prediction with diffusion, distogram, and confidence objectives.

### Training Data

OpenFold3 uses biomolecular structures from the [PDB](https://www.rcsb.org/) together with self-distillation datasets. The OpenFold3-preview2 technical report describes a monomer self-distillation set built from the clustered MGnify 2025_03 release (clusters with three or more members): about 5 million sequences received OF3 MSAs and 10 million used ColabFold MMseqs2 MSAs (with Neff ≤ 4.0 sequences removed, leaving 8 million of the latter); for all 13 million sequences, structures were predicted with OpenFold using the `model_1_ptm` and `model_3_ptm` AlphaFold 2 weights, with and without templates, and the higher-confidence structure was retained. The RNA self-distillation set used Rfam v15.1 cluster representatives, OF3p predictions, and an average PDE < 2 filter, leaving about 125,000 structures. The preview2 recipe follows the AlphaFold 3 data cutoff of 30 September 2021. OpenBind-0, the default OpenFold3 `>=0.5.0` checkpoint, was trained on PDB data through 30 June 2025 and contains no OpenBind data.
The released training configurations combine weighted PDB chains and interfaces with long and short monomer distillation, disordered PDB distillation, and RNA monomer distillation sets, using up to four templates per chain.

### Training Procedure

OpenFold3-preview2 follows the AlphaFold 3 supplementary training recipe: 131,500 initial steps with 384-token crops, 8,000 fine-tuning stage 1 steps with 640-token crops, and 15,500 fine-tuning stage 2 steps with 768-token crops, for 155,000 steps total. Unlike AlphaFold 3, no third fine-tuning stage is run, and the PAE confidence head is trained from the start of initial training; each stage stops when the model-selection metric peaks. The model was trained on 256 NVIDIA H100 GPUs using the AlphaFold 3 hyperparameter configuration, bf16 mixed precision, and the released data mixture (PDB weight 0.5, long monomer distillation 0.495, short monomer distillation 0.005, disordered PDB distillation 0.02, RNA monomer distillation 0.05).
OpenBind-0 was trained for 174,000 steps with a June 2025 cutoff and checkpoint selection optimized for protein-ligand performance while retaining other modalities; the release includes updates to diffusion-transformer pair layer normalization, interface-region spatial cropping, and AMD training support. Earlier OpenFold3-preview checkpoints were trained for 78,000 (p1), 145,000, and 155,000 (p2) steps.

## Citation

```bibtex
@software{openfold3-preview,
  title = {OpenFold3-preview},
  author = {{The OpenFold3 Team}},
  year = {2026},
  version = {0.5.0},
  doi = {10.5281/zenodo.17485509},
  url = {https://github.com/aqlaboratory/openfold-3},
}
```

```bibtex
@article{abramson2024accurate,
  author = {Abramson, Josh and Adler, Jonas and Dunger, Jack and others},
  title = {Accurate structure prediction of biomolecular interactions with AlphaFold 3},
  journal = {Nature},
  volume = {630},
  pages = {493--500},
  year = {2024},
  doi = {10.1038/s41586-024-07487-w}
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

Please contact the authors of [OpenFold3](https://github.com/aqlaboratory/openfold-3) for questions or comments on the paper/model.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

Upstream OpenFold3 code and released model parameters are licensed under the [Apache License 2.0](https://github.com/aqlaboratory/openfold-3/blob/main/LICENSE).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.openfold3.OpenFold3Config]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3Config
[ofoldx.models.openfold3.OpenFold3Input]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3Input
[ofoldx.models.openfold3.OpenFold3Model]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3Model
[ofoldx.models.openfold3.OpenFold3Output]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3Output
[ofoldx.models.openfold3.OpenFold3Pipeline]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3Pipeline
[ofoldx.models.openfold3.OpenFold3Processor]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3Processor
[ofoldx.models.openfold3.OpenFold3ProcessorConfig]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3ProcessorConfig
[ofoldx.models.openfold3.OpenFold3SamplingOutput]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3SamplingOutput
[ofoldx.models.openfold3.OpenFold3StructureTarget]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3StructureTarget
[ofoldx.models.openfold3.OpenFold3TemplateFeatures]: https://ofoldx.valtech.ai/models/openfold3/#ofoldx.models.openfold3.OpenFold3TemplateFeatures
