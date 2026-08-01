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

# AlphaFold 3

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, ligands, ions, modified residues, and glycan components.

## Disclaimer

This is an UNOFFICIAL implementation of the [Accurate structure prediction of biomolecular interactions with AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w) by Josh Abramson, Jonas Adler, Jack Dunger, Richard Evans, Tim Green, Alexander Pritzel, Olaf Ronneberger, and Lindsay Willmore.

The OFFICIAL repository of AlphaFold 3 is at [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3).

**The team releasing AlphaFold 3 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

AlphaFold 3 combines atom, token, MSA, template, bond, and relative-position features with a recycled Pairformer trunk, coordinate diffusion, and distogram and confidence heads.
The model predicts atomic coordinates, pair distances, pLDDT, PAE, PDE, pTM, and ipTM.
The pipeline combines confidence, structure-derived disorder, and clashes into ranking scores.

Architecture and preparation defaults are defined by [`AlphaFold3Config`][ofoldx.models.alphafold3.AlphaFold3Config] and [`AlphaFold3ProcessorConfig`][ofoldx.models.alphafold3.AlphaFold3ProcessorConfig]. The model is [`AlphaFold3Model`][ofoldx.models.alphafold3.AlphaFold3Model], the processor is [`AlphaFold3Processor`][ofoldx.models.alphafold3.AlphaFold3Processor], and the pipeline is [`AlphaFold3Pipeline`][ofoldx.models.alphafold3.AlphaFold3Pipeline]. Raw tensors are carried by [`AlphaFold3Input`][ofoldx.models.alphafold3.AlphaFold3Input], [`AlphaFold3SamplingOutput`][ofoldx.models.alphafold3.AlphaFold3SamplingOutput], and [`AlphaFold3Output`][ofoldx.models.alphafold3.AlphaFold3Output]; supervised training uses [`AlphaFold3StructureTarget`][ofoldx.models.alphafold3.AlphaFold3StructureTarget], and templates are represented by [`AlphaFold3TemplateFeatures`][ofoldx.models.alphafold3.AlphaFold3TemplateFeatures].

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Model Specification

| Pairformer Blocks | Template Blocks | Denoiser Blocks | Single Size | Pair Size | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | --------------- | --------------- | ----------- | --------- | ------------ | -------------- | ------------------ | --------- | -------- |
| 48                | 2               | 24              | 384         | 128       | 11           | 200            | 368.434            | 2.861     | 1.426    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.alphafold3](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/alphafold3)
- **Paper**: [Accurate structure prediction of biomolecular interactions with AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w)
- **Developed by**: Josh Abramson, Jonas Adler, Jack Dunger, Richard Evans, Tim Green, Alexander Pritzel, Olaf Ronneberger, Lindsay Willmore, Andrew J. Ballard, Joshua Bambrick, Sebastian W. Bodenstein, David A. Evans, Chia-Chun Hung, Michael O'Neill, David Reiman, Kathryn Tunyasuvunakool, Zachary Wu, Akvil&#279; &#381;emgulyt&#279;, Eirini Arvaniti, Charles Beattie, Ottavia Bertolli, Alex Bridgland, Alexey Cherepanov, Miles Congreve, Alexander I. Cowen-Rivers, Andrew Cowie, Michael Figurnov, Fabian B. Fuchs, Hannah Gladman, Rishub Jain, Yousuf A. Khan, Caroline M. R. Low, Kuba Perlin, Anna Potapenko, Pascal Savy, Sukhdeep Singh, Adrian Stecula, Ashok Thillaisundaram, Catherine Tong, Sergei Yakneen, Ellen D. Zhong, Michal Zielinski, Augustin &#381;&#237;dek, Victor Bapst, Pushmeet Kohli, Max Jaderberg, Demis Hassabis, and John M. Jumper
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with diffusion coordinate generation
- **Original Repository**: [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3)

## Weights Availability

The AlphaFold 3 model weights and parameters are proprietary to Google DeepMind and are not licensed under an Open Source license approved by the Open Source Initiative (OSI).

Accordingly, the OFoldX project does not host or redistribute these model weights.

To use this model with OFoldX, you must independently request and obtain the parameters directly from Google DeepMind subject to the AlphaFold 3 Model Parameters Terms of Use, and convert them locally using `ofoldx.models.alphafold3.convert`.
Your use of the converted weights remains strictly governed by the upstream terms of use.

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
pipeline = ofoldx.pipeline("fold", model="./alphafold3")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs. The model is [`AlphaFold3Model`][ofoldx.models.alphafold3.AlphaFold3Model], the processor is [`AlphaFold3Processor`][ofoldx.models.alphafold3.AlphaFold3Processor], and raw tensors are carried by [`AlphaFold3Input`][ofoldx.models.alphafold3.AlphaFold3Input], [`AlphaFold3SamplingOutput`][ofoldx.models.alphafold3.AlphaFold3SamplingOutput], and [`AlphaFold3Output`][ofoldx.models.alphafold3.AlphaFold3Output]. Checkpoint conversion is provided by `ofoldx.models.alphafold3.convert`, including `convert_alphafold3_checkpoint` and `convert_alphafold3_model`, which load parameter records obtained directly from Google DeepMind.

## Training Details

AlphaFold 3 is trained for all-atom biomolecular structure prediction with diffusion, distogram, and confidence objectives.

### Training Data

AlphaFold 3 uses weighted ground-truth PDB structures released on or before 30 September 2021, combined with AlphaFold self-distillation datasets: disordered protein PDB structures predicted with AlphaFold-Multimer v2.3 (about 25,000), long and short protein monomer predictions from MGnify (about 41 million total), RNA monomer predictions from Rfam v14.9 (about 65,000), and transcription-factor positive and negative protein–DNA distillation sets introduced during fine-tuning. For the model evaluated on PoseBusters, PDB structures released after 30 September 2021 were filtered out and the RNA MSA and RNA distillation sets were omitted.
Examples are drawn from a mixture of weighted PDB chains and interfaces and the distillation sets, with contiguous, spatial, or spatial-interface cropping and up to four templates per chain.

### Training Procedure

The supplementary methods describe four training stages: initial training with 384-token crops (about 20 million samples), fine-tuning stages with 640- and 768-token crops (about 1.5 million samples each), and a final 768-token stage that trains the PAE head while removing diffusion and distogram losses (about 1.8 million samples). One optimizer step uses 256 trunk samples, with 48 diffusion samples per trunk sample during initial training and 32 during fine-tuning. The confidence head is trained with a 20-step, no-gradient mini-rollout; the loss combines weighted aligned diffusion MSE (weight 4), smooth LDDT and bond losses during fine-tuning, distogram cross-entropy (weight 0.03), and confidence losses (weight 1e-4, covering pLDDT, PDE, experimentally resolved, and PAE in the final stage).
Training uses Adam (β1=0.9, β2=0.95, ε=1e-8), base learning rate 1.8e-3 with 1,000 linear warm-up steps, decay by 0.95 every 50,000 steps, gradient clipping at norm 10, and an exponential moving average with decay 0.999. The paper reports training on 256 A100 GPUs, with approximate stage durations of 10, 3, 5, and 2 days, and selects checkpoints by early stopping on a weighted average of validation metrics.

## Citation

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

Please contact the authors of the [AlphaFold 3 paper](https://doi.org/10.1038/s41586-024-07487-w) for questions or comments on the paper/model.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream AlphaFold 3 source code is distributed by Google DeepMind through [google-deepmind/alphafold3](https://github.com/google-deepmind/alphafold3) at commit `b66c7137b5f9a6ff8bbce8c413083f0fa1753b8d` under the Apache License 2.0. Model parameters are governed separately by the AlphaFold 3 Model Parameters Terms of Use. The OFoldX implementation is an original reimplementation in the OFoldX model interface rather than a copy of the upstream source.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.alphafold3.AlphaFold3Config]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3Config
[ofoldx.models.alphafold3.AlphaFold3Input]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3Input
[ofoldx.models.alphafold3.AlphaFold3Model]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3Model
[ofoldx.models.alphafold3.AlphaFold3Output]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3Output
[ofoldx.models.alphafold3.AlphaFold3Pipeline]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3Pipeline
[ofoldx.models.alphafold3.AlphaFold3Processor]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3Processor
[ofoldx.models.alphafold3.AlphaFold3ProcessorConfig]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3ProcessorConfig
[ofoldx.models.alphafold3.AlphaFold3SamplingOutput]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3SamplingOutput
[ofoldx.models.alphafold3.AlphaFold3StructureTarget]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3StructureTarget
[ofoldx.models.alphafold3.AlphaFold3TemplateFeatures]: https://ofoldx.valtech.ai/models/alphafold3/#ofoldx.models.alphafold3.AlphaFold3TemplateFeatures
