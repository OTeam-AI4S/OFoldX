---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# ESMFold2

Pre-trained models for all-atom structure prediction and gradient-based protein binder design.

## Disclaimer

This is an UNOFFICIAL implementation of the [Language Modeling Materializes a World Model of Protein Biology](https://biohub.ai/papers/esm_protein.pdf) by Salvatore Candido, Thomas Hayes, Alexander Derry, Roshan Rao, and Zeming Lin.

The OFFICIAL repository of ESMFold2 is at [Biohub/esm](https://github.com/Biohub/esm).

**The team releasing ESMFold2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

ESMFold2 uses a frozen ESMC language model to supply sequence representations to a recurrent folding trunk.
A diffusion head generates atomic coordinates, and distogram and confidence heads score the prediction.
Supported checkpoints also accept protein MSA evidence.
Experimental variants expose differentiable inversion for protein binder sequence design.
The public model token axis, including `EsmFold2Input.esm_tokens`, `EsmFold2Input.residue_type_ids`, the MSA token planes, and the ESMC token embedding and masked-language-model head rows, uses the 72 canonical classes of `ofoldx.data.tokenization.TOKENS`. Processors emit canonical token IDs, and converters expand upstream protein-vocabulary ESMC weights onto that axis.

Architecture and preparation defaults are defined by [`EsmFold2Config`][ofoldx.models.esmfold2.EsmFold2Config], [`EsmFold2ExperimentalConfig`][ofoldx.models.esmfold2.EsmFold2ExperimentalConfig], [`EsmFold2ProcessorConfig`][ofoldx.models.esmfold2.EsmFold2ProcessorConfig], and [`EsmFold2ExperimentalProcessorConfig`][ofoldx.models.esmfold2.EsmFold2ExperimentalProcessorConfig]. The models are [`EsmFold2Model`][ofoldx.models.esmfold2.EsmFold2Model] and [`EsmFold2ExperimentalModel`][ofoldx.models.esmfold2.EsmFold2ExperimentalModel], the processors are [`EsmFold2Processor`][ofoldx.models.esmfold2.EsmFold2Processor] and [`EsmFold2ExperimentalProcessor`][ofoldx.models.esmfold2.EsmFold2ExperimentalProcessor], and the pipelines are [`EsmFold2Pipeline`][ofoldx.models.esmfold2.EsmFold2Pipeline], [`EsmFold2ExperimentalPipeline`][ofoldx.models.esmfold2.EsmFold2ExperimentalPipeline], and [`EsmFold2DesignPipeline`][ofoldx.models.esmfold2.EsmFold2DesignPipeline]. Raw tensors are carried by [`EsmFold2Input`][ofoldx.models.esmfold2.EsmFold2Input], [`EsmFold2SamplingOutput`][ofoldx.models.esmfold2.EsmFold2SamplingOutput], [`EsmFold2Output`][ofoldx.models.esmfold2.EsmFold2Output], [`EsmFold2ExperimentalOutput`][ofoldx.models.esmfold2.EsmFold2ExperimentalOutput], and [`EsmFold2ExperimentalSamplingOutput`][ofoldx.models.esmfold2.EsmFold2ExperimentalSamplingOutput]; binder design returns [`EsmFold2DesignResult`][ofoldx.models.esmfold2.EsmFold2DesignResult] with [`EsmFold2DesignCandidate`][ofoldx.models.esmfold2.EsmFold2DesignCandidate] records, [`EsmFold2DesignStep`][ofoldx.models.esmfold2.EsmFold2DesignStep] trajectory steps, and [`EsmFold2DesignPipelineInput`][ofoldx.models.esmfold2.EsmFold2DesignPipelineInput] / [`EsmFold2DesignPipelineOutput`][ofoldx.models.esmfold2.EsmFold2DesignPipelineOutput] pipeline values.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/esmfold2](https://huggingface.co/oteam/esmfold2)**: The full 48-block folding model with optional MSA conditioning.
- **[oteam/esmfold2-fast](https://huggingface.co/oteam/esmfold2-fast)**: The 24-block single-sequence folding model.
- **[oteam/esmfold2-experimental-fast](https://huggingface.co/oteam/esmfold2-experimental-fast)**: The experimental fast model used for binder sequence optimization.

### Model Specification

| Variant           | Folding Blocks | MSA | ESMC | Single Size | Pair Size | Atom Size | Token Size | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | -------------- | --- | ---- | ----------- | --------- | --------- | ---------- | ------------ | -------------- | ------------------ | --------- | -------- |
| ESMFold2          | 48             | yes | 6B   | 384         | 256       | 128       | 768        | 4            | 14             | 6579.881           | 51.208    | 25.591   |
| ESMFold2 Fast     | 24             | no  | 6B   | 384         | 256       | 128       | 768        | 4            | 14             | 6533.862           | —         | —        |
| Experimental      | 48             | yes | 6B   | 384         | 256       | 128       | 768        | 4            | 14             | 6577.468           | —         | —        |
| Experimental Fast | 24             | no  | 6B   | 384         | 256       | 128       | 768        | 4            | 14             | 6531.003           | —         | —        |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

Parameter counts include the frozen ESMC encoder.

### Links

- **Code**: [ofoldx.models.esmfold2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/esmfold2)
- **Paper**: [Language Modeling Materializes a World Model of Protein Biology](https://biohub.ai/papers/esm_protein.pdf)
- **Developed by**: Salvatore Candido, Thomas Hayes, Alexander Derry, Roshan Rao, Zeming Lin, Robert Verkuil, Bryan Z. Wu, Jin Sub Lee, Elise S. Bruguera, Jehan A. Keval, Mykhailo Kopylov, John E. Pak, Wesley Wu, Neil Thomas, Samson Mataraso, Alvin Hsu, Ashton C. Trotman-Grant, Kilian Fatras, Allan dos Santos Costa, Rohil Badkundri, Halil Ak&#305;n, Deniz Oktay, Jonathan Deaton, Elizabeth Montabana, Hrishita Sitwala, Yue Yu, Marius Wiggert, Dylan Alexander Carlin, Anthony W. Goering, Tomasz Blazejewski, McCullen Sandora, Michael Hla, Tina Z. Jia, Leon H. Kloker, Nicholas J. Sofroniew, Masatoshi Uehara, Jassi Pannu, Sharrol Bachas, Daniel S. Liu, Tom Sercu, and Alexander Rives
- **Model type**: ESMC-conditioned recurrent all-atom folding model with diffusion coordinate generation
- **Original Repository**: [Biohub/esm](https://github.com/Biohub/esm)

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
pipeline = ofoldx.pipeline("fold", model="oteam/esmfold2")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.
The standard and Fast models share the frozen [MultiMolecule ESMC-6B checkpoint](https://huggingface.co/multimolecule/esmc-6b); its exact revision is recorded in the model configuration and downloaded through the Hugging Face cache. Upstream ESMC token embeddings and masked-language-model head weights are expanded onto the 72 canonical classes of `ofoldx.data.tokenization.TOKENS` during conversion and repository loading.
Protein sequences are also accepted directly.

#### Binder Design

You can use this model directly with a pipeline for experimental binder sequence optimization:

```python
import ofoldx

pipeline = ofoldx.pipeline("design", model="oteam/esmfold2-experimental")
result = pipeline("MKTAYIAKQRQISFVKSHFSRQ", num_binder_residues=80, seed=1016)
```

The workflow optimizes binder sequences with gradients and ranks candidates using folding predictions.
It requires the full experimental repository, including when scaling critics are disabled.
Antibody designs are detected automatically unless `is_antibody` is specified.
Antibody detection and CDR scoring use ANARCI and require HMMER's `hmmscan` executable on `PATH`.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs. The model is [`EsmFold2Model`][ofoldx.models.esmfold2.EsmFold2Model], the processor is [`EsmFold2Processor`][ofoldx.models.esmfold2.EsmFold2Processor], and raw tensors are carried by [`EsmFold2Input`][ofoldx.models.esmfold2.EsmFold2Input], [`EsmFold2SamplingOutput`][ofoldx.models.esmfold2.EsmFold2SamplingOutput], and [`EsmFold2Output`][ofoldx.models.esmfold2.EsmFold2Output]. Checkpoint conversion is provided by `ofoldx.models.esmfold2.convert`, including `convert_esmfold2_checkpoint`, `convert_esmfold2_model`, and the experimental and design variants. Antibody helpers include [`is_antibody_sequence`][ofoldx.models.esmfold2.is_antibody_sequence], [`antibody_cdr_indices`][ofoldx.models.esmfold2.antibody_cdr_indices], and [`antibody_cdr_prompt`][ofoldx.models.esmfold2.antibody_cdr_prompt].

## Training Details

ESMFold2 is trained in three progressive stages with a frozen ESMC-6B language-model stem, diffusion-based atom coordinate generation, and supervised confidence heads.

### Training Data

ESMFold2 draws 30% of training samples from PDB structures and 70% from filtered AlphaFold Database predictions with mean pLDDT > 70; PDB structures were released before 30 September 2021.
Protein chains were clustered at 40% sequence identity (nucleic acids and short peptides under 10 residues at 100%, ligands by CCD), with filters removing structures above 9 Å resolution or 300 polymer chains, chains with Cα gaps above 10 Å, clashing chains, and excluded ligands.
The AFDB distillation set was filtered to mean pLDDT > 70, length 200–1,000 residues, and a Cα contact ratio above 0.5, then clustered at 70% and 40% identity, yielding approximately 8.8 million structures.
Crops combine contiguous, spatial, and spatial-interface strategies with weights 0.20/0.40/0.40 for multimers and 0.25/0.75/0 for monomer distillation.

The frozen ESMC 6B stem was pretrained on UniRef, MGnify, and JGI protein sequences clustered at 70% identity in two masked-language-modeling stages: 1 million steps at context length 512 (36% UniRef, 11% MGnify, 54% JGI) followed by 500,000 steps at context length 2,048 (63% UniRef, 6% MGnify, 31% JGI), with 15% token masking and a Warmup-Stable-Decay learning-rate schedule.

### Training Procedure

Training uses three stages with increasing context: stage 1 runs 50,000 steps at 384 tokens and 9,216 atoms with diffusion batch size 48, training the full model with diffusion MSE, smooth lDDT, distogram, and confidence losses; stage 2 runs 5,000 steps at 640 tokens and 15,360 atoms with batch size 32, disabling smooth lDDT and enabling the polymer–ligand bond loss; stage 3 runs 11,000 steps at 768 tokens and 18,432 atoms with batch size 32, freezing the main pair folding layers at EMA weights and training only the diffusion and confidence heads. ESMFold2-Fast uses 60,000, 5,000, and 10,000 steps for the three stages.
Diffusion MSE is computed against rigid-aligned ground-truth coordinates with per-atom weights of 1 for protein, 5 for nucleotides, and 10 for ligand atoms, weighted by `(σ² + σ_data²) / (σ · σ_data)²` with `σ_data = 16`; training noise is sampled from a log-normal distribution with `μ = −1.2` and `σ_std = 1.5`.
Smooth lDDT uses 15 Å cutoffs otherwise and 30 Å for nucleic-acid pairs.
The distogram loss uses 64 bins from 2–22 Å with weight `0.03`; the four confidence cross-entropy losses (all-atom pLDDT, PDE, resolved, and PAE) have weight `10⁻⁴` and are applied only to PDB structures with resolution ≤ 4.0 Å.
Total loss weights are `4.0` for structure, `0.03` for distogram, and `10⁻⁴` for confidence.
Optimization uses AdamW (`β1 = 0.9`, `β2 = 0.95`, `ε = 10⁻⁸`, weight decay `10⁻⁴`) with peak learning rate `1.8e-3`, 1,000-step warmup, and 0.95 decay every 50,000 steps in stages 1–2, followed by a fixed `1.0e-4` rate in stage 3.
ESMC weights are frozen in FP8 and the diffusion module trains in float32; inference uses EMA weights, noise scale `1.003`, step scale `1.5`, `γ0 = 0.8`, `γ_min = 1.0`, and a truncated schedule with `σ_max = 256` that reduces 100 nominal steps to 68.

## Citation

```bibtex
@misc{candido2026language,
  title = {Language Modeling Materializes a World Model of Protein Biology},
  author = {Candido, Salvatore and Hayes, Thomas and Derry, Alexander and others},
  year = {2026},
  doi = {10.64898/2026.06.03.729735},
  url = {https://biohub.ai/papers/esm_protein.pdf},
  note = {Preprint}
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

Please contact the authors of the [ESMFold2 paper](https://biohub.ai/papers/esm_protein.pdf) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream ESMFold2 source code and model weights are distributed by Chan Zuckerberg Biohub through [Biohub/esm](https://github.com/Biohub/esm) at commit `0e49787c701f63416d39b0007a2ee4269e740620` under the MIT License. The OFoldX implementation is an original reimplementation in the OFoldX model interface rather than a copy of the upstream source.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.esmfold2.EsmFold2Config]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2Config
[ofoldx.models.esmfold2.EsmFold2DesignCandidate]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2DesignCandidate
[ofoldx.models.esmfold2.EsmFold2DesignPipeline]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2DesignPipeline
[ofoldx.models.esmfold2.EsmFold2DesignPipelineInput]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2DesignPipelineInput
[ofoldx.models.esmfold2.EsmFold2DesignPipelineOutput]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2DesignPipelineOutput
[ofoldx.models.esmfold2.EsmFold2DesignResult]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2DesignResult
[ofoldx.models.esmfold2.EsmFold2DesignStep]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2DesignStep
[ofoldx.models.esmfold2.EsmFold2ExperimentalConfig]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ExperimentalConfig
[ofoldx.models.esmfold2.EsmFold2ExperimentalModel]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ExperimentalModel
[ofoldx.models.esmfold2.EsmFold2ExperimentalOutput]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ExperimentalOutput
[ofoldx.models.esmfold2.EsmFold2ExperimentalPipeline]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ExperimentalPipeline
[ofoldx.models.esmfold2.EsmFold2ExperimentalProcessor]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ExperimentalProcessor
[ofoldx.models.esmfold2.EsmFold2ExperimentalProcessorConfig]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ExperimentalProcessorConfig
[ofoldx.models.esmfold2.EsmFold2ExperimentalSamplingOutput]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ExperimentalSamplingOutput
[ofoldx.models.esmfold2.EsmFold2Input]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2Input
[ofoldx.models.esmfold2.EsmFold2Model]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2Model
[ofoldx.models.esmfold2.EsmFold2Output]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2Output
[ofoldx.models.esmfold2.EsmFold2Pipeline]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2Pipeline
[ofoldx.models.esmfold2.EsmFold2Processor]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2Processor
[ofoldx.models.esmfold2.EsmFold2ProcessorConfig]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ProcessorConfig
[ofoldx.models.esmfold2.EsmFold2SamplingOutput]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2SamplingOutput
[ofoldx.models.esmfold2.antibody_cdr_indices]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.antibody_cdr_indices
[ofoldx.models.esmfold2.antibody_cdr_prompt]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.antibody_cdr_prompt
[ofoldx.models.esmfold2.is_antibody_sequence]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.is_antibody_sequence
