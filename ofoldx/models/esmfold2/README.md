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

This is an UNOFFICIAL implementation of ESMFold2, as described in [Language Modeling Materializes a World Model of Protein Biology](https://biohub.ai/papers/esm_protein.pdf) by Salvatore Candido, Thomas Hayes, Alexander Derry, Roshan Rao, and Zeming Lin.

The OFFICIAL repository of ESMFold2 is at [Biohub/esm](https://github.com/Biohub/esm).

**The team releasing ESMFold2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

ESMFold2 uses a frozen ESMC language model to supply sequence representations to a recurrent folding trunk.
A diffusion head generates atomic coordinates, and distogram and confidence heads score the prediction.
Supported checkpoints also accept protein MSA evidence, and experimental variants expose differentiable inversion for protein binder sequence design.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/esmfold2](https://huggingface.co/oteam/esmfold2)**: The full 48-block folding model with optional MSA conditioning.
- **[oteam/esmfold2-fast](https://huggingface.co/oteam/esmfold2-fast)**: The 24-block single-sequence folding model.
- **[oteam/esmfold2-experimental](https://huggingface.co/oteam/esmfold2-experimental)**: Composite binder design workflow bundling the experimental folding model and scaling critics.
- **[oteam/esmfold2-experimental-fast](https://huggingface.co/oteam/esmfold2-experimental-fast)**: The experimental fast model used for binder sequence optimization.
- Intermediate scaling critics: `oteam/esmfold2-experimental-fast-base300m-step{250k,500k,750k,1000k,1500k}` and `oteam/esmfold2-experimental-fast-base600m-step{250k,500k,750k,1000k,1500k}`.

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
The standard and Fast models share the frozen [MultiMolecule ESMC-6B checkpoint](https://huggingface.co/multimolecule/esmc-6b), downloaded through the Hugging Face cache.
Protein sequences are also accepted directly.

#### Binder Design

You can use this model directly with a pipeline for experimental binder sequence optimization:

```python
import ofoldx

pipeline = ofoldx.pipeline("design", model="oteam/esmfold2-experimental")
result = pipeline("MKTAYIAKQRQISFVKSHFSRQ", num_binder_residues=80, seed=1016)
```

The workflow optimizes binder sequences with gradients and ranks candidates using folding predictions.
Antibody detection and CDR scoring use ANARCI and require HMMER's `hmmscan` executable on `PATH`.

## Training Details

ESMFold2 is trained in three progressive stages with a frozen ESMC-6B language-model stem, diffusion-based atom coordinate generation, and supervised confidence heads.

### Training Data

ESMFold2 draws 30% of training samples from PDB structures released before 30 September 2021 and 70% from filtered AlphaFold Database predictions with mean pLDDT > 70 (approximately 8.8 million structures after filtering and clustering).
The frozen ESMC 6B stem was pretrained on UniRef, MGnify, and JGI protein sequences clustered at 70% identity in two masked-language-modeling stages (1M steps at length 512 and 500k steps at length 2,048).

### Training Procedure

Training uses three stages with increasing context: 50,000 steps at 384 tokens, 5,000 steps at 640 tokens, and 11,000 steps at 768 tokens (freezing the pair trunk in stage 3); ESMFold2-Fast uses 60,000, 5,000, and 10,000 steps.
Total loss weights are `4.0` for structure, `0.03` for distogram, and `10⁻⁴` for confidence, optimized with AdamW (`β1 = 0.9`, `β2 = 0.95`, `ε = 10⁻⁸`, weight decay `10⁻⁴`).
Inference uses EMA weights, noise scale `1.003`, step scale `1.5`, `γ0 = 0.8`, `γ_min = 1.0`, and a truncated schedule with `σ_max = 256`.
Training objectives are exposed as [`EsmFold2Loss`][ofoldx.models.esmfold2.EsmFold2Loss], [`esmfold2_loss`][ofoldx.models.esmfold2.esmfold2_loss], [`EsmFold2ExperimentalLoss`][ofoldx.models.esmfold2.EsmFold2ExperimentalLoss], [`esmfold2_experimental_loss`][ofoldx.models.esmfold2.esmfold2_experimental_loss], and [`EsmFold2StructureTarget`][ofoldx.models.esmfold2.EsmFold2StructureTarget].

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

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.esmfold2.EsmFold2ExperimentalLoss]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2ExperimentalLoss
[ofoldx.models.esmfold2.EsmFold2Loss]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2Loss
[ofoldx.models.esmfold2.EsmFold2StructureTarget]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.EsmFold2StructureTarget
[ofoldx.models.esmfold2.esmfold2_experimental_loss]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.esmfold2_experimental_loss
[ofoldx.models.esmfold2.esmfold2_loss]: https://ofoldx.valtech.ai/models/esmfold2/#ofoldx.models.esmfold2.esmfold2_loss
