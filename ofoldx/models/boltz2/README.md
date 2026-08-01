---
tags:
  - Biology
  - Protein
  - RNA
  - DNA
  - Structure Prediction
  - Binding Affinity
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# Boltz-2

Pre-trained model for all-atom structure prediction and protein–ligand binding affinity prediction.

## Disclaimer

This is an UNOFFICIAL implementation of Boltz-2, as described in [Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction](https://doi.org/10.1101/2025.06.14.659707) by Saro Passaro, Gabriele Corso, Jeremy Wohlwend, Mateo Reveiz, and Stephan Thaler.

The OFFICIAL repository of Boltz-2 is at [jwohlwend/boltz](https://github.com/jwohlwend/boltz).

**The team releasing Boltz-2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

Boltz-2 uses atom attention, template and MSA encoders, a recycled Pairformer trunk, and EDM coordinate diffusion for all-atom structure prediction.
A separate affinity model adds pairwise affinity heads.
Its two-stage affinity workflow first predicts and ranks structures, then resamples and scores the selected complex.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/boltz2](https://huggingface.co/oteam/boltz2)**: All-atom structure prediction model.
- **[oteam/boltz2-affinity](https://huggingface.co/oteam/boltz2-affinity)**: Two-stage protein–ligand binding affinity prediction workflow.

### Model Specification

| Model           | Pairformer Blocks | Template Blocks | Confidence Blocks | Affinity Blocks | Single Size | Pair Size | Trunk Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| --------------- | ----------------- | --------------- | ----------------- | --------------- | ----------- | --------- | ------------ | ------------------ | --------- | -------- |
| Structure       | 64                | 2               | 8                 | none            | 384         | 128       | 4            | 506.762            | 3.512     | 1.751    |
| Affinity scorer | 64                | 0               | 8                 | 8 + 4           | 384         | 128       | 6            | 515.088            | —         | —        |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.boltz2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/boltz2)
- **Paper**: [Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction](https://doi.org/10.1101/2025.06.14.659707)
- **Developed by**: Saro Passaro, Gabriele Corso, Jeremy Wohlwend, Mateo Reveiz, Stephan Thaler, Vignesh Ram Somnath, Noah Getz, Tally Portnoi, Julien Roy, Hannes Stark, David Kwabi-Addo, Dominique Beaini, Tommi Jaakkola, and Regina Barzilay
- **Model type**: Pairformer-based all-atom structure predictor with two-stage protein-ligand affinity scoring
- **Original Repository**: [jwohlwend/boltz](https://github.com/jwohlwend/boltz)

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
pipeline = ofoldx.pipeline("fold", model="oteam/boltz2")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

The `representations` method returns a [`Boltz2Representations`][ofoldx.models.boltz2.Boltz2Representations] record.
The pipeline's `contacts` and `pockets` arguments accept [`Boltz2Contact`][ofoldx.models.boltz2.Boltz2Contact] and [`Boltz2Pocket`][ofoldx.models.boltz2.Boltz2Pocket] records, respectively.
The `templates` argument also accepts [`Boltz2Template`][ofoldx.models.boltz2.Boltz2Template] records.

#### Binding Affinity Prediction

You can use this model directly with a pipeline for binding affinity prediction on a protein–ligand complex:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("complex.cif")
pipeline = ofoldx.pipeline("score", model="oteam/boltz2-affinity")
result = pipeline(structure, seed=1016)
```

The pipeline selects the highest-confidence folded structure, then resamples and scores it with its affinity model.
The result contains the ranked folding predictions, the selected structure returned by the affinity pass, and its scores.

### Downstream Use

#### Physical Guidance

Boltz-2 supports physical-potential and Feynman–Kac guidance during sampling.
Set `use_potentials=True` in the pipeline call to enable it.

## Training Details

Boltz-2 is trained for biomolecular structure prediction, confidence estimation, and protein–ligand binding affinity prediction in three phases.

### Training Data

Structure training uses PDB structures released before 1 June 2023, parsed as Biological Assembly 1 with NMR models treated as separate conformers, up to 10 CCD ligand conformers, and AlphaFold 3-style filters; PDB B-factors, templates, and MSAs are included.
Boltz-2 also uses molecular-dynamics ensembles from MISATO (11,235 systems), ATLAS (1,284 proteins), and mdCATH (5,270 systems), plus distillation data: about 5 million AlphaFold Database monomers with global lDDT ≥ 0.5 and Boltz-1 predictions for RNA, protein–DNA, RNA–ligand, protein–ligand, TCR–pMHC, and MHC–peptide systems.
Sampling upweights antibody and TCR interfaces and interfaces resembling SARS-CoV-2 Mpro.

Affinity training combines continuous measurements (Ki, Kd, IC50, AC50, EC50, and XC50) from ChEMBL, BindingDB, and PubChem small assays with binary labels from PubChem HTS, CeMM fragments, and MIDAS metabolites, plus synthetic decoys.
Examples with predicted ipTM below 0.75 are filtered out; training also uses activity-cliff-aware assay sampling and a single affinity head across measurement types.

### Training Procedure

Structure training extends Boltz-1 in four stages: stage 1 uses crop size 384 tokens, learning rate `1e-3`, and 88,000 steps without MD data; stage 2 uses crop 512, learning rate `5e-4`, and 4,000 steps with MD and Boltz-1 distillation; stage 3 uses crop 640, learning rate `5e-4`, and 4,000 steps with MD and distillation; and stage 4 uses crop 768, learning rate `5e-4`, and 1,000 steps on PDB data only.
Ensembles are supervised with an aggregated distogram using weighted multi-class cross-entropy, while coordinate denoising samples one conformer per iteration; a B-factor head is trained on the trunk single representation with weight `1e-3`.
MSA sequences are sampled randomly from the top 16,000 hits, all MSAs are dropped in 5% of iterations, and diffusion uses `σ_min = 0.0001`, `ρ = 7`, `γ0 = 0.8`, `γ_min = 1.0`, `noise_scale = 1.003`, `step_scale = 1.5`, and training diffusion multiplicity 32 (maximum 8,192 MSA sequences, template pairwise dimension 64, and 2 template blocks).

The confidence model is trained in a single stage with crop size 512 on PDB data only, sampling 20, 50, or 200 inference steps and step scales from 1.0 to 1.5 per iteration.
The composite structure and confidence objective is exposed as [`Boltz2Loss`][ofoldx.models.boltz2.Boltz2Loss] and [`boltz2_loss`][ofoldx.models.boltz2.boltz2_loss].
Affinity training runs after structure and confidence training with gradients detached from the structure trunk: binding pockets are precomputed and cropped to at most 256 tokens (at most 200 protein tokens), trunk features are precomputed, and batches of five same-assay examples are built with assay sampling weighted by affinity interquartile range for regression or one binder plus four decoys for binary classification.
Because affinity supervision requires experimental binding labels rather than coordinate truth, `boltz2_affinity` does not register a default coordinate-training spec.
Continuous affinity is supervised with Huber loss (`δ = 0.5`) on absolute values (weight 0.1) and within-assay pairwise differences (weight 0.9), with censoring for inequality-qualified labels; binary binding uses focal loss (`γ = 1`) with a balancing coefficient.

## Citation

```bibtex
@article{passaro2025boltz2,
  author = {Passaro, Saro and Corso, Gabriele and Wohlwend, Jeremy and others},
  title = {Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction},
  year = {2025},
  doi = {10.1101/2025.06.14.659707},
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

Please contact the authors of the [Boltz-2 paper](https://doi.org/10.1101/2025.06.14.659707) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.boltz2.Boltz2Contact]: https://ofoldx.valtech.ai/models/boltz2/#ofoldx.models.boltz2.Boltz2Contact
[ofoldx.models.boltz2.Boltz2Loss]: https://ofoldx.valtech.ai/models/boltz2/#ofoldx.models.boltz2.Boltz2Loss
[ofoldx.models.boltz2.Boltz2Pocket]: https://ofoldx.valtech.ai/models/boltz2/#ofoldx.models.boltz2.Boltz2Pocket
[ofoldx.models.boltz2.Boltz2Representations]: https://ofoldx.valtech.ai/models/boltz2/#ofoldx.models.boltz2.Boltz2Representations
[ofoldx.models.boltz2.Boltz2Template]: https://ofoldx.valtech.ai/models/boltz2/#ofoldx.models.boltz2.Boltz2Template
[ofoldx.models.boltz2.boltz2_loss]: https://ofoldx.valtech.ai/models/boltz2/#ofoldx.models.boltz2.boltz2_loss
