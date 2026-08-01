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

# Boltz-1

Pre-trained model for all-atom structure prediction of biomolecular complexes.

## Disclaimer

This is an UNOFFICIAL implementation of Boltz-1, as described in [Boltz-1: Democratizing Biomolecular Interaction Modeling](https://doi.org/10.1101/2024.11.19.624167) by Jeremy Wohlwend, Gabriele Corso, Saro Passaro, and Noah Getz.

The OFFICIAL repository of Boltz-1 is at [jwohlwend/boltz](https://github.com/jwohlwend/boltz).

**The team releasing Boltz-1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

Boltz-1 uses an MSA module, a recycled Pairformer trunk, and EDM coordinate diffusion for all-atom structure prediction.
The MSA module and trunk refine atom and token features.
A dedicated confidence module predicts pLDDT, PAE, PDE, and resolved probabilities, from which pTM, ipTM, and ranking scores are derived.
The model also supports pocket conditioning and Boltz-1x sampling-time steering.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/boltz1](https://huggingface.co/oteam/boltz1)**: All-atom biomolecular structure prediction model.

### Model Specification

| Pairformer Blocks | MSA Blocks | Denoiser Blocks | Confidence Blocks | Single Size | Pair Size | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | ---------- | --------------- | ----------------- | ----------- | --------- | ------------ | -------------- | ------------------ | --------- | -------- |
| 48                | 4          | 24              | 48                | 384         | 128       | 4            | 200            | 592.221            | 3.458     | 1.725    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.boltz1](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/boltz1)
- **Paper**: [Boltz-1: Democratizing Biomolecular Interaction Modeling](https://doi.org/10.1101/2024.11.19.624167)
- **Developed by**: Jeremy Wohlwend, Gabriele Corso, Saro Passaro, Noah Getz, Mateo Reveiz, Ken Leidal, Wojtek Swiderski, Liam Atkinson, Tally Portnoi, Itamar Chinn, Jacob Silterra, Tommi Jaakkola, and Regina Barzilay
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with EDM coordinate diffusion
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
pipeline = ofoldx.pipeline("fold", model="oteam/boltz1")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.

The `representations` method returns a [`Boltz1Representations`][ofoldx.models.boltz1.Boltz1Representations] record.
The pipeline's `pocket` argument accepts a [`Boltz1Pocket`][ofoldx.models.boltz1.Boltz1Pocket] record.

### Downstream Use

#### Physical Guidance

Boltz-1x supports physical-potential and Feynman–Kac guidance during sampling.
Set `use_potentials=True` in the pipeline call to enable it.

## Training Details

Boltz-1 trains a structure model with EDM coordinate denoising and a distogram objective, then trains the confidence model separately from the structure model.

### Training Data

Boltz-1 uses PDB structures released before 30 September 2021 with resolution 9 Å or better, parsed as Biological Assembly 1 and cleaned with the AlphaFold 3 filtering rules.
It also uses approximately 270,000 structures from the OpenFold self-distillation dataset together with their MSAs.
PDB MSAs were built with ColabFold/MMseqs2 (UniRef30 2302 and ColabFold EnvDB 202108), taxonomy labels were assigned for MSA pairing, and ligand conformers were generated from the CCD with RDKit ETKDGv3.

### Training Procedure

The structure model was trained for 68,000 steps with batch size 128.
The first 53,000 steps used crops of 384 tokens and 3,456 atoms with an equal mixture of PDB and OpenFold distillation data; the final 15,000 steps used PDB data only with crops of 512 tokens and 4,608 atoms.
The denoising objective follows EDM with loss weighting `(t² + σ_data²) / (t · σ_data)²` and `σ_data = 16`, and a distogram cross-entropy loss is applied alongside coordinate denoising.
During inference, a Kabsch alignment is applied between the noisy and denoised structures before each diffusion interpolation step.

The confidence model is trained separately: its trunk components are initialized from the final trunk exponential-moving-average weights, and it combines diffusion-trajectory activations, trunk features, and the predicted coordinate distogram to predict pLDDT, PDE, resolved probabilities, and PAE.
Its training objective sums pLDDT, PDE, and resolved losses with a PAE term, and pTM, ipTM, and ranking scores are derived from the confidence outputs.
The composite objective is exposed as [`Boltz1Loss`][ofoldx.models.boltz1.Boltz1Loss] and [`boltz1_loss`][ofoldx.models.boltz1.boltz1_loss].

## Citation

```bibtex
@article{wohlwend2024boltz1,
  author = {Wohlwend, Jeremy and Corso, Gabriele and Passaro, Saro and others},
  title = {Boltz-1: Democratizing Biomolecular Interaction Modeling},
  year = {2024},
  doi = {10.1101/2024.11.19.624167},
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

Please contact the authors of the [Boltz-1 paper](https://doi.org/10.1101/2024.11.19.624167) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.boltz1.Boltz1Loss]: https://ofoldx.valtech.ai/models/boltz1/#ofoldx.models.boltz1.Boltz1Loss
[ofoldx.models.boltz1.Boltz1Pocket]: https://ofoldx.valtech.ai/models/boltz1/#ofoldx.models.boltz1.Boltz1Pocket
[ofoldx.models.boltz1.Boltz1Representations]: https://ofoldx.valtech.ai/models/boltz1/#ofoldx.models.boltz1.Boltz1Representations
[ofoldx.models.boltz1.boltz1_loss]: https://ofoldx.valtech.ai/models/boltz1/#ofoldx.models.boltz1.boltz1_loss
