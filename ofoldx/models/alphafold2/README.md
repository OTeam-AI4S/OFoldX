---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# AlphaFold 2

Pre-trained model for protein structure prediction from amino-acid sequences, multiple-sequence alignments, and optional structural templates.

## Disclaimer

This is an UNOFFICIAL implementation of the [Highly accurate protein structure prediction with AlphaFold](https://doi.org/10.1038/s41586-021-03819-2) by John Jumper, et al.

The OFFICIAL repository of AlphaFold 2 is at [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold).

**The team releasing AlphaFold 2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

AlphaFold 2 jointly updates MSA and residue-pair representations with an Evoformer, then uses an invariant-point-attention structure module to predict backbone frames, side-chain angles, atomic coordinates, and confidence.
AlphaFold-Multimer extends the model with paired MSAs and chain-relative features for protein complexes.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/alphafold2](https://huggingface.co/oteam/alphafold2)**: Monomer structure prediction with pLDDT confidence.
- **[oteam/alphafold2-ptm](https://huggingface.co/oteam/alphafold2-ptm)**: Monomer prediction with PAE and pTM confidence.
- **[oteam/alphafold2-multimer](https://huggingface.co/oteam/alphafold2-multimer)**: Multi-chain protein complex prediction.

### Model Specification

| Variant     | Evoformer Blocks | Extra-MSA Blocks | Structure Blocks | MSA Size | Pair Size | Single Size | Trunk Passes | Num Parameters (M) |
| ----------- | ---------------- | ---------------- | ---------------- | -------- | --------- | ----------- | ------------ | ------------------ |
| Monomer     | 48               | 4                | 8                | 256      | 128       | 384         | 4            | 93.315             |
| Monomer pTM | 48               | 4                | 8                | 256      | 128       | 384         | 4            | 93.323             |
| Multimer    | 48               | 4                | 8                | 256      | 128       | 384         | 21           | 93.310             |

The table describes `model_1`, `model_1_ptm`, and `model_1_multimer_v3`.
Trunk passes include the initial pass.
Multimer can stop early when the predicted structure converges.

### Links

- **Code**: [ofoldx.models.alphafold2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/alphafold2)
- **Paper**: [Highly accurate protein structure prediction with AlphaFold](https://doi.org/10.1038/s41586-021-03819-2), [Protein complex prediction with AlphaFold-Multimer](https://doi.org/10.1101/2021.10.04.463034), [Improving de novo protein binder design with deep learning](https://doi.org/10.1038/s41467-023-38328-5) (initial guess)
- **Developed by**: John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, Kathryn Tunyasuvunakool, Russ Bates, Augustin Žídek, Anna Potapenko, Alex Bridgland, Clemens Meyer, Simon A. A. Kohl, Andrew J. Ballard, Andrew Cowie, Bernardino Romera-Paredes, Stanislav Nikolov, Rishub Jain, Jonas Adler, Trevor Back, Stig Petersen, David Reiman, Ellen Clancy, Michal Zielinski, Martin Steinegger, Michalina Pacholska, Tamas Berghammer, Sebastian Bodenstein, David Silver, Oriol Vinyals, Andrew W. Senior, Koray Kavukcuoglu, Pushmeet Kohli, and Demis Hassabis
- **Model type**: MSA- and template-conditioned protein structure predictor with an Evoformer trunk and invariant-point-attention structure module
- **Original Repository**: [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

You can use this model directly with a pipeline for protein structure prediction:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("input.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/alphafold2")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.
The `templates` argument requires a checkpoint with a template module.

### Downstream Use

#### CASP14 Ensemble

You can use the five-model ensemble to rank predictions and optionally relax the best structure:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("input.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/alphafold2-casp14")
result = pipeline(structure, num_samples=1, models_to_relax="best", platform="CPU", seed=1016)
best = result.best
```

The pipeline ranks its [`AlphaFold2Casp14Prediction`][ofoldx.models.alphafold2.AlphaFold2Casp14Prediction] records by mean pLDDT.
Supplied templates condition the ensemble members that have a template module.
Amber relaxation requires a standard linear protein monomer, [OpenMM](https://docs.openmm.org/latest/userguide/application/01_getting_started.html), and [PDBFixer](https://github.com/openmm/pdbfixer).

#### Initial-Guess Evaluation

You can evaluate a sequence-assigned target-binder complex using its existing coordinates as the initial guess:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("target_binder.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/alphafold2-initial-guess")
result = pipeline(structure, binder_instance_id="binder", num_recycles=4, seed=1016)
```

The input must contain the named binder instance.
The supplied complex coordinates are used for the first recycling pass.

## Training Details

AlphaFold 2 is trained for protein structure prediction with structural and masked-MSA objectives.

### Training Data

AlphaFold 2 was trained on protein structures from the [PDB](https://www.rcsb.org/), supplemented by self-distillation.
The CASP14 models used structures released through 30 April 2018.
Its sequence alignments use UniRef90, BFD, Uniclust30, and MGnify.
AlphaFold-Multimer was trained on protein complexes.

### Training Procedure

AlphaFold 2 was trained with a frame-aligned structure loss and auxiliary objectives, then fine-tuned on longer sequence crops.
The pTM variants were fine-tuned with a predicted-aligned-error head; AlphaFold-Multimer adds paired MSAs and interface confidence prediction.

## Citation

```bibtex
@article{jumper2021highly,
  author = {Jumper, John and Evans, Richard and Pritzel, Alexander and others},
  title = {Highly accurate protein structure prediction with AlphaFold},
  journal = {Nature},
  volume = {596},
  pages = {583--589},
  year = {2021},
  doi = {10.1038/s41586-021-03819-2}
}
```

For AlphaFold-Multimer predictions and initial-guess evaluation, cite the corresponding work:

```bibtex
@article{evans2021alphafoldmultimer,
  author = {Evans, Richard and O'Neill, Michael and Pritzel, Alexander and others},
  title = {Protein complex prediction with AlphaFold-Multimer},
  journal = {bioRxiv},
  year = {2021},
  doi = {10.1101/2021.10.04.463034}
}

@article{bennett2023improving,
  author = {Bennett, Nathaniel R. and Coventry, Brian and Goreshnik, Inna and others},
  title = {Improving de novo protein binder design with deep learning},
  journal = {Nature Communications},
  volume = {14},
  pages = {2625},
  year = {2023},
  doi = {10.1038/s41467-023-38328-5}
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

Please contact the authors of the [AlphaFold 2 paper](https://doi.org/10.1038/s41586-021-03819-2) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.alphafold2.AlphaFold2Casp14Prediction]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Casp14Prediction
