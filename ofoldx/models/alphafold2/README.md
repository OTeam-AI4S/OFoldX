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

This is an UNOFFICIAL implementation of AlphaFold 2, as described in [Highly accurate protein structure prediction with AlphaFold](https://doi.org/10.1038/s41586-021-03819-2) by John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, Kathryn Tunyasuvunakool, Russ Bates, Augustin &#381;&#237;dek, Anna Potapenko, Alex Bridgland, Clemens Meyer, Simon A. A. Kohl, Andrew J. Ballard, Andrew Cowie, Bernardino Romera-Paredes, Stanislav Nikolov, Rishub Jain, and Demis Hassabis.

The OFFICIAL repository of AlphaFold 2 is at [google-deepmind/alphafold](https://github.com/google-deepmind/alphafold).

**The team releasing AlphaFold 2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

AlphaFold 2 jointly updates MSA and residue-pair representations with an Evoformer, then uses an invariant-point-attention structure module to predict backbone frames, side-chain angles, atomic coordinates, and confidence.
AlphaFold-Multimer extends the model with paired MSAs and chain-relative features for protein complexes.

Architecture and preparation defaults are defined by [`AlphaFold2Config`][ofoldx.models.alphafold2.AlphaFold2Config], [`AlphaFold2MultimerConfig`][ofoldx.models.alphafold2.AlphaFold2MultimerConfig], [`AlphaFold2ProcessorConfig`][ofoldx.models.alphafold2.AlphaFold2ProcessorConfig], and [`AlphaFold2MultimerProcessorConfig`][ofoldx.models.alphafold2.AlphaFold2MultimerProcessorConfig]. The model, processor, and pipeline are [`AlphaFold2Model`][ofoldx.models.alphafold2.AlphaFold2Model], [`AlphaFold2Processor`][ofoldx.models.alphafold2.AlphaFold2Processor], and [`AlphaFold2Pipeline`][ofoldx.models.alphafold2.AlphaFold2Pipeline], with [`AlphaFold2MultimerModel`][ofoldx.models.alphafold2.AlphaFold2MultimerModel], [`AlphaFold2MultimerProcessor`][ofoldx.models.alphafold2.AlphaFold2MultimerProcessor], and [`AlphaFold2MultimerPipeline`][ofoldx.models.alphafold2.AlphaFold2MultimerPipeline] for complexes and [`AlphaFold2InitialGuessModel`][ofoldx.models.alphafold2.AlphaFold2InitialGuessModel], [`AlphaFold2InitialGuessProcessor`][ofoldx.models.alphafold2.AlphaFold2InitialGuessProcessor], and [`AlphaFold2InitialGuessPipeline`][ofoldx.models.alphafold2.AlphaFold2InitialGuessPipeline] for initial-guess evaluation. Raw tensors are carried by [`AlphaFold2Input`][ofoldx.models.alphafold2.AlphaFold2Input], [`AlphaFold2MultimerInput`][ofoldx.models.alphafold2.AlphaFold2MultimerInput], [`AlphaFold2InitialGuessInput`][ofoldx.models.alphafold2.AlphaFold2InitialGuessInput], and [`AlphaFold2Output`][ofoldx.models.alphafold2.AlphaFold2Output]. Structure training uses [`AlphaFold2Loss`][ofoldx.models.alphafold2.AlphaFold2Loss], [`alphafold2_loss`][ofoldx.models.alphafold2.alphafold2_loss], and [`AlphaFold2StructureTarget`][ofoldx.models.alphafold2.AlphaFold2StructureTarget] (following AlphaFold 2 Supplement 1.9 and OpenFold `openfold/utils/loss.py`, Apache-2.0); masked-MSA-only training remains available via [`AlphaFold2MaskedMsaLoss`][ofoldx.models.alphafold2.AlphaFold2MaskedMsaLoss].

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/alphafold2](https://huggingface.co/oteam/alphafold2)**: Monomer structure prediction with pLDDT confidence.
- **[oteam/alphafold2-ptm](https://huggingface.co/oteam/alphafold2-ptm)**: Monomer prediction with PAE and pTM confidence.
- **[oteam/alphafold2-multimer](https://huggingface.co/oteam/alphafold2-multimer)**: Multi-chain protein complex prediction.

### Model Specification

| Variant     | Evoformer Blocks | Extra-MSA Blocks | Structure Blocks | MSA Size | Pair Size | Single Size | Trunk Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------- | ---------------- | ---------------- | ---------------- | -------- | --------- | ----------- | ------------ | ------------------ | --------- | -------- |
| Monomer     | 48               | 4                | 8                | 256      | 128       | 384         | 4            | 93.315             | —         | —        |
| Monomer pTM | 48               | 4                | 8                | 256      | 128       | 384         | 4            | 93.323             | 1.654     | 0.823    |
| Multimer    | 48               | 4                | 8                | 256      | 128       | 384         | 21           | 93.310             | —         | —        |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.
The table describes `model_1`, `model_1_ptm`, and `model_1_multimer_v3`.
Trunk passes include the initial pass.
Multimer can stop early when the predicted structure converges.

### Links

- **Code**: [ofoldx.models.alphafold2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/alphafold2)
- **Paper**: [Highly accurate protein structure prediction with AlphaFold](https://doi.org/10.1038/s41586-021-03819-2), [Protein complex prediction with AlphaFold-Multimer](https://doi.org/10.1101/2021.10.04.463034), [Improving de novo protein binder design with deep learning](https://doi.org/10.1038/s41467-023-38328-5) (initial guess)
- **Developed by**: John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, Kathryn Tunyasuvunakool, Russ Bates, Augustin &#381;&#237;dek, Anna Potapenko, Alex Bridgland, Clemens Meyer, Simon A. A. Kohl, Andrew J. Ballard, Andrew Cowie, Bernardino Romera-Paredes, Stanislav Nikolov, Rishub Jain, Jonas Adler, Trevor Back, Stig Petersen, David Reiman, Ellen Clancy, Michal Zielinski, Martin Steinegger, Michalina Pacholska, Tamas Berghammer, Sebastian Bodenstein, David Silver, Oriol Vinyals, Andrew W. Senior, Koray Kavukcuoglu, Pushmeet Kohli, and Demis Hassabis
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

The pipeline ranks its [`AlphaFold2Casp14Prediction`][ofoldx.models.alphafold2.AlphaFold2Casp14Prediction] records by mean pLDDT; the ensemble is exposed as [`AlphaFold2Casp14Pipeline`][ofoldx.models.alphafold2.AlphaFold2Casp14Pipeline] with [`AlphaFold2Casp14Result`][ofoldx.models.alphafold2.AlphaFold2Casp14Result] results.
Supplied templates condition the ensemble members that have a template module.
Amber relaxation is available through [`AlphaFold2AmberRelaxation`][ofoldx.models.alphafold2.AlphaFold2AmberRelaxation], [`AlphaFold2RelaxationResult`][ofoldx.models.alphafold2.AlphaFold2RelaxationResult], and [`alphafold2_structural_violations`][ofoldx.models.alphafold2.alphafold2_structural_violations]. It requires a standard linear protein monomer, [OpenMM](https://docs.openmm.org/latest/userguide/application/01_getting_started.html), and [PDBFixer](https://github.com/openmm/pdbfixer).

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
The supplied complex coordinates are used for the first recycling pass through [`AlphaFold2InitialGuessPipeline`][ofoldx.models.alphafold2.AlphaFold2InitialGuessPipeline], [`AlphaFold2InitialGuessModel`][ofoldx.models.alphafold2.AlphaFold2InitialGuessModel], and [`AlphaFold2InitialGuessInput`][ofoldx.models.alphafold2.AlphaFold2InitialGuessInput].

## Training Details

AlphaFold 2 is trained for protein structure prediction with structural, distogram, confidence, and masked-MSA objectives.

### Training Data

AlphaFold 2 was trained on structures from the [PDB](https://www.rcsb.org/) with a maximum release date of 30 April 2018, with chains sampled in inverse proportion to 40% sequence-identity cluster size. Training examples were randomly cropped to 256 residues and assembled into batches of 128.
The model uses MSAs from UniRef90, BFD, Uniclust30, and MGnify, and templates from PDB70 where available. An initial model trained on PDB data was used to predict structures for 355,993 Uniclust30 sequences; the final model was trained on a mixture containing 75% of these self-distillation predictions, with subsampled MSAs, and 25% clustered PDB examples.
AlphaFold-Multimer was trained on protein complexes from PDB structures with the same 30 April 2018 release cutoff, with an additional MGnify-based self-distillation set of about 13 million sequences filtered to clusters with more than 10 sequences.

### Training Procedure

AlphaFold 2 was trained on 128 TPU v3 cores with batch size 128, first on 256-residue crops for about 10 million samples over roughly one week, then fine-tuned on 384-residue crops with a larger MSA stack, more extra sequences, and a lower learning rate for about four additional days. Training combines a frame-aligned point error (FAPE) loss with auxiliary distogram, masked-MSA (BERT-style), pLDDT, side-chain, and, during fine-tuning, structural-violation losses; five models were trained with different random seeds and template settings. The pTM variants were fine-tuned after CASP14 with a predicted TM-score objective. The initial-guess variant applies the released `model_1_ptm` weights with input coordinates supplied on the first recycling pass rather than training a separate model.
AlphaFold-Multimer crops complexes to 384 residues, adds paired MSAs and chain-relative pair features, clamps intra-chain FAPE at 10 Å while leaving inter-chain FAPE unclamped, and adds an interface pTM (ipTM) confidence head. It was trained for about two weeks on 128 TPU v3 cores, followed by two short fine-tuning stages, and can stop early when the predicted structure converges.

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

[ofoldx.models.alphafold2.AlphaFold2AmberRelaxation]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2AmberRelaxation
[ofoldx.models.alphafold2.AlphaFold2Casp14Pipeline]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Casp14Pipeline
[ofoldx.models.alphafold2.AlphaFold2Casp14Prediction]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Casp14Prediction
[ofoldx.models.alphafold2.AlphaFold2Casp14Result]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Casp14Result
[ofoldx.models.alphafold2.AlphaFold2Config]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Config
[ofoldx.models.alphafold2.AlphaFold2InitialGuessInput]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2InitialGuessInput
[ofoldx.models.alphafold2.AlphaFold2InitialGuessModel]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2InitialGuessModel
[ofoldx.models.alphafold2.AlphaFold2InitialGuessPipeline]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2InitialGuessPipeline
[ofoldx.models.alphafold2.AlphaFold2InitialGuessProcessor]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2InitialGuessProcessor
[ofoldx.models.alphafold2.AlphaFold2Input]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Input
[ofoldx.models.alphafold2.AlphaFold2Loss]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Loss
[ofoldx.models.alphafold2.AlphaFold2MaskedMsaLoss]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2MaskedMsaLoss
[ofoldx.models.alphafold2.AlphaFold2Model]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Model
[ofoldx.models.alphafold2.AlphaFold2MultimerConfig]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2MultimerConfig
[ofoldx.models.alphafold2.AlphaFold2MultimerInput]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2MultimerInput
[ofoldx.models.alphafold2.AlphaFold2MultimerModel]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2MultimerModel
[ofoldx.models.alphafold2.AlphaFold2MultimerPipeline]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2MultimerPipeline
[ofoldx.models.alphafold2.AlphaFold2MultimerProcessor]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2MultimerProcessor
[ofoldx.models.alphafold2.AlphaFold2MultimerProcessorConfig]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2MultimerProcessorConfig
[ofoldx.models.alphafold2.AlphaFold2Output]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Output
[ofoldx.models.alphafold2.AlphaFold2Pipeline]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Pipeline
[ofoldx.models.alphafold2.AlphaFold2Processor]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2Processor
[ofoldx.models.alphafold2.AlphaFold2ProcessorConfig]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2ProcessorConfig
[ofoldx.models.alphafold2.AlphaFold2RelaxationResult]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2RelaxationResult
[ofoldx.models.alphafold2.AlphaFold2StructureTarget]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.AlphaFold2StructureTarget
[ofoldx.models.alphafold2.alphafold2_loss]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.alphafold2_loss
[ofoldx.models.alphafold2.alphafold2_structural_violations]: https://ofoldx.valtech.ai/models/alphafold2/#ofoldx.models.alphafold2.alphafold2_structural_violations
