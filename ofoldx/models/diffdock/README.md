---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# DiffDock-L

Pre-trained model for protein-ligand blind docking with equivariant diffusion.

## Disclaimer

This is an UNOFFICIAL implementation of [DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking](https://arxiv.org/abs/2210.01776) by Gabriele Corso, Hannes Stärk, and Bowen Jing and [Deep Confident Steps to New Pockets: Strategies for Docking Generalization](https://arxiv.org/abs/2402.18396) by Gabriele Corso and Arthur Deng.

The OFFICIAL repository of DiffDock and DiffDock-L is at [gcorso/DiffDock](https://github.com/gcorso/DiffDock).

**The team releasing DiffDock did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

DiffDock-L docks a small-molecule ligand into a protein receptor by reverse diffusion over ligand translation, rigid-body rotation, and torsion angles.
The score module is a coarse-grained equivariant graph neural network over receptor residues and ligand heavy atoms that predicts translation, rotation, and torsion scores.
The confidence module is an all-atom equivariant graph neural network that classifies docked poses by ligand RMSD and provides the confidence score used to rank sampled poses.

The repository contains both the coarse-grained score module and the all-atom confidence module.
Sampling uses the configured reverse-diffusion schedule, including the released 20-step (19-transition) `expbeta` defaults and temperature and noise settings.
The confidence score is emitted as a higher-is-better `confidence` score so a [`FoldResult`][ofoldx.results.FoldResult] can select the best pose with `best_by("confidence")`.

Prepared [`DiffDockInput`][ofoldx.models.diffdock.DiffDockInput] fields are batch-first tensors with a leading batch axis `B` (`B = 1` for one dense single-complex preparation). Batch preparations with [`ofoldx.models.training.collate`][ofoldx.models.training.collate] convert variable-extent residue, ligand-atom, edge, and torsion fields to `danling.tensors.NestedTensor` values on their declared ragged axes; `DiffDockModel.score`, `confidence`, and `sample` evaluate one packed graph batch without per-target model loops. Score, confidence, training, and sampling results are `TensorCollection` outputs with a uniform leading batch axis `B`: score outputs have `(B, 3)` translation/rotation vectors, dense `(B, T)` or nested `(T_i,)` torsion scores, and optional dense `(B, R, 10)` or nested `(R_i, 10)` side-chain scores; sampling outputs have dense `(B, S, L, 3)` positions or a batch-leading `NestedTensor` of per-target `(S, L_i, 3)` positions, optional `(B, S, C)` confidence, and optional `(B, G)` affinity scores when affinity prediction is enabled, with one aggregate score per exact parallel group (`G = S` for single-copy confidence and `G = floor(S / P)` for parallel affinity groups of `P` poses). Sampled outputs stay on the active device and model dtype; only postprocessing converts them to NumPy. [`DiffDockPipeline`][ofoldx.models.diffdock.DiffDockPipeline] operates on one prepared target per call.

Receptor residue identity features and token-indexed embeddings use the OFoldX canonical 72 token classes of `ofoldx.data.tokenization.TOKENS`.
Atom and ligand geometry categorical features use fixed released-order atomic-number, chirality, degree, formal-charge, valence, hydrogen, radical, hybridization, aromaticity, and ring-size vocabularies whose categorical embedding widths are exposed by [`DiffDockAtomFeaturesConfig`][ofoldx.models.diffdock.DiffDockAtomFeaturesConfig]; ligand atom features follow the upstream RDKit featurization including `GetTotalDegree`, `GetNumRadicalElectrons`, heteroatom valence, hybridization, and ring-size channels.
Receptor residue features use precomputed residue-axis embeddings whose width is `config.score.residue_feature_size` (1280 by default; zero disables residue features). Confidence residue features fall back to `confidence_receptor_embeddings` from the score embeddings when not supplied separately.
Callers may supply residue-axis embeddings through `lm_embeddings` and `confidence_lm_embeddings`, accepting `torch.Tensor` or NumPy arrays; geometry, ligand, and receptor side-chain features (`side_chain_vecs` with upstream chi-angle sign and normalization) are built from canonical slot coordinates, using observed structure coordinates wherever present and resolved reference or embedded conformers only for unobserved slots.
The canonical score module always uses the released new `AtomEncoder`-equivalent categorical-plus-projection encoder and the canonical confidence module always uses its legacy all-atom encoder; checkpoint-specific encoder and vocabulary conventions are handled inside the converter rather than exposed as public configuration switches. Score and confidence configurations support `separate_noise_schedules` and `asynchronous_noise_schedule`. Confidence supports parallel affinity samples by repeating each complete ligand topology and its bond edges/attributes `P` times per target, assigning sampled pose coordinates to complete groups of `P` poses, applying the same confidence cropping and zero-time reset as non-parallel sampling, and aggregating one affinity score per parallel group (trailing poses when `S` is not divisible by `P` receive confidence without duplicate affinity participation); confidence and sampling outputs expose optional `affinity_scores` fields.
Input preparation resolves a canonical [`StructureInput`][ofoldx.pipelines.input.StructureInput] through `resolve_structure_input`; all represented protein and ligand atoms participate in the canonical token layout, slot map, gating policy, reference-conformer resolution, preparation record, and context. Observed structure coordinates are authoritative, reference or embedded conformers fill only unobserved slots, and the regeneration scope and decoded poses cover ligand atoms only so receptor coordinates preserve their observed or unavailable state.

Public OFoldX entry points include [`DiffDockConfig`][ofoldx.models.diffdock.DiffDockConfig], [`DiffDockModel`][ofoldx.models.diffdock.DiffDockModel], [`DiffDockProcessor`][ofoldx.models.diffdock.DiffDockProcessor], and [`DiffDockPipeline`][ofoldx.models.diffdock.DiffDockPipeline].
Model inputs use the typed [`DiffDockInput`][ofoldx.models.diffdock.DiffDockInput] contract; outputs use [`DiffDockOutput`][ofoldx.models.diffdock.DiffDockOutput], [`DiffDockConfidenceOutput`][ofoldx.models.diffdock.DiffDockConfidenceOutput], and [`DiffDockSamplingOutput`][ofoldx.models.diffdock.DiffDockSamplingOutput] tensor collections. Ragged collated batches retain `NestedTensor` torsion, sidechain, and ligand-position axes while translation, rotation, and confidence fields stay dense per-target tensors.
Checkpoint conversion uses `ofoldx.models.diffdock.convert.convert_diffdock_model`, `ofoldx.models.diffdock.convert.convert_diffdock_checkpoint`, and `ofoldx.models.diffdock.convert.translate_diffdock_state`.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **DiffDock-L**: The released confidence-ranked diffusion docking model combining the released score and confidence checkpoints.
- The original DiffDock v1 checkpoints use a different score architecture and are not supported by this model family.

### Model Specification

| Variant    | Score Layers | Confidence Layers | Atom Mode         | Inference Steps | Samples | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------- | ------------ | ----------------- | ----------------- | --------------- | ------- | ------------------ | --------- | -------- |
| DiffDock-L | 11 + 3       | 5                 | Coarse + all-atom | 20 (19 actual)  | 10      | 34.996             | 1.379     | 0.686    |

The score module has 30.224428 M parameters and the confidence module has 4.771268 M parameters (34.995696 M total).
Score layers list convolution layers plus pre-embedding layers; confidence layers list all-atom convolution layers.
FLOPs and MACs are single-forward estimates for the score module plus the confidence module on a four-residue peptide (`ACDE`) and four-heavy-atom butane ligand (`CCCC`) complex, measured with `count_parameters`, `calculate_flops`, and `calculate_macs`.

### Links

- **Code**: [ofoldx.models.diffdock](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/diffdock)
- **Papers**: [DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking](https://arxiv.org/abs/2210.01776), [Deep Confident Steps to New Pockets: Strategies for Docking Generalization](https://arxiv.org/abs/2402.18396)
- **Developed by**: Gabriele Corso, Hannes Stärk, Bowen Jing, Arthur Deng, Benjamin Fry, Nicholas Polizzi, Regina Barzilay, and Tommi Jaakkola
- **Model type**: Equivariant graph neural network diffusion model for protein-ligand docking
- **Original Repository**: [gcorso/DiffDock](https://github.com/gcorso/DiffDock)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Protein-Ligand Docking

You can use this model directly with the docking fold pipeline:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("complex.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/diffdock")
result = pipeline(structure, num_samples=10, seed=1016)
```

The input structure must contain a protein receptor and a small-molecule ligand.
The result contains docked poses in sampling order with their `confidence` scores, and `result.best_by("confidence")` selects the highest-scoring pose when confidence evaluation is enabled.

To supply precomputed residue embeddings, pass a `torch.Tensor` or NumPy array with shape `(num_protein_residues, config.score.residue_feature_size)`:

```python
result = pipeline(structure, num_samples=10, lm_embeddings=embeddings, seed=1016)
```

#### Direct Preparation

The pipeline resolves canonical structure inputs (structures, typed polymers, `Recipe`, or inline recipes) using `library` and `components` and prepares a batch-first single-complex input:

```python
import torch
from ofoldx.models.diffdock import DiffDockPipeline

pipeline = DiffDockPipeline.from_pretrained("oteam/diffdock")
prepared = pipeline.prepare(
    {
        "entities": [
            {"id": "A", "protein": "MKTAYIAKQRQISFVKSHFSRQ"},
            {"id": "L", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        ]
    }
)
output = pipeline.forward(
    prepared,
    num_samples=10,
    generator=torch.Generator().manual_seed(1016),
)
result = pipeline.postprocess(prepared, output)
```

Callers working with a prepared [`PreparedInput`][ofoldx.models.preparation.PreparedInput] can call `pipeline.prepare`, `pipeline.forward`, and `pipeline.postprocess` directly. Processing takes a resolved `Structure`; direct protein/ligand/SMILES preparation helpers are not part of the processor API.

### Downstream Use

#### Processor and Model API

The pipeline exposes reverse-diffusion controls such as `num_sampling_steps`, `num_actual_steps`, `deterministic`, `ode`, `final_step_noise`, `time_schedule`, and the sampling temperature options.
Confidence evaluation can be disabled with `compute_confidence=False`.
The model `forward(input, target)` method performs a diffusion score-matching training pass and returns [`DiffDockTrainingOutput`][ofoldx.models.diffdock.DiffDockTrainingOutput]; `score(input)`, `confidence(input)`, and `sample(input)` are the inference entry points. The registered DiffDock training spec uses `diffdock_batch` and `diffdock_criterion` over batch-first inputs and a canonical coordinate target. The gathered per-ligand-atom resolved mask is retained in training output, and unresolved ligand atoms and their torsion edges are excluded from the score graph and loss. Batch preparations with `ofoldx.models.training.collate` produce native `NestedTensor` fields without any processor-specific collation method.

#### Checkpoint Conversion

Released DiffDock-L score and confidence checkpoints and their YAML configuration files can be converted to an OFoldX repository:

```bash
python -m ofoldx.models.diffdock.convert \
  --checkpoint_path path/to/score \
  --confidence_checkpoint_path path/to/confidence \
  --output_dir ./diffdock
```

The converter explicitly maps released configuration keys one-to-one to canonical OFoldX configuration fields and module keys, handles checkpoint-specific legacy encoder and vocabulary conventions internally, rejects unknown/unmapped YAML keys and unsupported behavior flags (including `old_score_model: true`, altered loss weights, external `esm_embeddings_model`, and unsupported noise schedules), maps scalar `rmsd_classification_cutoff` to one confidence output and lists to `len(cutoff) + 1`, expands token-indexed residue and language-model tables onto the canonical 72 token classes with `canonical_word_embeddings`, drops deterministic configuration-derived buffers, and rebuilds those non-persistent buffers on the loaded model device so the converted model contains no meta tensors.
Missing, unexpected, duplicate, or mis-shaped keys are rejected as `checkpoint_invalid`.
`ofoldx.models.diffdock.convert.convert_diffdock_model` returns the loaded model directly, `ofoldx.models.diffdock.convert.translate_diffdock_state` validates and translates flat state tensors, and `ofoldx.models.diffdock.convert.DiffDockConvertConfig` configures local or Hub repository saving.

## Training Details

### Training Data

DiffDock was trained on protein–ligand complexes from PDBBind using the temporal split introduced by Stärk and colleagues, with approximately 17,000 complexes from 2018 or earlier for training and validation and 363 complexes from 2019 held out for testing with no ligand overlap with the training set. Evaluation additionally covers PDBBind, Binding MOAD, DockGen, PoseBusters, and apo structures generated with ESMFold. DiffDock-L augments the PDBBind training data with 20,012 ligand poses bound to 14,214 Binding MOAD biological units from the same binding protein-domain clusters as PDBBind training and validation and released before 2019 (about 52% more training data), plus synthetic van der Mer-inspired examples generated from ProteinMPNN training structures by treating a buried side chain as a ligand and removing a 21-residue sequence-local segment.

### Training Procedure

DiffDock's score model is an SE(3)-equivariant graph neural network trained with denoising score matching over ligand translation, rotation, and torsion angles, using protein residue features augmented with ESM2 embeddings; its all-atom confidence model is trained with cross-entropy on binary RMSD < 2 Å labels over 28 candidate poses generated per training complex by the score model. The original score model used Adam, batch size 16, an exponential moving average with decay 0.999, and 850 epochs on four 48 GB GPUs, selecting checkpoints by validation success every 5 epochs on 500 complexes and sampling with 20 denoising steps; the 4.77M-parameter confidence model trained for 75 epochs with early stopping. DiffDock-L scales the score network to approximately 30M parameters, adds the MOAD and van der Mer training data, and introduces confidence bootstrapping: 60 iterations that alternate reverse-diffusion rollouts scored by a pretrained confidence model with 200 SGD updates per iteration on unseen protein-domain clusters. In the paper's efficient bootstrapping confidence model, the receptor is restricted to residues within 20 Å of the ligand, labels are balanced between RMSD < 2 Å and > 4 Å, and atom-level supervision is added.

## Citation

```bibtex
@inproceedings{corso2023diffdock,
  title={DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking},
  author={Corso, Gabriele and St{\"a}rk, Hannes and Jing, Bowen and Barzilay, Regina and Jaakkola, Tommi},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2023}
}

@inproceedings{corso2024discovery,
  title={Deep Confident Steps to New Pockets: Strategies for Docking Generalization},
  author={Corso, Gabriele and Deng, Arthur and Fry, Benjamin and Polizzi, Nicholas and Barzilay, Regina and Jaakkola, Tommi},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024}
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

Please contact the authors of the [DiffDock paper](https://arxiv.org/abs/2210.01776) and [DiffDock-L paper](https://arxiv.org/abs/2402.18396) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream DiffDock source code and model weights are distributed by the DiffDock authors through [gcorso/DiffDock](https://github.com/gcorso/DiffDock) at commit `85c49b60d3e0b0182a59ee43a34a6d7036981284` under the MIT License. The OFoldX implementation is an original reimplementation in the OFoldX model interface rather than a copy of the upstream source.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.diffdock.DiffDockConfig]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockConfig
[ofoldx.models.diffdock.DiffDockModel]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockModel
[ofoldx.models.diffdock.DiffDockInput]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockInput
[ofoldx.models.diffdock.DiffDockPipeline]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockPipeline
[ofoldx.models.diffdock.DiffDockProcessor]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockProcessor
[ofoldx.models.preparation.PreparedInput]: https://ofoldx.valtech.ai/models/preparation/#ofoldx.models.preparation.PreparedInput
[ofoldx.results.FoldResult]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldResult
[ofoldx.models.diffdock.DiffDockConfidenceOutput]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockConfidenceOutput
[ofoldx.models.diffdock.DiffDockOutput]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockOutput
[ofoldx.models.diffdock.DiffDockPipeline.fold]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockPipeline.fold
[ofoldx.models.diffdock.DiffDockPipeline.forward]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockPipeline.forward
[ofoldx.models.diffdock.DiffDockPipeline.postprocess]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockPipeline.postprocess
[ofoldx.models.diffdock.DiffDockSamplingOutput]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockSamplingOutput
[ofoldx.models.diffdock.DiffDockTrainingOutput]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockTrainingOutput
[ofoldx.models.diffdock.DiffDockAtomFeaturesConfig]: https://ofoldx.valtech.ai/models/diffdock/#ofoldx.models.diffdock.DiffDockAtomFeaturesConfig
[ofoldx.models.training.collate]: https://ofoldx.valtech.ai/models/training/#ofoldx.models.training.collate
[ofoldx.pipelines.input.StructureInput]: https://ofoldx.valtech.ai/pipelines/input/#ofoldx.pipelines.input.StructureInput
