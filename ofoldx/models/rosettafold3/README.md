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

# RoseTTAFold3

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, and their complexes.

## Disclaimer

This is an UNOFFICIAL implementation of RoseTTAFold3 / RF3 from RosettaCommons Foundry by Nathaniel Corley, Simon Mathis, and Rohith Krishna.

The upstream source and documentation are distributed with the [RosettaCommons Foundry](https://github.com/RosettaCommons/foundry) project and rely on [AtomWorks](https://github.com/RosettaCommons/atomworks).

**The team releasing RoseTTAFold3 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RoseTTAFold3 combines atom and token embeddings with an MSA-conditioned recycled Pairformer trunk, noised ground-truth distogram conditioning, AF3-style atom attention diffusion, and distogram and confidence heads.
The model predicts atomic coordinates, pair distances, pLDDT, PAE, PDE, pTM, and ipTM, and supports implicit chirality features and atom-level conformational conditioning.
The pipeline reports confidence, structure-derived disorder, and clashes, and combines confidence and clashes into ranking scores.
Supported inputs include standard and non-canonical protein, RNA, and DNA chains, small molecules, and their complexes.

Architecture and preparation defaults are defined by [`RosettaFold3Config`][ofoldx.models.rosettafold3.RosettaFold3Config], [`RosettaFold3ProcessorConfig`][ofoldx.models.rosettafold3.RosettaFold3ProcessorConfig], [`RosettaFold3AtomFeaturesConfig`][ofoldx.models.rosettafold3.RosettaFold3AtomFeaturesConfig], [`RosettaFold3ConditioningConfig`][ofoldx.models.rosettafold3.RosettaFold3ConditioningConfig], and [`RosettaFold3DistogramConfig`][ofoldx.models.rosettafold3.RosettaFold3DistogramConfig]. The model is [`RosettaFold3Model`][ofoldx.models.rosettafold3.RosettaFold3Model], the processor is [`RosettaFold3Processor`][ofoldx.models.rosettafold3.RosettaFold3Processor], and the pipeline is [`RosettaFold3Pipeline`][ofoldx.models.rosettafold3.RosettaFold3Pipeline]. Raw tensors are carried by [`RosettaFold3Input`][ofoldx.models.rosettafold3.RosettaFold3Input], [`RosettaFold3SamplingOutput`][ofoldx.models.rosettafold3.RosettaFold3SamplingOutput], and [`RosettaFold3Output`][ofoldx.models.rosettafold3.RosettaFold3Output]; supervised training uses [`RosettaFold3StructureTarget`][ofoldx.models.rosettafold3.RosettaFold3StructureTarget], and distogram conditioning is represented by [`RosettaFold3TemplateFeatures`][ofoldx.models.rosettafold3.RosettaFold3TemplateFeatures].

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **rf3_foundry_01_24_latest** (recommended): latest 01/24 checkpoint with bugfixes and improvements over the preprint model.
- **rf3_foundry_01_24_preprint**: original 01/24 preprint checkpoint.

### Model Specification

| Variant              | Pairformer Blocks | MSA Stages | Template Blocks | Denoiser Blocks | Single Size | Pair Size | Trunk Passes | Sampling Steps | Num Parameters (M) | FLOPs (G) | MACs (G) |
| -------------------- | ----------------- | ---------- | --------------- | --------------- | ----------- | --------- | ------------ | -------------- | ------------------ | --------- | -------- |
| RoseTTAFold3 (01_24) | 48                | 4          | 2               | 24              | 384         | 128       | 10           | 200            | 366.549            | 1.075     | 0.535    |

The OFoldX architecture and converter target the 01_24 checkpoint layout; the converter also detects the legacy 09/21 raw-MSA width, query-bias, inverse-distance, and confidence-head variants, while the 01_24 layout is the verified release target.
RF3 confidence readouts use the checkpoint's 23 atom slots per token (`NHEAVY=23`): the shared canonical heavy-atom order with terminal protein `OXT`/`HXT` and nucleic-acid `OP3`/`HOP3` omitted and reindexed, so all standard residues including RNA guanosine fit. FLOPs and MACs are single-forward estimates for a three-residue tripeptide with one recycle and one denoising sample, measured with `count_parameters`, `calculate_flops`, and `calculate_macs`.
Atom-level feature layout and distogram bins follow [`ROSETTAFOLD3_ATOM_1D_FEATURES`][ofoldx.models.rosettafold3.ROSETTAFOLD3_ATOM_1D_FEATURES] and [`ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS`][ofoldx.models.rosettafold3.ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS].

### Links

- **Code**: [ofoldx.models.rosettafold3](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rosettafold3)
- **Paper**: [Accelerating Biomolecular Modeling with AtomWorks and RF3](https://doi.org/10.1101/2025.08.14.670328)
- **Developed by**: Nathaniel Corley, Simon Mathis, Rohith Krishna, Magnus S. Bauer, Tuscan R. Thompson, Woody Ahern, Maxwell W. Kazman, Rafael I. Brent, Kieran Didi, Andrew Kubaney, Lilian McHugh, Arnav Nagle, Andrew Favor, Meghana Kshirsagar, Pascal Sturmfels, Yanjing Li, Jasper Butcher, Bo Qiang, Lars L. Schaaf, Raktim Mitra, Katelyn Campbell, Odin Zhang, Roni Weissman, Ian R. Humphreys, Qian Cong, Jonathan Funk, Shreyash Sonthalia, Pietro Liò, David Baker, and Frank DiMaio
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with diffusion coordinate generation
- **Original Repository**: [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry)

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
pipeline = ofoldx.pipeline("fold", model="./rosettafold3")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values.
Atoms must have known atomic numbers; unresolved formal charges are recorded and encoded as zero.
Reference conformer coordinates are randomly rotated and translated per component by default (`augment_reference_positions=True`), matching the canonical folding processors.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs:

```python
import torch

from ofoldx.io import read_structure
from ofoldx.models.rosettafold3 import RosettaFold3Pipeline, RosettaFold3Processor
from ofoldx.models.rosettafold3.convert import convert_rosettafold3_model

model = convert_rosettafold3_model("rf3_foundry_01_24_latest_remapped.ckpt")
processor = RosettaFold3Processor.from_model(model)
pipeline = RosettaFold3Pipeline(model=model, processor=processor)

structure, _ = read_structure("input.cif")
prepared = pipeline.prepare(structure)
with torch.inference_mode():
    output = model.sample(prepared.features)
decoded = pipeline.postprocess(prepared, output)
```

Use [`RosettaFold3Processor`][ofoldx.models.rosettafold3.RosettaFold3Processor] and
[`RosettaFold3Model`][ofoldx.models.rosettafold3.RosettaFold3Model] to prepare features and sample coordinates directly,
and [`RosettaFold3Pipeline`][ofoldx.models.rosettafold3.RosettaFold3Pipeline] to decode structures and confidence metrics.
Confidence metrics are provided by [`rosettafold3_pae_bin_centers`][ofoldx.models.rosettafold3.rosettafold3_pae_bin_centers], [`rosettafold3_tm_adjusted_pae`][ofoldx.models.rosettafold3.rosettafold3_tm_adjusted_pae], [`rosettafold3_predicted_tm_score`][ofoldx.models.rosettafold3.rosettafold3_predicted_tm_score], [`rosettafold3_confidence_summary`][ofoldx.models.rosettafold3.rosettafold3_confidence_summary], [`rosettafold3_fraction_disordered`][ofoldx.models.rosettafold3.rosettafold3_fraction_disordered], [`rosettafold3_has_clash`][ofoldx.models.rosettafold3.rosettafold3_has_clash], and [`rosettafold3_ranking_score`][ofoldx.models.rosettafold3.rosettafold3_ranking_score]. Final trunk single and pair representations are returned in the sampling output.

#### Checkpoint Conversion

Convert a released Foundry `.ckpt` checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rosettafold3.convert \
  --checkpoint_path rf3_foundry_01_24_latest_remapped.ckpt \
  --output_dir rosettafold3
```

The converter selects the live `model.*` parameters from Foundry training checkpoints and ignores the EMA `shadow.*` copy.
Converted tensors keep their source floating-point dtype and values without precision casting; integer and boolean tensors must match the model's exact dtypes.
Conversion is exposed through
`ofoldx.models.rosettafold3.convert.convert_rosettafold3_checkpoint` and
`ofoldx.models.rosettafold3.convert.convert_rosettafold3_model`.
Use `ofoldx.models.rosettafold3.convert.load_reference_state` and
`ofoldx.models.rosettafold3.convert.translate_rosettafold3_state` for strict raw state validation.

#### MSA and Template Evidence

Pass MSA pools by instance or an exact `MsaCollection` with `msa=`:

```python
from ofoldx.msa import read_msa

msa = read_msa("query.a3m", entity_id="protein")
result = pipeline(structure, msa={"A": msa}, seed=1016)
```

Protein and RNA chains longer than four residues use MSA rows.
RF3 conditions on noised ground-truth distograms rather than structural templates, so the pipeline does not accept a `templates` argument.

#### Batched and Ragged Inputs

Dense batches use leading tensor batch axes with normal masks. Variable token, atom, MSA, and distogram-conditioning pair axes can use `danling.tensors.NestedTensor` fields (for example via `ofoldx.models.training.collate`); the conformer count remains the configured `C`, with its atom axis following the ragged atom layout. Ragged batches execute as one native batched pass without padding and return `NestedTensor` outputs. `RosettaFold3Pipeline.forward`, `postprocess`, and `fold` accept sequences of prepared inputs or structures for ragged round trips; `prepare` prepares one structure.

#### Conformer Conditioning

Pass optional `atom_level_embedding` data to `RosettaFold3Processor.prepare_input` or `RosettaFold3Pipeline.prepare` to condition on caller-provided conformer embeddings:

```python
prepared = pipeline.prepare(
    structure,
    atom_level_embedding=conformer_embeddings,  # (C, A, atom_level_embedding_size)
    atom_level_embedding_mask=atom_mask,        # optional (A,) boolean mask
)
```

`C` must equal `config.atom_level_embedding_conformers`, the last dimension must equal `config.atom_level_embedding_size`, unmasked values must be finite floating-point data, and `A` must match either the prepared model atom slot axis or the structure atom axis. Masked-out atoms are encoded as missing. When embeddings are omitted, `RosettaFold3Input.atom_level_embedding` is `None` and `has_atom_level_embedding` is zero; the model skips conformer encoding instead of fabricating placeholder zero embeddings.

## Training Details

RoseTTAFold3 is trained for all-atom biomolecular structure prediction with diffusion, distogram, and confidence objectives.

### Training Data

RoseTTAFold3 uses biomolecular structures from the PDB together with distillation datasets. The released checkpoints use a 01/2024 training cutoff. The paper describes four additional data sources: a previously reported AFDB multi-domain protein-pair distillation set mimicking protein–protein interfaces; a protein–nucleic acid complex distillation set (27,000 examples); an RNA distillation set (10,000 examples); and a disordered-region distillation set generated with Rosetta to provide extended backbones for unresolved regions. In 2% of cases the model is trained on PDB examples with extended disordered regions, and in 2% of PDB examples chirality is inverted as a train-time augmentation.
The released Foundry training configuration uses a mixture of PDB structures (50%), monomer distillation (46%), nucleic-acid complex distillation (2%), and disorder distillation (2%), with four recycles, 384-token crops, up to 5,000 atoms per crop, and MSA depth 1,024. It samples atom-level conformational conditioning and drops atom-level embeddings with probability 0.5; mirror/chirality inversion and atomization are each applied with probability 0.02.

### Training Procedure

RF3 uses an AlphaFold 3-style trunk (48 Pairformer blocks, 4 MSA blocks, 2 template blocks), a 24-block diffusion transformer, and confidence heads, with implicit chirality features and atom-level geometric conditioning. Training uses Adam (β1 = 0.9, β2 = 0.95, ε = 1e-8), base learning rate 1.8e-3 (0.9e-3 in the released fine-tuning preset), 1,000 warm-up steps, decay by 0.95 every 50,000 steps, gradient clipping at norm 10, and bf16 mixed precision. The loss combines a diffusion loss (weight 4.0, EDM weighting, DNA/RNA atom weight 5, ligand atom weight 10, including smooth LDDT) and a distogram loss (weight 0.03); the confidence head adds pLDDT, PAE, PDE, and experimentally-resolved losses (weight 1.0 each) using a 20-step mini-rollout. The released checkpoint metadata for `rf3_foundry_01_24_latest_remapped.ckpt` records 84,672 global steps and epoch 922.

## Citation

```bibtex
@article{corley2025accelerating,
  author = {Corley, Nathaniel and Mathis, Simon and Krishna, Rohith and others},
  title = {Accelerating Biomolecular Modeling with AtomWorks and RF3},
  journal = {bioRxiv},
  year = {2025},
  doi = {10.1101/2025.08.14.670328}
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

Please contact the authors of RoseTTAFold3 through the [RosettaCommons Foundry](https://github.com/RosettaCommons/foundry) project for questions or comments on the paper/model.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

The OFoldX implementation is an original reimplementation of RoseTTAFold3 in the OFoldX model interface. Upstream model weights, source code, and documentation are distributed by the [RosettaCommons Foundry](https://github.com/RosettaCommons/foundry) project under their own terms.

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rosettafold3.ROSETTAFOLD3_ATOM_1D_FEATURES]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.ROSETTAFOLD3_ATOM_1D_FEATURES
[ofoldx.models.rosettafold3.ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.ROSETTAFOLD3_DEFAULT_DISTOGRAM_BINS
[ofoldx.models.rosettafold3.RosettaFold3AtomFeaturesConfig]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3AtomFeaturesConfig
[ofoldx.models.rosettafold3.RosettaFold3ConditioningConfig]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3ConditioningConfig
[ofoldx.models.rosettafold3.RosettaFold3Config]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3Config
[ofoldx.models.rosettafold3.RosettaFold3DistogramConfig]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3DistogramConfig
[ofoldx.models.rosettafold3.RosettaFold3Input]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3Input
[ofoldx.models.rosettafold3.RosettaFold3Model]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3Model
[ofoldx.models.rosettafold3.RosettaFold3Output]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3Output
[ofoldx.models.rosettafold3.RosettaFold3Pipeline]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3Pipeline
[ofoldx.models.rosettafold3.RosettaFold3Processor]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3Processor
[ofoldx.models.rosettafold3.RosettaFold3ProcessorConfig]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3ProcessorConfig
[ofoldx.models.rosettafold3.RosettaFold3SamplingOutput]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3SamplingOutput
[ofoldx.models.rosettafold3.RosettaFold3StructureTarget]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3StructureTarget
[ofoldx.models.rosettafold3.RosettaFold3TemplateFeatures]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.RosettaFold3TemplateFeatures
[ofoldx.models.rosettafold3.rosettafold3_confidence_summary]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.rosettafold3_confidence_summary
[ofoldx.models.rosettafold3.rosettafold3_fraction_disordered]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.rosettafold3_fraction_disordered
[ofoldx.models.rosettafold3.rosettafold3_has_clash]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.rosettafold3_has_clash
[ofoldx.models.rosettafold3.rosettafold3_pae_bin_centers]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.rosettafold3_pae_bin_centers
[ofoldx.models.rosettafold3.rosettafold3_predicted_tm_score]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.rosettafold3_predicted_tm_score
[ofoldx.models.rosettafold3.rosettafold3_ranking_score]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.rosettafold3_ranking_score
[ofoldx.models.rosettafold3.rosettafold3_tm_adjusted_pae]: https://ofoldx.valtech.ai/models/rosettafold3/#ofoldx.models.rosettafold3.rosettafold3_tm_adjusted_pae
