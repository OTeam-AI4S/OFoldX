---
tags:
  - Biology
  - Protein Design
  - Binder Design
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# BindCraft

De novo protein binder design and scoring with differentiable hallucination, sequence redesign, filtering, and candidate realization.

## Disclaimer

This is an UNOFFICIAL implementation of [BindCraft: one-shot design of functional protein binders](https://doi.org/10.1101/2024.09.30.615802) by Martin Pacesa, Lennart Nickel, and Christian Schellhaas.

The OFFICIAL repository of BindCraft is at [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft).

**The team releasing BindCraft did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

This package provides an original, typed PyTorch implementation of the BindCraft binder-design workflow. [`BindCraftModel`][ofoldx.models.bindcraft.BindCraftModel] is a compact differentiable network with token/pair trunk blocks, pairformer blocks, sequence logits, masked binder backbone refinement, and confidence and geometry heads for pLDDT, pTM, interface pTM, PAE, contact, distogram, radius of gyration, and termini distance. Its [`BindCraftObjective`][ofoldx.models.bindcraft.BindCraftObjective] combines the staged BindCraft hallucination loss terms. Residue-type features, sequence features, and sequence logits all use the 72 canonical classes of `ofoldx.data.tokenization.TOKENS`; sequence logits outside the standard amino acids are masked to `-inf`, and binder design samples only standard amino acids.

[`BindCraftProcessor`][ofoldx.models.bindcraft.BindCraftProcessor] prepares a target structure with one generated protein binder, backbone and residue masks, design and hotspot features, and canonical token features and layout metadata. Observed target atoms are retained; missing target backbone atoms are completed from the residue reference conformer after rigid alignment, or from reference conformers when the target has no observed coordinates, and the generated binder starts from an extended peptide-connected glycine backbone near the target anchor. [`BindCraftPipeline`][ofoldx.models.bindcraft.BindCraftPipeline] runs the configured optimization algorithm (`4stage`, `3stage`, `2stage`, `greedy`, or `mcmc`), applies trajectory pLDDT, clash, and interface-contact gates, samples binder sequences, validates complex and binder-monomer predictions, evaluates the configured filter table, ranks accepted candidates by `Average_i_pTM`, and realizes designs through the shared design-record machinery.

Architecture and preparation defaults are defined by [`BindCraftConfig`][ofoldx.models.bindcraft.BindCraftConfig] and [`BindCraftProcessorConfig`][ofoldx.models.bindcraft.BindCraftProcessorConfig]. The model is [`BindCraftModel`][ofoldx.models.bindcraft.BindCraftModel], the processor is [`BindCraftProcessor`][ofoldx.models.bindcraft.BindCraftProcessor], and the pipeline is [`BindCraftPipeline`][ofoldx.models.bindcraft.BindCraftPipeline]. Raw tensors are carried by [`BindCraftInput`][ofoldx.models.bindcraft.BindCraftInput] and [`BindCraftOutput`][ofoldx.models.bindcraft.BindCraftOutput].

Please refer to the [Training Details](#training-details) section for more information.

### Variants

One released architecture variant is exposed under the `bindcraft` model family.

### Model Specification

| Setting                     | Default         |
| --------------------------- | --------------- |
| Token width (`single_size`) | 64              |
| Pair width (`pair_size`)    | 32              |
| Trunk blocks                | 2               |
| Pairformer blocks           | 2               |
| Attention heads             | 4               |
| Distogram bins              | 32              |
| Recycles                    | 1               |
| Modelled backbone atoms     | N, CA, C, O     |
| Default design algorithm    | `4stage`        |
| Primary ranking score       | `Average_i_pTM` |
| Num Parameters (M)          | 0.225859        |
| FLOPs (G)                   | 0.001792        |
| MACs (G)                    | 0.000869        |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [BindCraft model directory](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/bindcraft)
- **Paper**: [BindCraft: one-shot design of functional protein binders](https://doi.org/10.1101/2024.09.30.615802)
- **Developed by**: Martin Pacesa, Lennart Nickel, Christian Schellhaas, Joseph Schmidt, Ekaterina Pyatova, Lucas Kissling, Patrick Barendse, Jagrity Choudhury, Srajan Kapoor, Ana Alcaraz-Serna, Yehlin Cho, Kourosh H. Ghamary, Laura Vinué, Brahm J. Yachnin, Andrew M. Wollacott, Stephen Buckley, Adrie H. Westphal, Simon Lindhoud, Sandrine Georgeon, Casper A. Goverde, Georgios N. Hatzopoulos, Pierre Gönczy, Yannick D. Muller, Gerald Schwank, Daan C. Swarts, Alex J. Vecchio, Bernard L. Schneider, Sergey Ovchinnikov, and Bruno E. Correia
- **Model type**: Differentiable binder-design and scoring network with staged hallucination and sequence redesign
- **Original Repository**: [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Binder Design

Prepare a target with one generated binder chain and run the pipeline:

```python
from ofoldx.io import read_structure
from ofoldx.models.bindcraft import BindCraftPipeline, from_binder

target, _ = read_structure("target.cif")
pipeline = BindCraftPipeline.from_pretrained("path/to/converted/bindcraft")
result = pipeline(
    target,
    placement=from_binder(80, [("A", [(0, 120)])]),
    num_trajectories=8,
    seed=42,
)
best = result.best
print(best.sequence, best.scores["Average_i_pTM"].value)
```

`placement` lists target spans followed by one fixed-length generated protein binder; [`from_binder`][ofoldx.models.bindcraft.from_binder] builds the standard form and [`to_binder`][ofoldx.models.bindcraft.to_binder] reads it back. When `placement` is omitted, the pipeline uses `config.target.chains` and `config.target.lengths[0]`. Each candidate exposes its realized molecular target, named scores, sequence, pLDDT metric, notes, and design record. The complete [`BindCraftDesignResult`][ofoldx.models.bindcraft.BindCraftDesignResult] also retains every hallucination trajectory.

#### Custom Model Configuration

```python
from ofoldx.models.bindcraft import BindCraftConfig, BindCraftModel, BindCraftPipeline, BindCraftProcessor

config = BindCraftConfig(
    single_size=32,
    pair_size=16,
    num_trunk_blocks=1,
    num_pairformer_blocks=1,
    num_attention_heads=4,
    num_distogram_bins=16,
)
model = BindCraftModel(config).eval()
pipeline = BindCraftPipeline(
    model=model,
    processor=BindCraftProcessor.from_model(model),
)
```

[`BindCraftConfig`][ofoldx.models.bindcraft.BindCraftConfig] nests typed target, stage, advanced, AlphaFold2, ProteinMPNN, and filter settings. [`BindCraftProcessorConfig`][ofoldx.models.bindcraft.BindCraftProcessorConfig] controls preparation seed and interface-contact cutoff. Filters are available through [`BindCraftFilterConfig`][ofoldx.models.bindcraft.BindCraftFilterConfig] and can be applied to candidate statistics with [`check_filters`][ofoldx.models.bindcraft.check_filters]. Sequence notes follow the upstream clash, omitted-amino-acid, and UV-absorption conventions in [`validate_design_sequence`][ofoldx.models.bindcraft.validate_design_sequence].

#### Stage and Advanced Overrides

`forward` and `design` accept per-call `stage_overrides` and `advanced_overrides` without mutating the configured model. The raw [`BindCraftForwardOutput`][ofoldx.models.bindcraft.BindCraftForwardOutput] contains the [`BindCraftTrajectory`][ofoldx.models.bindcraft.BindCraftTrajectory] and [`BindCraftSequenceCandidate`][ofoldx.models.bindcraft.BindCraftSequenceCandidate] records produced before postprocessing; pass it to `postprocess` with `apply_filters=False` to inspect unfiltered candidates.

### Downstream Use

Convert a native OFoldX BindCraft checkpoint or saved repository with `ofoldx.models.bindcraft.convert.convert_bindcraft_checkpoint`. Native states use the canonical 72-class token widths for residue-type features, sequence features, and sequence logits; legacy native states with a reduced amino-acid sequence axis are expanded onto the canonical axis with `canonical_word_embeddings` during translation. The conversion helpers also detect and summarize AlphaFold2, ProteinMPNN, and combined BindCraft checkpoint containers; use the dedicated AlphaFold2 and ProteinMPNN OFoldX families for their respective weight conversion.

## Training Details

### Training Data

BindCraft does not train a new neural network and has no BindCraft-specific training dataset. It is an inference-time, gradient-based binder-design protocol built on released AlphaFold2 weights (through ColabDesign) for structure prediction and hallucination and on the soluble ProteinMPNN weights for sequence redesign. The training data and training procedures are therefore those of the underlying pretrained AlphaFold2 and ProteinMPNN models; the BindCraft paper reports design benchmarks and experimental validation rather than training a new model.

### Training Procedure

During hallucination, a binder is initialized with a random sequence in single-sequence mode and a target template, then optimized by backpropagating position-specific errors through the AlphaFold2 network (randomly swapping among the five AF2 multimer models per iteration). The design loss combines binder pLDDT (0.1), interface ipTM (0.05), normalized intra-binder PAE (0.4) and binder–target PAE (0.1), intra-binder and target–binder residue-contact losses (1.0 each), binder radius of gyration (0.3), helicity loss (-0.3), and an optional N-/C-termini proximity loss (0.1). Sequence optimization runs in four stages: continuous logit interpolation with increasing softmax weight (75 iterations total, with low-confidence pruning after 50 iterations and extra recycles for beta-sheet trajectories), softmax probabilities with annealed temperature (45 iterations), straight-through one-hot inputs (5 iterations), and discrete one-hot mutations (0.05 × binder length per step for 15 iterations); trajectories with pLDDT below 0.7, fewer than 7 interface contacts, or backbone clashes are rejected. Surviving designs undergo soluble-ProteinMPNN redesign of non-interface residues (20 sequences, temperatures 0.1/0.0, 0 Å noise), reprediction with two template-based AF2 monomer models (three recycles), Rosetta FastRelax minimization (200 iterations), and filtering on pLDDT > 0.8, ipTM > 0.5, ipAE < 0.35, interface shape complementarity > 0.60, and interface hydrogen bonds > 3, among other thresholds.

## Citation

```bibtex
@article{pacesa2024bindcraft,
  title={BindCraft: one-shot design of functional protein binders},
  author={Pacesa, Martin and Nickel, Lennart and Schellhaas, Christian and Schmidt, Joseph and Pyatova, Ekaterina and Kissling, Lucas and Barendse, Patrick and Choudhury, Jagrity and Kapoor, Srajan and Alcaraz-Serna, Ana and Cho, Yehlin and Ghamary, Kourosh H. and Vinu{\'e}, Laura and Yachnin, Brahm J. and Wollacott, Andrew M. and Buckley, Stephen and Westphal, Adrie H. and Lindhoud, Simon and Georgeon, Sandrine and Goverde, Casper A. and Hatzopoulos, Georgios N. and G{\"o}nczy, Pierre and Muller, Yannick D. and Schwank, Gerald and Swarts, Daan C. and Vecchio, Alex J. and Schneider, Bernard L. and Ovchinnikov, Sergey and Correia, Bruno E.},
  journal={bioRxiv},
  year={2024},
  doi={10.1101/2024.09.30.615802}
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

Please contact the authors of the [BindCraft paper](https://doi.org/10.1101/2024.09.30.615802) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream BindCraft source is distributed by Martin Pacesa through [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft) at commit `7713aa0d0d351e4117a8befeb8541f3a8ebd3368` under the MIT License, Copyright (c) 2024 Martin Pacesa. This OFoldX package is an original reimplementation in the OFoldX model interface rather than a copy of the upstream code, and it retains the upstream MIT provenance and citation.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.bindcraft.BindCraftConfig]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftConfig
[ofoldx.models.bindcraft.BindCraftDesignResult]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftDesignResult
[ofoldx.models.bindcraft.BindCraftFilterConfig]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftFilterConfig
[ofoldx.models.bindcraft.BindCraftForwardOutput]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftForwardOutput
[ofoldx.models.bindcraft.BindCraftInput]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftInput
[ofoldx.models.bindcraft.BindCraftModel]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftModel
[ofoldx.models.bindcraft.BindCraftObjective]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftObjective
[ofoldx.models.bindcraft.BindCraftOutput]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftOutput
[ofoldx.models.bindcraft.BindCraftPipeline]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftPipeline
[ofoldx.models.bindcraft.BindCraftProcessor]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftProcessor
[ofoldx.models.bindcraft.BindCraftProcessorConfig]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftProcessorConfig
[ofoldx.models.bindcraft.BindCraftSequenceCandidate]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftSequenceCandidate
[ofoldx.models.bindcraft.BindCraftTrajectory]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.BindCraftTrajectory
[ofoldx.models.bindcraft.check_filters]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.check_filters
[ofoldx.models.bindcraft.from_binder]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.from_binder
[ofoldx.models.bindcraft.to_binder]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.to_binder
[ofoldx.models.bindcraft.validate_design_sequence]: https://ofoldx.valtech.ai/models/bindcraft/#ofoldx.models.bindcraft.validate_design_sequence
