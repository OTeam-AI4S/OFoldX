---
tags:
  - Biology
  - Protein
  - Protein Design
  - Inverse Folding
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# BoltzGen

Pre-trained model for protein and peptide binder design through joint sequence and structure generation, optional sequence redesign, and refolding-based evaluation.

## Disclaimer

This is an UNOFFICIAL implementation of BoltzGen, as described in [BoltzGen: Toward Universal Binder Design](https://doi.org/10.1101/2025.11.20.689494) by Hannes Stark, Felix Faltings, MinGyu Choi, Yuxin Xie, Eunsu Hur, Timothy O'Donnell, Anton Bushuiev, and Talip Uçar.

The OFFICIAL repository of BoltzGen is at [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen).

**The team releasing BoltzGen did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

BoltzGen is an all-atom diffusion model for biomolecular binder design.
A recycled Pairformer combines atom, token, MSA, template, contact, binding-site and secondary-structure features before an EDM denoiser generates sequence and atomic coordinates together.
A separate inverse-folding model can redesign the sequence on the generated backbone.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/boltzgen-diverse](https://huggingface.co/oteam/boltzgen-diverse)**: The diverse structure generator.
- **[oteam/boltzgen-adherence](https://huggingface.co/oteam/boltzgen-adherence)**: The adherence structure generator.

### Model Specification

| Model                   | Representation Size | Trunk                                | Denoiser / Decoder Blocks | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------------- | ------------------- | ------------------------------------ | ------------------------- | ------------------ | --------- | -------- |
| Diverse / Adherence     | 384 / 128           | 64 Pairformer + 4 MSA Blocks         | 24 token Blocks           | 482.213            | 3.481     | 1.736    |
| Structure-trained small | 384 / 128           | 12 Miniformer + 3 MSA Blocks         | 8 token Blocks            | 136.886            | —         | —        |
| Inverse folding         | 128 / 128           | 6 graph encoder Blocks, 30 neighbors | 3 graph decoder Blocks    | 3.069              | —         | —        |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.boltzgen](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/boltzgen)
- **Paper**: [BoltzGen: Toward Universal Binder Design](https://doi.org/10.1101/2025.11.20.689494)
- **Developed by**: Hannes Stark, Felix Faltings, MinGyu Choi, Yuxin Xie, Eunsu Hur, Timothy O'Donnell, Anton Bushuiev, Talip Uçar, Saro Passaro, Weian Mao, Mateo Reveiz, Roman Bushuiev, Tally Portnoi, Tomáš Pluskal, Josef Sivic, Karsten Kreis, Arash Vahdat, Shamayeeta Ray, Jonathan T. Goldstein, Andrew Savinov, Jacob A. Hambalek, Anshika Gupta, Diego A. Taquiri-Diaz, Yaotian Zhang, Samuel J. Snyder, A. Katherine Hatstat, Angelika Arada, Nam Hyeong Kim, Haoyu Fan, Ethel Tackie-Yarboi, Dylan Boselli, Lee Schnaider, Chang C. Liu, Gene-Wei Li, Denes Hnisz, David M. Sabatini, William F. DeGrado, Jeremy Wohlwend, Gabriele Corso, Regina Barzilay, and Tommi Jaakkola
- **Model type**: Constraint-guided all-atom biomolecular diffusion and inverse folding
- **Original Repository**: [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Biomolecular Design

You can use this model directly with a pipeline for binder design with the `protein-anything` protocol:

```python
import ofoldx
from ofoldx.io import read_structure

structure, _ = read_structure("target.cif")
pipeline = ofoldx.pipeline("design", model="oteam/boltzgen")
result = pipeline(structure, protocol="protein-anything", total_len=120, num_candidates=20, seed=1016)
best = result.ranked_candidates[0]
```

The result contains the generated candidates, their evaluation scores, and ranked and diversity-selected views.
Screening uses the atoms present in each structure.
For single-chain redesign, interface scores do not describe an actual interface.

The other released protocols are `peptide-anything`, `protein-small_molecule`, `nanobody-anything`, `antibody-anything` and `protein-redesign`.
The default inverse folder is SolubleMPNN, or BoltzIF for `protein-small_molecule`.
Use `inverse_fold_model="boltzif"` to select BoltzIF or `inverse_fold_model=None` to retain the generated sequence and coordinates without inverse folding.

RNA and DNA can be fixed context but cannot be generated segments.
When inverse folding changes a residue's identity, the new side-chain coordinates remain unavailable until a later structure prediction.

### Downstream Use

#### Partial Workflows

Use `design_backbones()` for joint sequence and structure generation or `inverse_fold()` for sequence redesign without evaluation.
These operations return candidates in generation order; only the complete `design()` call provides analysis and ranking.
The full and [Miniformer](https://huggingface.co/oteam/boltzgen-structure-small) structure-generation pipelines and [BoltzIF](https://huggingface.co/oteam/boltzgen-inversefolding) are also independently callable.

See [`BoltzGenPipeline`][ofoldx.models.boltzgen.BoltzGenPipeline] for protocol and selection options.

## Training Details

BoltzGen trains an all-atom structure generator with an EDM diffusion objective and trains a separate structure-conditioned inverse-folding model.

### Training Data

BoltzGen uses a training mixture built from the Boltz-2 data pipeline: PDB experimental chains and interfaces (sampling weight 0.6; structures released before 1 June 2023, parsed as Biological Assembly 1, with CCD ligand conformers, AlphaFold 3-style filters, ColabFold MSAs, and PDB templates), AlphaFold DB distillation (weight 0.3; about 5 million AlphaFold2-predicted monomers with minimum global lDDT 0.5), and Boltz-1 distillation for protein–ligand (0.03), RNA (0.04), and DNA–protein (0.03) chains or interfaces.
Unlike Boltz-2, it excludes the upsampled antibody and TCR datasets.

### Training Procedure

The structure generator is trained with a diffusion objective over experimental and self-distilled structures: the loss combines a rigid-aligned denoising MSE, a bond-length loss, and a smooth lDDT loss with weight `w(t) = (t² + σ_data²) / (t · σ_data)²`; atom losses are weighted 1 for protein, 6 for DNA or RNA, and 11 for ligand atoms, and training noise is sampled from `σ_data exp(−1.2 + 1.5 N(0, 1))`.
Folding crops contain up to 768 residues, while generative tasks (binder design, motif scaffolding, and unconditional design) use crops of up to 512 residues to accommodate virtual-atom representations.
The model jointly learns folding, binder design, motif scaffolding, and unconditional generation by randomly selecting designed regions and sampling structure, binding-site, and secondary-structure conditioning.
A separate inverse-folding model (BoltzIF), similar to SolubleMPNN with six encoder layers, is trained on soluble protein structures excluding transmembrane and fibril proteins, with structures cropped to 1,024 amino acids; it redesigns sequences on generated backbones. The full coordinate objective is exposed as [`diffusion_loss`][ofoldx.models.boltzgen.diffusion_loss] for training and fine-tuning.

## Citation

```bibtex
@article{stark2025boltzgen,
  author = {Stark, Hannes and Faltings, Felix and Choi, MinGyu and others},
  title = {BoltzGen: Toward Universal Binder Design},
  year = {2025},
  doi = {10.1101/2025.11.20.689494},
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

Please contact the authors of the [BoltzGen paper](https://doi.org/10.1101/2025.11.20.689494) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.boltzgen.BoltzGenPipeline]: https://ofoldx.valtech.ai/models/boltzgen/#ofoldx.models.boltzgen.BoltzGenPipeline
[ofoldx.models.boltzgen.diffusion_loss]: https://ofoldx.valtech.ai/models/boltzgen/#ofoldx.models.boltzgen.diffusion_loss
