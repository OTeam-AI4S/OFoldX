---
tags:
  - Biology
  - Protein
  - Protein Design
  - Structure Prediction
  - Antibody
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RFantibody

Pre-trained model family for structure-based de novo antibody and nanobody design, combining antibody-conditioned RFdiffusion backbone generation, ProteinMPNN CDR sequence design, and antibody-conditioned RF2 structure prediction.

## Disclaimer

This is an UNOFFICIAL implementation of RFantibody, as described in [Atomically accurate de novo design of antibodies with RFdiffusion](https://doi.org/10.1038/s41586-025-09721-5) by Nathaniel R. Bennett, Joseph L. Watson, Robert J. Ragotte, Andrew J. Borst, DéJenaé L. See, Connor Weidle, Riti Biswas, and Yutong Yu.

The OFFICIAL repository of RFantibody is at [RosettaCommons/RFantibody](https://github.com/RosettaCommons/RFantibody).

**The team releasing RFantibody did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RFantibody couples three models:

1. **Antibody RFdiffusion** generates HLT antibody or nanobody docks against a target from a framework scaffold, target structure, CDR loop length directives, and optional target hotspots.
2. **ProteinMPNN** designs the CDR loop sequences on the generated backbone while keeping framework and target residues fixed.
3. **Antibody RF2** predicts the antibody-target complex structure and reports per-residue pLDDT, pairwise PAE, interface PAE, and binder probability for in-silico filtering.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/rfantibody](https://huggingface.co/oteam/rfantibody)**: Bundled RFantibody workflow combining Antibody RFdiffusion, ProteinMPNN, and Antibody RF2.

### Model Specification

| Component            | Architecture                                                                                |
| -------------------- | ------------------------------------------------------------------------------------------- |
| Antibody RFdiffusion | RoseTTAFold denoiser with 4 extra, 32 main, and 4 refinement blocks; 50 diffusion timesteps |
| Antibody RF2         | 4 extra, 36 main, and 4 refinement blocks; 10 recycles; pair-attention binder head          |
| ProteinMPNN          | 128 hidden channels, 3 encoder and 3 decoder blocks, 48 neighbors, noise 0.2                |
| Total parameters (M) | 134.465                                                                                     |
| FLOPs (G)            | 0.232                                                                                       |
| MACs (G)             | 0.115                                                                                       |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.rfantibody](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rfantibody)
- **Paper**: [Atomically accurate de novo design of antibodies with RFdiffusion](https://doi.org/10.1038/s41586-025-09721-5)
- **Developed by**: Nathaniel R. Bennett, Joseph L. Watson, Robert J. Ragotte, Andrew J. Borst, DéJenaé L. See, Connor Weidle, Riti Biswas, Yutong Yu, Ellen L. Shrock, Russell Ault, Philip J. Y. Leung, Buwei Huang, Inna Goreshnik, John Tam, Kenneth D. Carr, Benedikt Singer, Cameron Criswell, Basile I. M. Wicky, Dionne Vafeados, Mariana Garcia Sanchez, Ho Min Kim, Susana Vázquez Torres, Sidney Chan, Shirley M. Sun, Timothy T. Spear, Yi Sun, Keelan O'Reilly, John M. Maris, Nikolaos G. Sgourakis, Roman A. Melnyk, Chang C. Liu, and David Baker
- **Model type**: Antibody-conditioned RFdiffusion backbone generation, ProteinMPNN CDR sequence design, and RF2 structure prediction
- **Original Repository**: [RosettaCommons/RFantibody](https://github.com/RosettaCommons/RFantibody)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Antibody Design Workflow

Load the antibody pipeline and run the generate-design-refold workflow on an HLT antibody-target complex:

```python
import ofoldx

pipeline = ofoldx.pipeline("design", model="oteam/rfantibody")
result = pipeline.design_antibody(
    "complex_remark.pdb",
    design_loops="H1:,H2:,H3:5|8-10,L1:,L2:,L3:",
    hotspots=[("T", 42), ("T", 43)],
    num_candidates=4,
    num_sequences=4,
    num_recycles=10,
    seed=1016,
)
candidate = result.best
print(candidate.metrics["mean_plddt"], candidate.metrics["mean_pae"])
```

## Training Details

RFantibody combines three independently trained models: an antibody-conditioned RFdiffusion backbone generator, a fine-tuned RoseTTAFold2 (RF2) structure predictor, and the pretrained ProteinMPNN inverse-folding model.

### Training Data

Antibody RFdiffusion and RF2 were fine-tuned on SAbDab antibody structures (before 13 January 2023), TCR–pMHC complexes from VDJdb, and PDB heterodimeric loop-mediated interfaces (before 2 August 2021).
RF2 stage 2 added 35% in-house de novo miniprotein binder/yeast-display examples.
ProteinMPNN uses the released pretrained inverse-folding model trained on PDB protein backbones.

### Training Procedure

Antibody RFdiffusion was fine-tuned with `LFrame`, `L2D`, and `LMLM` losses on crop size 768 for 70 epochs.
Antibody RF2 was fine-tuned in two stages with distogram, FAPE, pLDDT, bond geometry, van der Waals, MLM, PAE, and pBind losses.
ProteinMPNN designs CDR sequences with framework and target residues fixed.

> **Training provenance:** Upstream `RosettaCommons/RFantibody` did not release training scripts. OFoldX provides a paper-based training implementation for the Antibody RFdiffusion denoiser via [`RfAntibodyLoss`][ofoldx.models.rfantibody.RfAntibodyLoss], [`rfantibody_loss`][ofoldx.models.rfantibody.rfantibody_loss], and [`RfAntibodyStructureTarget`][ofoldx.models.rfantibody.RfAntibodyStructureTarget] following Bennett et al. (2024/2025): Cα denoising MSE, rotation-matrix frame MSE, `c6d` distogram/orientation cross-entropy, and masked sequence recovery cross-entropy (`LMLM`).

## Citation

```bibtex
@article{bennett2025atomically,
  author = {Bennett, Nathaniel R. and Watson, Joseph L. and Ragotte, Robert J. and others},
  title = {Atomically accurate de novo design of antibodies with RFdiffusion},
  journal = {Nature},
  volume = {649},
  number = {8095},
  pages = {183--193},
  year = {2025},
  doi = {10.1038/s41586-025-09721-5}
}

@article{watson2023denovo,
  author = {Watson, Joseph L. and Juergens, David and Bennett, Nathaniel R. and others},
  title = {De novo design of protein structure and function with RFdiffusion},
  journal = {Nature},
  volume = {620},
  number = {7976},
  pages = {1089--1100},
  year = {2023},
  doi = {10.1038/s41586-023-06415-8}
}

@article{dauparas2022robust,
  author = {Dauparas, Justas and Anishchenko, Ivan and Bennett, Nathaniel and others},
  title = {Robust deep learning-based protein sequence design using ProteinMPNN},
  journal = {Science},
  volume = {378},
  number = {6615},
  pages = {49--56},
  year = {2022},
  doi = {10.1126/science.add2187}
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

Please contact the authors of the [RFantibody paper](https://doi.org/10.1038/s41586-025-09721-5) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rfantibody.RfAntibodyLoss]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyLoss
[ofoldx.models.rfantibody.rfantibody_loss]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.rfantibody_loss
[ofoldx.models.rfantibody.RfAntibodyStructureTarget]: https://ofoldx.valtech.ai/models/rfantibody/#ofoldx.models.rfantibody.RfAntibodyStructureTarget
