---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# ImmuneBuilder

Pre-trained model family for all-atom structure prediction of antibodies, nanobodies, and T-cell receptors, including ABodyBuilder2, NanoBodyBuilder2, TCRBuilder2, and TCRBuilder2+.

## Disclaimer

This is an UNOFFICIAL implementation of ImmuneBuilder, as described in [ImmuneBuilder: Deep-Learning models for predicting the structures of immune proteins](https://doi.org/10.1038/s42003-023-04927-7) by Brennan Abanades and [T-cell receptor structures and predictive models reveal comparable alpha and beta chain structural diversity despite differing genetic complexity](https://doi.org/10.1038/s42003-025-07708-6) by Nele P. Quast.

The OFFICIAL repository of ImmuneBuilder is at [oxpig/ImmuneBuilder](https://github.com/oxpig/ImmuneBuilder).

**The team releasing ImmuneBuilder did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

ImmuneBuilder predicts all-atom immune-receptor structures from amino-acid sequences without templates or multiple sequence alignments.
Each variant is an ensemble of four independently trained invariant-point-attention structure modules predicting 14 atom slots per residue.
Member Cα traces are aligned to estimate per-residue disagreement, and predictions are ranked by increasing ensemble error.
Optional OpenMM and PDBFixer refinement is disabled by default (`refinement.enabled=False`).

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/abodybuilder2](https://huggingface.co/oteam/abodybuilder2)**: ABodyBuilder2 antibody structure prediction for heavy (`H`) and light (`L`) chains.
- **[oteam/nanobodybuilder2](https://huggingface.co/oteam/nanobodybuilder2)**: NanoBodyBuilder2 nanobody structure prediction for a single heavy (`H`) chain.
- **[oteam/tcrbuilder2](https://huggingface.co/oteam/tcrbuilder2)**: TCRBuilder2 T-cell receptor structure prediction with the original weights for beta (`B`) and alpha (`A`) chains.
- **[oteam/tcrbuilder2-plus](https://huggingface.co/oteam/tcrbuilder2-plus)**: TCRBuilder2+ T-cell receptor structure prediction with updated weights for beta (`B`) and alpha (`A`) chains.

### Model Specification

| Variant          | Registry ID        | Chains | Ensemble Members | Member Embedding Sizes | Num Layers | Num Attention Heads | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ---------------- | ------------------ | ------ | ---------------- | ---------------------- | ---------- | ------------------- | ------------------ | --------- | -------- |
| ABodyBuilder2    | `abodybuilder2`    | H, L   | 4                | 128, 256, 256, 256     | 8          | 12                  | 87.974             | 0.315     | 0.157    |
| NanoBodyBuilder2 | `nanobodybuilder2` | H      | 4                | 128, 256, 256, 256     | 8          | 12                  | 87.974             | 0.315     | 0.157    |
| TCRBuilder2      | `tcrbuilder2`      | B, A   | 4                | 128, 128, 256, 256     | 8          | 12                  | 68.815             | 0.249     | 0.124    |
| TCRBuilder2+     | `tcrbuilder2_plus` | B, A   | 4                | 256, 256, 128, 128     | 8          | 12                  | 68.815             | 0.249     | 0.124    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.immunebuilder](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/immunebuilder)
- **Paper**: [ImmuneBuilder: Deep-Learning models for predicting the structures of immune proteins](https://doi.org/10.1038/s42003-023-04927-7), [T-cell receptor structures and predictive models reveal comparable alpha and beta chain structural diversity despite differing genetic complexity](https://doi.org/10.1038/s42003-025-07708-6)
- **Developed by**: Brennan Abanades, Wing Ki Wong, Fergus Boyles, Guy Georges, Alexander Bujotzek, Charlotte M. Deane, Nele P. Quast, Bora Guloglu, Vijaykumar Karuppiah, Stephen Harper, and Matthew I. J. Raybould
- **Model type**: Ensemble invariant-point-attention all-atom immune-receptor structure prediction
- **Original Repository**: [oxpig/ImmuneBuilder](https://github.com/oxpig/ImmuneBuilder)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

You can use this model directly with a pipeline for immune-receptor all-atom structure prediction.
Antibody FASTA inputs use `>H` and `>L` records, nanobody inputs use one `>H` record, and TCR inputs use `>B` and `>A` records.

```python
import ofoldx

pipeline = ofoldx.pipeline("fold", model="oteam/abodybuilder2")
result = pipeline("antibody.fasta")
prediction = result.predictions[0]
print(prediction.scores["ensemble_error"], prediction.metrics["error_estimate"].values)
```

Replace the repository ID with `oteam/nanobodybuilder2`, `oteam/tcrbuilder2`, or `oteam/tcrbuilder2-plus` for the other variants.

## Training Details

### Training Data

ABodyBuilder2 used 7,084 antibody structures from SAbDab (31 July 2021) with 49 Rosetta Antibody Benchmark validation antibodies and 34 test structures.
NanoBodyBuilder2 used 1,935 nanobody structures from SAbDab (10 July 2022).
TCRBuilder2 used 704 TCR variable domains from STCRDab (20 May 2022); TCRBuilder2+ extended this set with 204 Immunocore TCR structures to 881 alpha/beta TCR structures for training.

### Training Procedure

Each variant trains four independent AlphaFold-Multimer-style structure modules (8 IPA update blocks) with clamped FAPE, structural-violation, and torsion losses using RAdam, batch size 64, and cosine annealing with warm restarts.
For TCRBuilder2+, ten models were trained with partially randomized validation sets and the four models with lowest combined alpha/beta-chain RMSD were selected.
Training objectives are exposed as [`ImmuneBuilderLoss`][ofoldx.models.immunebuilder.ImmuneBuilderLoss], [`immunebuilder_loss`][ofoldx.models.immunebuilder.immunebuilder_loss], and [`ImmuneBuilderStructureTarget`][ofoldx.models.immunebuilder.ImmuneBuilderStructureTarget].

## Citation

```bibtex
@article{abanades2023immunebuilder,
  author = {Abanades, Brennan and Wong, Wing Ki and Boyles, Fergus and others},
  title = {ImmuneBuilder: Deep-Learning models for predicting the structures of immune proteins},
  journal = {Communications Biology},
  volume = {6},
  number = {1},
  pages = {575},
  year = {2023},
  doi = {10.1038/s42003-023-04927-7}
}

@article{quast2025tcr,
  author = {Quast, Nele P. and Abanades, Brennan and Guloglu, Bora and others},
  title = {T-cell receptor structures and predictive models reveal comparable alpha and beta chain structural diversity despite differing genetic complexity},
  journal = {Communications Biology},
  volume = {8},
  number = {1},
  pages = {362},
  year = {2025},
  doi = {10.1038/s42003-025-07708-6}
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

Please contact the authors of the [ImmuneBuilder paper](https://doi.org/10.1038/s42003-023-04927-7) and the [TCRBuilder2+ paper](https://doi.org/10.1038/s42003-025-07708-6) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.immunebuilder.ImmuneBuilderLoss]: https://ofoldx.valtech.ai/models/immunebuilder/#ofoldx.models.immunebuilder.ImmuneBuilderLoss
[ofoldx.models.immunebuilder.ImmuneBuilderStructureTarget]: https://ofoldx.valtech.ai/models/immunebuilder/#ofoldx.models.immunebuilder.ImmuneBuilderStructureTarget
[ofoldx.models.immunebuilder.immunebuilder_loss]: https://ofoldx.valtech.ai/models/immunebuilder/#ofoldx.models.immunebuilder.immunebuilder_loss
