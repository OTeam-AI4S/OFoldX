---
tags:
  - Biology
  - Protein
  - RNA
  - DNA
  - Small Molecule
  - Structure Prediction
  - Biomolecular Complex
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# Chai-1

Pre-trained model for all-atom structure prediction of proteins, nucleic acids, small molecules, ions, and covalent modifications.

## Disclaimer

This is an UNOFFICIAL implementation of Chai-1, as described in [Chai-1: Decoding the molecular interactions of life](https://www.biorxiv.org/content/10.1101/2024.10.10.615955) by the Chai Discovery team.

The OFFICIAL repository of Chai-1 is at [chaidiscovery/chai-lab](https://github.com/chaidiscovery/chai-lab).

**The team releasing Chai-1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

Chai-1 predicts all-atom biomolecular structures from sequences, small-molecule identities, ions, and covalent modifications.
A feature-embedding projection and local atom encoder build token and atom representations, a recycled MSA and Pairformer trunk refines them with template and ESM-2 conditioning, an all-atom diffusion module samples atomic coordinates, and a confidence head predicts pLDDT, PAE, PDE, and atom-distance bins.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/chai1](https://huggingface.co/oteam/chai1)**: Chai-1 all-atom structure prediction model bundled with its ESM-2 encoder.

### Model Specification

| Trunk Blocks | Template Blocks | MSA Stages | Diffusion Blocks | Confidence Blocks | Token Crop | MSA Depth | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | --------------- | ---------- | ---------------- | ----------------- | ---------- | --------- | ------------------ | --------- | -------- |
| 48           | 2               | 4          | 16               | 4                 | 768        | 16384     | 322.971            | 1.439     | 0.716    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.chai1](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/chai1)
- **Paper**: [Chai-1: Decoding the molecular interactions of life](https://www.biorxiv.org/content/10.1101/2024.10.10.615955)
- **Developed by**: Chai Discovery (Jacques Boitreaud, Jack Dent, Matthew McPartlon, Joshua Meier, Vinicius Reis, Alex Rogozhnikov, and Kevin Wu)
- **Model type**: Pairformer-based all-atom biomolecular structure predictor with coordinate diffusion and confidence heads
- **Original Repository**: [chaidiscovery/chai-lab](https://github.com/chaidiscovery/chai-lab)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

You can use this model directly with a pipeline for all-atom biomolecular structure prediction:

```python
import ofoldx
from ofoldx.io import read_structure

structure, report = read_structure("input.cif")
pipeline = ofoldx.pipeline("fold", model="oteam/chai1")
result = pipeline(structure, seed=1016)
```

The result contains predicted structures in sampling order and their available confidence values (`mean_plddt`, `ptm`, `plddt`, `pae`, `pde`, and `distogram`).
Supply alignments with `msa` and aligned templates with `templates`.

## Training Details

Chai-1 is trained for all-atom biomolecular structure prediction with diffusion, distogram, and confidence objectives following the AlphaFold 3 training strategy.

### Training Data

Chai-1 was trained on PDB structures with a release-date cutoff of 12 January 2021 and on AlphaFoldDB structures; templates were generated from PDB70 with the same cutoff.
MSAs were taken from OpenProteinSet or generated with jackhmmer on UniRef90, UniProt, MGnify, and reduced BFD.
The model adds a 3B-parameter protein language model embedding track (ESM-2) and constraint features for pockets, contacts, and docking distances.

### Training Procedure

Chai-1 was trained as a single model on 128 NVIDIA A100 GPUs with batch size 128 for 30 days.
It follows the AlphaFold 3 architecture and training strategy, with diffusion coordinate denoising and supervised distogram and confidence heads, using 3 recycles by default and 5 diffusion samples per run at inference.

Because the upstream Chai-1 repository is inference-only, [`Chai1Loss`][ofoldx.models.chai1.Chai1Loss] and [`chai1_loss`][ofoldx.models.chai1.chai1_loss] implement the AlphaFold 3 Section 3.7 objective following OpenFold3's default loss weights. Because [`Chai1Output`][ofoldx.models.chai1.Chai1Output] omits `resolved_logits`, experimentally resolved supervision is omitted; confidence inputs are detached before the confidence head following Algorithm 31.

## Citation

```bibtex
@article{Chai-1-Technical-Report,
  title = {Chai-1: Decoding the molecular interactions of life},
  author = {{Chai Discovery}},
  year = {2024},
  journal = {bioRxiv},
  doi = {10.1101/2024.10.10.615955}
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

Please contact the authors of the [Chai-1 paper](https://www.biorxiv.org/content/10.1101/2024.10.10.615955) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.chai1.Chai1Loss]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Loss
[ofoldx.models.chai1.Chai1Output]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.Chai1Output
[ofoldx.models.chai1.chai1_loss]: https://ofoldx.valtech.ai/models/chai1/#ofoldx.models.chai1.chai1_loss
