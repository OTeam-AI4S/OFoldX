---
tags:
  - Biology
  - Protein
  - Antibody Design
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# OFAntibody

Pre-trained model for all-atom antibody and nanobody CDR backbone generation and antigen–antibody docking.

## Disclaimer

This is the **Official Release** of OFAntibody by Valhalla Technology.

The model is described in [De novo design of monoclonal and bispecific antibodies with OFAntibody](https://arxiv.org/abs/2610.09548) by the Valhalla Team.

The OFFICIAL repository of OFAntibody is at [OTeam-AI4S/OFAntibody](https://github.com/OTeam-AI4S/OFAntibody).

## Model Details

OFAntibody combines atom, canonical sequence, profile, hotspot, bond, relative-position, and intra-group [soft-template][ofoldx.models.ofantibody.OFAntibodyTemplateMode] C-alpha distogram features with a recycled Pairformer trunk, a multi-head EDM denoiser, and distogram and Protenix confidence heads.
The model predicts coordinates, pair distances, and confidence values.

The coordinate denoiser supports the `crystal`, `distill`, and `crystal_pdb` [heads][ofoldx.models.ofantibody.OFAntibodyHeadName].

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/ofantibody](https://huggingface.co/oteam/ofantibody)**: Antibody and nanobody CDR backbone generation and antigen–antibody docking model.

### Model Specification

| Pairformer Blocks | Trunk Passes | Shared Denoiser Blocks | Head-Specific Denoiser Blocks | Atom Decoder Blocks per Head | Confidence Blocks | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------------- | ------------ | ---------------------- | ----------------------------- | ---------------------------- | ----------------- | ------------------ | --------- | -------- |
| 48                | 10           | 8                      | 16                            | 3                            | 4                 | 635.151            | 1.065     | 0.531    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

The parameter count includes all three denoiser heads.

The sampler uses a step scale of `2.0` for `sigma_next >= 0.65` Å and `1.0` for `sigma_next < 0.65` Å.

### Links

- **Code**: [ofoldx.models.ofantibody](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/ofantibody)
- **Paper**: [De novo design of monoclonal and bispecific antibodies with OFAntibody](https://arxiv.org/abs/2610.09548)
- **Developed by**: Qinghan Wang, Zhiyuan Chen, Gang Du, Heqin Zhu, Weibo Zhao, Jianmin Wang, Yuntao Yu, Ziyi You, Lijun Lang, and Odin Zhang
- **Model type**: Pairformer-based all-atom antibody backbone generator and docking model with multi-head coordinate diffusion
- **Original Repository**: [OTeam-AI4S/OFAntibody](https://github.com/OTeam-AI4S/OFAntibody)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Backbone Design

You can use this model directly with a pipeline for antibody backbone generation and antigen–antibody docking using an existing `Structure` and `PositionSelection`:

```python
import ofoldx

pipeline = ofoldx.pipeline("design", model="oteam/ofantibody")
result = pipeline(structure, design=design, num_candidates=1, seed=1016)
```

The result contains predicted structures and confidence values.

## Training Details

### Training Data

OFAntibody was trained on three data sources: antibody–antigen crystal structures from SAbDab, ternary complex structures from PDB triplex, and an antibody–antigen complex distillation dataset derived from the Antigen Specific Antibody Database (ASD DB). The SAbDab training split used structures released before 16 August 2024, with a test split of structures released between 16 August 2024 and 15 October 2025. The PDB triplex training set used crystal structures collected up to 30 September 2021, with a test set of structures released between 1 May 2022 and 12 January 2023; SAbDab-overlapping structures were removed from both triplex splits. Distillation data were used only for training: SAbDab overlaps were removed, ColabFold MSAs were searched, AlphaFold2-Multimer generated five structures per antigen–antibody pair, and pairs with ipTM ≥ 0.7 were retained; for multi-domain or long-disordered antigens, AFragmenter split antigens by PAE and the highest-ipTM domain–antibody pair (ipTM ≥ 0.7) was kept. Triplex complexes were identified as one binder chain and two target chains from the same PDB entry with binder–target contacts ≤5 Å and deduplicated at 2 Å complex RMSD. Test sets excluded structures with ≥40% sequence similarity to training. Monoclonal training used SAbDab:distillation = 1:1 (without PDB triplex), whereas bispecific training used PDB triplex:SAbDab:distillation = 2:1:1. Training datasets were clustered and sampled by cluster category to avoid distribution bias.

### Training Procedure

OFAntibody is trained as an all-atom conditional coordinate-denoising model on antibody–antigen and ternary complex structures, using a recycled Pairformer trunk (48 blocks, 10 trunk passes), a multi-head EDM coordinate denoiser, and distogram and Protenix confidence heads. During training, binder and candidate target chains are identified at the chain level, all binder-chain tokens are treated as design tokens, and hotspot conditioning is randomly activated with probability ρ = 1/3; when disabled, all hotspot and binder-arm class labels are set to zero. When active, hotspot residues are independently sampled from each target chain's interface region, each hotspot token inherits its target-chain class, and each binder token inherits the class of the nearest sampled hotspot within distance threshold R, coupling hotspot sets to designated antibody binding arms (arm-aware multi-hotspot routing). Bispecific training additionally supplies format conditioning.

[`OFAntibodyLoss`][ofoldx.models.ofantibody.OFAntibodyLoss] and [`ofantibody_loss`][ofoldx.models.ofantibody.ofantibody_loss] implement the AlphaFold 3 Section 3.7 training objective following OpenFold3's default loss weights over [`OFAntibodyStructureTarget`][ofoldx.models.ofantibody.OFAntibodyStructureTarget], with trunk and coordinate inputs detached before the confidence head (Algorithm 31).

## Citation

```bibtex
@article{valhallateam2026ofantibody,
  author = {{Valhalla Team}},
  title = {De novo design of monoclonal and bispecific antibodies with OFAntibody},
  journal = {arXiv preprint arXiv:2610.09548},
  year = {2026},
  doi = {10.48550/arXiv.2610.09548},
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

Please contact the authors of the [OFAntibody paper](https://arxiv.org/abs/2610.09548) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.ofantibody.OFAntibodyHeadName]: https://ofoldx.valtech.ai/models/ofantibody/#ofoldx.models.ofantibody.OFAntibodyHeadName
[ofoldx.models.ofantibody.OFAntibodyLoss]: https://ofoldx.valtech.ai/models/ofantibody/#ofoldx.models.ofantibody.OFAntibodyLoss
[ofoldx.models.ofantibody.OFAntibodyStructureTarget]: https://ofoldx.valtech.ai/models/ofantibody/#ofoldx.models.ofantibody.OFAntibodyStructureTarget
[ofoldx.models.ofantibody.OFAntibodyTemplateMode]: https://ofoldx.valtech.ai/models/ofantibody/#ofoldx.models.ofantibody.OFAntibodyTemplateMode
[ofoldx.models.ofantibody.ofantibody_loss]: https://ofoldx.valtech.ai/models/ofantibody/#ofoldx.models.ofantibody.ofantibody_loss
