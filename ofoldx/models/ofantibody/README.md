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

This is the **Official Release** of OFAntibody by the Valhalla Team.

The model is described in [De novo design of monoclonal and bispecific antibodies with OFAntibody](https://arxiv.org/abs/2610.09548) by Qinghan Wang, et al.

The OFFICIAL repository of OFAntibody is at [OTeam-AI4S/OFAntibody](https://github.com/OTeam-AI4S/OFAntibody).

> [!WARNING]
> OFAntibody checkpoint weights are **not publicly released**. Do not publish or upload converted OFAntibody parameter
> repositories to public model hubs.

## Model Details

OFAntibody combines atom, canonical sequence, profile, hotspot, bond, relative-position, and intra-group [soft-template][ofoldx.models.ofantibody.OFAntibodyTemplateMode] C-alpha distogram features with a recycled Pairformer trunk, a multi-head EDM denoiser, and distogram and Protenix confidence heads.
The model predicts coordinates, pair distances, and confidence values.

The coordinate denoiser supports the `crystal`, `distill`, and `crystal_pdb` [heads][ofoldx.models.ofantibody.OFAntibodyHeadName].

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Model Specification

| Pairformer Blocks | Trunk Passes | Shared Denoiser Blocks | Head-Specific Denoiser Blocks | Atom Decoder Blocks per Head | Confidence Blocks | Num Parameters (M) |
| ----------------- | ------------ | ---------------------- | ----------------------------- | ---------------------------- | ----------------- | ------------------ |
| 48                | 10           | 8                      | 16                            | 3                            | 4                 | 635.151            |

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

A local OFoldX repository converted from an authorized checkpoint is required.

The example assumes an existing `Structure` and `PositionSelection`.

You can use this model directly with a pipeline for antibody backbone generation and antigen–antibody docking:

```python
import ofoldx

pipeline = ofoldx.pipeline("design", model="./ofantibody")
result = pipeline(structure, design=design, num_candidates=1, seed=1016)
```

The result contains predicted structures and confidence values.

## Training Details

OFAntibody was trained with coordinate denoising conditioned on complex structures.

### Training Data

OFAntibody was trained on antibody–antigen crystal structures from SAbDab and predicted antibody–antigen complexes.
The bispecific model also used ternary complex crystal structures from the [PDB](https://www.rcsb.org/).
The SAbDab training structures were released before 16 August 2024, and the PDB training structures were collected up to 30 September 2021.

### Training Procedure

The training structures were clustered and sampled by cluster category.
OFAntibody learned to denoise coordinates conditioned on complex structures.

## Citation

```bibtex
@article{valhallateam2026ofantibody,
  author = {Valhalla Team},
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

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.ofantibody.OFAntibodyHeadName]: https://ofoldx.valtech.ai/models/ofantibody/#ofoldx.models.ofantibody.OFAntibodyHeadName
[ofoldx.models.ofantibody.OFAntibodyTemplateMode]: https://ofoldx.valtech.ai/models/ofantibody/#ofoldx.models.ofantibody.OFAntibodyTemplateMode
