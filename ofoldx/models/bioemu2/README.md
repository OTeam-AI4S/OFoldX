---
tags:
  - Biology
  - Biomolecular Structures
  - Conformational Ensembles
  - Diffusion
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# BioEmu2

Pre-trained all-atom diffusion model for biomolecular structure prediction, equilibrium ensemble sampling, and time-lagged propagation.

## Disclaimer

This is an UNOFFICIAL implementation of BioEmu2, as described in [BioEmu2: Scalable Emulation of Biomolecular Dynamics](https://arxiv.org/abs/2611.27924) by Michael Gastegger, Adam E. Foster, Jos&eacute; Jim&eacute;nez-Luna, Tim Hempel, Sarah Lewis, Yu Xie, Lixin Sun, Iryna Zaporozhets, J. Thorben Frank, Yaoyi Chen, Michael Plainer, Ludwig Winkler, Pedro B. P. S. Reis, and Sven H. Giese.

The OFFICIAL repository of BioEmu2 is at [microsoft/bioemu2](https://github.com/microsoft/bioemu2).

**The team releasing BioEmu2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

BioEmu2 is an all-atom EDM diffusion model over Cartesian atom coordinates combining a PairMixer sequence trunk, an atom attention encoder, a distogram head, and a dual-stream atom/token diffusion module.
It supports proteins, RNA, DNA, ligands, and branched components in both `structure` (`step_scale=1.5`) and `equilibrium` (`step_scale=1.0`) modes, as well as time-lagged propagation conditioned on a starting conformation.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/bioemu2](https://huggingface.co/oteam/bioemu2)**: BioEmu2 preview checkpoint for structure prediction, equilibrium ensemble sampling, and dynamics propagation.

### Model Specification

| Token Width | Pair Width | MSA Blocks | PairMixer Blocks | Atom Width | Diffusion Width | Diffusion Blocks | Distogram Bins | FLOPs (G) | MACs (G) |
| ----------- | ---------- | ---------- | ---------------- | ---------- | --------------- | ---------------- | -------------- | --------- | -------- |
| 384         | 256        | 4          | 48               | 128        | 768             | 16               | 64             | 14.064    | 7.019    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.bioemu2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/bioemu2)
- **Paper**: [BioEmu2: Scalable Emulation of Biomolecular Dynamics](https://arxiv.org/abs/2611.27924)
- **Developed by**: Michael Gastegger, Adam E. Foster, Jos&eacute; Jim&eacute;nez-Luna, Tim Hempel, Sarah Lewis, Yu Xie, Lixin Sun, Iryna Zaporozhets, J. Thorben Frank, Yaoyi Chen, Michael Plainer, Ludwig Winkler, Pedro B. P. S. Reis, Sven H. Giese, Roberto Sordillo, Victor Garc&iacute;a Satorras, Eray Inanc, Kacper Kapu&sacute;niak, Soojung Yang, Rishwanth Raghu, Rachel Kim, Gabriel Dernbach, Deniz Gunceler, Hannes Schulz, Bonnie Kruft, Marwin Segler, Christopher M. Bishop, Cecilia Clementi, Ryota Tomioka, and Frank No&eacute;
- **Model type**: All-atom EDM diffusion score model
- **Original Repository**: [microsoft/bioemu2](https://github.com/microsoft/bioemu2)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction and Equilibrium Sampling

You can use this model directly with a pipeline for structure prediction or equilibrium ensemble sampling:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("GYDPETGTWG", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="oteam/bioemu2")
result = pipeline(protein, mode="structure", num_samples=4, seed=1016)
```

Pass `mode="equilibrium"` for conformational ensemble sampling, and optionally supply `msa` or `contacts`.
The pipeline returns a [`BioEmu2FoldResult`][ofoldx.models.bioemu2.BioEmu2FoldResult] with decoded structures in generation order.

## Training Details

### Training Data

BioEmu2 was trained on experimental PDB structures (Boltz-1 preprocessing; 189,745 training systems), Microsoft-generated molecular dynamics trajectories (MSR_cath2, MSR_cath3, MSR_cath_dimers, MSR_heterodimers, MSR_pdbbind2020, MSR_pdbbind2020_apo_free, and MSR_megasim_merge), AI-predicted structures from the AlphaFold Protein Structure Database (monomers, homodimer multiconformation, and heterodimer multiconformation), and Teddymer structures.

### Training Procedure

BioEmu2 is a conditional EDM diffusion score model over all-atom Cartesian coordinates pairing a 4-block MSA and 48-block PairMixer trunk with a 16-block dual-stream atom/token structure module.
A shared EDM denoising loss trains structure prediction, equilibrium sampling, and time propagation by conditioning on method flags, optional contacts, and optional starting structures and lag times.
Inference uses EDM reverse diffusion with `step_scale=1.5` for structure prediction and `step_scale=1.0` for equilibrium sampling.

### Training Objectives in OFoldX

Because the BioEmu2 preview release does not publish full loss-term weighting coefficients or training code, OFoldX aligns its training entry point ([`BioEmu2Loss`][ofoldx.models.bioemu2.BioEmu2Loss] / [`bioemu2_loss`][ofoldx.models.bioemu2.bioemu2_loss]) with standard EDM / AlphaFold 3-family coordinate-denoising objectives via `ofoldx.functions.diffusion.loss`: rigidly aligned weighted EDM MSE (weight `4.0`), smooth atom lDDT (weight `1.0`), covalent bond-length MSE (weight `4.0`), and representative-token distogram cross-entropy (weight `0.03`).
`BioEmu2Processor.prepare_target` constructs [`BioEmu2StructureTarget`][ofoldx.models.bioemu2.BioEmu2StructureTarget] on the window-padded model atom axis, and `BioEmu2Model.forward(..., target=target)` performs rigid target augmentation and log-normal EDM noise sampling (`noise_log_mean=-1.2`, `noise_log_std=1.5`), returning [`BioEmu2Output`][ofoldx.models.bioemu2.BioEmu2Output].

## Citation

```bibtex
@article{gastegger2026bioemu2,
  title = {BioEmu2: Scalable Emulation of Biomolecular Dynamics},
  author = {Gastegger, Michael and Foster, Adam E. and Jim{\'e}nez-Luna, Jos{\'e} and others},
  journal = {arXiv preprint arXiv:2611.27924},
  year = {2026},
  doi = {10.48550/arXiv.2611.27924}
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

Please contact the authors of the [BioEmu2 paper](https://arxiv.org/abs/2611.27924) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.bioemu2.BioEmu2FoldResult]: https://ofoldx.valtech.ai/models/bioemu2/#ofoldx.models.bioemu2.BioEmu2FoldResult
[ofoldx.models.bioemu2.BioEmu2Loss]: https://ofoldx.valtech.ai/models/bioemu2/#ofoldx.models.bioemu2.BioEmu2Loss
[ofoldx.models.bioemu2.BioEmu2Output]: https://ofoldx.valtech.ai/models/bioemu2/#ofoldx.models.bioemu2.BioEmu2Output
[ofoldx.models.bioemu2.BioEmu2StructureTarget]: https://ofoldx.valtech.ai/models/bioemu2/#ofoldx.models.bioemu2.BioEmu2StructureTarget
[ofoldx.models.bioemu2.bioemu2_loss]: https://ofoldx.valtech.ai/models/bioemu2/#ofoldx.models.bioemu2.bioemu2_loss
