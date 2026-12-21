---
tags:
  - Biology
  - Protein
  - Conformational Ensembles
  - Diffusion
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# BioEmu

Pre-trained model for equilibrium protein conformational ensemble generation.

## Disclaimer

This is an UNOFFICIAL implementation of BioEmu, as described in [Scalable emulation of protein equilibrium ensembles with generative deep learning](https://www.science.org/doi/10.1126/science.adv9817) by Sarah Lewis, Tim Hempel, Jos&eacute; Jim&eacute;nez-Luna, Michael Gastegger, Yu Xie, Andrew Y. K. Foong, Victor Garc&iacute;a Satorras, Osama Abdin, and Bastiaan S. Veeling.

The OFFICIAL repository of BioEmu is at [microsoft/bioemu](https://github.com/microsoft/bioemu).

**The team releasing BioEmu did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

BioEmu is a diffusion model over protein backbone residue frames.
A DiG-style invariant point-attention score network conditioned on Evoformer-compatible single and pair embeddings predicts score fields for Cartesian frame translations and SO(3) frame rotations.
Reverse diffusion with a DPM-Solver or stochastic Heun denoiser samples an ensemble of backbone conformations (`N`, `CA`, `C`, `CB`, and `O` atoms) from the learned equilibrium distribution.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **[oteam/bioemu](https://huggingface.co/oteam/bioemu)**: Default BioEmu v1.1 model.
- **[oteam/bioemu-v1.0](https://huggingface.co/oteam/bioemu-v1.0)**: Earlier preprint checkpoint trained on 161k AFDB structures, 216 ms of MD, and 19k folding free-energy measurements.
- **[oteam/bioemu-v1.1](https://huggingface.co/oteam/bioemu-v1.1)**: Published Science paper checkpoint using the same AFDB and MD data with 502k folding free-energy measurements.
- **[oteam/bioemu-v1.2](https://huggingface.co/oteam/bioemu-v1.2)**: Checkpoint trained with 145.4 ms of MD and 1.3M folding free-energy measurements, adding learned residue-type and residue-pair embeddings.

### Model Specification

| Variant     | Attention Layers | Attention Heads | Model Width | Pair Width | Feed-Forward Width | Relative Position Buckets | Extra Residue Embeddings | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------- | ---------------- | --------------- | ----------- | ---------- | ------------------ | ------------------------- | ------------------------ | ------------------ | --------- | -------- |
| bioemu-v1.0 | 8                | 32              | 512         | 256        | 1024               | 64                        | No                       | 31.284             | 1.553     | 0.775    |
| bioemu-v1.1 | 8                | 32              | 512         | 256        | 1024               | 64                        | No                       | 31.284             | 1.553     | 0.775    |
| bioemu-v1.2 | 8                | 32              | 512         | 256        | 1024               | 64                        | Yes                      | 53.108             | 1.553     | 0.775    |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.bioemu](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/bioemu)
- **Paper**: [Scalable emulation of protein equilibrium ensembles with generative deep learning](https://www.science.org/doi/10.1126/science.adv9817)
- **Developed by**: Sarah Lewis, Tim Hempel, Jos&eacute; Jim&eacute;nez-Luna, Michael Gastegger, Yu Xie, Andrew Y. K. Foong, Victor Garc&iacute;a Satorras, Osama Abdin, Bastiaan S. Veeling, Iryna Zaporozhets, Yaoyi Chen, Soojung Yang, Adam E. Foster, Arne Schneuing, Jigyasa Nigam, Federico Barbero, Vincent Stimper, Andrew Campbell, Jason Yim, Marten Lienen, Yu Shi, Shuxin Zheng, Hannes Schulz, Usman Munir, Roberto Sordillo, Ryota Tomioka, Cecilia Clementi, and Frank No&eacute;
- **Model type**: DiG invariant point-attention diffusion model for protein equilibrium conformational ensembles
- **Original Repository**: [microsoft/bioemu](https://github.com/microsoft/bioemu)

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Conformational Ensemble Sampling

You can use this model directly with a pipeline to sample a protein equilibrium ensemble:

```python
import numpy as np
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("GYDPETGTWG", MonomerType.PROTEIN)
single_embeds = np.zeros((len("GYDPETGTWG"), 384), dtype=np.float32)
pair_embeds = np.zeros((len("GYDPETGTWG"), len("GYDPETGTWG"), 128), dtype=np.float32)
pipeline = ofoldx.pipeline("fold", model="oteam/bioemu")
result = pipeline(
    protein,
    single_embeds=single_embeds,
    pair_embeds=pair_embeds,
    num_samples=10,
    seed=1016,
)
for prediction in result.predictions:
    print(prediction.scores["physical_valid"], prediction.structure)
```

Explicit embeddings bypass the precomputed cache; alternatively populate `embedding.cache_dir` with `<sha256(sequence)>_single.npy` and `<sha256(sequence)>_pair.npy` files.
Sampling supports the `dpm` (default, 50 steps) and `heun` (100 steps) denoisers and returns a [`BioEmuFoldResult`][ofoldx.models.bioemu.BioEmuFoldResult].
By default, postprocessing filters unphysical samples; pass `filter_samples=False` to keep all samples.

## Training Details

### Training Data

BioEmu variants were trained on a curated, structurally diverse AlphaFold Database (AFDB) snapshot (July 2024) containing heterogeneous predicted structures clustered by sequence and structure, all-atom molecular dynamics (MD) simulations, and experimental protein folding stabilities.
bioemu-v1.0 used 161k AFDB structures, 216 ms of MD, and 19k folding free-energy measurements; bioemu-v1.1 (the Science paper model) used the same AFDB and MD data with 502k folding free-energy measurements; bioemu-v1.2 used the same AFDB data, 145.4 ms of MD, and 1.3M folding free-energy measurements.
MD data included in-house CATH-domain, octapeptide, and MEGAscale wildtype/mutant simulations plus public DDR1, SETD8, SARS-CoV-2, MHC2, and barnase–barstar trajectories; experimental stability measurements were taken from the MEGAscale dataset.

### Training Procedure

BioEmu uses a frozen pretrained AlphaFold 2 sequence encoder and trains a DiG invariant point-attention diffusion score model with denoising score matching on backbone residue frames.
AFDB pretraining maps each sequence cluster's representative sequence to sampled structures from that cluster, encouraging conformational diversity; loss is zeroed at insertion/deletion positions.
The main model is fine-tuned on 95% MD data mixed with 5% AFDB structures, adding property-prediction fine-tuning (PPFT) against experimental folding free energies; bioemu-v1.2 adds learned residue-type and residue-pair embeddings.

### Training Objectives in OFoldX

- **SE(3) denoising score matching** ([`BioEmuLoss`][ofoldx.models.bioemu.BioEmuLoss] / [`bioemu_loss`][ofoldx.models.bioemu.bioemu_loss]): prepares clean `(N, CA, C)` backbone frames in nanometers via `BioEmuProcessor.prepare_target` ([`BioEmuStructureTarget`][ofoldx.models.bioemu.BioEmuStructureTarget]), samples `t ~ U(eps_t, 1.0)`, corrupts translations with the cosine VP-SDE and rotations with the IGSO(3) SO(3) SDE, and scores variance-weighted translation DSM (`s_pos * sigma_t` vs. `-z`) together with score-norm-weighted SO(3) DSM (`s_rot / lambda_rot(t)` vs. `grad_R log p_t(R_t | R_0) / lambda_rot(t)`).
- **Property-prediction fine-tuning (PPFT)** ([`ppft_foldedness_loss`][ofoldx.models.bioemu.ppft_foldedness_loss]): reproduces `calc_ppft_loss` from `microsoft/bioemu` (`src/bioemu/training/loss.py` and `foldedness.py`) using a short differentiable DPM-Solver rollout from `max_time=0.99` to `mid_t`, a one-step gradient-retaining jump to `x_0`, fraction-of-native-contacts (FNC) foldedness estimation (`beta=5.0`, `delta=0.0`, `lambda=1.2`), and the unbiased cross-pair estimator `((sum d_i)^2 - sum d_i^2) / (n * (n - 1))` with `d_i = X_i - p*`.

## Citation

```bibtex
@article{bioemu2025,
  title = {Scalable emulation of protein equilibrium ensembles with generative deep learning},
  author = {Lewis, Sarah and Hempel, Tim and Jim{\'e}nez-Luna, Jos{\'e} and others},
  journal = {Science},
  pages = {eadv9817},
  year = {2025},
  doi = {10.1126/science.adv9817}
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

Please contact the authors of the [BioEmu paper](https://www.science.org/doi/10.1126/science.adv9817) for questions or comments on the paper/model.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.bioemu.BioEmuFoldResult]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuFoldResult
[ofoldx.models.bioemu.BioEmuLoss]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuLoss
[ofoldx.models.bioemu.BioEmuStructureTarget]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuStructureTarget
[ofoldx.models.bioemu.bioemu_loss]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.bioemu_loss
[ofoldx.models.bioemu.ppft_foldedness_loss]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.ppft_foldedness_loss
