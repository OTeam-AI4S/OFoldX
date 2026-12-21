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

This is an UNOFFICIAL implementation of [BioEmu2: Scalable Emulation of Biomolecular Dynamics](https://arxiv.org/abs/2611.27924) by Michael Gastegger, Adam E. Foster, José Jiménez-Luna, Tim Hempel, Sarah Lewis, Yu Xie, Lixin Sun, Iryna Zaporozhets, J. Thorben Frank, Yaoyi Chen, Michael Plainer, Ludwig Winkler, Pedro B. P. S. Reis, and Sven H. Giese.

The OFFICIAL repository of BioEmu2 is at [microsoft/bioemu2](https://github.com/microsoft/bioemu2), and the released `bioemu2-preview` checkpoint is hosted at [microsoft/bioemu2](https://huggingface.co/microsoft/bioemu2).

**The team releasing BioEmu2 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

BioEmu2 is an all-atom diffusion model over Cartesian atom coordinates. Its score network combines a PairMixer sequence trunk (an MSA module followed by pair-only triangle-multiplication and transition blocks), an atom attention encoder aggregated to token inputs, a distance-distogram head, and a dual-stream atom/token diffusion module interleaved with cross-stream coupling transitions. Prediction and sampling use the same model through EDM preconditioning and a Heun reverse-diffusion schedule.

The OFoldX implementation supports protein, RNA, DNA, ligand, and branched components through OFoldX's canonical molecular systems. Standard polymer residues are residue tokens centred on C-alpha or C1'; non-standard polymer components and non-polymer components are one token per heavy atom. Every token, one-hot, MSA profile, and MSA class axis uses the 72 canonical classes of [`ofoldx.data.tokenization.TOKENS`](https://ofoldx.valtech.ai/), with terminal capping atoms (OXT/OP3) and hydrogens excluded from model features.

Two matched sampling modes are exposed:

- `equilibrium` uses upstream `md` method conditioning and `step_scale=1.0` for conformational ensemble sampling.
- `structure` uses upstream `non-md` method conditioning and `step_scale=1.5` for structure prediction.

Optional MSA pools or exact plans, residue/atom contact conditioning, experimental method conditioning, and companion-frame dynamics conditioning are represented in the prepared input. The released checkpoint's dynamics-conditioning weights are loaded, and `BioEmu2Model.propagate` samples time-lagged endpoints conditioned on a starting conformation. The MoE/context-parallel, inference-time steering, physicality filtering, and upstream MSA-search/embedding-cache layers are not bundled; OFoldX's canonical MSA preparation, decoding, and results interfaces replace them.

### Model Specification

| Field                           | Value                                              |
| ------------------------------- | -------------------------------------------------- |
| Token width                     | 384                                                |
| Pair width                      | 256                                                |
| MSA width                       | 128 (4 MSA blocks)                                 |
| PairMixer blocks                | 48                                                 |
| Atom width / atom-pair width    | 128 / 16                                           |
| Diffusion internal single width | 768                                                |
| Diffusion blocks                | 16                                                 |
| Atom / token attention heads    | 4 / 16                                             |
| Distogram bins                  | 64                                                 |
| EDM schedule                    | `sigma_min=4e-4`, `sigma_max=160`, `sigma_data=16` |
| Canonical token vocabulary      | 72 classes (`len(TOKENS)`)                         |
| Canonical input feature width   | 533 (`384 + 72 + 72 + 1 + 4`)                      |
| FLOPs (G)                       | 14.064                                             |
| MACs (G)                        | 7.019                                              |

FLOPs and MACs are single-forward estimates for the default architecture on the small synthetic input used by the model API example, measured with `count_parameters`, `calculate_flops`, and `calculate_macs` from `multimolecule.utils`.

### Links

- **Code**: [ofoldx.models.bioemu2](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/bioemu2)
- **Paper**: [BioEmu2: Scalable Emulation of Biomolecular Dynamics](https://arxiv.org/abs/2611.27924)
- **Upstream source**: [microsoft/bioemu2](https://github.com/microsoft/bioemu2)
- **Checkpoint**: [microsoft/bioemu2 bioemu2-preview](https://huggingface.co/microsoft/bioemu2/tree/main/checkpoints/bioemu2-preview)
- **Developed by**: Michael Gastegger, Adam E. Foster, José Jiménez-Luna, Tim Hempel, Sarah Lewis, Yu Xie, Lixin Sun, Iryna Zaporozhets, J. Thorben Frank, Yaoyi Chen, Michael Plainer, Ludwig Winkler, Pedro B. P. S. Reis, Sven H. Giese, Roberto Sordillo, Victor García Satorras, Eray Inanc, Kacper Kapuśniak, Soojung Yang, Rishwanth Raghu, Rachel Kim, Gabriel Dernbach, Deniz Gunceler, Hannes Schulz, Bonnie Kruft, Marwin Segler, Christopher M. Bishop, Cecilia Clementi, Ryota Tomioka, and Frank Noé
- **Model type**: All-atom EDM diffusion score model
- **License**: Upstream model and code are MIT licensed; OFoldX implementation and documentation are AGPL-3.0-or-later.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.

### Direct Use

#### Structure Prediction and Equilibrium Sampling

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("GYDPETGTWG", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="./bioemu2-preview")
result = pipeline(protein, mode="structure", num_samples=4, seed=1016)
for prediction in result.predictions:
    print(prediction.structure)
print(result.metadata)
```

[`BioEmu2Pipeline`][ofoldx.models.bioemu2.BioEmu2Pipeline] accepts OFoldX structures, polymer sequences, recipes, inline recipes, and paths through `resolve_structure_input`. Preparation accepts optional `msa` (pools by instance or an exact `MsaCollection` plan), `contacts` (`BioEmu2Contact` endpoints), `mode`, and `method` conditioning. `fold` returns [`BioEmu2FoldResult`][ofoldx.models.bioemu2.BioEmu2FoldResult], a [`FoldResult`][ofoldx.results.FoldResult] subclass with decoded [`FoldPrediction`][ofoldx.results.FoldPrediction] structures in generation order and sampling metadata.

```python
result = pipeline(
    protein,
    mode="equilibrium",
    num_samples=8,
    num_sampling_steps=100,
    seed=1016,
)
```

### Downstream Use

#### Processor and Model API

```python
import torch
from ofoldx.models.bioemu2 import BioEmu2Model, BioEmu2Processor
from ofoldx.models.bioemu2.convert import convert_bioemu2_model

model = convert_bioemu2_model(
    "checkpoints/bioemu2-preview/checkpoint.ckpt",
    config_path="checkpoints/bioemu2-preview/config.yaml",
)
processor = BioEmu2Processor.from_model(model)
prepared = processor.prepare_input(structure, mode="equilibrium")
with torch.no_grad():
    output = model.sample(prepared.features, num_samples=4, generator=torch.Generator().manual_seed(1016))
```

`BioEmu2Model.embed` computes reusable trunk embeddings; `compute_static_context` and `denoise` expose the coordinate-dependent diffusion path; `sample` runs EDM reverse diffusion; and `propagate` conditions endpoints on starting coordinates and a nanosecond lag time.

The processor emits canonical token ids, residue-type one-hot features, MSA token ids, MSA one-hot profile features, deletion-mean/deletion-value/has-deletion features, paired-MSA flags, MSA masks, token bond adjacency, contact-class one-hot features and thresholds, method conditioning, reference atom/geometry features, and atom-window padding information.

#### Checkpoint Conversion

```bash
python -m ofoldx.models.bioemu2.convert \
  --checkpoint_path checkpoints/bioemu2-preview/checkpoint.ckpt \
  --config_path checkpoints/bioemu2-preview/config.yaml \
  --output_dir bioemu2-preview
```

## Training Details

### Training Data

BioEmu2 was trained on experimental PDB structures (Boltz-1 preprocessing; 189,745 training systems), Microsoft-generated molecular dynamics trajectories (MSR_cath2, 886; MSR_cath3, 4,136; MSR_cath_dimers, 7,164; MSR_heterodimers, 1,272; MSR_pdbbind2020, 3,036; MSR_pdbbind2020_apo_free, 2,770; MSR_megasim_merge, 170 systems), AI-predicted structures from the AlphaFold Protein Structure Database (AFDB monomers, 7,231,107; AFDB homodimer multiconformation, 753,271; AFDB heterodimer multiconformation, 22,157), and Teddymer structures (50,651), as documented in the upstream model card. The upstream model card states that training used only publicly available data and data generated in-house by Microsoft, with no specially licensed datasets; training took place in August–September 2026.

### Training Procedure

BioEmu2 is a conditional EDM diffusion score model over all-atom Cartesian coordinates that pairs a sequence trunk (4 MSA blocks and 48 PairMixer blocks producing token and pair embeddings) with a 16-block dual-stream atom/token structure module. A shared EDM denoising loss trains structure prediction, equilibrium sampling, and time propagation: the trunk conditions on a method flag (`structure` versus `equilibrium`), optional token–token contacts, and for dynamics a starting structure `x_t` and lag time `τ` via implicit transfer-operator conditioning. For a fraction of training samples, pairs `(x_t, x_{t+τ})` are drawn from the same MD trajectory, rigidly aligned, and given 0.1 Å noise on the starting structure; remaining MD frames serve as independent equilibrium examples with dynamics conditioning masked (`τ = ∞`). The model has approximately 500M parameters; inference uses EDM reverse diffusion with structure sharpening (`step_scale=1.5`) or equilibrium sampling (`step_scale=1.0`).

## Known Limitations

- Upstream context-parallel (multi-GPU) sampling, inference-time steering/guidance samplers, and protein physicality filters are not ported. Sampling runs on the single-device OFoldX model path.
- MSA row pairing follows OFoldX's `pair_msas` / `msa_rows` conventions rather than reimplementing upstream ColabFold A3M tokenization. Upstream's 4092-row default depth limit is preserved as the processor limit.
- Non-standard polymer residues and SMILES-defined ligand components use OFoldX's canonical reference atom names and conformer embedding; upstream CCD atom names are preserved for archive/CCD components, while atom-name features for SMILES-defined ligands can differ from upstream's canonical-rank naming.
- Upstream tiling, precision, and cuequivariance-specific kernel options are ignored in favor of OFoldX's backend-dispatched implementations (`backend="auto"` selects OOps where available and never requires cuEquivariance).

## Citation

```bibtex
@article{gastegger2026bioemu2,
  title={BioEmu2: Scalable Emulation of Biomolecular Dynamics},
  author={Gastegger, Michael and Foster, Adam E. and Jim{\'e}nez-Luna, Jos{\'e} and Hempel, Tim and Lewis, Sarah and Xie, Yu and Sun, Lixin and Zaporozhets, Iryna and Frank, J. Thorben and Chen, Yaoyi and Plainer, Michael and Winkler, Ludwig and Reis, Pedro B. P. S. and Giese, Sven H. and Sordillo, Roberto and Garc{\'i}a Satorras, Victor and Inanc, Eray and Kapu{\'s}niak, Kacper and Yang, Soojung and Raghu, Rishwanth and Kim, Rachel and Dernbach, Gabriel and Gunceler, Deniz and Schulz, Hannes and Kruft, Bonnie and Segler, Marwin and Bishop, Christopher M. and Clementi, Cecilia and Tomioka, Ryota and No{\'e}, Frank},
  journal={arXiv preprint arXiv:2611.27924},
  year={2026},
  doi={10.48550/arXiv.2611.27924}
}
```

```bibtex
@software{chen2026ofoldx,
  author = {Chen, Zhiyuan},
  title  = {OFoldX},
  year   = {2026},
  url    = {https://github.com/OTeam-AI4S/OFoldX},
}
```

If you use BioEmu2, cite the BioEmu2 paper and the upstream release and model card at [microsoft/bioemu2](https://github.com/microsoft/bioemu2).

## License

The OFoldX implementation and documentation are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

The upstream BioEmu2 repository and checkpoint are distributed under the MIT License. The converter retains the upstream license text in converted repositories.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.bioemu2.BioEmu2FoldResult]: https://ofoldx.valtech.ai/models/bioemu2/#ofoldx.models.bioemu2.BioEmu2FoldResult
[ofoldx.models.bioemu2.BioEmu2Pipeline]: https://ofoldx.valtech.ai/models/bioemu2/#ofoldx.models.bioemu2.BioEmu2Pipeline
[ofoldx.results.FoldPrediction]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldPrediction
[ofoldx.results.FoldResult]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldResult
