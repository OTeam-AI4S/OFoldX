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

This is an UNOFFICIAL implementation of [Scalable emulation of protein equilibrium ensembles with generative deep learning](https://www.science.org/doi/10.1126/science.adv9817) by Sarah Lewis, Tim Hempel, Jos&eacute; Jim&eacute;nez-Luna, Michael Gastegger, Yu Xie, Andrew Y. K. Foong, Victor Garc&iacute;a Satorras, Osama Abdin, and Bastiaan S. Veeling.

The OFFICIAL repository of BioEmu is at [microsoft/bioemu](https://github.com/microsoft/bioemu).

**The team releasing BioEmu did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

BioEmu is a diffusion model over protein backbone residue frames. A DiG-style invariant point-attention conditional score network, conditioned on precomputed Evoformer-compatible single and pair embeddings, predicts score fields for Cartesian frame translations and SO(3) frame rotations. Reverse diffusion with a DPM-Solver or stochastic Heun denoiser samples an ensemble of backbone conformations from the learned equilibrium distribution.

The OFoldX implementation accepts exactly one protein polymer chain. The 20 canonical residues are always supported; non-standard protein tokens (`U`, `O`, `X`, `B`, `Z`) are accepted by default (`allow_nonstandard_residues=True`), use the upstream ALA geometry-row fallback during backbone reconstruction, and are recorded as read-as-unknown in the `encoding_loss` provenance record. `J` is rejected. Multiple protein chains, non-protein polymer chains, and non-protein components are refused during preparation. Prepared residue-type node labels use the 72 canonical token classes of `ofoldx.data.tokenization.TOKENS`; trained BioEmu v1.2 residue and residue-pair embeddings are stored on the canonical 72-class token axis and 72 × 72 ordered-pair axis. Sampling emits multiple `FoldPrediction` structures in a `FoldResult`, reconstructed to backbone `N`, `CA`, `C`, `CB`, and `O` atoms in a centered frame, together with optional reverse-diffusion trajectory snapshots and physical-validity metadata.

The score network consumes Evoformer-compatible single `(L, single_dim)` and pair `(L, L, pair_dim)` embeddings whose widths come from `BioEmuEmbeddingConfig` (`single_dim=384` and `pair_dim=128` by default). These embedding channels are architecture-justified non-token inputs: they are validated, cast to the model device and dtype, and masked/projected for unavailable residues without remapping onto the canonical token vocabulary. OFoldX keeps embedding generation outside the score checkpoint and supports precomputed NumPy caches, a deterministic offline encoder, explicit embedding arrays, and a caller-provided embedding callable. Side-chain reconstruction and MD equilibration are not bundled; OFoldX emits backbone atoms and leaves side chains for downstream tools.

Unbatched dense inputs use a leading batch axis `B=1`. Dense `Tensor` batches and `danling.tensors.NestedTensor` ragged batches are accepted by `BioEmuInput`, `BioEmuModel`, and collated pipeline prepared inputs. `BioEmuModel.forward` returns a tensor-only `BioEmuScoreOutput` (`pos` and `node_orientations`) matching the dense or nested batch layout. `BioEmuModel.sample` returns a canonical tensor-only `TensorCollection` (`BioEmuSamplingOutput`) with `pos`, `node_orientations`, and optional nested `trajectory` as a `BioEmuTrajectory` whose fields are tensors with batch-leading times `(B, T)`. Sequence, sampler, filtering, and seed provenance live in the pipeline layer: `BioEmuPipeline.forward` returns a `BioEmuPipelineOutput` pairing the tensor-only sampling output with per-call metadata, and `BioEmuPipeline.postprocess` / `fold` place sequence fields and provenance in `BioEmuFoldResult.metadata`. Sampling chunks use the configured `sampling.reference_batch_size` and `sampling.reference_length` with the maximum residue length of a ragged batch for the quadratic batch-size rule; decoded `FoldResult` predictions are ordinary `Structure` objects in input order, and trajectory snapshots retain batch-leading dense or `NestedTensor` layout. Single targets prepare into one `PreparedInput`; pipeline `forward` and `postprocess` accept a sequence of prepared inputs collated with the shared training collator, and `fold` accepts a sequence of `Structure` targets as a batch.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **bioemu-v1.0**: earlier parameters used for the preprint, trained on 161k AFDB structures, 216 ms of MD, and 19k folding free-energy measurements.
- **bioemu-v1.1** (default): parameters used for the published Science paper, using the same AFDB and MD data as v1.0 with 502k folding free-energy measurements.
- **bioemu-v1.2**: parameters trained with the same AFDB data as v1.0, 145.4 ms of MD simulations, and 1.3M folding free-energy measurements. The architecture adds learned residue-type and residue-pair embeddings (`score_model.extra_residue_embeds=True`) on the canonical token and ordered-pair axes.

The OFoldX architecture defaults and converter target `bioemu-v1.1`. The converter infers learned residue-type and residue-pair embeddings from checkpoint keys and expands the released 30-slot residue embedding tables and 30 × 30 pair tables (stored in 1000-row form upstream) onto the canonical `len(TOKENS)` and `len(TOKENS) ** 2` axes with the shared `canonical_word_embeddings` helper.

### Model Specification

| Variant     | Attention Layers | Attention Heads | Model Width | Pair Width | Feed-Forward Width | Relative Position Buckets | Extra Residue Embeddings | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ----------- | ---------------- | --------------- | ----------- | ---------- | ------------------ | ------------------------- | ------------------------ | ------------------ | --------- | -------- |
| bioemu-v1.0 | 8                | 32              | 512         | 256        | 1024               | 64                        | No                       | 31.284             | 1.553     | 0.775    |
| bioemu-v1.1 | 8                | 32              | 512         | 256        | 1024               | 64                        | No                       | 31.284             | 1.553     | 0.775    |
| bioemu-v1.2 | 8                | 32              | 512         | 256        | 1024               | 64                        | Yes                      | 53.108             | 1.553     | 0.775    |

Parameter counts use `count_parameters` from `multimolecule.utils` on the OFoldX models; v1.2 includes the canonical 72-class residue and 72 × 72 ordered-pair embedding tables. FLOPs and MACs are single score-model forward estimates for a 16-residue protein with default 384-wide single and 128-wide pair embeddings, measured with `calculate_flops` and `calculate_macs` from `multimolecule.utils`. The reported FLOPs and MACs are identical for v1.0, v1.1, and v1.2 because the counted dense projections and attention operations are unchanged; v1.2's extra embedding tables contribute parameters and index lookups rather than counted matrix multiplications.

### Links

- **Code**: [ofoldx.models.bioemu](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/bioemu)
- **Paper**: [Scalable emulation of protein equilibrium ensembles with generative deep learning](https://www.science.org/doi/10.1126/science.adv9817)
- **Preprint**: [BioEmu: Scalable emulation of protein equilibrium ensembles with generative deep learning](https://doi.org/10.1101/2024.12.05.626885)
- **Developed by**: Sarah Lewis, Tim Hempel, Jos&eacute; Jim&eacute;nez-Luna, Michael Gastegger, Yu Xie, Andrew Y. K. Foong, Victor Garc&iacute;a Satorras, Osama Abdin, Bastiaan S. Veeling, Iryna Zaporozhets, Yaoyi Chen, Soojung Yang, Adam E. Foster, Arne Schneuing, Jigyasa Nigam, Federico Barbero, Vincent Stimper, Andrew Campbell, Jason Yim, Marten Lienen, Yu Shi, Shuxin Zheng, Hannes Schulz, Usman Munir, Roberto Sordillo, Ryota Tomioka, Cecilia Clementi, and Frank No&eacute;
- **Model type**: DiG invariant point-attention diffusion model for protein equilibrium conformational ensembles
- **Original Repository**: [microsoft/bioemu](https://github.com/microsoft/bioemu)

The OFoldX implementation follows canonical OFoldX model, preparation, and result contracts.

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
pipeline = ofoldx.pipeline("fold", model="./bioemu")
result = pipeline(
    protein,
    single_embeds=single_embeds,
    pair_embeds=pair_embeds,
    num_samples=10,
    seed=1016,
)
for prediction in result.predictions:
    print(prediction.scores["physical_valid"])
    print(prediction.structure)
print(result.metadata["num_physical_samples"])
```

Explicit embeddings bypass the precomputed cache; alternatively populate `embedding.cache_dir` with `<sha256(sequence)>_single.npy` and `<sha256(sequence)>_pair.npy` files.

[`BioEmuPipeline`][ofoldx.models.bioemu.BioEmuPipeline] returns a [`BioEmuFoldResult`][ofoldx.models.bioemu.BioEmuFoldResult] (`FoldResult` subclass) with one `FoldPrediction` per retained sample:

- `structure`: reconstructed backbone `N`, `CA`, `C`, `CB`, and `O` coordinates on the prepared target in a centered frame.
- `scores["physical_valid"]`: whether the sample passed the sequential C-alpha--C-alpha, sequential C-N, and non-local clash checks.
- `metadata`: sampler and batching settings (`sampler`, `num_samples`, `batch_size`, configured `reference_batch_size` and `reference_length`, `trajectory_stride`, `sequence_length` or batch `sequence_lengths`), pipeline additions (`filter_samples`, `seed`, `sequence`/`sequences`), and postprocessing counts (`num_samples_generated`, `num_physical_samples`, `num_samples_returned`, `physical_valid`, `physical_filtering_fallback`). These fields are owned by `BioEmuPipelineOutput` and `BioEmuFoldResult`, not by the tensor-only model sampling output; direct `BioEmuPipeline.postprocess` on a raw model output omits the pipeline-added filtering/seed fields and returned/valid counts.
- `trajectory`: optional [`BioEmuTrajectory`][ofoldx.models.bioemu.BioEmuTrajectory] with diffusion times `(B, T)`, frame translations, and frame rotations for retained samples; it retains a leading batch axis in dense or batch-leading `NestedTensor` layout.

By default `sampling.filter_samples` is `True` (matching upstream), so postprocessing drops unphysical samples while still reporting per-prediction physical validity. Disable filtering per call with `filter_samples=False` or in configuration to return all samples. If no sample passes the physical checks, OFoldX keeps all samples, emits a warning, and records `metadata["physical_filtering_fallback"] = True`.

Sampling supports the `dpm` (default, 50 steps) and `heun` (100 steps) denoisers. Sampling chunk scaling is configured through `sampling.reference_batch_size` and `sampling.reference_length`; per-call overrides include `num_samples`, `num_sampling_steps`, `sampler`, `noise_scale`, `return_trajectory`, `trajectory_stride`, and `filter_samples`. Pass either `seed` or a PyTorch `generator`. Direct `BioEmuModel.denoise` also exposes `record_grad_steps` for selecting DPM steps whose score evaluations retain gradients; `BioEmuModel.sample` is inference-only. `BioEmuPipeline.forward` returns a `BioEmuPipelineOutput` whose `sampling` field holds the tensor-only `BioEmuSamplingOutput` and whose `metadata` field carries per-call sampler/batching/filtering/seed provenance; `pos`, `node_orientations`, `trajectory`, and `num_samples` are available as convenience properties on the pipeline output.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to prepared features or raw sampling outputs:

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.bioemu import (
    BioEmuEmbeddingConfig,
    BioEmuPipeline,
    BioEmuProcessor,
    BioEmuProcessorConfig,
)
from ofoldx.models.bioemu.convert import convert_bioemu_model

model = convert_bioemu_model(
    "checkpoints/bioemu-v1.1/checkpoint.ckpt",
    config_path="config.yaml",
)
processor = BioEmuProcessor.from_model(
    model,
    config=BioEmuProcessorConfig(embedding=BioEmuEmbeddingConfig(encoder_kind="deterministic")),
)
pipeline = BioEmuPipeline(model=model, processor=processor)

protein = polymer_sequence("GYDPETGTWG", MonomerType.PROTEIN)
prepared = processor.prepare_input(protein)
with torch.no_grad():
    output = pipeline.forward(
        prepared,
        num_samples=4,
        seed=1016,
        filter_samples=False,
    )
result = pipeline.postprocess(prepared, output)
```

#### Embeddings

The processor defaults to `encoder_kind="precomputed"`, which reads `<sha256(sequence)>_single.npy` and `<sha256(sequence)>_pair.npy` from `embedding.cache_dir`. Use `encoder_kind="deterministic"` for seeded offline features or `encoder_kind="callable"` with a callable adapter passed via `prepare_input(..., encoder=...)` or `processor.embedding_encoder`. Explicit `single_embeds` and `pair_embeds` arrays bypass cache resolution and are shape- and finiteness-checked; supplying them together with `encoder` is rejected.

#### Processor Configuration

[`BioEmuProcessorConfig`][ofoldx.models.bioemu.BioEmuProcessorConfig] controls `embedding`, `max_sequence_length`, and `allow_nonstandard_residues`. Set `max_sequence_length` to reject longer inputs with `model_capacity`. Standard residues are always accepted; `U`, `O`, `X`, `B`, and `Z` are accepted by default and rejected only when `allow_nonstandard_residues=False`. Accepted non-standard residues, including `X`, are recorded as read-as-unknown in the `encoding_loss` provenance record and map to the ALA geometry row (upstream `restype_order.get(x, 0)` fallback) during backbone reconstruction. Prepared `BioEmuInput.node_labels` are canonical token IDs of `ofoldx.data.tokenization.TOKENS`, and the residue-geometry lookup used for backbone reconstruction is a separate 21-row non-token channel.

#### Checkpoint Conversion

Convert a released BioEmu checkpoint and configuration into an OFoldX repository from the command line:

```bash
python -m ofoldx.models.bioemu.convert \
  --checkpoint_path checkpoints/bioemu-v1.1/checkpoint.ckpt \
  --config_path config.yaml \
  --output_dir bioemu
```

Configuration parsing accepts only the `score_model`, `sdes`, `denoiser`, `embedding`, and `sampling` sections and the `node_orientations`/`pos` SDE keys. The public configuration sections are [`BioEmuScoreModelConfig`][ofoldx.models.bioemu.BioEmuScoreModelConfig], [`BioEmuSdeConfig`][ofoldx.models.bioemu.BioEmuSdeConfig], [`BioEmuSo3SdeConfig`][ofoldx.models.bioemu.BioEmuSo3SdeConfig], [`BioEmuPositionSdeConfig`][ofoldx.models.bioemu.BioEmuPositionSdeConfig], [`BioEmuDenoiserConfig`][ofoldx.models.bioemu.BioEmuDenoiserConfig], [`BioEmuDpmConfig`][ofoldx.models.bioemu.BioEmuDpmConfig], [`BioEmuHeunConfig`][ofoldx.models.bioemu.BioEmuHeunConfig], [`BioEmuEmbeddingConfig`][ofoldx.models.bioemu.BioEmuEmbeddingConfig], [`BioEmuSamplingConfig`][ofoldx.models.bioemu.BioEmuSamplingConfig], and [`BioEmuProcessorConfig`][ofoldx.models.bioemu.BioEmuProcessorConfig]. Unknown top-level or SDES keys are rejected, and upstream Feynman-Kac/SMC steering configurations, including an explicit top-level `steering` section or top-level/nested steering denoiser artifacts (`_target_`, `fk_potentials`, `steering_config`, or `potentials`), are unsupported and rejected with a `value_invalid` error.

## Training Details

### Training Data

BioEmu variants were trained on a curated, structurally diverse AlphaFold Database (AFDB) snapshot (July 2024) containing heterogeneous predicted structures clustered by sequence and structure, all-atom molecular dynamics (MD) simulations, and experimental protein folding stabilities. The upstream model card reports: bioemu-v1.0 used 161k AFDB structures, 216 ms of MD, and 19k folding free-energy measurements; bioemu-v1.1 (the Science paper model) used the same AFDB and MD data with 502k folding free-energy measurements; bioemu-v1.2 used the same AFDB data, 145.4 ms of MD, and 1.3M folding free-energy measurements. MD data included in-house CATH-domain, octapeptide, and MEGAscale wildtype/mutant simulations plus public DDR1, SETD8, SARS-CoV-2, MHC2, and barnase–barstar trajectories; experimental stability measurements were taken from the MEGAscale dataset (about 776k extracted entries, with checkpoint-specific subsets used). DESRES fast-folding simulations (12 proteins) were used only for a separate fine-tuned model.

### Training Procedure

BioEmu uses a frozen pretrained AlphaFold2 sequence encoder and trains a DiG invariant point-attention diffusion score model with denoising score matching on backbone residue frames. AFDB pretraining maps each sequence cluster's representative sequence to sampled structures from that cluster, encouraging conformational diversity; loss is zeroed at insertion/deletion positions. The main model is fine-tuned on 95% MD data mixed with 5% AFDB structures, adding property-prediction fine-tuning (PPFT) against experimental folding free energies; MD frames are reweighted toward equilibrium using Markov state models or experimental foldedness, and batches are grouped by total residue count (up to 1024 or 2048 depending on stage). A separate model was fine-tuned on 12 DESRES fast-folding proteins, and bioemu-v1.2 adds learned residue-type and residue-pair embeddings.

## Citation

```bibtex
@article{bioemu2025,
  title={Scalable emulation of protein equilibrium ensembles with generative deep learning},
  author={Lewis, Sarah and Hempel, Tim and Jim{\'e}nez-Luna, Jos{\'e} and Gastegger, Michael and Xie, Yu and Foong, Andrew YK and Satorras, Victor Garc{\'\i}a and Abdin, Osama and Veeling, Bastiaan S and Zaporozhets, Iryna and Chen, Yaoyi and Yang, Soojung and Foster, Adam E. and Schneuing, Arne and Nigam, Jigyasa and Barbero, Federico and Stimper, Vincent and Campbell, Andrew and Yim, Jason and Lienen, Marten and Shi, Yu and Zheng, Shuxin and Schulz, Hannes and Munir, Usman and Sordillo, Roberto and Tomioka, Ryota and Clementi, Cecilia and No{\'e}, Frank},
  journal={Science},
  pages={eadv9817},
  year={2025},
  publisher={American Association for the Advancement of Science},
  doi={10.1126/science.adv9817}
}
```

```bibtex
@article{lewis2024bioemu,
  title={Scalable emulation of protein equilibrium ensembles with generative deep learning},
  author={Lewis, Sarah and Hempel, Tim and Jim{\'e}nez-Luna, Jos{\'e} and Gastegger, Michael and Xie, Yu and Foong, Andrew YK and Satorras, Victor Garc{\'\i}a and Abdin, Osama and Veeling, Bastiaan S and Zaporozhets, Iryna and Chen, Yaoyi and Yang, Soojung and Schneuing, Arne and Nigam, Jigyasa and Barbero, Federico and Stimper, Vincent and Campbell, Andrew and Yim, Jason and Lienen, Marten and Shi, Yu and Zheng, Shuxin and Schulz, Hannes and Munir, Usman and Tomioka, Ryota and Clementi, Cecilia and No{\'e}, Frank},
  journal={bioRxiv},
  year={2024},
  doi={10.1101/2024.12.05.626885}
}
```

> [!NOTE]
> The artifacts distributed by OFoldX are part of the OFoldX project.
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the BioEmu authors for questions about the upstream model and paper.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream BioEmu repository is distributed under the MIT License. The OFoldX implementation is an original reimplementation in the OFoldX model interface rather than a copy of the upstream source; the upstream license text is retained by the converter in converted repositories.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.bioemu.BioEmuDpmConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuDpmConfig
[ofoldx.models.bioemu.BioEmuDenoiserConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuDenoiserConfig
[ofoldx.models.bioemu.BioEmuEmbeddingConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuEmbeddingConfig
[ofoldx.models.bioemu.BioEmuFoldResult]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuFoldResult
[ofoldx.models.bioemu.BioEmuHeunConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuHeunConfig
[ofoldx.models.bioemu.BioEmuPipeline]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuPipeline
[ofoldx.models.bioemu.BioEmuPositionSdeConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuPositionSdeConfig
[ofoldx.models.bioemu.BioEmuProcessorConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuProcessorConfig
[ofoldx.models.bioemu.BioEmuSdeConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuSdeConfig
[ofoldx.models.bioemu.BioEmuSo3SdeConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuSo3SdeConfig
[ofoldx.models.bioemu.BioEmuSamplingConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuSamplingConfig
[ofoldx.models.bioemu.BioEmuScoreModelConfig]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuScoreModelConfig
[ofoldx.models.bioemu.BioEmuTrajectory]: https://ofoldx.valtech.ai/models/bioemu/#ofoldx.models.bioemu.BioEmuTrajectory
