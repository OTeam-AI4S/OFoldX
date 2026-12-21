---
tags:
  - Biology
  - RNA
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# RhoFold+

Pre-trained model for single-RNA three-dimensional structure prediction.

## Disclaimer

This is an UNOFFICIAL implementation of [Accurate RNA 3D structure prediction using a language model-based deep learning approach](https://www.nature.com/articles/s41592-024-02487-0) by Tao Shen, Zhihang Hu, Siqi Sun, Di Liu, and Yu Li.

The OFFICIAL repository of RhoFold+ is at [ml4bio/RhoFold](https://github.com/ml4bio/RhoFold).

**The team releasing RhoFold+ did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

OFoldX implements RhoFold+ as [`RhoFoldModel`][ofoldx.models.rhofold.RhoFoldModel], which embeds an RNA query and optional RNA MSA with a frozen RNA-FM representation, refines the MSA and pair representations through a recycled Evoformer-style trunk, and predicts backbone frames, torsion angles, all-atom residue coordinates, per-residue pLDDT, a secondary-structure probability map, and three 40-bin pairwise distance maps.

The OFoldX implementation accepts exactly one standard RNA polymer chain (A, C, G, and U) per RNA target. Modified or non-standard RNA residues, multiple RNA chains within a target, and other polymer chains are refused during preparation. Non-polymer components other than water are excluded from the RNA token axis and lose their coordinates when predictions are decoded. Water is excluded by the [`RHO_FOLD_LAYOUT`][ofoldx.models.rhofold.RHO_FOLD_LAYOUT] layout. Prepared features carry explicit `token_mask` and `msa_mask` fields; dense batches run on the caller's padding and masks, while `ofoldx.models.training.collate` builds batch-first `danling.tensors.NestedTensor` fields along the declared RNA length and MSA depth ragged axes. Pipeline preparation, execution, and decoding operate on one target per call; prepared inputs can be batched directly at the model boundary with `ofoldx.models.training.collate`. Outputs carry the leading batch size and use batch-first dense shapes `(B, num_blocks, L, 7)` for frames (and analogous `(B, ...)` shapes for angles and single representations); ragged outputs are batch-first `NestedTensor` fields whose per-target elements preserve the same sequence axes (for example, `backbone_frames` elements are `(num_blocks, L_i, 7)`).

The model input token axis uses the OFoldX canonical 72 token classes of `ofoldx.data.tokenization.TOKENS`. RNA reference conformer coordinates, atom ordering, and torsion-atom metadata are loaded through the shared chemistry reference accessor in `ofoldx.functions.chemistry`. Preparation emits canonical token class IDs for both the MSA and RNA-FM inputs. Checkpoint conversion regenerates the 17-row source RNA MSA token embeddings (the shared MSA/query table, pair embedding table, and structure-module refinement table) and the 25-row source RNA-FM token embedding—dropping the unused padding/`<null>` rows—onto the 72 canonical classes, maps the checkpoint parameter names onto the canonical OFoldX module hierarchy, rebuilds the deterministic pair-position frequency buffer, and re-indexes positional embeddings for the canonical padding class.

The model preserves the active floating-point dtype of the parameters and prepared features (`torch.float32` by default). The released checkpoint and reference parity checks use `float32`; higher-precision and reduced-precision runs are supported but may differ numerically from the upstream `float32` graph.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

One architecture variant is exposed under the `rhofold` model family.

### Model Specification

| MSA Depth | Trunk Blocks | Recycling Cycles | Pair Width | MSA Width | Single Width | Structure Module Blocks | Residue Coordinate Slots | Distance Bins | Num Parameters (M) | FLOPs (G) | MACs (G) |
| --------- | ------------ | ---------------- | ---------- | --------- | ------------ | ----------------------- | ------------------------ | ------------- | ------------------ | --------- | -------- |
| 128       | 12           | 10               | 128        | 256       | 384          | 8                       | 23                       | 40            | 126.552            | 16.940    | 8.433    |

Parameter counts include the frozen RNA-FM encoder and are measured with `multimolecule.utils.count_parameters(model, trainable=False)`. FLOPs and MACs are single-forward estimates for a 16-residue single RNA chain with one recycling cycle, measured with `multimolecule.utils.calculate_flops` and `multimolecule.utils.calculate_macs`.

### Links

- **Code**: [ofoldx.models.rhofold](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rhofold)
- **Paper**: [Accurate RNA 3D structure prediction using a language model-based deep learning approach](https://www.nature.com/articles/s41592-024-02487-0)
- **Developed by**: Tao Shen, Zhihang Hu, Siqi Sun, Di Liu, Felix Wong, Jiuming Wang, Jiayang Chen, Yixuan Wang, Liang Hong, Jin Xiao, Liangzhen Zheng, Tejas Krishnamoorthi, Irwin King, Sheng Wang, Peng Yin, James J. Collins, and Yu Li
- **Model type**: RNA-FM-conditioned Evoformer and invariant-point-attention RNA structure predictor
- **Original Repository**: [ml4bio/RhoFold](https://github.com/ml4bio/RhoFold)
- **Checkpoint**: released `rhofold_pretrained_params.pt` parameters from [ml4bio/RhoFold](https://github.com/ml4bio/RhoFold)

The OFoldX implementation is a native PyTorch rewrite of RhoFold+ adapted to OFoldX model, preparation, and result contracts. Checkpoint conversion maps released source parameter names onto the canonical OFoldX module hierarchy while preserving the source weights and numeric graph.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

Run single-RNA structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

rna = polymer_sequence("ACGUACGU", MonomerType.RNA)
pipeline = ofoldx.pipeline("fold", model="./rhofold")
result = pipeline(rna)
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"])
print(prediction.structure)
```

Pass RNA MSA pools by instance, an exact `MsaCollection`, or an A3M/aligned FASTA path with the `msa` keyword argument. Set `RhoFoldProcessorConfig(single_sequence=True)` to ignore supplied alignments and fold the query sequence alone; the pipeline then skips resolving an MSA path. Supplying an MSA whose query row does not match the target sequence is refused. Inference is deterministic. Supplying `seed` (bounded to `[0, 2**31 - 1]`) or `generator` to `fold` controls only the reference-conformer embedding stream used for missing coordinates during preparation. The two arguments are mutually exclusive and do not add coordinate sampling. A supplied `generator` advances once to seed the preparation stream; that stream advances only when the target needs missing-reference embedding. Pipeline preparation, forward, and decoding operate on one target per call; prepared inputs can be batched directly at the model boundary with `ofoldx.models.training.collate` using the declared MSA and sequence ragged axes.

[`RhoFoldPipeline`][ofoldx.models.rhofold.RhoFoldPipeline] returns a `FoldResult` with one `FoldPrediction` for the prepared target:

- `structure`: decoded coordinates on the prepared target in a new frame. Unpredicted atoms have unavailable coordinates.
- `scores["mean_plddt"]`: mean per-residue pLDDT on the `0--100` scale.
- `metrics["plddt"]`: per-residue pLDDT on the `0--100` scale.
- `pair_metrics["secondary_structure_probability"]`: sigmoid secondary-structure probability map.
- `pair_metrics["phosphorus_distance_probabilities"]`, `pair_metrics["c4_distance_probabilities"]`, and `pair_metrics["nitrogen_distance_probabilities"]`: softmax probabilities over the 40 distance bins in the final axis.

The raw [`RhoFoldOutput`][ofoldx.models.rhofold.RhoFoldOutput] exposes `backbone_frames`, `unnormalized_torsion_angles`, `torsion_angles`, `single_representation`, `residue_plddt`, `mean_plddt`, `secondary_structure_logits`, `phosphorus_distance_logits`, `c4_distance_logits`, `nitrogen_distance_logits`, `coordinates`, and `c1_coordinates`. Dense outputs are batch-first with leading batch size `B` (`backbone_frames` `(B, num_blocks, L, 7)`, torsion angles `(B, num_blocks, L, num_angles, 2)`, single representations `(B, num_blocks, L, single_size)`, residue `plddt` `(B, L)`, pair logits `(B, num_bins, L, L)`, `coordinates` `(B, L * num_atom_slots, 3)`, and `c1_coordinates` `(B, L, 3)`). For ragged inputs every sequence-axis field is a batch-first `NestedTensor` with per-target elements: `backbone_frames` `(num_blocks, L_i, 7)`, torsion angles `(num_blocks, L_i, num_angles, 2)`, single representations `(num_blocks, L_i, single_size)`, residue `plddt` `(L_i,)`, pair logits `(num_bins, L_i, L_i)`, `coordinates` `(L_i * num_atom_slots, 3)`, and `c1_coordinates` `(L_i, 3)`; `mean_plddt` remains a dense `(B,)` tensor.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs:

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.rhofold import RhoFoldPipeline, RhoFoldProcessor
from ofoldx.models.rhofold.convert import convert_rhofold_model

model = convert_rhofold_model("rhofold_pretrained_params.pt")
processor = RhoFoldProcessor.from_model(model)
pipeline = RhoFoldPipeline(model=model, processor=processor)

rna = polymer_sequence("ACGUACGU", MonomerType.RNA)
prepared = pipeline.prepare(rna)
with torch.no_grad():
    output = model.sample(prepared.features)
decoded = pipeline.postprocess(prepared, output)
```

[`RhoFoldProcessor`][ofoldx.models.rhofold.RhoFoldProcessor] builds a [`RhoFoldInput`][ofoldx.models.rhofold.RhoFoldInput] from the prepared structure and MSA features, [`RhoFoldModel`][ofoldx.models.rhofold.RhoFoldModel] folds them into a [`RhoFoldOutput`][ofoldx.models.rhofold.RhoFoldOutput], and [`RhoFoldConfig`][ofoldx.models.rhofold.RhoFoldConfig] defines the architecture while [`RhoFoldProcessorConfig`][ofoldx.models.rhofold.RhoFoldProcessorConfig] configures input processing and optional relaxation.

#### Optional Relaxation

Coordinate relaxation is disabled by default. Relaxation is requested through [`RhoFoldProcessorConfig`][ofoldx.models.rhofold.RhoFoldProcessorConfig] with `relax=True` and `amber_relax=True` (the default; `relax=True` with `amber_relax=False` is rejected), plus `relax_steps` and `relax_energy_tolerance` (OpenMM energy tolerance in kJ/mol). This opt-in relaxation protocol is an OFoldX adaptation of upstream's unconditional `relax_steps` path. OFoldX lazily imports OpenMM and minimizes the decoded RNA with an Amber RNA force field; if OpenMM or the force field is unavailable, the decoded prediction is returned unchanged. Package import never requires OpenMM.

#### Checkpoint Conversion

Convert the released `rhofold_pretrained_params.pt` checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rhofold.convert \
  --checkpoint_path rhofold_pretrained_params.pt \
  --output_dir rhofold
```

`ofoldx.models.rhofold.convert.convert_rhofold_checkpoint` and `ofoldx.models.rhofold.convert.convert_rhofold_model` call `ofoldx.models.rhofold.convert.load_reference_state` and `ofoldx.models.rhofold.convert.translate_rhofold_state`, which unwrap the top-level `model` state, strip any distributed `module.` prefix, translate source parameter names onto the canonical OFoldX module hierarchy, expand token-indexed MSA, refinement, pair, and RNA-FM encoder embeddings from the source RNA MSA and RNA-FM alphabets onto the 72 canonical token classes, re-index positional embeddings for the canonical padding class, rebuild the deterministic pair-position frequency buffer from configuration, and drop the training-only RNA-FM language-model and contact heads that are not part of the folding graph. Missing, unexpected, duplicate, or non-tensor entries are rejected as `checkpoint_invalid`.

## Training Details

### Training Data

RhoFold+ was trained on 5,583 single-chain RNA chains curated from the PDB using the BGSU representative sets of RNA structures (version 2022-04-13) and clustered with CD-HIT at 80% sequence similarity into 782 unique sequence clusters. Its RNA-FM encoder was pretrained on RNAcentral100, a deduplicated set of over 23.7 million non-coding RNA sequences from RNAcentral (T replaced by U; CD-HIT-EST at 100% similarity). To expand structural supervision, 27,732 sequences of 16–256 nucleotides with ground-truth secondary structure were collected from RNAStralign and bpRNA-1M; RhoFold+ was first trained on PDB data, then retrained on a mixture of 25% PDB data and 75% self-distillation data, masking pseudo-label residues with predicted pLDDT below 0.7 and uniformly subsampling MSAs for distilled examples.

### Training Procedure

RNA-FM is a 12-block transformer encoder (640 hidden size, 20 attention heads) pretrained with BERT-style masked language modeling, masking 15% of nucleotide tokens (80% mask token, 10% random, 10% unchanged) for one month on eight 80 GB A100 GPUs with a 0.0001 base learning rate, an inverse-square-root schedule, 0.01 weight decay, and 10,000 warm-up steps. RhoFold+ combines RNA-FM embeddings with Infernal/rMSA MSAs (up to 256 sequences) in a recycled Rhoformer trunk and an AlphaFold2-style invariant-point-attention structure module that predicts backbone frames and four torsion angles. The loss combines 5% masked-token recovery, 40-bin pairwise distance distributions for P, C4, and N atoms, secondary-structure prediction, FAPE, base-pair pseudo-atom distance constraints, clash penalties, and pLDDT prediction. Training used Adam at learning rate 0.0003 for 300,000 iterations (1,600 epochs) with 10,000 warm-up steps, polynomial decay, batch size 16, and 0.1 dropout in the Rhoformer and structure modules.

## Citation

```bibtex
@article{shen2024rhofold,
  author = {Shen, Tao and Hu, Zhihang and Sun, Siqi and Liu, Di and Wong, Felix and Wang, Jiuming and Chen, Jiayang and Wang, Yixuan and Hong, Liang and Xiao, Jin and Zheng, Liangzhen and Krishnamoorthi, Tejas and King, Irwin and Wang, Sheng and Yin, Peng and Collins, James J. and Li, Yu},
  title = {Accurate RNA 3D structure prediction using a language model-based deep learning approach},
  journal = {Nature Methods},
  volume = {21},
  number = {12},
  pages = {2287--2298},
  year = {2024},
  doi = {10.1038/s41592-024-02487-0},
}
```

```bibtex
@article{chen2022rnafm,
  author = {Chen, Jiayang and Hu, Zhihang and Sun, Siqi and Tan, Qingxiong and Wang, Yixuan and Yu, Qinze and Zong, Licheng and Hong, Liang and Xiao, Jin and Shen, Tao and King, Irwin and Li, Yu},
  title = {Interpretable RNA Foundation Model from Unannotated Data for Highly Accurate RNA Structure and Function Predictions},
  journal = {arXiv preprint arXiv:2204.00300},
  year = {2022},
  doi = {10.48550/arXiv.2204.00300},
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the RhoFold+ authors for questions about the upstream model and paper.

## License

The implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md) (AGPL-3.0-or-later).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The OFoldX implementation is an original reimplementation of RhoFold+ in the OFoldX model interface. Upstream model weights, source code, and documentation are distributed by the RhoFold+ authors at [ml4bio/RhoFold](https://github.com/ml4bio/RhoFold) under their own terms.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rhofold.RHO_FOLD_LAYOUT]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RHO_FOLD_LAYOUT
[ofoldx.models.rhofold.RhoFoldConfig]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldConfig
[ofoldx.models.rhofold.RhoFoldInput]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldInput
[ofoldx.models.rhofold.RhoFoldModel]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldModel
[ofoldx.models.rhofold.RhoFoldOutput]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldOutput
[ofoldx.models.rhofold.RhoFoldPipeline]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldPipeline
[ofoldx.models.rhofold.RhoFoldProcessor]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldProcessor
[ofoldx.models.rhofold.RhoFoldProcessorConfig]: https://ofoldx.valtech.ai/models/rhofold/#ofoldx.models.rhofold.RhoFoldProcessorConfig
