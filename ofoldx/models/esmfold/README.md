---
tags:
  - Biology
  - Protein
  - Structure Prediction
license: agpl-3.0
library_name: ofoldx
pipeline_tag: other
---

# ESMFold v1

Pre-trained model for single-sequence protein three-dimensional structure prediction.

## Disclaimer

This is an UNOFFICIAL implementation of the [Evolutionary-scale prediction of atomic-level protein structure with a language model](https://www.science.org/doi/10.1126/science.ade2574) by Zeming Lin, Halil Akin, Roshan Rao, and Brian Hie.
It is based on the released [ESM](https://github.com/Biohub/esm-archive) code and the OpenFold revision pinned by that repository (`4b41059694619831a7db195b7e0988fc4ff3a307`) for the folding structure-module and geometry semantics.

The OFFICIAL repository of ESMFold v1 is at [Biohub/esm-archive](https://github.com/Biohub/esm-archive).

**The team releasing ESMFold v1 did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

ESMFold v1 predicts protein structure directly from a single amino-acid sequence. An ESM-2 protein language-model stem supplies sequence representations that condition a recycled folding trunk, an invariant-point-attention structure module, and distogram, predicted-TM, language-model, and per-atom pLDDT heads.

The OFoldX model is a native PyTorch implementation of the ESMFold v1 language-model stem, recycled folding trunk, invariant-point-attention structure module, and distogram, predicted-TM, language-model, and per-atom pLDDT heads. Architecture and preparation defaults are defined by [`EsmFoldConfig`][ofoldx.models.esmfold.EsmFoldConfig] and [`EsmFoldProcessorConfig`][ofoldx.models.esmfold.EsmFoldProcessorConfig]. The graph exposes its canonical components directly on [`EsmFoldModel`][ofoldx.models.esmfold.EsmFoldModel] (`esm`, `stem_projection`, `trunk`, `structure_module`, and the prediction heads), with checkpoint conversion translating released tensor paths onto that tree.

The OFoldX implementation accepts protein polymer chains. Non-protein polymer chains are refused during preparation. Non-polymer components are excluded from the residue token axis; the layout excludes water explicitly, and atoms without a predicted protein slot have unavailable coordinates when predictions are decoded. Multiple protein chains are joined by the configured `chain_linker` (default length-25 poly-glycine) with residue-index offsets matching standard ESMFold multi-chain encoding. Because ESMFold is sequence-only, preparation records zero reference-conformer sources for every component. The public model input and token axis, including `EsmFoldInput.token_index` and the language-model head output, uses the 72 canonical classes of `ofoldx.data.tokenization.TOKENS`.

`EsmFoldInput` token fields may be dense tensors or `danling.tensors.NestedTensor` fields with ragged token axis `(0,)`; nested inputs execute through the same model graph and return nested prediction fields while `ptm` remains a dense `(B,)` tensor. Batch prepared inputs with `ofoldx.models.training.collate`.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

- **esmfold_v1**: 3B-parameter ESM-2 stem with the ESMFold v1 folding trunk and heads.

### Model Specification

| ESM-2 Layers | ESM-2 Embedding Width | ESM-2 Attention Heads | Trunk Blocks | Structure Module Blocks | IPA Heads | Recycling Passes | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | --------------------- | --------------------- | ------------ | ----------------------- | --------- | ---------------- | ------------------ | --------- | -------- |
| 36           | 2560                  | 40                    | 48           | 8                       | 12        | 4                | 3525.238           | 131.659   | 65.763   |

Parameter counts include the frozen ESM-2 stem. FLOPs and MACs are single-forward estimates for a 16-residue single chain with zero recycles, measured with `multimolecule.utils.count_parameters`, `multimolecule.utils.calculate_flops`, and `multimolecule.utils.calculate_macs`.

### Links

- **Code**: [ofoldx.models.esmfold](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/esmfold)
- **Paper**: [Evolutionary-scale prediction of atomic-level protein structure with a language model](https://www.science.org/doi/10.1126/science.ade2574)
- **Developed by**: Zeming Lin, Halil Akin, Roshan Rao, Brian Hie, Zhongkai Zhu, Wenting Lu, Nikita Smetanin, Robert Verkuil, Ori Kabeli, Yaniv Shmueli, Allan dos Santos Costa, Maryam Fazel-Zarandi, Tom Sercu, Salvatore Candido, and Alexander Rives
- **Model type**: Single-sequence protein language model with recycled folding trunk and invariant-point-attention structure module
- **Original Repository**: [Biohub/esm-archive](https://github.com/Biohub/esm-archive)

The native implementation uses OFoldX canonical structures, layouts, and slot correspondences through [`ESMFOLD_LAYOUT`][ofoldx.models.esmfold.ESMFOLD_LAYOUT], [`ESMFOLD_GATING`][ofoldx.models.esmfold.ESMFOLD_GATING], and [`ESMFOLD_ATOM_NAMES`][ofoldx.models.esmfold.ESMFOLD_ATOM_NAMES]. Converted token-dependent weights are expanded onto the canonical 72-class token axis.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Structure Prediction

Run single-sequence protein structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="./esmfold")
result = pipeline(protein)
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"])
print(prediction.scores["ptm"])
print(prediction.structure)
```

[`EsmFoldPipeline`][ofoldx.models.esmfold.EsmFoldPipeline] returns a `FoldResult` with one `FoldPrediction`:

- `structure`: decoded coordinates on the prepared target in a new frame. Unpredicted atoms have unavailable coordinates.
- `scores["mean_plddt"]`: mean per-atom pLDDT on the `0--100` scale.
- `scores["ptm"]`: predicted TM score.
- `metrics["plddt"]`: per-residue pLDDT on the `0--100` scale.
- `metrics["plddt_per_atom"]`: per-atom pLDDT on the `0--100` scale.
- `pair_metrics["pae"]`: predicted aligned error in angstroms.
- `pair_metrics["distogram"]`: softmax probabilities over the configured distance-bin axis.

Raw [`EsmFoldOutput`][ofoldx.models.esmfold.EsmFoldOutput] fields use canonical OFoldX folding-model
naming: final atom14 `coordinates` and `final_atom14_positions` alias, trajectory
`atom14_positions`, `frames`, `sidechain_frames`, `sidechain_angles`,
`sidechain_unnormalized_angles`, trunk `single` and `pair`, structure-module
`single_representation`, `distogram_logits`, `lm_logits`, final per-atom `plddt_logits` with
decoded `plddt` on the `0--100` scale, `pae`, `pae_logits`, and `ptm`. Mask and index fields are
`final_atom14_mask`, `final_atom_mask`, and `atom14_to_atom37`. Legacy ESMFold field names are
read-only aliases on the same output. The pipeline averages existing atom37 pLDDT values per
residue for its per-residue metric.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs. The model is [`EsmFoldModel`][ofoldx.models.esmfold.EsmFoldModel], the processor is [`EsmFoldProcessor`][ofoldx.models.esmfold.EsmFoldProcessor], and the raw tensors are carried by [`EsmFoldInput`][ofoldx.models.esmfold.EsmFoldInput] and [`EsmFoldOutput`][ofoldx.models.esmfold.EsmFoldOutput].

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.esmfold import (
    EsmFoldPipeline,
    EsmFoldProcessor,
)
from ofoldx.models.esmfold.convert import convert_esmfold_model

model = convert_esmfold_model(
    "esmfold_3B_v1.pt",
    esm_checkpoint_path="esm2_t36_3B_UR50D.pt",
)
processor = EsmFoldProcessor.from_model(model)
pipeline = EsmFoldPipeline(model=model, processor=processor)

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
prepared = pipeline.prepare(protein)
with torch.no_grad():
    output = model.sample(prepared.features)
decoded = pipeline.postprocess(prepared, output)
```

#### Checkpoint Conversion

Convert the released `esmfold_3B_v1.pt` checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.esmfold.convert \
  --checkpoint_path esmfold_3B_v1.pt \
  --esm_checkpoint_path esm2_t36_3B_UR50D.pt \
  --output_dir esmfold
```

The converter unwraps `state_dict`, `model_state_dict`, or `model` containers, strips distributed `module.` and legacy `esmfold.` prefixes, ignores deterministic non-persistent constants (residue-geometry buffers, the legacy rotary marker, and rotary `inv_freq` tables recomputed from `rope_theta` and head width), maps remaining tensors to the canonical OFoldX model tree, and regenerates the ESM-2 word embeddings, amino-acid embedding, and language-model head onto the canonical 72 token classes with `canonical_word_embeddings`. The upstream 23-class residue table is mapped in its residue order (A through V, X, unknown, and mask), and canonical padding rows are zero. When `config` is omitted, `convert_esmfold_model` reads and validates the released checkpoint's `cfg.model`; the released `embed_aa=True`, optional `use_esm_attn_map`, and `esm_ablate_pairwise` fields are preserved; masking-pattern gating is not a configuration field, and the processor and model accept optional masking patterns directly. Missing, unexpected, or duplicate keys are rejected as `checkpoint_invalid`. Tensor dtypes are preserved exactly through state translation and direct `assign=True` loading, including mixed precision such as float16 ESM-2 and float32 folding weights; the converter never casts floating tensors to model defaults. With `bypass_lm=True`, the model has no ESM-2 stem module or ESM parameters: only the folding graph state is required, any supplied ESM weights are ignored, and no dead random ESM payload is stored. Direct `translate_esmfold_state` validation defaults to strict `allow_missing_esm=False`. `ofoldx.models.esmfold.convert.convert_esmfold_model` returns the loaded model directly, `ofoldx.models.esmfold.convert.load_reference_state` unwraps raw checkpoints, `ofoldx.models.esmfold.convert.translate_esmfold_state` validates and translates flat state tensors, and `ofoldx.models.esmfold.convert.convert_esmfold_state_dict_key` translates a single key. `ofoldx.models.esmfold.convert.EsmFoldConvertConfig` configures command-line conversion.

## Training Details

ESMFold trains a folding module on top of a frozen ESM-2 protein language model using structure prediction losses.

### Training Data

The 3B-parameter ESM-2 stem was pretrained on UniRef50 (September 2021 release) and is frozen during ESMFold training.
ESMFold was trained on PDB chains released up to 1 May 2020 with resolution 9 Å or better and length greater than 20 residues, excluding chains with more than 20% single-residue repeats; clustering at 40% sequence identity gave 25,450 clusters covering 325,498 chains, and only single chains were used.
Training also used 13,477,259 AlphaFold2-predicted structures filtered to mean pLDDT > 70 (about 1.5% removed), with losses omitted on residues with pLDDT < 70; predicted structures were sampled 75% of the time and experimental structures 25%.

### Training Procedure

ESMFold uses 48 folding blocks and pools ESM-2 hidden states with learned layer weights before the folding blocks.
Training uses the AlphaFold 2 FAPE and distogram losses together with pLDDT and pTM prediction heads; it omits the masked language modeling loss and keeps ESM-2 weights frozen.
The model was trained for 125,000 steps on crops of 256 residues, then fine-tuned for 25,000 steps on crops of 384 residues with the structural violation loss.

## Citation

```bibtex
@article{lin2023evolutionary,
  author = {Lin, Zeming and Akin, Halil and Rao, Roshan and Hie, Brian and Zhu, Zhongkai and Lu, Wenting and Smetanin, Nikita and Verkuil, Robert and Kabeli, Ori and Shmueli, Yaniv and dos Santos Costa, Allan and Fazel-Zarandi, Maryam and Sercu, Tom and Candido, Sal and Rives, Alexander},
  title = {Evolutionary-scale prediction of atomic-level protein structure with a language model},
  journal = {Science},
  volume = {379},
  number = {6637},
  pages = {1123--1130},
  year = {2023},
  doi = {10.1126/science.ade2574}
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the ESMFold authors for questions about the upstream model and paper.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream ESMFold v1 model and weights are distributed through the archived [Biohub/esm-archive](https://github.com/Biohub/esm-archive) repository (formerly `facebookresearch/esm`). The OFoldX implementation is a native rewrite distributed under the GNU Affero General Public License.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.esmfold.ESMFOLD_ATOM_NAMES]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.ESMFOLD_ATOM_NAMES
[ofoldx.models.esmfold.ESMFOLD_GATING]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.ESMFOLD_GATING
[ofoldx.models.esmfold.ESMFOLD_LAYOUT]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.ESMFOLD_LAYOUT
[ofoldx.models.esmfold.EsmFoldConfig]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldConfig
[ofoldx.models.esmfold.EsmFoldInput]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldInput
[ofoldx.models.esmfold.EsmFoldModel]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldModel
[ofoldx.models.esmfold.EsmFoldOutput]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldOutput
[ofoldx.models.esmfold.EsmFoldPipeline]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldPipeline
[ofoldx.models.esmfold.EsmFoldProcessor]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldProcessor
[ofoldx.models.esmfold.EsmFoldProcessorConfig]: https://ofoldx.valtech.ai/models/esmfold/#ofoldx.models.esmfold.EsmFoldProcessorConfig
