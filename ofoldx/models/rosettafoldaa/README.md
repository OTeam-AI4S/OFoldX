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

# RoseTTAFold All-Atom

Pre-trained model for three-dimensional structure prediction of proteins, nucleic acids, small molecules, metals, and covalent modifications.

## Disclaimer

This is an UNOFFICIAL implementation of [Generalized biomolecular modeling and design with RoseTTAFold All-Atom](https://www.science.org/doi/10.1126/science.adl2528) by Rohith Krishna, Jue Wang, and Woody Ahern.

The OFFICIAL repository of RoseTTAFold All-Atom is at [baker-laboratory/RoseTTAFold-All-Atom](https://github.com/baker-laboratory/RoseTTAFold-All-Atom).

**The team releasing RoseTTAFold All-Atom did not write this model card for this model so this model card has been written by the OFoldX team.**

## Model Details

RoseTTAFold All-Atom predicts all-atom structures of biomolecular complexes from sequence, small-molecule identity, and optional paired sequence alignments and templates. It embeds clustered latent and extra MSA tracks, recycles predictions over multiple passes, mixes aligned template features, updates backbone frames through iterative SE(3) transformer blocks, and refines all-atom geometry with differentiable chiral and Lennard-Jones gradient features. Auxiliary heads predict distograms, orientograms, masked token identities, predicted aligned error, predicted distance error, per-token pLDDT, and binder probability.

The OFoldX implementation accepts standard protein, RNA, and DNA residues as residue tokens with the 36-atom chemical slot table, and non-standard or non-polymer components such as small molecules and metals as one token per heavy atom with the atom coordinate in slot 1. Canonical token classes use the shared 72-class tokenization, per-atom tokens carry the canonical `OTHER` class plus an explicit `small_molecule_mask`, and the separate per-token `element_index` preserves the 47 upstream element/ATM identities for per-atom tokens through dedicated element embedding and MSA-projection tables while keeping the public MSA and template widths canonical (148 latent MSA, 75 extra MSA, 73 template 1D, 68 template 2D, 60 template torsion). All components are represented through the canonical OFoldX structure, layout, and slot-map APIs. Water is excluded by the layout. Supplied aligned canonical `Template` evidence is realigned per chain with diagonal per-chain/frame slot allocation and same-chain/same-frame pair masks; omitted templates use the canonical blank template slots.

Please refer to the [Training Details](#training-details) section for more information on the training process.

### Variants

One released architecture variant is exposed under the `rosettafoldaa` model family.

### Model Specification

| Extra Blocks | Main Blocks | Refinement Blocks | Latent MSA Width | Extra MSA Width | Pair Width | State Width | Template Slots | Template 1D Channels | Template 2D Channels | Atom Slots | Torsion DOFs | Distance Bins | Num Parameters (M) | FLOPs (G) | MACs (G) |
| ------------ | ----------- | ----------------- | ---------------- | --------------- | ---------- | ----------- | -------------- | -------------------- | -------------------- | ---------- | ------------ | ------------- | ------------------ | --------- | -------- |
| 4            | 32          | 4                 | 256              | 64              | 192        | 64          | 4              | 73                   | 68                   | 36         | 20           | 61            | 82.888             | 0.923     | 0.457    |

FLOPs and MACs are single-forward estimates for a three-residue peptide with one recycle and full pair graph, measured with `count_parameters`, `calculate_flops`, and `calculate_macs`.

### Links

- **Code**: [RoseTTAFold All-Atom model directory](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/models/rosettafoldaa)
- **Paper**: [Generalized biomolecular modeling and design with RoseTTAFold All-Atom](https://www.science.org/doi/10.1126/science.adl2528)
- **Developed by**: Rohith Krishna, Jue Wang, Woody Ahern, Pascal Sturmfels, Preetham Venkatesh, Indrek Kalvet, Gyu Rie Lee, Felix S. Morey-Burrows, Ivan Anishchenko, Ian R. Humphreys, Ryan McHugh, Dionne Vafeados, Xinting Li, George A. Sutherland, Andrew Hitchcock, C. Neil Hunter, Alex Kang, Evans Brackenbrough, Asim K. Bera, Minkyung Baek, Frank DiMaio, and David Baker
- **Model type**: Three-track RoseTTAFold All-Atom with iterative SE(3) backbone updates and all-atom refinement
- **Original Repository**: [baker-laboratory/RoseTTAFold-All-Atom](https://github.com/baker-laboratory/RoseTTAFold-All-Atom)

The OFoldX implementation is an idiomatic typed PyTorch reimplementation of the upstream RoseTTAFold All-Atom release adapted to OFoldX model, preparation, and fold-result contracts. The converter translates released checkpoint parameter names into the canonical OFoldX module tree and regenerates token-dependent tensors onto the 72 canonical token classes, so `RFAA_paper_weights.pt` weights load strictly without upstream files at runtime.

## Usage

The model file depends on the [`ofoldx`](https://ofoldx.valtech.ai/) library.
You can install it using pip:

```bash
pip install ofoldx
```

### Direct Use

#### Biomolecular Complex Structure Prediction

Run all-atom complex structure prediction through the pipeline:

```python
import ofoldx
from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
pipeline = ofoldx.pipeline("fold", model="./rosettafoldaa")
result = pipeline(protein)
prediction = result.predictions[0]
print(prediction.scores["mean_plddt"])
print(prediction.structure)
```

Pass a canonical OFoldX `Structure` to include RNA, DNA, small-molecule, metal, or modified components alongside protein chains. Pass MSA pools by instance, an exact `MsaCollection`, or an A3M/aligned FASTA path with the `msa` keyword argument. Each pool's query row must match the target polymer sequence. Supplying no MSA folds the query sequence alone as a single latent and extra MSA row.

[`RosettaFoldAAPipeline`][ofoldx.models.rosettafoldaa.RosettaFoldAAPipeline] returns a [`FoldResult`][ofoldx.results.FoldResult] with one [`FoldPrediction`][ofoldx.results.FoldPrediction]:

- `structure`: decoded all-atom coordinates on the prepared target in a new frame. Unpredicted atoms have unavailable coordinates.
- `scores["mean_plddt"]`: mean per-token predicted lDDT on the `0--100` scale.
- `scores["mean_pae"]`: mean predicted aligned error in angstroms over all token pairs.
- `scores["pae_prot"]`: mean predicted aligned error in angstroms over polymer-residue token pairs.
- `scores["pae_inter"]`: mean predicted aligned error in angstroms over polymer-residue and small-molecule token pairs.
- `scores["binder_probability"]`: predicted binder probability in `[0, 1]`.
- `metrics["plddt"]`: per-token predicted lDDT on the `0--100` scale over residue tokens and per-atom small-molecule tokens.
- `pair_metrics["pae"]`: predicted aligned error in angstroms over the token axis.
- `pair_metrics["pde"]`: predicted distance error in angstroms over the token axis.
- `pair_metrics["distogram"]`: softmax distance-bin probabilities over the final axis.

### Downstream Use

#### Processor and Model API

Convert and load the model, processor, and pipeline separately when you need direct access to features and outputs:

```python
import torch

from ofoldx.chemistry.construction import polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.models.rosettafoldaa import RosettaFoldAAModel, RosettaFoldAAPipeline, RosettaFoldAAProcessor
from ofoldx.models.rosettafoldaa.convert import convert_rosettafoldaa_model

model = convert_rosettafoldaa_model("RFAA_paper_weights.pt")
processor = RosettaFoldAAProcessor.from_model(model)
pipeline = RosettaFoldAAPipeline(model=model, processor=processor)

protein = polymer_sequence("ACDEFGHIKLMNPQRSTVWY", MonomerType.PROTEIN)
prepared = pipeline.prepare(protein)
with torch.inference_mode():
    output = model.sample(prepared.features)
decoded = pipeline.postprocess(prepared, output)
```

[`RosettaFoldAAProcessor`][ofoldx.models.rosettafoldaa.RosettaFoldAAProcessor] builds a [`RosettaFoldAAInput`][ofoldx.models.rosettafoldaa.RosettaFoldAAInput] using the OFoldX layout table [`ROSETTAFOLD_AA_LAYOUT`][ofoldx.models.rosettafoldaa.ROSETTAFOLD_AA_LAYOUT], slot mapping, gating, reference-conformer preparation, ligand bond and atom-frame features, chiral constraints, and MSA row spreading. The resulting features include 148-channel latent MSA tensors, 75-channel extra MSA tensors, 73-channel canonical template single features, per-token chain indices, same-chain pairs, and explicit `small_molecule_mask`, initial all-atom coordinates and side-chain torsions, ligand bond classes and chiral constraints, and template feature slots.

##### Batched inputs

Prepared inputs are batched with the shared `ofoldx.models.training.collate` helper using the field metadata declared on `RosettaFoldAAInput`. Equal-shaped targets concatenate into a dense batch with a leading batch axis; variable-length targets form a native ragged `danling.tensors.NestedTensor` batch over token, MSA, template, pair, atom-frame, ligand-constraint, and symmetry axes. `RosettaFoldAAModel.forward` and `sample` execute both dense and ragged batches in one native batched pass through embeddings, template mixing, the three-track trunk, SE(3) refinement, all-atom coordinate conversion, and all prediction heads. Ragged outputs preserve nested token, atom, MSA, and pair fields with per-target `binder_probability` shaped `(B, 1)`; decoding preserves the packed nested layout. `RosettaFoldAAPipeline.prepare`, `forward`, `postprocess`, and `fold` accept a nonempty sequence of `Structure` targets and return one `FoldPrediction` per target in input order. Batched requests do not accept shared MSA or template evidence.

```python
batch_prepared = pipeline.prepare([first_structure, second_structure])
with torch.inference_mode():
    batch_output = pipeline.forward(batch_prepared)
batch_result = pipeline.postprocess(batch_prepared, batch_output)
# batch_result.predictions[0] and [1] follow the input order
```

#### Checkpoint Conversion

Convert the released `RFAA_paper_weights.pt` checkpoint into an OFoldX repository:

```bash
python -m ofoldx.models.rosettafoldaa.convert \
  --checkpoint_path RFAA_paper_weights.pt \
  --output_dir rosettafoldaa
```

The conversion helpers in `ofoldx.models.rosettafoldaa.convert` (`convert_rosettafoldaa_checkpoint`, `convert_rosettafoldaa_model`, `translate_rosettafoldaa_state`, `convert_rosettafoldaa_state_dict_key`, and `load_reference_state`) unwrap training containers, strip wrapper prefixes, translate the released module hierarchy into the canonical OFoldX module tree, regenerate token-dependent weights onto the 72 canonical token classes, and split the released 80-row token/element axes into canonical token tables plus 47-row element tables and element MSA projections. Missing, unexpected, duplicate, non-string, non-tensor, or shape-mismatched entries are rejected as `checkpoint_invalid`; `RosettaFoldAAConvertConfig` configures the command line.

## Training Details

### Training Data

RoseTTAFold All-Atom was trained on a curated PDB protein–biomolecule dataset with a 30 April 2020 deposition cutoff and a 4.5 Å resolution cutoff. After filtering out common solvents and crystallization additives and clustering at 30% sequence identity, the training data included 121,800 protein–small-molecule structures in 5,662 clusters, 112,546 protein–metal complexes in 5,324 clusters, and 12,689 covalently modified protein structures in 1,099 clusters. Protein monomers, protein complexes, protein–nucleic-acid complexes, and RNA followed the RoseTTAFold2 and RoseTTAFoldNA data setup, with 10% of protein sequence clusters held out for validation. The dataset was supplemented with organic non-polymeric small-molecule crystal structures from the Cambridge Structural Database (CSD v5.43, November 2021; resolution <5 Å, 5–100 resolved atoms), sampled uniformly and predicted as asymmetric units from atomic graphs. To improve generalization, random subsets of 3–5 contiguous protein residues were atomized into atom tokens with bond, chirality, and atom-to-residue bond features; examples were cropped to 256 tokens in the early training phases and 375 tokens during fine-tuning.

### Training Procedure

RFAA uses an all-atom FAPE loss that defines a local coordinate frame for every atom from its bonded neighbors and upweights contributions involving atom tokens; auxiliary heads predict atom/residue pLDDT and pairwise PAE, and the model inherits masked-token recovery, torsion, and six-dimensional distogram/orientation losses from RoseTTAFold2 and RoseTTAFoldNA. Training proceeded in three phases: phases 1 and 2 used crop size 256, batch size 64, and learning rate 1e-3 decayed by 0.95 every 5,000 steps for about 35,000 and 40,000 steps, while phase 3 fine-tuned for about 15,000 steps with crop size 375, batch size 128, and learning rate 2e-4. The loss combined all-atom FAPE (10), backbone FAPE (5), intra-ligand FAPE (10), inter-protein–ligand FAPE (2.5), six-dimensional distogram (1.0), masked-token recovery (3.0), torsion (10), pLDDT (0.1), PAE (0.5), and PDE (0.5), with phase 3 adding binder (0.5), protein/nucleic-acid geometry (0.02), atom geometry (0.02), and clash (0.02) terms.

## Citation

```bibtex
@article{krishna2024generalized,
  author = {Krishna, Rohith and Wang, Jue and Ahern, Woody and Sturmfels, Pascal and Venkatesh, Preetham and Kalvet, Indrek and Lee, Gyu Rie and Morey-Burrows, Felix S. and Anishchenko, Ivan and Humphreys, Ian R. and McHugh, Ryan and Vafeados, Dionne and Li, Xinting and Sutherland, George A. and Hitchcock, Andrew and Hunter, C. Neil and Kang, Alex and Brackenbrough, Evans and Bera, Asim K. and Baek, Minkyung and DiMaio, Frank and Baker, David},
  title = {Generalized biomolecular modeling and design with RoseTTAFold All-Atom},
  journal = {Science},
  volume = {384},
  number = {6693},
  pages = {eadl2528},
  year = {2024},
  doi = {10.1126/science.adl2528},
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

Please use GitHub issues of [OFoldX](https://github.com/OTeam-AI4S/OFoldX/issues) for questions or comments on the model card. Please contact the RoseTTAFold All-Atom authors for questions about the upstream model and paper.

## License

The model weights, implementation, configuration, and documentation distributed by OFoldX are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).

For additional terms and clarifications, please refer to our [License FAQ](https://github.com/OTeam-AI4S/OFoldX/blob/main/license-faq.md).

The upstream RoseTTAFold All-Atom project, source code, and weights are distributed by their authors under their own terms; see the [original repository](https://github.com/baker-laboratory/RoseTTAFold-All-Atom). The OFoldX implementation is an original reimplementation in the OFoldX model interface.

```spdx
SPDX-License-Identifier: AGPL-3.0-or-later
```

[ofoldx.models.rosettafoldaa.ROSETTAFOLD_AA_LAYOUT]: https://ofoldx.valtech.ai/models/rosettafoldaa/#ofoldx.models.rosettafoldaa.ROSETTAFOLD_AA_LAYOUT
[ofoldx.models.rosettafoldaa.RosettaFoldAAInput]: https://ofoldx.valtech.ai/models/rosettafoldaa/#ofoldx.models.rosettafoldaa.RosettaFoldAAInput
[ofoldx.models.rosettafoldaa.RosettaFoldAAPipeline]: https://ofoldx.valtech.ai/models/rosettafoldaa/#ofoldx.models.rosettafoldaa.RosettaFoldAAPipeline
[ofoldx.models.rosettafoldaa.RosettaFoldAAProcessor]: https://ofoldx.valtech.ai/models/rosettafoldaa/#ofoldx.models.rosettafoldaa.RosettaFoldAAProcessor
[ofoldx.results.FoldPrediction]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldPrediction
[ofoldx.results.FoldResult]: https://ofoldx.valtech.ai/results/#ofoldx.results.FoldResult
