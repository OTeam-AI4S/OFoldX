# Runners

Train, evaluate, and run Pipeline inference on supported model families from one `RunnerConfig`, or invoke `oftrain`, `ofeval`, and `ofinfer` from the command line.
The one-step examples use a bundled structure and initialize models locally.

## Usage

Run these commands from the repository root:

```bash
python examples/runners/proteinmpnn.py
python examples/runners/alphafold3.py
python examples/runners/odesign.py
```

Launch training, evaluation, or inference directly from a YAML configuration and dotted CLI overrides:

```bash
oftrain -c train.yaml --steps 1000 --optim.lr 1e-4
ofeval -c train.yaml --checkpoint ./work_dir/latest.pt --eval.metrics lddt,tm_score,rmsd --eval.output ./eval.json
ofinfer --infer.pipeline ./folding-model --infer.task fold --data.infer cases.json --infer.output ./predictions
ofeval --eval.predictions ./predictions --data.val cases.json --eval.metrics lddt,tm_score,rmsd,dockq
```

Launch any command under `torchrun` for multi-GPU data-parallel training, distributed evaluation, or inference sharding.

See the complete [ProteinMPNN](../../examples/runners/proteinmpnn.py), [AlphaFold 3](../../examples/runners/alphafold3.py), and [ODesign](../../examples/runners/odesign.py) configurations.
ProteinMPNN and MembraneMPNN train sequence recovery over designable residues.
For MembraneMPNN, set `model.label_mode` and supply membrane labels through `data.train.processing.membrane_labels`.
AlphaFold 3, all Protenix variants, OpenDDE v1, OpenDDE v2, Mol-1, OFoldNA, Boltz-1, Boltz-2, `boltzgen`, and `boltzgen_miniformer` use the shared, rigidly aligned EDM coordinate error over resolved atoms.
These generic objectives do not reproduce the families' complete losses, training data policy, optimizers, or curricula.
Protenix's Runner disables auxiliary heads and omits its molecule weights, `1/3` coordinate normalization, and independent mini-rollout supervision; see its [training details](../models/protenix/README.md#training-details).
BoltzGen separately exposes its [complete coordinate loss](../models/boltzgen/README.md#training-procedure) through [`diffusion_loss`](../models/boltzgen/objective.py).
ODesign uses its released five-term aggregate, normalized once per example.
Families without a built-in Runner objective remain available through their model and pipeline APIs.

The ProteinMPNN example reloads its exported model to score the observed sequence.
Scoring needs the supplied backbone and residue classes; declaring a new chemical design additionally needs sufficient boundary chemistry.

## Data Preparation

Processors expose three data operations:

- `prepare_input(structure, ...)` returns features and their preparation context.
- `prepare_target(truth, prepared=input, ...)` aligns supervision to that same layout.
- `prepare(structure, target=truth, ...)` combines the two and returns an ordinary `(input, target)` pair.

Without an explicit target, the second result is `None`.
Training and labelled validation use the same operations; no preparation method infers a train/eval mode.
Supported target types depend on the model family.
For gRNAde, all structures in a batch must have the same number of conformations.
AlphaFold 2 monomer and multimer batches support different template counts, including zero.
AlphaFold 3, Protenix, OFoldNA, and Mol-1 still require the same template count across a batch.
The Runner's objective declares its target source: coordinate and sequence objectives use an independent manifest truth or explicitly request the source as truth, while AlphaFold 2 masked-MSA supervision is constructed from the input alignment by its objective.

Input features and supervision remain separate.
Objectives construct teacher history or noisy model inputs without changing the prepared features.
Autoregressive objectives require known truth throughout the generated sequence; missing truth or a known class outside the model's output vocabulary raises an error.

The automatic cropper is added only to training splits; other scientific options and random generators remain explicit.
Validation evaluates the same objective without a parameter update.
Use a pipeline for full structure prediction or generation.

## Sequences and ligands

A protein FASTA file (`.fa`, `.faa`, `.fasta`, `.seq`) describes one complex. Each record names one chain.
For mixed inputs, save the following recipe as `complex.json`.

```json
{
  "name": "complex",
  "entities": [
    { "id": ["A", "B"], "protein": "GAKG" },
    { "id": "R", "rna": "AGCU" },
    { "id": "D", "dna": "AGCT" },
    { "id": "L", "smiles": "C[C@H](O)F" },
    { "id": "Z", "ccd": "ZN" }
  ]
}
```

Each row defines one entity. A list of chain IDs creates copies. The loader assigns unused component IDs to SMILES ligands.
To declare covalent links, add `bonds` beside `entities`. Each bond names `first` and `second` as `[chain, zero-based component index, atom name]`.
Optional `order` and `leaving` specify the bond order and the two lists of leaving atoms.
Use a separate `target` structure when scoring sequence or recipe inputs.

The OFold pipeline accepts a protein sequence, FASTA path, typed polymer sequences, a `Recipe` or the `entities` and `bonds` mapping.
For direct mmCIF export, retain the definitions returned by `resolve_structure_input` and pass them to `write_structure`.
Runner exports do this automatically.

## Structure manifests

Training, evaluation and inference accept the same JSON array or JSON-lines manifest. A JSON-lines file can also contain plain structure paths, blank lines and comments starting with `#`.
Each record specifies either `structure` or `entities`. Paths are relative to the manifest. An optional unique `name` identifies the case in exports and reports.
An optional `metadata` object preserves dataset annotations on `StructureRecord.metadata`. The dataset does not pass these annotations to the processor.
If omitted, the name comes from the input filename. Repeated names derived from paths receive numeric suffixes.

```jsonl
{"name": "1abc", "structure": "structures/1abc.cif.gz", "msa": {"path": "msa/1abc_A.a3m", "entity_id": "A"}}
{"structure": "structures/input.pdb", "target": "targets/truth.cif", "templates": "templates/input.safetensors"}
{"structure": "contexts/ligand_site.safetensors", "target": {"path": "targets/ligand_complex.safetensors", "instance_ids": ["L"]}}
```

The `msa` field accepts a native MSA collection, an A3M or aligned FASTA path for a single matching entity, or an object with `path` and `entity_id`.
The named entity's pools apply to all its instances. An explicit MSA takes precedence over the split index.
`path` and `entity_id` must be nonempty strings, and the parser rejects any other key in the object.
The optional `templates` field points to a native template artifact.

Use `target` for independent supervision, either as a path or as an object with `path` and optional `instance_ids`.
Inputs and targets are matched by instance name, component ordinal and atom name. Missing atoms remain unobserved.
Input chemistry and conditioning come from the input record. Inference never loads `target`.
ODesign provisional ligand training (`odesign_ligand`) additionally requires `target.instance_ids`, the generated instances in their supervision order.
Its atom count comes from those instances; context and generated truth must share a Cartesian frame.
Fixed context coordinates come from `structure`.

Structure and target paths accept native artifacts (`.safetensors`), mmCIF (`.cif`, `.mmcif`) and PDB (`.pdb`). Both text formats support gzip compression.
A directory or glob selects matching native artifacts when available and matching mmCIF, PDB and protein FASTA files otherwise.
Use an explicit manifest to mix formats or select structure files from a directory that contains auxiliary CIF files.
The Dataset reads mmCIF and PDB on demand with the strict `read_structure` defaults and uses the configured CCD library.
Set `assembly` on a split to select a biological assembly for its mmCIF and PDB inputs and targets.
Omit it to use the deposited instances.
Native artifacts use their stored instances.
The following example uses assembly 1 for a sequence-indexed mmCIF corpus.

```yaml
data:
  train:
    source: structures/
    assembly: "1"
    msa_index: sequence_to_directory.json
    msa_root: msa/
```

The index maps each instance's query sequence to its directory under `msa_root`, in the indexed layout (`pairing.a3m` and `non_pairing.a3m` per directory; see `ofoldx.msa.IndexedMsaLoader`).
The Dataset passes the pools by instance to the Processor, which pairs them after its crop.
It does not infer sidecars from structure filenames.

## Weighted Training Views

Weighted training views use a separate JSON-lines index whose rows identify source records by structure path rather than by mutable list position:

```json
{"structure": "structures/1abc.safetensors", "sample_type": "chain", "instance_ids": ["A"], "weight": 2.0}
{"structure": "structures/2xyz.safetensors", "sample_type": "interface", "instance_ids": ["A", "B"], "weight": 1.0}
```

Relative paths are resolved from the sampling index.
Configure it with `data.train.sampling.index`; optional `num_epoch_samples` and `replacement` select the global draw count and weighted-replacement policy.
Chain IDs restrict the eligible crop anchors.
An interface row requires a resolved contact between exactly the two named instances; it never substitutes another interface.
Chain and interface rows require a cropper passed to the Runner.

## Evaluation, Pipeline Inference, and Export

`Runner.evaluate()` and `ofeval` evaluate validation or test splits (`evaluate_splits`, or any non-`train`/non-`infer` split).
Reusing a training YAML with `ofeval` automatically disables `data.train` construction and parameter updates.

Choose a single repository with `model.pretrained` or `infer.pipeline`. If you set both, their references and any explicit revisions must agree.
A declared `model.architecture` must match the saved model. A saved workflow retains its task unless you specify `infer.task`.
The `eval.objective` setting controls loss computation. Select a task that produces candidates for structural metrics.
For standalone evaluation with online predictions, `infer.dtype` applies to the model and processor even when computing loss.
When inference shares a training model, the weights keep their training dtype and `infer.dtype` applies to the inference processor.
Offline evaluation uses only the predictions and references and does not restore model checkpoints.
Regional compilation uses the model's declared compilation regions and works independently of gradient checkpointing.

Online metrics and structure-supervised objectives use the same records. When a structure file is supplied without `target`, both use that structure as truth.
Offline scoring reads only the selected cases and their exported predictions.
Match predictions by `case_id` in `predictions.jsonl`. For a directory without a manifest, name each prediction file after its case ID.
A single prediction file can score a single case.

For ligand metrics, each candidate lists its reference `ligands`, component IDs, scores and the predicted instance assigned to each pose metric.
The aggregate is the mean of finite scores for each metric, including matched ions.
A different component ID can match a single-component ligand when complete chemical graphs and stereochemistry establish equivalence.
Objectives that derive their own supervision receive only the inputs and reject independent targets.

When `eval.metrics` is configured (such as `lddt`, `lddt_anchor`, `lddt_ca`, `rmsd`, `rmsd_anchor`, `rmsd_ca`, `tm_score`, `gdt_ts`, `interchain_lddt`, `dockq`, `ligand_rmsd`, `lddt_pli`, `lddt_lp`, or `sequence_recovery`), both `Runner.evaluate()` and `oftrain` periodic/epoch evaluations (`evaluation.interval`, `evaluation.steps`, or epoch boundaries) score candidate predictions against each case's reference structure alongside any registered objective loss — preferring `self.ema` weights over `self.model` when EMA is attached — or evaluate saved `ofinfer` outputs offline through `eval.predictions` and write structured reports to `eval.output`.

`Runner.infer()` executes the configured `ModelPipeline` or `CompositePipeline` over `data.infer` (or `infer_splits`), reusing DanLing's device placement, precision autocast, regional compilation, and distributed case sharding.
When `infer.output` is set, structure predictions are written under `structures/` and `predictions.jsonl` / `inference-failures.jsonl` are published atomically.
The run's `manifest.json` records the package version and `inference_backend` for the current invocation.
`precision` is the autocast setting and `dtype` is the explicit inference dtype.
Structure evaluation records its own environment under `score_backend`. Online evaluation also records `inference_backend`.
The backend setting records the request. Individual operators may use different implementations.
Save native inputs with `definitions=` to retain custom components.
If a required definition is unavailable, export raises `write_definition_missing`. With `allow_incomplete`, the runner records the failed candidate in `inference-failures.jsonl` and continues.
A saved candidate reports unencodable facts in `write_losses` by `family`, `item` and `count`.
For example, an isotope may be lost, or standard component tables may need private stereo records to recover the configuration.
Online scoring and export keep every valid structure, even without confidence scores.
Ranking uses one finite score with matching direction, unit and scope across every sample and seed of a case.
Folds prefer `ranking_score`, then monomer pTM with clash penalty, then `confidence_score`, `ptm`, `plddt` or `mean_plddt`.
Designs prefer `ranking_score`, then the first comparable score in the first candidate's score order.
A lone structure is evaluated directly. When multiple candidates have no comparable score, the report leaves `top1` null for each metric and retains every candidate and the per-metric `best`.
Scores with `preferred="lower"` are negated in the manifest so that higher ranking scores always rank first. The original prediction retains the reported value.
If multiple `infer_splits` are configured, each writes under its own `split-<name>/` directory inside `infer.output`.
Use that directory as `eval.predictions` to evaluate a saved split.
For distributed streaming, consume the iterator to completion on every rank to publish the manifests.

Runner checkpoints retain training state.
Export the trained Model and its processor as a native repository with `save_model` to distribute weights or reload a standalone pipeline; see the [`Runner`][ofoldx.runners.runner.Runner] reference.

[ofoldx.runners.runner.Runner]: https://ofoldx.valtech.ai/runners/runner/#ofoldx.runners.runner.Runner
