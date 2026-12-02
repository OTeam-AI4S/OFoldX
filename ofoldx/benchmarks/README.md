# Benchmarks

## Run FoldBench

```python
from ofoldx.benchmarks import FoldBench

bench = FoldBench()
report = bench.run(model="./folding-model", output_dir="./foldbench-run")
```

`FoldBench()` uses the installed `v1.0` release and loads a folding model from a directory or Hub repository.
The standard budget uses seeds `1 2 3 4 5`, five samples per seed, ten recycles, and 200 diffusion steps.
The folding pipeline must return five predictions per seed for this budget.
Use the predictions returned by a successful run. Give each run its own output directory to retain earlier results.
`run` scores cases as they finish and returns the evaluation directory.
Scoring uses the inference device by default. Set `score_device` to use a separate device.

```bash
ofbench run foldbench --model ./folding-model \
  --output ./foldbench-run --device cuda:0 --score-device cuda:1 --workers 2
```

In Python scripts, call `run` and parallel `evaluate` inside `if __name__ == "__main__":`.

## Separate inference and scoring

```python
predictions = FoldBench().predict(model="./folding-model", output_dir="./predictions")
report = FoldBench().evaluate(predictions, output_dir="./scores")
```

`predict` runs FoldBench's standard sampling budget through `ofoldx.runners.Runner` and returns a path to `predictions.jsonl`.
`manifest.json` records the model and the requested revision, precision, and backend. A null setting uses the default.
`evaluate` accepts that file, an OFoldX benchmark run directory, or a standalone JSONL prediction manifest.
FoldBench requires a finite `ranking_score` for each manifest row alongside `case_id`, `seed`, zero-based `sample`, and `prediction_path`.
With `allow_incomplete=True`, prediction retains unranked structures and evaluation counts their rows as missing candidates.
Structure paths may be relative to the manifest or absolute.
Scoring uses the standard seeds and sample count for a standalone manifest.

```bash
ofbench predict foldbench --model ./folding-model --output ./foldbench-run
ofbench score foldbench --run-dir ./foldbench-run
```

Launch `ofbench run foldbench` or `ofbench predict foldbench` through `torchrun` for one rank per GPU.
For custom dataset manifests outside FoldBench, use `ofinfer` directly.

```bash
torchrun --standalone --nproc-per-node=8 --no-python ofbench run foldbench \
  --model ./folding-model --output ./foldbench-run --score-device cuda:0,cuda:1 --workers 8
```

## Scoring devices and workers

Set `device="cpu"` or `--device cpu` to score on CPU. Install `ofoldx[oops]` for optional CUDA scoring operators.
Use `workers` or `--workers` to score cases in parallel. For multiple GPUs, list the visible CUDA indices and use at least one worker per device.

```bash
ofbench score foldbench --run-dir ./foldbench-run \
  --device cuda:0,cuda:1 --workers 8
```

## Scoring protocol

| Target                         | Scores                                                                   |
| ------------------------------ | ------------------------------------------------------------------------ |
| Protein, DNA, and RNA monomers | Anchor RMSD, GDT-TS, TM-score, and heavy-atom lDDT of the target chain.  |
| Polymer interfaces             | DockQ, Fnat, iRMSD, LRMSD, clashes, interface lDDT, and assembly scores. |
| Protein–ligand targets         | Pocket-aligned ligand RMSD, lDDT-LP, lDDT-PLI, and ligand success.       |

For mmCIF, the scorer uses coherent alternate conformations in the experimental reference and highest occupancy in predictions.
Reference contacts use observed coordinates with positive or unspecified occupancy.
Polymer correspondence follows compatible chemistry and declared positions, including CCD-declared standard parents and appropriate atom symmetries.
With stereochemistry parameters, lDDT excludes violating atoms while preserving the declared residue positions.

Protein Cα and nucleic-acid C3′ atoms are the anchors for rigid scores.
Complex rigid scores use the entire polymer assembly and require at least three paired anchors.
GDT-TS and TM-score use the observed reference anchors as the denominator.
GDT-TS is a search estimate. See [Metrics](../metrics/README.md) for the coordinate score definitions.

`interface_lddt` measures contacts between the two target chains using the assembly correspondence.
When whole-assembly lDDT choices tie, the scorer orders the contact evidence by reference chain identifier and within-chain position.
`assembly_lddt` measures the whole polymer assembly. Its summary weights each assembly equally, while
`assembly_lddt_interface_weighted` weights each interface equally.
The report includes reference and matched interface contact counts.

DockQ success uses a score of at least 0.23.
For an equal-length pair without distinct roles, ligand RMSD uses the root mean square of the two directional fits.
The clash-filtered scores check placed C, N, O, P and S atoms across the two interface chains, including atoms without reference coordinates.
Nonbonded pairs clash below the sum of their radii minus 1.5 Å. Two cysteine SG sulfurs use a strict 1.03 Å cutoff even without an explicit disulfide bond.
A known nonbonded clash fails the gate. Missing geometry or unresolved bond evidence can leave the gate undefined.

Ligand matching uses declared components and compatible known connectivity, protonation, and stereochemistry.
The scorer assigns predicted ligand instances one-to-one and accounts for ligand and receptor symmetries.
Ligand success requires RMSD below 2 Å and lDDT-PLI above 0.8 for the same pose.
lDDT-PLI retains reference contacts in the denominator when prediction atoms are missing.

## Reading the report

`manifest.json` records the inference environment in `inference_backend`. The scoring process records its own `score_backend` in `report.json`.
CUDA runs list the PyTorch CUDA build and GPU models. Inference also records the cuDNN version.
`report.json` records the scorer as `ofoldx` in `protocol`, its package version in `ofoldx_version`, and the scoring mode as `online` (during inference) or `offline` (from the prediction manifest) in `evaluation_mode`.
Each target includes its candidates, confidence Top1, and Best separately for each metric.
The ranking formula treats undefined ipTM as zero for single-chain predictions and falls back to model confidence scores when `ranking_score` is absent.
With `allow_incomplete=True` (CLI `--allow-incomplete`), the report records input failures without promoting any candidate to replace an unreadable Top1.
Success rates include targets with usable references even when predictions are missing or unreadable. DockQ success excludes references without native contacts and reports their count in `n_no_native_contacts`.
Targets with unusable references have `reference_available: false` and contribute to `reference_unavailable_targets`.
Continuous means use scored targets, with counts reported alongside the values.
The report also records reference and CCD provenance. `elapsed_seconds` measures wall time from starting online evaluation or opening the offline manifest until report assembly.
Online time includes waiting for inference to produce candidates. `structure_read_seconds` sums per-case read times across workers and can exceed elapsed wall time.

## Install the versioned data

Install the release under `$XDG_DATA_HOME/ofoldx/foldbench` (the usual default is `~/.local/share/ofoldx/foldbench`).
On a cluster, set `OFOLDX_FOLDBENCH_ROOT` to the shared installation directory.
Both locations use this layout:

```text
foldbench/
  v1.0/
    cases.json        # Prepared OFoldX cases for prediction
    suite.json        # FoldBench target and reference configuration
    stereo_data.json  # Optional stereochemistry parameters for lDDT
```

`cases.json` is a JSON array of objects with a unique `name` from the target tables, an input `structure` path, and optional `msa` and `templates` paths.
Use OFoldX structure, MSA, and template artifacts, or mmCIF/PDB for the input structure. Install the CCD artifact required by `ofoldx.io` for structure file input.
Preserve the target chain IDs and use input chemistry without reference coordinates.
Paths are relative to `cases.json` or absolute.
Template artifacts require a template-capable folding model.

Prepare the inputs from the benchmark's sequences and feature evidence.
Scoring requires the official target tables and expanded-assembly reference CIFs.
If these files are under `FoldBench/` relative to `suite.json`, use this configuration.

```json
{
  "targets_dir": "FoldBench/targets",
  "reference_root": "FoldBench/ground_truths",
  "reference_layout": "expanded_assembly_cif"
}
```

Scoring expects nonempty tables for all nine target types by default. To score a subset, list its types in `target_types`.

For lDDT with stereochemical checks, place `stereo_data.json` beside `suite.json` or supply its path as `stereo_data` in `suite.json`.
Scoring writes `evaluation/report.json` beside the predictions by default. To choose its directory, pass
`output_dir` to `evaluate` or `--output` to `ofbench score foldbench`.
