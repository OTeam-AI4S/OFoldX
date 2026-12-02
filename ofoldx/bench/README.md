# Benchmarks

## Run FoldBench

```python
from ofoldx.bench import FoldBench

bench = FoldBench()
report = bench.run(model="./protenix-model", output_dir="./foldbench-run")
```

`FoldBench()` selects the installed `v1.0` release.
`model` is an OFoldX Protenix model directory or Hub repository.
FoldBench loads the registered folding pipeline internally.
The standard budget is seeds `42 66 101 2024 8888`, five samples per seed, ten recycles, and 200 diffusion steps.
By default, inference uses BF16 on CUDA.
Choose `revision`, `device`, `dtype`, or `backend` when needed.

Use a new output directory for a different checkpoint or inference configuration.
`run` sends each completed case to the scoring workers after writing its candidates.
Those workers score cases while inference moves on to later cases.
The method returns the completed evaluation directory after writing the final prediction manifest and aggregating the scores.
Rerunning a completed inference directory reuses its recorded candidates.

Run `ofbench run foldbench --help`, `ofbench score foldbench --help`, or `ofinfer foldbench --help` for command options.

During `run`, scoring uses the inference device by default.
Give it a separate device with `score_device` when running inference and scoring on different devices.

```bash
ofbench run foldbench --model ./protenix-model \
  --output ./foldbench-run --device cuda:0 --score-device cuda:1 --workers 2
```

Inference and scoring share memory and compute when using the same GPU.
Online scoring starts local processes even with one worker.
In a Python script, put the `run` call inside `if __name__ == "__main__":`.

## Inference and evaluation on separate allocations

```python
predictions = FoldBench().predict(model="./protenix-model", output_dir="./predictions")
report = FoldBench().evaluate(predictions, output_dir="./scores")
```

`predict` returns a path to `predictions.jsonl`.
`evaluate` accepts that file, an OFoldX inference directory with terminal rank receipts, or a standalone JSONL prediction manifest.
Each manifest row carries `case_id`, `seed`, zero-based `sample`, `prediction_path`, and a finite `ranking_score`.
Structure paths may be relative to the manifest or absolute.
Scoring requires the scoring assets and the prediction files.

Use `ofinfer foldbench` for inference on its own.

```bash
ofinfer foldbench --model ./protenix-model --output ./foldbench-run
ofbench score foldbench --run-dir ./foldbench-run
```

Launch `ofinfer` through `torchrun` for multiple GPU processes.
Each local rank uses one GPU.
For multiple machines, supply the corresponding rendezvous options and a shared output directory.

```bash
torchrun --standalone --nproc-per-node=8 --no-python ofinfer foldbench \
  --model ./protenix-model --output ./foldbench-run
```

The Python constructor and CLI share the same default version.
To select an installed supported version explicitly, pass `FoldBench(version="v1.0")` or `--version v1.0`.

By default cases are assigned to ranks in input order, round-robin.
For a measured partition, pass `--rank-plan` to `ofinfer foldbench`.
It takes a schema version `1` JSON object with `world_size`, `input_json_sha256`, ordered `case_names`, and `rank_indices` (one array of zero-based case indices per rank).
Each case must appear once.
If present, `seeds` and `samples_per_seed` must match the standard budget.

Rerunning `ofinfer foldbench` with the same settings resumes ranks with no terminal receipt.
Separate evaluation of a run directory requires terminal receipts from every rank.
Use `allow_incomplete=True` or `--allow-incomplete` to evaluate a terminal run with recorded case failures.

## Scoring devices and workers

```python
report = FoldBench().evaluate(predictions, device="cuda")
```

Set `device="cpu"` or `--device cpu` to score on CPU.
Scoring reads mmCIF files and OFoldX structure artifacts and runs the batched geometry computations on the selected device.
Install the CCD artifact required by `ofoldx.io` for mmCIF input.

Use `workers` or `--workers` to score whole cases in persistent local processes.
Offline scoring with one worker runs in the calling process.
For multiple GPUs, give each visible CUDA index explicitly and at least one worker per device.
The workers share a queue of cases and the report keeps target-table order.

```bash
ofbench score foldbench --run-dir ./foldbench-run \
  --device cuda:0,cuda:1 --workers 8
```

In Python scripts, call parallel scoring under `if __name__ == "__main__":`.

`report.json` uses protocol `ofoldx-fixed-mapping-v1` and can score all nine FoldBench target types.
Each target records candidate scores, confidence Top1, and its per-metric Best.
Interface targets also report clash-filtered Top1 and Best.
A known clash fails the gate.
Insufficient mapped-atom evidence leaves the gate unavailable.
Success rates count unavailable targets in a fixed denominator.

With `allow_incomplete=True`, input errors identify the failing reference, target, or candidate.
A failed candidate keeps its original rank, so an unreadable manifest Top1 is unavailable even when valid candidates contribute to Best.
The report includes target and candidate counts and a status for each case.
Online reports carry `evaluation_mode: online`.
`elapsed_seconds` measures wall time from scoring worker setup through score aggregation and includes the time spent waiting for candidates in an online run.
`structure_read_seconds` sums the time workers spend opening and parsing structures and building their chemical graphs.
Each worker prepares a case before scoring it.
Preparation can overlap scoring in other workers, so this sum can exceed the elapsed time.

| Targets                    | Metrics                                                                                                                            |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Protein, DNA, RNA monomers | Anchor RMSD, GDT-TS, TM-score, and all-heavy-atom lDDT                                                                             |
| Polymer interfaces         | DockQ, Fnat, iRMSD, LRMSD, lDDT, and atom-pair clash count. Per-candidate records also include complex RMSD, GDT-TS, and TM-score. |
| Protein–ligand             | Pocket-aligned ligand RMSD, lDDT-LP, lDDT-PLI, and joint success                                                                   |

The scoring protocol starts from matching label chains and declared residues.
A polymer residue may pair with its CCD-declared standard parent at the same declared position.
Atom correspondence uses matching names and elements.
Unpaired reference atoms follow the missing-atom policy for reference contacts.
Equivalent reference polymer chains with identical declared residues and positions are matched by maximizing a contact score over complete one-to-one chain mappings.
It enumerates all assignments for spaces up to 40,320 permutations and uses greedy extension from each eligible chain pair for larger spaces.
FoldBench mmCIF loading prefers alternate conformer A where available.
All-heavy-atom lDDT scores reference inter-residue contacts and accounts for residue symmetry.
With stereochemistry parameters installed, scoring masks violating atoms at their declared residue positions using the structure's component chemistry.
Confirmed standard backbone links between matched positions are included when the prediction omits those connections.
Missing model atoms contribute zero preserved contacts.
This preserves residue identity through filtering, including near repeated residues or missing sections.

Ligand RMSD and lDDT-PLI optimize ligand graph symmetries independently.
lDDT-PLI and lDDT-LP also account for receptor residue symmetry.
GDT-TS searches rigid superpositions using the matched polymer anchors.
For monomers, TM-score refines the starting anchor correspondence before the final score search.
For polymer interfaces, the three complex rigid scores share one assembly-wide anchor correspondence (protein Cα and nucleic-acid C3′) across all targets for that prediction.
RMSD fits one transform on the paired anchors.
GDT-TS and TM-score keep all observed reference anchors in the denominator, using the fixed correspondence and the dominant reference anchor type for the TM length scale (protein at a tie).
Fewer than three paired anchors leave the complex rigid scores unavailable.
The FoldBench interface success and summary metrics use their existing interface-specific scores.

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
Use OFoldX structure, MSA, and template artifacts, or mmCIF/PDB for the input structure.
Preserve the target chain IDs and use input chemistry without reference coordinates.
Paths are relative to `cases.json` or absolute.
Template artifacts require a template-capable Protenix model.

Prepare the inputs from the benchmark's sequences and feature evidence.
Legacy Protenix input JSON and A3M template hits require conversion before inference.
Scoring requires the official target tables and expanded-assembly reference CIFs.
If these files are under `FoldBench/` relative to `suite.json`, use this configuration.

```json
{
  "targets_dir": "FoldBench/targets",
  "reference_root": "FoldBench/ground_truths",
  "reference_layout": "expanded_assembly_cif"
}
```

For lDDT with stereochemical checks, place `stereo_data.json` beside `suite.json` or supply its path as `stereo_data` in `suite.json`.
Reports record the resolved path and per-candidate evidence counts when available.

## Outputs

The inference directory stores the version, input and model identity, mmCIF predictions, per-rank wall time and failures, and the combined prediction manifest.
For single-chain predictions with undefined ipTM, the exported score uses the model's ranking formula with ipTM set to zero.
The inference manifest records this policy.

Scoring writes `report.json` in the `evaluation/` directory beside the prediction manifest.
Pass `output_dir` to `evaluate` or `--output` to `ofbench score foldbench` to choose another directory.

## Extend model support

FoldBench follows a staged workflow similar to the [Transformers pipeline stages](https://huggingface.co/docs/transformers/en/main_classes/pipelines).
The benchmark resolves case artifacts once, calls the concrete OFoldX folding pipeline for each seed, and exports each result to the prediction manifest.
The folding pipeline already owns typed `prepare`, `forward`, and `postprocess` stages.
Seed-dependent model preparation runs inside each fold call.

When adding a model family, adapt its accepted evidence, sampling arguments, and ranking score at the model boundary in `predictor.py`.
Keep the prediction manifest contract so the same sharding, coverage checks, and evaluator can consume its results.
