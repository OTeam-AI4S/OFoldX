# Hub

Use `ofoldx.hub` to download model or dataset snapshots, resolve local repository paths, and publish repository files on the Hugging Face Hub.

## Usage

Resolve the OFoldX ProteinMPNN checkpoint repository, then use its local snapshot to score the protein backbone in `backbone.cif`:

```python
from ofoldx import pipeline
from ofoldx.hub import resolve_repository
from ofoldx.io import read_structure

repository = resolve_repository("oteam/proteinmpnn")
structure, report = read_structure("backbone.cif")
scorer = pipeline("score", model=repository)
result = scorer(structure, seed=1016)
print(repository.commit)
print(result.scores["designed_sequence_nll"].value)
```

The returned `ResolvedRepository` contains the local path and the Hub commit.
Keep the commit with your run configuration to identify the snapshot you used.
For a local directory, the result contains that path and `commit=None`.

## Select a Snapshot

`resolve_repository` accepts a Hub repository ID, a local path, or an existing `ResolvedRepository`.
`resolve_hub_repository` downloads a Hub snapshot directly.

- Use `revision` to select a Hub branch, tag or commit.
  Local paths require `revision=None`.
- Use `allow_patterns` to select files to download.
- Set `local_files_only=True` to use files already in the local cache.
  This setting also applies when loading weight shards from the resolved snapshot.
- Use `repo_type="dataset"` for datasets.
  The default is `"model"`.

A `ResolvedRepository` also retains its repository type and component subdirectory.
Pass it to a loader to fetch additional files from the same Hub commit.
If you supply `revision` again, it must match the resolved commit.

## Load Model Repositories

`pipeline` loads the model, processor and task workflow together.
`AutoModel` loads the model and its weights.
`AutoProcessor` reads `model.json`, `processor.json` and any files under `processor_files/` without downloading weights.
The lower-level loading helpers are available from `ofoldx.hub`.

Repository loads default to CPU.
Pass `device` to load on another device or `dtype` to override floating-point dtypes.
Omitting `dtype` preserves the restored model dtypes and saved processor output dtypes.

For the chemical component dictionary, use [the CCD functions](../reference/ccd/README.md).
They download a dataset snapshot and check the artifact with its provenance sidecar.

## Publish a Repository

After converting or exporting a local model, publish its directory to your Hub namespace:

```python
from ofoldx.hub import upload_repository

commit = upload_repository("./models/proteinmpnn", "YOUR_NAMESPACE/proteinmpnn")
print(commit.oid)
```

Replace `YOUR_NAMESPACE` with your destination namespace.
`upload_repository` mirrors `model.json`, `processor.json`, `processor_files/`, `pipeline.json`, and native model weights and indexes at the repository root and in subdirectories.
It removes matching remote files whose paths are absent from the upload directory.
Other remote files are kept unless the upload replaces the same path.

Conversion writes the model card and license documents to the local repository.
A converter or a pipeline's `save` also uploads the saved directory when given `repo_id`.

Model uploads exclude OFoldX temporary files.
Use `upload_folder` to select other repository types or provide your own file patterns.

## Related Modules

- [Models](../models/README.md): model families and native repositories.
- [Pipelines](../pipelines/README.md): load and execute model and composite workflows.
- [CCD](../reference/ccd/README.md): build, download and publish chemical component dictionaries.
