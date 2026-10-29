---
pretty_name: OFoldX Chemical Component Dictionary
task_categories:
  - other
tags:
  - ofoldx
  - reference-data
  - chemistry
  - structural-biology
  - safetensors
---

# OFoldX Chemical Component Dictionary

The OFoldX Chemical Component Dictionary (CCD) lets you look up an atom or bond definition by its wwPDB component ID.
Each entry describes one component, independent of the structures in which it occurs.
For example, every occurrence of `ALA` can refer to the same alanine definition while retaining its own coordinates and connections.

## Dataset Details

OFoldX builds this dataset from the [wwPDB Chemical Component Dictionary](https://www.wwpdb.org/data/ccd).
The dictionary describes the components found in PDB entries, including standard residues, modified residues, ligands, and ions.
OFoldX stores the definitions in a single indexed file and records how it resolved the source data in a separate provenance file.

### Dataset Specification

| File                                     | Contents                                                                                        |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `components.safetensors`                 | Component definitions indexed by CCD ID, in the `ofoldx.ccd/7` format.                          |
| `components.safetensors.provenance.json` | Source, snapshot identity, SHA-256 digests, build tool, and findings for individual components. |

Both files belong to the same snapshot.
The dictionary is a lookup table without training, validation, or test splits.

For example, the [December 19, 2026 snapshot](https://huggingface.co/datasets/oteam/ccd/blob/f1397f74964d1f2f78212a3d87f6617f0e87f911/components.safetensors.provenance.json) contains 52,450 components, 2,507,468 atoms, and 2,609,705 bonds.
The counts describe that snapshot. Each release records its own totals in the provenance file.

### Links

- **Dataset**: [oteam/ccd](https://huggingface.co/datasets/oteam/ccd)
- **Source**: [wwPDB Chemical Component Dictionary](https://www.wwpdb.org/data/ccd)
- **Code**: [ofoldx.reference.ccd](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/reference/ccd)

## Usage

### Direct Use

Look up a component with the OFoldX Python API.

```python
from ofoldx.reference.ccd import download, load_library

artifact = download()
library = load_library(artifact)
alanine = library.definition("ALA")
print(alanine.component_id, alanine.atom_names)
```

`download()` retrieves both files from the same Hub revision and validates them before returning the local artifact path.
`library.definition(id)` returns `None` when the snapshot has no definition for that ID.

### Offline Use

Download a snapshot once and set `OFOLDX_CCD_ARTIFACT` to the returned file path.

```bash
export OFOLDX_CCD_ARTIFACT="$(python -m ofoldx.reference.ccd download)"
```

To pin a snapshot, pass a tag or commit to `download(revision=...)` or the CLI option `--revision`.
Use `--local-files-only` to read the Hub cache offline.
An explicit local path takes precedence over the default dataset. OFoldX reports a missing or invalid file instead of downloading a replacement.

## Dataset Structure

### Data Fields

Each component has a three-letter or extended wwPDB identifier.
A `ChemicalComponent` contains fields for the whole component, its atoms, and its bonds.
The atom fields share a common index, and bonds refer to that index.

| Field                             | Description                                                        |
| --------------------------------- | ------------------------------------------------------------------ |
| `component_id`                    | The dictionary key, such as `ALA`.                                 |
| `chem_comp_type`, `parents`       | Component type and parent component IDs, when known.               |
| `atom_names`, `element`, `charge` | Atom names, atomic numbers, and formal charges in component order. |
| `bond_atoms`, `bond_order`        | Pairs of atom indices and the order assigned to each bond.         |
| `reference_source`                | The source or status of the component's reference coordinates.     |

### Snapshot Provenance

The provenance file identifies the wwPDB snapshot and the artifact built from it.
Use `source_sha256` to compare input bytes and `sha256` to compare artifacts.
The `counts` field summarizes the build. The `named` and `by_component` fields identify the records behind those counts.

```python
import json

provenance = json.loads(artifact.with_name(artifact.name + ".provenance.json").read_text())
print(provenance["content_version"], provenance["counts"]["components"])
print(provenance["sha256"])
```

## Dataset Creation

The OFoldX builder reads one component per CIF block, checks atom and bond references, and records how it handled missing or conflicting information.
It writes the dictionary and its provenance together, then validates the completed dataset.

To reproduce a build from a saved wwPDB release, supply the source file and its release identifier.

```bash
python -m ofoldx.reference.ccd build \
  --source ./components.cif.gz \
  --content-version YOUR_CCD_RELEASE \
  --output ./ccd
```

The builder accepts a local CIF file, a gzipped CIF file, or an HTTP(S) URL.
Omitting `--source` uses the [current wwPDB download](https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz).
A local build includes both data files and this dataset card.
To publish a snapshot, use `python -m ofoldx.reference.ccd upload ./ccd --repo-id YOUR_DATASET_ID`.

## Limitations

A component definition describes the reference compound. An individual structure can have different observed atoms, charges, or connections.
Use the structure record to determine what was observed at a particular site.
The dictionary preserves unknown and conflicting information, so a valid artifact can contain a component with unresolved stereochemistry or missing reference coordinates.

## Citation

Please cite the [wwPDB Chemical Component Dictionary](https://www.wwpdb.org/data/ccd) and record the snapshot used in your work.

Westbrook et al. (2015). [The chemical component dictionary: complete descriptions of constituent molecules in experimentally determined 3D macromolecules in the Protein Data Bank](https://doi.org/10.1093/bioinformatics/btu789). _Bioinformatics_, 31(8), 1274–1278.

## Contact

Please use [OFoldX issues](https://github.com/OTeam-AI4S/OFoldX/issues) for questions about this dataset or its conversion.
For corrections to the original dictionary, contact the [wwPDB](https://www.wwpdb.org/data/ccd).

## License

The [wwPDB usage policy](https://www.wwpdb.org/about/usage-policies) makes the source data available under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The OFoldX code and documentation are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).
