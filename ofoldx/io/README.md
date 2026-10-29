# I/O

`ofoldx.io` reads and writes mmCIF, PDB, and native OFoldX structures. Read reports retain source metadata and
chemical definitions; write reports describe information that an exchange format cannot preserve.

## Usage

Set `OFOLDX_CCD_ARTIFACT` to an existing CCD artifact before reading a structure.

Read a structure and write it as mmCIF with the definitions used during the read:

```python
from ofoldx.io import read_structure, write_structure

structure, report = read_structure("input.cif")
write_report = write_structure(structure, "output.cif", definitions=report.definitions)
print(structure.coordinates.shape)
print(len(write_report.records))
```

Supply your `input.cif`. An explicit `library=` can also be supplied to a read or write.

## Reading Structures

[`read_structure`][ofoldx.io.read.read_structure] returns a `Structure` and a `ReadReport`. It accepts a file path
or a parsed source. Parse an ensemble once when reading several models:

```python
from ofoldx.io import read_source, read_structure

source = read_source("ensemble.pdb")
reads = [read_structure(source, model=number) for number in source.models]
```

| Option        | Selection                                                            |
| ------------- | -------------------------------------------------------------------- |
| `model`       | Model number; the first model by default                             |
| `assembly`    | mmCIF assembly ID or PDB biomolecule; deposited instances by default |
| `altloc`      | Highest occupancy or a named alternate location                      |
| `components`  | Caller-supplied component definitions                                |
| `on_conflict` | Raise on conflicts or retain affected facts as undetermined records  |
| `library`     | An explicit CCD library                                              |
| `assumptions` | Explicit consumer assumptions; the default read applies none         |

For example, `components={"LIG": read_smiles("CCO", component_id="LIG").component}` supplies a ligand definition
created with [`read_smiles`][ofoldx.chemistry.smiles.read_smiles].

The default `on_conflict="raise"` reports conflicting declarations with `ContradictionError(read_conflicts)`.
Connections admitting several readings, such as a blank-symmetry `SSBOND` combined with a `CONECT` declaration of
the same pair, raise `InsufficientInformationError(read_ambiguous_connections)`. `on_conflict="record"` retains
those findings and leaves the affected facts undetermined.

The report provides `conflicts()`, `unknowns()`, and `unrealised()` views, document metadata, component definitions,
and the outcome of connection declarations. Select chains, water, and hydrogens on the returned structure with
`structure.select(chains=..., water=False, hydrogens=False)`; see [Data](../data/README.md).

### How the Reader Builds a Structure

A file can declare a site without coordinates or list several components at one position.
The reader identifies the candidates at each site before selecting which atom rows to use.

1. **Parse the file and decode the model.**
   `read_source` parses mmCIF or PDB. `Source.tables` decodes the records for the requested model into typed tables.
2. **Bind atom rows to sites and resolve component definitions.**
   `bind_sites` matches each row to a candidate at a polymer, branch, ligand or water site.
   It retains declared sites without coordinates.
   `resolve_definitions` looks up the candidate IDs using the file, the CCD and caller-supplied definitions.
3. **Select site alternatives.**
   `select_site_alternatives` chooses a component and alternate location at each site.
   It selects atom rows. Charge and protonation depend on separate evidence.
4. **Resolve connections and their chemical effects.**
   `symmetry` interprets crystal operators.
   `resolve_connections` binds endpoints, checks polymer junctions and groups repeated declarations.
   `resolve_attachments` determines how connections affect atoms, bonds, charges and stereochemistry.
5. **Build the graph and map observations to its atoms.**
   `realize_graph` builds graph arrays and maps source atoms and connections to graph indices.
   The reader restores stereo and copy information, fills in coordinates, occupancy and identifiers,
   then expands the requested assembly.
6. **Validate the structure and return the report.**
   `MolecularSystem.from_arrays` and `Structure.from_arrays` validate the completed columns and make read-only copies.
   The `ReadReport` records the selection, assumptions, conflicts and source references.

## Writing and Native Artifacts

[`write_structure`][ofoldx.io.write.write_structure] returns a `WriteReport`. Its records identify information that
mmCIF or PDB cannot carry, aggregated by chain instance for repeated atom or residue losses. Required identifiers
must be present, or explicitly assigned with `identity="assign"`; assignments are included in the report.

For a structure read from an exchange format, writing that format and reading it under the same CCD library,
assumptions, and configuration preserves supported facts. The report identifies losses, including a frame stated
only through `_atom_sites.Cartn_transf_*` and unknown declared branch-link orders. Projections, chemical edits, and
model outputs are written with the information that the chosen format supports.

Pass `definitions=report.definitions` when writing mmCIF to retain definitions that differ from the selected CCD
library. A definition equal to its library entry can be recovered from that library on the next read.

Use native artifacts to retain the full `Structure` value:

```python
from ofoldx.io import load_definitions, load_structure, save_structure

save_structure(structure, "structure.safetensors", definitions=report.definitions)
restored = load_structure("structure.safetensors")
definitions = load_definitions("structure.safetensors")
print(restored.coordinates.shape)
```

## CIF Syntax

[`read_cif`][ofoldx.io.cif.read_cif] and [`parse_cif`][ofoldx.io.cif.parse_cif] expose CIF blocks and categories.
`TokenState` distinguishes a stated value, unknown `?`, inapplicable `.`, and an item absent from its category.
Sequence alignments have their own readers in [MSA](../msa/README.md).

[ofoldx.chemistry.smiles.read_smiles]: https://ofoldx.valtech.ai/chemistry/smiles/#ofoldx.chemistry.smiles.read_smiles
[ofoldx.io.cif.parse_cif]: https://ofoldx.valtech.ai/io/cif/#ofoldx.io.cif.parse_cif
[ofoldx.io.cif.read_cif]: https://ofoldx.valtech.ai/io/cif/#ofoldx.io.cif.read_cif
[ofoldx.io.read.read_structure]: https://ofoldx.valtech.ai/io/read/#ofoldx.io.read.read_structure
[ofoldx.io.write.write_structure]: https://ofoldx.valtech.ai/io/write/#ofoldx.io.write.write_structure
