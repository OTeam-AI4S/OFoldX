# I/O

`ofoldx.io` reads and writes mmCIF, PDB, and native OFoldX structures.
Read reports retain source metadata and chemical definitions; write reports describe information that an exchange format cannot preserve.

## Usage

Read a structure and write it as mmCIF with the definitions used during the read:

```python
from ofoldx.io import read_structure, write_structure

structure, report = read_structure("input.cif")
write_report = write_structure(structure, "output.cif", definitions=report.definitions)
print(structure.coordinates.shape)
print(len(write_report.records))
```

Supply your `input.cif`.
Chemical definitions come from the cached `oteam/ccd` dataset by default.
The [CCD guide](../reference/ccd/README.md) explains local library overrides and offline use.
An explicit `library=` can also be supplied to a read or write.

## Reading Structures

[`read_structure`][ofoldx.io.read.read_structure] returns a `Structure` and a `ReadReport`.
It accepts a file path or a parsed source.
Parse an ensemble once when reading several models:

```python
from ofoldx.io import read_source, read_structure

source = read_source("ensemble.pdb")
reads = [read_structure(source, model=number) for number in source.models]
```

| Option        | Selection                                                            |
| ------------- | -------------------------------------------------------------------- |
| `model`       | Model number; the first model by default                             |
| `assembly`    | mmCIF assembly ID or PDB biomolecule; deposited instances by default |
| `altloc`      | Highest occupancy, coherent selection, or a named alternate location |
| `components`  | Caller-supplied component definitions                                |
| `on_conflict` | Raise on conflicts or retain affected facts as undetermined records  |
| `library`     | An explicit CCD library                                              |
| `assumptions` | Explicit consumer assumptions; the default read applies none         |
| `unsafe`      | Warn and retain recoverable PDB or mmCIF conflicts (default `False`) |

For example, `components={"SMIL1": read_smiles("CCO", component_id="SMIL1").component}` supplies a ligand definition created with [`read_smiles`][ofoldx.chemistry.smiles.read_smiles].

The default `on_conflict="raise"` reports conflicting declarations with `ContradictionError(read_conflicts)`.
Connections admitting several readings, such as a blank-symmetry `SSBOND` combined with a `CONECT` declaration of the same pair, raise `InsufficientInformationError(read_ambiguous_connections)`.
`on_conflict="record"` retains those findings and leaves the affected facts undetermined.

Use `read_structure(path, unsafe=True)` to inspect inconsistent files.
The reader uses the listed `SEQRES` residues when their count disagrees with `numRes` and can retain a chain missing from `_struct_asym` when its entity and residues are unambiguous.
Recoverable conflicts remain in the report. The reader emits one `UserWarning` per code even with `on_conflict="record"`.
Ambiguous covalent connections remain unresolved. Only explicitly requested chemical assumptions apply.
Malformed fields, ambiguous atom identities and invalid assembly references still raise.
`read_input(path, unsafe=True)` forwards the option for PDB and mmCIF only.

For PDB chains without `SEQRES`, `TER` separates fragments even when the chain ID is reused.
Within a fragment, consecutive residue numbers or insertion codes and compatible observed C–N or O3′–P coordinates can establish a standard junction.
The report retains `seqres_absent` and identifies both source rows for each `junction_inferred_from_coordinates`.
A candidate lacking sufficient evidence remains unresolved (`junction_unresolved_missing_seqres`).
When only the numbering breaks continuity, the reader reports `pdb_nonsequential_polymer_gap`.
For intentionally gapped numbering, pass `assumptions=AssumptionSet(frozenset({AssumptionRule.PDB_JUNCTION_FROM_GEOMETRY}))` from `ofoldx.chemistry`.
The report identifies each accepted bond as `pdb_junction_assumed` and its order has basis `ASSUMED`.
This rule cannot bridge a `TER` or an intervening residue listed in `REMARK 465`.

The other rules report `standard_junction_assumed`, `link_coordination_assumed` or `covalent_order_assumed` only when the resulting bond relies on that assumption.
A bond order established by local chemistry takes precedence over an assumed single bond.

Pass `altloc="coherent"` to honor declared mmCIF alternate-ensemble membership and rule out alternatives whose observed heavy atoms overlap atoms at other sites within 1 Å.
It also excludes alternatives that put the observed ends of a declared standard polymer junction more than 4 Å apart when another alternative places them within a plausible bond length.
This policy maximizes the sum of mean reported occupancies over compatible site alternatives.
Clashing water and nonpolymer sites can omit their coordinates when the heavy atoms share the same alternate labels and each has total occupancy below one.
For a multi-atom ligand, the mean unoccupied fraction scores absence of the whole site. Covalently linked sites stay present.
Independent sites still use highest occupancy.
The read report records selected labels and absent sites by representative atom row in the source.

The report provides `conflicts()`, `unknowns()`, and `unrealised()` views, document metadata, component definitions, and the outcome of connection declarations.
Select chains, water, and hydrogens on the returned structure with `structure.select(chains=..., water=False, hydrogens=False)`; see [Data](../data/README.md).

## Writing and Native Artifacts

[`write_structure`][ofoldx.io.write.write_structure] returns a `WriteReport`.
Its records identify information that mmCIF or PDB cannot carry, aggregated by chain instance for repeated atom or residue losses.
Use `identity="assign"` to supply missing required identifiers without exporting assumed chemistry.

`write_structure(..., unsafe=True)` assigns missing identifiers and writes assumptions the format can express.
For example, mmCIF can state a metal coordination explicitly, while a PDB `LINK` only identifies the connected atoms.
Keep the report with the file. The writer warns once about assumptions, conflicts, assignments and losses.
PDB field widths and `require_definitions=True` still apply.

For a structure read from an exchange format, writing that format and reading it under the same CCD library, assumptions, and configuration preserves supported facts.
The report identifies losses, including a frame stated only through `_atom_sites.Cartn_transf_*` and unknown declared branch-link orders.
Projections, chemical edits, and model outputs are written with the information that the chosen format supports.

Pass `definitions=report.definitions` when writing mmCIF to retain definitions that differ from the selected CCD library.
A definition equal to its library entry can be recovered from that library on the next read.
An inline definition applies to every occurrence of that component ID in the block. Conflicting definitions raise `definition_set_mismatch`.
Use `require_definitions=True` to refuse a write that would omit a required definition, before publishing the file.
The reader restores local atom and bond configurations and AND/OR stereo groups from the package's private mmCIF categories.
Other readers may only see the standard component tables.

Native artifacts retain the resolved definitions needed for atom-name alignment and reference conformer regeneration.
Use `structure.system.reference_atom_names()` for aligned CCD names and `atom_index(..., reference=True)` to look them up.
The default lookup uses the names in the input file.

```python
from ofoldx.io import load_structure_with_definitions, save_structure

save_structure(structure, "structure.safetensors", definitions=report.definitions)
restored, definitions = load_structure_with_definitions("structure.safetensors")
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
