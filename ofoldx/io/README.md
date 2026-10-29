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
| `altloc`      | Highest occupancy, coherent selection, sampling, or a named label    |
| `generator`   | NumPy random generator required for `sample_occupancy`               |
| `components`  | Caller-supplied component definitions                                |
| `library`     | An explicit CCD library                                              |
| `assumptions` | Explicit consumer assumptions; the default read applies none         |
| `errors`      | `"raise"` (default), `"record"`, or `"recover"`                      |

For example, `components={"SMIL1": read_smiles("CCO", component_id="SMIL1").component}` supplies a ligand definition created with [`read_smiles`][ofoldx.chemistry.smiles.read_smiles].

`errors="raise"` rejects conflicting declarations with `ContradictionError(read_conflicts)` and ambiguous covalent connections with `InsufficientInformationError(read_ambiguous_connections)`.
`errors="record"` uses the same strict parsing and returns those findings in the report. Unresolved facts remain undetermined. Invalid input such as an out-of-range occupancy still raises.
`errors="recover"` permits lossy recovery and warns once per conflict code. Check `report.selection.errors` for the requested policy and `report.records` for the actions taken.
`read_input(path, errors=...)` forwards the policy for PDB and mmCIF files and returns only the structure.

A terminal group can leave an automatic junction unresolved when the opposite port is missing or the observed geometry rules out the link.
The mmCIF writer records missing endpoints and measured linkage outliers for these gaps.
The reader preserves each model's author numbering. It resolves entry-wide connections against the numbering scheme.
A later model can introduce a water chain when both the entity type and the component identify water.
For metal contacts in the same symmetry image of a later model, the reader retains only a unique candidate within 5 Å when both endpoints are located.
Only selected copies of the same monatomic ion with matching author addresses and atom names can replace the original endpoint.
Missing coordinates and zero occupancies cannot support reassignment. The distance check still applies to the original pair.
An unlabelled, fully occupied heavy atom deposited once constrains both alternate components when its name and element match both definitions.
An explicit connection naming that shared observation follows it to the selected component unless the declaration specifies an alternate location.
A blank-symmetry `SSBOND` combined with a `CONECT` declaration of the same pair can leave a covalent connection ambiguous.

### Recovery

Use `read_structure(path, errors="recover")` to inspect inconsistent files.
An invalid or conflicting occupancy uncertainty is discarded before checking the occupancy.
An out-of-range occupancy and its uncertainty become unknown. The coordinates are retained.
The reader ranks competing alternatives by mean known occupancy. Alternatives with no known occupancy come last in source order.
For missing occupancies, `altloc_occupancy_recovered` records the ranking rule and affected rows.
Duplicate observations keep the first compatible row in file order. The selected model's first explicit atom-site identity takes precedence over conflicting entry tables.
Unresolvable connections are skipped. If no coherent assignment exists, the reader reports the switch to highest occupancy.
The reader uses the listed `SEQRES` residues when their count disagrees with `numRes` and can retain a chain missing from `_struct_asym`.
When an atom address is incomplete, the reader uses the surviving chain and site identifiers to keep the observations separate and marks the affected connections incomplete.
Ambiguous covalent connections remain unresolved. Only explicitly requested chemical assumptions apply.
If the full read fails, the reader retains recoverable coordinates from the selected model without applying the assembly.
The `coordinate_only_read` record gives the original failure code. If no coordinates can be recovered, the structure is empty.

### Polymer junctions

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

### Alternate locations

Pass `altloc="coherent"` to honor declared mmCIF alternate-ensemble membership and rule out alternatives whose observed heavy atoms overlap atoms at other sites within 1 Å.
It also excludes alternatives that put the observed ends of a declared standard polymer junction more than 4 Å apart when another alternative places them within a plausible bond length.
Clashing water and nonpolymer sites can omit their coordinates when the heavy atoms share the same alternate labels and each has total occupancy below one.
Covalently linked sites and sites participating in a declared ensemble stay present.
The reader selects required sites first, then optional nonpolymers (including ions), then optional waters.
Within each tier it maximizes the sum of mean reported occupancies and fixes the choices before proceeding to the next tier.
Absence scores zero, so a site with a compatible positive-occupancy alternative stays present.
Independent sites still use highest occupancy.
The read report records selected labels and absent sites by representative atom row in the source.

Pass `altloc="sample_occupancy"` with a NumPy `generator` to draw a compatible view.
Sampling follows the same tiers as coherent selection, visiting sites in random order within each linked group.
A choice is weighted by mean occupancy among the remaining alternatives.
For an optional site, the mean unoccupied fraction weights absence of the whole site, including water and monatomic ions.
Forced choices propagate before the next draw, so repeating one linked 60/40 event at several sites still gives 60/40.
For partial constraints this defines a sampling policy. Site occupancies alone do not specify a joint distribution.
If a draw reaches a dead end the reader retries, then falls back to coherent selection after 32 attempts or on zero total weight.

The report provides `conflicts()`, `unknowns()`, and `unrealised()` views, document metadata, component definitions, and the outcome of connection declarations.
Select chains, water, and hydrogens on the returned structure with `structure.select(chains=..., water=False, hydrogens=False)`; see [Data](../data/README.md).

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
