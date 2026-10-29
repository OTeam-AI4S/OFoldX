# Chemistry

`ofoldx.chemistry` resolves chemical component definitions, constructs molecular graphs from explicit recipes, and imports SMILES.
It gives model preparation a chemical graph with stated identities, bonds, and knowledge states.
Coordinates and observations belong to the canonical values in [Data](../data/README.md).

## Usage

Import a ligand definition directly from SMILES:

```python
from ofoldx.chemistry import read_smiles

imported = read_smiles("CCO", component_id="SMIL1")
component = imported.component
print(component.component_id, component.atom_names)
print(len(imported.records))
```

Choose a component ID unused by your CCD and other input definitions.
Include stereochemical tags in the SMILES when the configuration is known.
For an inline component without a reference conformer, the reader uses explicit R/S and E/Z labels when it can verify them on the chemical graph.
To construct a polymer, state its sequence and physical instances.
CCD definitions are downloaded from `oteam/ccd` on first use and cached; the [CCD guide](../reference/ccd/README.md) describes local artifact overrides and offline use.

```python
from ofoldx.chemistry import Recipe, build_system, polymer_sequence
from ofoldx.data import MonomerType, Structure

sequence = polymer_sequence("GA", MonomerType.PROTEIN)
recipe = Recipe(entities={"protein": sequence}, instances={"A": "protein"})
system, definitions, records = build_system(recipe)
target = Structure.unobserved(system)
```

`system` holds the molecular graph.
`target` makes its unavailable coordinates explicit; prediction pipelines can prepare such a target according to their own scientific requirements.

## Definitions and Recipes

- `ChemicalComponent` describes one component's atoms, bonds, stereochemistry, reference geometry, and knowledge states.
  `ComponentLibrary` reads a versioned CCD artifact; `Definitions` records the definitions used in a build or read.
- `PolymerSequence` gives an entity's ordered component identities.
  `polymer_sequence` converts an explicitly typed protein, RNA, or DNA alphabet into CCD component IDs.
  Ambiguous letters are refused where no single component is determined.
- `Recipe` separates entity definitions from their named physical instances.
  Reusing one entity in several instances describes copies of the same sequence.
  `RecipeBond` states additional bonds and their declared leaving atoms.
- `Molecule` lists a non-polymer entity's components.
  Caller definitions, including `read_smiles(...).component`, can be supplied to `build_system` through its `components` argument.

SMILES syntax, chemical identity, reference conformers, and observed coordinates carry distinct evidence.
The definition and construction APIs retain unknown facts and report contradictions.
A default structure read applies no consumer assumptions; select explicit `AssumptionSet` rules when a task requires them.

Reference conformer embedding and RDKit conversion operate on the chemical information their concrete functions require.
A generated conformer does not become an experimental observation.

## Local chemical states

OFoldX resolves each occurrence against its own site charges, observed hydrogens and connections.
The component definition stays unchanged.
For a fully observed protonated nitrogen, matching occupancies and reference bond orders can establish a formal charge of +1.
The graph records the derived charge, the source cell keeps its explicit zero and the read report cites the supporting atoms.
The reader can reconcile carboxylate bond orders, neutralisation in simple aromatic C/N rings and additions to carbonyl or iminium carbon.
A guanidinium double bond moves only when one donor and one acceptor agree on the transfer and the centre has no competing connection.
An extra hydrogen requires a fully observed reference, a unique host and a consistent valence balance.

The read report records the evidence for derived bonds and displaced protons.
When several assignments remain possible, the graph retains their shared facts and marks the varying charges, bond orders or hydrogen counts unknown.
Model preparation checks the facts required by that model.

## Related Modules

- [CCD](../reference/ccd/README.md): build, cache, and share the component library.
- [Data](../data/README.md): molecular values, graph edits, projections, and coordinate evidence.
- [I/O](../io/README.md): read source definitions and structure observations together.
- [Models](../models/README.md): family-specific preparation and chemical capacity.
