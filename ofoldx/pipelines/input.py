# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

r"""
Sequence, recipe, MSA and template conveniences for task Pipelines.

Family pipelines take a ``Structure`` (models never import ``ofoldx.io``); structure files are read above them
(``ofoldx.io``, ``ofoldx.runners``). A ``.safetensors`` path is a native OFoldX artifact.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from os import PathLike
from pathlib import Path, PureWindowsPath

import numpy as np
from multimolecule.io import read_fasta_records

from ..chemistry.construction import Molecule, PolymerSequence, Recipe, RecipeBond, build_system, polymer_sequence
from ..chemistry.definitions import ChemicalComponent, ComponentLibrary, Definitions, configured_library, get_component
from ..chemistry.smiles import read_smiles
from ..data.molecular import AtomSite, BondKind, MolecularSystem, MonomerType
from ..data.structure import Structure
from ..errors import RecordKind, RequestRef, SourceRef, StructureRef, fail
from ..msa import MSA, MsaCollection, alignment, load_msa_collection, read_msa
from ..templates import Template, load_templates

PROTEIN_FASTA_SUFFIXES = (".fa", ".faa", ".fasta", ".seq")

PolymerInput = PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str]
StructureInput = Structure | PolymerInput | Recipe | Mapping[str, object]

_POLYMERS = {"protein": MonomerType.PROTEIN, "rna": MonomerType.RNA, "dna": MonomerType.DNA}


def resolve_structure_input(
    input: StructureInput,
    *,
    library: ComponentLibrary | None = None,
    components: Mapping[str, ChemicalComponent] | None = None,
) -> tuple[Structure, Definitions | None]:
    r"""
    Return the target and the component definitions to retain for export.

    A ``Structure`` passes through with no new definitions. A ``Recipe``, a typed polymer sequence or sequence of
    them, protein text or FASTA (see ``resolve_polymer_input``), or an inline recipe builds an unobserved structure.
    ``library`` defaults to the configured CCD. ``components`` supplies caller definitions to ``build_system``.

    Inline recipes contain an ``entities`` list and optional ``bonds``. Each entity has an ``id`` (instance name or
    list of copies) and exactly one of ``protein``, ``rna``, ``dna``, ``ccd`` or ``smiles``. Entity numbers start at 1
    in list order. SMILES components get unused five-character ids. Use isomeric SMILES to specify stereochemistry.

    A covalent bond names ``first`` and ``second`` as ``[instance, zero-based component index, atom name]``.
    Optional ``order`` (1–4, otherwise unspecified) and ``leaving`` (two lists of atom names, one per endpoint)
    follow ``RecipeBond``.

    Examples:
        ```python
        target = {"entities": [{"id": ["A", "B"], "protein": "GA"}, {"id": "L", "smiles": "C[C@H](O)F"}]}
        structure, definitions = resolve_structure_input(target)
        ```
    """
    if isinstance(input, Structure):
        return input, None
    if components is None:
        components = {}
    if isinstance(input, Mapping):
        recipe, components, library = _inline_recipe(input, components, library)
    elif isinstance(input, Recipe):
        recipe = input
    else:
        recipe = _polymer_recipe(input)
    # Missing molecule definitions would silently omit the corresponding atoms.
    molecules = {
        cid for entity in recipe.entities.values() if isinstance(entity, Molecule) for cid in entity.components
    }
    for cid in sorted(molecules - components.keys()):
        get_component(cid, library=library)
    system, definitions, records = build_system(recipe, library, components)
    # build_system raises on definition conflicts and reports attachment conflicts separately.
    conflicts = records.where(kind=RecordKind.CONFLICT)
    if len(conflicts):
        fail("read_conflicts", conflicts=tuple(conflicts))
    return Structure.unobserved(system), definitions


def resolve_polymer_input(
    input: Structure | PolymerInput,
    *,
    library: ComponentLibrary | None = None,
) -> Structure:
    r"""
    A structure as given, or one built from polymer sequences with nothing observed.

    Inline text and protein FASTA files (``.fa``, ``.faa``, ``.fasta``, ``.seq``) are protein one-letter sequences
    (``polymer_sequence``); nucleic acids need a typed ``PolymerSequence``, because one-letter text alone does not
    distinguish DNA from RNA. Bare strings without a file suffix are sequences.
    Instances are named by the FASTA record ids, else ``chain_1``, ``chain_2``, …;
    identical sequences are one entity.

    Raises:
        InvalidRequestError: ``format_unknown`` for a path that is not a protein FASTA file.
            ``request_invalid_sequence`` for an unsupported inline sequence symbol.
        ContradictionError: ``sequence_name_duplicate`` when two FASTA records name one instance.
    """
    if isinstance(input, Structure):
        return input
    system, _, _ = build_system(_polymer_recipe(input), library)
    return Structure.unobserved(system)


def resolve_msa_input(
    msa: Mapping[str, MSA] | MsaCollection | str | PathLike[str] | None,
    system: MolecularSystem,
    *,
    monomer_types: Collection[MonomerType],
) -> Mapping[str, MSA] | MsaCollection | None:
    r"""
    Pools by instance or an exact plan; a path is read.

    A ``.safetensors`` path is a native ``MsaCollection``, loaded exactly. Any other path is a text alignment (A3M or
    aligned FASTA, every row as written) of the one entity whose instances are of ``monomer_types``
    (``instance_monomer``), bound to every instance of that entity.

    Raises:
        InsufficientInformationError: ``msa_entity_unresolved`` when no entity or several entities match.
    """
    if not isinstance(msa, str | PathLike):
        return msa
    path = Path(msa).expanduser()
    if path.suffix.lower() == ".safetensors":
        return load_msa_collection(path)
    matching = np.isin(alignment.instance_monomer(system), [int(monomer) for monomer in monomer_types])
    entities, first = np.unique(system.instance_entity[matching], return_index=True)
    if len(entities) != 1:
        instances = np.flatnonzero(matching)[first]
        fail(
            "msa_entity_unresolved",
            RequestRef("msa", str(path)),
            candidates=tuple(StructureRef(instance=int(instance)) for instance in instances),
        )
    entity_id = str(system.text("entity", system.entity_symbol[entities[:1]])[0])
    return alignment.entity_pools(read_msa(path, entity_id=entity_id), system)


def resolve_template_input(templates: Sequence[Template] | str | PathLike[str]) -> tuple[Template, ...]:
    r"""Templates as given, or the native template artifact at a path."""
    if isinstance(templates, str | PathLike):
        return load_templates(Path(templates).expanduser())
    return tuple(templates)


def _polymer_recipe(input: PolymerInput) -> Recipe:
    r"""One entity per distinct polymer sequence, in first occurrence order."""
    if isinstance(input, PolymerSequence):
        named = [("chain_1", input)]
    elif not isinstance(input, str | PathLike):
        named = [(f"chain_{index + 1}", sequence) for index, sequence in enumerate(input)]
    else:
        path = Path(input)
        if str(path).lower().endswith(PROTEIN_FASTA_SUFFIXES):
            path = path.expanduser()
            named = [
                (
                    record.id or f"chain_{index + 1}",
                    polymer_sequence(record.sequence.strip().upper(), MonomerType.PROTEIN),
                )
                for index, record in enumerate(read_fasta_records(path))
            ]
            names = [name for name, _ in named]
            for index, name in enumerate(names):
                if name in names[:index]:
                    fail("sequence_name_duplicate", SourceRef(str(path), index), instance=name)
        elif isinstance(input, str) and not path.suffix and PureWindowsPath(input).name == input:
            named = [("chain_1", polymer_sequence(input.strip().upper(), MonomerType.PROTEIN))]
        else:
            fail("format_unknown", RequestRef("input", str(path)))
    if not named or any(not isinstance(seq, PolymerSequence) or not seq.components for _, seq in named):
        fail("value_invalid", RequestRef("input", str(input)), reason="expected nonempty polymer sequences")
    entities = {sequence: str(index + 1) for index, sequence in enumerate(dict.fromkeys(s for _, s in named))}
    return Recipe({entity: sequence for sequence, entity in entities.items()}, {n: entities[s] for n, s in named})


def _inline_recipe(
    source: Mapping[str, object],
    components: Mapping[str, ChemicalComponent],
    library: ComponentLibrary | None,
) -> tuple[Recipe, Mapping[str, ChemicalComponent], ComponentLibrary]:
    r"""Parse one complex, allocating SMILES ids against the same CCD used for construction."""
    rows, bonds = source.get("entities"), source.get("bonds", [])
    if set(source) - {"entities", "bonds"} or not isinstance(rows, list) or not rows or not isinstance(bonds, list):
        fail("value_invalid", RequestRef("recipe", str(source)), reason="expected entities and optional bonds")
    instances: dict[str, str] = {}
    specs: list[tuple[str, str]] = []
    for index, row in enumerate(rows):
        ref = RequestRef(f"entities[{index}]", str(row))
        if not isinstance(row, Mapping) or "id" not in row or len(row) != 2:
            fail("value_invalid", ref, reason="expected id and one entity type")
        (kind,) = set(row) - {"id"}
        value = row[kind]
        if kind not in (*_POLYMERS, "ccd", "smiles") or not isinstance(value, str) or not value.strip():
            fail("value_invalid", ref, reason="expected protein, rna, dna, ccd or smiles text")
        names = row["id"] if isinstance(row["id"], list) else [row["id"]]
        if not names:
            fail("value_invalid", ref, reason="empty instance list")
        for name in names:
            if not isinstance(name, str) or not name or name.split() != [name] or name in instances:
                fail("value_invalid", ref, reason="expected unique nonempty instance ids")
            instances[name] = str(index + 1)
        specs.append((kind, value))

    links = tuple(_recipe_bond(index, bond) for index, bond in enumerate(bonds))
    library = configured_library() if library is None else library
    reserved = {value for kind, value in specs if kind == "ccd"} | set(components)
    ids = (f"S{i:04d}" for i in range(1, 10000))
    entities: dict[str, PolymerSequence | Molecule] = {}
    definitions = dict(components)
    for number, (kind, value) in enumerate(specs, 1):
        if kind in _POLYMERS:
            entities[str(number)] = polymer_sequence(value.strip().upper(), _POLYMERS[kind])
        elif kind == "ccd":
            entities[str(number)] = Molecule((value,))
        else:
            cid = next((key for key in ids if key not in reserved and key not in library), None)
            if cid is None:
                fail("value_invalid", RequestRef("smiles", value), reason="no unused SMILES component ids")
            definitions[cid] = read_smiles(value, component_id=cid).component
            entities[str(number)] = Molecule((cid,))
    return Recipe(entities, instances, links), definitions, library


def _recipe_bond(index: int, bond: object) -> RecipeBond:
    r"""Read a covalent link using the zero-based component ordinals of AtomSite."""
    ref = RequestRef(f"bonds[{index}]", str(bond))
    if not isinstance(bond, Mapping) or set(bond) - {"first", "second", "order", "leaving"}:
        fail("value_invalid", ref, reason="expected first, second and optional order and leaving")

    def endpoint(site: object) -> AtomSite:
        r"""Validate one instance, component ordinal and atom name."""
        if not isinstance(site, list) or len(site) != 3:
            fail("value_invalid", ref, reason="expected [instance, component index, atom name]")
        name, position, atom = site
        if not isinstance(name, str) or type(position) is not int or position < 0 or not isinstance(atom, str):
            fail("value_invalid", ref, reason="expected instance, zero-based component index and atom name")
        return AtomSite(name, position, atom)

    first, second = endpoint(bond.get("first")), endpoint(bond.get("second"))
    order = bond.get("order")
    if order is not None and (type(order) is not int or order not in range(1, 5)):
        fail("value_invalid", ref, reason="bond order must be an integer from 1 to 4")
    leaving = bond.get("leaving", [[], []])
    if (
        not isinstance(leaving, list)
        or len(leaving) != 2
        or not all(isinstance(side, list) and all(isinstance(atom, str) for atom in side) for side in leaving)
    ):
        fail("value_invalid", ref, reason="expected two lists of leaving atom names")
    return RecipeBond(first, second, order, BondKind.COVALENT, (tuple(leaving[0]), tuple(leaving[1])))
