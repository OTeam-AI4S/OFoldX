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
Read mmCIF and PDB sources into a validated structure and its read report.

Parse the file with ``read_source``, then decode the selected model with ``Source.tables``. Bind atom rows to
sites before resolving their component definitions. Select a component and alternate location at each site,
resolve crystal symmetry, and bind the declared connections to the selected atoms.

``resolve_attachments`` determines how connections affect each component. ``realize_graph`` builds the molecular
graph arrays. The reader restores file-specific information, fills in observations and expands the requested
assembly before publishing the structure and recording the decisions in ``ReadReport``.

The reader works with writable arrays. ``MolecularSystem.from_arrays`` and ``Structure.from_arrays`` validate and
publish read-only copies. Filter chains, water or hydrogens on the resulting structure with ``Structure.select``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import NoReturn, cast, get_args

import numpy as np
from numpy.typing import NDArray

from ..chemistry.attachments import AttachmentResult, resolve_attachments
from ..chemistry.declarations import AssumptionRule, AssumptionSet, AttachmentInputs
from ..chemistry.definitions import (
    ArtifactProvenance,
    ChemicalComponent,
    ComponentLibrary,
    Definitions,
    configured_library,
    resolve_definitions,
)
from ..chemistry.realize import GraphArrays, OccurrenceLayout, graph_records, realize_graph
from ..data.assembly import Copy, replicate_arrays, same_placement
from ..data.molecular import BondKind, EndpointState, MolecularSystem, SystemArrays
from ..data.stereo import permutation_parity
from ..data.structure import (
    CoordinateEvidence,
    CopyId,
    CopyKind,
    OperationNumbering,
    ResolutionKind,
    Structure,
    StructureArrays,
)
from ..data.validation import occupancy_in_range, pointer_to_index
from ..errors import InsufficientInformationError, InvalidRequestError, OFoldXError, RequestRef, SourceRef, fail
from ..provenance import ALLOWED_STATES, Basis, Records, Resolution, SourceRefs, SubjectKind, basis, known, state
from .alternates import declared_ensembles
from .assemblies import assembly_copies
from .binding import NO_CODE, AltlocPolicy, SiteBindings, bind_sites, select_site_alternatives, stated_identity
from .connections import resolve_connections
from .mmcif.decode import private_rows
from .native import load_structure
from .report import AppliedSelection, ReadErrors, ReadReport, SourceInfo
from .source import Source, read_source, recover_coordinates
from .symmetry import CrystalFrame, Symmetry, cell_state, symmetry
from .tables import SourceTables, TableBuilder, model_water

_KNOWN_DECLARED = state(Resolution.KNOWN, Basis.DECLARED)
_UNKNOWN = state(Resolution.UNKNOWN, Basis.NONE)
_CONFLICT = state(Resolution.CONFLICT, Basis.NONE)
_UNKNOWN_DERIVED = state(Resolution.UNKNOWN, Basis.DERIVED)
_INAPPLICABLE_DEFINED = state(Resolution.INAPPLICABLE, Basis.DEFINED)
_DETERMINED = (
    EndpointState.DECLARED_BY_SOURCE,
    EndpointState.DERIVED_FROM_REFERENCE,
    EndpointState.DERIVED_FROM_VALENCE,
    EndpointState.INAPPLICABLE,
)


def read_structure(
    source: str | os.PathLike[str] | Source,
    *,
    model: int | None = None,
    assembly: str | None = None,
    altloc: AltlocPolicy = "highest_occupancy",
    generator: np.random.Generator | None = None,
    components: Mapping[str, ChemicalComponent] | None = None,
    library: ComponentLibrary | None = None,
    assumptions: AssumptionSet = AssumptionSet.EMPTY,
    errors: ReadErrors = "raise",
) -> tuple[Structure, ReadReport]:
    r"""
    Read one model, optionally expand its assembly, and report how the structure was built.

    Args:
        source: A path or a ``Source`` (parse-once reuse; an ensemble is one read per ``source.models`` entry).
        model: The model number; the first model when None.
        assembly: The ``_pdbx_struct_assembly`` id (``REMARK 350`` biomolecule) whose copies to build; the deposited
            native instances when None.
        altloc: ``"highest_occupancy"``, ``"coherent"``, ``"sample_occupancy"``, or one altloc label.
            ``"coherent"`` selects required sites first, then optional nonpolymers, then optional waters.
            ``"sample_occupancy"`` draws sites in random order by their compatible occupancies. Forced
            alternatives follow the draw without reweighting it. Zero total weight or exhausted retries
            fall back to coherent selection.
        generator: NumPy random generator required for ``"sample_occupancy"``.
        components: Caller definitions at archive scope, e.g. ``read_smiles(...).component``.
        library: The versioned CCD artifact; ``configured_library()`` when None.
        assumptions: Consumer assumption rules.
        errors: ``"raise"`` (default) rejects conflicts and ambiguous covalent connections.
            ``"record"`` uses the same strict parsing and returns these findings in the report,
            leaving the affected facts undetermined. ``"recover"`` permits lossy recovery and warns
            once per conflict code. If a full read fails, it returns the recoverable coordinates
            without assembly expansion, or an empty structure. No mode adds chemical assumptions.

    Raises:
        InvalidRequestError: ``value_invalid`` for an unknown ``errors`` policy.
        ContradictionError: ``read_conflicts`` for conflicting declarations in ``"raise"`` mode.
        InsufficientInformationError: ``read_ambiguous_connections`` for ambiguous covalent connections
            in ``"raise"`` mode.
    """
    if errors not in get_args(ReadErrors):
        fail("value_invalid", RequestRef("errors", str(errors)))
    if altloc == "sample_occupancy" and not isinstance(generator, np.random.Generator):
        fail("value_invalid", RequestRef("generator", "sample_occupancy requires a NumPy generator"))
    try:
        source = source if isinstance(source, Source) else read_source(source)
        caller = MappingProxyType(dict(components or {}))
        model = source.models[0] if model is None else model
        structure, report = _read_model(
            source, model, assembly, altloc, assumptions, library, caller, errors=errors, generator=generator
        )
    except OFoldXError as error:
        if errors != "recover":
            raise
        structure, report = _recover_structure(source, model, error)
    if errors == "raise":
        report.raise_for_conflicts()
    elif errors == "recover":
        report.warn_for_conflicts()
    return structure, report


def read_input(input: Structure | str | os.PathLike[str], *, errors: ReadErrors = "raise") -> Structure:
    r"""
    Resolve a structure value or file path into a canonical ``Structure``.

    Args:
        input: A canonical ``Structure``, native ``.safetensors`` artifact, or mmCIF/PDB path.
        errors: Forwarded to ``read_structure`` for mmCIF and PDB files. Use ``read_structure``
            directly to inspect the report.

    Returns:
        The input ``Structure`` unchanged, or the structure read from ``input``.
    """
    if isinstance(input, Structure):
        return input
    path = Path(input).expanduser()
    return load_structure(path) if path.suffix.lower() == ".safetensors" else read_structure(path, errors=errors)[0]


def _read_model(
    source: Source,
    model: int,
    assembly: str | None,
    altloc: AltlocPolicy,
    assumptions: AssumptionSet,
    library: ComponentLibrary | None,
    caller: Mapping[str, ChemicalComponent],
    *,
    errors: ReadErrors,
    generator: np.random.Generator | None,
    coordinates_only: bool = False,
) -> tuple[Structure, ReadReport]:
    r"""Build the selected model and trace its atoms and connections back to the source."""
    recover = errors == "recover"
    tables = source.tables(model, recover=recover)
    if recover:
        tables = _recover_occupancies(tables, model)
    bindings = bind_sites(tables, model, recover=recover)
    if not bindings.instance_symbol and not coordinates_only:
        fail("molecule_absent")
    if source.format == "mmcif" and 0 < len(tables.asyms.id) < len(bindings.instance_asym):
        recovered = _undeclared_chains(tables, bindings, model)
        tables = replace(tables, records=Records.concat([tables.records, recovered]))

    if coordinates_only:
        definitions = Definitions(MappingProxyType({}), Records.empty(), None)
    else:
        components = tables.atoms.symbols.get("comp", ())
        component_ids = {components[k] for k in np.unique(bindings.component).tolist()}
        library = configured_library() if library is None else library
        definitions = resolve_definitions(component_ids, tables.definitions, library, caller)
    ensembles = (
        declared_ensembles(source.categories.get("atom_sites_alt_gen"), tables.atoms.symbols["alt"])
        if altloc in ("coherent", "sample_occupancy")
        else ()
    )
    try:
        selection = select_site_alternatives(
            bindings,
            tables.atoms,
            altloc=altloc,
            ensembles=ensembles,
            junction_source=(tables, definitions),
            generator=generator,
            recover=recover,
        )
    except InsufficientInformationError as error:
        if not recover or error.code != "altloc_no_coherent_state":
            raise
        altloc = "highest_occupancy"
        selection = select_site_alternatives(
            bindings, tables.atoms, altloc=altloc, junction_source=(tables, definitions), recover=True
        )
        builder = TableBuilder(source.block)
        refs = [builder.ref(ref.category, ref.row, ref.item) for ref in error.refs if isinstance(ref, SourceRef)]
        builder.record("altloc_selection_recovered", refs)
        tables = replace(tables, records=Records.concat([tables.records, builder.records(builder.source_refs())]))

    crystal = symmetry(tables.crystal, tables.experiment, tables.refs)
    atoms = tables.atoms
    evidence = np.where(known(atoms.coordinate_state), CoordinateEvidence.OBSERVED, CoordinateEvidence.NONE).astype(
        np.uint8
    )
    _restore_coordinate_evidence(source, atoms.row, evidence)
    inputs, layout, declaration_rows, connection_records = resolve_connections(
        tables,
        bindings,
        selection,
        crystal,
        definitions,
        assumptions,
        observed_coordinates=evidence == CoordinateEvidence.OBSERVED,
        recover=recover,
    )

    result = resolve_attachments(inputs)
    graph = realize_graph(inputs, result, layout)

    # Restoring private mmCIF records replaces whole columns, so only the column mapping needs a copy.
    system_arrays = replace(graph.system, columns=dict(graph.system.columns))
    _restore_stereochemistry(source, system_arrays)
    *copies, incomplete, copy_records = _read_instance_copies(source, layout.instance_symbol)
    copies[2][bindings.instance_asym < -1] = -1  # recovered names are not source label asym IDs
    incomplete[bindings.records.where(code="atom_site_identity_recovered").subject] = True
    if coordinates_only:
        incomplete[:] = True
        copies[2][:] = -1
    complete = system_arrays.columns["instance_connections_complete"]
    system_arrays.columns["instance_connections_complete"] = complete & ~incomplete

    structure_arrays = _build_structure_arrays(
        source, tables, inputs, layout, graph, bindings, crystal, model, copies, evidence
    )
    if coordinates_only:
        columns = structure_arrays.columns
        columns["component_author_text"][:] = -1
        columns["component_author_number"][:] = 0
        columns["component_author_number_state"][:] = _UNKNOWN
        quantum = columns["coordinate_quantum"]
        invalid = (columns["coordinate_evidence"] == CoordinateEvidence.OBSERVED) & (
            ~np.isfinite(quantum) | (quantum == 0)
        )
        # If the printed unit did not survive projection, use the spacing of the retained coordinates.
        magnitude = np.abs(columns["coordinates"][invalid]).max(axis=1)
        quantum[invalid] = np.maximum(magnitude - np.nextafter(magnitude, 0.0), np.finfo(np.float64).smallest_subnormal)

    log = _leaving_flags(tables, inputs, result, graph, declaration_rows)
    log.extend(_assumption_records(inputs, graph))
    records = Records.concat(
        [
            tables.records,
            bindings.records,
            selection.records,
            crystal.records,
            _in_block(definitions.records, tables.refs.block),
            graph_records(connection_records, graph),
            graph.records,
            Records.from_rows(log, inputs.refs),
            copy_records,
            _library(source, definitions.library) if definitions.library is not None else Records.empty(),
        ]
    )

    if assembly is not None:
        system_arrays, structure_arrays, records = _expand_assembly(
            tables, crystal, system_arrays, structure_arrays, assembly, records
        )

    try:
        system = MolecularSystem.from_arrays(system_arrays)
        structure = Structure.from_arrays(system, structure_arrays)
    except InvalidRequestError as error:
        if recover:
            raise
        raise AssertionError(f"the read built an invalid value: {error}") from error

    report = ReadReport(
        source=SourceInfo(source.path, source.sha256, source.format, source.block),
        selection=AppliedSelection(
            model,
            assembly,
            altloc,
            assumptions,
            selection.coherent_alternates,
            selection.coherent_absences,
            errors=errors,
        ),
        metadata=source.metadata,
        definitions=definitions,
        structure_digest=structure.digest(),
        records=records,
        bulk=MappingProxyType({"standard_junction_endpoint": int(result.leaving.standard.sum())}),
        refs=inputs.refs,
    )
    return structure, report


def _recover_occupancies(tables: SourceTables, model: int) -> SourceTables:
    r"""Discard invalid uncertainties before testing occupancy, without changing the cached source."""
    atoms = tables.atoms
    rows = np.flatnonzero(atoms.model == model)
    su = atoms.occupancy_uncertainty[rows]
    su_state = atoms.occupancy_uncertainty_state[rows]
    invalid_su = (su_state == _CONFLICT) | (known(su_state) & (~np.isfinite(su) | (su < 0)))
    su_state[invalid_su] = _UNKNOWN
    invalid = known(atoms.occupancy_state[rows]) & ~occupancy_in_range(atoms.occupancy[rows], su, su_state)
    dropped = rows[invalid | invalid_su]
    if not len(dropped):
        return tables

    occupancy = atoms.occupancy.copy()
    occupancy_state = atoms.occupancy_state.copy()
    occupancy[rows[invalid]], occupancy_state[rows[invalid]] = 0.0, _UNKNOWN
    uncertainty = atoms.occupancy_uncertainty.copy()
    uncertainty_state = atoms.occupancy_uncertainty_state.copy()
    uncertainty[dropped], uncertainty_state[dropped] = 0.0, _UNKNOWN

    builder = TableBuilder(tables.refs.block)
    for row in rows[invalid]:
        category = "atom_site" if tables.refs.block is not None else ("HETATM" if atoms.group[row] == 2 else "ATOM")
        builder.record("occupancy_discarded", [builder.ref(category, int(atoms.row[row]), "occupancy")])
    for row in rows[invalid_su]:
        builder.record(
            "occupancy_uncertainty_discarded", [builder.ref("atom_site", int(atoms.row[row]), "occupancy_esd")]
        )
    return replace(
        tables,
        atoms=replace(
            atoms,
            occupancy=occupancy,
            occupancy_state=occupancy_state,
            occupancy_uncertainty=uncertainty,
            occupancy_uncertainty_state=uncertainty_state,
        ),
        records=Records.concat([tables.records, builder.records(builder.source_refs())]),
    )


def _recover_structure(
    source: Source | str | os.PathLike[str], model: int | None, error: OFoldXError
) -> tuple[Structure, ReadReport]:
    r"""Read the remaining atom observations and report why the full read failed."""
    projection, format = recover_coordinates(source, model=model)
    structure, report = _read_model(
        projection,
        projection.models[0],
        None,
        "highest_occupancy",
        AssumptionSet.EMPTY,
        None,
        {},
        errors="recover",
        generator=None,
        coordinates_only=True,
    )
    block = source.block if isinstance(source, Source) else projection.block if projection.categories else None
    builder = TableBuilder(block)
    refs = [builder.ref(ref.category, ref.row, ref.item) for ref in error.refs if isinstance(ref, SourceRef)]
    builder.record("coordinate_only_read", refs, error.code)
    source_refs = builder.source_refs()
    info = SourceInfo(projection.path, projection.sha256, format, block)
    return structure, replace(report, source=info, records=builder.records(source_refs), refs=source_refs)


def _undeclared_chains(tables: SourceTables, bindings: SiteBindings, model: int) -> Records:
    r"""Record coordinate instances missing from the declared chain table."""
    atoms = tables.atoms
    builder = TableBuilder(tables.refs.block)
    for i in range(len(tables.asyms.id), len(bindings.instance_asym)):
        if bindings.instance_asym[i] < 0:
            continue
        rows = np.flatnonzero((atoms.model == model) & (atoms.label_asym == bindings.instance_asym[i]))
        refs = builder.refs("atom_site", atoms.row[rows], "label_asym_id")
        code = "model_water_chain" if model_water(tables, rows).all() else "undeclared_chain"
        builder.record(code, refs, bindings.instance_symbol[i], model)
    return builder.records(builder.source_refs())


def _in_block(records: Records, block: str | None) -> Records:
    r"""
    ``records`` with their reference table in ``block``: artifact and caller references name no block of their own
    (``SourceRefs`` holds one block per table).
    """
    refs = records.refs
    if refs.block == block or not len(refs):
        return records
    moved = SourceRefs(refs.category, refs.row, refs.item, refs.categories, refs.items, block)
    return Records(
        records.code,
        records.subject_kind,
        records.subject,
        records.ref_ptr,
        records.ref,
        moved,
        records.payload,
        records.list_ptr,
        records.list_value,
        records.texts,
    )


def _rows(tables: SourceTables, inputs: AttachmentInputs, layout: OccurrenceLayout, graph: GraphArrays, n: int):
    r"""Per graph atom its ``AtomTable`` position (-1 for an atom with no row: materialised from the definition)."""
    atoms = tables.atoms
    order = np.argsort(atoms.row, kind="stable")
    position = np.full(n, -1, dtype=np.int64)
    refs = inputs.refs.row
    placed = (graph.occurrence_atom >= 0) & (inputs.occurrences.atom_ref >= 0)
    rows = refs[inputs.occurrences.atom_ref[placed]]
    position[graph.occurrence_atom[placed]] = order[np.searchsorted(atoms.row[order], rows)]
    extra = refs[layout.extra_ref]
    position[graph.extra_atom] = order[np.searchsorted(atoms.row[order], extra)]
    return position


def _build_structure_arrays(
    source: Source,
    tables: SourceTables,
    inputs: AttachmentInputs,
    layout: OccurrenceLayout,
    graph: GraphArrays,
    bindings: SiteBindings,
    crystal: Symmetry,
    model: int,
    copies: list,
    site_evidence: NDArray[np.uint8],
) -> StructureArrays:
    r"""
    Map graph atoms to observations and attach identifiers, copy information and the crystal frame.

    Source rows supply coordinates and their evidence, occupancy, B factors, formal charges and alternate locations.
    Deposited observations retain their printed precision. Atoms created from definitions have no coordinate evidence,
    occupancy or B factor. Site bindings supply sequence numbers and author identifiers.

    Retain the source digest, model, method, resolution, cell, space group and file operator numbering.
    Propagate the precision of a frame obtained by inverting the deposited coordinate transform.
    """
    a, s = tables.atoms, graph.system.columns
    n = len(s["atom_symbol"])
    row = _rows(tables, inputs, layout, graph, n)
    has = row >= 0
    r = row[has]
    columns: dict[str, NDArray] = {}
    coordinates, evidence, quantum = np.zeros((n, 3)), np.zeros(n, dtype=np.uint8), np.zeros(n)
    stated = np.flatnonzero(has)[known(a.coordinate_state[r])]
    coordinates[stated], evidence[stated] = a.coordinates[row[stated]], site_evidence[row[stated]]
    quantum[stated] = 2 * a.coordinate_quantum[row[stated]].astype(np.float64)  # the printed unit
    copy = np.repeat(np.repeat(copies[0], np.diff(s["instance_component_ptr"])), np.diff(s["component_atom_ptr"]))
    quantum[(evidence != CoordinateEvidence.OBSERVED) | (copy != CopyKind.DEPOSITED)] = 0  # values no source printed
    columns["coordinates"], columns["coordinate_evidence"] = coordinates, evidence
    columns["coordinate_quantum"] = quantum
    unobserved = evidence > CoordinateEvidence.OBSERVED  # no occupancy or B of an unobserved atom
    for name in ("occupancy", "occupancy_uncertainty", "b_factor"):
        values, states = np.zeros(n), np.full(n, _INAPPLICABLE_DEFINED, dtype=np.uint8)
        values[has] = np.where(known(getattr(a, f"{name}_state")[r]), getattr(a, name)[r], 0)
        states[has] = getattr(a, f"{name}_state")[r]
        values[unobserved], states[unobserved] = 0, _INAPPLICABLE_DEFINED
        columns[name], columns[f"{name}_state"] = values, states
    charge, charge_state = np.zeros(n, dtype=np.int8), np.full(n, _UNKNOWN, dtype=np.uint8)
    charge[has], charge_state[has] = np.where(known(a.charge_state[r]), a.charge[r], 0), a.charge_state[r]
    columns["atom_site_charge"], columns["atom_site_charge_state"] = charge, charge_state
    altloc = np.full(n, -1, dtype=np.int32)
    altloc[has] = np.where(known(a.label_alt_state[r]), a.label_alt[r], -1)
    columns["atom_altloc"] = altloc

    ordinal = inputs.occurrences.ordinal
    number_state = bindings.number_state[ordinal]
    columns["component_sequence_number"] = np.where(known(number_state), bindings.number[ordinal], 0)
    columns["component_sequence_number_state"] = number_state
    columns["component_author_text"] = bindings.author_text[ordinal]
    columns["component_author_number"] = bindings.author_number[ordinal]
    columns["component_author_number_state"] = bindings.author_state[ordinal]
    columns["component_insertion"] = bindings.insertion[ordinal]
    columns["instance_author_chain"] = bindings.instance_author_chain
    columns["instance_author_chain_state"] = bindings.instance_author_chain_state
    columns["instance_copy_kind"], columns["instance_copy_operators"], columns["instance_source_asym"] = copies[:3]

    columns["source_sha256"] = np.frombuffer(bytes.fromhex(source.sha256), dtype=np.uint8)[None]
    columns["system_model_number"] = np.array([model])
    columns["system_model_number_state"] = np.array([tables.model_state])
    columns["system_model_number"] *= known(columns["system_model_number_state"])
    stated_cell = cell_state(tables.crystal)  # the cell and the frame are two statements
    cell_known = bool(known(np.asarray(stated_cell, dtype=np.uint8)))
    columns["cell"] = (tables.crystal.cell if cell_known else np.zeros(6))[None]
    columns["cell_state"] = np.array([stated_cell])
    columns["cell_quantum"] = (2 * tables.crystal.cell_quantum if cell_known else np.zeros(6))[None]
    frame = crystal.frame
    frame_state = frame.state if frame is not None else _UNKNOWN
    framed = frame is not None and bool(np.isfinite(frame.fractionalisation).all())  # KNOWN, or INAPPLICABLE on [A | u]
    columns["frame"] = (cast(CrystalFrame, frame).fractionalisation if framed else np.zeros((3, 4)))[None]
    columns["frame_state"] = np.array([frame_state])
    printed = framed and frame_state in (_KNOWN_DECLARED, _INAPPLICABLE_DEFINED)  # the source's transform: its unit
    columns["frame_quantum"] = (2 * cast(CrystalFrame, frame).quantum if printed else np.zeros((3, 4)))[None]
    columns["space_group"] = np.array([crystal.space_group])
    columns["space_group_state"] = np.array([crystal.space_group_state])
    numbering = {"file": OperationNumbering.FILE, "ita": OperationNumbering.ITA}.get(crystal.numbering)
    operations = crystal.operations if numbering == OperationNumbering.FILE else ()
    columns["operation_numbering"] = np.array([numbering or OperationNumbering.NONE])
    columns["operation_ptr"] = np.array([0, len(operations)])
    columns["operation_id"] = np.arange(len(operations))
    columns["operation_rotation"] = np.array([op.rotation for op in operations]).reshape(-1, 3, 3)
    columns["operation_translation"] = np.array([op.translation for op in operations]).reshape(-1, 3)

    experiment = tables.experiment
    methods = np.flatnonzero((experiment.resolution_kind == ResolutionKind.NONE) & (experiment.method >= 0))
    resolutions = np.flatnonzero(
        (experiment.resolution_kind != ResolutionKind.NONE) & (experiment.resolution_state != _UNKNOWN)
    )
    texts = a.symbols.get("text", ())
    method_texts = tuple(dict.fromkeys(texts[k] for k in experiment.method[methods].tolist()))
    columns["system_method_ptr"] = np.array([0, len(method_texts)])
    columns["method"] = np.arange(len(method_texts))
    columns["system_resolution_ptr"] = np.array([0, len(resolutions)])
    resolution_state = experiment.resolution_state[resolutions]
    columns["resolution"] = np.where(known(resolution_state), experiment.resolution[resolutions], 0)
    columns["resolution_kind"] = experiment.resolution_kind[resolutions]
    columns["resolution_state"] = resolution_state
    symbols = {
        "asym": copies[3],
        "chain": a.symbols.get("chain", ()),
        "author_number": a.symbols.get("number", ()),
        "insertion": a.symbols.get("ins", ()),
        "altloc": a.symbols.get("alt", ()),
        "operator": copies[4],
        "method": method_texts,
        "space_group": tables.crystal.symbols.get("space_group", ()),
        "operation": crystal.operation_ids if numbering == OperationNumbering.FILE else (),
    }
    return StructureArrays(symbols, columns)


def _private(source: Source, name: str) -> list[dict]:
    return private_rows(source.categories, name, source.block)


def _invalid(name: str, row: int, source: Source) -> NoReturn:
    fail("private_row_invalid", SourceRef(name, row, None, source.block))


def _restore_coordinate_evidence(source: Source, source_row: NDArray[np.int64], evidence: NDArray[np.uint8]) -> None:
    r"""``_ofoldx_coordinate_evidence``: the evidence of each named atom whose coordinates are stated."""
    rows = _private(source, "ofoldx_coordinate_evidence")
    if not rows:
        return
    ids = source.categories["atom_site"].text("id")[0].tolist()
    atom_of = {ids[row].decode(): atom for atom, row in enumerate(source_row.tolist()) if row >= 0}
    for k, entry in enumerate(rows):
        atom = atom_of.get(str(entry["atom_site_id"]), -1)
        if atom < 0 or evidence[atom] != CoordinateEvidence.OBSERVED or not (entry["evidence"] or 0) > 0:
            _invalid("ofoldx_coordinate_evidence", k, source)
        evidence[atom] = entry["evidence"]


def _library(source: Source, library: ArtifactProvenance) -> Records:
    r"""
    ``_ofoldx_library``: the CCD artifact the file was written against. One of other content
    than ``library`` is a finding naming both; what the file leaves to the library is derived from ``library``.
    """
    rows = _private(source, "ofoldx_library")
    for k, entry in enumerate(rows):
        if k or None in entry.values():
            _invalid("ofoldx_library", k, source)
    if not rows or rows[0]["sha256"] == library.sha256:
        return Records.empty()
    written = rows[0]
    payload = (written["content_version"], written["sha256"], library.content_version, library.sha256)
    refs = SourceRefs(
        np.zeros(1, np.int16),
        np.zeros(1, np.int64),
        np.full(1, -1, np.int16),
        ("ofoldx_library",),
        (),
        source.block,
    )
    return Records.from_rows([("written_library_differs", SubjectKind.NONE, -1, [0], payload)], refs)


def _read_instance_copies(source: Source, instances: tuple[str, ...]) -> tuple:
    r"""
    Read the origin of each instance and identify instances with incomplete connections.

    By default each mmCIF instance is the deposited copy of its asym. PDB supplies no label asym.
    ``_ofoldx_instance`` rows restore copy operators and flag incomplete connections. Each such row must state
    ``connections``. Without a row, the reader derives completeness from the file's declarations.
    """
    mmcif = source.format == "mmcif"
    kind = np.full(len(instances), CopyKind.DEPOSITED, dtype=np.uint8)
    operators = np.full(len(instances), -1, dtype=np.int32)
    asym = np.arange(len(instances), dtype=np.int32) if mmcif else np.full(len(instances), -1, dtype=np.int32)
    asyms = {symbol: k for k, symbol in enumerate(instances)} if mmcif else {}  # symbol -> index
    expressions: dict[str, int] = {}
    kinds = {k.name.lower(): k for k in CopyKind}
    index, restored = {symbol: k for k, symbol in enumerate(instances)}, set()
    open_, log = np.zeros(len(instances), dtype=bool), []
    rows = _private(source, "ofoldx_instance")
    for k, entry in enumerate(rows):
        i, copy = index.get(entry["asym_id"]), kinds.get(entry["copy_kind"])
        if i is None or copy is None or i in restored or entry["connections"] not in (1, 2):
            _invalid("ofoldx_instance", k, source)
        restored.add(i)
        if entry["connections"] == 2:  # open
            open_[i] = True
            log.append(("connections_open_restored", SubjectKind.INSTANCE, i, [k], ()))
        kind[i] = copy
        if entry["operators"] is not None:
            symbol = CopyId(copy, tuple(entry["operators"].split(",")), None).operator_symbol
            operators[i] = expressions.setdefault(symbol, len(expressions))
        source_asym = entry["source_asym"]
        asym[i] = -1 if source_asym is None else asyms.setdefault(source_asym, len(asyms))
    n = len(rows)
    refs = SourceRefs(
        np.zeros(n, np.int16),
        np.arange(n),
        np.full(n, -1, np.int16),
        ("ofoldx_instance",),
        (),
        source.block,
    )
    return kind, operators, asym, tuple(asyms), tuple(expressions), open_, Records.from_rows(log, refs)


def _restore_stereochemistry(source: Source, system: SystemArrays) -> None:
    r"""Restore local stereochemistry and stereo groups from private mmCIF categories."""
    parities, bonds = _private(source, "ofoldx_atom_parity"), _private(source, "ofoldx_bond_stereo")
    groups = _private(source, "ofoldx_stereogroup")
    if not parities and not bonds and not groups:
        return
    c = system.columns
    instance = pointer_to_index(c["instance_component_ptr"])
    component = pointer_to_index(c["component_atom_ptr"])
    ordinal = np.arange(len(instance)) - c["instance_component_ptr"][instance]
    names, instances = system.symbols["atom"], system.symbols["instance"]
    sites = {
        (instances[c["instance_symbol"][instance[k]]], int(ordinal[k]), names[symbol]): atom
        for atom, (k, symbol) in enumerate(zip(component.tolist(), c["atom_symbol"].tolist()))
    }

    def atom(entry: dict, prefix: str, name: str, row: int) -> int:
        site = (entry[f"{prefix}asym_id"], entry[f"{prefix}component"], entry[f"{prefix}atom_id"])
        if site == (None, None, None) and prefix:  # the implicit slot
            return -1
        if site not in sites:
            _invalid(name, row, source)
        return sites[site]

    covalent = known(c["bond_kind_state"]) & (c["bond_kind"] == BondKind.COVALENT)
    first, second = c["edge_index"]
    centre_atoms = [atom(entry, "", "ofoldx_atom_parity", k) for k, entry in enumerate(parities)]
    adjacent: dict[int, set[int]] = {a: set() for a in centre_atoms}
    edge = {}
    for e in np.flatnonzero(covalent).tolist():
        a, b = int(first[e]), int(second[e])
        if bonds:
            edge[a, b] = e
        if a in adjacent:
            adjacent[a].add(b)
        if b in adjacent:
            adjacent[b].add(a)

    # A SMILES tag can state a configuration without an R/S or E/Z label in chem_comp*. Keep the
    # declaration on its occurrence, checking agreement with any configuration already resolved there.
    centres = {a: k for k, a in enumerate(c["stereocentre_atom"].tolist())}
    restored: dict[int, tuple[int, list[int], int]] = {}
    for k, (entry, centre_atom) in enumerate(zip(parities, centre_atoms)):
        at = centres.get(centre_atom)
        row_state = entry["state"]
        if (
            centre_atom in restored
            or row_state not in ALLOWED_STATES
            or basis(row_state) in (Basis.REFERENCE, Basis.ASSUMED)
        ):
            _invalid("ofoldx_atom_parity", k, source)
        neighbors = [atom(entry, f"neighbor_{j}_", "ofoldx_atom_parity", k) for j in (1, 2, 3, 4)]
        parity = 0 if entry["parity"] is None else entry["parity"]
        bonded = adjacent[centre_atom]
        if known(row_state):
            # A folded hydrogen can be materialised again from the full definition.
            missing = bonded.difference(neighbors)
            if neighbors.count(-1) == 1 and len(missing) == 1:
                hydrogen = missing.pop()
                if c["atomic_number"][hydrogen] == 1:
                    neighbors[neighbors.index(-1)] = hydrogen
            if parity not in (1, 2) or len(set(neighbors)) != 4 or set(neighbors) - {-1} != bonded:
                _invalid("ofoldx_atom_parity", k, source)
            if at is not None and known(c["stereocentre_state"][at]):
                prior = c["stereocentre_neighbors"][at].tolist()
                if set(prior) != set(neighbors):
                    _invalid("ofoldx_atom_parity", k, source)
                odd = permutation_parity(np.array([prior.index(nb) for nb in neighbors]))
                if (3 - parity if odd else parity) != c["stereocentre_parity"][at]:
                    _invalid("ofoldx_atom_parity", k, source)
        elif (
            parity != 0
            or neighbors != [-1] * 4
            or (at is None and (row_state != _UNKNOWN_DERIVED or len(bonded) not in (3, 4)))
        ):
            _invalid("ofoldx_atom_parity", k, source)
        restored[centre_atom] = (parity, neighbors, row_state)
    _restore_stereo(
        c, centres, restored, "stereocentre_atom", "stereocentre_parity", "stereocentre_neighbors", "stereocentre_state"
    )

    members = [centres.get(atom(entry, "", "ofoldx_stereogroup", k), -1) for k, entry in enumerate(groups)]
    _restore_groups(source, c, groups, members)

    stereo = {e: k for k, e in enumerate(c["stereobond_edge"].tolist())}
    restored = {}
    for k, entry in enumerate(bonds):
        ends = [atom(entry, f"end_{j}_", "ofoldx_bond_stereo", k) for j in (1, 2)]
        references = [atom(entry, f"reference_{j}_", "ofoldx_bond_stereo", k) for j in (1, 2)]
        if ends[0] > ends[1]:
            ends.reverse()
            references.reverse()
        bond = edge.get((ends[0], ends[1]))
        row_state = entry["state"]
        if (
            bond is None
            or bond in restored
            or c["bond_order"][bond] != 2
            or row_state not in ALLOWED_STATES
            or basis(row_state) in (Basis.REFERENCE, Basis.ASSUMED)
        ):
            _invalid("ofoldx_bond_stereo", k, source)
        at = stereo.get(bond)
        value = 0 if entry["value"] is None else entry["value"]
        if known(row_state):
            if (
                value not in (1, 2)
                or len(set(ends + references)) != 4
                or any((min(end, ref), max(end, ref)) not in edge for end, ref in zip(ends, references))
            ):
                _invalid("ofoldx_bond_stereo", k, source)
            if at is not None and known(c["stereobond_state"][at]):
                flips = np.count_nonzero(c["stereobond_reference"][at] != references)
                if (3 - value if flips == 1 else value) != c["stereobond_value"][at]:
                    _invalid("ofoldx_bond_stereo", k, source)
        elif value != 0 or references != [-1, -1] or (at is None and row_state != _UNKNOWN_DERIVED):
            _invalid("ofoldx_bond_stereo", k, source)
        restored[bond] = (value, references, row_state)
    _restore_stereo(
        c, stereo, restored, "stereobond_edge", "stereobond_value", "stereobond_reference", "stereobond_state"
    )


def _restore_stereo(columns, index, rows, *names) -> None:
    r"""Append new sites after existing rows, preserving the indices used by stereo groups."""
    if not rows:
        return
    positions = [index.setdefault(key, len(index)) for key in rows]
    for name, values in zip(names, (list(rows), *zip(*rows.values()))):
        old = columns[name]
        updated = np.empty((len(index), *old.shape[1:]), dtype=old.dtype)
        updated[: len(old)] = old
        updated[positions] = values
        columns[name] = updated


def _restore_groups(source: Source, columns, rows: list[dict], members: list[int]) -> None:
    r"""Bind group members to restored centres. A caller group on the same centres must agree after any clears."""
    if not rows and not len(columns["stereogroup_kind"]):
        return
    determined = known(columns["stereocentre_state"])
    stated: dict[int, tuple[int, list[int]]] = {}
    row_of: dict[int, int] = {}
    for k, (entry, member) in enumerate(zip(rows, members)):
        group, kind = entry["group_id"], entry["kind"]
        if group is None or group < 1 or kind is None or member < 0 or not determined[member] or member in row_of:
            _invalid("ofoldx_stereogroup", k, source)
        expected, group_members = stated.setdefault(group, (kind, []))
        if kind != expected:
            _invalid("ofoldx_stereogroup", k, source)
        group_members.append(member)
        row_of[member] = k

    groups = list(stated.values())
    ptr, prior = columns["stereogroup_ptr"], columns["stereogroup_member"]
    for g, kind in enumerate(columns["stereogroup_kind"].tolist()):
        old = prior[ptr[g] : ptr[g + 1]]
        kept = old[determined[old]].tolist()
        if not kept:
            continue
        overlap = next((row_of[m] for m in kept if m in row_of), None)
        if overlap is None:
            groups.append((kind, kept))
        else:
            expected, group_members = stated[rows[overlap]["group_id"]]
            if kind != expected or set(kept) != set(group_members):
                _invalid("ofoldx_stereogroup", overlap, source)
    columns["stereogroup_kind"] = np.array([kind for kind, _ in groups], dtype=np.uint8)
    columns["stereogroup_ptr"] = np.cumsum([0, *(len(group) for _, group in groups)])
    columns["stereogroup_member"] = np.array([m for _, group in groups for m in group], dtype=np.int32)


def _assumption_records(inputs: AttachmentInputs, graph: GraphArrays) -> list[tuple]:
    r"""Report the assumptions still in effect after declaration merging and local chemistry."""
    codes = {
        AssumptionRule.PDB_JUNCTION_FROM_GEOMETRY: "pdb_junction_assumed",
        AssumptionRule.UNSTATED_JUNCTION_STANDARD: "standard_junction_assumed",
        AssumptionRule.LINK_METAL_COORDINATION: "link_coordination_assumed",
        AssumptionRule.UNSTATED_COVALENT_ORDER_SINGLE: "covalent_order_assumed",
    }
    decl, ends, occ = inputs.declarations, inputs.endpoints, inputs.occurrences
    records: dict[tuple[str, SubjectKind, int], list[int]] = {}
    for assumption in inputs.assumptions:
        row = assumption.declaration
        target = int(graph.edge_of_declaration[row])
        if target == -1:
            continue
        kind, subject, prefix = (
            (SubjectKind.EXTERNAL, -2 - target, "external") if target < 0 else (SubjectKind.EDGE, target, "bond")
        )
        field = "kind" if assumption.item == "kind" else "order"
        if basis(graph.system.columns[f"{prefix}_{field}_state"][subject]) != Basis.ASSUMED:
            continue
        refs = records.setdefault((codes[assumption.rule], kind, subject), [])
        if assumption.item == "existence":
            for e in (decl.first[row], decl.second[row]):
                if ends.atom[e] >= 0:
                    ref = occ.atom_ref[occ.atom_ptr[ends.occurrence[e]] + ends.atom[e]]
                    if ref >= 0:
                        refs.append(int(ref))
        else:
            refs.extend(decl.ref[decl.ref_ptr[row] : decl.ref_ptr[row + 1]].tolist())
    return [(*key, refs, ()) for key, refs in records.items()]


def _leaving_flags(tables, inputs, result: AttachmentResult, graph: GraphArrays, declarations) -> list[tuple]:
    r"""
    ``leaving_flag_inconsistent``: a ``struct_conn`` row whose advisory ``pdbx_leaving_atom_flag``
    (none / one / both) disagrees with the number of its endpoints at which atoms leave, where both are determined.
    """
    c, decl, leaving = tables.connections, inputs.declarations, result.leaving
    stated = {int(e): k for k, e in enumerate(leaving.endpoint.tolist())}
    log = []
    for k in np.flatnonzero(c.leaving_flag > 0).tolist():
        declaration = int(declarations[k])
        if declaration < 0:
            continue
        rows = [stated.get(int(e)) for e in (decl.first[declaration], decl.second[declaration])]
        if any(r is None or leaving.state[r] not in _DETERMINED for r in rows):
            continue
        determined_rows = cast(list[int], rows)  # The preceding check rejected absent or undetermined endpoints.
        sides = sum(int(leaving.atoms_ptr[r + 1] > leaving.atoms_ptr[r]) for r in determined_rows)
        if sides != int(c.leaving_flag[k]) - 1:
            target = int(graph.edge_of_declaration[declaration])
            kind, subject = (SubjectKind.EXTERNAL, -2 - target) if target <= -2 else (SubjectKind.EDGE, target)
            log.append(("leaving_flag_inconsistent", kind, subject, [int(c.ref[k])], ()))
    return log


def _expand_assembly(tables, crystal, system: SystemArrays, observed: StructureArrays, assembly, records):
    r"""
    Expand the requested assembly and remap report subjects to the resulting copies.

    Map each deposited subject to its identity copy, or to -1 if the assembly omits that copy.
    """
    a = tables.atoms
    if tables.refs.block is not None:  # mmCIF: an instance is its asym
        keys = [(symbol, k) for k, symbol in enumerate(system.symbols["instance"])]
    else:  # PDB: the instances of an author chain; a blank chain's id is blank (a REMARK 350 list naming no chain)
        chains, columns = a.symbols.get("chain", ()), observed.columns
        author = stated_identity(columns["instance_author_chain"], columns["instance_author_chain_state"])
        keys = [(chains[code] if code >= 0 else "", k) for k, code in enumerate(author.tolist()) if code != NO_CODE]
    instances: dict[str, list[int]] = {}
    for key, k in keys:
        instances.setdefault(key, []).append(k)
    copies, operator_records = assembly_copies(
        crystal,
        tables.operators,
        tables.assemblies,
        a.symbols,
        tables.refs,
        assembly,
        {k: np.array(v) for k, v in instances.items()},
    )
    # A single identity operator selects instances already in the deposited frame. Project
    # them together so bonds between them never have to be cut and rejoined.
    if copies and np.array_equal(copies[0].matrix, np.eye(4)):
        operators = copies[0].copy_id.operators
        if all(copy.copy_id.operators == operators for copy in copies):
            selected = np.concatenate([copy.instances for copy in copies])
            copies = (Copy(selected, CopyId(CopyKind.ASSEMBLY, operators, None), copies[0].matrix),)
    out_system, out_structure, replica = replicate_arrays(system, observed, copies, keep_source=False)

    identity = np.array([same_placement(copy.matrix, np.eye(4)) for copy in copies] + [False])
    native, out = system.columns, out_system.columns
    atom_map = np.full(len(native["atom_symbol"]), -1, dtype=np.int64)
    kept = identity[replica.atom_copy]
    atom_map[replica.atom_source[kept]] = np.flatnonzero(kept)
    instance_map = np.full(len(native["instance_symbol"]), -1, dtype=np.int64)
    kept = identity[replica.instance_copy]
    instance_map[replica.instance_source[kept]] = np.flatnonzero(kept)
    component_map = np.full(len(native["component_symbol"]), -1, dtype=np.int64)
    native_ptr, out_ptr = native["instance_component_ptr"], out["instance_component_ptr"]
    for source, target in zip(np.flatnonzero(instance_map >= 0).tolist(), instance_map[instance_map >= 0].tolist()):
        count = native_ptr[source + 1] - native_ptr[source]
        component_map[native_ptr[source] : native_ptr[source + 1]] = out_ptr[target] + np.arange(count)
    first, second = native["edge_index"].astype(np.int64)
    width = max(len(out["atom_symbol"]), 1)
    keys_out = out["edge_index"][0].astype(np.int64) * width + out["edge_index"][1]
    lo, hi = np.minimum(atom_map[first], atom_map[second]), np.maximum(atom_map[first], atom_map[second])
    found = np.clip(np.searchsorted(keys_out, lo * width + hi), 0, max(len(keys_out) - 1, 0))
    hit = (lo >= 0) & (keys_out[found] == lo * width + hi) if len(keys_out) else np.zeros(len(lo), bool)
    edge_map = np.where(hit, found, -1)
    external_map = _external_map(native, out, out_system.symbols, system.symbols, atom_map)

    maps = {
        SubjectKind.ATOM: atom_map,
        SubjectKind.COMPONENT: component_map,
        SubjectKind.INSTANCE: instance_map,
        SubjectKind.EDGE: edge_map,
        SubjectKind.EXTERNAL: external_map,
    }
    for kind, old_to_new in maps.items():
        records = records.remap(kind, old_to_new)
    return out_system, out_structure, Records.concat([records, operator_records])


def _external_map(native, out, out_symbols, native_symbols, atom_map) -> NDArray[np.int64]:
    r"""
    Native external row → the external row of the identity copy that restates it exactly (atom, partner and
    transform), -1 where none or several do (a join made it an edge, or the copy does not exist).
    """

    def keys(columns, symbols, atoms):
        rotation, translation = columns["transform_rotation"], columns["transform_translation"]
        transform = columns["external_transform"]
        return [
            (
                int(atom),
                symbols["instance"][instance],
                int(component),
                symbols["atom"][name],
                rotation[t].tobytes(),
                translation[t].tobytes(),
            )
            for atom, instance, component, name, t in zip(
                atoms,
                columns["external_partner_instance"].tolist(),
                columns["external_partner_component"].tolist(),
                columns["external_partner_atom"].tolist(),
                transform.tolist(),
            )
        ]

    found: dict[tuple, list[int]] = {}
    for k, key in enumerate(keys(out, out_symbols, out["external_atom"].tolist())):
        found.setdefault(key, []).append(k)
    mapped = atom_map[native["external_atom"].astype(np.int64)].tolist()
    return np.array(
        [
            found[key][0] if len(found.get(key, ())) == 1 and key[0] >= 0 else -1
            for key in keys(native, native_symbols, mapped)
        ],
        dtype=np.int64,
    )
