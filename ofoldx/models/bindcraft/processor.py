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

r"""Input preparation for BindCraft."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import PolymerSequence, Recipe, build_system
from ...chemistry.definitions import ComponentLibrary, get_component
from ...data.assembly import union
from ...data.molecular import ComponentRef, MolecularSystem, MonomerType, ReferenceSource
from ...data.projection import ProjectionMap, project_atoms
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.tokenization import STANDARD_AMINO_ACID_TOKEN_IDS, TOKENS
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...provenance import Records, known
from ..base import Processor
from ..conditions import ExistingSpan, GeneratedSegment, Hotspot, PlacementSpec, validate_placement
from ..layout import LayoutTable, model_tokens, slot_map, token_layout
from ..preparation import (
    ConformerSource,
    GatingPolicy,
    PreparationContext,
    PreparationRecord,
    PreparedInput,
    RegenerationScope,
    SlotMap,
    component_records,
    gate,
    missing_reference,
    reference_conformer_features,
)
from ..processing import project_model_coordinates, project_model_features
from .config import BindCraftProcessorConfig
from .model import BindCraftInput, BindCraftModel

if TYPE_CHECKING:
    from ..base import Model

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA

BINDCRAFT_LAYOUT = LayoutTable(
    family="bindcraft",
    monomer_types={_PROTEIN: 0, _DNA: 1, _RNA: 2},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="none",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA", _DNA: "C1'", _RNA: "C1'"},
    frame_atoms={},
    representative={},
    representative_default={},
)
#: BindCraft conditions on each modelled atom's element and reference conformer.
BINDCRAFT_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_unresolved_protonation=True,
)
#: The generated chain's components: the unknown residue, canonical class ``X``.
GENERATED_COMPONENT = "UNK"
#: The atoms a generated residue is modelled by; the rest of its definition has no slot and no coordinate.
GENERATED_ATOMS = ("N", "CA", "C", "O")
#: The residue whose conformer a generated residue's backbone is referenced by.
GENERATED_TEMPLATE = "GLY"
_BINDER_LABEL = "binder"
_BINDER_INSTANCE = "bindcraft_binder"
_BACKBONE_INDICES = {name: index for index, name in enumerate(GENERATED_ATOMS)}
_STANDARD_AMINO_ACID_IDS = np.asarray(STANDARD_AMINO_ACID_TOKEN_IDS, dtype=np.int64)


class BindCraftProcessor(Processor):
    r"""
    Prepare target and generated-binder structures for BindCraft.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``. Copies a supplied
        configuration before applying an explicit seed.
    """

    config_class = BindCraftProcessorConfig
    config: BindCraftProcessorConfig

    def __init__(
        self,
        config: BindCraftProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        seed: int | None = None,
    ) -> None:
        if config is None:
            config = self.config_class()
        elif seed is not None:
            config = config.copy()
        if seed is not None:
            config.seed = seed
        self.config = config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: BindCraftModel,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor matching the model's input feature layout.

        Args:
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        return cls(cls.config_class(), device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast(BindCraftModel, model).config
        if config.token_vocabulary_size != len(TOKENS):
            fail(
                "value_invalid",
                RequestRef("token_vocabulary_size", str(config.token_vocabulary_size)),
                expected=len(TOKENS),
            )
        if config.num_backbone_atoms != len(GENERATED_ATOMS):
            fail(
                "value_invalid",
                RequestRef("num_backbone_atoms", str(config.num_backbone_atoms)),
                expected=len(GENERATED_ATOMS),
            )

    def prepare_input(
        self,
        structure: Structure | None = None,
        *,
        placement: PlacementSpec,
        conditions: Sequence[Hotspot] = (),
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[BindCraftInput]:
        r"""
        Prepare model features from one target and binder placement.

        The regeneration scope covers generated components in the target's frame. Generated
        backbone atoms use placed glycine reference geometry and the generator supplies no side
        chain atoms. Observed target atoms are used where present. Missing backbone atoms of a
        target residue with at least one observed backbone atom are completed from the reference
        conformer after rigid alignment; when the target has no observed coordinates at all,
        target backbone slots use their reference conformer coordinates. Other missing target
        backbone atoms remain masked.

        Args:
            structure: The target the placement's spans are taken from; ``None`` generates without a target.
            placement: Target spans followed by one fixed-length generated protein chain.
            conditions: Target components labelled as interaction hotspots.
            library: The definitions the generated residues and their backbone template are read from (default the
                configured artifact).
        """
        length, targets = to_binder(placement)
        problem = _problem(structure, targets, length, library)
        target = problem.structure
        system = target.system
        layout = token_layout(system, BINDCRAFT_LAYOUT, atom_mask=_modelled_atoms(system, problem.generated))
        slots = slot_map(system, layout, BINDCRAFT_LAYOUT)
        accepted = gate(target, slots, BINDCRAFT_GATING)
        generated = np.isin(layout.token_component, problem.generated)
        template_rows = generated[slots.token]
        reference_slots = SlotMap(np.where(template_rows, -1, slots.atom), slots.token, slots.layout, slots.unaddressed)
        references, charges, sources, reference_records = reference_conformer_features(
            target, reference_slots, embed=missing_reference(system), seed=self.seed
        )
        sources[template_rows] = ConformerSource.REFERENCE
        tokens, losses = model_tokens(system, layout)
        hotspots = _hotspots(structure, problem, conditions)
        hotspot_token = np.isin(layout.token_component, hotspots)
        features = _bindcraft_features(
            target,
            slots,
            tokens,
            generated,
            hotspot_token,
            problem,
            references,
            library=library,
            device=self.device,
            dtype=self.dtype,
        )
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        bound = slots.atom >= 0
        conformers[pointer_to_index(system.component_atom_ptr)[slots.atom[bound]]] = sources[bound]
        records = Records.concat(
            (
                component_records("encoding_loss", losses.component),
                accepted,
                reference_records,
                component_records("design_reference_substituted", problem.generated),
            )
        )
        return PreparedInput(
            features,
            PreparationContext(
                target,
                slots,
                RegenerationScope.components(system, problem.generated),
                PreparationRecord(records, conformers),
                spec=self.preparation_spec,
            ),
        )

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed


def from_binder(num_binder_residues: int, target: Sequence[TargetChain] = ()) -> PlacementSpec:
    r"""
    The placement of one fixed-length generated protein binder after the named target spans.

    Raises:
        InvalidRequestError: ``value_invalid`` for a non-positive length, a chain without an interval, a repeated
            chain or an interval that is not a half-open ``[start, stop)``.
    """
    if num_binder_residues <= 0:
        fail("value_invalid", RequestRef("num_binder_residues", str(num_binder_residues)))
    placement: PlacementSpec = {}
    for instance_id, crops in target:
        intervals = tuple(crops)
        if not intervals or instance_id in placement:
            fail("value_invalid", RequestRef("target", instance_id))
        group: dict[str, GeneratedSegment | ExistingSpan] = {}
        for start, stop in intervals:
            if not 0 <= start < stop:
                fail("value_invalid", RequestRef(f"target[{instance_id}]", f"({start}, {stop})"), half_open=True)
            placement_id = instance_id if len(intervals) == 1 else f"{instance_id}#{start}_{stop}"
            if placement_id in group:
                fail("value_invalid", RequestRef(f"target[{instance_id}]", f"({start}, {stop})"), repeated=True)
            group[placement_id] = ExistingSpan(instance_id, start, stop)
        placement[instance_id] = group
    label = _BINDER_LABEL
    taken = set(placement) | {placement_id for group in placement.values() for placement_id in group}
    while label in taken:
        label += "_"
    placement[label] = {label: GeneratedSegment("protein", num_binder_residues, num_binder_residues)}
    return placement


def to_binder(placement: PlacementSpec) -> tuple[int, list[TargetChain]]:
    r"""
    The binder length and target chains declared by a placement.

    Its trailing group is one generated protein segment of one fixed positive length; every
    other group holds the spans of one source instance.

    Raises:
        InvalidRequestError: ``value_invalid`` for any other shape.
    """
    validate_placement(placement)
    groups = list(placement.items())
    if not groups:
        fail("value_invalid", RequestRef("placement", "{}"))
    label, values = groups[-1][0], tuple(groups[-1][1].values())
    binder = values[0] if len(values) == 1 else None
    if not isinstance(binder, GeneratedSegment) or binder.polymer_type != "protein":
        fail("value_invalid", RequestRef("placement", label), invariant="one_generated_protein_binder")
    if binder.min_length != binder.max_length or binder.max_length <= 0:
        fail("value_invalid", RequestRef("placement", label), invariant="one_fixed_positive_length")
    targets: list[TargetChain] = []
    for group, placements in groups[:-1]:
        spans = tuple(placements.values())
        instances = {span.instance_id for span in spans if isinstance(span, ExistingSpan)}
        if len(instances) != 1 or len(spans) != len([span for span in spans if isinstance(span, ExistingSpan)]):
            fail("value_invalid", RequestRef("placement", group), invariant="spans_of_one_source_instance")
        crops = [(span.start, span.stop) for span in spans if isinstance(span, ExistingSpan)]
        if any(start >= stop for start, stop in crops):
            fail("value_invalid", RequestRef("placement", group), invariant="half_open_spans")
        targets.append((instances.pop(), crops))
    return binder.max_length, targets


def assemble(values: Sequence[Structure]) -> tuple[Structure, tuple[ProjectionMap, ...]]:
    r"""
    One value holding every instance of ``values``, and per value its rows in it.

    The parts are joined as systems (``data.union``) and their coordinates are restated on
    the joined value with the evidence each atom carries.
    """
    system, maps = union([value.system for value in values])
    joined = Structure.unobserved(system)
    for value, projection in zip(values, maps, strict=True):
        placed = np.flatnonzero(value.coordinate_mask)
        evidence = value.coordinate_evidence[placed]
        for code in np.unique(evidence).tolist():
            rows = placed[evidence == code]
            atoms = projection.atom[rows]
            scope = np.zeros(len(joined.coordinates), dtype=bool)
            scope[atoms] = True
            joined, _ = replace_coordinates(
                joined, atoms, value.coordinates[rows], scope=scope, evidence=CoordinateEvidence(int(code))
            )
    return joined, maps


def _unique_symbol(stem: str, taken: frozenset[str]) -> str:
    symbol = stem
    while symbol in taken:
        symbol += "_"
    return symbol


def _target_atoms(system: MolecularSystem, targets: Sequence[TargetChain]) -> NDArray[np.bool_]:
    r"""
    The atoms of the components the target spans name.

    Raises:
        InvalidRequestError: ``request_invalid_positions`` for a span outside its instance, or
            when no span holds an atom.
    """
    keep = np.zeros(len(system.atom_symbol), dtype=bool)
    pointer = system.instance_component_ptr
    for instance_id, crops in targets:
        instance = int(system.instance_index([instance_id])[0])
        if instance < 0:
            fail("request_invalid_positions", RequestRef("placement", instance_id))
        start, stop = int(pointer[instance]), int(pointer[instance + 1])
        for first, last in crops:
            if start + last > stop:
                fail("request_invalid_positions", RequestRef("placement", f"{instance_id}[{first}, {last})"))
            atoms = system.component_atom_ptr[[start + first, start + last]]
            keep[atoms[0] : atoms[1]] = True
    if not keep.any():
        instance_id, ((first, last), *_) = targets[0]
        fail("request_invalid_positions", RequestRef("placement", f"{instance_id}[{first}, {last})"), reason="no_atoms")
    return keep


def _problem(
    structure: Structure | None,
    targets: Sequence[TargetChain],
    length: int,
    library: ComponentLibrary | None,
) -> _Problem:
    r"""
    The generation problem: the target spans projected out of ``structure`` and one generated
    chain of ``length`` unknown residues, assembled into one value.
    """
    parts: list[Structure] = []
    cropped: ProjectionMap | None = None
    taken: frozenset[str] = frozenset()
    if targets:
        if structure is None:
            fail("request_invalid_positions", RequestRef("placement", targets[0][0]), reason="no_structure")
        target, cropped = project_atoms(structure, _target_atoms(structure.system, targets))
        parts.append(target)
        symbols = structure.system.symbols()
        taken = frozenset(symbols["instance"]) | frozenset(symbols["entity"])
    symbol = _unique_symbol(_BINDER_INSTANCE, taken)
    binder, _, _ = build_system(
        Recipe({symbol: PolymerSequence("polypeptide(L)", (GENERATED_COMPONENT,) * length)}, {symbol: symbol}), library
    )
    parts.append(Structure.unobserved(binder))
    value, maps = assemble(parts)
    source_component = (
        np.zeros(0, dtype=np.int64)
        if structure is None
        else np.full(len(structure.system.component_symbol), -1, dtype=np.int64)
    )
    if cropped is not None:
        row = cropped.component
        held = np.append(np.diff(parts[0].system.component_atom_ptr) > 0, False)
        kept = held[row]
        source_component[kept] = maps[0].component[row[kept]]
    return _Problem(value, maps[-1].component, source_component)


def _modelled_atoms(system: MolecularSystem, generated: NDArray[np.int64]) -> NDArray[np.bool_]:
    r"""Every atom but those of a generated residue outside ``GENERATED_ATOMS``."""
    component = pointer_to_index(system.component_atom_ptr)
    names = system.reference_atom_names()
    return ~(np.isin(component, generated) & ~np.isin(names, GENERATED_ATOMS))


def _generated_backbone(
    system: MolecularSystem,
    atoms: NDArray[np.int64],
    library: ComponentLibrary | None,
) -> tuple[NDArray[np.float64], NDArray[np.int8]]:
    r"""Return the glycine backbone coordinates and charges in generated slot order."""
    definition = get_component(GENERATED_TEMPLATE, library=library)
    if definition.reference_source not in (ReferenceSource.IDEAL, ReferenceSource.MODEL):
        fail("prepare_reference_missing", RequestRef("component_id", GENERATED_TEMPLATE))
    names = system.reference_atom_names()[atoms]
    rows = [definition.atom_names.index(name) for name in names]
    if not known(definition.charge_state[rows]).all():
        fail("prepare_unknown_feature", RequestRef("component_id", GENERATED_TEMPLATE), column="reference_charge")
    return definition.reference[rows].astype(np.float64), definition.charge[rows]


def _hotspots(structure: Structure | None, problem: _Problem, conditions: Sequence[Hotspot]) -> NDArray[np.int64]:
    r"""
    The problem's components the conditions label as hotspots; a condition names a component
    of ``structure``.

    Raises:
        InvalidRequestError: ``request_invalid_positions`` for an endpoint that is not a
            component reference of the input structure, or for a cropped component.
    """
    references = [residue for condition in conditions for residue in condition.residues]
    if not references:
        return np.zeros(0, dtype=np.int64)
    if structure is None or any(not isinstance(residue, ComponentRef) for residue in references):
        fail("request_invalid_positions", RequestRef("conditions", str(references[0])))
    source = structure.system.component_index(references)  # type: ignore[arg-type]
    if (source < 0).any():
        fail("request_invalid_positions", RequestRef("conditions", str(references[int(np.argmin(source))])))
    found = problem.source_component[source]
    if (found < 0).any():
        reference = str(references[int(np.argmin(found))])
        fail("request_invalid_positions", RequestRef("conditions", reference), cropped=True)
    return found


def _rigid_transform(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    r"""The proper rigid transform mapping one set of reference points onto observed points."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if len(source) != len(target) or len(source) == 0:
        return None
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    if len(source) == 1:
        return np.eye(3, dtype=np.float64), target_center - source_center
    source_centered = source - source_center
    target_centered = target - target_center
    if len(source) == 2:
        source_vector = source_centered[1] - source_centered[0]
        target_vector = target_centered[1] - target_centered[0]
        source_norm = float(np.linalg.norm(source_vector))
        target_norm = float(np.linalg.norm(target_vector))
        if source_norm < 1e-8 or target_norm < 1e-8:
            return np.eye(3, dtype=np.float64), target_center - source_center
        rotation = _rotation_between(source_vector / source_norm, target_vector / target_norm)
    else:
        covariance = source_centered.T @ target_centered
        u, _, vt = np.linalg.svd(covariance)
        determinant = float(np.linalg.det(vt.T @ u.T))
        correction = np.diag([1.0, 1.0, -1.0 if determinant < 0.0 else 1.0])
        rotation = vt.T @ correction @ u.T
    translation = target_center - source_center @ rotation.T
    return rotation, translation


def _bindcraft_features(
    structure: Structure,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    generated_token: NDArray[np.bool_],
    hotspot_token: NDArray[np.bool_],
    problem: _Problem,
    references: NDArray[np.float64],
    *,
    library: ComponentLibrary | None,
    device: torch.device,
    dtype: torch.dtype,
) -> BindCraftInput:
    r"""The BindCraft tensors of one prepared target-binder problem."""
    system = structure.system
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    num_tokens = len(layout.token_component)
    bound = atom >= 0
    slot_names = np.full(len(atom), "", dtype=object)
    reference_names = system.reference_atom_names()
    if bound.any():
        slot_names[bound] = np.asarray(reference_names, dtype=object)[atom[bound]]
    slot_coords = np.zeros((len(atom), 3), dtype=np.float64)
    slot_coord_mask = np.zeros(len(atom), dtype=bool)
    observed_slots = bound & structure.coordinate_mask[np.maximum(atom, 0)]
    slot_coords[observed_slots] = structure.coordinates[atom[observed_slots]]
    slot_coord_mask[observed_slots] = True
    token_slots = [np.flatnonzero(slots.token == token) for token in range(num_tokens)]
    target_slots = bound & ~generated_token[slots.token]
    if target_slots.any():
        if not (slot_coord_mask & target_slots).any():
            # No observed target coordinates at all: use the resolved reference conformers.
            fallback_slots = target_slots & ~slot_coord_mask
            slot_coords[fallback_slots] = references[fallback_slots]
            slot_coord_mask[fallback_slots] = True
        else:
            # Complete partially modelled target residues in the observed frame by aligning
            # their reference conformer to the observed backbone atoms of the same token.
            for token in range(num_tokens):
                if generated_token[token]:
                    continue
                missing_rows = [
                    row
                    for row in token_slots[token]
                    if bound[row] and str(slot_names[row]) in _BACKBONE_INDICES and not slot_coord_mask[row]
                ]
                observed_rows = [
                    row
                    for row in token_slots[token]
                    if bound[row] and str(slot_names[row]) in _BACKBONE_INDICES and slot_coord_mask[row]
                ]
                if not missing_rows or not observed_rows:
                    continue
                transform = _rigid_transform(references[observed_rows], slot_coords[observed_rows])
                if transform is None:
                    continue
                rotation, translation = transform
                for row in missing_rows:
                    slot_coords[row] = references[row] @ rotation.T + translation
                    slot_coord_mask[row] = True

    # Accumulate target backbone coordinates per token from the target's observed slots.
    backbone = np.zeros((num_tokens, len(GENERATED_ATOMS), 3), dtype=np.float64)
    backbone_mask = np.zeros((num_tokens, len(GENERATED_ATOMS)), dtype=bool)
    for token in range(num_tokens):
        rows = token_slots[token]
        for row in rows:
            if not bound[row]:
                continue
            index = _BACKBONE_INDICES.get(str(slot_names[row]))
            if index is not None and slot_coord_mask[row]:
                backbone[token, index] = slot_coords[row]
                backbone_mask[token, index] = True
        if not backbone_mask[token].any():
            centre = int(layout.token_centre_atom[token])
            if centre >= 0 and centre < len(slot_coords) and slot_coord_mask[centre]:
                backbone[token, 1] = slot_coords[centre]
                backbone_mask[token, 1] = True
            else:
                available = rows[bound[rows] & slot_coord_mask[rows]] if len(rows) else rows
                if len(available):
                    backbone[token, 1] = slot_coords[available[0]]
                    backbone_mask[token, 1] = True
        elif not backbone_mask[token, 1]:
            available = rows[bound[rows] & slot_coord_mask[rows]] if len(rows) else rows
            if len(available):
                backbone[token, 1] = slot_coords[available[0]]
                backbone_mask[token, 1] = True

    # Place generated binder backbone coordinates near the target anchor.
    target_ca_rows = (~generated_token) & backbone_mask[:, 1]
    target_ca = backbone[target_ca_rows, 1] if target_ca_rows.any() else np.zeros((0, 3), dtype=np.float64)
    if len(target_ca):
        target_center = target_ca.mean(axis=0)
        hotspot_ca = target_ca_rows & hotspot_token
        anchor = backbone[hotspot_ca, 1].mean(axis=0) if hotspot_ca.any() else target_center
        direction = anchor - target_center
        norm = float(np.linalg.norm(direction))
        outward = direction / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        target_center = np.zeros(3, dtype=np.float64)
        anchor = np.zeros(3, dtype=np.float64)
        outward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    binder_coordinates = _initial_binder_coordinates(
        len(problem.generated), library=library, anchor=anchor, outward=outward
    )
    for generated_row, component in enumerate(problem.generated.tolist()):
        matches = np.flatnonzero(layout.token_component == component)
        if not len(matches):
            continue
        token = int(matches[0])
        for slot_row in token_slots[token]:
            if not bound[slot_row]:
                continue
            index = _BACKBONE_INDICES.get(str(slot_names[slot_row]))
            if index is not None:
                backbone[token, index] = binder_coordinates[generated_row, index]
                backbone_mask[token, index] = True
        if not backbone_mask[token, 1]:
            backbone[token, 1] = binder_coordinates[generated_row, 1]
            backbone_mask[token, 1] = True

    token_instance = pointer_to_index(s["instance_component_ptr"])[layout.token_component]
    residue_index = layout.token_component - s["instance_component_ptr"][token_instance]
    residue_type = torch.nn.functional.one_hot(torch.from_numpy(tokens.astype(np.int64)), len(TOKENS)).to(dtype=dtype)
    sequence = _sequence_features(tokens, generated_token, dtype=dtype)
    tensors: dict[str, Tensor] = {
        "residue_index": torch.from_numpy(residue_index.astype(np.int64)),
        "chain_index": torch.from_numpy(token_instance.astype(np.int64)),
        "token_index": torch.arange(num_tokens, dtype=torch.int64),
        "residue_type_features": residue_type,
        "sequence_features": sequence,
        "design_features": torch.from_numpy(generated_token).to(dtype=dtype).reshape(num_tokens, 1),
        "hotspot_features": torch.from_numpy(hotspot_token).to(dtype=dtype).reshape(num_tokens, 1),
        "backbone_coordinates": torch.from_numpy(backbone),
        "backbone_mask": torch.from_numpy(backbone_mask),
        "residue_mask": torch.ones(num_tokens, dtype=torch.bool),
    }
    placed: dict[str, Tensor] = {}
    for name, value in tensors.items():
        if name == "backbone_coordinates":
            placed[name] = project_model_coordinates(
                value,
                tensors["backbone_mask"].clone(),
                dtype=dtype,
                feature="BindCraft prepared backbone_coordinates",
            ).to(device=device)
        elif value.is_floating_point():
            placed[name] = project_model_features(
                value,
                torch.ones_like(value, dtype=torch.bool),
                dtype=dtype,
                feature=f"BindCraft prepared {name}",
            ).to(device=device)
        else:
            placed[name] = value.to(device=device)
    return BindCraftInput(  # type: ignore[call-arg]
        **{name: value.unsqueeze(0) for name, value in placed.items()},
        batch_size=[],
    )


def _sequence_features(tokens: NDArray[np.int64], generated: NDArray[np.bool_], *, dtype: torch.dtype) -> Tensor:
    r"""Build canonical-class sequence one-hot features; generated residues start uniform over standard amino acids."""
    tokens = np.asarray(tokens, dtype=np.int64)
    features = np.zeros((len(tokens), len(TOKENS)), dtype=np.float64)
    observed = np.flatnonzero(~generated)
    if observed.size:
        features[observed, np.clip(tokens[observed], 0, len(TOKENS) - 1)] = 1.0
    generated_rows = np.flatnonzero(generated)
    if generated_rows.size:
        features[generated_rows[:, None], _STANDARD_AMINO_ACID_IDS] = 1.0 / len(_STANDARD_AMINO_ACID_IDS)
    return torch.from_numpy(features).to(dtype=dtype)


def _place_atom(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    third: NDArray[np.float64],
    *,
    bond_length: float,
    bond_angle: float,
    dihedral: float,
) -> NDArray[np.float64]:
    r"""Place an atom from three preceding atoms and internal bond coordinates in degrees."""
    bond = third - second
    bond = bond / max(float(np.linalg.norm(bond)), 1e-12)
    normal = np.cross(second - first, bond)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm < 1e-8:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        normal = normal / normal_norm
    binormal = np.cross(normal, bond)
    angle = math.radians(float(bond_angle))
    torsion = math.radians(float(dihedral))
    radial = math.cos(torsion) * binormal + math.sin(torsion) * normal
    return third - bond_length * math.cos(angle) * bond + bond_length * math.sin(angle) * radial


def _initial_binder_coordinates(
    length: int,
    *,
    library: ComponentLibrary | None,
    anchor: NDArray[np.float64],
    outward: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Build an extended, peptide-connected glycine-backbone chain near ``anchor`` along ``outward``."""
    definition = get_component(GENERATED_TEMPLATE, library=library)
    if definition.reference_source not in (ReferenceSource.IDEAL, ReferenceSource.MODEL):
        fail("prepare_reference_missing", RequestRef("component_id", GENERATED_TEMPLATE))
    rows = [definition.atom_names.index(name) for name in GENERATED_ATOMS]
    template = definition.reference[rows].astype(np.float64)
    chain = np.zeros((length, len(GENERATED_ATOMS), 3), dtype=np.float64)
    chain[0] = template
    for index in range(1, length):
        previous = chain[index - 1]
        n_prev = previous[_BACKBONE_INDICES["N"]]
        ca_prev = previous[_BACKBONE_INDICES["CA"]]
        c_prev = previous[_BACKBONE_INDICES["C"]]
        # Extended beta conformation: psi=135, omega=180 (trans peptide), phi=-135.
        n_next = _place_atom(
            n_prev,
            ca_prev,
            c_prev,
            bond_length=1.329,
            bond_angle=116.2,
            dihedral=135.0,
        )
        ca_next = _place_atom(
            ca_prev,
            c_prev,
            n_next,
            bond_length=1.458,
            bond_angle=121.7,
            dihedral=180.0,
        )
        c_next = _place_atom(
            c_prev,
            n_next,
            ca_next,
            bond_length=1.525,
            bond_angle=111.2,
            dihedral=-135.0,
        )
        transform = _rigid_transform(
            template[[_BACKBONE_INDICES["N"], _BACKBONE_INDICES["CA"], _BACKBONE_INDICES["C"]]],
            np.stack((n_next, ca_next, c_next), axis=0),
        )
        if transform is None:
            o_next = template[_BACKBONE_INDICES["O"]] + (ca_next - template[_BACKBONE_INDICES["CA"]])
        else:
            rotation, translation = transform
            o_next = template[_BACKBONE_INDICES["O"]] @ rotation.T + translation
        chain[index] = np.stack((n_next, ca_next, c_next, o_next), axis=0)
    growth = chain[-1, _BACKBONE_INDICES["CA"]] - chain[0, _BACKBONE_INDICES["CA"]] if length > 1 else np.zeros(3)
    growth_norm = float(np.linalg.norm(growth))
    if growth_norm > 1e-6:
        source = growth / growth_norm
        target = outward / max(1e-12, float(np.linalg.norm(outward)))
        rotation = _rotation_between(source, target)
        chain = chain @ rotation.T
    offset = anchor + outward * 5.0 - chain[0, _BACKBONE_INDICES["CA"]]
    return chain + offset


def _rotation_between(source: NDArray[np.float64], target: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""A proper rotation matrix mapping unit vector ``source`` onto unit vector ``target``."""
    cross = np.cross(source, target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    norm = float(np.linalg.norm(cross))
    if norm < 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(source[0])) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = axis - source * np.dot(axis, source)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    cross = cross / norm
    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + skew + (skew @ skew) * (1.0 - dot) / (norm * norm)


#: One target chain of a placement: a source instance symbol and its ordered half-open component intervals.
TargetChain = tuple[str, list[tuple[int, int]]]


@dataclass(frozen=True)
class _Problem:
    r"""
    The settled problem: the value, its generated components, and per source component its
    component in it (``-1`` for a component the crop holds no atom of).
    """

    structure: Structure
    generated: NDArray[np.int64]
    source_component: NDArray[np.int64]
