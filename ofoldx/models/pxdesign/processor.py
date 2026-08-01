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

r"""Input preparation for PXDesign."""

from __future__ import annotations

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
from ...data.molecular import BondKind, ComponentRef, MolecularSystem, MonomerType, ReferenceSource
from ...data.projection import ProjectionMap, project_atoms
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.tokenization import CLASS_MONOMER, TOKEN_INDEX, TOKENS, TokenLayout, token_classes
from ...data.validation import pointer_to_index
from ...errors import RequestRef, StructureRef, fail
from ...functions import pairwise_distance
from ...provenance import Records, known
from ..base import Processor
from ..conditions import ExistingSpan, GeneratedSegment, Hotspot, PlacementSpec, validate_placement
from ..layout import (
    DENSE_ATOM_SLOTS,
    UPSTREAM_STANDARD_PROTENIX,
    LayoutTable,
    model_tokens,
    normalized_atom_identities,
    remap_asx_glx_tokens,
    slot_map,
    token_layout,
    token_representatives,
)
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
from ..processing import project_model_features
from ..targets import SymmetryPolicy, TruthState, prepare_target
from .config import PxDesignAtomFeaturesConfig, PxDesignProcessorConfig, PxDesignTemplateDistogramConfig
from .model import PxDesignInput, PxDesignModel, PxDesignStructureTarget

if TYPE_CHECKING:
    from ..base import Model

_PROTEIN, _RNA, _DNA = MonomerType.PROTEIN, MonomerType.RNA, MonomerType.DNA

PXDESIGN_LAYOUT = LayoutTable(
    family="pxdesign",
    monomer_types={_PROTEIN: 0, _DNA: 1, _RNA: 2},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA", _DNA: "C1'", _RNA: "C1'"},
    frame_atoms={},
    representative={
        TOKEN_INDEX[token]: name
        for token, name in (("G", "CA"), ("RNA_A", "C4"), ("RNA_G", "C4"), ("DNA_A", "C4"), ("DNA_G", "C4"))
    },
    representative_default={_PROTEIN: "CB", _DNA: "C2", _RNA: "C2"},
    exclude_water=True,
    exclude_unknown_ligands=True,
    standard_components=UPSTREAM_STANDARD_PROTENIX,
)
#: PXDesign conditions on each modelled heavy atom's element, reference charge and reference conformer.
PXDESIGN_GATING = GatingPolicy(
    required_states=frozenset({"atomic_number"}),
    allow_ambiguous_asx_glx=True,
    allow_unresolved_protonation=True,
    allow_unresolved_attachments=True,
)
PXDESIGN_SYMMETRY = SymmetryPolicy(components="ligands", resonance=True, pin_unobserved=True)
#: The generated chain's components: the unknown residue, canonical class ``X``.
GENERATED_COMPONENT = "UNK"
#: The model uses the heavy atoms and reference conformer of glycine for the generated backbone.
GENERATED_TEMPLATE = "GLY"
_BINDER_LABEL = "binder"


class PxDesignProcessor(Processor):
    r"""
    Prepare structures for PXDesign.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
        seed: Optional override for the reference-conformer seed.

    Notes:
        Retains the supplied configuration instance when ``seed`` is ``None``.
        Copies a supplied configuration before applying an explicit seed.
    """

    config_class = PxDesignProcessorConfig
    config: PxDesignProcessorConfig

    def __init__(
        self,
        config: PxDesignProcessorConfig | None = None,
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
        config.validate()
        self.config = config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: PxDesignModel,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor with the matching input feature layout.
        """
        distogram = PxDesignTemplateDistogramConfig(num_distogram_bins=model.config.num_distogram_bins)
        config = cls.config_class(template_distogram=distogram, atom_features=model.config.atom_features.dict())
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        config = cast(PxDesignModel, model).config
        num_distogram_bins = self.config.template_distogram.num_distogram_bins
        if num_distogram_bins != config.num_distogram_bins:
            fail(
                "value_invalid",
                RequestRef("template_distogram.num_distogram_bins", str(num_distogram_bins)),
                model=config.num_distogram_bins,
            )
        if self.config.atom_features != config.atom_features:
            fail(
                "value_invalid",
                RequestRef("atom_features", str(self.config.atom_features.dict())),
                model_atom_features=config.atom_features.dict(),
            )

    def prepare_input(
        self,
        structure: Structure | None = None,
        *,
        placement: PlacementSpec,
        conditions: Sequence[Hotspot] = (),
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[PxDesignInput]:
        r"""
        Prepare model features from one target and placement.

        The regeneration scope covers generated components in the target's frame.
        Generated backbone atoms use the coordinates and charges of the glycine reference.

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
        layout = token_layout(system, PXDESIGN_LAYOUT, atom_mask=_modelled_atoms(system, problem.generated))
        slots = slot_map(system, layout, PXDESIGN_LAYOUT)
        accepted = gate(target, slots, PXDESIGN_GATING)
        generated = np.isin(layout.token_component, problem.generated)
        template_rows = generated[slots.token]
        reference_slots = SlotMap(np.where(template_rows, -1, slots.atom), slots.token, slots.layout, slots.unaddressed)
        references, charges, sources, reference_records = reference_conformer_features(
            target, reference_slots, embed=missing_reference(system), seed=self.seed
        )
        references[template_rows], charges[template_rows] = _generated_backbone(
            system, slots.atom[template_rows], library
        )
        sources[template_rows] = ConformerSource.REFERENCE
        tokens, losses = model_tokens(system, layout)
        tokens = remap_asx_glx_tokens(system, layout, tokens)
        hotspots = _hotspots(structure, problem, conditions)
        features = _features(
            target,
            slots,
            tokens,
            references,
            charges,
            generated,
            np.isin(layout.token_component, hotspots),
            atom_features_config=self.config.atom_features,
            template_distogram=self.config.template_distogram,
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
                # the generated components' conformers are GLY's definition, not their own reference pool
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

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[PxDesignInput],
    ) -> PxDesignStructureTarget:
        r"""
        Align coordinate truth, nucleotide flags, and covalent bonds to a prepared PXDesign input.

        Args:
            target: Ground-truth structure in angstroms.
            prepared: Input features and correspondence returned by ``prepare_input``.

        Returns:
            Aligned [`PxDesignStructureTarget`][] on the model atom axis.
        """
        self._validate_prepared(prepared)
        truth = prepare_target(prepared, target, symmetry=PXDESIGN_SYMMETRY)
        system = prepared.context.structure.system
        slot_atoms = prepared.context.slots.atom
        num_atoms = len(slot_atoms)
        observed_sys = truth.truth == int(TruthState.OBSERVED)
        coords = np.zeros((num_atoms, 3), dtype=np.float64)
        coord_mask = np.zeros(num_atoms, dtype=bool)
        bound = slot_atoms >= 0
        bound_idx = np.flatnonzero(bound)
        sys_idx = slot_atoms[bound_idx]
        obs = observed_sys[sys_idx] & np.isfinite(truth.coordinates[sys_idx]).all(axis=-1)
        coords[bound_idx[obs]] = truth.coordinates[sys_idx[obs]]
        coord_mask[bound_idx[obs]] = True

        s = system.arrays()
        atom_component = pointer_to_index(s["component_atom_ptr"])
        comp_monomer = CLASS_MONOMER[token_classes(system).token]
        is_nuc_atom = np.zeros(num_atoms, dtype=bool)
        is_nuc_atom[bound_idx] = np.isin(comp_monomer[atom_component[sys_idx]], (int(_DNA), int(_RNA)))

        slot_of_atom = np.full(len(s["atom_symbol"]), -1, dtype=np.int64)
        slot_of_atom[slot_atoms[bound_idx]] = bound_idx
        edges = s["edge_index"]
        if edges.shape[1] > 0:
            left = slot_of_atom[edges[0].astype(np.int64)]
            right = slot_of_atom[edges[1].astype(np.int64)]
            keep = (
                known(s["bond_kind_state"])
                & (s["bond_kind"] == int(BondKind.COVALENT))
                & (left >= 0)
                & (right >= 0)
                & coord_mask[np.maximum(left, 0)]
                & coord_mask[np.maximum(right, 0)]
            )
            bond_pairs = np.stack((left[keep], right[keep]), axis=-1).astype(np.int64)
            bond_valid = np.ones(len(bond_pairs), dtype=bool)
        else:
            bond_pairs = np.zeros((0, 2), dtype=np.int64)
            bond_valid = np.zeros((0,), dtype=bool)

        return PxDesignStructureTarget(  # type: ignore[call-arg]
            coordinates=torch.from_numpy(coords).to(device=self.device, dtype=self.dtype).unsqueeze(0),
            coordinate_mask=torch.from_numpy(coord_mask).to(device=self.device, dtype=torch.bool).unsqueeze(0),
            atom_is_nucleotide=torch.from_numpy(is_nuc_atom).to(device=self.device, dtype=torch.bool).unsqueeze(0),
            bond_atom_index=torch.from_numpy(bond_pairs).to(device=self.device, dtype=torch.long).unsqueeze(0),
            bond_mask=torch.from_numpy(bond_valid).to(device=self.device, dtype=torch.bool).unsqueeze(0),
            batch_size=[],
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
    The binder length and the target chains a placement declares: its trailing group is one generated protein segment
    of one fixed positive length, every other group holds the spans of one source instance.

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

    The parts are joined as systems (``data.union``) and their coordinates are restated on the joined value with the
    evidence each atom carries. Their source documents, author identity, occupancy, B-factor and resolution do not
    survive: a value holding instances of several documents is not one deposited entry.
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
        InvalidRequestError: ``request_invalid_positions`` for a span outside its instance, or when no span holds an
            atom: a target that contributes nothing conditions nothing.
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
    The generation problem: the target spans projected out of ``structure`` and one generated chain of ``length``
    unknown residues, assembled into one value (the target is settled here, once).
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
    symbol = _unique_symbol("pxdesign_binder", taken)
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
        # an atom projection keeps every component of a kept instance, so a cropped-away span is a component
        # with no atom: it holds no token and no slot, and the problem does not state it
        held = np.append(np.diff(parts[0].system.component_atom_ptr) > 0, False)
        kept = held[row]  # a component the crop keeps no instance of (-1) reads the last, False
        source_component[kept] = maps[0].component[row[kept]]
    return _Problem(value, maps[-1].component, source_component)


def _modelled_atoms(system: MolecularSystem, generated: NDArray[np.int64]) -> NDArray[np.bool_]:
    r"""Select the template atoms retained by the generated chain and all target atoms."""
    component = pointer_to_index(system.component_atom_ptr)
    names = system.reference_atom_names()
    return ~np.isin(component, generated) | np.isin(names, tuple(DENSE_ATOM_SLOTS[GENERATED_TEMPLATE]))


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
    The problem's components the conditions label as hotspots; a condition names a component of ``structure``.

    Raises:
        InvalidRequestError: ``request_invalid_positions`` for an endpoint that is not a component reference of the
            input structure, or for a component the placement's spans left out.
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


def _features(
    structure: Structure,
    slots: SlotMap,
    tokens: NDArray[np.int64],
    references: NDArray[np.float64],
    charges: NDArray[np.int8],
    generated: NDArray[np.bool_],
    hotspot: NDArray[np.bool_],
    *,
    atom_features_config: PxDesignAtomFeaturesConfig,
    template_distogram: PxDesignTemplateDistogramConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> PxDesignInput:
    r"""The PXDesign tensors of one prepared problem (upstream featurisation over the slot axis)."""
    system = structure.system
    s = system.arrays()
    layout = slots.layout
    atom = slots.atom
    num_atoms, num_tokens = len(atom), len(layout.token_component)
    atom_component = pointer_to_index(s["component_atom_ptr"])
    token_instance = pointer_to_index(s["instance_component_ptr"])[layout.token_component]
    entity = s["instance_entity"]
    copy = system.instance_entity_ordinal
    reference_space = atom_component[atom]
    bins, pair_mask = _template(structure, layout, template_distogram)
    tensors: dict[str, Tensor] = {
        "residue_index": torch.from_numpy(layout.token_component - s["instance_component_ptr"][token_instance]),
        "chain_index": torch.from_numpy(token_instance),
        "entity_index": torch.from_numpy(entity[token_instance].astype(np.int64)),
        "symmetry_index": torch.from_numpy(copy[token_instance]),
        "token_index": torch.arange(num_tokens),
        "atom_features": _atom_features(system, atom, atom_features_config, dtype=dtype),
        "atom_to_token": torch.from_numpy(slots.token),
        "atom_mask": torch.ones(num_atoms, dtype=torch.bool),
        "reference_positions": torch.from_numpy(_centred(references, reference_space)),
        "reference_space_id": torch.from_numpy(reference_space),
        "reference_mask": torch.ones(num_atoms, dtype=torch.bool),
        "reference_charges": torch.from_numpy(charges).to(dtype=dtype)[:, None],
        "residue_type_features": torch.nn.functional.one_hot(torch.from_numpy(tokens), len(TOKENS)).to(dtype=dtype),
        "design_features": torch.from_numpy(generated).to(dtype=dtype).reshape(num_tokens, 1),
        "plddt": torch.zeros(num_tokens, 1, dtype=dtype),
        "hotspot": torch.from_numpy(hotspot).to(dtype=dtype).reshape(num_tokens, 1),
        "template_distance_bins": bins,
        "template_pair_mask": pair_mask,
    }
    placed = {
        name: (
            project_model_features(
                value, torch.ones_like(value, dtype=torch.bool), dtype=dtype, feature=f"PXDesign prepared {name}"
            ).to(device=device)
            if value.is_floating_point()
            else value.to(device=device)
        )
        for name, value in tensors.items()
    }
    return PxDesignInput(  # type: ignore[call-arg]
        **{name: value.unsqueeze(0) for name, value in placed.items()},
        batch_size=[],
    )


def _centred(references: NDArray[np.float64], space: NDArray[np.int64]) -> NDArray[np.float64]:
    r"""Each reference space's conformer on its own centroid, as upstream centres a space before encoding it."""
    positions = references.copy()
    for value in np.unique(space).tolist():
        rows = space == value
        positions[rows] -= positions[rows].mean(axis=0)
    return positions


def _atom_features(
    system: MolecularSystem,
    atom: NDArray[np.int64],
    config: PxDesignAtomFeaturesConfig,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    r"""Encode reference availability, element, and four atom-name characters for each atom."""
    count = len(atom)
    norm_names, numbers = normalized_atom_identities(system, atom, mse_to_met=True, asx_glx=True)
    element = torch.zeros(count, config.element_vocab_size, dtype=dtype)
    element[torch.arange(count), torch.from_numpy(numbers - 1)] = 1
    names = norm_names.tolist()
    characters = torch.zeros(count, 4, config.atom_name_vocab_size, dtype=dtype)
    for row, name in enumerate(names):
        if len(name) > 4 or any(not 32 <= ord(character) < 96 for character in name):
            fail("model_capacity", StructureRef(atom=int(atom[row]), item=name), limit="four printable characters")
        for column, character in enumerate(name.ljust(4)):
            characters[row, column, ord(character) - 32] = 1
    return torch.cat((torch.ones(count, 1, dtype=dtype), element, characters.flatten(-2)), dim=-1)


def _template(
    structure: Structure, layout: TokenLayout, config: PxDesignTemplateDistogramConfig
) -> tuple[Tensor, Tensor]:
    r"""
    The conditional template: the distance bins of the target's own distogram representative atoms (the family's
    self-template; a generated residue has no coordinate, so its pairs are masked).
    """
    centre = token_representatives(structure.system, layout, PXDESIGN_LAYOUT)
    count = len(centre)
    present = (centre >= 0) & structure.coordinate_mask[np.maximum(centre, 0)]
    coordinates = np.zeros((count, 3), dtype=np.float64)
    coordinates[present] = structure.coordinates[centre[present]]
    bins = torch.zeros(count, count, dtype=torch.int64)
    rows = torch.from_numpy(np.flatnonzero(present))
    if rows.numel():
        points = torch.from_numpy(coordinates).index_select(0, rows)
        edges = torch.linspace(
            config.min_distance, config.max_distance, config.num_distogram_bins - 1, dtype=points.dtype
        )
        values = torch.sum(pairwise_distance(points, points).unsqueeze(-1) > edges, dim=-1)
        first, second = torch.meshgrid(rows, rows, indexing="ij")
        bins[first, second] = values
    return bins, torch.from_numpy(present[:, None] & present[None, :])


#: One target chain of a placement: a source instance symbol and its ordered half-open component intervals.
TargetChain = tuple[str, list[tuple[int, int]]]


@dataclass(frozen=True)
class _Problem:
    r"""
    The settled problem: the value, its generated components, and per source component its component in it (``-1``
    for a component the crop holds no atom of).
    """

    structure: Structure
    generated: NDArray[np.int64]
    source_component: NDArray[np.int64]
