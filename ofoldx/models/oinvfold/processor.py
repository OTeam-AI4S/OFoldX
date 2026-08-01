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

r"""Input preparation for OInvFold."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import ClassVar, Never, Self, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from ...data.crop import Cropper
from ...data.molecular import EntityType, MolecularSystem, MonomerType
from ...data.structure import Structure
from ...data.tokenization import (
    CLASS_MONOMER,
    STANDARD_AMINO_ACID_TOKEN_IDS,
    STANDARD_DNA_TOKENS,
    STANDARD_RNA_TOKEN_IDS,
    TOKEN_INDEX,
    TOKENS,
    TokenLayout,
    select_tokens,
)
from ...data.validation import pointer_to_index
from ...errors import RequestRef, fail
from ...modules.functional import radial_basis
from ...provenance import Records, known
from ..base import Model, Processor
from ..design import PositionSelection, resolve_positions
from ..layout import LayoutTable, model_tokens, slot_map, token_layout
from ..preparation import (
    GatingPolicy,
    PreparationContext,
    PreparationRecord,
    PreparedInput,
    RegenerationScope,
    SlotMap,
    component_records,
    gate,
)
from ..processing import model_frame_rotation, project_model_coordinates
from ..targets import SequenceTarget, prepare_sequence_target
from .config import OInvFoldPolymerConfig, OInvFoldPolymerProcessorConfig
from .model import (
    NUM_OINVFOLD_GLOBAL_NODES,
    OInvFoldGraph,
    OInvFoldLigandInput,
    OInvFoldLigandModel,
    OInvFoldPolymerInput,
    OInvFoldPolymerModel,
)

# The released atom order per modality; a nucleic acid's glycosidic nitrogen is read from the slots N9 then N1.
_SLOTS: dict[str, tuple[str, ...]] = {
    "protein": ("N", "CA", "C", "O"),
    "dna": ("O5'", "C5'", "C4'", "P", "C3'", "O3'", "N9", "N1"),
    "rna": ("P", "C4'", "N9", "N1", "O5'", "C3'", "O3'", "C5'"),
}
#: Per modality, the classes the design chooses among.
OINVFOLD_DESIGN_CLASSES: dict[str, tuple[int, ...]] = {
    "protein": STANDARD_AMINO_ACID_TOKEN_IDS,
    "dna": tuple(TOKEN_INDEX[token] for token in STANDARD_DNA_TOKENS),
    "rna": STANDARD_RNA_TOKEN_IDS,
}
#: Per modality, the polymer layout (a hybrid chain's residues all read the modality's atom order).
OINVFOLD_LAYOUTS: dict[str, LayoutTable] = {
    modality: LayoutTable(
        family="oinvfold",
        monomer_types=dict.fromkeys(
            (MonomerType.PROTEIN,) if modality == "protein" else (MonomerType.DNA, MonomerType.RNA),
            0,
        ),
        residue_slots=None,
        monomer_slots={
            kind: names
            for kind in ((MonomerType.PROTEIN,) if modality == "protein" else (MonomerType.DNA, MonomerType.RNA))
        },
        hydrogens="exclude",
        per_atom_components="none",
        exclude_designated_leaving=False,
        centre_atom={
            kind: names[1]
            for kind in ((MonomerType.PROTEIN,) if modality == "protein" else (MonomerType.DNA, MonomerType.RNA))
        },
        frame_atoms={},
        representative={},
        representative_default={},
    )
    for modality, names in _SLOTS.items()
}
#: The polymer graph reads coordinates and classes of the slot atoms; an excess valence elsewhere is not its input.
OINVFOLD_GATING = GatingPolicy(refuse_valence_excess=False)
#: The ligand graph reads coordinates only (as the packer's context).
OINVFOLD_LIGAND_GATING = GatingPolicy(
    refuse_undetermined_in_slots=False,
    refuse_unknown_kind_in_slots=False,
    refuse_incomplete_topology_in_slots=False,
    refuse_valence_excess=False,
)
#: Every observed atom of one ligand instance is its own token.
OINVFOLD_LIGAND_LAYOUT = LayoutTable(
    family="oinvfold_ligand",
    monomer_types={},
    residue_slots=None,
    monomer_slots=None,
    hydrogens="include",
    per_atom_components="all",
    exclude_designated_leaving=False,
    centre_atom={},
    frame_atoms={},
    representative={},
    representative_default={},
    exclude_water=True,
)


class OInvFoldPolymerProcessor(Processor):
    r"""
    Prepare structures for OInvFold.

    Args:
        config: Input-processing configuration. Defaults to a new configuration of ``config_class``.
        device: Device of the prepared tensors.
        dtype: Floating-point dtype of the prepared tensors.

    Notes:
        Retains the supplied configuration instance.
    """

    config_class: ClassVar[type[OInvFoldPolymerProcessorConfig]] = OInvFoldPolymerProcessorConfig
    config: OInvFoldPolymerProcessorConfig

    def __init__(
        self,
        config: OInvFoldPolymerProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.config = self.config_class() if config is None else config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: OInvFoldPolymerModel,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors.
            dtype: Floating-point dtype of the prepared tensors.

        Returns:
            A processor with the matching input feature layout.
        """
        config = cls.config_class(modality=model.config.modality)
        return cls(config, device=device, dtype=dtype)

    def validate_model_input_layout(self, model: Model) -> None:
        r"""
        Require the processor and model to agree on the input feature layout.

        The selected modality determines coordinate order and nucleic-class interpretation. It does not restrict
        the physical RNA/DNA chemistry of an input chain.
        """
        config = cast(OInvFoldPolymerConfig, model.config)
        if self.config.modality != config.modality:
            fail("value_invalid", RequestRef("modality", config.modality), processor=self.config.modality)
        for field, processor_size, model_size in (
            ("node_feature_size", 133, config.node_feature_size),
            ("edge_feature_size", 310, config.edge_feature_size),
        ):
            if processor_size != model_size:
                fail("value_invalid", RequestRef(field, str(processor_size)), model=model_size)

    def prepare_input(
        self,
        structure: Structure,
        *,
        design: PositionSelection = PositionSelection(),
        filter_by_occupancy: bool = True,
        cropper: Cropper | None = None,
        _linker_coordinates: Mapping[int, NDArray[np.float64]] | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[OInvFoldPolymerInput]:
        r"""
        Prepare model features from one structure.

        Args:
            structure: The target structure. Protein residues require observed coordinates for N, CA, C and O.
                DNA and RNA residues require observed backbone and glycosidic nitrogen coordinates.
            design: The positions to design among the rows (default every row); they lie in one instance, whose rows
                form the graph.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
            cropper: Optional training crop over the rows, keeping every designed row unless all rows are designed;
                needs ``generator``.
            generator: NumPy generator for the crop.

        Raises:
            InvalidRequestError: ``request_invalid_positions`` when the positions lie in several instances or none.
            UnsupportedError: ``model_capacity`` when fewer than two rows remain.
        """
        if cropper is not None and generator is None:
            fail("request_invalid_generator", RequestRef("generator", "None"))
        modality = self.config.modality
        system = structure.system
        table = self.layout
        observed = _observed(structure, filter_by_occupancy)
        instance = pointer_to_index(system.instance_component_ptr)
        entity = system.instance_entity
        polymer = known(system.entity_type_state[entity]) & (system.entity_type[entity] == EntityType.POLYMER)
        layout = token_layout(system, table, atom_mask=_residue_atoms(system, table))
        atoms = _row_atoms(slot_map(system, layout, table), modality)
        present = (atoms >= 0) & observed[np.maximum(atoms, 0)]
        virtual = np.zeros(len(atoms), dtype=bool)
        if _linker_coordinates and modality != "protein":
            linker = _SLOTS[modality].index("N9")
            virtual = np.array([int(c) in _linker_coordinates for c in layout.token_component])
            virtual &= atoms[:, linker] < 0
            present[virtual, linker] = True
        valid = present.all(axis=1)
        valid &= polymer[instance[layout.token_component]]
        allowed = np.zeros(len(system.component_symbol), dtype=bool)
        allowed[layout.token_component[valid]] = True
        positions = resolve_positions(structure, design, allowed=allowed)
        chains = np.unique(instance[positions])
        if len(chains) != 1:
            fail("request_invalid_positions", RequestRef("design", "positions of one instance"), instances=len(chains))
        keep = valid & (instance[layout.token_component] == chains[0])
        virtual = virtual[keep]
        layout, atoms = select_tokens(layout, keep), _two_rows(atoms[keep])
        if virtual.any():
            assert _linker_coordinates is not None
            values = structure.coordinates[np.maximum(atoms, 0)].copy()
            linker = _SLOTS[modality].index("N9")
            for row in np.flatnonzero(virtual):
                values[row, linker] = _linker_coordinates[int(layout.token_component[row])]
            coordinates = _geometry_coordinates(
                torch.from_numpy(values),
                torch.ones(values.shape[:-1], dtype=torch.bool),
                dtype=self.dtype,
                feature="OInvFold backbone",
            ).to(device=self.device)
        else:
            coordinates = self._coordinates(structure, atoms)
        direction = _sequence_direction(coordinates)
        designed = np.isin(layout.token_component, positions)
        if cropper is not None:
            keep = cropper(
                structure,
                layout,
                required=None if designed.all() else designed,
                generator=cast(np.random.Generator, generator),
            )
            layout, atoms, designed = select_tokens(layout, keep), _two_rows(atoms[keep]), designed[keep]
            coordinates = coordinates[torch.as_tensor(keep, device=coordinates.device)]
        slots = _consumed_slots(system, layout, atoms)
        accepted = gate(structure, slots, OINVFOLD_GATING)
        tokens, losses = model_tokens(system, layout)
        rows = len(layout.token_component)
        component_index = torch.as_tensor(layout.token_component, device=self.device)
        graph = _lower_graph(
            coordinates,
            position_index=component_index,
            direction=direction,
            num_neighbors=32,
            node_feature_size=133,
            edge_feature_size=310,
            relative_global_transforms=False,
            dtype=self.dtype,
        )
        features = OInvFoldPolymerInput(  # type: ignore[call-arg]
            graph=graph,
            component_index=component_index,
            design_mask=torch.as_tensor(designed, device=self.device),
            chain_index=torch.zeros(rows, dtype=torch.long, device=self.device),
            sequence_tokens=torch.as_tensor(_model_classes(modality)[tokens], device=self.device),
            batch_size=[],
        )
        records = Records.concat((component_records("encoding_loss", losses.component), accepted))
        record = PreparationRecord(records, np.zeros(len(system.component_symbol), dtype=np.uint8))
        return PreparedInput(
            features,
            PreparationContext(structure, slots, RegenerationScope.none(system), record, spec=self.preparation_spec),
        )

    def prepare_target(self, target: Structure, *, prepared: PreparedInput[OInvFoldPolymerInput]) -> SequenceTarget:
        r"""
        Align polymer truth to the prepared rows and declared output-column convention.

        Args:
            target: Structure holding the target sequence.
            prepared: Model input and correspondence returned by ``prepare_input``.

        Returns:
            Target token IDs aligned to the prepared residue rows and their availability mask.

        Notes:
            Either physical nucleic-acid type uses the selected DNA/RNA class interpretation. Missing and unknown truth
            stays masked.
        """
        self._validate_prepared(prepared, modality=self.config.modality)
        result = prepare_sequence_target(
            prepared.context.structure,
            target,
            prepared.features.component_index,
            class_map=_model_classes(self.config.modality),
        )
        kind = torch.as_tensor(CLASS_MONOMER, device=result.tokens.device)[result.tokens]
        allowed = (
            kind == MonomerType.PROTEIN
            if self.config.modality == "protein"
            else ((kind == MonomerType.DNA) | (kind == MonomerType.RNA))
        )
        if bool((result.mask & ~allowed).any()):
            fail("model_capacity", RequestRef("target", f"{self.config.modality} sequence supervision is required"))
        return result

    @property
    def layout(self) -> LayoutTable:
        r"""The layout of this processor's modality."""
        return OINVFOLD_LAYOUTS[self.config.modality]

    def _coordinates(self, structure: Structure, atoms: NDArray[np.int64]) -> Tensor:
        r"""Project observed polymer slot coordinates onto the processor device and geometry dtype."""
        points = torch.from_numpy(structure.coordinates[atoms])
        observed = torch.ones_like(points[..., 0], dtype=torch.bool)
        return _geometry_coordinates(points, observed, dtype=self.dtype, feature="OInvFold backbone").to(
            device=self.device
        )


class OInvFoldLigandProcessor(Processor):
    r"""Prepare ligand inputs for OInvFold."""

    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: OInvFoldLigandModel,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor with input features matching the model.

        Args:
            model: Model whose configuration must match the processor input layout.
            device: Device of the prepared tensors.
            dtype: Floating-point dtype of the prepared tensors.

        Returns:
            A processor validated against ``model``.
        """
        processor = cls(device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        if not isinstance(model, OInvFoldLigandModel):
            fail("value_invalid", RequestRef("model", type(model).__name__), expected="OInvFoldLigandModel")
        for field, processor_size, model_size in (
            ("node_feature_size", 114, model.config.node_feature_size),
            ("edge_feature_size", 272, model.config.edge_feature_size),
        ):
            if processor_size != model_size:
                fail("value_invalid", RequestRef(field, str(processor_size)), model=model_size)

    def prepare_input(
        self,
        structure: Structure | Tensor | NDArray,
        *,
        instance: str | None = None,
        slot_ids: Sequence[str] | None = None,
        context: Structure | None = None,
        slot_logit_bias: Tensor | NDArray | None = None,
        filter_by_occupancy: bool = True,
    ) -> PreparedInput[OInvFoldLigandInput] | OInvFoldLigandInput:
        r"""
        Prepare model features from one structure or ordered provisional coordinates.

        For a canonical ``Structure``, slot IDs have the form ``"instance:component:atom"`` and a ``PreparedInput``
        is returned. For provisional coordinates, ``slot_ids`` is required and an ``OInvFoldLigandInput`` is returned.

        Args:
            structure: Either the canonical context holding a ligand instance, or provisional atom coordinates in
                slot order.
            instance: The ligand instance when ``structure`` is a ``Structure``; may be omitted when exactly one
                non-polymer instance exists.
            slot_ids: Stable caller-owned identifiers in coordinate order when ``structure`` holds provisional
                coordinates.
            context: Optional canonical context retained with provisional-coordinate inputs.
            slot_logit_bias: Optional additive element-logit bias aligned to slots.
            filter_by_occupancy: Whether atoms with known occupancy at or below zero are treated as unobserved.
        """
        if not isinstance(structure, Structure):
            if instance is not None:
                fail("value_invalid", RequestRef("instance", str(instance)))
            if slot_ids is None:
                fail("value_invalid", RequestRef("slot_ids", "None"))
            return self._prepare_provisional_ligand(
                structure,
                slot_ids=slot_ids,
                context=context,
                slot_logit_bias=slot_logit_bias,
            )

        if slot_ids is not None:
            fail("value_invalid", RequestRef("slot_ids", "not supported for Structure input"))
        if context is not None:
            fail("value_invalid", RequestRef("context", "not supported for Structure input"))
        system = structure.system
        if instance is None:
            entity = system.instance_entity
            ligand = known(system.entity_type_state[entity]) & (system.entity_type[entity] == EntityType.NONPOLYMER)
            if ligand.sum() != 1:
                fail("value_invalid", RequestRef("instance", "None"), nonpolymer_instances=int(ligand.sum()))
            chosen = int(np.flatnonzero(ligand)[0])
        else:
            chosen = int(system.instance_index([instance])[0])
            if chosen < 0:
                fail("value_invalid", RequestRef("instance", instance))
        mine = pointer_to_index(system.instance_component_ptr)[pointer_to_index(system.component_atom_ptr)] == chosen
        layout = token_layout(
            system, OINVFOLD_LIGAND_LAYOUT, atom_mask=mine & _observed(structure, filter_by_occupancy)
        )
        slots = slot_map(system, layout, OINVFOLD_LIGAND_LAYOUT)
        accepted = gate(structure, slots, OINVFOLD_LIGAND_GATING)
        refs = system.component_refs(layout.token_component)
        names = system.text("atom", system.atom_symbol[slots.atom])
        features = self._prepare_provisional_ligand(
            structure.coordinates[slots.atom],
            slot_ids=tuple(f"{ref.instance}:{ref.component}:{name}" for ref, name in zip(refs, names)),
            context=structure,
            slot_logit_bias=slot_logit_bias,
        )
        record = PreparationRecord(accepted, np.zeros(len(system.component_symbol), dtype=np.uint8))
        return PreparedInput(
            features,
            PreparationContext(structure, slots, RegenerationScope.none(system), record, spec=self.preparation_spec),
        )

    def prepare_target(
        self,
        target: Structure,
        *,
        prepared: PreparedInput[OInvFoldLigandInput],
    ) -> Never:
        r"""Ligand element-assignment supervision is not supported through structure targets."""
        fail("model_capacity", RequestRef("target", f"{type(self).__name__} supervision"))

    def _prepare_provisional_ligand(
        self,
        coordinates: Tensor | NDArray,
        *,
        slot_ids: Sequence[str],
        context: Structure | None = None,
        slot_logit_bias: Tensor | NDArray | None = None,
    ) -> OInvFoldLigandInput:
        r"""Lower provisional ligand coordinates into an OInvFold ligand graph input."""
        slot_ids = tuple(slot_ids)
        if len(slot_ids) < 3:
            fail("model_capacity", RequestRef("OInvFold ligand graph", "fewer than three atoms"))
        coordinates = torch.as_tensor(coordinates, device=self.device)
        if coordinates.shape[0] != len(slot_ids):
            fail("value_invalid", RequestRef("slot_ids", str(len(slot_ids))), coordinates=coordinates.shape[0])
        available = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        geometry = project_model_coordinates(
            coordinates, available, dtype=_geometry_dtype(self.dtype), feature="OInvFold ligand slots"
        )
        coordinates = project_model_coordinates(
            coordinates, available, dtype=self.dtype, feature="OInvFold ligand slots"
        )
        precision_context = (
            torch.autocast(device_type=geometry.device.type, enabled=False)
            if self.dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        with precision_context:
            graph = _lower_graph(
                _ligand_local_slots(geometry),
                num_neighbors=48,
                node_feature_size=114,
                edge_feature_size=272,
                relative_global_transforms=True,
                dtype=self.dtype,
            )
        return OInvFoldLigandInput(  # type: ignore[call-arg]
            graph=graph,
            context=context,
            slot_ids=slot_ids,
            coordinates=coordinates,
            slot_logit_bias=(
                None
                if slot_logit_bias is None
                else torch.as_tensor(slot_logit_bias, dtype=self.dtype, device=self.device)
            ),
            batch_size=[],
        )


def _model_classes(modality: str) -> NDArray[np.int64]:
    r"""Map canonical token IDs onto the released output-column classes for ``modality``."""
    # Either nucleic type's A, C, and G map to the modality's, inosine maps to A, and T/U map to the
    # modality's pyrimidine; every other canonical class maps to itself.
    classes = np.arange(len(TOKENS), dtype=np.int64)
    if modality == "protein":
        return classes
    kind, pyrimidine = ("DNA", "T") if modality == "dna" else ("RNA", "U")
    for source in ("RNA", "DNA"):
        for letter, read in (("A", "A"), ("C", "C"), ("G", "G"), ("I", "A")):
            classes[TOKEN_INDEX[f"{source}_{letter}"]] = TOKEN_INDEX[f"{kind}_{read}"]
    classes[[TOKEN_INDEX["RNA_U"], TOKEN_INDEX["DNA_T"]]] = TOKEN_INDEX[f"{kind}_{pyrimidine}"]
    return classes


def _geometry_dtype(dtype: torch.dtype) -> torch.dtype:
    r"""Compute geometry in Float32 for low-precision models and preserve Float64 inputs."""
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def _geometry_coordinates(points: Tensor, observed: Tensor, *, dtype: torch.dtype, feature: str) -> Tensor:
    r"""Check model representability before computing geometry from the unquantized source."""
    projected = project_model_coordinates(points, observed, dtype=dtype, feature=feature)
    if dtype in (torch.float16, torch.bfloat16):
        return project_model_coordinates(points, observed, dtype=torch.float32, feature=feature)
    return projected


def _observed(structure: Structure, filter_by_occupancy: bool) -> NDArray[np.bool_]:
    r"""Return coordinate availability after optional zero-occupancy filtering."""
    observed = structure.coordinate_mask.copy()
    if filter_by_occupancy:
        observed &= ~(known(structure.occupancy_state) & (structure.occupancy <= 0))
    return observed


def _residue_atoms(system: MolecularSystem, table: LayoutTable) -> NDArray[np.bool_]:
    r"""Mark atoms belonging to components with a center atom in ``table``."""
    component = pointer_to_index(system.component_atom_ptr)
    holds = np.zeros(len(system.component_symbol), dtype=bool)
    holds[component[np.isin(system.text("atom", system.atom_symbol), list(table.centre_atom.values()))]] = True
    return holds[component]


def _row_atoms(slots: SlotMap, modality: str) -> NDArray[np.int64]:
    r"""Select the ordered slot atoms per residue, choosing N9 else N1 for glycosidic nitrogen."""
    names = _SLOTS[modality]
    atoms = slots.atom.reshape(-1, len(names))
    if "N9" not in names:
        return atoms
    at = names.index("N9")
    glycosidic = np.where(atoms[:, at] >= 0, atoms[:, at], atoms[:, at + 1])
    return np.concatenate((atoms[:, :at], glycosidic[:, None], atoms[:, at + 2 :]), axis=1)


def _two_rows(atoms: NDArray[np.int64]) -> NDArray[np.int64]:
    r"""Require at least two polymer residue rows in the OInvFold graph."""
    if len(atoms) < 2:
        fail("model_capacity", RequestRef("OInvFold polymer graph", "fewer than two rows"))
    return atoms


def _consumed_slots(system: MolecularSystem, layout: TokenLayout, atoms: NDArray[np.int64]) -> SlotMap:
    r"""Build the slot map of the exact atoms read by the polymer graph."""
    addressed = np.zeros(len(system.atom_symbol), dtype=bool)
    addressed[atoms[atoms >= 0]] = True
    token = np.repeat(np.arange(len(atoms), dtype=np.int64), atoms.shape[1])
    return SlotMap(atoms.reshape(-1), token, layout, np.flatnonzero(~addressed).astype(np.int64))


def _ligand_local_slots(coordinates: Tensor) -> Tensor:
    r"""Construct local 6-slot coordinate neighborhoods from each ligand atom's two nearest neighbors."""
    distances = torch.cdist(coordinates, coordinates)
    distances.fill_diagonal_(torch.inf)
    neighbors = torch.topk(distances, k=2, largest=False).indices
    slots = coordinates.new_zeros((coordinates.shape[0], 6, 3))
    slots[:, 0] = coordinates[neighbors[:, 0]]
    slots[:, 1] = coordinates
    slots[:, 2] = coordinates[neighbors[:, 1]]
    return slots


def _lower_graph(
    coordinates: Tensor,
    *,
    position_index: Tensor | None = None,
    direction: int | None = None,
    num_neighbors: int,
    node_feature_size: int,
    edge_feature_size: int,
    relative_global_transforms: bool,
    dtype: torch.dtype,
) -> OInvFoldGraph:
    r"""Lower local slot coordinates into an OInvFold graph with autocast disabled for half precision."""
    context = (
        torch.autocast(device_type=coordinates.device.type, enabled=False)
        if dtype in (torch.float16, torch.bfloat16)
        else nullcontext()
    )
    with context:
        return _lower_graph_unautocast(
            coordinates,
            position_index=position_index,
            direction=direction,
            num_neighbors=num_neighbors,
            node_feature_size=node_feature_size,
            edge_feature_size=edge_feature_size,
            relative_global_transforms=relative_global_transforms,
            dtype=dtype,
        )


def _lower_graph_unautocast(
    coordinates: Tensor,
    *,
    position_index: Tensor | None = None,
    direction: int | None = None,
    num_neighbors: int,
    node_feature_size: int,
    edge_feature_size: int,
    relative_global_transforms: bool,
    dtype: torch.dtype,
) -> OInvFoldGraph:
    r"""Compute k-NN frames, relative transforms, and global virtual edges for one OInvFold graph."""
    num_nodes = coordinates.shape[0]
    if position_index is None:
        position_index = torch.arange(num_nodes, device=coordinates.device)
    centers = coordinates[:, 1]
    distances = torch.cdist(centers, centers)
    distances.fill_diagonal_(torch.inf)
    neighbors = torch.topk(
        distances,
        k=min(num_neighbors, num_nodes - 1),
        largest=False,
    ).indices
    source = torch.arange(num_nodes, device=coordinates.device).unsqueeze(1).expand_as(neighbors)
    edge_index = torch.stack((source.reshape(-1), neighbors.reshape(-1)))
    order = torch.argsort(edge_index[1] * (int(edge_index[0].max()) + 1) + edge_index[0])
    edge_index = edge_index[:, order]

    node_rotations, node_translations = _reference_frames(
        coordinates[:, 0],
        coordinates[:, 1],
        coordinates[:, 2],
    )
    source, destination = edge_index
    edge_rotations, edge_translations = _relative_transforms(
        node_rotations[source],
        node_translations[source],
        node_rotations[destination],
        node_translations[destination],
    )
    node_features, edge_features = _interaction_features(
        coordinates,
        node_rotations,
        node_translations,
        edge_rotations,
        edge_translations,
        edge_index,
        position_index,
        direction,
    )
    node_features = F.pad(node_features, (0, node_feature_size - node_features.shape[-1]))
    edge_features = F.pad(edge_features, (0, edge_feature_size - edge_features.shape[-1]))

    global_nodes = torch.arange(
        num_nodes,
        num_nodes + NUM_OINVFOLD_GLOBAL_NODES,
        device=coordinates.device,
    )
    global_source = global_nodes.repeat_interleave(num_nodes)
    global_destination = torch.arange(num_nodes, device=coordinates.device).repeat(NUM_OINVFOLD_GLOBAL_NODES)
    global_edge_index = torch.stack((global_destination, global_source))
    global_edge_index = torch.cat((global_edge_index, global_edge_index.flip(0)), dim=1)

    if relative_global_transforms:
        global_rotations, global_translations = _global_frames(
            node_translations,
            NUM_OINVFOLD_GLOBAL_NODES,
        )
        all_rotations = torch.cat((node_rotations, global_rotations), dim=0)
        all_translations = torch.cat((node_translations, global_translations), dim=0)
        source, destination = global_edge_index
        global_edge_rotations, global_edge_translations = _relative_transforms(
            all_rotations[source],
            all_translations[source],
            all_rotations[destination],
            all_translations[destination],
        )
        global_edge_distances = global_edge_translations.norm(dim=-1)
    else:
        # Released polymer checkpoints were trained with identity rotations and zero translations
        # on global virtual edges (``T_all[idx].invert().compose(T_all[idx])``).
        num_global_edges = global_edge_index.shape[1]
        global_edge_rotations = (
            torch.eye(3, dtype=coordinates.dtype, device=coordinates.device)
            .unsqueeze(0)
            .expand(num_global_edges, -1, -1)
            .clone()
        )
        global_edge_translations = coordinates.new_zeros((num_global_edges, 3))
        global_edge_distances = coordinates.new_zeros((num_global_edges,))
    return OInvFoldGraph(  # type: ignore[call-arg]
        node_features=node_features.to(dtype),
        edge_features=edge_features.to(dtype),
        edge_rotations=edge_rotations.to(dtype),
        edge_translations=edge_translations.to(dtype),
        edge_rbf=radial_basis(edge_translations.norm(dim=-1), lower_bound=0.0, upper_bound=50.0, num_bins=16).to(dtype),
        global_edge_rotations=global_edge_rotations.to(dtype),
        global_edge_translations=global_edge_translations.to(dtype),
        global_edge_rbf=radial_basis(
            global_edge_distances,
            lower_bound=0.0,
            upper_bound=50.0,
            num_bins=16,
        ).to(dtype),
        edge_index=edge_index,
        global_edge_index=global_edge_index,
        batch_index=torch.zeros(num_nodes, dtype=torch.long, device=coordinates.device),
        global_batch_index=torch.zeros(
            NUM_OINVFOLD_GLOBAL_NODES,
            dtype=torch.long,
            device=coordinates.device,
        ),
        virtual_indices=torch.arange(
            NUM_OINVFOLD_GLOBAL_NODES,
            dtype=torch.long,
            device=coordinates.device,
        ),
        batch_size=[],
    )


def _reference_frames(
    first: Tensor,
    center: Tensor,
    third: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Construct local right-handed reference frames from three noncollinear slot points."""
    work_dtype = torch.promote_types(center.dtype, torch.float32)
    x_direction = third.to(work_dtype) - center.to(work_dtype)
    xy_direction = first.to(work_dtype) - center.to(work_dtype)
    finite_directions = torch.isfinite(x_direction).all() & torch.isfinite(xy_direction).all()
    if torch.compiler.is_compiling():
        torch._assert_async(finite_directions, "OInvFold local frame directions exceed the numeric range")
    elif not bool(finite_directions):
        fail("model_numeric", RequestRef("OInvFold local frames", "directions exceed the numeric range"))
    return (
        model_frame_rotation(
            x_direction,
            xy_direction,
            torch.ones_like(center[..., 0], dtype=torch.bool),
            feature="OInvFold local frames",
        ).to(center.dtype),
        center,
    )


def _relative_transforms(
    source_rotations: Tensor,
    source_translations: Tensor,
    destination_rotations: Tensor,
    destination_translations: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Compute relative rigid rotations and translations in destination local frames."""
    inverse_destination = destination_rotations.transpose(-1, -2)
    rotations = inverse_destination @ source_rotations
    translations = torch.einsum(
        "...ij,...j->...i",
        inverse_destination,
        source_translations - destination_translations,
    )
    return rotations, translations


def _interaction_features(
    coordinates: Tensor,
    node_rotations: Tensor,
    node_translations: Tensor,
    edge_rotations: Tensor,
    edge_translations: Tensor,
    edge_index: Tensor,
    position_index: Tensor,
    direction: int | None,
) -> tuple[Tensor, Tensor]:
    r"""Compute local node and edge geometric interaction features."""
    differences = F.pad(
        coordinates.reshape(-1, 3).diff(dim=0),
        (0, 0, 1, 0),
    ).reshape_as(coordinates)
    consecutive = position_index[1:] == position_index[:-1] + 1
    differences[1:, 0] *= consecutive.unsqueeze(-1)
    if direction is None:
        direction = _sequence_direction(coordinates)
    local_differences = torch.einsum(
        "nij,naj->nai",
        node_rotations.transpose(-1, -2),
        differences * direction,
    )
    node_features = _decouple(local_differences).reshape(coordinates.shape[0], -1)
    node_features = node_features.masked_fill(torch.isnan(node_features), 0)

    source, destination = edge_index
    paired = torch.cat((coordinates[source], coordinates[destination]), dim=1)
    local_paired = torch.einsum(
        "eij,eaj->eai",
        node_rotations[source].transpose(-1, -2),
        paired - node_translations[source].unsqueeze(1),
    )
    edge_geometry = _decouple(local_paired).reshape(edge_index.shape[1], -1)
    rotation_geometry = edge_rotations.transpose(-1, -2).reshape(
        edge_index.shape[1],
        9,
    )
    translation_geometry = _decouple(edge_translations)
    position_geometry = _positional_embeddings(
        edge_index,
        16,
        dtype=coordinates.dtype,
        position_index=position_index,
    )
    edge_features = torch.cat(
        (
            edge_geometry,
            rotation_geometry,
            translation_geometry,
            position_geometry,
        ),
        dim=-1,
    )
    return node_features, edge_features


def _sequence_direction(coordinates: Tensor) -> int:
    r"""Infer chain orientation sign from the first two residue N/C distances."""
    first_n, first_c = coordinates[0, 0], coordinates[0, 2]
    second_n, second_c = coordinates[1, 0], coordinates[1, 2]
    return 1 if (first_n - second_c).norm() > (first_c - second_n).norm() else -1


def _global_frames(
    translations: Tensor,
    num_global_nodes: int,
) -> tuple[Tensor, Tensor]:
    r"""Place virtual global nodes at the centroid with identity Cartesian frame axes."""
    # The proper polar factor of a positive-definite covariance is identity; using that
    # declared frame directly defines the singular case without differentiating an SVD basis.
    mean = translations.mean(dim=0, keepdim=True)
    rotation = torch.eye(3, dtype=translations.dtype, device=translations.device)
    return (
        rotation.unsqueeze(0).expand(num_global_nodes, -1, -1),
        mean.expand(num_global_nodes, -1),
    )


def _decouple(vectors: Tensor) -> Tensor:
    r"""Concatenate unit directions and 16-bin radial-basis distance expansions."""
    norms = vectors.norm(dim=-1, keepdim=True)
    return torch.cat(
        (
            vectors / (norms + 1e-6),
            radial_basis(norms[..., 0], lower_bound=0.0, upper_bound=20.0, num_bins=16),
        ),
        dim=-1,
    )


def _positional_embeddings(
    edge_index: Tensor,
    embedding_size: int,
    *,
    dtype: torch.dtype,
    position_index: Tensor,
) -> Tensor:
    r"""Compute sinusoidal relative-position embeddings for directed edges."""
    differences = position_index[edge_index[0]] - position_index[edge_index[1]]
    frequencies = torch.exp(
        torch.arange(
            0,
            embedding_size,
            2,
            dtype=dtype,
            device=edge_index.device,
        )
        * -(math.log(10000.0) / embedding_size)
    )
    angles = differences.unsqueeze(-1) * frequencies
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
