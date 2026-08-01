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

r"""Input preparation for RFdiffusion."""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import (
    INHERITED_COLUMNS,
    InheritedEdges,
    PolymerSequence,
    Recipe,
    RecipeBond,
    build_system,
)
from ...chemistry.definitions import ComponentLibrary, configured_library
from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import get_chem_data
from ...data.molecular import AtomSite, BondKind, BondOrigin, ComponentRef, MolecularSystem, MonomerType, Transforms
from ...data.residue_constants import AMINO_ACID_ATOM14_NAMES
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.tokenization import CLASS_MONOMER, TOKEN_INDEX, TOKENS, token_classes
from ...errors import RequestRef, StructureRef, fail
from ...functions.geometry import rotation_from_two_vectors
from ...functions.symmetry import (
    symmetry_radial_axis,
    symmetry_rotation_tensor,
    symmetry_unit_rows,
    symmetry_units,
)
from ...provenance import Records
from ...templates import (
    ResolvedTemplateAlignment,
    Template,
    resolve_template,
    template_alignment_frames,
    template_atoms,
)
from ..base import Model, Processor
from ..conditions import (
    Endpoint,
    ExistingSpan,
    GeneratedSegment,
    Hotspot,
    PlacementMap,
    PlacementSpec,
    ResidueEndpoint,
    SymbolicAtomSite,
    SymbolicBond,
    SymbolicResidueSite,
    placement_instance_of,
    resolve_placement,
)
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
    symmetry_rotations,
)
from ..processing import project_model_coordinates, project_model_features
from .config import RfDiffusionProcessorConfig
from .model import (
    RfDiffusionInput,
    RfDiffusionModel,
    RfDiffusionPotentialInput,
    _preprocess_feature_flags,
    rfdiffusion_secondary_structure,
)

_PROTEIN = MonomerType.PROTEIN


#: The component every generated row is built from; its canonical class is protein ``X``.
_GENERATED_COMPONENT = "UNK"


def _atom14_layout_table() -> dict[str, tuple[str | None, ...]]:
    r"""Build the protein residue atom14 slot table from shared residue constants and chemistry."""
    chemistry = get_chem_data(ChemistryProfile.NUCLEIC_ACID)
    unknown_row = next(index for index, name in enumerate(chemistry.num2aa) if str(name).strip() == "UNK")
    unknown = tuple(str(name).strip() if name is not None else None for name in chemistry.aa2long[unknown_row][:14])
    table = {
        name: tuple(atom if atom else None for atom in names)
        for name, names in AMINO_ACID_ATOM14_NAMES.items()
        if name != "UNK"
    }
    table["UNK"] = unknown
    return table


#: The atom14 table of every standard residue id and of the unknown residue.
_ATOM14_TABLE: Mapping[str, tuple[str | None, ...]] = _atom14_layout_table()


_UNKNOWN_ATOM14 = _ATOM14_TABLE["UNK"]


#: One row is one protein residue token addressed by its atom14 names (unlisted ids use the unknown row).
RFDIFFUSION_LAYOUT = LayoutTable(
    family="rfdiffusion",
    monomer_types={_PROTEIN: 0},
    residue_slots=_ATOM14_TABLE,
    monomer_slots={_PROTEIN: _UNKNOWN_ATOM14},
    hydrogens="exclude",
    per_atom_components="none",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA"},
    frame_atoms={_PROTEIN: ("N", "CA", "C")},
    representative={},
    representative_default={},
)


#: RFdiffusion reads backbone coordinates and residue identities; no charge, bond or hydrogen count is its input.
RFDIFFUSION_GATING = GatingPolicy(
    refuse_undetermined_in_slots=False,
    refuse_unknown_kind_in_slots=False,
    refuse_incomplete_topology_in_slots=False,
    refuse_valence_excess=False,
)


_ATOM14 = len(_UNKNOWN_ATOM14)


_LENGTH_DRAWS = 100000


_LABELS = {"helix": 0, "strand": 1, "loop": 2, "masked": 3}


def _cdist(x: Tensor, y: Tensor) -> Tensor:
    r"""Compute pairwise distances, promoting CPU half/bfloat16 inputs for unsupported kernels."""
    dtype = x.dtype
    if x.device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
        return torch.cdist(x.to(dtype=torch.float32), y.to(dtype=torch.float32)).to(dtype=dtype)
    return torch.cdist(x, y)


class RfDiffusionProcessor(Processor):
    r"""
    Prepare one target and placement for RFdiffusion.

    Args:
        config: Input-processing configuration. Defaults to a new instance of ``config_class``.
        device: Device of the prepared tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.
    """

    config_class = RfDiffusionProcessorConfig
    config: RfDiffusionProcessorConfig

    def __init__(
        self,
        config: RfDiffusionProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if config is None:
            config = self.config_class()
        config.validate()
        self.config = config
        super().__init__(device=device, dtype=dtype)

    @classmethod
    def from_model(
        cls,
        model: RfDiffusionModel,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor matching the model.

        Args:
            model: Model whose configuration determines the input feature layout.
            device: Device of the prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of the prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor validated against ``model``.
        """
        config = cls.config_class(
            preprocess=model.config.preprocess.copy(),
            timestep=model.config.diffuser.num_timesteps,
        )
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the timestep and input feature layout."""
        if not isinstance(model, RfDiffusionModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        if self.config.timestep > model.config.diffuser.num_timesteps:
            fail(
                "value_invalid",
                RequestRef("timestep", str(self.config.timestep)),
                maximum=model.config.diffuser.num_timesteps,
            )
        expected = model.config.preprocess
        actual = self.config.preprocess
        for name in (
            "sidechain_input",
            "motif_sidechain_input",
            "template_single_feature_size",
            "template_pair_feature_size",
            "structure_self_conditioning",
            "pair_distance_min",
            "pair_distance_max",
            "pair_distance_bins",
        ):
            if getattr(actual, name) != getattr(expected, name):
                fail(
                    "value_invalid",
                    RequestRef(name, str(getattr(actual, name))),
                    model=getattr(expected, name),
                )

    def prepare_input(
        self,
        structure: Structure | None = None,
        *,
        placement: RfDiffusionPlacements | None = None,
        templates: Sequence[Template] = (),
        secondary_structure: Tensor | None = None,
        block_adjacency: Tensor | None = None,
        secondary_structure_overrides: Sequence[RfDiffusionSecondaryStructure] = (),
        hotspot: Hotspot | None = None,
        inpaint_sequence: PositionSelection | None = None,
        inpaint_structure: PositionSelection | None = None,
        provide_sequence: Sequence[SymbolicResidueSite] = (),
        symmetry: RfDiffusionPointGroupSymmetry | None = None,
        potentials: Sequence[Potential] = (),
        bonds: Sequence[SymbolicBond] = (),
        length: tuple[int, int] | None = None,
        partial_diffusion: bool = False,
        timestep: int | None = None,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[RfDiffusionInput]:
        r"""
        Prepare model features from one target and placement.

        Args:
            structure: Source structure for existing spans, templates, and substrate atoms.
            placement: Placement declarations for generated and copied segments.
            templates: Optional structural template aligned to the source entities.
            secondary_structure: Optional ``(rows, 4)`` secondary-structure features.
            block_adjacency: Optional ``(rows, rows, 3)`` block-adjacency features.
            secondary_structure_overrides: Per-residue secondary-structure label overrides.
            hotspot: Optional hotspot residue selection.
            inpaint_sequence: Source positions whose sequence identity is hidden.
            inpaint_structure: Source positions whose coordinates are diffused.
            provide_sequence: Rows whose sequence identity is provided under partial diffusion.
            symmetry: Optional point-group symmetry declaration.
            potentials: Optional symbolic guidance potentials.
            bonds: Optional covalent bonds over output rows.
            length: Optional inclusive bounds on non-receptor residue count.
            partial_diffusion: Whether all rows are diffused from source coordinates.
            timestep: Diffusion timestep stored on the features. ``None`` uses the processor configuration.
            library: Component definitions used to construct the target.
            generator: NumPy generator used to draw variable segment lengths.

        Returns:
            A [`PreparedInput`][] containing [`RfDiffusionInput`][] features and
                their preparation context.
        """
        return self.realize(
            structure,
            placement=placement,
            templates=templates,
            secondary_structure=secondary_structure,
            block_adjacency=block_adjacency,
            secondary_structure_overrides=secondary_structure_overrides,
            hotspot=hotspot,
            inpaint_sequence=inpaint_sequence,
            inpaint_structure=inpaint_structure,
            provide_sequence=provide_sequence,
            symmetry=symmetry,
            potentials=potentials,
            bonds=bonds,
            length=length,
            partial_diffusion=partial_diffusion,
            timestep=timestep,
            library=library,
            generator=generator,
        )[0]

    def realize(
        self,
        structure: Structure | None = None,
        *,
        placement: RfDiffusionPlacements | None = None,
        templates: Sequence[Template] = (),
        secondary_structure: Tensor | None = None,
        block_adjacency: Tensor | None = None,
        secondary_structure_overrides: Sequence[RfDiffusionSecondaryStructure] = (),
        hotspot: Hotspot | None = None,
        inpaint_sequence: PositionSelection | None = None,
        inpaint_structure: PositionSelection | None = None,
        provide_sequence: Sequence[SymbolicResidueSite] = (),
        symmetry: RfDiffusionPointGroupSymmetry | None = None,
        potentials: Sequence[Potential] = (),
        bonds: Sequence[SymbolicBond] = (),
        length: tuple[int, int] | None = None,
        partial_diffusion: bool = False,
        timestep: int | None = None,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> tuple[PreparedInput[RfDiffusionInput], PlacementMap]:
        r"""
        Realise one candidate topology and return its prepared input with the realised components of every placement.

        Args:
            structure: The source every existing span, template alignment and substrate atom is read from.
            placement: The declaration groups of the output (default: one existing span per source protein instance).
            templates: At most one structural template, aligned to the source entities.
            secondary_structure: Optional ``(rows, 4)`` secondary-structure features replacing the template's.
            block_adjacency: Optional ``(rows, rows, 3)`` block-adjacency features replacing the template's.
            secondary_structure_overrides: Per-residue secondary-structure labels applied after the features.
            hotspot: Optional residues labelled as interaction hotspots.
            inpaint_sequence: Source positions whose identity is hidden from the model.
            inpaint_structure: Source positions whose coordinates are diffused instead of fixed.
            provide_sequence: Rows whose identity is provided under partial diffusion.
            symmetry: Optional point group over equal contiguous units of the output.
            potentials: Guidance potentials over the realised rows and source substrate atoms.
            bonds: Covalent bonds the output declares between its rows.
            length: Optional inclusive bounds on the number of non-receptor rows.
            partial_diffusion: Whether every row is diffused from its source coordinates.
            timestep: The diffusion timestep the features are lowered at. ``None`` uses the processor configuration.
            library: The definitions the output is built from (default the configured artifact).
            generator: The numpy generator variable segment lengths are drawn with.

        Returns:
            The prepared candidate and its placement map.
        """
        if timestep is None:
            timestep = self.config.timestep
        if placement is None:
            placement = _default_placement(structure)
        if placement is None:
            fail("value_invalid", RequestRef("placement", "None"), reason="no protein input defines one")
        timestep = operator.index(timestep)
        if timestep <= 0:
            fail("value_invalid", RequestRef("timestep", str(timestep)))
        template_values = tuple(templates)
        hotspot_input, secondary_structure_input, block_adjacency_input = _preprocess_feature_flags(
            self.config.preprocess
        )
        if template_values and not (secondary_structure_input or block_adjacency_input):
            fail("model_capacity", RequestRef("templates", str(len(template_values))))
        if len(template_values) > 1:
            fail("value_invalid", RequestRef("templates", str(len(template_values))), expected=1)
        if hotspot is not None and not hotspot_input:
            fail("model_capacity", RequestRef("hotspot", "set"))
        if secondary_structure is not None and not secondary_structure_input:
            fail("model_capacity", RequestRef("secondary_structure", "set"))
        if secondary_structure_overrides and not secondary_structure_input:
            fail("model_capacity", RequestRef("secondary_structure_overrides", str(len(secondary_structure_overrides))))
        if block_adjacency is not None and not block_adjacency_input:
            fail("model_capacity", RequestRef("block_adjacency", "set"))
        if provide_sequence and not partial_diffusion:
            fail("value_invalid", RequestRef("provide_sequence", "without partial_diffusion"))

        rotations = symmetry_rotations(symmetry, octahedral_identity_third=True)
        realization = _realize(
            structure, placement, rotations, bonds=tuple(bonds), length=length, library=library, generator=generator
        )
        rows, target = realization.rows, realization.target
        system = target.system
        if partial_diffusion:
            _require_positional_source(structure, rows)

        layout = token_layout(system, RFDIFFUSION_LAYOUT)
        slots = slot_map(system, layout, RFDIFFUSION_LAYOUT)
        accepted = gate(target, slots, RFDIFFUSION_GATING)
        tokens, losses = model_tokens(system, layout)
        tokens, visible, motif = _selection_masks(
            rows,
            realization,
            structure,
            tokens=tokens,
            inpaint_sequence=inpaint_sequence,
            inpaint_structure=inpaint_structure,
            provide_sequence=provide_sequence,
            partial_diffusion=partial_diffusion,
        )
        coordinates, coordinate_mask = _row_coordinates(target, slots)
        _require_backbone(
            np.flatnonzero(np.array([row.source >= 0 for row in rows]) if partial_diffusion else motif), coordinate_mask
        )
        scope = RegenerationScope.components(system, np.flatnonzero(~motif))

        secondary, adjacency = _condition_features(
            template_values[0] if template_values else None,
            structure,
            realization,
            secondary_structure=secondary_structure,
            block_adjacency=block_adjacency,
            secondary_structure_overrides=secondary_structure_overrides,
            dtype=self.dtype,
            device=self.device,
        )
        hotspot_mask = _hotspot_mask(hotspot, realization, len(rows), device=self.device)

        noisy = project_model_coordinates(
            torch.from_numpy(coordinates),
            torch.as_tensor(coordinate_mask),
            dtype=self.dtype,
            feature="RFdiffusion source coordinates",
        ).to(self.device)
        motif_mask = torch.as_tensor(motif, device=self.device)
        chain_index = np.asarray(realization.instance_index, dtype=np.int64)
        units, unit_rows = symmetry_unit_rows(len(rows), rotations, device=self.device)
        features = RfDiffusionInput(  # type: ignore[call-arg]
            noisy_coordinates=noisy[None],
            noisy_coordinate_mask=torch.as_tensor(coordinate_mask, device=self.device)[None],
            residue_type_features=F.one_hot(torch.as_tensor(tokens, device=self.device), num_classes=len(TOKENS)).to(
                self.dtype
            )[None],
            residue_index=torch.as_tensor(_residue_index(chain_index), device=self.device)[None],
            chain_index=torch.as_tensor(chain_index, device=self.device)[None],
            motif_mask=motif_mask[None],
            sequence_visible_mask=torch.as_tensor(visible, device=self.device)[None],
            hotspot_mask=hotspot_mask[None],
            cyclic_mask=torch.as_tensor(_cyclic_rows(tuple(bonds), realization, placement), device=self.device)[None],
            secondary_structure=secondary[None],
            block_adjacency=adjacency[None],
            timestep=torch.tensor([timestep], dtype=torch.int64, device=self.device),
            symmetry_residue_index=unit_rows,
            symmetry_rotation=symmetry_rotation_tensor(rotations, dtype=self.dtype, device=self.device),
            symmetry_radial_axis=symmetry_radial_axis(rotations, dtype=self.dtype, device=self.device),
            symmetry_radial_mask=torch.full(
                (units,), symmetry is not None and symmetry.kind == "octahedral", dtype=torch.bool, device=self.device
            ),
            potentials=_lower_potentials(
                tuple(potentials),
                structure,
                realization,
                slots,
                noisy,
                motif_mask,
                dtype=self.dtype,
                device=self.device,
            ),
            batch_size=[],
        )
        records = Records.concat((realization.records, component_records("encoding_loss", losses.component), accepted))
        record = PreparationRecord(records, np.zeros(len(system.component_symbol), dtype=np.uint8))
        return (
            PreparedInput(features, PreparationContext(target, slots, scope, record, spec=self.preparation_spec)),
            realization.placement_map,
        )


def _mask_of(rows: Sequence[int], count: int) -> NDArray[np.bool_]:
    r"""Build a boolean row mask of length ``count`` selecting ``rows``."""
    mask = np.zeros(count, dtype=bool)
    mask[list(rows)] = True
    return mask


def _protein_instances(structure: Structure) -> list[str | None]:
    r"""Per source instance, its symbol when every component of it is a protein residue, else ``None``."""
    system = structure.system
    monomer = CLASS_MONOMER[token_classes(system).token]
    pointer = system.instance_component_ptr
    symbols = system.text("instance", system.instance_symbol).tolist()
    return [
        str(symbol) if (monomer[pointer[instance] : pointer[instance + 1]] == _PROTEIN).all() else None
        for instance, symbol in enumerate(symbols)
    ]


def _default_placement(structure: Structure | None) -> RfDiffusionPlacements | None:
    r"""One group per source protein instance, each the whole instance."""
    if structure is None:
        return None
    pointer = structure.system.instance_component_ptr
    placements: PlacementSpec = {
        symbol: {symbol: ExistingSpan(symbol, 0, int(pointer[instance + 1] - pointer[instance]))}
        for instance, symbol in enumerate(_protein_instances(structure))
        if symbol is not None
    }
    return RfDiffusionPlacements(placements) if placements else None


def _validate_receptor_groups(placement: RfDiffusionPlacements) -> None:
    r"""A receptor group is one source instance stated as existing spans only."""
    unknown = placement.receptor_groups - placement.placements.keys()
    if unknown:
        fail("value_invalid", RequestRef("receptor_groups", str(sorted(unknown))))
    for group in placement.receptor_groups:
        values = tuple(placement.placements[group].values())
        spans = tuple(value for value in values if isinstance(value, ExistingSpan))
        if not spans or len(spans) != len(values):
            fail("value_invalid", RequestRef("receptor_groups", group), reason="only existing spans")
        if len({span.instance_id for span in spans}) != 1:
            fail("value_invalid", RequestRef("receptor_groups", group), reason="one source instance")


def _realize(
    structure: Structure | None,
    placement: RfDiffusionPlacements,
    rotations: Sequence[Tensor],
    *,
    bonds: Sequence[SymbolicBond],
    length: tuple[int, int] | None,
    library: ComponentLibrary | None,
    generator: np.random.Generator | None,
) -> _RealizedCandidate:
    r"""Realise the output rows, build the target they describe and bind the maps its lowering reads them by."""
    rows, group_lengths = _realize_rows(placement, structure, length=length, generator=generator)
    if not rows:
        fail("value_invalid", RequestRef("placement", "empty"), reason="no realized output residue")
    units = symmetry_units(len(rows), rotations)
    instance_index, references = _output_references(rows, group_lengths, units)
    placement_map: PlacementMap = {
        group: {placement_id: () for placement_id in placements} for group, placements in placement.placements.items()
    }
    for row, value in enumerate(rows):
        placement_map[value.group][value.placement] += (references[row],)
    source_rows = _source_rows(structure, rows)
    placement_rows: dict[str, tuple[int, ...]] = {}
    for row, value in enumerate(rows):
        placement_rows[value.placement] = placement_rows.get(value.placement, ()) + (row,)
    ids = _row_component_ids(structure, rows)
    target, records = _build_target(
        structure,
        rows,
        ids,
        instance_index,
        references,
        recipe_bonds=_recipe_bonds(bonds, references, source_rows, placement_map, placement),
        inherited=_inherited_edges(structure, rows, references, instance_index),
        units=units,
        library=library,
    )
    return _RealizedCandidate(
        tuple(rows),
        target,
        records,
        tuple(references),
        tuple(instance_index),
        placement_map,
        source_rows,
        placement_rows,
        tuple(ids),
    )


def _realize_rows(
    placement: RfDiffusionPlacements,
    structure: Structure | None,
    *,
    length: tuple[int, int] | None,
    generator: np.random.Generator | None,
) -> tuple[list[OutputRow], list[tuple[str, int]]]:
    r"""The output rows in placement order (non-receptor groups first) and the length of every group."""
    placement_instance_of(placement.placements)
    _validate_receptor_groups(placement)
    if length is not None:
        lower, upper = (operator.index(value) for value in length)
        if lower < 0 or upper < lower:
            fail("value_invalid", RequestRef("length", str(length)))
        length = lower, upper

    variable: list[tuple[str, GeneratedSegment]] = []
    fixed = 0
    spans: dict[str, NDArray[np.int64]] = {}
    protein = [] if structure is None else _protein_instances(structure)
    for group, values in placement.placements.items():
        for placement_id, value in values.items():
            if isinstance(value, GeneratedSegment):
                if value.polymer_type != "protein":
                    fail("value_invalid", RequestRef(placement_id, value.polymer_type), expected="protein")
                variable.append((placement_id, value))
                continue
            spans[placement_id] = _span_components(structure, value, protein)
            if group not in placement.receptor_groups:
                fixed += value.stop - value.start

    minimum = fixed + sum(segment.min_length for _, segment in variable)
    maximum = fixed + sum(segment.max_length for _, segment in variable)
    if length is not None and (length[1] < minimum or length[0] > maximum):
        fail("value_invalid", RequestRef("length", str(length)), realizable=(minimum, maximum))
    sampled = _sample_lengths(variable, fixed, length, generator)

    ordered = [group for group in placement.placements if group not in placement.receptor_groups]
    ordered += [group for group in placement.placements if group in placement.receptor_groups]
    rows: list[OutputRow] = []
    group_lengths: list[tuple[str, int]] = []
    for group in ordered:
        start = len(rows)
        for placement_id, value in placement.placements[group].items():
            if isinstance(value, ExistingSpan):
                rows += [
                    OutputRow(group, placement_id, int(component), offset)
                    for offset, component in enumerate(spans[placement_id])
                ]
            else:
                rows += [OutputRow(group, placement_id, -1, offset) for offset in range(sampled[placement_id])]
        group_lengths.append((group, len(rows) - start))
    return rows, group_lengths


def _span_components(
    structure: Structure | None, span: ExistingSpan, protein: Sequence[str | None]
) -> NDArray[np.int64]:
    r"""The source components of one existing span: the ``[start, stop)`` positions of a protein instance."""
    if structure is None:
        fail("value_invalid", RequestRef("ExistingSpan", span.instance_id), reason="no molecular input")
    instance = int(structure.system.instance_index([span.instance_id])[0])
    if instance < 0 or protein[instance] is None:
        fail("value_invalid", RequestRef("ExistingSpan", span.instance_id), reason="not a protein instance")
    pointer = structure.system.instance_component_ptr
    first, last = int(pointer[instance]), int(pointer[instance + 1])
    if span.stop > last - first:
        fail("value_invalid", RequestRef("ExistingSpan", f"{span.start}..{span.stop}"), length=last - first)
    return np.arange(first + span.start, first + span.stop, dtype=np.int64)


def _sample_lengths(
    variable: Sequence[tuple[str, GeneratedSegment]],
    fixed: int,
    length: tuple[int, int] | None,
    generator: np.random.Generator | None,
) -> dict[str, int]:
    r"""One length per variable segment whose non-receptor total lies within ``length``."""
    draw = np.random.default_rng() if generator is None else generator
    for _attempt in range(_LENGTH_DRAWS):
        sampled = {
            placement_id: (
                segment.min_length
                if segment.min_length == segment.max_length
                else int(draw.integers(segment.min_length, segment.max_length + 1))
            )
            for placement_id, segment in variable
        }
        if length is None or length[0] <= fixed + sum(sampled.values()) <= length[1]:
            return sampled
    fail("length_search_limit", RequestRef("length", str(length)), draws=_LENGTH_DRAWS)


def _output_references(
    rows: Sequence[OutputRow], group_lengths: Sequence[tuple[str, int]], units: int
) -> tuple[list[int], list[ComponentRef]]:
    r"""Per row, its output instance index and reference: one instance per group, or one per symmetry unit."""
    if units:
        unit = len(rows) // units
        indices = [row // unit for row in range(len(rows))]
        positions = [row % unit for row in range(len(rows))]
    else:
        indices, positions = [], []
        for index, (_group, group_length) in enumerate(group for group in group_lengths if group[1]):
            indices += [index] * group_length
            positions += list(range(group_length))
    return indices, [ComponentRef(f"chain_{index}", position) for index, position in zip(indices, positions)]


def _row_component_ids(structure: Structure | None, rows: Sequence[OutputRow]) -> list[str]:
    r"""Per row, the component id it is built from."""
    if structure is None:
        return [_GENERATED_COMPONENT] * len(rows)
    system = structure.system
    ids = system.text("component", system.component_symbol)
    return [_GENERATED_COMPONENT if row.source < 0 else str(ids[row.source]) for row in rows]


def _require_stated_definitions(
    structure: Structure, rows: Sequence[OutputRow], ids: Sequence[str], library: ComponentLibrary
) -> None:
    r"""Verify that every copied row matches the component-definition digest stated by its source."""
    stated = structure.system.component_definition_digest
    for row, value in enumerate(rows):
        if value.source < 0:
            continue
        definition = library.definition(ids[row])
        if (0 if definition is None else definition.digest) != stated[value.source]:
            fail("definition_set_mismatch", StructureRef(component=value.source), id=ids[row])


def _build_target(
    structure: Structure | None,
    rows: Sequence[OutputRow],
    ids: Sequence[str],
    instance_index: Sequence[int],
    references: Sequence[ComponentRef],
    *,
    recipe_bonds: Sequence[RecipeBond],
    inherited: InheritedEdges | None,
    units: int,
    library: ComponentLibrary | None,
) -> tuple[Structure, Records]:
    r"""Build the realized output structure and provenance records over the copied and generated rows."""
    library = configured_library() if library is None else library
    if structure is not None:
        _require_stated_definitions(structure, rows, ids, library)
    linked = _row_links(structure, rows, instance_index)
    entities: dict[str, PolymerSequence] = {}
    instances: dict[str, str] = {}
    for index in dict.fromkeys(instance_index):
        selected = [row for row in range(len(rows)) if instance_index[row] == index]
        entity = "rfdiffusion_entity_0" if units else f"rfdiffusion_entity_{index}"
        sequence = PolymerSequence(
            "polypeptide(L)",
            tuple(ids[row] for row in selected),
            tuple(linked[row] for row in selected[:-1]),
        )
        if entities.get(entity, sequence) != sequence:
            fail("value_invalid", RequestRef("symmetry", f"chain_{index}"), reason="symmetry units differ")
        entities[entity] = sequence
        instances[references[selected[0]].instance] = entity
    recipe = Recipe(entities, instances, tuple(recipe_bonds))
    system, _definitions, records = build_system(recipe, library, inherited=inherited)
    target = Structure.unobserved(system)
    if structure is None:
        return target, records
    atoms, coordinates, evidence = _copied_coordinates(structure, system, rows)
    for value in np.unique(evidence):
        group = evidence == value
        scope = np.zeros(len(system.atom_symbol), dtype=bool)
        scope[atoms[group]] = True
        target, _report = replace_coordinates(
            target, atoms[group], coordinates[group], scope=scope, evidence=CoordinateEvidence(int(value))
        )
    return target, records


def _row_links(structure: Structure | None, rows: Sequence[OutputRow], instance_index: Sequence[int]) -> list[bool]:
    r"""Determine per-row polymer linkage to the next row within the same output instance."""
    junctions = _source_junctions(structure)
    links = []
    for row in range(len(rows)):
        if row + 1 == len(rows) or instance_index[row] != instance_index[row + 1]:
            links.append(False)
            continue
        left, right = rows[row], rows[row + 1]
        if left.source < 0 or right.source < 0 or left.placement != right.placement:
            links.append(True)
        else:
            links.append((left.source, right.source) in junctions)
    return links


def _source_junctions(structure: Structure | None) -> set[tuple[int, int]]:
    r"""Collect ``(previous_component, next_component)`` polymer junctions present in ``structure``."""
    if structure is None:
        return set()
    system = structure.system
    port = system.component_port.astype(np.int64)
    atoms = len(system.atom_symbol)
    next_owner, previous_owner = np.full(atoms, -1, dtype=np.int64), np.full(atoms, -1, dtype=np.int64)
    has_next, has_previous = port[:, 1] >= 0, port[:, 0] >= 0
    next_owner[port[has_next, 1]] = np.flatnonzero(has_next)
    previous_owner[port[has_previous, 0]] = np.flatnonzero(has_previous)
    first, second = system.edge_index.astype(np.int64)
    junctions: set[tuple[int, int]] = set()
    for left, right in ((first, second), (second, first)):
        joined = (next_owner[left] >= 0) & (previous_owner[right] >= 0)
        junctions.update(zip(next_owner[left][joined].tolist(), previous_owner[right][joined].tolist()))
    return junctions


def _source_rows(structure: Structure | None, rows: Sequence[OutputRow]) -> dict[ComponentRef, tuple[int, ...]]:
    r"""Per copied source component reference, the output rows that copy it."""
    if structure is None:
        return {}
    components = np.array(sorted({row.source for row in rows if row.source >= 0}), dtype=np.int64)
    reference_of = dict(zip(components.tolist(), structure.system.component_refs(components)))
    found: dict[ComponentRef, tuple[int, ...]] = {}
    for row, value in enumerate(rows):
        if value.source >= 0:
            reference = reference_of[value.source]
            found[reference] = found.get(reference, ()) + (row,)
    return found


def _recipe_bonds(
    bonds: Sequence[SymbolicBond],
    references: Sequence[ComponentRef],
    source_rows: Mapping[ComponentRef, tuple[int, ...]],
    placement_map: PlacementMap,
    placement: RfDiffusionPlacements,
) -> tuple[RecipeBond, ...]:
    r"""The requested bonds as recipe declarations over the output rows."""
    recipe = []
    for bond in bonds:
        if bond.aromatic or bond.stereo is not None or bond.direction != "undirected":
            fail("value_invalid", RequestRef("bonds", "an aromatic, directed or stereo bond"))
        first, second = _bond_sites(bond, references, source_rows, placement_map, placement)
        recipe.append(
            RecipeBond(
                first,
                second,
                None if bond.order is None else int(bond.order),
                BondKind.COVALENT if bond.kind == "covalent" else BondKind.COORDINATION,
                (tuple(sorted(bond.leaving_a)), tuple(sorted(bond.leaving_b))),
            )
        )
    return tuple(recipe)


def _bond_sites(
    bond: SymbolicBond,
    references: Sequence[ComponentRef],
    source_rows: Mapping[ComponentRef, tuple[int, ...]],
    placement_map: PlacementMap,
    placement: RfDiffusionPlacements,
) -> tuple[AtomSite, AtomSite]:
    r"""Resolve both endpoints of a symbolic bond to concrete output atom sites."""
    instance_of = placement_instance_of(placement.placements)

    def site(endpoint: AtomSite | SymbolicAtomSite) -> AtomSite:
        if isinstance(endpoint, SymbolicAtomSite):
            reference = resolve_placement(endpoint.residue, placement_map, instance_of)
            return AtomSite(reference.instance, reference.component, endpoint.atom_id)
        found = source_rows.get(ComponentRef(endpoint.instance, endpoint.component), ())
        if len(found) != 1:
            fail("request_invalid_positions", RequestRef("bonds", str(endpoint)), matches=len(found))
        reference = references[found[0]]
        return AtomSite(reference.instance, reference.component, endpoint.atom)

    site_a, site_b = site(bond.site_a), site(bond.site_b)
    return site_a, site_b


def _inherited_edges(
    structure: Structure | None,
    rows: Sequence[OutputRow],
    references: Sequence[ComponentRef],
    instance_index: Sequence[int],
) -> InheritedEdges | None:
    r"""Restate non-junction source connections and external links onto the copied output rows."""
    if structure is None:
        return None
    system = structure.system
    copies: dict[int, dict[tuple[str, int], list[int]]] = {}
    for row, value in enumerate(rows):
        if value.source >= 0:
            copies.setdefault(value.source, {}).setdefault((value.placement, instance_index[row]), []).append(row)
    owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
    instance_of = np.repeat(np.arange(len(system.instance_symbol)), np.diff(system.instance_component_ptr))
    copied = np.isin(owner, list(copies))
    first, second = system.edge_index.astype(np.int64)
    ports = (BondOrigin.JUNCTION, BondOrigin.CAP)
    linking = ~np.isin(system.bond_origin, ports)
    selected = np.flatnonzero((copied[first] | copied[second]) & (owner[first] != owner[second]) & linking)
    configured = selected[np.isin(selected, system.stereobond_edge)]
    if len(configured):
        edge = int(configured[0])
        fail("value_invalid", StructureRef(atom=int(first[edge])), partner=int(second[edge]), reason="configuration")
    symbols = system.symbols()
    outputs = {reference.instance for reference in references}
    edges: list[int] = []
    sites: list[tuple[AtomSite, AtomSite]] = []
    flipped: list[bool] = []
    outside: list[bool] = []
    for edge in selected.tolist():
        ends = (int(first[edge]), int(second[edge]))
        names = [symbols["atom"][int(system.atom_symbol[atom])] for atom in ends]
        if not (copied[ends[0]] and copied[ends[1]]):  # cut: the partner stays outside the output
            flip = not copied[ends[0]]
            kept, cut = ends[::-1] if flip else ends
            instance = int(instance_of[owner[cut]])
            symbol = symbols["instance"][int(system.instance_symbol[instance])]
            if symbol in outputs:
                fail("request_invalid_positions", StructureRef(atom=kept), partner=cut, outside=symbol)
            partner = AtomSite(symbol, int(owner[cut] - system.instance_component_ptr[instance]), names[flip ^ 1])
            for row in (row for found in copies[int(owner[kept])].values() for row in found):
                edges.append(edge)
                flipped.append(flip)
                outside.append(True)
                sites.append((AtomSite(references[row].instance, references[row].component, names[flip]), partner))
            continue
        left, right = (copies[int(owner[atom])] for atom in ends)
        pairs = _copy_pairs(left, right)
        if pairs is None:
            matches = sum(map(len, left.values())) * sum(map(len, right.values()))
            fail("request_invalid_positions", StructureRef(atom=ends[0]), partner=ends[1], matches=matches)
        for one, other in pairs:
            edges.append(edge)
            flipped.append(False)
            outside.append(False)
            sites.append(
                (
                    AtomSite(references[one].instance, references[one].component, names[0]),
                    AtomSite(references[other].instance, references[other].component, names[1]),
                )
            )
    externals: list[int] = []
    held = copied[system.external_atom] & ~np.isin(system.external_origin, ports)
    for external in np.flatnonzero(held).tolist():
        kept = int(system.external_atom[external])
        if system.external_transform[external] != Transforms.IDENTITY:
            fail("request_invalid_positions", StructureRef(atom=kept, external=external), reason="symmetry")
        symbol = symbols["instance"][int(system.external_partner_instance[external])]
        if symbol in outputs:
            fail("request_invalid_positions", StructureRef(atom=kept, external=external), outside=symbol)
        partner = AtomSite(
            symbol,
            int(system.external_partner_component[external]),
            symbols["atom"][int(system.external_partner_atom[external])],
        )
        name = symbols["atom"][int(system.atom_symbol[kept])]
        for row in (row for found in copies[int(owner[kept])].values() for row in found):
            externals.append(external)
            outside.append(True)
            sites.append((AtomSite(references[row].instance, references[row].component, name), partner))
    if not sites:
        return None

    def ids(table: str, row: int, side: int) -> tuple[str, ...]:
        pointer = getattr(system, f"{table}_declared_leaving_ptr")
        codes, sides = getattr(system, f"{table}_declared_leaving"), getattr(system, f"{table}_declared_leaving_side")
        return tuple(symbols["atom"][int(codes[k])] for k in range(pointer[row], pointer[row + 1]) if sides[k] == side)

    # the partner's own ids are never restated at an outside end: the output holds none of its atoms
    leaving = tuple(
        (ids("bond", edge, int(flip)), () if out else ids("bond", edge, int(not flip)))
        for edge, flip, out in zip(edges, flipped, outside)
    ) + tuple((ids("external", external, 0), ()) for external in externals)
    edge_rows, external_rows = np.array(edges, dtype=np.int64), np.array(externals, dtype=np.int64)
    columns: dict[str, NDArray] = {}
    for name in INHERITED_COLUMNS:
        value, restated = getattr(system, name), getattr(system, name.replace("bond_", "external_", 1))
        columns[name] = np.concatenate((value[edge_rows], restated[external_rows].astype(value.dtype)))
    columns["bond_direction"][: len(edges)] *= np.where(flipped, -1, 1).astype(columns["bond_direction"].dtype)
    types = system.bond_connection_type[edge_rows].tolist() + system.external_connection_type[external_rows].tolist()
    return InheritedEdges(
        tuple(a for a, _ in sites),
        tuple(b for _, b in sites),
        columns,
        tuple(symbols["connection_type"][code] if code >= 0 else None for code in types),
        leaving,  # type: ignore[arg-type]
        tuple(outside),
    )


def _copy_pairs(
    left: Mapping[tuple[str, int], list[int]], right: Mapping[tuple[str, int], list[int]]
) -> list[tuple[int, int]] | None:
    r"""Pair copied rows across two connected source components, or return ``None`` when ambiguous."""
    once = [row for rows in left.values() for row in rows], [row for rows in right.values() for row in rows]
    if len(once[0]) == 1 and len(once[1]) == 1:
        return [(once[0][0], once[1][0])]
    if left.keys() != right.keys() or any(len(rows) != 1 for rows in (*left.values(), *right.values())):
        return None
    return [(left[key][0], right[key][0]) for key in left]


def _copied_coordinates(
    structure: Structure, system: MolecularSystem, rows: Sequence[OutputRow]
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.uint8]]:
    r"""The output atoms of every copied row the source places, with the source coordinates and evidence they take."""
    source = structure.system
    source_names = source.text("atom", source.atom_symbol)
    names = system.text("atom", system.atom_symbol)
    placed = structure.coordinate_mask
    atoms: list[int] = []
    sources: list[int] = []
    for row, value in enumerate(rows):
        if value.source < 0:
            continue
        start, stop = int(source.component_atom_ptr[value.source]), int(source.component_atom_ptr[value.source + 1])
        available = {str(source_names[atom]): atom for atom in range(start, stop) if placed[atom]}
        for atom in range(int(system.component_atom_ptr[row]), int(system.component_atom_ptr[row + 1])):
            found = available.get(str(names[atom]))
            if found is not None:
                atoms.append(atom)
                sources.append(found)
    taken = np.array(sources, dtype=np.int64)
    return np.array(atoms, dtype=np.int64), structure.coordinates[taken], structure.coordinate_evidence[taken]


def _row_coordinates(target: Structure, slots: SlotMap) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    r"""The target's coordinates on the row-by-atom14 model axis, with their presence mask."""
    atom = slots.atom.reshape(-1, _ATOM14)
    mask = (atom >= 0) & target.coordinate_mask[np.maximum(atom, 0)]
    return np.where(mask[..., None], target.coordinates[np.maximum(atom, 0)], 0.0), mask


def _selection_masks(
    rows: Sequence[OutputRow],
    realization: _RealizedCandidate,
    structure: Structure | None,
    *,
    tokens: NDArray[np.int64],
    inpaint_sequence: PositionSelection | None,
    inpaint_structure: PositionSelection | None,
    provide_sequence: Sequence[SymbolicResidueSite],
    partial_diffusion: bool,
) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.bool_]]:
    r"""Apply sequence and structure inpainting selections to the realised token and motif masks."""
    copied = np.array([row.source >= 0 for row in rows])
    hidden_sequence = _selected_rows(structure, inpaint_sequence, "inpaint_sequence", realization.source_rows)
    hidden_structure = _selected_rows(structure, inpaint_structure, "inpaint_structure", realization.source_rows)
    visible = copied & ~_mask_of(hidden_sequence, len(rows))
    visible[[_symbolic_row(site, realization.placement_rows) for site in provide_sequence]] = True
    tokens = np.where(visible, tokens, TOKEN_INDEX["<mask>"])
    fixed = copied & ~_mask_of(hidden_structure, len(rows))
    motif = np.zeros(len(rows), dtype=bool) if partial_diffusion else fixed
    return tokens, visible, motif


def _condition_features(
    template: Template | None,
    structure: Structure | None,
    realization: _RealizedCandidate,
    *,
    secondary_structure: Tensor | None,
    block_adjacency: Tensor | None,
    secondary_structure_overrides: Sequence[RfDiffusionSecondaryStructure],
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    r"""Build template fold features, applying explicit secondary-structure and block adjacency overrides."""
    secondary, adjacency = _fold_features(template, structure, realization, dtype=dtype)
    if secondary_structure is not None:
        if secondary_structure.shape != (len(realization.rows), 4):
            fail("value_invalid", RequestRef("secondary_structure", str(tuple(secondary_structure.shape))))
        secondary = secondary_structure
    if block_adjacency is not None:
        if block_adjacency.shape != (len(realization.rows), len(realization.rows), 3):
            fail("value_invalid", RequestRef("block_adjacency", str(tuple(block_adjacency.shape))))
        adjacency = block_adjacency
    secondary = project_model_features(
        secondary, torch.ones_like(secondary, dtype=torch.bool), dtype=dtype, feature="RFdiffusion secondary structure"
    ).to(device)
    adjacency = project_model_features(
        adjacency, torch.ones_like(adjacency, dtype=torch.bool), dtype=dtype, feature="RFdiffusion block adjacency"
    ).to(device)
    if secondary_structure_overrides:
        secondary = secondary.clone()
        labels = torch.eye(4, device=device, dtype=dtype)
        for override in secondary_structure_overrides:
            selected = _residue_rows(override.targets, realization.source_rows, realization.placement_rows)
            secondary[selected] = labels[_LABELS[override.kind]]
    return secondary, adjacency


def _hotspot_mask(
    hotspot: Hotspot | None,
    realization: _RealizedCandidate,
    count: int,
    *,
    device: torch.device,
) -> Tensor:
    r"""Build the per-row hotspot mask from symbolic hotspot residues."""
    mask = torch.zeros(count, dtype=torch.bool, device=device)
    if hotspot is not None:
        mask[_endpoint_rows(hotspot.residues, realization.source_rows, realization.placement_rows)] = True
    return mask


def _require_backbone(rows: NDArray[np.int64], mask: NDArray[np.bool_]) -> None:
    r"""Every row the model reads as placed needs its N, CA and C: the frame it is diffused around."""
    missing = rows[~mask[rows, :3].all(axis=1)]
    if len(missing):
        fail(
            "prepare_unknown_feature",
            StructureRef(component=int(missing[0])),
            column="coordinates",
            atoms=("N", "CA", "C"),
        )


def _require_positional_source(structure: Structure | None, rows: Sequence[OutputRow]) -> None:
    r"""Partial diffusion diffuses the whole source: every row copies the source component at its own position."""
    if structure is None:
        fail("value_invalid", RequestRef("partial_diffusion", "without a source structure"))
    pointer = structure.system.instance_component_ptr
    expected = [
        component
        for instance, symbol in enumerate(_protein_instances(structure))
        if symbol is not None
        for component in range(int(pointer[instance]), int(pointer[instance + 1]))
    ]
    if [row.source for row in rows] != expected:
        fail("value_invalid", RequestRef("partial_diffusion", "source/output correspondence"))


def _selected_rows(
    structure: Structure | None,
    selection: PositionSelection | None,
    argument: str,
    source_rows: Mapping[ComponentRef, tuple[int, ...]],
) -> list[int]:
    r"""The output rows a source selection names; a position no row copies is ``request_invalid_positions``."""
    if selection is None:
        return []
    if structure is None:
        fail("request_invalid_positions", RequestRef(argument, "without a source structure"))
    allowed = np.zeros(len(structure.system.component_symbol), dtype=bool)
    allowed[structure.system.component_index(list(source_rows))] = True
    components = resolve_positions(structure, selection, allowed=allowed)
    return [row for reference in structure.system.component_refs(components) for row in source_rows[reference]]


def _symbolic_row(site: SymbolicResidueSite, placement_rows: Mapping[str, tuple[int, ...]]) -> int:
    r"""The row one symbolic residue names."""
    found = placement_rows.get(site.placement_id, ())
    if not -len(found) <= site.offset < len(found):
        fail("value_invalid", RequestRef(site.placement_id, str(site.offset)), length=len(found))
    return found[site.offset]


def _residue_rows(
    references: Sequence[ResidueEndpoint],
    source_rows: Mapping[ComponentRef, tuple[int, ...]],
    placement_rows: Mapping[str, tuple[int, ...]],
) -> list[int]:
    r"""The rows a residue-endpoint sequence names, in order and without repetition."""
    rows: list[int] = []
    for reference in references:
        if isinstance(reference, str):
            rows += list(placement_rows[reference])
        elif isinstance(reference, SymbolicResidueSite):
            rows.append(_symbolic_row(reference, placement_rows))
        else:
            found = source_rows.get(reference)
            if found is None:
                fail("request_invalid_positions", RequestRef("positions", str(reference)))
            rows += list(found)
    return list(dict.fromkeys(rows))


def _endpoint_rows(
    endpoints: Sequence[Endpoint],
    source_rows: Mapping[ComponentRef, tuple[int, ...]],
    placement_rows: Mapping[str, tuple[int, ...]],
) -> list[int]:
    r"""The rows an endpoint sequence names, atom endpoints read as their residue."""
    residues: list[ResidueEndpoint] = []
    for endpoint in endpoints:
        if isinstance(endpoint, AtomSite):
            residues.append(ComponentRef(endpoint.instance, endpoint.component))
        elif isinstance(endpoint, SymbolicAtomSite):
            residues.append(endpoint.residue)
        else:
            residues.append(endpoint)
    return _residue_rows(residues, source_rows, placement_rows)


def _residue_index(chain_index: NDArray[np.int64]) -> NDArray[np.int64]:
    r"""
    Return chain-separated residue indices: the row plus 200 per earlier chain so chains never neighbour in
    sequence.
    """
    return np.arange(len(chain_index), dtype=np.int64) + 200 * chain_index


def _cyclic_rows(
    bonds: Sequence[SymbolicBond], realization: _RealizedCandidate, placement: RfDiffusionPlacements
) -> NDArray[np.bool_]:
    r"""Per row, whether a requested bond closes its instance into a cycle (its first N to its last C)."""
    cyclic = np.zeros(len(realization.rows), dtype=bool)
    row_of = {reference: row for row, reference in enumerate(realization.references)}
    for bond in bonds:
        first, second = _bond_sites(
            bond, realization.references, realization.source_rows, realization.placement_map, placement
        )
        if first.instance != second.instance or {first.atom, second.atom} != {"N", "C"}:
            continue
        members = [row for row, reference in enumerate(realization.references) if reference.instance == first.instance]
        head, tail = (first, second) if first.atom == "N" else (second, first)
        head_row = row_of[ComponentRef(head.instance, head.component)]
        tail_row = row_of[ComponentRef(tail.instance, tail.component)]
        if head_row == members[0] and tail_row == members[-1]:
            cyclic[members] = True
    return cyclic


def _atom14_names(component_id: str) -> tuple[str | None, ...]:
    r"""Return the atom14 names of one component id, falling back to the unknown residue table."""
    return _ATOM14_TABLE.get(component_id, _UNKNOWN_ATOM14)


def _fold_features(
    template: Template | None,
    structure: Structure | None,
    realization: _RealizedCandidate,
    *,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Lower template secondary-structure labels and contact blocks onto the realized output rows."""
    count = len(realization.rows)
    labels = torch.full((count,), 3, dtype=torch.int64)
    block = torch.full((count, count), 2, dtype=torch.int64)
    if template is None:
        return F.one_hot(labels, 4).to(dtype=dtype), F.one_hot(block, 3).to(dtype=dtype)
    if structure is None:
        fail("value_invalid", RequestRef("templates", "without a molecular input"))
    resolved = _remap_alignments(template, structure, realization)
    frames = template_alignment_frames(resolved)
    frame_of_row = torch.full((count,), -1, dtype=torch.int64)
    placed: dict[int, Tensor] = {}
    chains: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    row_of = {
        (instance, reference.component): row
        for row, (instance, reference) in enumerate(zip(realization.instance_index, realization.references))
    }
    for alignment, frame in zip(resolved, frames, strict=True):
        if alignment.template_instance_id not in chains:
            chains[alignment.template_instance_id] = _template_chain(
                template, alignment.template_instance_id, dtype=dtype
            )
        coordinates, mask, chain_labels = chains[alignment.template_instance_id]
        for target_position, source_position in alignment.residue_pairs:
            if not bool(mask[source_position, :3].all()):
                fail("value_invalid", RequestRef("templates", f"position {source_position}"), reason="no N/CA/C")
            row = row_of[(alignment.target_instance_index, target_position)]
            placed[row] = coordinates[source_position]
            labels[row] = chain_labels[source_position]
            frame_of_row[row] = frame
    if not placed:
        fail("value_invalid", RequestRef("templates", "no covered output row"))
    return _fold_blocks(labels, block, frame_of_row, placed, realization.instance_index, dtype=dtype)


def _remap_alignments(
    template: Template, structure: Structure, realization: _RealizedCandidate
) -> tuple[ResolvedTemplateAlignment, ...]:
    r"""Remap source-resolved template alignments onto ``(placement, output_instance)`` row pairs."""
    pointer = structure.system.instance_component_ptr
    rows_of_component: dict[int, list[int]] = {}
    for row, value in enumerate(realization.rows):
        if value.source >= 0:
            rows_of_component.setdefault(value.source, []).append(row)
    remapped: list[ResolvedTemplateAlignment] = []
    for alignment in resolve_template(template, structure.system, monomer_types=(_PROTEIN,)):
        start = int(pointer[alignment.target_instance_index])
        placements: dict[tuple[str, int], list[tuple[int, int]]] = {}
        for target_position, source_position in alignment.residue_pairs:
            for row in rows_of_component.get(start + target_position, ()):
                key = (realization.rows[row].placement, realization.instance_index[row])
                placements.setdefault(key, []).append((realization.references[row].component, source_position))
        remapped += [
            ResolvedTemplateAlignment(alignment.template_instance_id, instance, tuple(sorted(set(pairs))))
            for (_placement, instance), pairs in placements.items()
        ]
    return tuple(remapped)


def _template_chain(template: Template, chain_id: str, *, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
    r"""Extract ``atom14`` coordinates, masks, and secondary-structure labels for one template chain."""
    chain = template.coordinates.chains[chain_id]
    count = len(chain.component_ids)
    calc_dtype = torch.promote_types(dtype, torch.float32)
    coordinates = torch.zeros((count, _ATOM14, 3), dtype=calc_dtype)
    mask = torch.zeros((count, _ATOM14), dtype=torch.bool)
    for position in range(count):
        values, present = template_atoms(chain, position, _atom14_names(chain.component_ids[position]))
        coordinates[position] = torch.from_numpy(values).to(dtype=calc_dtype)
        mask[position] = torch.from_numpy(present)
    labels = torch.full((count,), 2, dtype=torch.int64)
    observed = mask[:, :3].all(dim=-1)
    start = 0
    while start < count:
        if not bool(observed[start]):
            start += 1
            continue
        stop = start + 1
        while stop < count and bool(observed[stop]):
            stop += 1
        labels[start:stop] = rfdiffusion_secondary_structure(coordinates[start:stop, 1])
        start = stop
    return coordinates, mask, labels


def _fold_blocks(
    labels: Tensor,
    block: Tensor,
    frame_of_row: Tensor,
    placed: Mapping[int, Tensor],
    instance_index: Sequence[int],
    *,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""The fold features of the placed rows: virtual C-beta contacts within one frame, as blocks of equal labels."""
    count = len(instance_index)
    rows = torch.tensor(tuple(placed), dtype=torch.int64)
    coordinates = torch.stack(tuple(placed.values()))
    nitrogen, calpha, carbon = coordinates[:, :3].unbind(dim=1)
    cbeta = (
        -0.57910144 * torch.cross(calpha - nitrogen, carbon - calpha, dim=-1)
        + 0.5689693 * (calpha - nitrogen)
        - 0.5441217 * (carbon - calpha)
        + calpha
    )
    contacts = _cdist(cbeta, cbeta) < 6.0
    contacts.fill_diagonal_(False)
    same_frame = (frame_of_row[:, None] == frame_of_row[None, :]) & (frame_of_row[:, None] >= 0)
    mapped = torch.zeros((count, count), dtype=torch.bool)
    mapped[rows[:, None], rows[None, :]] = contacts
    mapped &= same_frame
    segments: list[tuple[int, int, int]] = []
    start = 0
    for index in range(1, count + 1):
        if (
            index == count
            or labels[index] != labels[start]
            or instance_index[index] != instance_index[start]
            or frame_of_row[index] != frame_of_row[start]
        ):
            segments.append((int(labels[start]), start, index))
            start = index
    block.zero_()
    for position, (left_label, left_start, left_stop) in enumerate(segments):
        if left_label in (2, 3):
            continue
        for right_label, right_start, right_stop in segments[position + 1 :]:
            if right_label in (2, 3) or not bool(same_frame[left_start, right_start]):
                continue
            if bool(mapped[left_start:left_stop, right_start:right_stop].any()):
                block[left_start:left_stop, right_start:right_stop] = 1
                block[right_start:right_stop, left_start:left_stop] = 1
    determined = labels != 3
    block.masked_fill_(~(determined[:, None] & determined[None, :] & same_frame), 2)
    return F.one_hot(labels, 4).to(dtype=dtype), F.one_hot(block, 3).to(dtype=dtype)


def _lower_potentials(
    potentials: Sequence[Potential],
    structure: Structure | None,
    realization: _RealizedCandidate,
    slots: SlotMap,
    coordinates: Tensor,
    motif_mask: Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> RfDiffusionPotentialInput:
    r"""Lower symbolic guidance potentials into a numeric program over the ``atom14`` model axis."""
    atom = slots.atom.reshape(-1, _ATOM14)
    source_rows, placement_rows = realization.source_rows, realization.placement_rows
    program = _PotentialProgram(dtype=dtype, device=device)
    frame_row = _frame_row(coordinates, motif_mask)
    if frame_row is not None:
        frame_center = coordinates[frame_row, 1]
        frame_rotation = rotation_from_two_vectors(
            coordinates[frame_row, 2] - frame_center, coordinates[frame_row, 0] - frame_center, eps=0
        )
        program.frame(frame_row * _ATOM14)

    def internal(row: int, atom_name: str) -> int:
        names = _atom14_names(realization.component_ids[row])
        if atom_name not in names or int(atom[row, names.index(atom_name)]) < 0:
            fail("value_invalid", RequestRef("potentials", f"{atom_name} at row {row}"), reason="no such atom")
        return program.point(row * _ATOM14 + names.index(atom_name), torch.zeros(3, dtype=dtype, device=device))

    def external(site: AtomSite) -> int:
        if structure is None:
            fail("value_invalid", RequestRef("potentials", str(site)), reason="no source structure")
        if frame_row is None:
            fail("model_capacity", RequestRef("potentials", str(site)), reason="no nondegenerate motif frame")
        found = int(structure.system.atom_index([site])[0])
        if found < 0 or not bool(structure.coordinate_mask[found]):
            fail("value_invalid", RequestRef("potentials", str(site)), reason="no observed coordinates")
        value = project_model_coordinates(
            torch.from_numpy(structure.coordinates[found]),
            torch.ones((), dtype=torch.bool),
            dtype=dtype,
            feature="RFdiffusion external potential point",
        ).to(device)
        return program.point(-1, (value - frame_center) @ frame_rotation)

    def atom_points(site: AtomSite | SymbolicAtomSite) -> list[int]:
        if isinstance(site, SymbolicAtomSite):
            return [internal(_symbolic_row(site.residue, placement_rows), site.atom_id)]
        found = source_rows.get(ComponentRef(site.instance, site.component), ())
        return [internal(row, site.atom) for row in found] if found else [external(site)]

    def residue_points(references: Sequence[ResidueEndpoint]) -> list[int]:
        return [internal(row, "CA") for row in _residue_rows(references, source_rows, placement_rows)]

    for potential in potentials:
        if isinstance(potential, RfDiffusionCoordination):
            program.coordination(residue_points(potential.side_a), residue_points(potential.side_b), potential)
        elif isinstance(potential, RfDiffusionFlatBottomRadialPotential):
            program.radius(residue_points(potential.targets), potential)
        else:
            substrate = [point for site in potential.substrate_atoms for point in atom_points(site)]
            program.substrate(residue_points(potential.residues), substrate, potential)
    return program.lower()


def _frame_row(coordinates: Tensor, motif_mask: Tensor) -> int | None:
    r"""The first motif row whose N, CA and C span a nondegenerate frame."""
    for row in range(coordinates.shape[0]):
        if not bool(motif_mask[row]):
            continue
        normal = torch.cross(
            coordinates[row, 2] - coordinates[row, 1], coordinates[row, 0] - coordinates[row, 1], dim=-1
        )
        if torch.linalg.vector_norm(normal) > 0:
            return row
    return None


@dataclass(frozen=True)
class RfDiffusionPlacements:
    r"""Declare generated and copied segments for RFdiffusion output chains."""

    placements: PlacementSpec
    receptor_groups: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RfDiffusionCoordination:
    r"""Apply a smooth coordination-number potential between residue C-alpha sets."""

    side_a: tuple[ResidueEndpoint, ...]
    side_b: tuple[ResidueEndpoint, ...]
    center_angstrom: float
    scale_angstrom: float
    direction: Literal["maximize", "minimize"]
    weight: float = 1.0


@dataclass(frozen=True)
class RfDiffusionFlatBottomRadialPotential:
    r"""
    Apply a flat-bottom radial compactness potential to selected RFdiffusion residues.

    Each distance from the selected CA centroid is bounded below by ``radius_threshold_angstrom`` before the
    root-mean-square reduction. Guidance subtracts this value times ``weight``.
    """

    targets: tuple[ResidueEndpoint, ...]
    radius_threshold_angstrom: float = 15.0
    weight: float = 1.0


@dataclass(frozen=True)
class RfDiffusionSubstrateInteraction:
    r"""
    Apply attraction and short-range repulsion to substrate atoms.

    ``nearest_only_repulsion=False`` evaluates repulsion over every residue--substrate atom pair.
    """

    residues: tuple[ResidueEndpoint, ...]
    substrate_atoms: tuple[AtomSite | SymbolicAtomSite, ...]
    center_angstrom: float = 2.0
    scale_angstrom: float = 8.0
    attraction_strength: float = 1.0
    repulsion_slope: float = 2.0
    repulsion_cutoff_angstrom: float = 5.0
    nearest_only_repulsion: bool = True
    weight: float = 1.0


@dataclass(frozen=True)
class RfDiffusionPointGroupSymmetry:
    r"""Apply one supported point group to the complete realized output."""

    kind: Literal["cyclic", "dihedral", "t3", "tetrahedral", "octahedral", "icosahedral"]
    order: int | None = None


@dataclass(frozen=True)
class RfDiffusionSecondaryStructure:
    r"""Assign one secondary-structure label to selected residues."""

    targets: tuple[ResidueEndpoint, ...]
    kind: Literal["helix", "strand", "loop", "masked"]


#: One guidance potential of the family.
Potential = RfDiffusionCoordination | RfDiffusionFlatBottomRadialPotential | RfDiffusionSubstrateInteraction


@dataclass(frozen=True)
class OutputRow:
    r"""One output residue recording its group, placement, source component (``-1`` generated), and offset."""

    group: str
    placement: str
    source: int
    offset: int


@dataclass(frozen=True)
class _RealizedCandidate:
    r"""Realized output rows, target structure, provenance records, and lowering index maps."""

    rows: tuple[OutputRow, ...]
    target: Structure
    records: Records
    references: tuple[ComponentRef, ...]
    instance_index: tuple[int, ...]
    placement_map: PlacementMap
    source_rows: Mapping[ComponentRef, tuple[int, ...]]
    placement_rows: Mapping[str, tuple[int, ...]]
    component_ids: tuple[str, ...]


class _PotentialProgram:
    r"""The flat guidance program the Model consumes: its points, their frame and per potential its groups."""

    def __init__(self, *, dtype: torch.dtype, device: torch.device) -> None:
        self.dtype, self.device = dtype, device
        self.point_atom_index: list[int] = []
        self.point_local_coordinates: list[Tensor] = []
        self.frame_atom_index = torch.full((3,), -1, dtype=torch.int64, device=device)
        self.coordination_point_index: list[int] = []
        self.coordination_ptr = [0]
        self.coordination_center: list[float] = []
        self.coordination_scale: list[float] = []
        self.coordination_weight: list[float] = []
        self.radius_point_index: list[int] = []
        self.radius_ptr = [0]
        self.radius_threshold: list[float] = []
        self.radius_weight: list[float] = []
        self.substrate_point_index: list[int] = []
        self.substrate_ptr = [0]
        self.substrate_parameters: list[tuple[float, float, float, float, float, float]] = []
        self.substrate_nearest_only: list[bool] = []

    def frame(self, first_slot: int) -> None:
        r"""The N, CA and C points of the frame every external point is expressed in."""
        self.frame_atom_index = torch.tensor(
            [first_slot, first_slot + 1, first_slot + 2], dtype=torch.int64, device=self.device
        )

    def point(self, atom_index: int, local: Tensor) -> int:
        self.point_atom_index.append(atom_index)
        self.point_local_coordinates.append(local)
        return len(self.point_atom_index) - 1

    def coordination(self, left: Sequence[int], right: Sequence[int], potential: RfDiffusionCoordination) -> None:
        for side in (left, right):
            self.coordination_point_index += list(side)
            self.coordination_ptr.append(len(self.coordination_point_index))
        self.coordination_center.append(potential.center_angstrom)
        self.coordination_scale.append(potential.scale_angstrom)
        weight = potential.weight
        self.coordination_weight.append(weight if potential.direction == "maximize" else -weight)

    def radius(self, selected: Sequence[int], potential: RfDiffusionFlatBottomRadialPotential) -> None:
        self.radius_point_index += list(selected)
        self.radius_ptr.append(len(self.radius_point_index))
        self.radius_threshold.append(potential.radius_threshold_angstrom)
        self.radius_weight.append(potential.weight)

    def substrate(
        self, residues: Sequence[int], substrate: Sequence[int], potential: RfDiffusionSubstrateInteraction
    ) -> None:
        for side in (residues, substrate):
            self.substrate_point_index += list(side)
            self.substrate_ptr.append(len(self.substrate_point_index))
        self.substrate_parameters.append(
            (
                potential.center_angstrom,
                potential.scale_angstrom,
                potential.attraction_strength,
                potential.repulsion_slope,
                potential.repulsion_cutoff_angstrom,
                potential.weight,
            )
        )
        self.substrate_nearest_only.append(potential.nearest_only_repulsion)

    def lower(self) -> RfDiffusionPotentialInput:
        r"""Lower the potential program to numeric model input."""
        local_coordinates = (
            torch.stack(tuple(self.point_local_coordinates))
            if self.point_local_coordinates
            else torch.empty((0, 3), dtype=self.dtype, device=self.device)
        )

        def integer(values: Sequence[int]) -> Tensor:
            return torch.tensor(list(values), dtype=torch.int64, device=self.device)

        def real(values: Sequence[object], shape: tuple[int, ...] | None = None) -> Tensor:
            items = list(values)
            tensor = torch.tensor(items, dtype=self.dtype, device=self.device)
            if not bool(torch.isfinite(tensor).all()):
                raw = torch.tensor(items, dtype=torch.float64)
                if bool(torch.isfinite(raw).all()):
                    fail(
                        "model_numeric",
                        RequestRef("RFdiffusion potential parameters", "not representable in the requested dtype"),
                    )
                fail("value_invalid", RequestRef("RFdiffusion potential parameters", "active values are not finite"))
            return tensor if shape is None or tensor.numel() else tensor.reshape(shape)

        nearest_only = torch.tensor(self.substrate_nearest_only, dtype=torch.bool, device=self.device)
        return RfDiffusionPotentialInput(  # type: ignore[call-arg]
            point_atom_index=integer(self.point_atom_index),
            point_local_coordinates=local_coordinates,
            frame_atom_index=self.frame_atom_index,
            coordination_point_index=integer(self.coordination_point_index),
            coordination_ptr=integer(self.coordination_ptr),
            coordination_center=real(self.coordination_center),
            coordination_scale=real(self.coordination_scale),
            coordination_weight=real(self.coordination_weight),
            radius_point_index=integer(self.radius_point_index),
            radius_ptr=integer(self.radius_ptr),
            radius_threshold=real(self.radius_threshold),
            radius_weight=real(self.radius_weight),
            substrate_point_index=integer(self.substrate_point_index),
            substrate_ptr=integer(self.substrate_ptr),
            substrate_parameters=real(self.substrate_parameters, (0, 6)),
            substrate_nearest_only=nearest_only,
            batch_size=[],
        )
