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

r"""Input preparation for RFdiffusion3."""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Literal, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.construction import (
    INHERITED_COLUMNS,
    InheritedEdges,
    Molecule,
    PolymerSequence,
    Recipe,
    RecipeBond,
    build_system,
)
from ...chemistry.definitions import ComponentLibrary, configured_library
from ...data.molecular import (
    AtomSite,
    BondKind,
    BondOrigin,
    ComponentRef,
    EntityType,
    MolecularSystem,
    MonomerType,
    Transforms,
)
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.tokenization import (
    CLASS_MONOMER,
    TOKEN_INDEX,
    TOKENS,
    Encoding,
    TokenLayout,
    token_classes,
)
from ...errors import RequestRef, StructureRef, fail
from ...functions.symmetry import (
    symmetry_rotation_tensor,
    symmetry_units,
)
from ...provenance import Records, known
from ...templates import Template
from ..base import Model, Processor
from ..conditions import (
    ExistingSpan,
    GeneratedSegment,
    Hotspot,
    PlacementMap,
    PlacementSpec,
    PlacementValue,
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
    symmetry_rotations,
)
from ..processing import project_model_coordinates
from .config import RfDiffusion3ProcessorConfig
from .model import RfDiffusion3Input, RfDiffusion3Model

_PROTEIN = MonomerType.PROTEIN

#: The component every generated row is built from; its canonical class is protein ``X``.
_GENERATED_COMPONENT = "UNK"

#: Common residue aliases mapped onto shared canonical amino-acid slot layouts.
_RESIDUE_ALIASES: dict[str, str] = {
    "MSE": "MET",
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "CYX": "CYS",
    "SEC": "CYS",
    "MSK": "ALA",
}


_PROTEIN_ASSOCIATION_SLOTS: dict[str, tuple[str | None, ...]] = {
    "CYS": ("N", "CA", "C", "O", "CB", None, "SG", None, None, None, None, None, None, None),
    "ASP": ("N", "CA", "C", "O", "CB", "CG", "OD1", None, "OD2", None, None, None, None, None),
    "GLU": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", None, "OE2", None, None, None, None),
    "SER": ("N", "CA", "C", "O", "CB", "OG", None, None, None, None, None, None, None, None),
    "ASN": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", None, None, None, None, None, None),
    "GLN": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2", None, None, None, None, None),
    "TRP": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "HIS": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2", None, None, None, None),
    "TYR": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", None, None),
    "PHE": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", None, None, None),
    "THR": ("N", "CA", "C", "O", "CB", "OG1", "CG2", None, None, None, None, None, None, None),
    "LEU": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", None, None, None, None, None, None),
    "VAL": ("N", "CA", "C", "O", "CB", "CG1", "CG2", None, None, None, None, None, None, None),
    "ILE": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1", None, None, None, None, None, None),
    "MET": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE", None, None, None, None, None, None),
    "LYS": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", None, None, None, None, None),
    "ARG": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", None, None, None),
    "PRO": ("N", "CA", "C", "O", "CB", "CG", "CD", None, None, None, None, None, None, None),
    "ALA": ("N", "CA", "C", "O", "CB", None, None, None, None, None, None, None, None, None),
    "GLY": ("N", "CA", "C", "O", None, None, None, None, None, None, None, None, None, None),
    "UNK": ("N", "CA", "C", "O", "CB", None, None, None, None, None, None, None, None, None),
    "MSK": ("N", "CA", "C", "O", "CB", None, None, None, None, None, None, None, None, None),
}


def _build_residue_slots() -> dict[str, tuple[str | None, ...]]:
    r"""Build component slot names from the upstream dense protein association scheme."""
    table: dict[str, tuple[str | None, ...]] = dict(_PROTEIN_ASSOCIATION_SLOTS)
    for alias, target in _RESIDUE_ALIASES.items():
        table[alias] = table[target]
    return table


RFDIFFUSION3_RESIDUE_SLOTS = _build_residue_slots()
_ATOM14_SLOTS = len(RFDIFFUSION3_RESIDUE_SLOTS["ALA"])
_ATOM14_POSITION_NAMES: tuple[str, ...] = (
    "N",
    "CA",
    "C",
    "O",
    "CB",
    *(f"V{index}" for index in range(_ATOM14_SLOTS - 5)),
)

_RNA = MonomerType.RNA
_DNA = MonomerType.DNA
RFDIFFUSION3_LAYOUT = LayoutTable(
    family="rfdiffusion3",
    monomer_types={_PROTEIN: 0, _RNA: 1, _DNA: 2},
    residue_slots=RFDIFFUSION3_RESIDUE_SLOTS,
    monomer_slots={
        _PROTEIN: RFDIFFUSION3_RESIDUE_SLOTS[_GENERATED_COMPONENT],
        _RNA: None,  # type: ignore[dict-item]
        _DNA: None,  # type: ignore[dict-item]
        MonomerType(0): None,  # type: ignore[dict-item]
    },
    hydrogens="exclude",
    per_atom_components="nonstandard",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA", _RNA: "C4'", _DNA: "C4'"},
    frame_atoms={_PROTEIN: ("N", "CA", "C"), _RNA: ("C1'", "C3'", "C4'"), _DNA: ("C1'", "C3'", "C4'")},
    representative={},
    representative_default={},
)

RFDIFFUSION3_GATING = GatingPolicy(
    refuse_undetermined_in_slots=False,
    refuse_unknown_kind_in_slots=False,
    refuse_incomplete_topology_in_slots=False,
    refuse_valence_excess=False,
)

_POLAR = frozenset({"SER", "THR", "ASN", "GLN", "TYR", "CYS", "HIS", "LYS", "ARG", "ASP", "GLU"})
_CA_REPRESENTATIVE = frozenset({"GLY", "UNK", "MSK"})
_LENGTH_DRAWS = 100000


class RfDiffusion3Processor(Processor):
    r"""
    Prepare one biomolecular target and placement for RFdiffusion3.

    The processor realises the requested placement, derives the atom14 and token feature tensors,
    and records motif, inpainting, sequence-visibility, partial-diffusion, and symmetry controls.

    Args:
        config: Processor feature-configuration. Defaults to a new
            [`RfDiffusion3ProcessorConfig`][ofoldx.models.rfdiffusion3.RfDiffusion3ProcessorConfig].
        device: Device of newly created tensors. ``None`` selects CPU.
        dtype: Floating-point dtype of newly created tensors. ``None`` selects ``torch.float32``.
        seed: Optional non-negative reference-conformer embedding seed overriding the configuration.

    Notes:
        The processor prepares all-atom targets over proteins, RNA, DNA, ligands, atomized
        components, and mixed systems. Templates, secondary structure, block adjacency,
        secondary-structure overrides, and guidance potentials are not used by upstream
        RFdiffusion3 and are explicitly rejected; hotspots, cyclic-chain positional encoding,
        pLDDT enhancement, non-loopy conditioning, unindexed guideposts, and motif breakpoints
        are lowered to canonical atom/token features.

        Non-standard polymer components and non-polymer components are tokenized per atom.
        Reference conformers for visible non-protein sequence atoms come from the shared
        conformer cache, with deterministic embedding of missing conformers from the
        processor ``seed``. Token-bond features include only known covalent edges.

        Prepared features are dense batch-one tensors with a leading example axis ``B = 1``:
        atom features start with ``(B, L)``, token features start with ``(B, I)``, and
        ``noisy_coordinates`` has shape ``(B, D, L, 3)`` with ``D = 1``.
    """

    config_class = RfDiffusion3ProcessorConfig
    config: RfDiffusion3ProcessorConfig

    def __init__(
        self,
        config: RfDiffusion3ProcessorConfig | None = None,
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
        model: RfDiffusion3Model,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Construct a processor whose feature layout matches ``model``.

        Args:
            model: RFdiffusion3 model to match.
            device: Device of prepared tensors. ``None`` selects CPU.
            dtype: Floating-point dtype of prepared tensors. ``None`` selects ``torch.float32``.

        Returns:
            A processor validated against the model feature configuration.
        """
        if not isinstance(model, RfDiffusion3Model):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        atom_features = model.config.token_initializer.atom_features
        config = cls.config_class(
            atom_name_vocab_size=atom_features["reference_atom_name_characters"] // 4,
            element_vocab_size=atom_features["reference_elements"],
            rasa_bins=atom_features["reference_atomwise_rasa"],
        )
        processor = cls(config, device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    @property
    def seed(self) -> int:
        r"""Seed used to embed missing reference conformers."""
        return self.config.seed

    @seed.setter
    def seed(self, seed: int) -> None:
        self.config.seed = seed

    def validate_model_input_layout(self, model: Model) -> None:
        r"""
        Require ``model`` and this processor to agree on the feature layout.

        Args:
            model: Model whose input feature channels are checked.

        Raises:
            InvalidRequestError: ``value_invalid`` when the model is not RFdiffusion3 or its
                token/atom feature names or channel widths differ from this processor.
        """
        if not isinstance(model, RfDiffusion3Model):
            fail("value_invalid", RequestRef("model", type(model).__name__))
        features = cast(RfDiffusion3Model, model).config.token_initializer
        if features.atom_features != self.config.atom_feature_widths:
            fail(
                "value_invalid",
                RequestRef("atom_features", str(sorted(features.atom_features.items()))),
                expected=self.config.atom_feature_widths,
            )
        if features.token_features != self.config.token_feature_widths:
            fail(
                "value_invalid",
                RequestRef("token_features", str(sorted(features.token_features.items()))),
                expected=self.config.token_feature_widths,
            )

    def prepare_input(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: RfDiffusion3Placements | None = None,
        templates: Sequence[Template] = (),
        secondary_structure: Tensor | None = None,
        block_adjacency: Tensor | None = None,
        secondary_structure_overrides: Sequence[RfDiffusion3SecondaryStructure] = (),
        hotspot: Hotspot | None = None,
        inpaint_sequence: PositionSelection | None = None,
        inpaint_structure: PositionSelection | None = None,
        provide_sequence: Sequence[SymbolicResidueSite] = (),
        symmetry: RfDiffusion3PointGroupSymmetry | None = None,
        potentials: Sequence[Potential] = (),
        bonds: Sequence[SymbolicBond] = (),
        length: tuple[int, int] | None = None,
        partial_diffusion: bool = False,
        timestep: float | None = None,
        partial_t: float | None = None,
        cyclic_chains: Sequence[str] | None = None,
        plddt_enhanced: bool = False,
        is_non_loopy: bool | None = None,
        unindex: PositionSelection | Sequence[object] | str | None = None,
        unindex_breaks: Sequence[bool] | None = None,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[RfDiffusion3Input]:
        r"""
        Prepare model features from one target and placement.

        Args:
            structure: Target structure, polymer sequence input, path, or ``None`` for generation without
                a source when ``placement`` declares every output segment.
            placement: Placement declarations for generated and copied output segments.
            templates: Unsupported; non-empty values are rejected with ``model_capacity`` (more than one
                with ``value_invalid``).
            secondary_structure: Unsupported; a provided value is rejected with ``model_capacity``.
            block_adjacency: Unsupported; a provided value is rejected with ``model_capacity``.
            secondary_structure_overrides: Unsupported; non-empty values are rejected with ``model_capacity``.
            hotspot: Optional residue hotspot labels lowered to atom-level hotspot features.
            inpaint_sequence: Source positions whose residue identities are hidden.
            inpaint_structure: Source positions whose coordinates are regenerated.
            provide_sequence: Output rows whose sequence identity is visible under partial diffusion.
            symmetry: Optional point-group symmetry declaration.
            potentials: Unsupported; non-empty values are rejected with ``model_capacity``.
            bonds: Covalent bonds declared between output rows.
            length: Optional inclusive bounds on non-receptor output row count.
            partial_diffusion: Whether every output row is diffused from source coordinates.
            timestep: Diffusion timestep stored on the prepared features.
            library: Component definitions used to build structures from sequences.
            generator: Optional NumPy generator used for variable segment lengths.

        Returns:
            Prepared input features and their molecular correspondence.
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
            partial_t=partial_t,
            cyclic_chains=cyclic_chains,
            plddt_enhanced=plddt_enhanced,
            is_non_loopy=is_non_loopy,
            unindex=unindex,
            unindex_breaks=unindex_breaks,
            library=library,
            generator=generator,
        )[0]

    def realize(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: RfDiffusion3Placements | None = None,
        templates: Sequence[Template] = (),
        secondary_structure: Tensor | None = None,
        block_adjacency: Tensor | None = None,
        secondary_structure_overrides: Sequence[RfDiffusion3SecondaryStructure] = (),
        hotspot: Hotspot | None = None,
        inpaint_sequence: PositionSelection | None = None,
        inpaint_structure: PositionSelection | None = None,
        provide_sequence: Sequence[SymbolicResidueSite] = (),
        symmetry: RfDiffusion3PointGroupSymmetry | None = None,
        potentials: Sequence[Potential] = (),
        bonds: Sequence[SymbolicBond] = (),
        length: tuple[int, int] | None = None,
        partial_diffusion: bool = False,
        timestep: float | None = None,
        partial_t: float | None = None,
        cyclic_chains: Sequence[str] | None = None,
        plddt_enhanced: bool = False,
        is_non_loopy: bool | None = None,
        unindex: PositionSelection | Sequence[object] | str | None = None,
        unindex_breaks: Sequence[bool] | None = None,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> tuple[PreparedInput[RfDiffusion3Input], PlacementMap]:
        r"""
        Realise one candidate and lower its resolved target onto RFdiffusion3 features.

        Args:
            structure: Target structure, polymer sequence input, path, or ``None`` for generation without
                a source.
            placement: Placement declarations for generated and copied output segments.
            templates: Unsupported; non-empty values are rejected with ``model_capacity``.
            secondary_structure: Unsupported; a provided value is rejected with ``model_capacity``.
            block_adjacency: Unsupported; a provided value is rejected with ``model_capacity``.
            secondary_structure_overrides: Unsupported; non-empty values are rejected with ``model_capacity``.
            hotspot: Optional residue hotspot labels lowered to atom-level hotspot features.
            inpaint_sequence: Source positions whose residue identities are hidden.
            inpaint_structure: Source positions whose coordinates are regenerated.
            provide_sequence: Output rows whose sequence identity is visible under partial diffusion.
            symmetry: Optional point-group symmetry declaration.
            potentials: Unsupported; non-empty values are rejected with ``model_capacity``.
            bonds: Covalent bonds declared between output rows.
            length: Optional inclusive bounds on non-receptor output row count.
            partial_diffusion: Whether every output row is diffused from source coordinates.
            timestep: Diffusion timestep stored on the prepared features.
            library: Component definitions used to build structures from sequences.
            generator: Optional NumPy generator used for variable segment lengths.

        Returns:
            The prepared input and the realised placement map.
        """
        sequence_input = isinstance(structure, (PolymerSequence, Sequence, str, PathLike))
        if sequence_input:
            from ...pipelines.input import resolve_polymer_input

            assert structure is not None
            structure = resolve_polymer_input(structure, library=library)
        if structure is not None and not isinstance(structure, Structure):
            fail("value_invalid", RequestRef("structure", type(structure).__name__))
        if structure is not None:
            _require_nonempty_structure(structure)
        if timestep is None:
            timestep = float(self.config.timestep)
        else:
            timestep = float(timestep)
        if timestep < 0:
            fail("value_invalid", RequestRef("timestep", str(timestep)), minimum=0.0)
        if partial_t is not None:
            partial_t = float(partial_t)
            if partial_t < 0:
                fail("value_invalid", RequestRef("partial_t", str(partial_t)), minimum=0.0)
            partial_diffusion = True
        elif partial_diffusion:
            partial_t = timestep
        cyclic_list = [] if cyclic_chains is None else [str(chain) for chain in cyclic_chains]
        if len(set(cyclic_list)) != len(cyclic_list):
            fail("value_invalid", RequestRef("cyclic_chains", str(cyclic_list)), reason="duplicate chain id")
        if len(cyclic_list) > 1:
            fail("value_invalid", RequestRef("cyclic_chains", str(cyclic_list)), expected="at most one chain")
        if cyclic_list and (partial_diffusion or symmetry is not None):
            fail(
                "value_invalid",
                RequestRef("cyclic_chains", str(cyclic_list)),
                reason="cyclic chains do not support partial diffusion or symmetry",
            )
        template_values = tuple(templates)
        if len(template_values) > 1:
            fail("value_invalid", RequestRef("templates", str(len(template_values))), expected=1)
        if template_values:
            fail(
                "model_capacity",
                RequestRef("templates", str(len(template_values))),
                reason="structural template conditioning is not represented",
            )
        if secondary_structure is not None:
            fail(
                "model_capacity",
                RequestRef("secondary_structure", "provided"),
                reason="fold features are not represented",
            )
        if block_adjacency is not None:
            fail(
                "model_capacity",
                RequestRef("block_adjacency", "provided"),
                reason="fold features are not represented",
            )
        if secondary_structure_overrides:
            fail(
                "model_capacity",
                RequestRef("secondary_structure_overrides", str(len(secondary_structure_overrides))),
                reason="secondary structure overrides are not represented",
            )
        if potentials:
            fail(
                "model_capacity",
                RequestRef("potentials", str(len(potentials))),
                reason="guidance potentials are not represented",
            )
        if provide_sequence and not partial_diffusion:
            fail("value_invalid", RequestRef("provide_sequence", "without partial_diffusion"))
        if placement is None:
            placement = _default_placement_for_structure(structure)
        if placement is None:
            fail("value_invalid", RequestRef("placement", "None"), reason="no protein input defines one")

        rotations = symmetry_rotations(symmetry)
        if unindex is not None and rotations:
            fail(
                "value_invalid",
                RequestRef("unindex", "symmetry"),
                reason="unindexed guideposts do not support symmetry placement",
            )
        realization = _realize(
            structure,
            placement,
            rotations,
            bonds=tuple(bonds),
            length=length,
            library=library,
            generator=generator,
            unindex=unindex,
            unindex_breaks=unindex_breaks,
        )
        rows, target = realization.rows, realization.target
        hotspot_rows: list[int] = []
        if hotspot is not None:
            hotspot_rows = _endpoint_rows(hotspot.residues, realization.source_rows, realization.placement_rows)
        system = target.system
        if partial_diffusion:
            _require_positional_source(structure, rows)

        layout = token_layout(system, RFDIFFUSION3_LAYOUT)
        slots = slot_map(system, layout, RFDIFFUSION3_LAYOUT)
        accepted = gate(target, slots, RFDIFFUSION3_GATING)
        reference_coordinates, reference_charges, reference_sources, reference_records = reference_conformer_features(
            target,
            slots,
            embed=missing_reference(system),
            seed=self.seed,
        )
        _tokens, losses = model_tokens(system, layout)
        copied = np.array([row.source >= 0 for row in rows])
        hidden_sequence = _selected_rows(structure, inpaint_sequence, "inpaint_sequence", realization.source_rows)
        hidden_structure = _selected_rows(structure, inpaint_structure, "inpaint_structure", realization.source_rows)
        visible = copied & ~_mask_of(hidden_sequence, len(rows))
        visible[[_symbolic_row(site, realization.placement_rows) for site in provide_sequence]] = True
        _coordinates, coordinate_mask = _row_coordinates(target, slots)
        fixed = copied & ~_mask_of(hidden_structure, len(rows))
        motif = np.zeros(len(rows), dtype=bool) if partial_diffusion else fixed
        _require_backbone(
            system, layout, slots, coordinate_mask, np.flatnonzero(copied if partial_diffusion else motif)
        )
        scope = RegenerationScope.components(system, np.flatnonzero(~motif))
        units = symmetry_units(len(rows), rotations)
        features = self._features(
            realization,
            slots,
            layout,
            reference_coordinates=reference_coordinates,
            reference_charges=reference_charges,
            reference_sources=reference_sources,
            visible=visible,
            motif=motif,
            partial_diffusion=partial_diffusion,
            timestep=timestep,
            partial_t_value=partial_t,
            cyclic_chains=cyclic_list,
            hotspot_rows=hotspot_rows,
            rotations=rotations,
            symmetry_units=units,
            plddt_enhanced=plddt_enhanced,
            is_non_loopy=is_non_loopy,
        )
        records = Records.concat(
            (
                realization.records,
                component_records("encoding_loss", losses.component),
                accepted,
                reference_records,
            )
        )
        component_atom_ptr = np.asarray(system.component_atom_ptr, dtype=np.int64)
        slot_component = np.full(len(slots.atom), -1, dtype=np.int64)
        bound_slots = slots.atom >= 0
        slot_component[bound_slots] = np.searchsorted(component_atom_ptr, slots.atom[bound_slots], side="right") - 1
        conformers = np.zeros(len(system.component_symbol), dtype=np.uint8)
        if bool(bound_slots.any()):
            conformers[slot_component[bound_slots]] = reference_sources[bound_slots]
        record = PreparationRecord(records, conformers)
        return (
            PreparedInput(
                features,
                PreparationContext(target, slots, scope, record, spec=self.preparation_spec),
            ),
            realization.placement_map,
        )

    def _features(
        self,
        realization: _Realization,
        slots: SlotMap,
        layout: TokenLayout,
        *,
        reference_coordinates: NDArray[np.float64],
        reference_charges: NDArray[np.int8],
        reference_sources: NDArray[np.uint8],
        visible: NDArray[np.bool_],
        motif: NDArray[np.bool_],
        partial_diffusion: bool,
        timestep: float,
        partial_t_value: float | None,
        cyclic_chains: Sequence[str],
        hotspot_rows: Sequence[int],
        rotations: Sequence[Tensor],
        symmetry_units: int,
        plddt_enhanced: bool = False,
        is_non_loopy: bool | None = None,
    ) -> RfDiffusion3Input:
        r"""Lower a realised all-atom target onto the canonical RFdiffusion3 feature schema."""
        target = realization.target
        system = target.system
        arrays = system.arrays()
        device, dtype = self.device, self.dtype
        token_component = layout.token_component.astype(np.int64)
        num_tokens = len(token_component)
        length = len(slots.atom)
        component_names = [str(value) for value in system.text("component", arrays["component_symbol"]).tolist()]
        atom_names_all = system.reference_atom_names().astype(str).tolist()
        atomic_numbers = np.asarray(arrays["atomic_number"], dtype=np.int64).reshape(-1)
        atom_symbols_all = system.text("atom", arrays["atom_symbol"]).astype(str).tolist()
        slot_token = np.asarray(slots.token, dtype=np.int64)
        bound = slots.atom >= 0
        safe = np.maximum(slots.atom, 0)
        atom_to_token = slot_token.copy()
        visible_rows = np.asarray(visible, dtype=bool)
        motif_rows = np.asarray(motif, dtype=bool)
        row_unindexed = np.array([value.unindexed for value in realization.rows], dtype=bool)
        row_breakpoint = np.array([value.breakpoint for value in realization.rows], dtype=bool)
        token_visible = (
            visible_rows[np.clip(token_component, 0, max(len(visible_rows) - 1, 0))]
            if len(visible_rows)
            else np.ones(num_tokens, dtype=bool)
        )
        token_motif = (
            motif_rows[np.clip(token_component, 0, max(len(motif_rows) - 1, 0))]
            if len(motif_rows)
            else np.zeros(num_tokens, dtype=bool)
        )
        bound_observed = np.zeros(length, dtype=bool)
        bound_observed[bound] = target.coordinate_mask[safe[bound]]
        raw_coordinate_values = np.zeros((length, 3), dtype=np.float64)
        raw_coordinate_values[bound_observed] = target.coordinates[safe[bound_observed]]
        raw_coordinate_values = np.nan_to_num(raw_coordinate_values, nan=0.0, posinf=0.0, neginf=0.0)
        # Reference conformers are centred once per molecular component.
        reference_valid_full = bound & (reference_sources != int(ConformerSource.NONE))
        reference_centred = np.zeros_like(reference_coordinates, dtype=np.float64)
        if bool(reference_valid_full.any()):
            component_atom_ptr = np.asarray(system.component_atom_ptr, dtype=np.int64)
            slot_component_full = np.full(length, -1, dtype=np.int64)
            slot_component_full[bound] = np.searchsorted(component_atom_ptr, slots.atom[bound], side="right") - 1
            component_count = len(component_names)
            counts = np.bincount(slot_component_full[reference_valid_full], minlength=component_count)
            sums = np.zeros((component_count, 3), dtype=np.float64)
            np.add.at(
                sums,
                slot_component_full[reference_valid_full],
                reference_coordinates[reference_valid_full],
            )
            centres = sums / np.maximum(counts, 1)[:, None]
            reference_centred[reference_valid_full] = (
                reference_coordinates[reference_valid_full] - centres[slot_component_full[reference_valid_full]]
            )
        monomer = CLASS_MONOMER[layout.token_class]
        is_protein = np.asarray(monomer == _PROTEIN, dtype=bool)
        is_rna = np.asarray(monomer == _RNA, dtype=bool)
        is_dna = np.asarray(monomer == _DNA, dtype=bool)
        is_ligand = ~(is_protein | is_rna | is_dna)
        residue_tokens = np.asarray(layout.token_is_residue, dtype=bool)
        is_atomized = ~residue_tokens
        token_component_names = [
            component_names[int(component)] if int(component) < len(component_names) else _GENERATED_COMPONENT
            for component in token_component.tolist()
        ]
        token_unindexed = (
            row_unindexed[np.clip(token_component, 0, max(len(row_unindexed) - 1, 0))]
            if len(row_unindexed) and num_tokens
            else np.zeros(num_tokens, dtype=bool)
        )
        token_breakpoint = (
            row_breakpoint[np.clip(token_component, 0, max(len(row_breakpoint) - 1, 0))]
            if len(row_breakpoint) and num_tokens
            else np.zeros(num_tokens, dtype=bool)
        )
        # Slot boundaries by token. slot_map emits slots token by token.
        token_slot_counts = np.bincount(slot_token, minlength=num_tokens) if num_tokens else np.zeros(0, dtype=np.int64)
        slot_pointers = np.concatenate(([0], np.cumsum(token_slot_counts))).astype(np.int64)
        virtual_atom = np.zeros(length, dtype=bool)
        pad_representatives: dict[int, int] = {}
        central_atom = np.zeros(length, dtype=bool)
        ca_atom = np.zeros(length, dtype=bool)
        representative_slot = np.full(num_tokens, -1, dtype=np.int64)
        slot_names = np.full(length, "", dtype=object)
        pyrimidines = {"C", "U", "DC", "DT"}
        for token in range(num_tokens):
            start, stop = int(slot_pointers[token]), int(slot_pointers[token + 1])
            component = int(token_component[token])
            name = token_component_names[token]
            residue = bool(residue_tokens[token])
            protein = bool(is_protein[token])
            nucleic = bool(is_rna[token] or is_dna[token])
            if residue:
                if protein:
                    central_name = "CA" if name in _CA_REPRESENTATIVE else "CB"
                    ca_name = "CA"
                elif nucleic:
                    central_name = "C2" if name in pyrimidines else "C4"
                    ca_name = central_name
                else:
                    central_name = None
                    ca_name = None
            else:
                central_name = None
                ca_name = None
            central_slot, ca_slot = -1, -1
            first_bound_slot = -1
            for position in range(start, stop):
                local = position - start
                if residue and protein:
                    slot_names[position] = _ATOM14_POSITION_NAMES[local % _ATOM14_SLOTS]
                elif bound[position]:
                    slot_names[position] = atom_names_all[int(slots.atom[position])]
                else:
                    slot_names[position] = ""
                if not bound[position]:
                    continue
                if first_bound_slot < 0:
                    first_bound_slot = position
                atom_name = atom_names_all[int(slots.atom[position])]
                if central_name is not None and atom_name == central_name and central_slot < 0:
                    central_slot = position
                if ca_name is not None and atom_name == ca_name and ca_slot < 0:
                    ca_slot = position
            if (not residue or (not protein and not nucleic)) and start < stop:
                # Atomized nonstandard polymer and non-polymer tokens own one slot per atom.
                central_slot = start
                ca_slot = start
            if central_slot < 0 and nucleic:
                # Unknown or incomplete nucleotide definitions may not carry the
                # canonical ring atom; fall back to the layout centre atom (C1').
                centre_atom = int(layout.token_centre_atom[token])
                for position in range(start, stop):
                    if bound[position] and int(slots.atom[position]) == centre_atom:
                        central_slot = position
                        ca_slot = position
                        break
            if bool(token_unindexed[token]) and first_bound_slot >= 0:
                # Upstream uses the first retained atom as the ordered guidepost
                # representative; the central atom remains the residue's usual one.
                ca_slot = first_bound_slot
            if central_slot < 0:
                fail(
                    "prepare_unknown_feature",
                    StructureRef(component=component),
                    column="atoms",
                    atoms=(str(central_name),),
                )
            if ca_slot < 0:
                fail(
                    "prepare_unknown_feature",
                    StructureRef(component=component),
                    column="atoms",
                    atoms=(str(ca_name),),
                )
            central_atom[central_slot] = True
            ca_atom[ca_slot] = True
            representative_slot[token] = ca_slot
            token_unindexed_value = bool(token_unindexed[token])
            paddable = residue and protein and not bool(token_visible[token]) and not token_unindexed_value
            if paddable:
                pad_representatives[token] = central_slot
                virtual_atom[start:stop] |= ~bound[start:stop]
        present = bound | virtual_atom
        present_indices = np.flatnonzero(present)
        slot_token = slot_token[present_indices]
        slot_names = slot_names[present_indices]
        bound = bound[present_indices]
        bound_observed = bound_observed[present_indices]
        raw_coordinate_values = raw_coordinate_values[present_indices]
        reference_centred = reference_centred[present_indices]
        reference_charge = reference_charges[present_indices]
        reference_source = reference_sources[present_indices]
        virtual_atom = virtual_atom[present_indices]
        central_atom = central_atom[present_indices]
        ca_atom = ca_atom[present_indices]
        atom_to_token = atom_to_token[present_indices]
        full_to_compact = np.full(length, -1, dtype=np.int64)
        full_to_compact[present_indices] = np.arange(len(present_indices), dtype=np.int64)
        length = len(present_indices)
        # Map full slot indices to compact indices for coordinates copied from representatives.
        pad_rep_compact = {
            token: int(full_to_compact[slot])
            for token, slot in pad_representatives.items()
            if slot >= 0 and full_to_compact[slot] >= 0
        }
        slot_component = (
            token_component[np.clip(slot_token, 0, max(num_tokens - 1, 0))]
            if num_tokens
            else np.zeros(length, dtype=np.int64)
        )
        slot_visible = (
            token_visible[np.clip(slot_token, 0, max(num_tokens - 1, 0))]
            if num_tokens
            else np.zeros(length, dtype=bool)
        )
        slot_motif = (
            token_motif[np.clip(slot_token, 0, max(num_tokens - 1, 0))] if num_tokens else np.zeros(length, dtype=bool)
        )
        fixed_seq_atom = bound & slot_visible
        fixed_coord_atom = bound_observed & slot_motif
        unindexed_atom = (
            token_unindexed[np.clip(slot_token, 0, max(num_tokens - 1, 0))]
            if num_tokens
            else np.zeros(length, dtype=bool)
        )
        motif_breakpoint = (
            token_unindexed[np.clip(slot_token, 0, max(num_tokens - 1, 0))]
            & token_breakpoint[np.clip(slot_token, 0, max(num_tokens - 1, 0))]
            if num_tokens
            else np.zeros(length, dtype=bool)
        )
        is_protein_atoms = (
            is_protein[np.clip(slot_token, 0, max(num_tokens - 1, 0))] if num_tokens else np.zeros(length, dtype=bool)
        )
        is_atomized_atoms = (
            is_atomized[np.clip(slot_token, 0, max(num_tokens - 1, 0))] if num_tokens else np.zeros(length, dtype=bool)
        )
        # Atom names/elements and chemical annotations. Protein atoms use the dense atom14 slot naming.
        if length:
            atom_indices = slots.atom[present_indices]
            symbol_table = np.asarray(atom_symbols_all, dtype=object)
            symbols = symbol_table[np.clip(atom_indices, 0, max(len(symbol_table) - 1, 0))]
            atom_elements = np.where(bound, symbols, "VX")
        else:
            atom_elements = np.empty(0, dtype=object)
        present = np.ones(length, dtype=bool)
        name_strings = np.asarray(slot_names, dtype=str)
        is_backbone = present & ((is_protein_atoms & np.isin(name_strings, ("N", "CA", "C", "O"))) | is_atomized_atoms)
        is_sidechain = present & ~is_backbone & ~is_atomized_atoms & is_protein_atoms
        is_virtual = virtual_atom
        is_polar = np.array(
            [
                bool(protein and name.upper() in _POLAR)
                for protein, name in zip(is_protein.tolist(), token_component_names)
            ],
            dtype=bool,
        )
        token_motif_region = token_motif
        residue_type_ids = np.asarray(layout.token_class, dtype=np.int64).copy()
        residue_type_ids[~token_visible] = TOKEN_INDEX["<mask>"]
        residue_type_features = (
            F.one_hot(torch.from_numpy(residue_type_ids), num_classes=len(TOKENS)).to(dtype=dtype).to(device)
        )
        # Upstream design defaults generate non-protein reference conformers only.
        has_sequence = fixed_seq_atom & ~unindexed_atom & ~is_protein_atoms
        reference_mask_np = has_sequence & (reference_source != int(ConformerSource.NONE))
        element_vocab_size = self.config.element_vocab_size
        element_ids = np.zeros(length, dtype=np.int64)
        element_ids[reference_mask_np] = np.clip(
            atomic_numbers[slots.atom[present_indices][reference_mask_np]],
            0,
            element_vocab_size - 1,
        )
        reference_mask_float = torch.from_numpy(reference_mask_np.astype(np.float32)).to(device=device, dtype=dtype)
        reference_elements = (
            F.one_hot(torch.from_numpy(element_ids), num_classes=element_vocab_size).to(device=device, dtype=dtype)
            * reference_mask_float[:, None]
        )
        reference_charges_tensor = (
            torch.from_numpy(reference_charge.astype(np.float32)).to(device=device, dtype=dtype) * reference_mask_float
        )[:, None]
        motif_positions = torch.from_numpy(
            raw_coordinate_values * (fixed_coord_atom | fixed_seq_atom | unindexed_atom)[:, None]
        ).to(device=device, dtype=dtype)
        reference_positions = (
            torch.from_numpy(reference_centred).to(device=device, dtype=dtype) * reference_mask_float[:, None]
        )
        reference_mask = torch.from_numpy(reference_mask_np[:, None]).to(device=device)
        reference_positions_ground_truth = torch.zeros((length, 1), dtype=torch.bool, device=device)
        reference_space_np = np.zeros(length, dtype=np.int64)
        if num_tokens and length:
            component_indices = token_component[np.clip(slot_token, 0, num_tokens - 1)]
            reference_space_np = np.clip(component_indices, 0, max(len(component_names) - 1, 0)).astype(np.int64)
        reference_space_id = torch.from_numpy(reference_space_np).to(device=device, dtype=torch.long)
        has_zero_occupancy = torch.zeros((length,), dtype=torch.bool, device=device)
        atom_name_vocab_size = self.config.atom_name_vocab_size
        if length:
            raw_names = np.where(
                is_atomized_atoms,
                np.asarray(atom_elements, dtype=str),
                np.asarray(name_strings, dtype=str),
            )
            padded_names = np.char.ljust(np.char.upper(raw_names), 4).astype(np.dtype("U4"))
            codepoints = padded_names.view(np.uint32).reshape(length, 4).astype(np.int64) - 32
            characters = np.clip(codepoints, 0, atom_name_vocab_size - 1)
        else:
            characters = np.zeros((0, 4), dtype=np.int64)
        reference_atom_name_characters = (
            F.one_hot(torch.from_numpy(characters), num_classes=atom_name_vocab_size).to(dtype=dtype).to(device=device)
        )
        # Exact upstream feature defaults: RASA bins and H-bond donor/acceptor
        # annotations are taken from prepared annotations when present and are
        # otherwise zero/excluded (the last RASA bin is not fed to the model).
        num_rasa_bins = self.config.rasa_bins
        if "rasa_bin" in arrays:
            rasa_bins = np.asarray(arrays["rasa_bin"], dtype=np.int64).reshape(-1)
            rasa_indices = rasa_bins[slots.atom[present_indices].clip(min=0)]
            rasa_indices = np.where(bound, rasa_indices, num_rasa_bins)
            rasa_one_hot = F.one_hot(
                torch.from_numpy(np.clip(rasa_indices, 0, num_rasa_bins)).long(),
                num_classes=num_rasa_bins + 1,
            )
            reference_atomwise_rasa = rasa_one_hot[..., :-1].to(device=device, dtype=dtype)
        elif "rasa" in arrays:
            rasa_values = np.asarray(arrays["rasa"], dtype=np.float64).reshape(-1)
            values = rasa_values[slots.atom[present_indices].clip(min=0)]
            bin_edges = np.linspace(0.0, 0.2, num_rasa_bins)
            bins = np.digitize(values, bin_edges, right=False) - 1
            bins[~np.isfinite(values) | ~bound] = num_rasa_bins
            bins = np.clip(bins, 0, num_rasa_bins)
            rasa_one_hot = F.one_hot(torch.from_numpy(bins).long(), num_classes=num_rasa_bins + 1)
            reference_atomwise_rasa = rasa_one_hot[..., :-1].to(device=device, dtype=dtype)
        else:
            reference_atomwise_rasa = torch.zeros((length, num_rasa_bins), dtype=dtype, device=device)
        if "active_donor" in arrays:
            donor_values = np.asarray(arrays["active_donor"], dtype=np.float32).reshape(-1)[
                slots.atom[present_indices].clip(min=0)
            ]
            donor_values = np.where(bound, donor_values, 0.0)
        else:
            donor_values = np.zeros(length, dtype=np.float32)
        if "active_acceptor" in arrays:
            acceptor_values = np.asarray(arrays["active_acceptor"], dtype=np.float32).reshape(-1)[
                slots.atom[present_indices].clip(min=0)
            ]
            acceptor_values = np.where(bound, acceptor_values, 0.0)
        else:
            acceptor_values = np.zeros(length, dtype=np.float32)
        active_donor = torch.from_numpy(donor_values).to(device=device, dtype=dtype)[:, None]
        active_acceptor = torch.from_numpy(acceptor_values).to(device=device, dtype=dtype)[:, None]
        hotspot_atom = np.zeros((length,), dtype=np.float32)
        if hotspot_rows:
            hotspot_component_mask = np.zeros((len(visible_rows),), dtype=bool)
            hotspot_component_mask[list(hotspot_rows)] = True
            hotspot_atom[hotspot_component_mask[slot_component]] = 1.0
        is_atom_level_hotspot = torch.from_numpy(hotspot_atom).to(device=device, dtype=dtype)[:, None]
        # Per-token fixed/present summaries.
        if num_tokens:
            slot_token_ids = slot_token.astype(np.int64)
            token_fixed_coord = np.bincount(slot_token_ids, weights=fixed_coord_atom, minlength=num_tokens) > 0
            token_fixed_seq = np.bincount(slot_token_ids, weights=fixed_seq_atom, minlength=num_tokens) > 0
        else:
            token_fixed_coord = np.zeros(0, dtype=bool)
            token_fixed_seq = np.zeros(0, dtype=bool)
        is_motif_token = token_fixed_coord | token_fixed_seq | token_unindexed
        motif_class = np.zeros(num_tokens, dtype=np.int64)
        motif_class[is_motif_token] = 1
        motif_class[token_unindexed] = 2
        reference_motif_token_type = (
            F.one_hot(torch.from_numpy(motif_class), num_classes=3).to(dtype=dtype).to(device=device)
        )
        if num_tokens:
            token_slot_counts = np.bincount(slot_token.astype(np.int64), minlength=num_tokens)
            fixed_counts = np.bincount(slot_token.astype(np.int64), weights=fixed_coord_atom, minlength=num_tokens)
            fully_fixed = (token_slot_counts > 0) & (fixed_counts == token_slot_counts)
        else:
            fully_fixed = np.zeros(0, dtype=bool)
        # Chain/entity identifiers.
        instance_component_ptr = np.asarray(system.instance_component_ptr, dtype=np.int64)
        component_instance = np.searchsorted(instance_component_ptr, np.arange(len(component_names)), side="right") - 1
        token_instance_raw = (
            component_instance[np.clip(token_component, 0, max(len(component_names) - 1, 0))]
            if len(component_names)
            else np.zeros(num_tokens, dtype=np.int64)
        )
        unique_chains, chain_index = np.unique(token_instance_raw, return_inverse=True)
        chain_index = chain_index.astype(np.int64)
        residue_index = (
            token_component
            - instance_component_ptr[np.clip(token_instance_raw, 0, max(len(instance_component_ptr) - 2, 0))]
            if len(instance_component_ptr) > 1
            else np.zeros(num_tokens, dtype=np.int64)
        )
        instance_entity = np.asarray(arrays["instance_entity"], dtype=np.int64).reshape(-1)
        token_entity_raw = (
            instance_entity[np.clip(token_instance_raw, 0, max(len(instance_entity) - 1, 0))]
            if len(instance_entity)
            else np.zeros(num_tokens, dtype=np.int64)
        )
        _unique_entity, entity_id = np.unique(token_entity_raw, return_inverse=True)
        entity_id = entity_id.astype(np.int64)
        sym_entity = np.full(len(unique_chains), -1, dtype=np.int64)
        if len(unique_chains):
            sym_entity[chain_index] = entity_id
        seen_entities: dict[int, int] = {}
        sym_by_chain: dict[int, int] = {}
        for chain in range(len(unique_chains)):
            entity = int(sym_entity[chain])
            sym_by_chain[chain] = seen_entities.get(entity, 0)
            seen_entities[entity] = seen_entities.get(entity, 0) + 1
        symmetry_copy_index = np.array([sym_by_chain[int(chain)] for chain in chain_index.tolist()], dtype=np.int64)
        token_index = np.arange(num_tokens, dtype=np.int64)
        termini = np.zeros((num_tokens, 2), dtype=np.int64)
        for chain in range(len(unique_chains)):
            members = np.flatnonzero(chain_index == chain)
            if len(members):
                if not bool(token_unindexed[members[0]]):
                    termini[members[0], 1] = 1
                if not bool(token_unindexed[members[-1]]):
                    termini[members[-1], 0] = 1
        token_bonds = np.zeros((num_tokens, num_tokens), dtype=bool)
        edge_index = np.asarray(system.edge_index, dtype=np.int64)
        bond_kind = np.asarray(arrays["bond_kind"]).reshape(-1)
        bond_kind_state = np.asarray(arrays["bond_kind_state"]).reshape(-1)
        covalent = known(bond_kind_state) & (bond_kind == int(BondKind.COVALENT))
        if edge_index.size and length:
            edge_index = edge_index[:, covalent]
            atom_count = len(arrays["atom_symbol"])
            atom_component = (
                np.searchsorted(
                    np.asarray(system.component_atom_ptr, dtype=np.int64),
                    np.arange(atom_count, dtype=np.int64),
                    side="right",
                )
                - 1
            )
            component_instance = (
                np.searchsorted(
                    np.asarray(system.instance_component_ptr, dtype=np.int64),
                    np.arange(len(component_names), dtype=np.int64),
                    side="right",
                )
                - 1
            )
            atom_instance = component_instance[np.clip(atom_component, 0, max(len(component_instance) - 1, 0))]
            instance_entity = np.asarray(arrays["instance_entity"], dtype=np.int64).reshape(-1)
            atom_entity = instance_entity[np.clip(atom_instance, 0, max(len(instance_entity) - 1, 0))]
            entity_type = np.asarray(arrays["entity_type"], dtype=np.int64).reshape(-1)
            entity_type_state = np.asarray(arrays["entity_type_state"]).reshape(-1)
            atom_polymer = known(entity_type_state)[np.clip(atom_entity, 0, max(len(entity_type_state) - 1, 0))] & (
                entity_type[np.clip(atom_entity, 0, max(len(entity_type) - 1, 0))] == int(EntityType.POLYMER)
            )
            standard_component = token_classes(system).encoding == int(Encoding.EXACT)
            atom_token_of_atom = np.full(atom_count, -1, dtype=np.int64)
            bound_positions = np.flatnonzero(bound)
            atom_token_of_atom[slots.atom[present_indices][bound_positions]] = atom_to_token[bound_positions]
            first_atoms = edge_index[0]
            second_atoms = edge_index[1]
            first_components = atom_component[first_atoms]
            second_components = atom_component[second_atoms]
            adjacent = (atom_instance[first_atoms] == atom_instance[second_atoms]) & (
                np.abs(first_components - second_components) == 1
            )
            internal = (first_components == second_components) & standard_component[
                np.clip(first_components, 0, max(len(standard_component) - 1, 0))
            ]
            junction = atom_polymer[first_atoms] & atom_polymer[second_atoms] & (adjacent | internal)
            first_tokens = atom_token_of_atom[first_atoms]
            second_tokens = atom_token_of_atom[second_atoms]
            linked = ~junction & (first_tokens >= 0) & (second_tokens >= 0) & (first_tokens != second_tokens)
            first_tokens = first_tokens[linked]
            second_tokens = second_tokens[linked]
            token_bonds[first_tokens, second_tokens] = True
            token_bonds[second_tokens, first_tokens] = True
        if bool(token_unindexed.any()):
            token_bonds[token_unindexed, :] = False
            token_bonds[:, token_unindexed] = False
        unindexing_pair_mask = np.zeros((num_tokens, num_tokens), dtype=bool)
        if bool(token_unindexed.any()) and bool(token_breakpoint.any()):
            unindexing_pair_mask = token_unindexed[:, None] != token_unindexed[None, :]
            group_ids = np.cumsum(token_breakpoint.astype(np.int64))
            within_tail = (
                token_unindexed[:, None] & token_unindexed[None, :] & (group_ids[:, None] != group_ids[None, :])
            )
            unindexing_pair_mask = unindexing_pair_mask | within_tail
        noisy_coordinate_values = raw_coordinate_values.copy()
        if not partial_diffusion:
            noisy_coordinate_values = np.where(fixed_coord_atom[:, None], raw_coordinate_values, 0.0)
        for token, representative in pad_rep_compact.items():
            noisy_coordinate_values[(slot_token == token) & virtual_atom] = noisy_coordinate_values[representative]
        noisy_mask = bound_observed | virtual_atom
        projected = project_model_coordinates(
            torch.from_numpy(noisy_coordinate_values),
            torch.from_numpy(noisy_mask),
            dtype=dtype,
            feature="RFdiffusion3 noisy coordinates",
        ).to(device=device)
        noisy_coordinates = projected[None]
        if symmetry_units:
            unit_rows = max(num_tokens // symmetry_units, 1)
            token_unit = np.arange(num_tokens, dtype=np.int64) // unit_rows
            fixed_sym_tokens = token_fixed_coord
            fixed_atom = (
                fixed_sym_tokens[np.clip(slot_token, 0, max(num_tokens - 1, 0))]
                if num_tokens
                else np.zeros(length, dtype=bool)
            )
            unit_atom = (
                token_unit[np.clip(slot_token, 0, max(num_tokens - 1, 0))]
                if num_tokens
                else np.zeros(length, dtype=np.int64)
            )
            symmetry_entity_id = np.where(fixed_atom, -1, 0).astype(np.int64)
            symmetry_transform_id = np.where(fixed_atom, -1, unit_atom).astype(np.int64)
            is_symmetry_asymmetric_unit = (~fixed_atom) & (unit_atom == 0)
            symmetry_rotations_tensor = symmetry_rotation_tensor(rotations, dtype=dtype, device=device)
            symmetry_translations = torch.zeros((symmetry_units, 3), dtype=dtype, device=device)
        else:
            symmetry_entity_id = np.full(length, -1, dtype=np.int64)
            symmetry_transform_id = np.full(length, -1, dtype=np.int64)
            is_symmetry_asymmetric_unit = np.zeros(length, dtype=bool)
            symmetry_rotations_tensor = torch.empty((0, 3, 3), dtype=dtype, device=device)
            symmetry_translations = torch.empty((0, 3), dtype=dtype, device=device)

        def tensor(values: NDArray, value_dtype: torch.dtype) -> Tensor:
            return torch.from_numpy(np.asarray(values)).to(device=device, dtype=value_dtype)

        # Token slot topology (compacted present atoms only).
        atom_token_long = atom_to_token.astype(np.int64)
        counts = np.bincount(atom_token_long, minlength=num_tokens) if num_tokens else np.zeros(0, dtype=np.int64)
        max_slots = max(int(counts.max()) if counts.size else 1, 1)
        slot_valid = np.zeros((num_tokens, max_slots), dtype=bool)
        atom_slots = np.zeros((num_tokens, max_slots), dtype=np.int64)
        atom_slot_inverse = np.zeros((length,), dtype=np.int64)
        if length:
            order = np.argsort(atom_token_long, kind="stable")
            ordered_tokens = atom_token_long[order]
            starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
            within = np.arange(length, dtype=np.int64) - starts[ordered_tokens]
            atom_slots[ordered_tokens, within] = order
            slot_valid[ordered_tokens, within] = True
            atom_slot_inverse[order] = ordered_tokens * max_slots + within
        representative_atom = full_to_compact[representative_slot].astype(np.int64)
        atom_mask = np.ones((length,), dtype=bool)
        token_mask = np.ones((num_tokens,), dtype=bool)
        cyclic_ids: list[int] | None = None
        if cyclic_chains:
            instance_symbols = system.text("instance", arrays["instance_symbol"]).astype(str).tolist()
            chain_symbol_to_index: dict[str, int] = {}
            for label in np.unique(token_instance_raw).tolist() if len(token_instance_raw) else []:
                chain_symbol_to_index[str(instance_symbols[int(label)])] = int(
                    chain_index[int(np.flatnonzero(token_instance_raw == label)[0])]
                )
            cyclic_ids = []
            for requested in cyclic_chains:
                if requested in chain_symbol_to_index:
                    cyclic_ids.append(chain_symbol_to_index[requested])
                    continue
                matches = set()
                for reference, source_row_indices in realization.source_rows.items():
                    if reference.instance != requested:
                        continue
                    for row_index in source_row_indices:
                        token_matches = np.flatnonzero(token_component == int(row_index))
                        if len(token_matches):
                            matches.add(int(chain_index[int(token_matches[0])]))
                if len(matches) != 1:
                    fail(
                        "value_invalid",
                        RequestRef("cyclic_chains", str(requested)),
                        expected=tuple(sorted(chain_symbol_to_index)),
                    )
                cyclic_ids.append(next(iter(matches)))
            for cyclic_chain in cyclic_ids:
                members = np.flatnonzero(chain_index == int(cyclic_chain))
                if not len(members):
                    fail("value_invalid", RequestRef("cyclic_chains", str(cyclic_chain)))
                for token in members.tolist():
                    row = realization.rows[int(token_component[token])]
                    if row.unindexed or row.source >= 0 or not bool(is_protein[token]):
                        fail(
                            "value_invalid",
                            RequestRef("cyclic_chains", str(cyclic_chain)),
                            reason="cyclic chains require complete de novo canonical peptide residues",
                        )

        def b1(value: object) -> Tensor:
            if isinstance(value, Tensor):
                return value.unsqueeze(0)
            return torch.from_numpy(np.asarray(value)).unsqueeze(0).to(device=device)

        return RfDiffusion3Input(  # type: ignore[call-arg]
            atom_to_token=b1(tensor(atom_to_token, torch.long)),
            reference_atom_name_characters=b1(reference_atom_name_characters),
            reference_positions=b1(reference_positions),
            reference_mask=b1(reference_mask),
            reference_elements=b1(reference_elements),
            reference_charges=b1(reference_charges_tensor),
            reference_space_id=b1(reference_space_id),
            reference_positions_ground_truth=b1(reference_positions_ground_truth),
            has_zero_occupancy=b1(has_zero_occupancy),
            motif_positions=b1(motif_positions),
            reference_atomwise_rasa=b1(reference_atomwise_rasa),
            active_donor=b1(active_donor),
            active_acceptor=b1(active_acceptor),
            is_atom_level_hotspot=b1(is_atom_level_hotspot),
            is_backbone=b1(tensor(is_backbone, torch.bool)),
            is_sidechain=b1(tensor(is_sidechain, torch.bool)),
            is_virtual=b1(tensor(is_virtual, torch.bool)),
            is_central=b1(tensor(central_atom, torch.bool)),
            is_alpha_carbon=b1(tensor(ca_atom, torch.bool)),
            is_motif_atom_with_fixed_coord=b1(tensor(fixed_coord_atom, torch.bool)),
            is_motif_atom_unindexed=b1(tensor(unindexed_atom, torch.bool)),
            is_motif_atom_with_fixed_seq=b1(tensor(fixed_seq_atom, torch.bool)),
            symmetry_entity_id=b1(tensor(symmetry_entity_id, torch.long)),
            symmetry_transform_id=b1(tensor(symmetry_transform_id, torch.long)),
            symmetry_rotations=b1(symmetry_rotations_tensor),
            symmetry_translations=b1(symmetry_translations),
            is_symmetry_asymmetric_unit=b1(tensor(is_symmetry_asymmetric_unit, torch.bool)),
            residue_index=b1(tensor(residue_index, torch.long)),
            token_index=b1(tensor(token_index, torch.long)),
            chain_index=b1(tensor(chain_index, torch.long)),
            entity_id=b1(tensor(entity_id, torch.long)),
            symmetry_copy_index=b1(tensor(symmetry_copy_index, torch.long)),
            residue_type_features=b1(residue_type_features),
            is_protein=b1(tensor(is_protein, torch.bool)),
            is_rna=b1(tensor(is_rna, torch.bool)),
            is_dna=b1(tensor(is_dna, torch.bool)),
            is_ligand=b1(tensor(is_ligand, torch.bool)),
            is_atomized=b1(tensor(is_atomized, torch.bool)),
            terminus_type=b1(tensor(termini, torch.long)),
            is_polar=b1(tensor(is_polar, torch.bool)),
            reference_motif_token_type=b1(reference_motif_token_type),
            reference_plddt=(
                torch.from_numpy((plddt_enhanced & ~token_motif_region).astype(np.float32)).to(
                    device=device, dtype=dtype
                )[None, :, None]
            ),
            is_non_loopy=(
                torch.from_numpy(
                    np.where(is_non_loopy, 1.0, -1.0) * (~token_motif_region)
                    if is_non_loopy is not None
                    else np.zeros(num_tokens)
                ).to(device=device, dtype=dtype)[None, :, None]
            ),
            is_motif_token_unindexed=b1(tensor(token_unindexed, torch.bool)),
            is_motif_token_with_fully_fixed_coord=b1(tensor(fully_fixed, torch.bool)),
            token_bonds=b1(tensor(token_bonds, torch.bool)),
            unindexing_pair_mask=b1(tensor(unindexing_pair_mask, torch.bool)),
            noisy_coordinates=b1(noisy_coordinates),
            timestep=torch.tensor([[timestep]], dtype=dtype, device=device),
            partial_t=(
                torch.full((1, length), float(partial_t_value), dtype=dtype, device=device)
                if partial_diffusion and partial_t_value is not None
                else None
            ),
            cyclic_asym_ids=(
                torch.tensor([cyclic_ids], dtype=torch.long, device=device) if cyclic_ids is not None else None
            ),
            cyclic_asym_ids_mask=(
                torch.ones((1, len(cyclic_ids)), dtype=torch.bool, device=device) if cyclic_ids is not None else None
            ),
            atom_mask=b1(tensor(atom_mask, torch.bool)),
            token_mask=b1(tensor(token_mask, torch.bool)),
            slot_valid=b1(tensor(slot_valid, torch.bool)),
            representative_atom=b1(tensor(representative_atom, torch.long)),
            atom_slots=b1(tensor(atom_slots, torch.long)),
            atom_slot_inverse=b1(tensor(atom_slot_inverse, torch.long)),
            is_motif_atom_unindexed_motif_breakpoint=b1(tensor(motif_breakpoint, torch.bool)),
            batch_size=[1],
        )


def _residue_rows(
    references: Sequence[object],
    source_rows: Mapping[ComponentRef, tuple[int, ...]],
    placement_rows: Mapping[str, tuple[int, ...]],
) -> list[int]:
    rows: list[int] = []
    for reference in references:
        if isinstance(reference, str):
            rows += list(placement_rows.get(reference, ()))
        elif isinstance(reference, SymbolicResidueSite):
            rows.append(_symbolic_row(reference, placement_rows))
        else:
            found = source_rows.get(cast(ComponentRef, reference))
            if found is None:
                fail("request_invalid_positions", RequestRef("positions", str(reference)))
            rows += list(found)
    return list(dict.fromkeys(rows))


def _endpoint_rows(
    endpoints: Sequence[object],
    source_rows: Mapping[ComponentRef, tuple[int, ...]],
    placement_rows: Mapping[str, tuple[int, ...]],
) -> list[int]:
    residues: list[object] = []
    for endpoint in endpoints:
        if isinstance(endpoint, AtomSite):
            residues.append(ComponentRef(endpoint.instance, endpoint.component))
        elif isinstance(endpoint, SymbolicAtomSite):
            residues.append(endpoint.residue)
        else:
            residues.append(endpoint)
    return _residue_rows(residues, source_rows, placement_rows)


def from_contig_string(
    contigs: str,
    *,
    source: Structure | None = None,
    author_numbering: Mapping[str, Mapping[tuple[int, str], int]] | None = None,
) -> RfDiffusion3Placements:
    r"""
    Parse the RFdiffusion contig grammar into placements and receptor groups.

    Args:
        contigs: The contig grammar, e.g. ``"10-20/A50-60/10-20 B1-100/0"``.
        source: The source whose author numbering the existing fragments are addressed by. Its
            components must carry known author numbering, as read from mmCIF/PDB or populated by
            :func:`ofoldx.io.assign_author_identifiers`; a structure built only from recipes has
            no author numbering and needs ``author_numbering`` instead.
        author_numbering: That numbering stated directly, when no source is at hand.

    Returns:
        The placements, every all-existing trailing block a receptor group.
    """
    placement: PlacementSpec = {}
    receptor_groups: set[str] = set()
    positions = _resolve_author_numbering(source, author_numbering)
    blocks = contigs.split()
    for block_index, block in enumerate(blocks):
        group_key = f"chain_{block_index + 1}"
        parts = block.split("/")
        if any(not value for value in parts):
            fail("value_invalid", RequestRef("contigs", block))
        trailing_zero = parts[-1] == "0"
        if trailing_zero:
            parts.pop()
        group: dict[str, PlacementValue] = {}
        fragments: list[tuple[str, int]] = []
        for subindex, sub in enumerate(parts):
            placement_id = f"{group_key}:{subindex}"
            if not sub[0].isalpha():
                group[placement_id] = _generated_segment(sub)
                continue
            author_start, author_end = _existing_bounds(sub)
            if not positions:
                fail("value_invalid", RequestRef("contigs", sub), reason="author numbering needed")
            start, stop = _rebase_existing_span(sub[0], author_start, author_end, positions, sub)
            group[placement_id] = ExistingSpan(sub[0], start, stop)
            fragments.append((sub[0], author_start))
        placement[group_key] = group
        if bool(group) and len(fragments) == len(group) and (trailing_zero or block_index == len(blocks) - 1):
            if len({chain for chain, _start in fragments}) != 1:
                fail("value_invalid", RequestRef("contigs", block), reason="one receptor source chain")
            starts = [start for _chain, start in fragments]
            if any(left >= right for left, right in zip(starts, starts[1:])):
                fail("value_invalid", RequestRef("contigs", block), reason="receptor fragments out of order")
            receptor_groups.add(group_key)
    return RfDiffusion3Placements(placement, receptor_groups=frozenset(receptor_groups))


def to_contig_string(
    placement: RfDiffusion3Placements,
    *,
    source: Structure | None = None,
    author_numbering: Mapping[str, Mapping[tuple[int, str], int]] | None = None,
) -> str:
    r"""
    Re-emit RFdiffusion placements with canonical chain breaks.

    Args:
        placement: Placements and receptor-group declarations to serialize.
        source: Optional source structure supplying author residue numbering; when given, its
            components must carry known author numbering (see :func:`from_contig_string`).
        author_numbering: Explicit author-numbering map used when ``source`` is ``None``.

    Returns:
        Canonical space- and slash-delimited RFdiffusion contig string.

    Raises:
        InvalidRequestError: ``value_invalid`` when the contig syntax cannot represent the placements exactly (a
            multi-character chain, insertion-coded or non-consecutive author numbering, an empty span, or a round trip
            that does not restore them).
    """
    positions = _resolve_author_numbering(source, author_numbering)
    _validate_receptor_groups(placement)
    blocks: list[str] = []
    groups = tuple(placement.placements.items())
    for group_index, (group_key, group) in enumerate(groups):
        subcons: list[str] = []
        receptor = group_key in placement.receptor_groups
        previous: int | None = None
        for value in group.values():
            if isinstance(value, GeneratedSegment):
                subcons.append(f"{value.min_length}-{value.max_length}")
                continue
            start_number, end_number = _span_numbers(value, positions)
            if receptor:
                if previous is not None and start_number <= previous:
                    fail("value_invalid", RequestRef("placements", group_key), reason="fragments out of order")
                previous = start_number
            subcons.append(f"{value.instance_id}{start_number}-{end_number}")
        all_existing = bool(group) and all(isinstance(value, ExistingSpan) for value in group.values())
        if receptor or (group_index < len(groups) - 1 and not all_existing):
            subcons.append("0")
        blocks.append("/".join(subcons))
    contigs = " ".join(blocks)
    restored = from_contig_string(contigs, author_numbering=positions)
    expected = tuple(
        (tuple(group.values()), group_key in placement.receptor_groups)
        for group_key, group in placement.placements.items()
    )
    observed = tuple(
        (tuple(group.values()), group_key in restored.receptor_groups)
        for group_key, group in restored.placements.items()
    )
    if observed != expected:
        fail("value_invalid", RequestRef("placements", contigs), reason="no exact contig round trip")
    return contigs


def _mask_of(rows: Sequence[int], count: int) -> NDArray[np.bool_]:
    r"""Build a boolean row mask of length ``count`` selecting ``rows``."""
    mask = np.zeros(count, dtype=bool)
    mask[list(rows)] = True
    return mask


def _protein_instances(structure: Structure) -> list[str | None]:
    r"""Per source instance, its symbol (all molecular instances are addressable)."""
    system = structure.system
    pointer = system.instance_component_ptr
    symbols = system.text("instance", system.instance_symbol).tolist()
    return [
        str(symbol) if int(pointer[instance + 1] - pointer[instance]) > 0 else None
        for instance, symbol in enumerate(symbols)
    ]


def _default_placement(structure: Structure | None) -> RfDiffusion3Placements | None:
    r"""One group per source instance, each the whole instance."""
    if structure is None:
        return None
    pointer = structure.system.instance_component_ptr
    placements: PlacementSpec = {
        symbol: {symbol: ExistingSpan(symbol, 0, int(pointer[instance + 1] - pointer[instance]))}
        for instance, symbol in enumerate(_protein_instances(structure))
        if symbol is not None
    }
    return RfDiffusion3Placements(placements) if placements else None


def _require_nonempty_structure(structure: Structure) -> None:
    r"""Validate that a source structure contains at least one addressable component."""
    if not len(structure.system.component_symbol):
        fail("value_invalid", RequestRef("structure", "empty"))


def _default_placement_for_structure(structure: Structure | None) -> RfDiffusion3Placements | None:
    r"""One generated segment for an unobserved structure, else one copied group per source instance."""
    if structure is None:
        return None
    if not bool(structure.coordinate_mask.any()):
        count = len(structure.system.component_symbol)
        if count:
            return from_contig_string(f"{count}-{count}")
    return _default_placement(structure)


def _validate_receptor_groups(placement: RfDiffusion3Placements) -> None:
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
    placement: RfDiffusion3Placements,
    rotations: Sequence[Tensor],
    *,
    bonds: Sequence[SymbolicBond],
    length: tuple[int, int] | None,
    library: ComponentLibrary | None,
    generator: np.random.Generator | None,
    unindex: PositionSelection | Sequence[object] | str | None = None,
    unindex_breaks: Sequence[bool] | None = None,
) -> _Realization:
    r"""Realise the output rows, build the target they describe and bind the maps its lowering reads them by."""
    rows, group_lengths = _realize_rows(placement, structure, length=length, generator=generator)
    if not rows:
        fail("value_invalid", RequestRef("placement", "empty"), reason="no realized output residue")
    units = symmetry_units(len(rows), rotations)
    if unindex is not None:
        _append_unindexed_rows(structure, rows, group_lengths, unindex, unindex_breaks)
    instance_index, references = _output_references(rows, group_lengths, units)
    placement_map: PlacementMap = {
        group: {placement_id: () for placement_id in placements} for group, placements in placement.placements.items()
    }
    for row, value in enumerate(rows):
        if value.group in placement_map:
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
    return _Realization(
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


def _append_unindexed_rows(
    structure: Structure | None,
    rows: list[_Row],
    group_lengths: list[tuple[str, int]],
    selection: PositionSelection | Sequence[object] | str,
    breaks: Sequence[bool] | None,
) -> None:
    r"""Append selected source residues as unindexed guidepost suffix tokens."""
    if structure is None:
        fail("value_invalid", RequestRef("unindex", "without a source structure"))
    entries = _unindex_entries(structure, selection, breaks)
    if not entries:
        fail("value_invalid", RequestRef("unindex", "empty"))
    existing = {row.source for row in rows if row.source >= 0}
    overlap = [component for component, _ in entries if component in existing]
    if overlap:
        fail(
            "value_invalid",
            RequestRef("unindex", "overlaps indexed placement"),
            reason="indexed and unindexed components must not overlap",
        )
    grouped: list[list[tuple[int, bool]]] = []
    for index, (component, is_break) in enumerate(entries):
        if index == 0 or is_break or not grouped:
            grouped.append([])
        grouped[-1].append((component, bool(is_break)))
    for group_index, members in enumerate(grouped):
        group = f"rfdiffusion3_unindexed_{group_index}"
        for offset, (component, is_break) in enumerate(members):
            rows.append(
                _Row(
                    group,
                    group,
                    int(component),
                    offset,
                    unindexed=True,
                    breakpoint=bool(is_break if offset else True),
                )
            )
        group_lengths.append((group, len(members)))


def _unindex_entries(
    structure: Structure,
    selection: PositionSelection | Sequence[object] | str,
    breaks: Sequence[bool] | None,
) -> list[tuple[int, bool]]:
    r"""Resolve an unindex selection into source components and motif break flags."""
    system = structure.system
    if isinstance(selection, str):
        components: list[int] = []
        flags: list[bool] = []
        author = _author_positions(structure)
        pointer = system.instance_component_ptr
        for token in selection.replace(" ", ",").split(","):
            token = token.strip()
            if not token:
                continue
            if token == "/0":
                # A chain break resets the current guidepost group.
                if flags:
                    flags[-1] = True
                continue
            if token.lstrip("-").isdigit():
                # Pure offset tokens only express sequence leakage; no residue.
                continue
            if not token[0].isalpha():
                fail("value_invalid", RequestRef("unindex", token))
            chain = token[0]
            suffix = token[1:]
            tokens_range = suffix.split("-")
            if len(tokens_range) not in (1, 2) or not all(part.isdigit() for part in tokens_range):
                fail("value_invalid", RequestRef("unindex", token))
            start = int(tokens_range[0])
            stop = int(tokens_range[-1])
            if stop < start:
                fail("value_invalid", RequestRef("unindex", token))
            chain_map = author.get(chain)
            if chain_map:
                selected_components = []
                for number in range(start, stop + 1):
                    key = (number, "")
                    if key not in chain_map:
                        fail("value_invalid", RequestRef("unindex", token), absent=number)
                    instance = system.instance_index([chain])[0]
                    selected_components.append(int(pointer[instance]) + chain_map[key])
            else:
                # Fall back to one-based component ordinals of the named instance.
                instance = system.instance_index([chain])[0]
                if instance < 0:
                    fail("value_invalid", RequestRef("unindex", token), instance=chain)
                first, last = int(pointer[instance]), int(pointer[instance + 1])
                selected_components = [first + number - 1 for number in range(start, stop + 1)]
                if any(component < first or component >= last for component in selected_components):
                    fail("value_invalid", RequestRef("unindex", token), length=last - first)
            for position, component in enumerate(selected_components):
                components.append(int(component))
                flags.append(position == 0)
        if breaks is not None:
            if len(breaks) != len(components):
                fail("value_invalid", RequestRef("unindex_breaks", str(len(breaks))), expected=len(components))
            flags = [bool(value) for value in breaks]
        return list(zip(components, flags))
    if isinstance(selection, PositionSelection):
        allowed = np.ones(len(system.component_symbol), dtype=bool)
        selected = resolve_positions(structure, selection, allowed=allowed)
        if breaks is None:
            flags = [True] * len(selected)
            if selection.indices is not None and len(selected) > 1:
                flags = [True] + [right != left + 1 for left, right in zip(selected.tolist(), selected[1:].tolist())]
        else:
            if len(breaks) != len(selected):
                fail("value_invalid", RequestRef("unindex_breaks", str(len(breaks))), expected=len(selected))
            flags = [bool(value) for value in breaks]
        return [(int(component), bool(flag)) for component, flag in zip(selected.tolist(), flags)]
    components = []
    flags = []
    for _index, item in enumerate(selection):
        if isinstance(item, str):
            resolved = _unindex_entries(structure, item, None)
            components.extend(component for component, _ in resolved)
            flags.extend(flag for _, flag in resolved)
        elif isinstance(item, AtomSite):
            component = int(system.component_index([ComponentRef(item.instance, item.component)])[0])
            if component < 0:
                fail("request_invalid_positions", RequestRef("unindex", str(item)))
            components.append(component)
            flags.append(True)
        elif isinstance(item, ComponentRef):
            component = int(system.component_index([item])[0])
            if component < 0:
                fail("request_invalid_positions", RequestRef("unindex", str(item)))
            components.append(component)
            flags.append(True)
        else:
            fail("value_invalid", RequestRef("unindex", type(item).__name__))
    if breaks is not None:
        if len(breaks) != len(components):
            fail("value_invalid", RequestRef("unindex_breaks", str(len(breaks))), expected=len(components))
        flags = [bool(value) for value in breaks]
    return list(zip(components, flags))


def _realize_rows(
    placement: RfDiffusion3Placements,
    structure: Structure | None,
    *,
    length: tuple[int, int] | None,
    generator: np.random.Generator | None,
) -> tuple[list[_Row], list[tuple[str, int]]]:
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
    rows: list[_Row] = []
    group_lengths: list[tuple[str, int]] = []
    for group in ordered:
        start = len(rows)
        for placement_id, value in placement.placements[group].items():
            if isinstance(value, ExistingSpan):
                rows += [
                    _Row(group, placement_id, int(component), offset)
                    for offset, component in enumerate(spans[placement_id])
                ]
            else:
                rows += [_Row(group, placement_id, -1, offset) for offset in range(sampled[placement_id])]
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
    rows: Sequence[_Row], group_lengths: Sequence[tuple[str, int]], units: int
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


def _row_component_ids(structure: Structure | None, rows: Sequence[_Row]) -> list[str]:
    r"""Per row, the component id it is built from."""
    if structure is None:
        return [_GENERATED_COMPONENT] * len(rows)
    system = structure.system
    ids = system.text("component", system.component_symbol)
    return [_GENERATED_COMPONENT if row.source < 0 else str(ids[row.source]) for row in rows]


def _require_stated_definitions(
    structure: Structure, rows: Sequence[_Row], ids: Sequence[str], library: ComponentLibrary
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
    rows: Sequence[_Row],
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
    entities: dict[str, PolymerSequence | Molecule] = {}
    instances: dict[str, str] = {}
    source_monomer = None
    if structure is not None:
        source_classes = token_classes(structure.system)
        source_monomer = CLASS_MONOMER[source_classes.token]
    for index in dict.fromkeys(instance_index):
        selected = [row for row in range(len(rows)) if instance_index[row] == index]
        entity = "rfdiffusion3_entity_0" if units else f"rfdiffusion3_entity_{index}"
        components = tuple(ids[row] for row in selected)
        kinds = []
        for row in selected:
            source = rows[row].source
            kinds.append(int(source_monomer[source]) if source_monomer is not None and source >= 0 else int(_PROTEIN))
        if all(k == int(_PROTEIN) for k in kinds):
            sequence: PolymerSequence | Molecule = PolymerSequence(
                "polypeptide(L)", components, tuple(linked[row] for row in selected[:-1])
            )
        elif all(k == int(_RNA) for k in kinds):
            sequence = PolymerSequence("polyribonucleotide", components, tuple(linked[row] for row in selected[:-1]))
        elif all(k == int(_DNA) for k in kinds):
            sequence = PolymerSequence(
                "polydeoxyribonucleotide", components, tuple(linked[row] for row in selected[:-1])
            )
        elif all(k in (int(_PROTEIN), int(_RNA), int(_DNA)) for k in kinds):
            fail("value_invalid", RequestRef("structure", "mixed polymer instance"), reason="mixed monomer types")
        else:
            # Non-polymer / atomized components become molecule entities; linked flags are not used.
            sequence = Molecule(components)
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


def _row_links(structure: Structure | None, rows: Sequence[_Row], instance_index: Sequence[int]) -> list[bool]:
    r"""Determine per-row polymer linkage to the next row within the same output instance."""
    junctions = _source_junctions(structure)
    links = []
    for row in range(len(rows)):
        if row + 1 == len(rows) or instance_index[row] != instance_index[row + 1]:
            links.append(False)
            continue
        left, right = rows[row], rows[row + 1]
        if left.unindexed or right.unindexed:
            links.append(False)
        elif left.source < 0 or right.source < 0 or left.placement != right.placement:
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


def _source_rows(structure: Structure | None, rows: Sequence[_Row]) -> dict[ComponentRef, tuple[int, ...]]:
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
    placement: RfDiffusion3Placements,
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
    placement: RfDiffusion3Placements,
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
    rows: Sequence[_Row],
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
    structure: Structure, system: MolecularSystem, rows: Sequence[_Row]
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
    r"""Coordinates on the compact atom-slot axis and their presence mask."""
    atom = np.asarray(slots.atom, dtype=np.int64)
    mask = (atom >= 0) & target.coordinate_mask[np.maximum(atom, 0)] if len(atom) else np.zeros(0, dtype=bool)
    coordinates = (
        np.where(mask[:, None], target.coordinates[np.maximum(atom, 0)], 0.0) if len(atom) else np.zeros((0, 3))
    )
    return coordinates, mask


def _require_backbone(
    system: MolecularSystem,
    layout: TokenLayout,
    slots: SlotMap,
    mask: NDArray[np.bool_],
    rows: NDArray[np.int64],
) -> None:
    r"""Protein residue tokens the model treats as placed require N, CA and C."""
    if not len(rows) or not len(slots.atom):
        return
    monomer = CLASS_MONOMER[layout.token_class]
    token_component = np.asarray(layout.token_component, dtype=np.int64)
    slot_token = np.asarray(slots.token, dtype=np.int64)
    atom_names = system.reference_atom_names().astype(str)
    for token in range(len(token_component)):
        if int(monomer[token]) != int(_PROTEIN) or not bool(layout.token_is_residue[token]):
            continue
        component = int(token_component[token])
        if component not in rows:
            continue
        selected = np.flatnonzero(slot_token == token)
        names: dict[str, int] = {}
        for position in selected:
            atom = int(slots.atom[position])
            if atom >= 0:
                names.setdefault(str(atom_names[atom]), int(position))
        missing = [name for name in ("N", "CA", "C") if name not in names or not mask[names[name]]]
        if missing:
            fail(
                "prepare_unknown_feature",
                StructureRef(component=component),
                column="coordinates",
                atoms=tuple(missing),
            )


def _require_positional_source(structure: Structure | None, rows: Sequence[_Row]) -> None:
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


def _author_positions(structure: Structure) -> dict[str, dict[tuple[int, str], int]]:
    r"""Build per-instance ``(author_number, insertion_code)`` to position maps from identity columns."""
    system = structure.system
    insertion = np.asarray((*structure.symbols()["insertion"], ""), dtype=object)[structure.component_insertion]
    instance = np.repeat(np.arange(len(system.instance_symbol)), np.diff(system.instance_component_ptr))
    symbols = system.text("instance", system.instance_symbol)
    positions: dict[str, dict[tuple[int, str], int]] = {}
    for component in np.flatnonzero(known(structure.component_author_number_state)).tolist():
        owner = int(instance[component])
        key = (int(structure.component_author_number[component]), str(insertion[component] or ""))
        positions.setdefault(str(symbols[owner]), {})[key] = component - int(system.instance_component_ptr[owner])
    return positions


def _resolve_author_numbering(
    structure: Structure | None, author_numbering: Mapping[str, Mapping[tuple[int, str], int]] | None
) -> Mapping[str, Mapping[tuple[int, str], int]]:
    r"""Extract author-numbering maps from ``structure`` or fall back to ``author_numbering``."""
    if structure is not None:
        return _author_positions(structure)
    return {} if author_numbering is None else author_numbering


def _existing_bounds(sub: str) -> tuple[int, int]:
    r"""The author-number bounds of one existing contig fragment."""
    bounds = sub[1:].split("-")
    if len(bounds) != 2 or not all(bound.isdigit() for bound in bounds):
        fail("value_invalid", RequestRef("contigs", sub))
    low, high = int(bounds[0]), int(bounds[1])
    if high < low:
        fail("value_invalid", RequestRef("contigs", sub))
    return low, high


def _rebase_existing_span(
    instance_id: str,
    author_start: int,
    author_end: int,
    author_positions: Mapping[str, Mapping[tuple[int, str], int]],
    sub: str,
) -> tuple[int, int]:
    r"""One author-numbered contig fragment as a position span of its instance."""
    chain = author_positions.get(instance_id)
    if chain is None:
        fail("value_invalid", RequestRef("contigs", sub), reason=f"no author numbering for {instance_id!r}")
    coded = {number for number, insertion in chain if insertion}
    selected: list[int] = []
    for number in range(author_start, author_end + 1):
        if number in coded:
            fail("value_invalid", RequestRef("contigs", sub), insertion_coded=number)
        if (number, "") not in chain:
            fail("value_invalid", RequestRef("contigs", sub), absent=number)
        selected.append(chain[(number, "")])
    if selected != list(range(selected[0], selected[0] + len(selected))):
        fail("value_invalid", RequestRef("contigs", sub), reason="not a contiguous residue run")
    return selected[0], selected[-1] + 1


def _generated_segment(sub: str) -> GeneratedSegment:
    r"""One generated contig fragment as a segment."""
    bounds = sub.split("-")
    if len(bounds) > 2 or not all(bound.isdigit() for bound in bounds):
        fail("value_invalid", RequestRef("contigs", sub))
    low, high = int(bounds[0]), int(bounds[-1])
    if high < low:
        fail("value_invalid", RequestRef("contigs", sub))
    return GeneratedSegment("protein", low, high)


def _span_numbers(span: ExistingSpan, positions: Mapping[str, Mapping[tuple[int, str], int]]) -> tuple[int, int]:
    r"""The first and last author number of one existing span."""
    if len(span.instance_id) != 1 or not span.instance_id.isalpha():
        fail("value_invalid", RequestRef("placements", span.instance_id), reason="chain not representable")
    chain = positions.get(span.instance_id)
    if chain is None:
        fail("value_invalid", RequestRef("placements", span.instance_id), reason="author numbering needed")
    found: list[tuple[int, str]] = []
    for position in range(span.start, span.stop):
        matches = [key for key, value in chain.items() if value == position]
        if len(matches) != 1:
            fail("value_invalid", RequestRef("placements", str(position)), reason="no unique author numbering")
        found.append(matches[0])
    if not found:
        fail("value_invalid", RequestRef("placements", span.instance_id), reason="empty span")
    if any(insertion for _number, insertion in found):
        fail("value_invalid", RequestRef("placements", span.instance_id), reason="insertion coded")
    numbers = [number for number, _insertion in found]
    if numbers[0] < 0 or numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        fail("value_invalid", RequestRef("placements", span.instance_id), reason="numbering not consecutive")
    return numbers[0], numbers[-1]


@dataclass(frozen=True)
class RfDiffusion3Placements:
    r"""Declare generated and copied segments for RFdiffusion3 output chains."""

    placements: PlacementSpec
    receptor_groups: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RfDiffusion3Coordination:
    r"""Declare a coordination-number potential (unsupported; rejected with ``model_capacity``)."""

    side_a: tuple[ResidueEndpoint, ...]
    side_b: tuple[ResidueEndpoint, ...]
    center_angstrom: float
    scale_angstrom: float
    direction: Literal["maximize", "minimize"]
    weight: float = 1.0


@dataclass(frozen=True)
class RfDiffusion3FlatBottomRadialPotential:
    r"""Declare a flat-bottom radial compactness potential (unsupported; rejected with ``model_capacity``)."""

    targets: tuple[ResidueEndpoint, ...]
    radius_threshold_angstrom: float = 15.0
    weight: float = 1.0


@dataclass(frozen=True)
class RfDiffusion3SubstrateInteraction:
    r"""Declare a substrate interaction potential (unsupported; rejected with ``model_capacity``)."""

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
class RfDiffusion3PointGroupSymmetry:
    r"""Apply one supported point group to the complete realized output."""

    kind: Literal["cyclic", "dihedral", "t3", "tetrahedral", "octahedral", "icosahedral"]
    order: int | None = None


@dataclass(frozen=True)
class RfDiffusion3SecondaryStructure:
    r"""Declare one secondary-structure label assignment (unsupported; rejected with ``model_capacity``)."""

    targets: tuple[ResidueEndpoint, ...]
    kind: Literal["helix", "strand", "loop", "masked"]


Potential = RfDiffusion3Coordination | RfDiffusion3FlatBottomRadialPotential | RfDiffusion3SubstrateInteraction


@dataclass(frozen=True)
class _Row:
    r"""One output residue recording its group, placement, source component (``-1`` generated), and offset."""

    group: str
    placement: str
    source: int
    offset: int
    unindexed: bool = False
    breakpoint: bool = False


@dataclass(frozen=True)
class _Realization:
    r"""Realized output rows, target structure, provenance records, and lowering index maps."""

    rows: tuple[_Row, ...]
    target: Structure
    records: Records
    references: tuple[ComponentRef, ...]
    instance_index: tuple[int, ...]
    placement_map: PlacementMap
    source_rows: Mapping[ComponentRef, tuple[int, ...]]
    placement_rows: Mapping[str, tuple[int, ...]]
    component_ids: tuple[str, ...]
