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

r"""Input preparation for RFantibody."""

from __future__ import annotations

import functools
import glob
import json
import operator
import os
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Literal, Self, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from ...chemistry.construction import (
    INHERITED_COLUMNS,
    InheritedEdges,
    PolymerSequence,
    Recipe,
    RecipeBond,
    build_system,
)
from ...chemistry.definitions import ComponentLibrary, configured_library
from ...chemistry.profile import INIT_CRDS, PDB_CHAIN_IDS, aa2long, aa2num, num2aa
from ...data.molecular import AtomSite, BondKind, BondOrigin, ComponentRef, MolecularSystem, MonomerType, Transforms
from ...data.structure import CoordinateEvidence, Structure, replace_coordinates
from ...data.tokenization import CLASS_MONOMER, STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX, TOKENS, token_classes
from ...errors import RequestRef, StructureRef, fail
from ...functions.geometry import rotation_from_two_vectors
from ...functions.kinematics import protein as kinematics
from ...functions.residue.protein import get_cb
from ...functions.symmetry import (
    symmetry_radial_axis,
    symmetry_rotation_tensor,
    symmetry_unit_rows,
    symmetry_units,
)
from ...provenance import Records, known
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
from ..proteinmpnn import ProteinMpnnInput, ProteinMpnnProcessor, ProteinMpnnProcessorConfig
from .config import RfAntibodyAntibodyConfig, RfAntibodyMpnnConfig
from .model import (
    ATOM14_ROWS_BY_TOKEN,
    RFANTIBODY_ATOM14_NAMES,
    RFANTIBODY_RESIDUE_TYPE_INDEX,
    RFANTIBODY_RESIDUE_TYPES,
    RfAntibodyCoordinateConverter,
    RfAntibodyInput,
    RfAntibodyModel,
    RfAntibodyPotentialInput,
    RfAntibodyRf2Input,
    RfAntibodyRf2Output,
    rfantibody_residue_token_id,
    rfantibody_secondary_structure,
)

_PROTEIN = MonomerType.PROTEIN


#: The component every generated row is built from; its canonical class is protein ``X``.
RFANTIBODY_GENERATED_COMPONENT = "UNK"


#: The atom14 table of every standard residue id and of the unknown residue.
RFANTIBODY_ATOM14_TABLE: Mapping[str, tuple[str | None, ...]] = {
    name: RFANTIBODY_ATOM14_NAMES[index]
    for index, name in enumerate(RFANTIBODY_RESIDUE_TYPES[: RFANTIBODY_RESIDUE_TYPE_INDEX["UNK"] + 1])
}


_UNKNOWN_ATOM14 = RFANTIBODY_ATOM14_TABLE["UNK"]


#: One row is one protein residue token addressed by its atom14 names (upstream reads an unlisted id as unknown).
RFANTIBODY_LAYOUT = LayoutTable(
    family="rfantibody",
    monomer_types={_PROTEIN: 0},
    residue_slots=RFANTIBODY_ATOM14_TABLE,
    monomer_slots={_PROTEIN: _UNKNOWN_ATOM14},
    hydrogens="exclude",
    per_atom_components="none",
    exclude_designated_leaving=False,
    centre_atom={_PROTEIN: "CA"},
    frame_atoms={_PROTEIN: ("N", "CA", "C")},
    representative={},
    representative_default={},
)


#: RFantibody reads backbone coordinates and residue identities; no charge, bond or hydrogen count is its input.
RFANTIBODY_GATING = GatingPolicy(
    refuse_undetermined_in_slots=False,
    refuse_unknown_kind_in_slots=False,
    refuse_incomplete_topology_in_slots=False,
    refuse_valence_excess=False,
)


_ATOM14 = len(_UNKNOWN_ATOM14)


_MASK_CLASS = TOKEN_INDEX["<mask>"]


_UNKNOWN_CLASS = TOKEN_INDEX["X"]


#: Canonical token id for each released geometry residue row (twenty amino acids, UNK, MAS).
_GEOMETRY_TOKEN_IDS = tuple(rfantibody_residue_token_id(name) for name in num2aa)


#: Canonical token id for each standard amino-acid one-letter code.
_AA1_TO_TOKEN = {token: TOKEN_INDEX[token] for token in STANDARD_AMINO_ACID_TOKENS} | {"X": _UNKNOWN_CLASS}


_LENGTH_DRAWS = 100000


_LABELS = {"helix": 0, "strand": 1, "loop": 2, "masked": 3}


_CDR_LOOP_NAMES: tuple[str, ...] = ("H1", "H2", "H3", "L1", "L2", "L3")


class RfAntibodyProcessor(Processor):
    r"""Prepare one target and placement for RFantibody."""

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
        model: RfAntibodyModel,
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
        processor = cls(device=device, dtype=dtype)
        processor.validate_model_input_layout(model)
        return processor

    def validate_model_input_layout(self, model: Model) -> None:
        r"""Require the processor and model to agree on the input feature layout."""
        if not isinstance(model, RfAntibodyModel):
            fail("value_invalid", RequestRef("model", type(model).__name__))

    @torch.inference_mode()
    def prepare_rf2(
        self,
        input: Structure | RfAntibodyPose | str | PathLike[str],
        *,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        cdr_masks: Mapping[str, Sequence[bool] | NDArray[np.bool_]] | None = None,
        hotspots: str | Sequence[object] | np.ndarray | Tensor | None = None,
        seed: int | None = None,
        hotspot_show_proportion: float = 0.1,
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[RfAntibodyRf2Input]:
        r"""
        Prepare batched RF2 network inputs from an HLT antibody-target pose or structure.

        The pose is converted to the internal target-first order, template and antibody atom
        masks are built by the upstream RF2 preprocessor, and batch and template axes are
        added for [`RfAntibodyModel.predict_rf2`][ofoldx.models.rfantibody.RfAntibodyModel.predict_rf2].

        Args:
            input: A structural complex in ``H``/``L``/``T`` chain convention, an RF2
                [`RfAntibodyPose`][ofoldx.models.rfantibody.processor.RfAntibodyPose], or an HLT remarked PDB path.
            antibody_config: CDR ranges and chain identifiers used when reading a structure.
            chain_map: Optional mapping from input chain identifiers to ``H``, ``L`` or ``T``.
            cdr_masks: Optional CDR boolean masks over the structure protein components.
            hotspots: Optional target hotspot addresses ``(chain, residue number)`` or a boolean mask.
            seed: Optional seed for template coordinate initialisation and hotspot hiding.
            hotspot_show_proportion: Fraction of hotspots retained in the RF2 template features.
            library: Optional component library used when turning a pose into a canonical structure.

        Returns:
            The RF2 features and their canonical structure correspondence.
        """
        if isinstance(input, RfAntibodyPose):
            pose = input
            structure = pose_to_structure(pose, library=library, evidence=CoordinateEvidence.PREDICTED)
        else:
            pose = coerce_pose(
                input,
                antibody_config=antibody_config,
                chain_map=chain_map,
                cdr_masks=cdr_masks,
                hotspots=hotspots,
            )
            structure = (
                input
                if isinstance(input, Structure)
                else pose_to_structure(pose, library=library, evidence=CoordinateEvidence.PREDICTED)
            )
        features = _rf2_features_from_pose(
            pose,
            device=self.device,
            dtype=self.dtype,
            seed=seed,
            hotspot_show_proportion=hotspot_show_proportion,
        )
        system = structure.system
        layout = token_layout(system, RFANTIBODY_LAYOUT)
        slots = slot_map(system, layout, RFANTIBODY_LAYOUT)
        context = PreparationContext(
            structure,
            slots,
            RegenerationScope.components(system, np.arange(len(system.component_symbol), dtype=np.int64)),
            PreparationRecord(Records.empty(), np.zeros(len(system.component_symbol), dtype=np.uint8)),
            spec=self.preparation_spec,
        )
        return PreparedInput(features, context)

    @torch.inference_mode()
    def prepare_mpnn(
        self,
        structure: Structure | RfAntibodyPose | str | PathLike[str],
        *,
        mpnn_config: RfAntibodyMpnnConfig | None = None,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        design: PositionSelection | None = None,
        loop_string: str | None = None,
        design_loops: Sequence[str] | None = None,
        fixed_residues: Mapping[str, Sequence[int]] | None = None,
        chain_order: Sequence[str] | None = None,
        sequence: str | Mapping[str, str] | None = None,
        conditions: Sequence[object] = (),
        tied_weights: Mapping[ComponentRef, float] | None = None,
        residue_logit_bias: Mapping[ComponentRef, Tensor] | None = None,
        pssm_coefficients: Mapping[ComponentRef, float] | None = None,
        pssm_probabilities: Mapping[ComponentRef, Tensor] | None = None,
        pssm_log_odds: Mapping[ComponentRef, Tensor] | None = None,
        filter_by_occupancy: bool = True,
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[ProteinMpnnInput]:
        r"""
        Prepare a designed antibody-target complex for ProteinMPNN.

        Chain order follows upstream interface design: heavy/light chains first and the
        target last (``H,L,T`` or ``H,T``). Target residues and all non-loop residues stay
        fixed; the listed CDR loops are designable unless excluded by ``fixed_residues``.

        Args:
            structure: Complex in ``H``/``L``/``T`` convention, an RF2 pose, or a remarked PDB path.
            mpnn_config: ProteinMPNN configuration for the input layout and defaults.
            antibody_config: Numbering and chain conventions.
            chain_map: Optional mapping from input chain identifiers to ``H``, ``L`` or ``T``.
            design: Explicit ProteinMPNN design selection; overrides loop-based selection.
            loop_string: Comma-separated CDR loops to design (default all six).
            design_loops: Optional loop directives used when ``loop_string`` is omitted.
            fixed_residues: Per-chain fixed positions, 1-indexed relative to each chain.
            chain_order: Required chain order; must be ``H,L,T`` or ``H,T``.
            sequence: Optional one-letter sequence replacement keyed by instance.
            conditions: Allowed- or tied-identity conditions.
            tied_weights: Sampling coefficients for tied groups.
            residue_logit_bias: Per-residue additive logit bias.
            pssm_coefficients: Per-residue PSSM mixing coefficients.
            pssm_probabilities: Per-residue PSSM probability vectors.
            pssm_log_odds: Per-residue PSSM log-odds vectors.
            filter_by_occupancy: Whether zero-occupancy atoms are treated as unobserved.
            library: Optional component library for converting a pose.

        Returns:
            ProteinMPNN features and their canonical structure correspondence.
        """
        pose_input = structure if isinstance(structure, RfAntibodyPose) else None
        if pose_input is not None:
            canonical = pose_to_structure(pose_input, library=library, evidence=CoordinateEvidence.PREDICTED)
        elif isinstance(structure, Structure):
            canonical = structure
        else:
            canonical = pose_to_structure(
                pose_from_remarked(str(structure)), library=library, evidence=CoordinateEvidence.PREDICTED
            )
        config = RfAntibodyMpnnConfig() if mpnn_config is None else mpnn_config
        processor = ProteinMpnnProcessor(
            ProteinMpnnProcessorConfig(ca_only=config.ca_only),
            device=self.device,
            dtype=self.dtype,
        )
        if design is None:
            if loop_string is None:
                if design_loops is not None:
                    loops = [entry.split(":", 1)[0].upper() for entry in design_loops]
                    loop_string = ",".join(loop for loop in loops if loop)
                else:
                    loop_string = "H1,H2,H3,L1,L2,L3"
            if pose_input is not None:
                indices, _fixed = _mpnn_pose_design_components(
                    pose_input,
                    loop_string=loop_string,
                    fixed_residues=fixed_residues,
                    chain_order=chain_order,
                )
            else:
                indices, _fixed = _mpnn_design_components(
                    canonical,
                    loop_string=loop_string,
                    fixed_residues=fixed_residues,
                    chain_order=chain_order,
                    antibody_config=antibody_config,
                    chain_map=chain_map,
                )
            design = PositionSelection(indices=np.asarray(indices, dtype=np.int64))
        return processor.prepare_input(
            canonical,
            design=design,
            sequence=sequence,
            conditions=cast(Sequence, conditions),
            tied_weights=tied_weights,
            residue_logit_bias=residue_logit_bias,
            pssm_coefficients=pssm_coefficients,
            pssm_probabilities=pssm_probabilities,
            pssm_log_odds=pssm_log_odds,
            filter_by_occupancy=filter_by_occupancy,
        )

    def fixed_residues_from_loop_string(
        self,
        input: Structure | RfAntibodyPose | str | PathLike[str],
        loop_string: str,
        *,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        chain_order: Sequence[str] | None = None,
    ) -> dict[str, list[int]]:
        r"""Return per-chain fixed residue positions (1-indexed relative to chain start)."""
        if isinstance(input, RfAntibodyPose):
            _indices, fixed = _mpnn_pose_design_components(
                input,
                loop_string=loop_string,
                fixed_residues=None,
                chain_order=chain_order,
            )
            return fixed
        if isinstance(input, Structure):
            structure = input
        else:
            structure = pose_to_structure(pose_from_remarked(str(input)))
        _indices, fixed = _mpnn_design_components(
            structure,
            loop_string=loop_string,
            fixed_residues=None,
            chain_order=chain_order,
            antibody_config=antibody_config,
            chain_map=chain_map,
        )
        return fixed

    @torch.inference_mode()
    def prepare_antibody_pose(
        self,
        input: Structure | RfAntibodyPose | str | PathLike[str],
        *,
        design_loops: str | Sequence[str] | None = None,
        hotspots: str | Sequence[object] | np.ndarray | Tensor | None = None,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        cdr_masks: Mapping[str, Sequence[bool] | NDArray[np.bool_]] | None = None,
        adjust_loop_lengths: bool = True,
        partial_diffusion: bool = False,
        rng: object | None = None,
        library: ComponentLibrary | None = None,
    ) -> RfAntibodyPose:
        r"""
        Coerce an antibody-target complex to a target-first pose and apply loop-length directives.

        Args:
            input: An HLT structure, an RF2 pose, or a remarked PDB path.
            design_loops: CDR loop length directives such as ``"H3:5|8-10,L1:"``. ``None`` uses
                the configured defaults.
            hotspots: Optional target hotspot addresses or a boolean row mask.
            antibody_config: Numbering and chain conventions.
            chain_map: Optional input-chain to ``H``/``L``/``T`` mapping.
            cdr_masks: Optional CDR masks over structure protein components.
            adjust_loop_lengths: Whether to expand or contract CDR loops from the directives.
            partial_diffusion: Skip loop-length adjustment when partially diffusing a scaffold.
            rng: Optional random generator used to sample allowed loop lengths.
            library: Optional component library for converting structures.

        Returns:
            A target-first [`RfAntibodyPose`][] ready for RFantibody input construction.
        """
        pose = coerce_pose(
            input,
            antibody_config=antibody_config,
            chain_map=chain_map,
            cdr_masks=cdr_masks,
            hotspots=hotspots,
        )
        if hotspots is not None:
            pose.hotspots = pose.parse_hotspots(hotspots)
        if adjust_loop_lengths and not partial_diffusion:
            pose = adjust_pose_loop_lengths(
                pose,
                design_loops,
                antibody_config=antibody_config,
                rng=rng,
            )
        del library
        return pose

    @torch.inference_mode()
    def antibody_pose_to_input(
        self,
        pose: RfAntibodyPose,
        *,
        design_loops: str | Sequence[str] | None = None,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        t_scheme: str | None = None,
        partial_diffusion: bool = False,
        timestep: int = 50,
        provide_framework: bool | None = None,
    ) -> RfAntibodyInput:
        r"""
        Build canonical RFantibody features from a target-first antibody pose.

        The pose row order is preserved (target first, then heavy and light chains). CDR rows
        named by ``design_loops`` are sequence-masked, and the templating scheme determines which
        rows are diffused instead of fixed.

        Args:
            pose: Target-first RF2 pose in ``T,H,L`` row order.
            design_loops: CDR loop directives to design.
            antibody_config: Chain, loop, and scheme defaults.
            t_scheme: Optional templating scheme overriding ``antibody_config.t_scheme``.
            partial_diffusion: Whether the input is a partial-diffusion scaffold.
            timestep: Initial diffusion timestep recorded on the input.
            provide_framework: Whether framework sequence identities remain visible.

        Returns:
            One realised [`RfAntibodyInput`][] with canonical token features.
        """
        config = RfAntibodyAntibodyConfig() if antibody_config is None else antibody_config
        scheme = config.t_scheme if t_scheme is None else t_scheme
        valid_schemes = {
            "single_T",
            "single_T_better_confidence",
            "no_T",
            "fixed_dock",
            "noSeq_onlyT",
            "single_T_correct_selfcond",
            "noSeq_single_T_correct_selfcond",
            "selfcond_emb",
        }
        if scheme not in valid_schemes:
            raise ValueError(f"The antibody templating scheme {scheme} is not yet implemented")
        loop_mask = pose_design_mask(pose, design_loops, antibody_config=config).to(device=self.device)
        if not bool(loop_mask.any()):
            raise ValueError("Received input with no diffused region")
        target_mask = pose.target_mask.to(device=self.device).bool()
        binder_len = pose.binder_len()
        diffusion_mask = torch.ones(pose.length, dtype=torch.bool, device=self.device)
        if scheme == "fixed_dock":
            diffusion_mask[loop_mask] = False
        else:
            if binder_len > 0:
                diffusion_mask[pose.antibody_mask.to(device=self.device)] = False
        if partial_diffusion:
            # Partial diffusion retains the full source scaffold and diffuses it as a block.
            diffusion_mask = torch.zeros(pose.length, dtype=torch.bool, device=self.device)
        motif_mask = diffusion_mask
        visible = ~loop_mask
        if provide_framework is None:
            provide_framework = config.provide_framework
        if not provide_framework:
            visible = visible & (~pose.antibody_mask.to(device=self.device) | loop_mask)
        tokens = pose.seq.to(device=self.device, dtype=torch.long)
        tokens = torch.where(visible, tokens, torch.full_like(tokens, _MASK_CLASS))
        residue_type_features = F.one_hot(tokens, num_classes=len(TOKENS)).to(dtype=self.dtype)

        xyz14 = pose.xyz27[:, :14].to(device=self.device, dtype=self.dtype)
        finite = torch.isfinite(xyz14).all(dim=-1)
        coordinate_mask = pose.mask14.to(device=self.device).bool() & finite
        coordinates = xyz14.masked_fill(~coordinate_mask[..., None], 0.0)
        coordinates = project_model_coordinates(
            coordinates,
            coordinate_mask,
            dtype=self.dtype,
            feature="RFantibody pose coordinates",
        )

        chains = pose.get_chain_idx()
        chain_index = np.zeros(pose.length, dtype=np.int64)
        chain_index[chains == "H"] = 1
        chain_index[chains == "L"] = 2
        chain_tensor = torch.as_tensor(chain_index, device=self.device, dtype=torch.long)
        residue_index = torch.as_tensor(_residue_index(chain_index), device=self.device, dtype=torch.long)

        hotspot_mask = (
            torch.zeros(pose.length, dtype=torch.bool, device=self.device)
            if pose.hotspots is None
            else pose.hotspots.to(device=self.device, dtype=torch.bool).clone()
        )
        hotspot_mask = hotspot_mask & target_mask

        calpha = coordinates[:, 1].detach().clone()
        labels = rfantibody_secondary_structure(calpha, backend="auto")
        labels = torch.where(coordinate_mask[:, 1], labels, torch.full_like(labels, 3))
        secondary_structure = F.one_hot(labels, 4).to(dtype=self.dtype)

        num_residues = pose.length
        block_labels = torch.full((num_residues, num_residues), 2, dtype=torch.long, device=self.device)
        block_adjacency = F.one_hot(block_labels, 3).to(dtype=self.dtype)

        interchain_mask = pose.get_interchain_mask().to(device=self.device, dtype=torch.bool)
        framework_mask = (~target_mask) & (~loop_mask)
        cdr_stack = torch.stack(
            [getattr(pose.cdrs, loop).to(device=self.device, dtype=torch.bool) for loop in _CDR_LOOP_NAMES],
            dim=-1,
        )
        cdr_labels = torch.zeros((num_residues,), dtype=torch.long, device=self.device)
        for index, loop in enumerate(_CDR_LOOP_NAMES, start=1):
            cdr_labels[getattr(pose.cdrs, loop).to(device=self.device, dtype=torch.bool)] = index

        potential = _PotentialProgram(dtype=self.dtype, device=self.device).lower()
        return RfAntibodyInput(  # type: ignore
            noisy_coordinates=coordinates[None],
            noisy_coordinate_mask=coordinate_mask[None],
            residue_type_features=residue_type_features[None],
            residue_index=residue_index[None],
            chain_index=chain_tensor[None],
            motif_mask=motif_mask[None],
            sequence_visible_mask=visible[None],
            hotspot_mask=hotspot_mask[None],
            cyclic_mask=torch.zeros((1, num_residues), dtype=torch.bool, device=self.device),
            secondary_structure=secondary_structure[None],
            block_adjacency=block_adjacency[None],
            timestep=torch.tensor([operator.index(timestep)], dtype=torch.int64, device=self.device),
            symmetry_residue_index=torch.empty((0, 0), dtype=torch.int64, device=self.device),
            symmetry_rotation=torch.empty((0, 3, 3), dtype=self.dtype, device=self.device),
            symmetry_radial_axis=torch.empty((0, 3), dtype=self.dtype, device=self.device),
            symmetry_radial_mask=torch.empty((0,), dtype=torch.bool, device=self.device),
            potentials=potential,
            hlt_residue_number=pose.idx.to(device=self.device, dtype=torch.long)[None],
            framework_mask=framework_mask[None],
            cdr_mask=cdr_stack[None],
            cdr_labels=cdr_labels[None],
            design_mask=loop_mask[None],
            epitope_mask=hotspot_mask[None],
            target_mask=target_mask[None],
            interchain_mask=interchain_mask[None],
            batch_size=[],
        )

    @torch.inference_mode()
    def prepare_antibody_input(
        self,
        input: Structure | RfAntibodyPose | str | PathLike[str],
        *,
        design_loops: str | Sequence[str] | None = None,
        hotspots: str | Sequence[object] | np.ndarray | Tensor | None = None,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        cdr_masks: Mapping[str, Sequence[bool] | NDArray[np.bool_]] | None = None,
        t_scheme: str | None = None,
        adjust_loop_lengths: bool = True,
        partial_diffusion: bool = False,
        timestep: int = 50,
        provide_framework: bool | None = None,
        rng: object | None = None,
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[RfAntibodyInput]:
        r"""
        Prepare canonical RFantibody input from an antibody-target complex.

        This combines pose coercion, CDR loop-length adjustment, hotspot parsing, and
        canonical feature construction into a [`PreparedInput`][] suitable for
        [`RfAntibodyModel.sample`][ofoldx.models.rfantibody.RfAntibodyModel.sample].
        """
        pose = self.prepare_antibody_pose(
            input,
            design_loops=design_loops,
            hotspots=hotspots,
            antibody_config=antibody_config,
            chain_map=chain_map,
            cdr_masks=cdr_masks,
            adjust_loop_lengths=adjust_loop_lengths,
            partial_diffusion=partial_diffusion,
            rng=rng,
            library=library,
        )
        features = self.antibody_pose_to_input(
            pose,
            design_loops=design_loops,
            antibody_config=antibody_config,
            t_scheme=t_scheme,
            partial_diffusion=partial_diffusion,
            timestep=timestep,
            provide_framework=provide_framework,
        )
        structure = pose_to_structure(pose, library=library, evidence=CoordinateEvidence.PREDICTED)
        system = structure.system
        layout = token_layout(system, RFANTIBODY_LAYOUT)
        slots = slot_map(system, layout, RFANTIBODY_LAYOUT)
        context = PreparationContext(
            structure,
            slots,
            RegenerationScope.components(system, np.arange(len(system.component_symbol), dtype=np.int64)),
            PreparationRecord(Records.empty(), np.zeros(len(system.component_symbol), dtype=np.uint8)),
            spec=self.preparation_spec,
        )
        return PreparedInput(features, context)

    def pose_to_diffusion_inputs(self, pose: RfAntibodyPose):
        r"""Return upstream-style diffusion inputs for a target-first pose."""
        return pose.to_diffusion_inputs()

    def prepare_input(
        self,
        structure: Structure | None = None,
        *,
        placement: RfAntibodyPlacements | None = None,
        templates: Sequence[Template] = (),
        secondary_structure: Tensor | None = None,
        block_adjacency: Tensor | None = None,
        secondary_structure_overrides: Sequence[RfAntibodySecondaryStructure] = (),
        hotspot: Hotspot | None = None,
        inpaint_sequence: PositionSelection | None = None,
        inpaint_structure: PositionSelection | None = None,
        provide_sequence: Sequence[SymbolicResidueSite] = (),
        symmetry: RfAntibodyPointGroupSymmetry | None = None,
        potentials: Sequence[Potential] = (),
        bonds: Sequence[SymbolicBond] = (),
        length: tuple[int, int] | None = None,
        partial_diffusion: bool = False,
        timestep: int = 50,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> PreparedInput[RfAntibodyInput]:
        r"""
        Prepare model features from one target and placement.

        Returns:
            A [`PreparedInput`][] containing [`RfAntibodyInput`][] features and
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
        placement: RfAntibodyPlacements | None = None,
        templates: Sequence[Template] = (),
        secondary_structure: Tensor | None = None,
        block_adjacency: Tensor | None = None,
        secondary_structure_overrides: Sequence[RfAntibodySecondaryStructure] = (),
        hotspot: Hotspot | None = None,
        inpaint_sequence: PositionSelection | None = None,
        inpaint_structure: PositionSelection | None = None,
        provide_sequence: Sequence[SymbolicResidueSite] = (),
        symmetry: RfAntibodyPointGroupSymmetry | None = None,
        potentials: Sequence[Potential] = (),
        bonds: Sequence[SymbolicBond] = (),
        length: tuple[int, int] | None = None,
        partial_diffusion: bool = False,
        timestep: int = 50,
        library: ComponentLibrary | None = None,
        generator: np.random.Generator | None = None,
    ) -> tuple[PreparedInput[RfAntibodyInput], PlacementMap]:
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
            timestep: The diffusion timestep the features are lowered at.
            library: The definitions the output is built from (default the configured artifact).
            generator: The numpy generator variable segment lengths are drawn with.

        Returns:
            The prepared candidate and its placement map.
        """
        if placement is None:
            placement = _default_placement(structure)
        if placement is None:
            fail("value_invalid", RequestRef("placement", "None"), reason="no protein input defines one")
        timestep = operator.index(timestep)
        if timestep <= 0:
            fail("value_invalid", RequestRef("timestep", str(timestep)))
        template_values = tuple(templates)
        if len(template_values) > 1:
            fail("value_invalid", RequestRef("templates", str(len(template_values))), expected=1)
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

        layout = token_layout(system, RFANTIBODY_LAYOUT)
        slots = slot_map(system, layout, RFANTIBODY_LAYOUT)
        accepted = gate(target, slots, RFANTIBODY_GATING)
        tokens, losses = model_tokens(system, layout)
        copied = np.array([row.source >= 0 for row in rows])
        hidden_sequence = _selected_rows(structure, inpaint_sequence, "inpaint_sequence", realization.source_rows)
        hidden_structure = _selected_rows(structure, inpaint_structure, "inpaint_structure", realization.source_rows)
        visible = copied & ~_mask_of(hidden_sequence, len(rows))
        visible[[_symbolic_row(site, realization.placement_rows) for site in provide_sequence]] = True
        tokens = np.where(visible, tokens, _MASK_CLASS)
        coordinates, coordinate_mask = _row_coordinates(target, slots)
        fixed = copied & ~_mask_of(hidden_structure, len(rows))
        motif = np.zeros(len(rows), dtype=bool) if partial_diffusion else fixed
        _require_backbone(np.flatnonzero(copied if partial_diffusion else motif), coordinate_mask)
        scope = RegenerationScope.components(system, np.flatnonzero(~motif))

        secondary, adjacency = _fold_features(
            template_values[0] if template_values else None, structure, realization, dtype=self.dtype
        )
        if secondary_structure is not None:
            if secondary_structure.shape != (len(rows), 4):
                fail("value_invalid", RequestRef("secondary_structure", str(tuple(secondary_structure.shape))))
            secondary = secondary_structure
        if block_adjacency is not None:
            if block_adjacency.shape != (len(rows), len(rows), 3):
                fail("value_invalid", RequestRef("block_adjacency", str(tuple(block_adjacency.shape))))
            adjacency = block_adjacency
        secondary = self._feature(secondary, "RFantibody secondary structure")
        adjacency = self._feature(adjacency, "RFantibody block adjacency")
        if secondary_structure_overrides:
            secondary = secondary.clone()
            labels = torch.eye(4, device=self.device, dtype=self.dtype)
            for override in secondary_structure_overrides:
                selected = _residue_rows(override.targets, realization.source_rows, realization.placement_rows)
                secondary[selected] = labels[_LABELS[override.kind]]
        hotspot_mask = torch.zeros(len(rows), dtype=torch.bool, device=self.device)
        if hotspot is not None:
            hotspot_mask[_endpoint_rows(hotspot.residues, realization.source_rows, realization.placement_rows)] = True

        noisy = project_model_coordinates(
            torch.from_numpy(coordinates),
            torch.as_tensor(coordinate_mask),
            dtype=self.dtype,
            feature="RFantibody source coordinates",
        ).to(self.device)
        motif_mask = torch.as_tensor(motif, device=self.device)
        chain_index = np.asarray(realization.instance_index, dtype=np.int64)
        units, unit_rows = symmetry_unit_rows(len(rows), rotations, device=self.device)
        features = RfAntibodyInput(  # type: ignore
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

    def _feature(self, values: Tensor, feature: str) -> Tensor:
        r"""One feature tensor lowered to this processor's dtype and device."""
        lowered = project_model_features(
            values, torch.ones_like(values, dtype=torch.bool), dtype=self.dtype, feature=feature
        )
        return lowered.to(self.device)


def from_contig_string(
    contigs: str,
    *,
    source: Structure | None = None,
    author_numbering: Mapping[str, Mapping[tuple[int, str], int]] | None = None,
) -> RfAntibodyPlacements:
    r"""
    Parse the released RFantibody contig grammar into placements and receptor groups.

    Args:
        contigs: The released grammar, e.g. ``"10-20/A50-60/10-20 B1-100/0"``.
        source: The source whose author numbering the existing fragments are addressed by.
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
    return RfAntibodyPlacements(placement, receptor_groups=frozenset(receptor_groups))


def to_contig_string(
    placement: RfAntibodyPlacements,
    *,
    source: Structure | None = None,
    author_numbering: Mapping[str, Mapping[tuple[int, str], int]] | None = None,
) -> str:
    r"""
    Re-emit RFantibody placements with canonical chain breaks.

    Args:
        placement: Placements and receptor-group declarations to serialize.
        source: Optional source structure supplying author residue numbering.
        author_numbering: Explicit author-numbering map used when ``source`` is ``None``.

    Returns:
        Canonical space- and slash-delimited RFantibody contig string.

    Raises:
        InvalidRequestError: ``value_invalid`` when the released syntax cannot represent the placements exactly (a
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


def _cdist(x: Tensor, y: Tensor) -> Tensor:
    r"""Compute pairwise distances, promoting CPU half/bfloat16 inputs for unsupported kernels."""
    dtype = x.dtype
    if x.device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
        return torch.cdist(x.to(dtype=torch.float32), y.to(dtype=torch.float32)).to(dtype=dtype)
    return torch.cdist(x, y)


class RfAntibodyPoseDict(dict):
    r"""Dictionary with attribute-style access used by the upstream RF2 helpers."""

    def __getattr__(self, attr):
        try:
            return self[attr]
        except KeyError as exc:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{attr}'") from exc

    def __setattr__(self, attr, value):
        self[attr] = value

    def __delattr__(self, attr):
        try:
            del self[attr]
        except KeyError as exc:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{attr}'") from exc


def check_for_nans(func):
    r"""Decorator that rejects NaN values in the output of ``func``."""

    @functools.wraps(func)
    def wrapper_check_for_nans(*args, **kwargs):
        result = func(*args, **kwargs)
        if isinstance(result, torch.Tensor):
            tensors = (result,)
        elif isinstance(result, (tuple, list)):
            tensors = tuple(x for x in result if isinstance(x, torch.Tensor))
        elif isinstance(result, dict):
            tensors = tuple(v for v in result.values() if isinstance(v, torch.Tensor))
        else:
            raise ValueError("Function did not return a tensor or a tuple/list/dict of tensors")
        for tensor in tensors:
            if torch.isnan(tensor).any():
                raise ValueError(f"NaN values detected in output of {func.__name__}")
        return result

    return wrapper_check_for_nans


def to_device(func):
    r"""Decorator moving tensor results to the ``device`` keyword argument."""

    @functools.wraps(func)
    def wrapper_to_device(*args, **kwargs):
        device = kwargs.pop("device", "cpu")

        def move_to_device(item):
            if isinstance(item, torch.Tensor):
                return item.to(device, non_blocking=True)
            if isinstance(item, (list, tuple)):
                return type(item)(move_to_device(x) for x in item)
            if isinstance(item, dict):
                return {key: move_to_device(value) for key, value in item.items()}
            return item

        return move_to_device(func(*args, **kwargs))

    return wrapper_to_device


def random_round(number):
    r"""Randomly round a number up or down to the nearest integer."""
    return np.floor(number).astype(int) + np.random.randint(0, 2)


def mask_hotspots(pose, show_proportion: float) -> torch.Tensor:
    r"""Clone pose hotspots and hide a random fraction according to ``show_proportion``."""
    if not (0 <= show_proportion <= 1):
        raise ValueError("Proportion must be between 0 and 1")
    hotspots = torch.clone(pose.hotspots)
    if hotspots.sum() == 0:
        return hotspots
    active_indices = np.where(hotspots.detach().cpu().numpy())[0]
    hide_proportion = 1 - show_proportion
    num_to_hide = min(int(random_round(hide_proportion * len(active_indices))), len(active_indices))
    if num_to_hide > 0:
        indices_to_convert = np.random.choice(active_indices, size=num_to_hide, replace=False)
        hotspots[indices_to_convert] = False
    return hotspots


def get_cdr_hotspots(pose, cutoff=8) -> torch.Tensor:
    r"""Mark target residues within ``cutoff`` angstrom C-beta to C-beta of a CDR loop residue."""
    if pose.target_length == 0:
        return torch.zeros(pose.length, dtype=torch.bool)
    if pose.cdrs.mask_1d.sum() == 0:
        raise ValueError("RfAntibodyPose has no CDR residues")
    coordinates = pose.xyz.clone()
    beta_carbon = get_cb(coordinates[None])[0]
    coordinates[~pose.atom_mask[:, 4], 4] = beta_carbon[~pose.atom_mask[:, 4]]
    distance = _cdist(coordinates[pose.target_mask, 4], coordinates[pose.cdrs.mask_1d, 4])
    distance = torch.min(distance, dim=1).values
    hotspots = torch.zeros(pose.length, dtype=torch.bool)
    hotspots[pose.target_mask] = torch.as_tensor(distance < cutoff, dtype=torch.bool)
    return hotspots


def center_and_realign_missing(coordinates, template_atom_mask):
    r"""Center a coordinate set on its resolved C-alpha atoms and relocate missing residues."""
    length = coordinates.shape[0]

    mask = template_atom_mask[:, :3].all(dim=-1)  # True for valid atom (L)

    # center c.o.m at the origin
    center_ca = (mask[..., None] * coordinates[:, 1]).sum(dim=0) / (mask[..., None].sum(dim=0) + 1e-5)  # (3)
    coordinates = torch.where(mask.view(length, 1, 1), coordinates - center_ca.view(1, 1, 3), coordinates)

    # move missing residues to the closest valid residues
    existing = torch.where(mask)[0]  # L_sub
    distance = (torch.arange(length, device=coordinates.device)[:, None] - existing[None, :]).abs()  # (L, Lsub)
    nearest = torch.argmin(distance, dim=-1)  # L
    nearest_index = torch.gather(existing, 0, nearest)
    offset_ca = torch.gather(coordinates[:, 1], 0, nearest_index.reshape(length, 1).expand(-1, 3))
    coordinates = torch.where(mask.view(length, 1, 1), coordinates, coordinates + offset_ca.reshape(length, 1, 3))

    return coordinates


def get_initial_template_coordinates(template_coordinates, template_atom_mask, random_noise=5.0):
    r"""Fill missing template coordinates with noisy ideal coordinates and center/realign them."""
    num_templates, length = template_coordinates.shape[:2]
    initial = (
        INIT_CRDS.reshape(1, 1, 27, 3).repeat(num_templates, length, 1, 1)
        + torch.rand(num_templates, length, 1, 3) * random_noise
    )
    initial = initial.to(device=template_coordinates.device, dtype=template_coordinates.dtype)
    template_coordinates = torch.where(template_coordinates.isnan(), initial, template_coordinates)
    template_coordinates = template_coordinates.clone()
    for index in range(template_coordinates.shape[0]):
        template_coordinates[index] = center_and_realign_missing(template_coordinates[index], template_atom_mask[index])
    return template_coordinates


def check_if_remarked(pdb_path: str) -> bool:
    r"""Return whether a PDB file starts with REMARK annotation lines."""
    with open(pdb_path) as pdb_file:
        for line in pdb_file:
            if line.startswith("REMARK"):
                return True
    return False


def get_pdblines(pose, b_factors=None) -> list:
    r"""Serialise a pose to HLT PDB ATOM and TER lines."""
    pdblines = []
    atom_serial = 1
    sequence_tokens = pose.seq.cpu().long().clamp(0, len(TOKENS) - 1)
    geometry_rows = ATOM14_ROWS_BY_TOKEN[sequence_tokens]
    atoms = pose.xyz.cpu()
    pdb_idx = pose.pdb_idx
    if b_factors is None:
        b_factors = torch.zeros(pose.length)
    else:
        b_factors = b_factors.cpu() if torch.is_tensor(b_factors) else torch.as_tensor(b_factors)
    for residue_row, token_id in enumerate(geometry_rows):
        geometry_row = int(token_id)
        num_atoms = atoms.shape[-2]
        if num_atoms not in (3, 14, 27):
            raise ValueError("Wrong number of atoms in xyz coordinates (must be 3, 14 or 27)")
        atom_names = aa2long[geometry_row]
        if (
            geometry_row == aa2num["HIS"]
            and torch.linalg.norm(atoms[residue_row, 9, :] - atoms[residue_row, 5, :]) < 1.7
        ):
            atom_names = (
                " N  ",
                " CA ",
                " C  ",
                " O  ",
                " CB ",
                " CG ",
                " NE2",
                " CD2",
                " CE1",
                " ND1",
                None,
                None,
                None,
                None,
                " H  ",
                " HA ",
                "1HB ",
                "2HB ",
                " HD2",
                " HE1",
                " HD1",
                None,
                None,
                None,
                None,
                None,
                None,
            )
        for atom_index, atom_name in enumerate(atom_names):
            if (
                atom_index < num_atoms
                and atom_name is not None
                and not torch.isnan(atoms[residue_row, atom_index, :]).any()
            ):
                pdblines.append(
                    "%-6s%5s %4s %3s %s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f\n"
                    % (
                        "ATOM",
                        atom_serial,
                        atom_name,
                        num2aa[geometry_row],
                        pdb_idx[residue_row][0],
                        pdb_idx[residue_row][1],
                        atoms[residue_row, atom_index, 0],
                        atoms[residue_row, atom_index, 1],
                        atoms[residue_row, atom_index, 2],
                        1.0,
                        b_factors[residue_row],
                    )
                )
                atom_serial += 1
    pdblines.append("TER\n")
    return pdblines


def get_done_list(config) -> list:
    r"""List already completed output tags from a configuration object or mapping."""
    output = config["output"] if hasattr(config, "__getitem__") and "output" in config else config.output

    def get(key):
        return output[key] if isinstance(output, dict) else getattr(output, key)

    pdb_dir = get("pdb_dir")
    quiver = get("quiver")
    if pdb_dir is not None:

        def strip(x: str) -> str:
            return os.path.splitext(os.path.basename(x))[0]

        return [strip(i)[:-5] for i in glob.glob(f"{pdb_dir}/*_best.pdb")]
    if quiver is not None:
        try:
            from rfantibody.util.quiver import Quiver  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Quiver output listing requires the optional Quiver package") from exc
        return Quiver(f"{quiver}", mode="r").tags
    raise ValueError("Must specify output.pdb_dir or output.quiver")


def writepdb(filename, atoms, sequence_tokens, chain_lengths, pdb_indices=None, b_factors=None):
    r"""Write a multi-chain atom coordinate tensor to a PDB file."""
    with open(filename, "w") as f:
        atom_serial = 1
        sequence_tokens_cpu = sequence_tokens.cpu().squeeze(0)
        geometry_rows = ATOM14_ROWS_BY_TOKEN[sequence_tokens_cpu.long().clamp(0, len(TOKENS) - 1)]
        coordinates_cpu = atoms.cpu().squeeze(0)

        L = sum(chain_lengths)
        oligomer_count = sequence_tokens.shape[0] // L
        chain_lengths = chain_lengths * oligomer_count

        if b_factors is None:
            b_factors = torch.zeros(coordinates_cpu.shape[0])
        if pdb_indices is None:
            pdb_indices = 1 + torch.arange(coordinates_cpu.shape[0])

        b_factors = torch.clamp(b_factors.cpu(), 0, 100)
        chain_index, residue_index = 0, 0
        for residue_row, token_id in enumerate(geometry_rows):
            geometry_row = int(token_id)
            num_atoms = coordinates_cpu.shape[-2]
            if num_atoms != 14 and num_atoms != 27:
                raise ValueError(f"bad atom size {tuple(atoms.shape)}")

            atom_names = aa2long[geometry_row]

            # his protonation state hack
            if (
                geometry_row == aa2num["HIS"]
                and torch.linalg.norm(coordinates_cpu[residue_row, 9, :] - coordinates_cpu[residue_row, 5, :]) < 1.7
            ):
                atom_names = (
                    " N  ",
                    " CA ",
                    " C  ",
                    " O  ",
                    " CB ",
                    " CG ",
                    " NE2",
                    " CD2",
                    " CE1",
                    " ND1",
                    None,
                    None,
                    None,
                    None,
                    " H  ",
                    " HA ",
                    "1HB ",
                    "2HB ",
                    " HD2",
                    " HE1",
                    " HD1",
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )  # his_d

            for atom_index, atom_name in enumerate(atom_names):
                if (
                    atom_index < num_atoms
                    and atom_name is not None
                    and not torch.isnan(coordinates_cpu[residue_row, atom_index, :]).any()
                ):
                    f.write(
                        "%-6s%5s %4s %3s %s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f\n"
                        % (
                            "ATOM",
                            atom_serial,
                            atom_name,
                            num2aa[geometry_row],
                            PDB_CHAIN_IDS[chain_index],
                            residue_index + 1,
                            coordinates_cpu[residue_row, atom_index, 0],
                            coordinates_cpu[residue_row, atom_index, 1],
                            coordinates_cpu[residue_row, atom_index, 2],
                            1.0,
                            b_factors[residue_row],
                        )
                    )
                    atom_serial += 1

            residue_index += 1
            if chain_index < len(chain_lengths) and residue_index == chain_lengths[chain_index]:
                chain_index += 1
                residue_index = 0


def split_remark(line: str):
    r"""Split a Chothia remark line into its chain id and residue number."""
    parts = line.split()
    return (parts[3][0], int(parts[2]))


def parse_hlt_remarked(pdb_path: str) -> RfAntibodyPoseDict:
    r"""Parse an HLT remarked PDB file into a RfAntibodyPoseDict."""
    with open(pdb_path) as f:
        lines = f.readlines()
    return parse_hlt_lines(lines)


def parse_hlt_lines(lines: list[str]) -> RfAntibodyPoseDict:
    r"""Parse PDB lines with REMARK CDR labels, reorder to THL, and fix duplicate residues."""
    sequence_tokens, pdb_idx, coordinate_array = parse_pdblines(lines)
    if not all(i[0] in ["H", "L", "T"] for i in pdb_idx):
        raise ValueError("Not all chains are H,L,T")
    cdr_masks = get_cdr_masks_from_remarks(pdb_idx, lines)
    atom_mask = torch.logical_not(torch.isnan(coordinate_array[..., 0]))
    pose_dict = RfAntibodyPoseDict(
        {
            "xyz": coordinate_array,
            "atom_mask": atom_mask,
            "idx": torch.tensor([i[1] for i in pdb_idx], dtype=torch.int64),
            "seq": torch.tensor(sequence_tokens, dtype=torch.long),
            "pdb_idx": pdb_idx,
            "cdr_masks": cdr_masks,
        }
    )
    fix_any_duplicates(pose_dict)
    reorder_chains_to_thl(pose_dict)
    return pose_dict


def parse_pdblines(lines: list[str]):
    r"""Parse ATOM lines into sequence, pdb index tuples, and a (L, 27, 3) coordinate tensor."""
    residue_rows = [(line[22:26], line[17:20]) for line in lines if line[:4] == "ATOM" and line[12:16].strip() == "CA"]
    sequence_tokens = torch.tensor(
        [rfantibody_residue_token_id(residue[1]) for residue in residue_rows], dtype=torch.long
    )
    pdb_idx = [
        (line[21:22].strip(), int(line[22:26].strip()))
        for line in lines
        if line[:4] == "ATOM" and line[12:16].strip() == "CA"
    ]
    coordinate_array = torch.full((len(residue_rows), 27, 3), float("nan"), dtype=torch.float32)
    pdb_index_lookup = {k: i for i, k in enumerate(pdb_idx)}
    for line in lines:
        if line[:4] == "ATOM":
            chain_id, residue_number = line[21:22].strip(), int(line[22:26])
            atom_name = " " + line[12:16].strip().ljust(3)
            residue_name = line[17:20]
            residue_key = (chain_id, residue_number)
            if residue_key in pdb_index_lookup and residue_name in aa2num:
                residue_row_index = pdb_index_lookup[residue_key]
                for atom_index, target_atom_name in enumerate(aa2long[aa2num[residue_name]]):
                    if target_atom_name is not None and target_atom_name.strip() == atom_name.strip():
                        coordinate_array[residue_row_index, atom_index, :] = torch.tensor(
                            [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=torch.float32
                        )
                        break
    return sequence_tokens, pdb_idx, coordinate_array


def get_cdr_masks_from_remarks(pdb_idx: list, lines: list[str]) -> dict:
    r"""Parse REMARK PDBinfo-LABEL lines into boolean CDR masks."""
    cdr_pdb_indices = []
    cdr_names = ["H1", "H2", "H3", "L1", "L2", "L3"]
    cdr_masks = {loop_name: torch.zeros(len(pdb_idx), dtype=torch.bool) for loop_name in cdr_names}
    for remark_line in lines:
        if remark_line.startswith("REMARK PDBinfo-LABEL"):
            remark_line = remark_line.strip()
            cdr_pdb_indices.append(split_remark(remark_line))
            loop_name = remark_line[27:29].upper()
            if loop_name in cdr_names and len(pdb_idx) > 0:
                residue_position = int(remark_line[21:26]) - 1
                if 0 <= residue_position < len(pdb_idx):
                    cdr_masks[loop_name][residue_position] = True
    # The upstream strict equality applies to genuine remarked files; permit
    # sequence-only inputs whose reminders are absent.
    if (
        len(pdb_idx)
        and torch.any(torch.stack(list(cdr_masks.values())), dim=0).sum() != len(cdr_pdb_indices)
        and len(cdr_pdb_indices) > 0
    ):
        raise ValueError("Not all cdr residues found in file. Remark indexing is bad")
    return cdr_masks


def fix_any_duplicates(pdb: RfAntibodyPoseDict) -> None:
    r"""Drop duplicate consecutive residues, keeping the first copy."""
    if len(pdb["pdb_idx"]) == len(set(pdb["pdb_idx"])):
        return
    mask = torch.ones(len(pdb["pdb_idx"]), dtype=torch.bool)
    for i in range(len(pdb["pdb_idx"]) - 1):
        if pdb["pdb_idx"][i] == pdb["pdb_idx"][i + 1]:
            mask[i + 1] = False
    pdb["pdb_idx"] = [i for i, m in zip(pdb["pdb_idx"], mask) if m]
    pdb["seq"] = pdb["seq"][mask]
    pdb["atom_mask"] = pdb["atom_mask"][mask]
    pdb["xyz"] = pdb["xyz"][mask]
    pdb["idx"] = pdb["idx"][mask]
    pdb["cdr_masks"] = {k: v[mask] for k, v in pdb["cdr_masks"].items()}


def parse_json(json_path: str) -> list[tuple[RfAntibodyPoseDict, str]]:
    r"""Parse a JSON antibody-target dataset into ``(RfAntibodyPoseDict, tag)`` entries."""
    with open(json_path) as f:
        data = json.load(f)
    return [(_parse_json_entry(entry), tag) for tag, entry in data.items()]


def reorder_chains_to_thl(pdb: RfAntibodyPoseDict) -> None:
    r"""Reorder chains in place from HLT to internal THL order."""
    target_indices = [i for i, (chain, _) in enumerate(pdb["pdb_idx"]) if chain == "T"]
    heavy_indices = [i for i, (chain, _) in enumerate(pdb["pdb_idx"]) if chain == "H"]
    light_indices = [i for i, (chain, _) in enumerate(pdb["pdb_idx"]) if chain == "L"]
    if len(target_indices) == 0:
        return
    new_order = target_indices + heavy_indices + light_indices
    new_order_tensor = torch.tensor(new_order, dtype=torch.long)
    pdb["pdb_idx"] = [pdb["pdb_idx"][i] for i in new_order]
    pdb["seq"] = pdb["seq"][new_order_tensor]
    pdb["xyz"] = pdb["xyz"][new_order_tensor]
    pdb["atom_mask"] = pdb["atom_mask"][new_order_tensor]
    pdb["idx"] = pdb["idx"][new_order_tensor]
    pdb["cdr_masks"] = {k: v[new_order_tensor] for k, v in pdb["cdr_masks"].items()}
    if "hotspots" in pdb:
        pdb["hotspots"] = pdb["hotspots"][new_order_tensor]


@dataclass
class RfAntibodyPose:
    r"""Antibody-target pose with coordinates, canonical sequence tokens, CDR masks, and chain masks."""

    xyz: torch.Tensor
    seq: torch.Tensor
    atom_mask: torch.Tensor
    cdrs: RfAntibodyCdrMasks
    idx: torch.Tensor
    chain_dict: OrderedDict[str, torch.Tensor]
    hotspots: torch.Tensor | None = field(default=None, init=True)

    @property
    def length(self) -> int:
        return len(self.xyz)

    @property
    def antibody_length(self) -> int:
        return int(self.antibody_mask.sum())

    @property
    def target_length(self) -> int:
        return int(self.target_mask.sum())

    @property
    def num_atoms(self) -> int:
        return self.xyz.shape[1]

    def __post_init__(self):
        if self.hotspots is None:
            self.hotspots = get_cdr_hotspots(self)
        attributes_to_check = {
            "seq": self.seq,
            "atom_mask": self.atom_mask,
            "hotspots": self.hotspots,
            "idx": self.idx,
        }
        attributes_to_check.update(zip(self.cdrs.cdr_names(), self.cdrs.cdrs))
        for attr_name, tensor in attributes_to_check.items():
            if tensor.shape[0] != self.length:
                raise ValueError(f"{attr_name} length ({tensor.shape[0]}) does not match pose length ({self.length})")
        if self.num_atoms not in [3, 14, 27]:
            raise ValueError(
                "xyz coordinates are wrong shape. Need either with hydrogens (27 atoms) or without (14 atoms), "
                "or without sidechains (3 atoms)"
            )
        if self.hotspots[self.antibody_mask].sum() != 0:
            raise ValueError("Antibody chains do not have hotspots. These are defined on the target")
        if any(value[self.target_mask].sum() != 0 for value in self.cdrs.cdrs):
            raise ValueError("Target chains do not have CDR residues")

    @property
    def xyz27(self) -> torch.Tensor:
        if self.num_atoms == 27:
            return self.xyz
        npad = 27 - self.num_atoms
        return F.pad(self.xyz, (0, 0, 0, npad), "constant", 0)

    @property
    def xyz14(self) -> torch.Tensor:
        if self.num_atoms == 3:
            return F.pad(self.xyz, (0, 0, 0, 11), "constant", 0)
        return self.xyz[:, :14]

    @property
    def mask27(self) -> torch.Tensor:
        if self.atom_mask.shape[1] == 27:
            return self.atom_mask
        return F.pad(self.atom_mask, (0, 0, 0, 13), "constant", False)

    @property
    def mask14(self) -> torch.Tensor:
        if self.atom_mask.shape[1] >= 14:
            return self.atom_mask[:, :14]
        return F.pad(self.atom_mask, (0, 14 - self.atom_mask.shape[1]), "constant", False)

    @property
    def chains_present(self) -> list:
        chain_positions = {}
        for ch, mask in self.chain_dict.items():
            if mask.sum() > 0:
                chain_positions[ch] = torch.where(mask)[0][0].item()
        return sorted(chain_positions.keys(), key=lambda ch: chain_positions[ch])

    @property
    def target_mask(self) -> torch.Tensor:
        return self.chain_dict["T"]

    @property
    def antibody_mask(self) -> torch.Tensor:
        return ~self.target_mask

    @property
    def framework_mask(self) -> torch.Tensor:
        return ~self.target_mask & ~self.cdrs.mask_1d

    @property
    def pdb_idx(self) -> list:
        chains = [""] * self.length
        for ch, mask in self.chain_dict.items():
            indices = torch.where(mask)[0]
            for i in indices:
                chains[int(i)] = ch
        return list(zip(chains, self.idx.tolist()))

    def pdblines(self, b_factors=None) -> list:
        return get_pdblines(self, b_factors=b_factors)

    @property
    def same_chain(self) -> torch.Tensor:
        same_chain = torch.zeros((self.length, self.length), dtype=torch.bool)
        same_chain[: self.target_length, : self.target_length] = True
        same_chain[self.target_length :, self.target_length :] = True
        return same_chain

    def binder_len(self) -> int:
        r"""Return the combined heavy- and light-chain residue count."""
        return self.antibody_length

    def get_chain_idx(self) -> np.ndarray:
        r"""Return the chain letter of every pose row in the pose's row order."""
        chains = np.full(self.length, "", dtype=object)
        for chain in ("H", "L", "T"):
            chains[self.chain_dict[chain].detach().cpu().numpy().astype(bool)] = chain
        return chains.astype(str)

    def get_interchain_mask(self) -> torch.Tensor:
        r"""Return the heavy-light inter-chain mask excluding target contacts."""
        mask = torch.zeros((self.length, self.length), dtype=torch.bool, device=self.xyz.device)
        if not (self.chain_dict["H"].any() and self.chain_dict["L"].any()):
            return mask
        heavy = self.chain_dict["H"].to(device=mask.device).bool()
        light = self.chain_dict["L"].to(device=mask.device).bool()
        mask[heavy[:, None] & light[None, :]] = True
        mask[light[:, None] & heavy[None, :]] = True
        return mask

    def get_loop_map(self) -> dict[str, list[int]]:
        r"""Map each CDR name to its 1-indexed absolute pose row positions."""
        return {
            loop: (torch.where(getattr(self.cdrs, loop))[0] + 1).tolist()
            for loop in ("H1", "H2", "H3", "L1", "L2", "L3")
        }

    def parse_design_mask(self, design_loops: str | list[str] | tuple[str, ...] | None = None) -> torch.Tensor:
        r"""Return a boolean row mask for the CDR loops named in loop directives."""
        if design_loops is None:
            entries = [f"{loop}:" for loop in ("H1", "H2", "H3", "L1", "L2", "L3")]
        elif isinstance(design_loops, str):
            entries = design_loops.split(",")
        else:
            entries = []
            for value in design_loops:
                entries.extend(str(value).split(","))
        mask = torch.zeros(self.length, dtype=torch.bool, device=self.xyz.device)
        for entry in entries:
            name = str(entry).split(":", 1)[0].strip().upper()
            if name in ("H1", "H2", "H3", "L1", "L2", "L3"):
                mask |= getattr(self.cdrs, name).to(device=mask.device).bool()
        return mask

    def parse_hotspots(self, hotspot_res: str | Sequence[object] | np.ndarray | torch.Tensor | None) -> torch.Tensor:
        r"""Return a row mask for target hotspot addresses ``T<number>`` or ``(chain, number)`` pairs."""
        if hotspot_res is None:
            return torch.zeros(self.length, dtype=torch.bool, device=self.xyz.device)
        if isinstance(hotspot_res, torch.Tensor):
            mask = hotspot_res.detach().to(device=self.xyz.device, dtype=torch.bool).reshape(-1)
            if mask.numel() != self.length:
                raise ValueError("hotspot mask length does not match pose length")
            return mask
        if isinstance(hotspot_res, np.ndarray):
            return torch.as_tensor(hotspot_res.astype(bool).reshape(-1), device=self.xyz.device)
        if isinstance(hotspot_res, str):
            items: Sequence[object] = [
                item.strip() for item in hotspot_res.replace(" ", ",").split(",") if item.strip()
            ]
        else:
            items = hotspot_res
        lookup: set[tuple[str, int]] = set()
        for item in items:
            if isinstance(item, str):
                chain_text, number = item[0], item[1:]
            else:
                pair = cast(Sequence[object], item)
                chain_text, number = pair[0], pair[1]  # type: ignore
            lookup.add((str(chain_text), int(cast(int | str, number))))
        mask = torch.zeros(self.length, dtype=torch.bool, device=self.xyz.device)
        for row, (chain, number) in enumerate(self.pdb_idx):
            if (str(chain), int(number)) in lookup and bool(self.target_mask[row]):
                mask[row] = True
        return mask

    def to_diffusion_inputs(self):
        r"""Return 27-atom coordinates, canonical sequence ids, and atom masks in pose row order."""
        return RfAntibodyPoseDict(
            xyz_true=self.xyz27.detach().clone(),
            seq_true=self.seq.detach().clone(),
            atom_mask=self.mask27.detach().clone(),
        )

    def adjust_loop_lengths(self, design_loops=None, *, antibody_config=None, rng=None) -> None:
        r"""Adjust CDR loop lengths in place using loop length directives."""
        adjusted = adjust_pose_loop_lengths(self, design_loops, antibody_config=antibody_config, rng=rng)
        self.xyz = adjusted.xyz
        self.seq = adjusted.seq
        self.atom_mask = adjusted.atom_mask
        self.cdrs = adjusted.cdrs
        self.idx = adjusted.idx
        self.chain_dict = adjusted.chain_dict
        self.hotspots = adjusted.hotspots


@dataclass
class RfAntibodyCdrMasks:
    r"""Boolean masks for the six Chothia complementarity-determining regions."""

    H1: torch.Tensor
    H2: torch.Tensor
    H3: torch.Tensor
    L1: torch.Tensor
    L2: torch.Tensor
    L3: torch.Tensor

    def __post_init__(self):
        if not self.total_cdr_length == self.mask_1d.sum():
            raise ValueError("CDR definitions are overlapping")
        for mask in self.cdrs:
            if not self.is_contiguous(mask):
                raise ValueError("CDRs are discontiguous. This doesn't make sense")
        for mask in self.cdrs:
            if mask.shape[0] != self.length:
                raise ValueError(
                    "Masks for all 6 CDRs must all be provided (even when they are all False) "
                    "and must be the same length"
                )
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
                raise TypeError("CDR masks must be torch boolean tensors")

    @staticmethod
    def is_contiguous(mask: torch.Tensor) -> bool:
        transitions = torch.diff(
            mask.long(), prepend=torch.tensor([0], device=mask.device), append=torch.tensor([0], device=mask.device)
        )
        loop_starts = torch.sum(transitions == 1).item()
        return loop_starts <= 1

    @property
    def cdrs(self) -> list:
        return [self.H1, self.H2, self.H3, self.L1, self.L2, self.L3]

    @staticmethod
    def cdr_names() -> list:
        return ["H1", "H2", "H3", "L1", "L2", "L3"]

    @property
    def cdrs_present(self) -> list:
        return [self.cdr_names()[index] for index, mask in enumerate(self.cdrs) if mask.sum() > 0]

    @property
    def total_cdr_length(self) -> int:
        return int(sum([mask.sum() for mask in self.cdrs]))

    @property
    def mask_1d(self) -> torch.Tensor:
        return torch.any(torch.stack(self.cdrs), dim=0)

    @property
    def length(self) -> int:
        return self.H1.shape[0]


def combine_chains(*, H=None, L=None, T=None) -> RfAntibodyPose:
    r"""Combine heavy, light, and target chain poses into one HLT pose."""
    chains = [i for i in [H, L, T] if i is not None]
    attributes = ["xyz", "seq", "atom_mask", "hotspots", "idx"]
    combined_attrs = {attr: torch.cat([getattr(i, attr) for i in chains], dim=0) for attr in attributes}
    cdrs = concatenate_cdr_tensors(H, L, T)
    chain_dict = OrderedDict(
        {ch: torch.cat([i.chain_dict[ch] for i in chains if i is not None], dim=0) for ch in ["H", "L", "T"]}
    )
    return RfAntibodyPose(**combined_attrs, cdrs=cdrs, chain_dict=chain_dict)


def concatenate_cdr_tensors(H=None, L=None, T=None) -> RfAntibodyCdrMasks:
    r"""Concatenate CDR masks across the provided chain poses."""
    chains = [H, L, T]
    concatenated = {
        cdr: torch.cat([getattr(chain, cdr) for chain in chains if chain is not None])
        for cdr in ["H1", "H2", "H3", "L1", "L2", "L3"]
    }
    return RfAntibodyCdrMasks(**concatenated)


def get_chain(pose: RfAntibodyPose, chain: str) -> RfAntibodyPose:
    r"""Extract one chain from a combined pose."""
    if chain not in pose.chains_present:
        raise ValueError(f"{chain} chain is not present in this pose")
    return masked_pose(pose, pose.chain_dict[chain])


def masked_pose(pose: RfAntibodyPose, mask: torch.Tensor) -> RfAntibodyPose:
    r"""Apply a residue boolean mask, returning a new pose."""
    attributes = ["xyz", "seq", "atom_mask", "hotspots", "idx"]
    split_attrs = {attr: getattr(pose, attr)[mask] for attr in attributes}
    cdrs = RfAntibodyCdrMasks(**{ch: getattr(pose.cdrs, ch)[mask] for ch in pose.cdrs.cdr_names()})
    chain_dict = OrderedDict({ch: pose.chain_dict[ch][mask] for ch in ["H", "L", "T"]})
    return RfAntibodyPose(**split_attrs, cdrs=cdrs, chain_dict=chain_dict)


def reorder_pose_to_hlt(pose: RfAntibodyPose) -> RfAntibodyPose:
    r"""Reorder an internal THL pose into the standard HLT output order."""
    heavy_indices = torch.where(pose.chain_dict["H"])[0].tolist()
    light_indices = torch.where(pose.chain_dict["L"])[0].tolist()
    target_indices = torch.where(pose.chain_dict["T"])[0].tolist()
    new_order_tensor = torch.tensor(heavy_indices + light_indices + target_indices, dtype=torch.long)
    attributes = ["xyz", "seq", "atom_mask", "hotspots", "idx"]
    reordered_attrs = {attr: getattr(pose, attr)[new_order_tensor] for attr in attributes}
    cdrs = RfAntibodyCdrMasks(**{ch: getattr(pose.cdrs, ch)[new_order_tensor] for ch in pose.cdrs.cdr_names()})
    chain_dict = OrderedDict({ch: pose.chain_dict[ch][new_order_tensor] for ch in ["H", "L", "T"]})
    return RfAntibodyPose(**reordered_attrs, cdrs=cdrs, chain_dict=chain_dict)


def pose_from_remarked(pdb_path: str) -> RfAntibodyPose:
    r"""Build a pose from an HLT remarked PDB file."""
    return parsed_to_pose(parse_hlt_remarked(pdb_path))


def pose_from_pdblines(pdblines: list[str]) -> RfAntibodyPose:
    r"""Build a pose from pre-parsed PDB lines."""
    return parsed_to_pose(parse_hlt_lines(pdblines))


def parsed_to_pose(pose_dict: RfAntibodyPoseDict) -> RfAntibodyPose:
    r"""Convert a parsed PDB RfAntibodyPoseDict to a RfAntibodyPose."""
    if not {i[0] for i in pose_dict.pdb_idx}.issubset(["H", "L", "T"]):
        raise ValueError("There must only be H, L and T chains in the pdb file")
    chain_dict = masks_from_pdb_idx(pose_dict.pdb_idx)
    residue_indices = pose_dict.idx
    cdrs = RfAntibodyCdrMasks(**pose_dict.cdr_masks)
    hotspots = pose_dict["hotspots"] if "hotspots" in pose_dict else None
    return RfAntibodyPose(
        xyz=pose_dict.xyz,
        seq=pose_dict.seq,
        atom_mask=pose_dict.atom_mask,
        cdrs=cdrs,
        idx=residue_indices,
        chain_dict=chain_dict,
        hotspots=hotspots,
    )


def pose_from_rf_output(output: dict, input_pose: RfAntibodyPose) -> RfAntibodyPose:
    r"""Build a pose from the coordinates of one RF2 prediction."""
    coordinates = output["xyz_prev"][0] if output["xyz_prev"].dim() == 4 else output["xyz_prev"]
    return RfAntibodyPose(
        xyz=coordinates,
        seq=input_pose.seq,
        atom_mask=input_pose.atom_mask,
        cdrs=input_pose.cdrs,
        idx=input_pose.idx,
        chain_dict=input_pose.chain_dict,
        hotspots=input_pose.hotspots,
    )


def masks_from_pdb_idx(pdb_idx: list) -> OrderedDict[str, torch.Tensor]:
    r"""Make chain boolean masks from a pdb index list."""
    return OrderedDict({ch: torch.Tensor([i[0] == ch for i in pdb_idx]).bool() for ch in ["H", "L", "T"]})


def pose_to_remarked_pdblines(pose: RfAntibodyPose, b_factors=None, metrics=None) -> list:
    r"""Serialise a pose with REMARK CDR labels and optional SCORE metrics."""
    pdblines = pose.pdblines(b_factors=b_factors)
    for loop in pose.cdrs.cdr_names():
        for residue_position in pose.idx[getattr(pose.cdrs, loop)]:
            pdblines.append("REMARK PDBinfo-LABEL:%5s %s\n" % (int(residue_position.item()), loop))
    if metrics is not None:
        for k, v in metrics.items():
            if torch.is_tensor(v):
                v = v.mean()
            pdblines.append(f"SCORE {k}: {float(v):.2f}\n")
    return pdblines


def pdblines_to_pdb(pdblines: list, output_path: str) -> None:
    r"""Write PDB lines to a file, ensuring the ``.pdb`` suffix."""
    output_path = f"{output_path}.pdb" if output_path[-4:] != ".pdb" else output_path
    with open(output_path, "w") as f:
        f.writelines(pdblines)


def pose_generator(config) -> Iterator[tuple[RfAntibodyPose, str]]:
    r"""Yield ``(RfAntibodyPose, tag)`` pairs from JSON, remarked PDB, or a PDB directory."""
    inputs = _config_get(config, "input", config)
    values = (
        inputs.values()
        if isinstance(inputs, dict)
        else {name: getattr(inputs, name, None) for name in ("quiver", "pdb", "pdb_dir", "json")}.values()
    )
    if sum(1 for value in values if value is not None) != 1:
        raise ValueError("Must provide exactly one of quiver, remarked_pdb, pdb_dir, or json")
    json_path = _config_get(inputs, "json")
    quiver_path = _config_get(inputs, "quiver")
    pdb_path = _config_get(inputs, "pdb")
    pdb_dir = _config_get(inputs, "pdb_dir")
    if json_path is not None:
        for pose_dict, tag in parse_json(json_path):
            yield parsed_to_pose(pose_dict), tag
    elif quiver_path is not None:
        try:
            from rfantibody.util.quiver import Quiver  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Quiver input requires the optional Quiver package") from exc
        quiver = Quiver(quiver_path, mode="r")
        for tag in quiver.get_tags():
            yield pose_from_pdblines(quiver.get_pdblines(tag)), tag
    elif pdb_path is not None:
        if not check_if_remarked(pdb_path):
            raise ValueError(f"Only HLT remarked pdb files are currently supported. {pdb_path} is not remarked")
        yield pose_from_remarked(pdb_path), os.path.splitext(os.path.basename(pdb_path))[0]
    elif pdb_dir is not None:
        for candidate_path in glob.glob(os.path.join(pdb_dir, "*.pdb")):
            if not check_if_remarked(candidate_path):
                raise ValueError(
                    f"Only HLT remarked pdb files are currently supported. {candidate_path} is not remarked"
                )
            yield pose_from_remarked(candidate_path), os.path.splitext(os.path.basename(candidate_path))[0]


class RfAntibodyInputBuilder:
    r"""Class for handling conversion of a pose to canonical RF2 inputs."""

    def __init__(self, pose_to_input, config) -> None:
        self.pose_to_input = pose_to_input
        self.config = config
        self.coordinate_converter = RfAntibodyCoordinateConverter(canonical_to_source=ATOM14_ROWS_BY_TOKEN)

    @to_device
    def __call__(self, pose) -> tuple:
        inputs = self.pose_to_input(pose, self.config)
        check_inputs(inputs)
        num_templates, length = inputs.template_coordinates.shape[:2]
        inference = _config_get(self.config, "inference", self.config)
        seed = _config_get(inference, "seed", None)
        template_coordinates, true_coordinates, previous_coordinates = get_template_coordinates(inputs, seed=seed)
        sequence_tokens = inputs.seq
        latent_msa_features, msa_full, msa_mask, sequence_tokens_copy = make_msa(sequence_tokens, length)
        template_single_features = make_template_single_features(
            pose, sequence_tokens[None], inputs.hotspots, length, num_templates
        )
        template_pair_features, template_pair_mask = make_template_pair_features(inputs, template_coordinates, pose)
        template_torsion_features = make_template_torsion_features(
            template_coordinates,
            sequence_tokens[None],
            template_single_features,
            inputs.template_atom_mask,
            length,
            self.coordinate_converter,
        )
        same_chain = pose.same_chain
        _template_atom_mask, mask_recycle = make_template_masks(inputs, same_chain)
        network_input = {
            "msa_latent": latent_msa_features,
            "msa_full": msa_full,
            "seq": sequence_tokens,
            "idx": inputs.idx,
            "template_single_features": template_single_features,
            "template_pair_features": template_pair_features,
            "template_coordinates": template_coordinates,
            "template_torsion_features": template_torsion_features,
            "template_pair_mask": template_pair_mask,
            "same_chain": pose.same_chain,
        }
        return (
            network_input,
            previous_coordinates,
            mask_recycle,
            true_coordinates,
            inputs.mask_true,
            sequence_tokens_copy,
            msa_mask,
            inputs.unclamp,
            inputs.negative,
            inputs.idx,
        )


def check_inputs(inputs: RfAntibodyPoseDict) -> None:
    r"""Validate that sequence tokens are within the canonical 72-class vocabulary."""
    if inputs.seq.numel() and bool(torch.any((inputs.seq < 0) | (inputs.seq >= len(TOKENS)))):
        raise ValueError(f"token in sequence is out of range [0, {len(TOKENS) - 1}], max is {torch.max(inputs.seq)}")


@check_for_nans
def get_template_coordinates(inputs: RfAntibodyPoseDict, seed: int | None = None):
    r"""Initialise template coordinates and select the first template as the previous structure."""
    if seed is not None:
        torch.manual_seed(seed)
    template_coordinates = get_initial_template_coordinates(inputs.template_coordinates, inputs.template_atom_mask)
    true_coordinates = torch.nan_to_num(inputs.xyz_true)
    previous_coordinates = template_coordinates[0].clone()
    return template_coordinates, true_coordinates, previous_coordinates


@check_for_nans
def make_msa(sequence_tokens: torch.Tensor, L: int):
    r"""Build single-sequence latent and full MSA feature tensors from canonical token ids."""
    sequence_one_hot = F.one_hot(sequence_tokens.long(), num_classes=len(TOKENS))  # [1, L, len(TOKENS)]
    latent_msa_features = torch.zeros(
        (1, L, 2 * len(TOKENS) + 4), dtype=sequence_one_hot.dtype, device=sequence_tokens.device
    )
    latent_msa_features[:, :, : len(TOKENS)] = sequence_one_hot
    latent_msa_features[:, :, len(TOKENS) : 2 * len(TOKENS)] = sequence_one_hot
    msa_full = torch.zeros((1, L, len(TOKENS) + 3), dtype=sequence_one_hot.dtype, device=sequence_tokens.device)
    msa_full[:, :, : len(TOKENS)] = sequence_one_hot
    msa_mask = torch.ones_like(msa_full[:, :, 0])
    sequence_tokens_copy = sequence_tokens.clone()
    return latent_msa_features, msa_full, msa_mask, sequence_tokens_copy


@check_for_nans
def make_template_single_features(
    pose, sequence_tokens: torch.Tensor, hotspots: torch.Tensor, length: int, num_templates: int
) -> torch.Tensor:
    r"""Build per-template canonical single features with antibody masking, confidence plane, and hotspots."""
    sequence_one_hot = F.one_hot(sequence_tokens.long(), num_classes=len(TOKENS))
    template_single_features = torch.zeros(
        (num_templates, length, len(TOKENS) + 2),
        dtype=sequence_one_hot.dtype,
        device=sequence_one_hot.device,
    )
    template_single_features[:, :, : len(TOKENS)] = sequence_one_hot.repeat(num_templates, 1, 1)
    template_single_features[:, pose.antibody_mask, : len(TOKENS)] = 0
    template_single_features[:, pose.antibody_mask, len(TOKENS)] = 1
    template_single_features[:, pose.target_mask, len(TOKENS)] = 1
    template_single_features[:, pose.antibody_mask, len(TOKENS)] = 0
    template_single_features[0, :, len(TOKENS) + 1] = hotspots.to(
        device=template_single_features.device, dtype=template_single_features.dtype
    )
    return template_single_features


@check_for_nans
def make_template_pair_features(inputs: RfAntibodyPoseDict, template_coordinates: torch.Tensor, pose):
    r"""Build pairwise template features and mask antibody rows/columns."""
    template_atom_mask = inputs.template_atom_mask
    template_pair_mask = template_atom_mask[None, :, :, :3].all(dim=-1)
    template_pair_mask = template_pair_mask[:, :, None] * template_pair_mask[:, :, :, None]
    assert template_pair_mask.shape[1] == 1
    template_pair_mask[0, 0, -pose.antibody_length :, :] = False
    template_pair_mask[0, 0, :, -pose.antibody_length :] = False
    template_pair_features = kinematics.template_pair_features(template_coordinates.unsqueeze(0), template_pair_mask)
    template_pair_features = template_pair_features.squeeze(0)
    return template_pair_features, template_pair_mask


@check_for_nans
def make_template_torsion_features(
    template_coordinates: torch.Tensor,
    sequence_tokens: torch.Tensor,
    template_single_features: torch.Tensor,
    template_atom_mask: torch.Tensor,
    length: int,
    coordinates_converter: RfAntibodyCoordinateConverter,
) -> torch.Tensor:
    r"""Extract torsion features for each template from canonical token ids and coordinates."""
    del template_atom_mask
    template_sequence = template_single_features[..., : len(TOKENS)].argmax(dim=-1).reshape(-1, length)
    torsions, _, torsion_mask, _ = coordinates_converter.get_torsions(
        template_coordinates.reshape(-1, length, 27, 3), template_sequence
    )
    torsion_mask = torch.logical_and(torsion_mask, ~torch.isnan(torsions[..., 0]))
    torsions[torch.isnan(torsions)] = 0.0
    torsions = torsions.reshape(-1, length, 10, 2)
    torsion_mask = torsion_mask.reshape(-1, length, 10, 1)
    template_torsion_features = torch.cat((torsions, torsion_mask), dim=-1).reshape(-1, length, 30)
    return template_torsion_features


@check_for_nans
def make_template_masks(inputs: RfAntibodyPoseDict, same_chain: torch.Tensor):
    r"""Build the previous-template atom mask and same-chain recycling pair mask."""
    template_atom_mask = inputs.template_atom_mask[:1].clone()
    mask_recycle = template_atom_mask[:, :, :3].all(dim=-1)
    mask_recycle = mask_recycle[:, :, None] & mask_recycle[:, None, :]
    mask_recycle = same_chain.bool() & mask_recycle.bool()
    mask_recycle = mask_recycle.squeeze(0)
    return template_atom_mask, mask_recycle


def pose_to_inference_rf_input(pose, config) -> RfAntibodyPoseDict:
    r"""Generate inference RF2 inputs from a RfAntibodyPose object, masking antibody coordinates."""
    sequence_tokens = pose.seq
    true_coordinates = torch.clone(pose.xyz)
    true_atom_mask = torch.clone(pose.atom_mask)
    template_coordinates = torch.clone(pose.xyz)[None]
    template_atom_mask = torch.clone(pose.atom_mask)[None]
    template_coordinates[:, pose.antibody_mask] = float("nan")
    template_atom_mask[:, pose.antibody_mask] = False
    template_coordinates[:, pose.target_mask, 3:] = float("nan")
    template_atom_mask[:, pose.target_mask, 3:] = False
    residue_index = make_rf_index(pose)
    inference = _config_get(config, "inference", config)
    show_proportion = _config_get(inference, "hotspot_show_proportion", 0.1)
    hotspots = mask_hotspots(pose, show_proportion)
    return RfAntibodyPoseDict(
        {
            "seq": sequence_tokens,
            "template_coordinates": template_coordinates,
            "template_atom_mask": template_atom_mask,
            "idx": residue_index,
            "hotspots": hotspots,
            "xyz_true": true_coordinates,
            "mask_true": true_atom_mask,
            "negative": False,
            "unclamp": False,
        }
    )


def make_rf_index(pose) -> torch.Tensor:
    r"""Make the RF2 residue index feature with a 200-residue buffer before antibody chains."""
    residue_indices = []
    last_index = -1
    for chain_id in pose.chains_present:
        chain_mask = pose.chain_dict[chain_id]
        chain_length = int(chain_mask.sum().item())
        chain_indices = torch.arange(chain_length, dtype=torch.int64)
        if chain_id != "T":
            chain_indices = chain_indices + (last_index + 1) + 200
        last_index = int(chain_indices[-1].item()) if chain_length > 0 else last_index
        residue_indices.append(chain_indices)
    return torch.cat(residue_indices)


# ---------------------------------------------------------------------------
# Antibody pose, CDR, loop-directive, RF2 and ProteinMPNN helpers
# ---------------------------------------------------------------------------


def chothia_cdr_masks(
    input: Structure | RfAntibodyPose,
    *,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
    chain_map: Mapping[str, str] | None = None,
) -> dict[str, NDArray[np.bool_]]:
    r"""
    Compute Chothia CDR masks from numbering.

    For a [`Structure`][ofoldx.data.structure.Structure], masks cover protein components in
    structure component order. For a [`RfAntibodyPose`][ofoldx.models.rfantibody.processor.RfAntibodyPose],
    masks cover all pose rows in pose order.
    """
    config = RfAntibodyAntibodyConfig() if antibody_config is None else antibody_config
    if isinstance(input, RfAntibodyPose):
        chains = np.asarray([""] * input.length, dtype=object)
        for chain in ("H", "L", "T"):
            chains[input.chain_dict[chain].detach().cpu().numpy().astype(bool)] = chain
        numbers = input.idx.detach().cpu().numpy().astype(np.int64)
        return dict(_cdr_masks_from_numbering(chains.astype(str), numbers, config))
    if not isinstance(input, Structure):
        raise TypeError("chothia_cdr_masks expects a Structure or RfAntibodyPose")
    protein = np.flatnonzero(_protein_component_mask(input))
    all_masks = _structure_cdr_masks(input, config, chain_map)
    return {loop: mask[protein].copy() for loop, mask in all_masks.items()}


def structure_to_pose(
    structure: Structure,
    *,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
    chain_map: Mapping[str, str] | None = None,
    cdr_masks: Mapping[str, Sequence[bool] | NDArray[np.bool_]] | None = None,
    hotspots: str | Sequence[object] | np.ndarray | Tensor | None = None,
) -> RfAntibodyPose:
    r"""
    Convert a canonical HLT protein structure into an RF2 ``RfAntibodyPose``.

    The returned pose uses the internal target-first chain order expected by RF2
    preprocessing, while its ``chain_dict`` keeps the canonical ``H``, ``L``, ``T`` keys.
    Coordinates are placed in the 27-atom RF2 layout; absent atoms are ``NaN`` and masked.
    Sequence entries are canonical ``TOKENS`` token ids.
    """
    config = RfAntibodyAntibodyConfig() if antibody_config is None else antibody_config
    system = structure.system
    protein_mask = _protein_component_mask(structure)
    components = np.flatnonzero(protein_mask)
    if len(components) == 0:
        raise ValueError("structure contains no protein components")
    chains_all = _structure_component_chains(structure, config, chain_map)
    chains = chains_all[components]
    numbers = _structure_component_numbers(structure, components, chains)
    cdr_all = _structure_cdr_masks(structure, config, chain_map, cdr_masks)
    cdr = {loop: cdr_all[loop][components] for loop in _CDR_LOOP_NAMES}

    names = system.text("component", system.component_symbol[components])
    token_ids = np.array(
        [rfantibody_residue_token_id("MET" if str(name) == "MSE" else str(name)) for name in names],
        dtype=np.int64,
    )
    geometry_ids = np.array([_geometry_row(int(token)) for token in token_ids], dtype=np.int64)
    atom_names = system.text("atom", system.atom_symbol)
    pointer = system.component_atom_ptr
    count = len(components)
    coordinate_mask = structure.coordinate_mask
    coordinates = structure.coordinates
    coordinate_dtype = coordinates.dtype if np.issubdtype(coordinates.dtype, np.floating) else np.float32
    coordinate_array = np.full((count, 27, 3), np.nan, dtype=coordinate_dtype)
    atom_mask = np.zeros((count, 27), dtype=bool)
    for row, component in enumerate(components.tolist()):
        geometry_row = int(geometry_ids[row])
        slot_by_name: dict[str, int] = {}
        for slot, atom_name in enumerate(aa2long[geometry_row]):
            if atom_name is not None:
                slot_by_name[str(atom_name).strip()] = slot
        for atom in range(int(pointer[component]), int(pointer[component + 1])):
            slot_index = slot_by_name.get(str(atom_names[atom]).strip())
            if slot_index is None or slot_index >= 27 or not coordinate_mask[atom]:
                continue
            coordinate = coordinates[atom]
            if not np.isfinite(coordinate).all():
                continue
            coordinate_array[row, slot_index] = coordinate.astype(coordinate_dtype)
            atom_mask[row, slot_index] = True

    hotspot_mask = np.zeros(count, dtype=bool)
    if hotspots is not None:
        if torch.is_tensor(hotspots):
            hotspot_mask = cast(Tensor, hotspots).detach().cpu().numpy().astype(bool)
        elif isinstance(hotspots, np.ndarray):
            hotspot_mask = hotspots.astype(bool)
        else:
            lookup = {
                (str(chain), int(cast(int | str, number)))
                for chain, number in cast(Sequence[tuple[object, object]], hotspots)
            }
            hotspot_mask = np.array(
                [(str(chain), int(number)) in lookup for chain, number in zip(chains.tolist(), numbers.tolist())],
                dtype=bool,
            )
        if hotspot_mask.shape != (count,):
            fail("value_invalid", RequestRef("hotspots", str(hotspot_mask.shape)), expected=count)

    priority = np.array([{"T": 0, "H": 1, "L": 2}.get(str(chain), 3) for chain in chains.tolist()])
    order = np.argsort(priority, kind="stable")
    ordered_chains = chains[order]
    chain_dict = OrderedDict(
        (chain, torch.as_tensor(ordered_chains == chain, dtype=torch.bool)) for chain in ("H", "L", "T")
    )
    cdrs = RfAntibodyCdrMasks(**{loop: torch.as_tensor(cdr[loop][order], dtype=torch.bool) for loop in _CDR_LOOP_NAMES})
    pose = RfAntibodyPose(
        xyz=torch.as_tensor(coordinate_array[order]),
        seq=torch.as_tensor(token_ids[order], dtype=torch.int64),
        atom_mask=torch.as_tensor(atom_mask[order], dtype=torch.bool),
        cdrs=cdrs,
        idx=torch.as_tensor(numbers[order], dtype=torch.int64),
        chain_dict=chain_dict,
        hotspots=torch.as_tensor(hotspot_mask[order], dtype=torch.bool),
    )
    if hotspots is None and pose.target_length > 0 and pose.cdrs.mask_1d.any():
        with suppress(Exception):
            pose.hotspots = get_cdr_hotspots(pose)
    return pose


def pose_to_structure(
    pose: RfAntibodyPose,
    *,
    library: ComponentLibrary | None = None,
    evidence: CoordinateEvidence = CoordinateEvidence.PREDICTED,
) -> Structure:
    r"""
    Build a canonical protein structure carrying the coordinates, canonical sequence tokens, and chains of a pose.
    """
    library = configured_library() if library is None else library
    chains = [chain for chain in ("H", "L", "T") if bool(pose.chain_dict[chain].any())]
    if not chains:
        raise ValueError("pose contains no chains")
    sequences: dict[str, PolymerSequence] = {}
    placements: dict[str, str] = {}
    for chain in chains:
        indices = torch.where(pose.chain_dict[chain])[0].tolist()
        residue_names = []
        for row in indices:
            name = num2aa[_geometry_row(int(pose.seq[row]))]
            if name in ("MAS", "UNK"):
                name = "UNK"
            residue_names.append(str(name))
        sequences[chain] = PolymerSequence("polypeptide(L)", tuple(residue_names))
        placements[chain] = chain
    recipe = Recipe(sequences, placements)
    system = build_system(recipe, library)[0]
    structure = Structure.unobserved(system)

    # Resolve the pose row for each system component by chain and ordinal.
    system = structure.system
    instance_names = system.text("instance", system.instance_symbol)
    pointer = system.instance_component_ptr
    pose_rows_by_chain = {chain: torch.where(pose.chain_dict[chain])[0].tolist() for chain in ("H", "L", "T")}
    atom_names = system.text("atom", system.atom_symbol)
    row_for_component = np.full(len(system.component_symbol), -1, dtype=np.int64)
    for instance in range(len(system.instance_symbol)):
        chain = str(instance_names[instance])
        rows = pose_rows_by_chain.get(chain, [])
        for ordinal, component in enumerate(range(int(pointer[instance]), int(pointer[instance + 1]))):
            if ordinal < len(rows):
                row_for_component[component] = int(rows[ordinal])
    coordinate_rows: list[NDArray[np.float64]] = []
    atoms_list: list[int] = []
    comp_atom_ptr = system.component_atom_ptr
    for component in range(len(system.component_symbol)):
        row = int(row_for_component[component])
        if row < 0:
            continue
        geometry_row = _geometry_row(int(pose.seq[row]))
        slot_by_name = {
            str(name).strip(): slot for slot, name in enumerate(aa2long[geometry_row]) if name is not None and slot < 27
        }
        for atom in range(int(comp_atom_ptr[component]), int(comp_atom_ptr[component + 1])):
            slot = slot_by_name.get(str(atom_names[atom]).strip())
            if slot is None or not bool(pose.atom_mask[row, slot]):
                continue
            coordinate = pose.xyz[row, slot]
            if not bool(torch.isfinite(coordinate).all()):
                continue
            atoms_list.append(atom)
            coordinate_rows.append(coordinate.detach().cpu().double().numpy())
    if not atoms_list:
        return structure
    return replace_coordinates(
        structure,
        np.asarray(atoms_list, dtype=np.int64),
        np.asarray(coordinate_rows, dtype=np.float64),
        scope=np.ones(len(system.atom_symbol), dtype=bool),
        evidence=evidence,
    )[0]


def update_structure_from_pose(
    structure: Structure,
    pose: RfAntibodyPose,
    *,
    evidence: CoordinateEvidence = CoordinateEvidence.PREDICTED,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
    chain_map: Mapping[str, str] | None = None,
) -> Structure:
    r"""Replace structure coordinates of protein residues with the corresponding pose coordinates."""
    config = RfAntibodyAntibodyConfig() if antibody_config is None else antibody_config
    system = structure.system
    protein = np.flatnonzero(_protein_component_mask(structure))
    if len(protein) == 0:
        return structure
    chains = _structure_component_chains(structure, config, chain_map)[protein]
    pose_rows_by_chain = {chain: torch.where(pose.chain_dict[chain])[0].tolist() for chain in ("H", "L", "T")}
    cursor = dict.fromkeys(("H", "L", "T"), 0)
    row_for_component = np.full(len(system.component_symbol), -1, dtype=np.int64)
    for component, chain in zip(protein.tolist(), chains.tolist()):
        rows = pose_rows_by_chain.get(str(chain), [])
        position = cursor.get(str(chain), 0)
        if position < len(rows):
            row_for_component[component] = int(rows[position])
        cursor[str(chain)] = position + 1
    atom_names = system.text("atom", system.atom_symbol)
    pointer = system.component_atom_ptr
    atoms_list: list[int] = []
    coordinate_rows: list[NDArray[np.float64]] = []
    scope = np.zeros(len(system.atom_symbol), dtype=bool)
    for component in protein.tolist():
        row = int(row_for_component[component])
        start, stop = int(pointer[component]), int(pointer[component + 1])
        scope[start:stop] = True
        if row < 0:
            continue
        geometry_row = _geometry_row(int(pose.seq[row]))
        slot_by_name = {
            str(name).strip(): slot for slot, name in enumerate(aa2long[geometry_row]) if name is not None and slot < 27
        }
        for atom in range(start, stop):
            slot = slot_by_name.get(str(atom_names[atom]).strip())
            if slot is None or not bool(pose.atom_mask[row, slot]):
                continue
            coordinate = pose.xyz[row, slot]
            if not bool(torch.isfinite(coordinate).all()):
                continue
            atoms_list.append(atom)
            coordinate_rows.append(coordinate.detach().cpu().double().numpy())
    if not atoms_list:
        return structure
    return replace_coordinates(
        structure,
        np.asarray(atoms_list, dtype=np.int64),
        np.asarray(coordinate_rows, dtype=np.float64),
        scope=scope,
        evidence=evidence,
    )[0]


def pose_from_rf2_output(
    output: RfAntibodyRf2Output,
    pose: RfAntibodyPose,
    *,
    best_cycle: int | None = None,
) -> RfAntibodyPose:
    r"""Build a predicted pose from RF2 all-atom coordinates of the selected recycling cycle."""
    if best_cycle is None:
        coordinates = output.coordinates[0]
    else:
        coordinates = output.coordinate_cycles[int(best_cycle), 0]
    coordinates = coordinates.detach().cpu()
    atom_mask = torch.isfinite(coordinates).all(dim=-1)
    return RfAntibodyPose(
        xyz=coordinates.to(dtype=pose.xyz.dtype),
        seq=pose.seq.detach().cpu().clone(),
        atom_mask=atom_mask,
        cdrs=RfAntibodyCdrMasks(**{loop: getattr(pose.cdrs, loop).detach().cpu().clone() for loop in _CDR_LOOP_NAMES}),
        idx=pose.idx.detach().cpu().clone(),
        chain_dict=OrderedDict((chain, pose.chain_dict[chain].detach().cpu().clone()) for chain in ("H", "L", "T")),
        hotspots=(None if pose.hotspots is None else pose.hotspots.detach().cpu().clone()),
    )


def rf2_output_metrics(output: RfAntibodyRf2Output) -> dict[str, float]:
    r"""Summary metrics (pLDDT on 0--100, mean PAE, interface PAE, binder probability) for batch item 0."""
    return {
        "mean_plddt": float(output.predicted_lddt[0].detach().cpu().mean().item() * 100.0),
        "mean_pae": float(output.pae[0].detach().cpu().mean().item()),
        "interface_pae": float(output.interaction_pae[0].detach().cpu().mean().item()),
        "binder_probability": float(output.binder_probability[0].detach().cpu().mean().item()),
    }


def parse_design_loops(
    design_loops: str | Sequence[str] | None,
    *,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
) -> dict[str, str]:
    r"""Parse loop length directives such as ``"H3:5|8-10,L1:"`` into ``{loop: length_spec}``."""
    config = RfAntibodyAntibodyConfig() if antibody_config is None else antibody_config
    if design_loops is None:
        entries: list[str] = list(config.default_design_loops)
    elif isinstance(design_loops, str):
        entries = design_loops.split(",")
    else:
        entries = []
        for value in design_loops:
            entries.extend(str(value).split(","))
    directives: dict[str, str] = {}
    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue
        name, _, spec = entry.partition(":")
        loop = name.strip().upper()
        if loop not in _CDR_LOOP_NAMES:
            continue
        directives[loop] = spec.strip()
    return directives


def pose_design_mask(
    pose: RfAntibodyPose,
    design_loops: str | Sequence[str] | None = None,
    *,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
) -> Tensor:
    r"""Boolean mask over pose rows marking CDR loops named by the design-loop directives."""
    directives = parse_design_loops(design_loops, antibody_config=antibody_config)
    mask = torch.zeros(pose.length, dtype=torch.bool)
    for loop in directives:
        mask |= getattr(pose.cdrs, loop).bool()
    return mask


def adjust_pose_loop_lengths(
    pose: RfAntibodyPose,
    design_loops: str | Sequence[str] | None = None,
    *,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
    rng: object | None = None,
) -> RfAntibodyPose:
    r"""
    Expand or contract CDR loops of a pose according to upstream loop directives.

    Loops with an empty length specification keep their length. Contraction removes
    residues from the loop N terminus; expansion prepends residues with ideal backbone
    coordinates plus uniform noise, a three-atom backbone mask, and masked sequence ids.
    """
    directives = parse_design_loops(design_loops, antibody_config=antibody_config)
    if not directives:
        return pose
    chain_present = {
        "H": bool(pose.chain_dict["H"].any()),
        "L": bool(pose.chain_dict["L"].any()),
    }
    eligible = {
        loop: spec
        for loop, spec in directives.items()
        if spec and chain_present.get(loop[0], False) and bool(getattr(pose.cdrs, loop).any())
    }
    sampled = _sample_loop_lengths(eligible, rng=rng)
    if not sampled:
        return pose
    chain_order = list(pose.chains_present)
    init = torch.as_tensor(INIT_CRDS, dtype=pose.xyz.dtype, device=pose.xyz.device)

    rebuilt: dict[str, tuple[dict[str, Tensor], dict[str, Tensor]]] = {}

    def append_slice(
        adjusted_fields: dict[str, list[Tensor]],
        chain_fields: dict[str, Tensor],
        adjusted_loop_masks: dict[str, list[Tensor]],
        chain_loop_masks: dict[str, Tensor],
        start: int,
        stop: int,
    ) -> None:
        if stop <= start:
            return
        for key in adjusted_fields:
            adjusted_fields[key].append(chain_fields[key][start:stop])
        for loop in _CDR_LOOP_NAMES:
            adjusted_loop_masks[loop].append(chain_loop_masks[loop][start:stop])

    for chain in chain_order:
        chain_indices = torch.where(pose.chain_dict[chain])[0]
        chain_fields: dict[str, Tensor] = {
            "xyz": pose.xyz[chain_indices].clone(),
            "seq": pose.seq[chain_indices].clone(),
            "atom_mask": pose.atom_mask[chain_indices].clone(),
            "idx": pose.idx[chain_indices].clone(),
            "hotspots": (
                torch.zeros(len(chain_indices), dtype=torch.bool, device=pose.seq.device)
                if pose.hotspots is None
                else pose.hotspots[chain_indices].clone()
            ),
        }
        chain_loop_masks: dict[str, Tensor] = {
            loop: getattr(pose.cdrs, loop)[chain_indices].clone() for loop in _CDR_LOOP_NAMES
        }
        if chain in ("H", "L"):
            loop_order = [f"{chain}1", f"{chain}2", f"{chain}3"]
            modifications = []
            for loop in loop_order:
                mask = chain_loop_masks[loop]
                if loop not in sampled or not bool(mask.any()):
                    continue
                current = int(mask.sum().item())
                target = int(sampled[loop])
                if target == current:
                    continue
                positions = torch.where(mask)[0].tolist()
                if positions != list(range(positions[0], positions[-1] + 1)):
                    raise ValueError(f"CDR {loop} mask is not contiguous")
                modifications.append((loop, positions[0], positions[-1] + 1, current, target))
            if modifications:
                adjusted_fields: dict[str, list[Tensor]] = {
                    key: [] for key in ("xyz", "seq", "atom_mask", "idx", "hotspots")
                }
                adjusted_loop_masks: dict[str, list[Tensor]] = {loop: [] for loop in _CDR_LOOP_NAMES}
                cursor = 0
                for loop, start, stop, current, target in modifications:
                    append_slice(adjusted_fields, chain_fields, adjusted_loop_masks, chain_loop_masks, cursor, start)
                    difference = target - current
                    if difference > 0:
                        extra_coordinates = (
                            init.unsqueeze(0).repeat(difference, 1, 1)
                            + torch.rand(difference, 1, 3, dtype=pose.xyz.dtype, device=pose.xyz.device) * 5.0
                        )
                        extra_mask = torch.zeros((difference, 27), dtype=torch.bool, device=pose.seq.device)
                        extra_mask[:, :3] = True
                        adjusted_fields["xyz"].append(extra_coordinates)
                        adjusted_fields["seq"].append(
                            torch.full((difference,), _MASK_CLASS, dtype=pose.seq.dtype, device=pose.seq.device)
                        )
                        adjusted_fields["atom_mask"].append(extra_mask)
                        adjusted_fields["idx"].append(
                            torch.zeros(difference, dtype=pose.idx.dtype, device=pose.idx.device)
                        )
                        adjusted_fields["hotspots"].append(
                            torch.zeros(difference, dtype=torch.bool, device=pose.seq.device)
                        )
                        for name in _CDR_LOOP_NAMES:
                            value = torch.full((difference,), name == loop, dtype=torch.bool, device=pose.seq.device)
                            adjusted_loop_masks[name].append(value)
                        keep_start = start
                    elif difference < 0:
                        keep_start = start - difference
                    else:
                        keep_start = start
                    for key in adjusted_fields:
                        adjusted_fields[key].append(chain_fields[key][keep_start:stop])
                    for name in _CDR_LOOP_NAMES:
                        adjusted_loop_masks[name].append(chain_loop_masks[name][keep_start:stop])
                    cursor = stop
                append_slice(
                    adjusted_fields, chain_fields, adjusted_loop_masks, chain_loop_masks, cursor, len(chain_indices)
                )
                for key in adjusted_fields:
                    chain_fields[key] = (
                        torch.cat(adjusted_fields[key], dim=0) if adjusted_fields[key] else chain_fields[key][:0]
                    )
                for loop in _CDR_LOOP_NAMES:
                    chain_loop_masks[loop] = (
                        torch.cat(adjusted_loop_masks[loop], dim=0)
                        if adjusted_loop_masks[loop]
                        else chain_loop_masks[loop][:0]
                    )
        rebuilt[chain] = (chain_fields, chain_loop_masks)

    assembled_fields: dict[str, list[Tensor]] = {key: [] for key in ("xyz", "seq", "atom_mask", "idx", "hotspots")}
    loop_blocks: dict[str, list[Tensor]] = {loop: [] for loop in _CDR_LOOP_NAMES}
    chain_masks: dict[str, list[Tensor]] = {chain: [] for chain in ("H", "L", "T")}
    for chain in chain_order:
        chain_fields, chain_loop_masks = rebuilt[chain]
        for key in assembled_fields:
            assembled_fields[key].append(chain_fields[key])
        for loop in _CDR_LOOP_NAMES:
            loop_blocks[loop].append(chain_loop_masks[loop])
        length = len(chain_fields["seq"])
        for name in ("H", "L", "T"):
            chain_masks[name].append(torch.full((length,), name == chain, dtype=torch.bool, device=pose.seq.device))
    return RfAntibodyPose(
        xyz=torch.cat(assembled_fields["xyz"], dim=0),
        seq=torch.cat(assembled_fields["seq"], dim=0),
        atom_mask=torch.cat(assembled_fields["atom_mask"], dim=0),
        cdrs=RfAntibodyCdrMasks(**{loop: torch.cat(loop_blocks[loop], dim=0) for loop in _CDR_LOOP_NAMES}),
        idx=torch.cat(assembled_fields["idx"], dim=0),
        chain_dict=OrderedDict((chain, torch.cat(chain_masks[chain], dim=0)) for chain in ("H", "L", "T")),
        hotspots=torch.cat(assembled_fields["hotspots"], dim=0),
    )


def pose_loop_map(
    pose: RfAntibodyPose,
    *,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
) -> dict[str, list[int]]:
    r"""Map each CDR loop name to its 1-indexed positions in pose row order."""
    del antibody_config
    return {loop: (torch.where(getattr(pose.cdrs, loop))[0] + 1).tolist() for loop in _CDR_LOOP_NAMES}


def _geometry_row(token: int) -> int:
    r"""Map one canonical token id to the upstream geometry table row."""
    if 0 <= token < len(TOKENS):
        return int(ATOM14_ROWS_BY_TOKEN[token])
    return RFANTIBODY_RESIDUE_TYPE_INDEX["UNK"]


def _geometry_token(row: int) -> int:
    r"""Map one upstream geometry residue row to its canonical token id."""
    if 0 <= row < len(_GEOMETRY_TOKEN_IDS):
        return _GEOMETRY_TOKEN_IDS[row]
    return _UNKNOWN_CLASS


def _config_get(config, key, default=None):
    r"""Read one configuration value from a mapping or attribute object."""
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _parse_json_entry(entry: dict) -> RfAntibodyPoseDict:
    r"""Convert one JSON entry to a RfAntibodyPoseDict in T-H-L chain order."""
    target_data = entry["T"]
    target_length = len(target_data["seq"])
    target_sequence_tokens = torch.tensor(
        [_geometry_token(int(token)) for token in target_data["seq"]], dtype=torch.long
    )
    target_coordinates = torch.tensor(target_data["xyz"], dtype=torch.float32)
    if target_coordinates.ndim == 2:
        target_coordinates = target_coordinates.unsqueeze(1)
    target_mask = torch.tensor(target_data["mask"], dtype=torch.bool)
    target_residue_indices = torch.tensor(target_data["idx"], dtype=torch.int64)
    target_pdb_indices = [("T", i) for i in range(1, target_length + 1)]
    sequence_parts = [target_sequence_tokens]
    coordinate_parts = [target_coordinates]
    mask_parts = [target_mask]
    residue_index_parts = [target_residue_indices]
    pdb_index_parts = list(target_pdb_indices)
    atom_width = target_coordinates.shape[1]
    for chain_key, chain_letter in [("Hseq", "H"), ("Lseq", "L")]:
        sequence_text = entry.get(chain_key)
        if sequence_text:
            chain_length = len(sequence_text)
            sequence_parts.append(
                torch.tensor(
                    [_AA1_TO_TOKEN.get(str(amino_acid).upper(), _UNKNOWN_CLASS) for amino_acid in sequence_text],
                    dtype=torch.long,
                )
            )
            coordinate_parts.append(torch.full((chain_length, atom_width, 3), float("nan"), dtype=torch.float32))
            mask_parts.append(torch.zeros((chain_length, atom_width), dtype=torch.bool))
            residue_index_parts.append(torch.arange(1, chain_length + 1, dtype=torch.int64))
            pdb_index_parts.extend([(chain_letter, i) for i in range(1, chain_length + 1)])
    total_length = sum(part.shape[0] for part in sequence_parts)
    cdr_names = ["H1", "H2", "H3", "L1", "L2", "L3"]
    cdr_masks = {loop: torch.zeros(total_length, dtype=torch.bool) for loop in cdr_names}
    hotspots = torch.zeros(total_length, dtype=torch.bool)
    for index, hotspot_value in enumerate(entry.get("hotspots", [])):
        if hotspot_value is True or hotspot_value == "True" and index < total_length:
            hotspots[index] = True
    return RfAntibodyPoseDict(
        {
            "xyz": torch.cat(coordinate_parts, dim=0),
            "atom_mask": torch.cat(mask_parts, dim=0),
            "idx": torch.cat(residue_index_parts, dim=0),
            "seq": torch.cat(sequence_parts, dim=0),
            "pdb_idx": pdb_index_parts,
            "cdr_masks": cdr_masks,
            "hotspots": hotspots,
        }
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


def _default_placement(structure: Structure | None) -> RfAntibodyPlacements | None:
    r"""One group per source protein instance, each the whole instance."""
    if structure is None:
        return None
    pointer = structure.system.instance_component_ptr
    placements: PlacementSpec = {
        symbol: {symbol: ExistingSpan(symbol, 0, int(pointer[instance + 1] - pointer[instance]))}
        for instance, symbol in enumerate(_protein_instances(structure))
        if symbol is not None
    }
    return RfAntibodyPlacements(placements) if placements else None


def _validate_receptor_groups(placement: RfAntibodyPlacements) -> None:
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
    placement: RfAntibodyPlacements,
    rotations: Sequence[Tensor],
    *,
    bonds: Sequence[SymbolicBond],
    length: tuple[int, int] | None,
    library: ComponentLibrary | None,
    generator: np.random.Generator | None,
) -> _Realization:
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


def _realize_rows(
    placement: RfAntibodyPlacements,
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
        return [RFANTIBODY_GENERATED_COMPONENT] * len(rows)
    system = structure.system
    ids = system.text("component", system.component_symbol)
    return [RFANTIBODY_GENERATED_COMPONENT if row.source < 0 else str(ids[row.source]) for row in rows]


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
    entities: dict[str, PolymerSequence] = {}
    instances: dict[str, str] = {}
    for index in dict.fromkeys(instance_index):
        selected = [row for row in range(len(rows)) if instance_index[row] == index]
        entity = "rfantibody_entity_0" if units else f"rfantibody_entity_{index}"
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


def _row_links(structure: Structure | None, rows: Sequence[_Row], instance_index: Sequence[int]) -> list[bool]:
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
    placement: RfAntibodyPlacements,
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
    placement: RfAntibodyPlacements,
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
        (ids("bond", edge, int(flip)), () if is_outside else ids("bond", edge, int(not flip)))
        for edge, flip, is_outside in zip(edges, flipped, outside)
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
        leaving,  # type: ignore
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
    r"""The target's coordinates on the row-by-atom14 model axis, with their presence mask."""
    atom = slots.atom.reshape(-1, _ATOM14)
    mask = (atom >= 0) & target.coordinate_mask[np.maximum(atom, 0)]
    return np.where(mask[..., None], target.coordinates[np.maximum(atom, 0)], 0.0), mask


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
    r"""Upstream's residue index: the row plus 200 per earlier chain, so two chains never neighbour in sequence."""
    return np.arange(len(chain_index), dtype=np.int64) + 200 * chain_index


def _cyclic_rows(
    bonds: Sequence[SymbolicBond], realization: _Realization, placement: RfAntibodyPlacements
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
    r"""The atom14 names of one component id: its own table, else the unknown residue's (upstream's fallback)."""
    return RFANTIBODY_ATOM14_TABLE.get(component_id, _UNKNOWN_ATOM14)


def _fold_features(
    template: Template | None,
    structure: Structure | None,
    realization: _Realization,
    *,
    dtype: torch.dtype = torch.float32,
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
    template: Template, structure: Structure, realization: _Realization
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


def _template_chain(
    template: Template, chain_id: str, *, dtype: torch.dtype = torch.float32
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Extract ``atom14`` coordinates, masks, and secondary-structure labels for one template chain."""
    chain = template.coordinates.chains[chain_id]
    count = len(chain.component_ids)
    compute_dtype = torch.promote_types(dtype, torch.float32)
    coordinates = torch.zeros((count, _ATOM14, 3), dtype=compute_dtype)
    mask = torch.zeros((count, _ATOM14), dtype=torch.bool)
    for position in range(count):
        values, present = template_atoms(chain, position, _atom14_names(chain.component_ids[position]))
        coordinates[position] = torch.from_numpy(values).to(dtype=compute_dtype)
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
        labels[start:stop] = rfantibody_secondary_structure(coordinates[start:stop, 1])
        start = stop
    return coordinates, mask, labels


def _fold_blocks(
    labels: Tensor,
    block: Tensor,
    frame_of_row: Tensor,
    placed: Mapping[int, Tensor],
    instance_index: Sequence[int],
    *,
    dtype: torch.dtype = torch.float32,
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
    realization: _Realization,
    slots: SlotMap,
    coordinates: Tensor,
    motif_mask: Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> RfAntibodyPotentialInput:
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
            feature="RFantibody external potential point",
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
        if isinstance(potential, RfAntibodyCoordination):
            program.coordination(residue_points(potential.side_a), residue_points(potential.side_b), potential)
        elif isinstance(potential, RfAntibodyFlatBottomRadialPotential):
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


def _protein_component_mask(structure: Structure) -> NDArray[np.bool_]:
    r"""Boolean over all components: whether each component is a protein residue."""
    system = structure.system
    names = system.text("component", system.component_symbol)
    protein_names = set(aa2num) | {"MSE", "SEC", "PYL"}
    mask = np.isin(names, list(protein_names))
    monomer = system.component_monomer_type
    mask |= known(system.component_monomer_type_state) & (monomer == int(_PROTEIN))
    return mask


def _structure_component_chains(
    structure: Structure,
    antibody_config: RfAntibodyAntibodyConfig,
    chain_map: Mapping[str, str] | None = None,
) -> NDArray[np.str_]:
    r"""Resolve the H/L/T chain label of every component from author or instance labels."""
    system = structure.system
    instances = len(system.instance_symbol)
    instance_names = system.text("instance", system.instance_symbol)
    chain_symbols = structure.symbols().get("chain", ())
    author_codes = structure.instance_author_chain
    author_state = structure.instance_author_chain_state
    resolved = []
    mapping = {} if chain_map is None else {str(key): str(value) for key, value in chain_map.items()}
    for index in range(instances):
        label = ""
        if known(author_state[index]):
            code = int(author_codes[index])
            if 0 <= code < len(chain_symbols):
                label = str(chain_symbols[code])
        if not label:
            label = str(instance_names[index])
        label = mapping.get(label, label)
        if label == antibody_config.heavy_chain:
            label = "H"
        elif label == antibody_config.light_chain:
            label = "L"
        elif label == antibody_config.target_chain:
            label = "T"
        resolved.append(label)
    pointer = system.instance_component_ptr
    component_instance = np.repeat(np.arange(instances, dtype=np.int64), np.diff(pointer))
    return np.asarray(resolved, dtype=object)[component_instance].astype(str)


def _structure_component_numbers(
    structure: Structure,
    components: NDArray[np.int64],
    chains: NDArray[np.str_],
) -> NDArray[np.int64]:
    r"""Author residue numbers when known, otherwise consecutive per-chain row numbers."""
    numbers = structure.component_author_number[components].astype(np.int64)
    states = structure.component_author_number_state[components]
    counters: dict[str, int] = {}
    result = np.zeros(len(components), dtype=np.int64)
    for row, (number, state, chain) in enumerate(zip(numbers.tolist(), states.tolist(), chains.tolist())):
        if known(state) and number != 0:
            result[row] = int(number)
            counters[chain] = max(counters.get(chain, 0), int(number))
        else:
            counters[chain] = counters.get(chain, 0) + 1
            result[row] = counters[chain]
    return result


def _cdr_masks_from_numbering(
    chains: Sequence[str] | NDArray[np.str_],
    numbers: Sequence[int] | NDArray[np.int64],
    antibody_config: RfAntibodyAntibodyConfig,
) -> dict[str, NDArray[np.bool_]]:
    r"""Chothia CDR masks over rows from chain labels and residue numbers."""
    chain_array = np.asarray(chains)
    number_array = np.asarray(numbers, dtype=np.int64)
    masks: dict[str, NDArray[np.bool_]] = {}
    for loop in _CDR_LOOP_NAMES:
        mask = np.zeros(len(chain_array), dtype=bool)
        if loop in antibody_config.cdr_ranges:
            start, stop = antibody_config.cdr_ranges[loop]
            mask = (chain_array == loop[0]) & (number_array >= int(start)) & (number_array <= int(stop))
        masks[loop] = mask
    return masks


def _structure_cdr_masks(
    structure: Structure,
    antibody_config: RfAntibodyAntibodyConfig,
    chain_map: Mapping[str, str] | None = None,
    cdr_masks: Mapping[str, Sequence[bool] | NDArray[np.bool_]] | None = None,
) -> dict[str, NDArray[np.bool_]]:
    r"""CDR masks over the protein components of a structure in structure component order."""
    if cdr_masks is not None:
        count = len(structure.system.component_symbol)
        masks = {}
        for loop in _CDR_LOOP_NAMES:
            value = cdr_masks.get(loop)
            if value is None:
                masks[loop] = np.zeros(count, dtype=bool)
            else:
                array = np.asarray(value, dtype=bool)
                if array.shape != (count,):
                    fail("value_invalid", RequestRef(f"cdr_masks[{loop}]", str(array.shape)), expected=count)
                masks[loop] = array
        return masks
    protein = np.flatnonzero(_protein_component_mask(structure))
    chains = _structure_component_chains(structure, antibody_config, chain_map)[protein]
    numbers = _structure_component_numbers(structure, protein, chains)
    local = _cdr_masks_from_numbering(chains, numbers, antibody_config)
    masks = {loop: np.zeros(len(structure.system.component_symbol), dtype=bool) for loop in _CDR_LOOP_NAMES}
    for loop, mask in local.items():
        masks[loop][protein] = mask
    return masks


def coerce_pose(
    input: Structure | RfAntibodyPose | str | PathLike[str],
    *,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
    chain_map: Mapping[str, str] | None = None,
    cdr_masks: Mapping[str, Sequence[bool] | NDArray[np.bool_]] | None = None,
    hotspots: str | Sequence[object] | np.ndarray | Tensor | None = None,
) -> RfAntibodyPose:
    r"""Return a pose from a pose, structure, or remarked PDB path."""
    if isinstance(input, RfAntibodyPose):
        return input
    if isinstance(input, Structure):
        return structure_to_pose(
            input,
            antibody_config=antibody_config,
            chain_map=chain_map,
            cdr_masks=cdr_masks,
            hotspots=hotspots,
        )
    path = Path(str(input)).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    pose = pose_from_remarked(str(path))
    if hotspots is not None:
        pose.hotspots = pose.parse_hotspots(cast(str | Sequence[object] | np.ndarray | Tensor, hotspots))
    return pose


def _rf2_features_from_pose(
    pose: RfAntibodyPose,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int | None = None,
    hotspot_show_proportion: float = 0.1,
) -> RfAntibodyRf2Input:
    r"""Run the local RF2 preprocessor on a pose and add batch and template axes."""
    preprocess = RfAntibodyInputBuilder(
        pose_to_inference_rf_input,
        {"inference": {"seed": seed, "hotspot_show_proportion": hotspot_show_proportion}},
    )
    network, previous_coordinates, mask_recycle = preprocess(pose)[:3]

    def ensure_batch(value: Tensor, leading_axes: tuple[int, ...]) -> Tensor:
        target = leading_axes + tuple(value.shape)
        return value.reshape(target)

    # The preprocessor emits MSA features as ``(1, L, C)`` (single query row) and
    # template features as ``(T, ...)``. Add the batch axis without introducing a
    # spurious template axis on the MSA tensors or a second batch axis on masks.
    template_pair_mask = network["template_pair_mask"]
    if template_pair_mask.ndim == 4 and template_pair_mask.shape[0] == 1:
        template_pair_mask_batched = template_pair_mask
    else:
        template_pair_mask_batched = ensure_batch(template_pair_mask, (1,))
    same_chain = network["same_chain"]
    same_chain_batched = ensure_batch(same_chain, (1,)) if same_chain.ndim == 2 else same_chain
    return RfAntibodyRf2Input(  # type: ignore[call-arg]
        msa_latent=ensure_batch(network["msa_latent"], (1,)),
        msa_full=ensure_batch(network["msa_full"], (1,)),
        seq=ensure_batch(network["seq"], (1,)).to(dtype=torch.long),
        idx=ensure_batch(network["idx"], (1,)).to(dtype=torch.long),
        template_single_features=ensure_batch(network["template_single_features"], (1,)).to(device=device, dtype=dtype),
        template_pair_features=ensure_batch(network["template_pair_features"], (1,)).to(device=device, dtype=dtype),
        template_coordinates=ensure_batch(network["template_coordinates"], (1,)).to(device=device, dtype=dtype),
        template_torsion_features=ensure_batch(network["template_torsion_features"], (1,)).to(
            device=device, dtype=dtype
        ),
        template_pair_mask=template_pair_mask_batched.to(device=device, dtype=torch.bool),
        same_chain=same_chain_batched.to(device=device, dtype=torch.bool),
        xyz_prev=ensure_batch(previous_coordinates, (1,)).to(device=device, dtype=dtype),
        mask_recycle=ensure_batch(mask_recycle, (1,)).to(device=device, dtype=torch.bool),
    )


def _sample_loop_lengths(
    directives: Mapping[str, str],
    rng: object | None = None,
) -> dict[str, int]:
    r"""Sample one allowed length for each loop directive that specifies choices."""
    sampled: dict[str, int] = {}
    import random

    for loop, spec in directives.items():
        if not spec:
            continue
        choices: list[int] = []
        for part in spec.split("|"):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                bounds = part.split("-")
                if len(bounds) != 2:
                    raise ValueError(f"Invalid loop length range: {part}")
                start, stop = int(bounds[0]), int(bounds[1])
                choices.extend(range(start, stop + 1))
            else:
                choices.append(int(part))
        if not choices:
            continue
        if rng is not None and hasattr(rng, "choice"):
            sampled[loop] = int(rng.choice(choices))  # type: ignore
        else:
            sampled[loop] = int(random.choice(choices))
    return sampled


def _mpnn_pose_design_components(
    pose: RfAntibodyPose,
    *,
    loop_string: str,
    fixed_residues: Mapping[str, Sequence[int]] | None,
    chain_order: Sequence[str] | None,
) -> tuple[NDArray[np.int64], dict[str, list[int]]]:
    r"""Resolve designable canonical component indices and fixed positions from pose CDR masks."""
    if loop_string is None or loop_string == "":
        raise ValueError("Received empty loop string. Skipping example")
    chains_present = [chain for chain in ("H", "L", "T") if bool(pose.chain_dict[chain].any())]
    valid_orderings = (("H", "L", "T"), ("H", "T"))
    if tuple(chains_present) not in valid_orderings:
        raise ValueError(
            f"Invalid chain ordering: {chains_present}. Expected one of "
            f"{[list(item) for item in valid_orderings]}. Chains must be in H-L-T order with T last."
        )
    if chain_order is not None:
        requested = tuple(str(chain).upper() for chain in chain_order)
        if requested not in valid_orderings:
            raise ValueError(
                f"Invalid chain ordering: {list(requested)}. Expected one of "
                f"{[list(item) for item in valid_orderings]}"
            )
        if requested != tuple(chains_present):
            raise ValueError(
                f"Invalid chain ordering: {list(requested)} does not match structure chains {chains_present}"
            )
    if len(chains_present) <= 1:
        raise ValueError("Too few chains detected. Skipping")
    loops = [item.strip().upper() for item in loop_string.split(",") if item.strip()]
    if not loops:
        raise ValueError("Received empty loop string. Skipping example")
    for loop in loops:
        if loop not in _CDR_LOOP_NAMES:
            raise ValueError(f"Unknown loop name: {loop}")
    rows_by_chain = {chain: torch.where(pose.chain_dict[chain])[0].tolist() for chain in ("H", "L", "T")}
    requested_rows: dict[str, set[int]] = {chain: set() for chain in chains_present}
    for loop in loops:
        chain = loop[0]
        if chain not in requested_rows:
            continue
        mask = getattr(pose.cdrs, loop).bool()
        for row in torch.where(mask)[0].tolist():
            if int(row) in rows_by_chain[chain]:
                requested_rows[chain].add(int(row))
    fixed: dict[str, list[int]] = {}
    designable: list[int] = []
    offset = 0
    for chain in chains_present:
        rows = rows_by_chain[chain]
        excluded = set()
        if fixed_residues is not None and chain in fixed_residues:
            excluded = {int(value) for value in fixed_residues[chain]}
        design_ordinals: set[int] = set()
        if chain != "T":
            for ordinal, row in enumerate(rows, start=1):
                if row in requested_rows[chain] and ordinal not in excluded:
                    design_ordinals.add(ordinal)
                    designable.append(offset + ordinal - 1)
        if chain == "T":
            fixed[chain] = list(range(1, len(rows) + 1))
        else:
            fixed[chain] = [ordinal for ordinal in range(1, len(rows) + 1) if ordinal not in design_ordinals]
        offset += len(rows)
    if not designable:
        raise ValueError(
            f"No designable residues found for requested loops: {loops}. "
            "Check that CDR regions are labeled and that fixed positions do not exclude every loop residue."
        )
    return np.asarray(sorted(designable), dtype=np.int64), fixed


def _mpnn_design_components(
    structure: Structure,
    *,
    loop_string: str,
    fixed_residues: Mapping[str, Sequence[int]] | None,
    chain_order: Sequence[str] | None,
    antibody_config: RfAntibodyAntibodyConfig | None,
    chain_map: Mapping[str, str] | None,
) -> tuple[NDArray[np.int64], dict[str, list[int]]]:
    r"""Resolve designable component indices and per-chain fixed 1-indexed positions for MPNN."""
    if loop_string is None or loop_string == "":
        raise ValueError("Received empty loop string. Skipping example")
    config = RfAntibodyAntibodyConfig() if antibody_config is None else antibody_config
    protein = np.flatnonzero(_protein_component_mask(structure))
    if len(protein) == 0:
        raise ValueError("structure contains no protein components")
    all_chains = _structure_component_chains(structure, config, chain_map)
    chains = all_chains[protein]
    first_order: list[str] = []
    for chain in chains.tolist():
        if chain not in first_order:
            first_order.append(chain)
    valid_orderings = (("H", "L", "T"), ("H", "T"))
    if tuple(first_order) not in valid_orderings:
        raise ValueError(
            f"Invalid chain ordering: {first_order}. Expected one of "
            f"{[list(item) for item in valid_orderings]}. Chains must be in H-L-T order with T last."
        )
    if chain_order is not None:
        requested = tuple(str(chain).upper() for chain in chain_order)
        if requested not in valid_orderings:
            raise ValueError(
                f"Invalid chain ordering: {list(requested)}. Expected one of "
                f"{[list(item) for item in valid_orderings]}"
            )
        if requested != tuple(first_order):
            raise ValueError(f"Invalid chain ordering: {list(requested)} does not match structure chains {first_order}")
    if len(first_order) <= 1:
        raise ValueError("Too few chains detected. Skipping")
    loops = [item.strip().upper() for item in loop_string.split(",") if item.strip()]
    if not loops:
        raise ValueError("Received empty loop string. Skipping example")
    for loop in loops:
        if loop not in _CDR_LOOP_NAMES:
            raise ValueError(f"Unknown loop name: {loop}")
    numbers = _structure_component_numbers(structure, protein, chains)
    cdr = _cdr_masks_from_numbering(chains, numbers, config)
    chain_positions: dict[str, list[int]] = {}
    for chain in first_order:
        chain_positions[chain] = [int(index) for index in np.flatnonzero(chains == chain)]
    relative = np.zeros(len(protein), dtype=np.int64)
    counters: dict[str, int] = dict.fromkeys(first_order, 0)
    for row, chain in enumerate(chains.tolist()):
        counters[chain] += 1
        relative[row] = counters[chain]
    designable: set[int] = set()
    for loop in loops:
        if loop[0] not in chain_positions:
            continue
        for row in np.flatnonzero(cdr[loop]):
            designable.add(int(protein[int(row)]))
    fixed: dict[str, list[int]] = {}
    for chain in first_order:
        members = chain_positions[chain]
        length = len(members)
        if chain == "T":
            fixed[chain] = list(range(1, length + 1))
            continue
        excluded = set()
        if fixed_residues is not None and chain in fixed_residues:
            excluded = {int(value) for value in fixed_residues[chain]}
        chain_design_relative = {
            int(relative[row])
            for row in range(len(protein))
            if int(protein[row]) in designable and chains[row] == chain
        }
        chain_design_relative -= excluded
        designable = {component for component in designable if all_chains[component] != chain} | {
            int(protein[row])
            for row in range(len(protein))
            if chains[row] == chain and int(relative[row]) in chain_design_relative
        }
        fixed[chain] = [value for value in range(1, length + 1) if value not in chain_design_relative]
    if not designable:
        raise ValueError(
            f"No designable residues found for requested loops: {loops}. "
            "Check that CDR regions are labeled and that fixed positions do not exclude every loop residue."
        )
    return np.asarray(sorted(designable), dtype=np.int64), fixed


@dataclass(frozen=True)
class RfAntibodyPlacements:
    r"""Declare generated and copied segments for RFantibody output chains."""

    placements: PlacementSpec
    receptor_groups: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RfAntibodyCoordination:
    r"""Apply a smooth coordination-number potential between residue C-alpha sets."""

    side_a: tuple[ResidueEndpoint, ...]
    side_b: tuple[ResidueEndpoint, ...]
    center_angstrom: float
    scale_angstrom: float
    direction: Literal["maximize", "minimize"]
    weight: float = 1.0


@dataclass(frozen=True)
class RfAntibodyFlatBottomRadialPotential:
    r"""
    Apply a flat-bottom radial compactness potential to selected RFantibody residues.

    Each distance from the selected CA centroid is bounded below by ``radius_threshold_angstrom`` before the
    root-mean-square reduction. Guidance subtracts this value times ``weight``.
    """

    targets: tuple[ResidueEndpoint, ...]
    radius_threshold_angstrom: float = 15.0
    weight: float = 1.0


@dataclass(frozen=True)
class RfAntibodySubstrateInteraction:
    r"""
    Apply attraction and short-range repulsion to substrate atoms.

    ``nearest_only_repulsion=False`` evaluates repulsion over every residue--substrate atom pair, matching the
    released ``rep_r_min=False`` equation.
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
class RfAntibodyPointGroupSymmetry:
    r"""Apply one supported point group to the complete realized output."""

    kind: Literal["cyclic", "dihedral", "t3", "tetrahedral", "octahedral", "icosahedral"]
    order: int | None = None


@dataclass(frozen=True)
class RfAntibodySecondaryStructure:
    r"""Assign one secondary-structure label to selected residues."""

    targets: tuple[ResidueEndpoint, ...]
    kind: Literal["helix", "strand", "loop", "masked"]


#: One guidance potential of the family.
Potential = RfAntibodyCoordination | RfAntibodyFlatBottomRadialPotential | RfAntibodySubstrateInteraction


@dataclass(frozen=True)
class _Row:
    r"""One output residue recording its group, placement, source component (``-1`` generated), and offset."""

    group: str
    placement: str
    source: int
    offset: int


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

    def coordination(self, left: Sequence[int], right: Sequence[int], potential: RfAntibodyCoordination) -> None:
        for side in (left, right):
            self.coordination_point_index += list(side)
            self.coordination_ptr.append(len(self.coordination_point_index))
        self.coordination_center.append(potential.center_angstrom)
        self.coordination_scale.append(potential.scale_angstrom)
        weight = potential.weight
        self.coordination_weight.append(weight if potential.direction == "maximize" else -weight)

    def radius(self, selected: Sequence[int], potential: RfAntibodyFlatBottomRadialPotential) -> None:
        self.radius_point_index += list(selected)
        self.radius_ptr.append(len(self.radius_point_index))
        self.radius_threshold.append(potential.radius_threshold_angstrom)
        self.radius_weight.append(potential.weight)

    def substrate(
        self, residues: Sequence[int], substrate: Sequence[int], potential: RfAntibodySubstrateInteraction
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

    def lower(self) -> RfAntibodyPotentialInput:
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
                        RequestRef("RFantibody potential parameters", "not representable in the requested dtype"),
                    )
                fail("value_invalid", RequestRef("RFantibody potential parameters", "active values are not finite"))
            return tensor if shape is None or tensor.numel() else tensor.reshape(shape)

        nearest_only = torch.tensor(self.substrate_nearest_only, dtype=torch.bool, device=self.device)
        return RfAntibodyPotentialInput(  # type: ignore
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
