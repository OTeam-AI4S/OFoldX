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

r"""Pipelines for RFantibody."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from os import PathLike
from typing import ClassVar, Literal

import numpy as np
import torch
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data.structure import CoordinateEvidence, Structure
from ...data.tokenization import STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX
from ...errors import RequestRef, fail
from ...pipelines import DesignPipeline, ModelPipeline, resolve_generator
from ...pipelines.generator import draw_numpy_generator
from ...pipelines.input import resolve_polymer_input, resolve_template_input
from ...results import Metric, Score, best, floating_numpy
from ...templates import Template
from ..conditions import Hotspot, PlacementMap, SymbolicBond, SymbolicResidueSite
from ..design import PositionSelection
from ..preparation import PreparedInput, decode_coordinates
from .config import RfAntibodyAntibodyConfig
from .model import (
    ProteinMpnnDesignOutput,
    RfAntibodyInput,
    RfAntibodyModel,
    RfAntibodyRf2Output,
    RfAntibodySamplingOutput,
    RfAntibodyTrajectory,
)
from .processor import (
    Potential,
    RfAntibodyCdrMasks,
    RfAntibodyPlacements,
    RfAntibodyPointGroupSymmetry,
    RfAntibodyPose,
    RfAntibodyProcessor,
    RfAntibodySecondaryStructure,
    coerce_pose,
    pose_design_mask,
    pose_from_rf2_output,
    pose_to_structure,
    rf2_output_metrics,
    structure_to_pose,
)

#: The model places the backbone of every row: its first four atom14 slots (N, CA, C, O).
_BACKBONE_SLOTS = 4
_ATOM14 = 14

#: One-letter residue code for each canonical protein token class; other classes decode as unknown.
_TOKEN_LETTERS = {TOKEN_INDEX[token]: token for token in (*STANDARD_AMINO_ACID_TOKENS, "X")}


class RfAntibodyPipeline(ModelPipeline[RfAntibodyModel, RfAntibodyProcessor], DesignPipeline):
    r"""
    Protein backbone generation pipeline for RFantibody.

    Candidate lengths are drawn independently from the same placement random stream.
    """

    model_architecture = "rfantibody"

    def prepare(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: RfAntibodyPlacements | None = None,
        templates: Sequence[Template] | str | PathLike[str] = (),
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
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfAntibodyPipelineInput:
        r"""
        Prepare the source and placement for RFantibody.

        Args:
            structure: The source every existing span, template alignment and substrate atom is read from; ``None``
                generates without one.
            placement: The declaration groups of the output (default: one existing span per source protein instance).
            templates: At most one structural template, or the path of a native template artifact.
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
            library: The definitions the output is built from (default the configured artifact).
            seed: Optional seed for the segment lengths and the reverse sampling. Mutually exclusive with
                ``generator``.
            generator: Optional generator for segment lengths and reverse sampling. Mutually exclusive with ``seed``.

        Returns:
            The source, placement and random stream for realising independent candidates.

        Notes:
            Copied residues retain their coordinate evidence and source frame. Generated residues have unknown sequence
            and start without coordinates. Each bond endpoint must identify one output copy.
            Connections between copied partners remain edges. Connections to uncopied partners remain external.
        """
        sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        return RfAntibodyPipelineInput(
            source=None if structure is None else resolve_polymer_input(structure, library=library),
            placement=placement,
            templates=resolve_template_input(templates),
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
            library=library,
            generator=sampling,
            lengths=draw_numpy_generator(sampling),
        )

    def forward(
        self,
        prepared: RfAntibodyPipelineInput,
        *,
        num_candidates: int = 1,
        num_sampling_steps: int | None = None,
        final_step: int = 1,
        partial_steps: int | None = None,
        noise_scale_ca: float = 1.0,
        final_noise_scale_ca: float | None = None,
        ca_noise_schedule: Literal["constant", "linear"] = "constant",
        noise_scale_frame: float = 1.0,
        final_noise_scale_frame: float | None = None,
        frame_noise_schedule: Literal["constant", "linear"] = "constant",
        align_motif: bool = True,
        self_conditioning: bool = True,
        symmetric_self_conditioning: bool = True,
        return_trajectory: bool = False,
        symmetry_recenter: bool = True,
        symmetry_radius_angstrom: float = 10.0,
        guidance_scale: float = 10.0,
        guidance_decay: str = "constant",
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[RfAntibodyDesignCandidate, ...]:
        r"""
        Realise, sample, and decode candidates in one continuous random stream.

        Args:
            prepared: Bound pipeline input holding the source structure, declarations, and RNG streams.
            num_candidates: Number of independently realised candidates.
            num_sampling_steps: Number of reverse-diffusion steps. ``None`` uses the model configuration.
            final_step: Timestep sampling stops at.
            partial_steps: Diffuse the whole source for this many steps instead of generating.
            noise_scale_ca: Translation-noise scale.
            final_noise_scale_ca: Translation-noise scale at the final step under ``ca_noise_schedule``.
            ca_noise_schedule: Interpolation between initial and final translation-noise scales.
            noise_scale_frame: Rotation-noise scale.
            final_noise_scale_frame: Rotation-noise scale at the final step under ``frame_noise_schedule``.
            frame_noise_schedule: Interpolation between initial and final rotation-noise scales.
            align_motif: Whether each step aligns the prediction onto the fixed motif.
            self_conditioning: Whether the preceding predicted-clean backbone conditions the next step.
            symmetric_self_conditioning: Whether that backbone is first projected through the point group.
            return_trajectory: Whether every step's prediction is retained.
            symmetry_recenter: Whether symmetric copies are recentered each step.
            symmetry_radius_angstrom: Radial offset of symmetric copies.
            guidance_scale: Scale of guidance-potential gradients.
            guidance_decay: Decay of ``guidance_scale`` over the reverse trajectory.
            seed: Optional seed overriding the prepared random stream. Mutually exclusive with ``generator``.
            generator: Optional generator overriding the prepared random stream. Mutually exclusive with ``seed``.

        Returns:
            Decoded design candidates in generation order.
        """
        if num_candidates <= 0:
            fail("value_invalid", RequestRef("num_candidates", str(num_candidates)))
        if seed is not None or generator is not None:
            sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
            prepared = replace(prepared, generator=sampling, lengths=draw_numpy_generator(sampling))
        candidates = []
        for _candidate in range(num_candidates):
            realized, placement_map = self.prepare_candidate(prepared, partial_diffusion=partial_steps is not None)
            sample = self.model.sample(
                realized.features,
                num_sampling_steps=num_sampling_steps,
                final_step=final_step,
                partial_steps=partial_steps,
                noise_scale_ca=noise_scale_ca,
                final_noise_scale_ca=final_noise_scale_ca,
                ca_noise_schedule=ca_noise_schedule,
                noise_scale_frame=noise_scale_frame,
                final_noise_scale_frame=final_noise_scale_frame,
                frame_noise_schedule=frame_noise_schedule,
                align_motif=align_motif,
                self_conditioning=self_conditioning,
                symmetric_self_conditioning=symmetric_self_conditioning,
                return_trajectory=return_trajectory,
                symmetry_recenter=symmetry_recenter,
                symmetry_radius_angstrom=symmetry_radius_angstrom,
                guidance_scale=guidance_scale,
                guidance_decay=guidance_decay,
                generator=prepared.generator,
            )
            candidates.append(self.decode_candidate(realized, sample, placement_map))
        return tuple(candidates)

    def postprocess(
        self,
        prepared: RfAntibodyPipelineInput,
        output: tuple[RfAntibodyDesignCandidate, ...],
    ) -> RfAntibodyDesignResult:
        r"""
        Collect independently realised candidates in generation order.

        Args:
            prepared: Bound pipeline input that produced ``output``.
            output: Decoded candidates returned by ``forward``.

        Returns:
            The packaged [`RfAntibodyDesignResult`][].

        Notes:
            Only generated and diffused rows receive regenerated coordinates. Fixed motif coordinates and their evidence
            remain unchanged. Each regenerated row receives N, CA, C and O predictions; side-chain coordinates are
            unavailable and counted, since reconstruction of a side chain with masked identity is not a prediction. Rows
            used as placed backbone frames require complete N, CA and C coordinates.
        """
        return RfAntibodyDesignResult(output)

    def design(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: RfAntibodyPlacements | None = None,
        templates: Sequence[Template] | str | PathLike[str] = (),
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
        library: ComponentLibrary | None = None,
        num_candidates: int = 1,
        num_sampling_steps: int | None = None,
        final_step: int = 1,
        partial_steps: int | None = None,
        noise_scale_ca: float = 1.0,
        final_noise_scale_ca: float | None = None,
        ca_noise_schedule: Literal["constant", "linear"] = "constant",
        noise_scale_frame: float = 1.0,
        final_noise_scale_frame: float | None = None,
        frame_noise_schedule: Literal["constant", "linear"] = "constant",
        align_motif: bool = True,
        self_conditioning: bool = True,
        symmetric_self_conditioning: bool = True,
        return_trajectory: bool = False,
        symmetry_recenter: bool = True,
        symmetry_radius_angstrom: float = 10.0,
        guidance_scale: float = 10.0,
        guidance_decay: str = "constant",
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfAntibodyDesignResult:
        r"""
        Generate independent RFantibody candidates.

        Args:
            structure: The source every existing span, template alignment and substrate atom is read from; ``None``
                generates without one.
            placement: The declaration groups of the output (default: one existing span per source protein instance).
            templates: At most one structural template, or the path of a native template artifact.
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
            library: The definitions the output is built from (default the configured artifact).
            num_candidates: Number of independently realised candidates.
            num_sampling_steps: Number of reverse-diffusion steps. ``None`` uses the Model configuration.
            final_step: The timestep sampling stops at.
            partial_steps: Diffuse the whole source for this many steps instead of generating.
            noise_scale_ca: Translation-noise scale.
            final_noise_scale_ca: Translation-noise scale at the final step, with ``ca_noise_schedule``.
            ca_noise_schedule: Interpolation between the two translation-noise scales.
            noise_scale_frame: Rotation-noise scale.
            final_noise_scale_frame: Rotation-noise scale at the final step, with ``frame_noise_schedule``.
            frame_noise_schedule: Interpolation between the two rotation-noise scales.
            align_motif: Whether each step aligns the prediction onto the fixed motif.
            self_conditioning: Whether the preceding predicted-clean backbone conditions the next step.
            symmetric_self_conditioning: Whether that backbone is first projected through the point group.
            return_trajectory: Whether every step's prediction is retained.
            symmetry_recenter: Whether the symmetric copies are recentred each step.
            symmetry_radius_angstrom: Radial offset of the symmetric copies.
            guidance_scale: Scale of the guidance-potential gradients.
            guidance_decay: Decay of the guidance scale over the reverse trajectory.
            seed: Optional seed for the segment lengths and the reverse sampling. Mutually exclusive with
                ``generator``.
            generator: Optional generator for segment lengths and reverse sampling. Mutually exclusive with ``seed``.

        Returns:
            The candidates in generation order, each decoded onto its own realised target.
        """
        prepared = self.prepare(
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
            library=library,
            seed=seed,
            generator=generator,
        )
        output = self.forward(
            prepared,
            num_candidates=num_candidates,
            num_sampling_steps=num_sampling_steps,
            final_step=final_step,
            partial_steps=partial_steps,
            noise_scale_ca=noise_scale_ca,
            final_noise_scale_ca=final_noise_scale_ca,
            ca_noise_schedule=ca_noise_schedule,
            noise_scale_frame=noise_scale_frame,
            final_noise_scale_frame=final_noise_scale_frame,
            frame_noise_schedule=frame_noise_schedule,
            align_motif=align_motif,
            self_conditioning=self_conditioning,
            symmetric_self_conditioning=symmetric_self_conditioning,
            return_trajectory=return_trajectory,
            symmetry_recenter=symmetry_recenter,
            symmetry_radius_angstrom=symmetry_radius_angstrom,
            guidance_scale=guidance_scale,
            guidance_decay=guidance_decay,
        )
        return self.postprocess(prepared, output)

    @torch.no_grad()
    def prepare_antibody_complex(
        self,
        structure: Structure | RfAntibodyPose | str | PathLike[str],
        *,
        design_loops: str | Sequence[str] | None = None,
        hotspots: str | Sequence[tuple[str, int]] | np.ndarray | Tensor | None = None,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        cdr_masks: Mapping[str, Sequence[bool] | np.ndarray] | None = None,
        t_scheme: str | None = None,
        adjust_loop_lengths: bool = True,
        partial_diffusion: bool = False,
        timestep: int = 50,
        provide_framework: bool | None = None,
        seed: int | None = None,
        rng: object | None = None,
        library: ComponentLibrary | None = None,
    ) -> PreparedInput[RfAntibodyInput]:
        r"""
        Prepare an antibody-target complex for the antibody-conditioned RFantibody model.

        Args:
            structure: HLT complex, RF2 pose, or remarked PDB path.
            design_loops: CDR loop length directives to design.
            hotspots: Target hotspot addresses or row mask.
            antibody_config: Optional antibody configuration override.
            chain_map: Optional chain identifier mapping to ``H``, ``L`` and ``T``.
            cdr_masks: Optional CDR boolean masks over structure components.
            t_scheme: Optional templating scheme override.
            adjust_loop_lengths: Whether to apply loop length directives before featurising.
            partial_diffusion: Whether to prepare a partial-diffusion scaffold.
            timestep: Initial timestep stored on the input.
            provide_framework: Whether framework sequence identities remain visible.
            seed: Optional seed for loop-length sampling.
            rng: Optional NumPy-compatible random generator for loop-length sampling.
            library: Optional component library used to construct structures from poses.

        Returns:
            The model input together with its canonical structure and preparation context.
        """
        loop_rng = rng
        if loop_rng is None and seed is not None:
            loop_rng = np.random.default_rng(seed)
        return self.processor.prepare_antibody_input(
            structure,
            design_loops=design_loops,
            hotspots=hotspots,
            antibody_config=antibody_config,
            chain_map=chain_map,
            cdr_masks=cdr_masks,
            t_scheme=t_scheme,
            adjust_loop_lengths=adjust_loop_lengths,
            partial_diffusion=partial_diffusion,
            timestep=timestep,
            provide_framework=provide_framework,
            rng=loop_rng,
            library=library,
        )

    @torch.no_grad()
    def predict_antibody_complex(
        self,
        structure: Structure | RfAntibodyPose | str | PathLike[str],
        *,
        pose: RfAntibodyPose | None = None,
        num_recycles: int | None = None,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        cdr_masks: Mapping[str, Sequence[bool] | np.ndarray] | None = None,
        hotspots: str | Sequence[tuple[str, int]] | np.ndarray | Tensor | None = None,
        seed: int | None = None,
        library: ComponentLibrary | None = None,
    ) -> RfAntibodyComplexPrediction:
        r"""
        Predict an antibody-target complex structure with the embedded RF2 predictor.

        Args:
            structure: HLT complex, RF2 pose, or remarked PDB path.
            pose: Optional pre-parsed RF2 pose; when supplied it overrides ``structure``.
            num_recycles: Number of RF2 recycling passes (``None`` uses the model configuration).
            antibody_config: Optional antibody configuration override.
            chain_map: Optional chain identifier mapping to ``H``, ``L`` and ``T``.
            cdr_masks: Optional CDR masks over structure components.
            hotspots: Optional target hotspots.
            seed: Optional seed for RF2 template initialisation and hotspot hiding.
            library: Optional component library used to construct structures from poses.

        Returns:
            Predicted structure, pose, raw RF2 output, scores, and scalar metrics.
        """
        resolved_pose = pose
        if resolved_pose is None:
            resolved_pose = (
                structure
                if isinstance(structure, RfAntibodyPose)
                else coerce_pose(
                    structure,
                    antibody_config=antibody_config,
                    chain_map=chain_map,
                    cdr_masks=cdr_masks,
                    hotspots=hotspots,
                )
            )
        prepared = self.processor.prepare_rf2(
            resolved_pose,
            antibody_config=antibody_config,
            chain_map=chain_map,
            cdr_masks=cdr_masks,
            hotspots=hotspots,
            seed=seed,
            library=library,
        )
        output = self.model.predict_rf2(prepared.features, num_recycles=num_recycles)
        predicted_pose = pose_from_rf2_output(output, resolved_pose)
        predicted_structure = pose_to_structure(predicted_pose, library=library, evidence=CoordinateEvidence.PREDICTED)
        metrics = rf2_output_metrics(output)
        scores = {
            "mean_plddt": Score(metrics["mean_plddt"], unit="0-100", preferred="higher"),
            "mean_pae": Score(metrics["mean_pae"], unit="angstrom", preferred="lower"),
            "interface_pae": Score(metrics["interface_pae"], unit="angstrom", preferred="lower"),
            "binder_probability": Score(metrics["binder_probability"], unit="probability", preferred="higher"),
        }
        return RfAntibodyComplexPrediction(
            structure=predicted_structure,
            pose=predicted_pose,
            output=output,
            scores=scores,
            metrics=metrics,
        )

    fold_antibody = predict_antibody_complex

    @torch.no_grad()
    def design_antibody_sequences(
        self,
        structure: Structure | RfAntibodyPose | str | PathLike[str],
        *,
        design: PositionSelection | None = None,
        design_loops: str | Sequence[str] | None = None,
        loop_string: str | None = None,
        fixed_residues: Mapping[str, Sequence[int]] | None = None,
        chain_order: Sequence[str] | None = None,
        cdr_masks: Mapping[str, Sequence[bool] | np.ndarray] | None = None,
        hotspots: str | Sequence[tuple[str, int]] | np.ndarray | Tensor | None = None,
        num_sequences: int | None = None,
        temperature: float | None = None,
        omit_aas: str | None = None,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        library: ComponentLibrary | None = None,
    ) -> tuple[RfAntibodySequenceCandidate, ...]:
        r"""
        Design CDR loop sequences for an antibody-target backbone with ProteinMPNN.

        The designable set is derived from the CDR masks of the supplied pose or
        structure via ``design_loops`` unless an explicit ``design`` selection is
        provided. Target and framework residues remain fixed.

        Args:
            structure: HLT complex, RF2 pose, or remarked PDB path.
            design: Optional explicit ProteinMPNN position selection.
            design_loops: CDR loop directives selecting designable loops.
            loop_string: Optional comma-separated CDR names used when no pose CDR
                masks are available.
            fixed_residues: Per-chain fixed positions excluded from design.
            chain_order: Optional expected chain order (``H,L,T`` or ``H,T``).
            cdr_masks: Optional CDR masks over structure protein components.
            hotspots: Optional target hotspots stored on the resulting pose.
            num_sequences: Number of sampled sequences per backbone.
            temperature: Sampling temperature.
            omit_aas: Amino acids omitted from sampling.
            antibody_config: Optional antibody configuration override.
            chain_map: Optional chain identifier mapping.
            seed: Optional seed for sequence sampling.
            generator: Optional torch generator for sequence sampling.
            library: Optional component library used to build structures from poses.

        Returns:
            One sequence candidate per sampled sequence with its sequence-updated pose and structure.
        """
        config = antibody_config
        if isinstance(structure, RfAntibodyPose):
            pose = structure
        else:
            pose = coerce_pose(
                structure,
                antibody_config=config,
                chain_map=chain_map,
                cdr_masks=cdr_masks,
                hotspots=hotspots,
            )
        canonical = pose_to_structure(pose, library=library, evidence=CoordinateEvidence.PREDICTED)
        selection = design
        if selection is None and pose is not None:
            try:
                selection = _mpnn_design_selection_from_pose(pose, design_loops, config)
            except ValueError:
                if loop_string is None:
                    raise
                selection = None
        prepared = self.processor.prepare_mpnn(
            canonical,
            mpnn_config=self.model.config.mpnn,
            antibody_config=config,
            chain_map=chain_map,
            design=selection,
            loop_string=loop_string if selection is None else None,
            design_loops=design_loops,
            fixed_residues=fixed_residues,
            chain_order=chain_order,
            library=library,
        )
        resolved_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        output: ProteinMpnnDesignOutput = self.model.design_sequences(
            prepared.features,
            num_candidates=num_sequences,
            temperature=temperature,
            omit_aas=omit_aas,
            generator=resolved_generator,
        )
        sample = output.sample
        tokens = sample.sequence_tokens.detach().cpu()
        log_probabilities = sample.log_probabilities.detach().cpu()
        design_mask = prepared.features.design_mask[0].detach().cpu().bool()
        component_index = prepared.features.component_index[0].detach().cpu().tolist()
        if pose is None:
            pose = structure_to_pose(canonical, antibody_config=config, chain_map=chain_map)
        ordered_pose_rows = [
            int(row) for chain in ("H", "L", "T") for row in torch.where(pose.chain_dict[chain])[0].tolist()
        ]
        candidates: list[RfAntibodySequenceCandidate] = []
        for sample_index in range(tokens.shape[0]):
            next_pose = _clone_pose(pose)
            sample_tokens = tokens[sample_index].to(dtype=next_pose.seq.dtype)
            for feature_row, component in enumerate(component_index):
                if 0 <= int(component) < len(ordered_pose_rows):
                    next_pose.seq[ordered_pose_rows[int(component)]] = sample_tokens[feature_row]
            sequences = _pose_chain_sequences(next_pose)
            flat_sequence = "".join(sequences[chain] for chain in ("H", "L", "T") if chain in sequences)
            if design_mask.any():
                row_positions = torch.arange(tokens.shape[1])[design_mask]
                mean_log_probability = float(
                    log_probabilities[sample_index, row_positions, tokens[sample_index, row_positions]].mean()
                )
            else:
                mean_log_probability = float(
                    log_probabilities[sample_index, torch.arange(tokens.shape[1]), tokens[sample_index]].mean()
                )
            sequence_structure = pose_to_structure(next_pose, library=library, evidence=CoordinateEvidence.PREDICTED)
            candidates.append(
                RfAntibodySequenceCandidate(
                    sequence_tokens=tokens[sample_index].clone(),
                    sequence=flat_sequence,
                    chains=sequences,
                    log_probability=mean_log_probability,
                    structure=sequence_structure,
                    pose=next_pose,
                    scores={
                        "sequence_log_probability": Score(
                            mean_log_probability, unit="log-probability", preferred="higher"
                        )
                    },
                )
            )
        return tuple(candidates)

    design_sequences = design_antibody_sequences

    @torch.no_grad()
    def design_antibody(
        self,
        structure: Structure | RfAntibodyPose | str | PathLike[str],
        *,
        design_loops: str | Sequence[str] | None = None,
        hotspots: str | Sequence[tuple[str, int]] | np.ndarray | Tensor | None = None,
        antibody_config: RfAntibodyAntibodyConfig | None = None,
        chain_map: Mapping[str, str] | None = None,
        cdr_masks: Mapping[str, Sequence[bool] | np.ndarray] | None = None,
        t_scheme: str | None = None,
        provide_framework: bool | None = None,
        num_candidates: int | None = None,
        num_sampling_steps: int | None = None,
        final_step: int = 1,
        partial_steps: int | None = None,
        noise_scale_ca: float = 1.0,
        noise_scale_frame: float = 1.0,
        align_motif: bool = True,
        self_conditioning: bool = True,
        return_trajectory: bool = False,
        num_recycles: int | None = None,
        refold: bool = True,
        design_sequences: bool = True,
        num_sequences: int | None = None,
        temperature: float | None = None,
        omit_aas: str | None = None,
        min_plddt: float | None = None,
        max_pae: float | None = None,
        min_binder_probability: float | None = None,
        max_binding_energy: float | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        rng: object | None = None,
        library: ComponentLibrary | None = None,
    ) -> RfAntibodyAntibodyDesignResult:
        r"""
        Run the complete antibody/nanobody design workflow for one target complex.

        Each candidate samples an antibody-target pose with the antibody-conditioned
        RFantibody model, optionally designs CDR loop sequences with ProteinMPNN, and
        optionally refolds and scores the complex with antibody RF2.

        Args:
            structure: HLT antibody-target complex, RF2 pose, or remarked PDB path.
            design_loops: CDR loop length directives to sample and design.
            hotspots: Target hotspot addresses or row mask.
            antibody_config: Optional antibody configuration override.
            chain_map: Optional chain identifier mapping.
            cdr_masks: Optional CDR masks over structure components.
            t_scheme: Optional RFantibody templating scheme override.
            provide_framework: Whether framework sequence identities remain visible.
            num_candidates: Number of independently sampled backbones.
            num_sampling_steps: Number of reverse-diffusion steps.
            final_step: Timestep sampling stops at.
            partial_steps: Number of partial-diffusion steps.
            noise_scale_ca: Translation-noise scale.
            noise_scale_frame: Rotation-noise scale.
            align_motif: Whether each step aligns the prediction onto the fixed motif.
            self_conditioning: Whether preceding predicted-clean backbone conditions the next step.
            return_trajectory: Whether to retain the reverse trajectory.
            num_recycles: Number of RF2 recycling passes.
            refold: Whether to predict the candidate complex with RF2.
            design_sequences: Whether to design CDR sequences with ProteinMPNN.
            num_sequences: Number of ProteinMPNN sequences per backbone.
            temperature: ProteinMPNN sampling temperature.
            omit_aas: Amino acids omitted by ProteinMPNN sampling.
            min_plddt: Optional minimum mean RF2 pLDDT filter (defaults to the design configuration).
            max_pae: Optional maximum mean interface PAE filter (defaults to the design configuration).
            min_binder_probability: Optional minimum RF2 binder probability filter.
            max_binding_energy: Optional reserved binding-energy filter threshold.
            seed: Optional integer seed for sampling, loop lengths, and sequence design.
            generator: Optional torch random generator.
            rng: Optional NumPy-compatible random generator for loop-length sampling.
            library: Optional component library used to build structures from poses.

        Returns:
            Antibody design candidates with structures, sequences, and structural scores.
        """
        count = self.model.config.design.num_designs if num_candidates is None else int(num_candidates)
        if count <= 0:
            fail("value_invalid", RequestRef("num_candidates", str(count)))
        sampling_generator = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        loop_rng = rng
        if loop_rng is None and seed is not None:
            loop_rng = np.random.default_rng(seed)
        candidates: list[RfAntibodyAntibodyCandidate] = []
        for _candidate in range(count):
            pose = self.processor.prepare_antibody_pose(
                structure,
                design_loops=design_loops,
                hotspots=hotspots,
                antibody_config=antibody_config,
                chain_map=chain_map,
                cdr_masks=cdr_masks,
                adjust_loop_lengths=True,
                partial_diffusion=partial_steps is not None,
                rng=loop_rng,
                library=library,
            )
            features = self.processor.antibody_pose_to_input(
                pose,
                design_loops=design_loops,
                antibody_config=antibody_config,
                t_scheme=t_scheme,
                partial_diffusion=partial_steps is not None,
                timestep=int(
                    partial_steps
                    if partial_steps is not None
                    else (num_sampling_steps or self.model.config.diffuser.num_timesteps)
                ),
                provide_framework=provide_framework,
            )
            sampling = self.model.sample(
                features,
                num_sampling_steps=num_sampling_steps,
                final_step=final_step,
                partial_steps=partial_steps,
                noise_scale_ca=noise_scale_ca,
                noise_scale_frame=noise_scale_frame,
                align_motif=align_motif,
                self_conditioning=self_conditioning,
                return_trajectory=return_trajectory,
                generator=sampling_generator,
            )
            predicted_pose = _pose_from_diffusion_sample(
                pose,
                sampling,
                design_loops=design_loops,
                antibody_config=antibody_config,
            )
            predicted_structure = pose_to_structure(
                predicted_pose, library=library, evidence=CoordinateEvidence.PREDICTED
            )
            diffusion_plddt = float(sampling.plddt_fraction.detach().cpu().mean().item() * 100.0)
            scores: dict[str, Score] = {"mean_plddt": Score(diffusion_plddt, unit="0-100", preferred="higher")}
            metrics: dict[str, float] = {"diffusion_plddt": diffusion_plddt}
            sequences: tuple[RfAntibodySequenceCandidate, ...] = ()
            if design_sequences:
                sequences = self.design_antibody_sequences(
                    predicted_pose,
                    design_loops=design_loops,
                    num_sequences=num_sequences,
                    temperature=temperature,
                    omit_aas=omit_aas,
                    antibody_config=antibody_config,
                    chain_map=chain_map,
                    generator=sampling_generator,
                    library=library,
                )
            final_pose = sequences[0].pose if sequences else predicted_pose
            final_structure = sequences[0].structure if sequences else predicted_structure
            complex_prediction: RfAntibodyComplexPrediction | None = None
            if refold:
                complex_prediction = self.predict_antibody_complex(
                    final_structure,
                    pose=final_pose,
                    num_recycles=num_recycles,
                    antibody_config=antibody_config,
                    chain_map=chain_map,
                    library=library,
                )
                scores.update(complex_prediction.scores)
                metrics.update(complex_prediction.metrics)
                final_structure = complex_prediction.structure
                final_pose = complex_prediction.pose
            design_defaults = self.model.config.design
            resolved_min_plddt = design_defaults.min_plddt if min_plddt is None else min_plddt
            resolved_max_pae = design_defaults.max_pae if max_pae is None else max_pae
            resolved_min_binder = (
                design_defaults.min_binder_probability if min_binder_probability is None else min_binder_probability
            )
            resolved_max_energy = (
                design_defaults.max_binding_energy if max_binding_energy is None else max_binding_energy
            )
            passes = True
            if complex_prediction is not None:
                if resolved_min_plddt is not None and metrics.get("mean_plddt", 0.0) < resolved_min_plddt:
                    passes = False
                if resolved_max_pae is not None and metrics.get("mean_pae", float("inf")) > resolved_max_pae:
                    passes = False
                if resolved_min_binder is not None and metrics.get("binder_probability", 0.0) < resolved_min_binder:
                    passes = False
            if resolved_max_energy is not None:
                energy = metrics.get("binding_energy")
                if energy is not None and energy > resolved_max_energy:
                    passes = False
            if passes:
                candidates.append(
                    RfAntibodyAntibodyCandidate(
                        structure=final_structure,
                        pose=final_pose,
                        diffusion_structure=predicted_structure,
                        sampling=sampling,
                        trajectory=sampling.trajectory if return_trajectory else None,
                        sequences=sequences,
                        complex=complex_prediction,
                        scores=scores,
                        metrics=metrics,
                    )
                )
        return RfAntibodyAntibodyDesignResult(tuple(candidates))

    def prepare_candidate(
        self, prepared: RfAntibodyPipelineInput, *, partial_diffusion: bool = False, timestep: int = 50
    ) -> tuple[PreparedInput[RfAntibodyInput], PlacementMap]:
        r"""
        Realise one candidate of a bound input into its target correspondence, numeric input, and placement map.

        Args:
            prepared: Bound pipeline input holding declarations and the segment-length stream.
            partial_diffusion: Whether to prepare partial diffusion over the full source structure.
            timestep: Initial timestep stored on the realised candidate input.

        Returns:
            A ``(prepared_input, placement_map)`` pair for one realised candidate.
        """
        return self.processor.realize(
            prepared.source,
            placement=prepared.placement,
            templates=prepared.templates,
            secondary_structure=prepared.secondary_structure,
            block_adjacency=prepared.block_adjacency,
            secondary_structure_overrides=prepared.secondary_structure_overrides,
            hotspot=prepared.hotspot,
            inpaint_sequence=prepared.inpaint_sequence,
            inpaint_structure=prepared.inpaint_structure,
            provide_sequence=prepared.provide_sequence,
            symmetry=prepared.symmetry,
            potentials=prepared.potentials,
            bonds=prepared.bonds,
            length=prepared.length,
            partial_diffusion=partial_diffusion,
            timestep=timestep,
            library=prepared.library,
            generator=prepared.lengths,
        )

    def decode_candidate(
        self,
        prepared: PreparedInput[RfAntibodyInput],
        output: RfAntibodySamplingOutput,
        placement_map: PlacementMap,
    ) -> RfAntibodyDesignCandidate:
        r"""
        Decode one structure from raw model outputs.

        Fixed motifs retain their coordinates and evidence. Atoms without predictions in regenerated residues
        become unobserved.

        Args:
            prepared: Realised candidate input and target correspondence.
            output: Sampled atom14 coordinates, pLDDT fractions, and optional trajectory.
            placement_map: Realised placement map linking generated and motif spans.

        Returns:
            Decoded [`RfAntibodyDesignCandidate`][] with backbone coordinates and pLDDT scores.
        """
        coordinates = output.coordinates.detach().cpu().double().numpy().reshape(-1, 3)
        atom = prepared.context.slots.atom
        backbone = np.tile(np.arange(_ATOM14) < _BACKBONE_SLOTS, len(atom) // _ATOM14)
        valid = backbone & prepared.context.scope.atoms[np.maximum(atom, 0)]
        structure, _report = decode_coordinates(
            prepared, coordinates, valid=valid, evidence=CoordinateEvidence.GENERATED
        )
        plddt = floating_numpy(output.plddt_fraction) * 100.0
        system = prepared.context.structure.system
        return RfAntibodyDesignCandidate(
            structure=structure,
            placement_map=placement_map,
            scores={"mean_plddt": Score(float(np.mean(plddt)), unit="0-100", preferred="higher")},
            metrics={
                "plddt": Metric(
                    values=plddt,
                    axis=system.component_refs(prepared.context.slots.layout.token_component),
                    unit="0-100",
                )
            },
            trajectory=output["trajectory"] if "trajectory" in output else None,
        )


@dataclass
class RfAntibodyPipelineInput:
    r"""The source, its evidence and the two random streams every candidate of one call shares."""

    source: Structure | None
    placement: RfAntibodyPlacements | None
    templates: tuple[Template, ...]
    secondary_structure: Tensor | None
    block_adjacency: Tensor | None
    secondary_structure_overrides: Sequence[RfAntibodySecondaryStructure]
    hotspot: Hotspot | None
    inpaint_sequence: PositionSelection | None
    inpaint_structure: PositionSelection | None
    provide_sequence: Sequence[SymbolicResidueSite]
    symmetry: RfAntibodyPointGroupSymmetry | None
    potentials: Sequence[Potential]
    bonds: Sequence[SymbolicBond]
    length: tuple[int, int] | None
    library: ComponentLibrary | None
    generator: torch.Generator | None
    lengths: np.random.Generator | None


@dataclass(eq=False)
class RfAntibodyDesignCandidate:
    r"""One decoded RFantibody backbone candidate."""

    structure: Structure
    placement_map: PlacementMap
    scores: dict[str, Score]
    metrics: dict[str, Metric]
    trajectory: RfAntibodyTrajectory | None


@dataclass(eq=False)
class RfAntibodyDesignResult:
    r"""RFantibody candidates in generation order."""

    candidates: tuple[RfAntibodyDesignCandidate, ...]

    @property
    def best(self) -> RfAntibodyDesignCandidate:
        r"""Return the earliest candidate with the highest mean pLDDT."""
        return best(self.candidates, "mean_plddt")


@dataclass(eq=False)
class RfAntibodyComplexPrediction:
    r"""Predicted antibody-target complex and its RF2 metrics."""

    structure: Structure
    pose: RfAntibodyPose
    output: RfAntibodyRf2Output
    scores: dict[str, Score]
    metrics: dict[str, float]


@dataclass(eq=False)
class RfAntibodySequenceCandidate:
    r"""One ProteinMPNN sequence design for an antibody-target backbone."""

    sequence_tokens: Tensor
    sequence: str
    chains: dict[str, str]
    log_probability: float
    structure: Structure
    pose: RfAntibodyPose
    scores: dict[str, Score]


@dataclass(eq=False)
class RfAntibodyAntibodyCandidate:
    r"""One antibody design candidate with diffusion, sequence, and optional refold outputs."""

    structure: Structure
    pose: RfAntibodyPose
    diffusion_structure: Structure
    sampling: RfAntibodySamplingOutput
    trajectory: RfAntibodyTrajectory | None
    sequences: tuple[RfAntibodySequenceCandidate, ...]
    complex: RfAntibodyComplexPrediction | None
    scores: dict[str, Score]
    metrics: dict[str, float]


@dataclass(eq=False)
class RfAntibodyAntibodyDesignResult:
    r"""Antibody design candidates in generation order."""

    ranking_score_names: ClassVar[tuple[str, ...]] = ("mean_plddt",)

    candidates: tuple[RfAntibodyAntibodyCandidate, ...]

    @property
    def best(self) -> RfAntibodyAntibodyCandidate:
        r"""Return the earliest candidate with the highest mean pLDDT."""
        return best(self.candidates, self.ranking_score_names[0])

    def best_by(self, score: str) -> RfAntibodyAntibodyCandidate:
        r"""Return the earliest candidate best under an explicit score name."""
        return best(self.candidates, score)


def _clone_pose(pose: RfAntibodyPose) -> RfAntibodyPose:
    r"""Return an independent deep copy of a pose's tensors and metadata."""
    chain_dict = OrderedDict((chain, pose.chain_dict[chain].detach().cpu().clone()) for chain in pose.chain_dict)
    cdrs = RfAntibodyCdrMasks(
        **{loop: getattr(pose.cdrs, loop).detach().cpu().clone() for loop in ("H1", "H2", "H3", "L1", "L2", "L3")}
    )
    return RfAntibodyPose(
        xyz=pose.xyz.detach().cpu().clone(),
        seq=pose.seq.detach().cpu().clone(),
        atom_mask=pose.atom_mask.detach().cpu().clone(),
        cdrs=cdrs,
        idx=pose.idx.detach().cpu().clone(),
        chain_dict=chain_dict,
        hotspots=None if pose.hotspots is None else pose.hotspots.detach().cpu().clone(),
    )


def _pose_chain_sequences(pose: RfAntibodyPose) -> dict[str, str]:
    r"""Return one-letter chain sequences keyed by ``H``, ``L`` and ``T`` in pose row order."""
    sequences: dict[str, str] = {}
    for chain in ("H", "L", "T"):
        rows = torch.where(pose.chain_dict[chain])[0].tolist()
        if not rows:
            continue
        letters: list[str] = []
        for row in rows:
            token = int(pose.seq[row])
            letters.append(_TOKEN_LETTERS.get(token, "X"))
        sequences[chain] = "".join(letters)
    return sequences


def _mpnn_design_selection_from_pose(
    pose: RfAntibodyPose,
    design_loops: str | Sequence[str] | None,
    antibody_config: RfAntibodyAntibodyConfig | None,
) -> PositionSelection:
    r"""Map designable CDR rows of a target-first pose onto canonical structure component indices."""
    design_mask = pose_design_mask(pose, design_loops, antibody_config=antibody_config)
    if not bool(design_mask.any()):
        raise ValueError(
            "No designable residues found for requested loops. "
            "Check that CDR regions are labeled and that fixed positions do not exclude every loop residue."
        )
    indices: list[int] = []
    offset = 0
    for chain in ("H", "L", "T"):
        rows = torch.where(pose.chain_dict[chain])[0].tolist()
        for ordinal, row in enumerate(rows):
            if bool(design_mask[row]):
                indices.append(offset + ordinal)
        offset += len(rows)
    return PositionSelection(indices=np.asarray(sorted(indices), dtype=np.int64))


def _pose_from_diffusion_sample(
    pose: RfAntibodyPose,
    sampling: RfAntibodySamplingOutput,
    *,
    design_loops: str | Sequence[str] | None = None,
    antibody_config: RfAntibodyAntibodyConfig | None = None,
) -> RfAntibodyPose:
    r"""Create a predicted pose from one RFantibody trajectory sample."""
    del design_loops, antibody_config
    coordinates = sampling.coordinates.detach().cpu()
    if coordinates.ndim == 4:
        coordinates = coordinates[0]
    if coordinates.shape[-2] < 14:
        pad = coordinates.new_zeros((*coordinates.shape[:-2], 14 - coordinates.shape[-2], 3))
        coordinates = torch.cat((coordinates, pad), dim=-2)
    coordinates14 = coordinates[:, :14]
    full = torch.full((pose.length, 27, 3), float("nan"), dtype=pose.xyz.dtype)
    full[:, :14] = coordinates14.to(device=full.device, dtype=full.dtype)
    atom_mask = torch.zeros((pose.length, 27), dtype=torch.bool)
    atom_mask[:, :14] = torch.isfinite(full[:, :14]).all(dim=-1)
    sequence = pose.seq.detach().cpu().clone()
    if sampling.sequence_tokens is not None:
        tokens = sampling.sequence_tokens.detach().cpu()
        if tokens.ndim > 1:
            tokens = tokens[0]
        if tokens.shape[0] == pose.length:
            sequence = tokens.to(device=sequence.device, dtype=sequence.dtype)
    chain_dict = OrderedDict((chain, pose.chain_dict[chain].detach().cpu().clone()) for chain in pose.chain_dict)
    cdrs = RfAntibodyCdrMasks(
        **{loop: getattr(pose.cdrs, loop).detach().cpu().clone() for loop in ("H1", "H2", "H3", "L1", "L2", "L3")}
    )
    return RfAntibodyPose(
        xyz=full,
        seq=sequence,
        atom_mask=atom_mask,
        cdrs=cdrs,
        idx=pose.idx.detach().cpu().clone(),
        chain_dict=chain_dict,
        hotspots=None if pose.hotspots is None else pose.hotspots.detach().cpu().clone(),
    )
