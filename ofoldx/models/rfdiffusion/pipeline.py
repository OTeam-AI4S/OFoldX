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

r"""Pipelines for RFdiffusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from os import PathLike
from typing import Any, Literal, cast

import numpy as np
import torch
from danling.tensors import NestedTensor
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data.residue_constants import AMINO_ACID_ATOM14_NAMES
from ...data.structure import CoordinateEvidence, Structure
from ...errors import RequestRef, fail
from ...pipelines import DesignPipeline, ModelPipeline
from ...pipelines.generator import resolve_generators
from ...pipelines.input import resolve_polymer_input, resolve_template_input
from ...results import Metric, Score, best, floating_numpy
from ...templates import Template
from ..conditions import Hotspot, PlacementMap, SymbolicBond, SymbolicResidueSite
from ..design import PositionSelection
from ..preparation import PreparedInput, decode_coordinates
from ..training import collate
from .model import (
    RfDiffusionInput,
    RfDiffusionModel,
    RfDiffusionSamplingOutput,
    RfDiffusionTrajectory,
)
from .processor import (
    Potential,
    RfDiffusionPlacements,
    RfDiffusionPointGroupSymmetry,
    RfDiffusionProcessor,
    RfDiffusionSecondaryStructure,
)

#: The model places the backbone of every row: its first four atom14 slots (N, CA, C, O).
_BACKBONE_SLOTS = 4
_ATOM14 = len(AMINO_ACID_ATOM14_NAMES["ALA"])


def _select_sampling_output(output: RfDiffusionSamplingOutput, index: int) -> RfDiffusionSamplingOutput:
    r"""Select one candidate from a dense or ragged nested batched sampling output."""
    coordinates = output.coordinates
    if isinstance(coordinates, NestedTensor) or coordinates.ndim == 4:
        coordinates = coordinates[index]
    plddt = output.plddt_fraction
    if isinstance(plddt, NestedTensor) or plddt.ndim >= 2:
        plddt = plddt[index]
    trajectory = None
    source = output["trajectory"] if "trajectory" in output else None
    if source is not None:

        def select(value: Tensor) -> Tensor:
            return value[index]

        timesteps = source.timesteps[index] if source.timesteps.ndim >= 2 else source.timesteps
        trajectory = RfDiffusionTrajectory(
            timesteps=timesteps,
            plddt_fraction=select(source.plddt_fraction),
            predicted_clean_coordinates=select(source.predicted_clean_coordinates),
            next_step_coordinates=select(source.next_step_coordinates),
            batch_size=[],
        )
    return RfDiffusionSamplingOutput(
        coordinates=coordinates,
        plddt_fraction=plddt,
        trajectory=trajectory,
        batch_size=[],
    )


class RfDiffusionPipeline(ModelPipeline[RfDiffusionModel, RfDiffusionProcessor], DesignPipeline):
    r"""
    Protein backbone generation pipeline for RFdiffusion.

    Candidate lengths are drawn independently from the same placement random stream.
    """

    model_architecture = "rfdiffusion"

    def prepare(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: RfDiffusionPlacements | None = None,
        templates: Sequence[Template] | str | PathLike[str] = (),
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
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionPipelineInput:
        r"""
        Prepare the source and placement for RFdiffusion.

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
        sampling, lengths = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=True,
        )
        return RfDiffusionPipelineInput(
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
            lengths=lengths,
        )

    def forward(
        self,
        prepared: RfDiffusionPipelineInput,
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
    ) -> tuple[RfDiffusionDesignCandidate, ...]:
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
            Decoded design candidates in generation order. Candidates are collated with the shared training
                collate helper into one dense or ragged nested batch for one reverse-sampling call, then decoded
                in candidate order.
        """
        if num_candidates <= 0:
            fail("value_invalid", RequestRef("num_candidates", str(num_candidates)))
        if seed is not None or generator is not None:
            sampling, lengths = resolve_generators(
                device=self.processor.device,
                seed=seed,
                generator=generator,
                random_preparation=True,
            )
            prepared = replace(prepared, generator=sampling, lengths=lengths)
        realized_candidates = [
            self.prepare_candidate(prepared, partial_diffusion=partial_steps is not None) for _ in range(num_candidates)
        ]
        model_kwargs = {
            "num_sampling_steps": num_sampling_steps,
            "final_step": final_step,
            "partial_steps": partial_steps,
            "noise_scale_ca": noise_scale_ca,
            "final_noise_scale_ca": final_noise_scale_ca,
            "ca_noise_schedule": ca_noise_schedule,
            "noise_scale_frame": noise_scale_frame,
            "final_noise_scale_frame": final_noise_scale_frame,
            "frame_noise_schedule": frame_noise_schedule,
            "align_motif": align_motif,
            "self_conditioning": self_conditioning,
            "symmetric_self_conditioning": symmetric_self_conditioning,
            "return_trajectory": return_trajectory,
            "symmetry_recenter": symmetry_recenter,
            "symmetry_radius_angstrom": symmetry_radius_angstrom,
            "guidance_scale": guidance_scale,
            "guidance_decay": guidance_decay,
            "generator": prepared.generator,
        }
        features = [realized.features for realized, _ in realized_candidates]
        batched_features = collate(features)
        sample = self.model.sample(batched_features, **cast(Any, model_kwargs))
        return tuple(
            self.decode_candidate(realized, sample, placement_map, index=index)
            for index, (realized, placement_map) in enumerate(realized_candidates)
        )

    def postprocess(
        self,
        prepared: RfDiffusionPipelineInput,
        output: tuple[RfDiffusionDesignCandidate, ...],
    ) -> RfDiffusionDesignResult:
        r"""
        Collect independently realised candidates in generation order.

        Args:
            prepared: Bound pipeline input that produced ``output``.
            output: Decoded candidates returned by ``forward``.

        Returns:
            The packaged [`RfDiffusionDesignResult`][].

        Notes:
            Only generated and diffused rows receive regenerated coordinates. Fixed motif coordinates and their evidence
            remain unchanged. Each regenerated row receives N, CA, C and O predictions; side-chain coordinates are
            unavailable and counted, since reconstruction of a side chain with masked identity is not a prediction. Rows
            used as placed backbone frames require complete N, CA and C coordinates.
        """
        return RfDiffusionDesignResult(output)

    def design(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        placement: RfDiffusionPlacements | None = None,
        templates: Sequence[Template] | str | PathLike[str] = (),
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
    ) -> RfDiffusionDesignResult:
        r"""
        Generate independent RFdiffusion candidates.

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

    def prepare_candidate(
        self, prepared: RfDiffusionPipelineInput, *, partial_diffusion: bool = False, timestep: int | None = None
    ) -> tuple[PreparedInput[RfDiffusionInput], PlacementMap]:
        r"""
        Realise one candidate of a bound input into its target correspondence, numeric input, and placement map.

        Args:
            prepared: Bound pipeline input holding declarations and the segment-length stream.
            partial_diffusion: Whether to prepare partial diffusion over the full source structure.
            timestep: Initial timestep stored on the realised candidate input. ``None`` uses the model
                configuration.

        Returns:
            A ``(prepared_input, placement_map)`` pair for one realised candidate.
        """
        if timestep is None:
            timestep = self.model.config.diffuser.num_timesteps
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
        prepared: PreparedInput[RfDiffusionInput],
        output: RfDiffusionSamplingOutput,
        placement_map: PlacementMap,
        *,
        index: int = 0,
    ) -> RfDiffusionDesignCandidate:
        r"""
        Decode one structure from raw model outputs.

        Fixed motifs retain their coordinates and evidence. Atoms without predictions in regenerated residues
        become unobserved. Dense batched and ragged nested batch outputs are selected at ``index`` before decoding.

        Args:
            prepared: Realised candidate input and target correspondence.
            output: Sampled atom14 coordinates, pLDDT fractions, and optional trajectory, either single-item or
                batched along a leading candidate axis.
            placement_map: Realised placement map linking generated and motif spans.
            index: Candidate position in a batched sampling output. Defaults to the first candidate.

        Returns:
            Decoded [`RfDiffusionDesignCandidate`][] with backbone coordinates and pLDDT scores.
        """
        output = _select_sampling_output(output, index)
        coordinates = output.coordinates.detach().cpu().double().numpy().reshape(-1, 3)
        atom = prepared.context.slots.atom
        backbone = np.tile(np.arange(_ATOM14) < _BACKBONE_SLOTS, len(atom) // _ATOM14)
        valid = backbone & prepared.context.scope.atoms[np.maximum(atom, 0)]
        structure, _report = decode_coordinates(
            prepared, coordinates, valid=valid, evidence=CoordinateEvidence.GENERATED
        )
        plddt = floating_numpy(output.plddt_fraction) * 100.0
        system = prepared.context.structure.system
        return RfDiffusionDesignCandidate(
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
            trajectory=output["trajectory"],
        )


@dataclass
class RfDiffusionPipelineInput:
    r"""The source, its evidence and the two random streams every candidate of one call shares."""

    source: Structure | None
    placement: RfDiffusionPlacements | None
    templates: tuple[Template, ...]
    secondary_structure: Tensor | None
    block_adjacency: Tensor | None
    secondary_structure_overrides: Sequence[RfDiffusionSecondaryStructure]
    hotspot: Hotspot | None
    inpaint_sequence: PositionSelection | None
    inpaint_structure: PositionSelection | None
    provide_sequence: Sequence[SymbolicResidueSite]
    symmetry: RfDiffusionPointGroupSymmetry | None
    potentials: Sequence[Potential]
    bonds: Sequence[SymbolicBond]
    length: tuple[int, int] | None
    library: ComponentLibrary | None
    generator: torch.Generator | None
    lengths: np.random.Generator | None


@dataclass(eq=False)
class RfDiffusionDesignCandidate:
    r"""One decoded RFdiffusion backbone candidate."""

    structure: Structure
    placement_map: PlacementMap
    scores: dict[str, Score]
    metrics: dict[str, Metric]
    trajectory: RfDiffusionTrajectory | None


@dataclass(eq=False)
class RfDiffusionDesignResult:
    r"""RFdiffusion candidates in generation order."""

    candidates: tuple[RfDiffusionDesignCandidate, ...]

    @property
    def best(self) -> RfDiffusionDesignCandidate:
        r"""Return the earliest candidate with the highest mean pLDDT."""
        return best(self.candidates, "mean_plddt")
