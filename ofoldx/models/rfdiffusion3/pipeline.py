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

r"""Pipelines for RFdiffusion3."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from os import PathLike

import numpy as np
import torch
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary, configured_library
from ...data.structure import CoordinateEvidence, Structure
from ...data.validation import pointer_to_index
from ...errors import InvalidRequestError, RequestRef, fail
from ...pipelines import DesignPipeline, ModelPipeline
from ...pipelines.generator import resolve_generators
from ...pipelines.input import resolve_polymer_input
from ...results import Metric, Score, best, floating_numpy
from ...templates import Template
from ..conditions import Hotspot, PlacementMap, SymbolicBond, SymbolicResidueSite
from ..design import PositionSelection, produce_design
from ..layout import slot_map, token_layout
from ..preparation import PreparedInput, RegenerationScope, decode_coordinates
from .model import (
    RfDiffusion3Input,
    RfDiffusion3Model,
    RfDiffusion3SamplingOutput,
)
from .processor import (
    RFDIFFUSION3_LAYOUT,
    Potential,
    RfDiffusion3Placements,
    RfDiffusion3PointGroupSymmetry,
    RfDiffusion3Processor,
    RfDiffusion3SecondaryStructure,
)


class RfDiffusion3Pipeline(ModelPipeline[RfDiffusion3Model, RfDiffusion3Processor], DesignPipeline):
    r"""
    All-atom biomolecular structure and sequence design pipeline for RFdiffusion3.

    The pipeline prepares motifs, placements, and point-group symmetry, samples designs
    with the EDM/AF3 reverse-diffusion sampler, and decodes the predicted all-atom
    coordinates back onto the prepared target. Templates, secondary structure, block
    adjacency, secondary-structure overrides, and guidance potentials are not represented
    and are rejected explicitly by the processor; residue hotspots, cyclic chains, pLDDT
    enhancement, non-loopy conditioning, and unindexed guideposts are supported.
    """

    model_architecture = "rfdiffusion3"

    def prepare(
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
        plddt_enhanced: bool = True,
        is_non_loopy: bool | None = None,
        unindex: PositionSelection | Sequence[object] | str | None = None,
        unindex_breaks: Sequence[bool] | None = None,
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfDiffusion3PipelineInput:
        r"""
        Prepare the source target and design controls for RFdiffusion3.

        Args:
            structure: Target structure, polymer sequence(s), inline sequence, or path; ``None`` generates
                without a source when ``placement`` declares every output segment.
            placement: Placement declarations for generated and fixed output segments.
            templates: Unsupported; non-empty values are rejected with ``model_capacity`` (more than one with
                ``value_invalid``).
            secondary_structure: Unsupported; a provided value is rejected with ``model_capacity``.
            block_adjacency: Unsupported; a provided value is rejected with ``model_capacity``.
            secondary_structure_overrides: Unsupported; non-empty values are rejected with ``model_capacity``.
            hotspot: Optional residue hotspot labels lowered to atom-level hotspot features.
            inpaint_sequence: Source positions whose residue identity is hidden.
            inpaint_structure: Source positions whose coordinates are regenerated.
            provide_sequence: Rows whose identity is provided under partial diffusion.
            symmetry: Optional point-group symmetry declaration.
            potentials: Unsupported; non-empty values are rejected with ``model_capacity``.
            bonds: Covalent bonds declared between realized rows.
            length: Optional inclusive bounds on non-receptor output row count.
            partial_diffusion: Whether every row is diffused from source coordinates.
            timestep: Diffusion timestep stored on the prepared features.
            partial_t: Optional partial-diffusion noise level in angstroms.
            cyclic_chains: Optional cyclic chain identifiers; at most one complete de novo peptide chain.
            plddt_enhanced: Enable reference pLDDT conditioning for non-motif tokens. Defaults to True.
            is_non_loopy: Optional non-loopy token conditioning; ``None`` leaves it unset.
            unindex: Optional unindexed guidepost selection appended as a suffix.
            unindex_breaks: Optional motif break flags for unindexed guideposts.
            library: Component definitions used to build structures from sequences.
            seed: Optional seed for preparation and sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and sampling. Mutually exclusive with ``seed``.

        Returns:
            The resolved source, design controls, and random streams for realising designs.
        """
        sampling, lengths = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
            random_preparation=True,
        )
        source: Structure | None
        if structure is None:
            source = None
        elif isinstance(structure, Structure):
            source = structure
        else:
            source = resolve_polymer_input(structure, library=library)
        return RfDiffusion3PipelineInput(
            source=source,
            placement=placement,
            templates=tuple(templates),
            secondary_structure=secondary_structure,
            block_adjacency=block_adjacency,
            secondary_structure_overrides=tuple(secondary_structure_overrides),
            hotspot=hotspot,
            inpaint_sequence=inpaint_sequence,
            inpaint_structure=inpaint_structure,
            provide_sequence=tuple(provide_sequence),
            symmetry=symmetry,
            potentials=tuple(potentials),
            bonds=tuple(bonds),
            length=length,
            partial_diffusion=partial_diffusion,
            timestep=timestep,
            partial_t=partial_t,
            cyclic_chains=tuple(cyclic_chains) if cyclic_chains is not None else None,
            plddt_enhanced=plddt_enhanced,
            is_non_loopy=is_non_loopy,
            unindex=unindex,
            unindex_breaks=tuple(unindex_breaks) if unindex_breaks is not None else None,
            library=library,
            generator=sampling,
            lengths=lengths,
        )

    def forward(
        self,
        prepared: RfDiffusion3PipelineInput,
        *,
        num_candidates: int = 8,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[RfDiffusion3DesignCandidate, ...]:
        r"""
        Realise, sample, and decode candidates from one prepared design request.

        Args:
            prepared: Bound pipeline input holding the source and design controls.
            num_candidates: Number of independently sampled designs.
            num_sampling_steps: Number of reverse-diffusion sampling steps; ``None`` uses the model configuration.
            return_trajectory: Whether each candidate retains the sampling trajectory tensors.
            seed: Optional seed overriding the prepared sampling and preparation streams. Mutually exclusive with
                ``generator``.
            generator: Optional generator overriding the prepared sampling stream. Mutually exclusive with ``seed``.

        Returns:
            Decoded design candidates in sampling order.
        """
        if num_candidates <= 0:
            fail("value_invalid", RequestRef("num_candidates", str(num_candidates)))
        steps = num_sampling_steps
        sampling = prepared.generator
        if seed is not None or generator is not None:
            sampling, lengths = resolve_generators(
                device=self.processor.device,
                seed=seed,
                generator=generator,
                random_preparation=True,
            )
            prepared = replace(prepared, generator=sampling, lengths=lengths)
        realized, placement_map = self.prepare_candidate(prepared)
        sample = self.model.sample(
            realized.features,
            num_samples=num_candidates,
            num_sampling_steps=None if steps is None else int(steps),
            generator=sampling,
            return_trajectory=return_trajectory,
        )
        candidates = []
        for index in range(num_candidates):
            candidates.append(
                self.decode_candidate(
                    realized,
                    sample,
                    placement_map,
                    index=index,
                    library=prepared.library,
                    return_trajectory=return_trajectory,
                )
            )
        return tuple(candidates)

    def postprocess(
        self,
        prepared: RfDiffusion3PipelineInput,
        output: tuple[RfDiffusion3DesignCandidate, ...],
    ) -> RfDiffusion3DesignResult:
        r"""
        Collect decoded candidates in sampling order.

        Args:
            prepared: Bound pipeline input that produced ``output``.
            output: Decoded candidates returned by :meth:`forward`.

        Returns:
            The packaged [`RfDiffusion3DesignResult`][].
        """
        del prepared
        return RfDiffusion3DesignResult(output)

    def design(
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
        plddt_enhanced: bool = True,
        is_non_loopy: bool | None = None,
        unindex: PositionSelection | Sequence[object] | str | None = None,
        unindex_breaks: Sequence[bool] | None = None,
        library: ComponentLibrary | None = None,
        num_candidates: int = 8,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfDiffusion3DesignResult:
        r"""
        Generate independent RFdiffusion3 all-atom designs.

        Args:
            structure: Target structure, polymer sequence(s), inline sequence, or path; ``None`` generates
                without a source when ``placement`` declares every output segment.
            placement: Placement declarations for generated and fixed output segments.
            templates: Unsupported; non-empty values are rejected with ``model_capacity`` (more than one with
                ``value_invalid``).
            secondary_structure: Unsupported; a provided value is rejected with ``model_capacity``.
            block_adjacency: Unsupported; a provided value is rejected with ``model_capacity``.
            secondary_structure_overrides: Unsupported; non-empty values are rejected with ``model_capacity``.
            hotspot: Optional residue hotspot labels lowered to atom-level hotspot features.
            inpaint_sequence: Source positions whose residue identity is hidden.
            inpaint_structure: Source positions whose coordinates are regenerated.
            provide_sequence: Rows whose identity is provided under partial diffusion.
            symmetry: Optional point-group symmetry declaration.
            potentials: Unsupported; non-empty values are rejected with ``model_capacity``.
            bonds: Covalent bonds declared between realized rows.
            length: Optional inclusive bounds on non-receptor output row count.
            partial_diffusion: Whether every row is diffused from source coordinates.
            timestep: Diffusion timestep stored on the prepared features.
            partial_t: Optional partial-diffusion noise level in angstroms.
            cyclic_chains: Optional cyclic chain identifiers; at most one complete de novo peptide chain.
            plddt_enhanced: Enable reference pLDDT conditioning for non-motif tokens. Defaults to True.
            is_non_loopy: Optional non-loopy token conditioning; ``None`` leaves it unset.
            unindex: Optional unindexed guidepost selection appended as a suffix.
            unindex_breaks: Optional motif break flags for unindexed guideposts.
            library: Component definitions used to build structures from sequences.
            num_candidates: Number of independently sampled designs.
            num_sampling_steps: Number of reverse-diffusion sampling steps; ``None`` uses the model configuration.
            return_trajectory: Whether each candidate retains trajectory tensors.
            seed: Optional seed for preparation and sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and sampling. Mutually exclusive with ``seed``.

        Returns:
            The candidates in sampling order, each decoded onto its own realised target.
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
            partial_diffusion=partial_diffusion,
            timestep=timestep,
            partial_t=partial_t,
            cyclic_chains=cyclic_chains,
            plddt_enhanced=plddt_enhanced,
            is_non_loopy=is_non_loopy,
            unindex=unindex,
            unindex_breaks=unindex_breaks,
            library=library,
            seed=seed,
            generator=generator,
        )
        output = self.forward(
            prepared,
            num_candidates=num_candidates,
            num_sampling_steps=num_sampling_steps,
            return_trajectory=return_trajectory,
        )
        return self.postprocess(prepared, output)

    def prepare_candidate(
        self,
        prepared: RfDiffusion3PipelineInput,
    ) -> tuple[PreparedInput[RfDiffusion3Input], PlacementMap]:
        r"""
        Realise one candidate target into its numeric model input and placement map.

        Args:
            prepared: Bound pipeline input holding target declarations.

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
            partial_diffusion=prepared.partial_diffusion,
            timestep=prepared.timestep,
            partial_t=prepared.partial_t,
            cyclic_chains=prepared.cyclic_chains,
            plddt_enhanced=prepared.plddt_enhanced,
            is_non_loopy=prepared.is_non_loopy,
            unindex=prepared.unindex,
            unindex_breaks=prepared.unindex_breaks,
            library=prepared.library,
            generator=prepared.lengths,
        )

    def decode_candidate(
        self,
        prepared: PreparedInput[RfDiffusion3Input],
        output: RfDiffusion3SamplingOutput,
        placement_map: PlacementMap,
        *,
        index: int = 0,
        library: ComponentLibrary | None = None,
        return_trajectory: bool = False,
    ) -> RfDiffusion3DesignCandidate:
        r"""
        Decode one all-atom design from raw model outputs.

        Args:
            prepared: Realised candidate input and target correspondence.
            output: Sampled coordinates, sequence logits/indices, and trajectories.
            placement_map: Realised placement map linking generated and fixed spans.
            index: Sample index along the diffusion batch axis.
            library: Component definitions for sampled residue identities.
            return_trajectory: Whether to retain stacked trajectory tensors.

        Returns:
            Decoded [`RfDiffusion3DesignCandidate`][] with all-atom coordinates and sequence scores.
        """
        coordinates_tensor = output.coordinates
        if coordinates_tensor is None:
            fail("value_invalid", RequestRef("output.coordinates", "None"))
        if coordinates_tensor.ndim == 4:
            coordinates_sample = coordinates_tensor[0, index]
        elif coordinates_tensor.ndim >= 3:
            coordinates_sample = coordinates_tensor[index]
        else:
            coordinates_sample = coordinates_tensor
        coordinates = coordinates_sample.detach().cpu().double().numpy().reshape(-1, 3)
        scores: dict[str, Score] = {}
        metrics: dict[str, Metric] = {}
        logits = output.sequence_logits
        indices = output.sequence_indices
        sequence_indices: np.ndarray | None = None
        if indices is not None:
            if indices.ndim == 3:
                indices_sample = indices[0, index]
            elif indices.ndim >= 2:
                indices_sample = indices[index]
            else:
                indices_sample = indices
            sequence_indices = indices_sample.detach().cpu().numpy().astype(np.int64)
            prepared = _assign_sequence(prepared, sequence_indices, library)
        atom = prepared.context.slots.atom
        valid = (atom >= 0) & prepared.context.scope.atoms[np.maximum(atom, 0)]
        structure, _report = decode_coordinates(
            prepared,
            coordinates,
            valid=valid,
            evidence=CoordinateEvidence.GENERATED,
        )

        if logits is not None:
            if logits.ndim == 4:
                logits_sample = logits[0, index]
            elif logits.ndim >= 3:
                logits_sample = logits[index]
            else:
                logits_sample = logits
            valid_mask = self.model.diffusion_module.sequence_head.valid_output_mask.to(logits_sample.device)
            masked_logits = logits_sample.detach().masked_fill(~valid_mask, float("-inf"))
            probabilities = torch.softmax(masked_logits, dim=-1).max(dim=-1).values
            mean_probability = float(probabilities.mean().item()) if probabilities.numel() else 1.0
            scores["mean_sequence_probability"] = Score(
                mean_probability,
                unit="0-1",
                preferred="higher",
            )
            system = prepared.context.structure.system
            layout = prepared.context.slots.layout
            try:
                axis = system.component_refs(layout.token_component)
            except (InvalidRequestError, ValueError):
                axis = None
            if axis is not None:
                metrics["sequence_probability"] = Metric(
                    values=floating_numpy(probabilities),
                    axis=axis,
                    unit="0-1",
                )

        trajectory: dict[str, Tensor] | None = None
        if return_trajectory:
            trajectory = {}
            for name in (
                "noisy_coordinates_trajectory",
                "denoised_coordinates_trajectory",
                "timesteps",
                "sequence_entropy_trajectory",
            ):
                value = getattr(output, name, None)
                if isinstance(value, Tensor):
                    if (
                        name in {"noisy_coordinates_trajectory", "denoised_coordinates_trajectory"} and value.ndim == 5
                    ) or (name == "sequence_entropy_trajectory" and value.ndim == 4):
                        trajectory[name] = value[0, :, index]
                    elif name == "timesteps" and value.ndim >= 2:
                        trajectory[name] = value[0]
                    elif name == "timesteps":
                        trajectory[name] = value
                    else:
                        trajectory[name] = value[:, index] if value.ndim > 1 else value

        return RfDiffusion3DesignCandidate(
            structure=structure,
            placement_map=placement_map,
            sequence_indices=sequence_indices,
            scores=scores,
            metrics=metrics,
            trajectory=trajectory,
        )


@dataclass
class RfDiffusion3PipelineInput:
    r"""The source, design controls, and random stream shared by every candidate of one call."""

    source: Structure | None
    placement: RfDiffusion3Placements | None
    templates: tuple[Template, ...]
    secondary_structure: Tensor | None
    block_adjacency: Tensor | None
    secondary_structure_overrides: tuple[RfDiffusion3SecondaryStructure, ...]
    hotspot: Hotspot | None
    inpaint_sequence: PositionSelection | None
    inpaint_structure: PositionSelection | None
    provide_sequence: tuple[SymbolicResidueSite, ...]
    symmetry: RfDiffusion3PointGroupSymmetry | None
    potentials: tuple[Potential, ...]
    bonds: tuple[SymbolicBond, ...]
    length: tuple[int, int] | None
    partial_diffusion: bool
    timestep: float | None
    library: ComponentLibrary | None
    plddt_enhanced: bool = True
    is_non_loopy: bool | None = None
    unindex: PositionSelection | Sequence[object] | str | None = None
    unindex_breaks: tuple[bool, ...] | None = None
    partial_t: float | None = None
    cyclic_chains: tuple[str, ...] | None = None
    generator: torch.Generator | None = None
    lengths: np.random.Generator | None = None


@dataclass(eq=False)
class RfDiffusion3DesignCandidate:
    r"""One decoded RFdiffusion3 all-atom design candidate."""

    structure: Structure
    placement_map: PlacementMap
    sequence_indices: np.ndarray | None
    scores: dict[str, Score]
    metrics: dict[str, Metric]
    trajectory: dict[str, Tensor] | None


@dataclass(eq=False)
class RfDiffusion3DesignResult:
    r"""RFdiffusion3 design candidates in sampling order."""

    candidates: tuple[RfDiffusion3DesignCandidate, ...]

    @property
    def best(self) -> RfDiffusion3DesignCandidate:
        r"""Return the earliest candidate with the highest sequence probability."""
        if not self.candidates:
            fail("value_invalid", RequestRef("candidates", "empty"))
        if all("mean_sequence_probability" in candidate.scores for candidate in self.candidates):
            return best(self.candidates, "mean_sequence_probability")
        return self.candidates[0]


def _assign_sequence(
    prepared: PreparedInput[RfDiffusion3Input], sequence: np.ndarray, library: ComponentLibrary | None
) -> PreparedInput[RfDiffusion3Input]:
    r"""Bind the sampled residue identities to their atom slots before assigning coordinates."""
    context = prepared.context
    slots = context.slots
    features = prepared.features
    mutable = features.is_protein[0].cpu().numpy() & slots.layout.token_is_residue
    fixed = features.is_motif_atom_with_fixed_seq[0] | features.is_motif_atom_unindexed[0]
    mutable[slots.token[fixed.cpu().numpy()]] = False
    if not mutable.any():
        return prepared

    target, _ = produce_design(
        prepared,
        sequence[mutable],
        positions=slots.layout.token_component[mutable],
        table=RFDIFFUSION3_LAYOUT,
        library=configured_library() if library is None else library,
    )
    layout = token_layout(target.system, RFDIFFUSION3_LAYOUT)
    assigned = slot_map(target.system, layout, RFDIFFUSION3_LAYOUT)
    # Generated residues occupy all 14 slots. Fixed residues contain only their bound atoms.
    present = (assigned.atom >= 0) | mutable[assigned.token]
    assigned = replace(assigned, atom=assigned.atom[present], token=assigned.token[present])
    component = pointer_to_index(context.structure.system.component_atom_ptr)
    scope = RegenerationScope.components(target.system, np.unique(component[context.scope.atoms]))
    return replace(prepared, context=replace(context, structure=target, slots=assigned, scope=scope))
