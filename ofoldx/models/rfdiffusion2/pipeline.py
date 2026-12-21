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

r"""Pipelines for RFdiffusion2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from os import PathLike

import numpy as np
import torch
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...data.structure import CoordinateEvidence, Structure
from ...errors import RequestRef, fail
from ...pipelines import DesignPipeline, ModelPipeline, resolve_generator
from ...pipelines.input import resolve_polymer_input
from ...results import Metric, Score, best, floating_numpy
from ..preparation import PreparedInput, decode_coordinates
from ..training import collate
from .model import (
    RfDiffusion2Input,
    RfDiffusion2Model,
    RfDiffusion2SamplingOutput,
    RfDiffusion2Trajectory,
)
from .processor import RfDiffusion2Processor, decode_sequence_indices


class RfDiffusion2Pipeline(ModelPipeline[RfDiffusion2Model, RfDiffusion2Processor], DesignPipeline):
    r"""
    All-atom biomolecular structure and sequence design pipeline for RFdiffusion2.

    The pipeline prepares a protein, nucleic-acid, or ligand-containing target, samples
    designs with reverse flow matching, and decodes the predicted all-atom coordinates
    back onto the prepared target.
    """

    model_architecture = "rfdiffusion2"

    def prepare(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        motif_mask: Tensor | np.ndarray | Sequence[bool] | None = None,
        inpaint_sequence: Tensor | np.ndarray | Sequence[int] | None = None,
        inpaint_structure: Tensor | np.ndarray | Sequence[int] | None = None,
        timestep: float = 0.0,
        library: ComponentLibrary | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfDiffusion2PipelineInput:
        r"""
        Prepare the source target and design controls for RFdiffusion2.

        Args:
            structure: Target structure, polymer sequence(s), inline sequence, or path.
            motif_mask: Per-token fixed-motif mask; defaults to tokens with observed backbones.
            inpaint_sequence: Token positions whose identity is hidden from the model.
            inpaint_structure: Token positions whose coordinates are regenerated rather than fixed.
            timestep: Initial normalized flow time stored on the prepared features.
            library: Component definitions used when building structures from sequences.
            seed: Optional seed for reverse sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for reverse sampling. Mutually exclusive with ``seed``.

        Returns:
            The resolved source and random stream for realising independent designs.

        Raises:
            InvalidRequestError: If no structure, sequence, or path is supplied.
        """
        if structure is None:
            fail("value_invalid", RequestRef("structure", "None"))
        sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
        return RfDiffusion2PipelineInput(
            source=resolve_polymer_input(structure, library=library),
            motif_mask=motif_mask,
            inpaint_sequence=inpaint_sequence,
            inpaint_structure=inpaint_structure,
            timestep=float(timestep),
            library=library,
            generator=sampling,
        )

    def forward(
        self,
        prepared: RfDiffusion2PipelineInput,
        *,
        num_candidates: int = 1,
        num_sampling_steps: int | None = None,
        self_conditioning: bool | None = None,
        return_trajectory: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[RfDiffusion2DesignCandidate, ...]:
        r"""
        Realise, sample, and decode candidates in one continuous random stream.

        Args:
            prepared: Bound pipeline input holding the source and RNG stream.
            num_candidates: Number of independently realised designs.
            num_sampling_steps: Number of reverse flow steps; ``None`` uses the model configuration.
            self_conditioning: Whether previous clean predictions condition the next step.
            return_trajectory: Whether every step's prediction is retained.
            seed: Optional seed overriding the prepared generator. Mutually exclusive with ``generator``.
            generator: Optional generator overriding the prepared stream. Mutually exclusive with ``seed``.

        Returns:
            Decoded design candidates in generation order. Realised candidates are collated with
                ``ofoldx.models.training.collate``, sampled in one call, and decoded back onto their
                own targets with their batch index.
        """
        if num_candidates <= 0:
            fail("value_invalid", RequestRef("num_candidates", str(num_candidates)))
        sampling = prepared.generator
        if seed is not None or generator is not None:
            sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
            prepared = replace(prepared, generator=sampling)
        if self_conditioning is None:
            self_conditioning = bool(self.model.config.inference.structure_self_conditioning)
        realized_candidates = [self.prepare_candidate(prepared) for _ in range(num_candidates)]
        batched_features = collate([realized.features for realized, _ in realized_candidates])
        sampled = self.model.sample(
            batched_features,
            num_sampling_steps=num_sampling_steps,
            self_conditioning=self_conditioning,
            return_trajectory=return_trajectory,
            generator=prepared.generator,
        )
        return tuple(
            self.decode_candidate(realized, sampled, placement_map, index=index)
            for index, (realized, placement_map) in enumerate(realized_candidates)
        )

    def postprocess(
        self,
        prepared: RfDiffusion2PipelineInput,
        output: tuple[RfDiffusion2DesignCandidate, ...],
    ) -> RfDiffusion2DesignResult:
        r"""
        Collect independently realised candidates in generation order.

        Args:
            prepared: Bound pipeline input that produced ``output``.
            output: Decoded candidates returned by :meth:`forward`.

        Returns:
            The packaged [`RfDiffusion2DesignResult`][].
        """
        del prepared
        return RfDiffusion2DesignResult(output)

    def design(
        self,
        structure: Structure | PolymerSequence | Sequence[PolymerSequence] | str | PathLike[str] | None = None,
        *,
        motif_mask: Tensor | np.ndarray | Sequence[bool] | None = None,
        inpaint_sequence: Tensor | np.ndarray | Sequence[int] | None = None,
        inpaint_structure: Tensor | np.ndarray | Sequence[int] | None = None,
        timestep: float = 0.0,
        library: ComponentLibrary | None = None,
        num_candidates: int = 1,
        num_sampling_steps: int | None = None,
        self_conditioning: bool | None = None,
        return_trajectory: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfDiffusion2DesignResult:
        r"""
        Generate independent RFdiffusion2 all-atom designs.

        Args:
            structure: Target structure, polymer sequence(s), inline sequence, or path.
            motif_mask: Per-token fixed-motif mask; defaults to observed backbone tokens.
            inpaint_sequence: Token positions whose identity is hidden from the model.
            inpaint_structure: Token positions whose coordinates are regenerated rather than fixed.
            timestep: Initial normalized flow time stored on the prepared features.
            library: Component definitions used when building structures from sequences.
            num_candidates: Number of independently realised designs.
            num_sampling_steps: Number of reverse flow steps; ``None`` uses the model configuration.
            self_conditioning: Whether previous clean predictions condition the next step.
            return_trajectory: Whether every step's prediction is retained.
            seed: Optional seed for reverse sampling. Mutually exclusive with ``generator``.
            generator: Optional generator for reverse sampling. Mutually exclusive with ``seed``.

        Returns:
            The candidates in generation order, each decoded onto its own realised target.
        """
        prepared = self.prepare(
            structure,
            motif_mask=motif_mask,
            inpaint_sequence=inpaint_sequence,
            inpaint_structure=inpaint_structure,
            timestep=timestep,
            library=library,
            seed=seed,
            generator=generator,
        )
        output = self.forward(
            prepared,
            num_candidates=num_candidates,
            num_sampling_steps=num_sampling_steps,
            self_conditioning=self_conditioning,
            return_trajectory=return_trajectory,
        )
        return self.postprocess(prepared, output)

    def prepare_candidate(
        self,
        prepared: RfDiffusion2PipelineInput,
    ) -> tuple[PreparedInput[RfDiffusion2Input], dict[str, dict[str, tuple[object, ...]]]]:
        r"""
        Realise one candidate target into its numeric input, correspondence, and placement map.

        Args:
            prepared: Bound pipeline input holding target declarations.

        Returns:
            Prepared input, target correspondence, and the per-instance placement map for one
            realised candidate.
        """
        return self.processor.realize(
            prepared.source,
            motif_mask=prepared.motif_mask,
            inpaint_sequence=prepared.inpaint_sequence,
            inpaint_structure=prepared.inpaint_structure,
            timestep=prepared.timestep,
            library=prepared.library,
        )

    def decode_candidate(
        self,
        prepared: PreparedInput[RfDiffusion2Input],
        output: RfDiffusion2SamplingOutput,
        placement_map: dict[str, dict[str, tuple[object, ...]]] | None = None,
        *,
        index: int = 0,
    ) -> RfDiffusion2DesignCandidate:
        r"""
        Decode one all-atom design from raw model outputs.

        Batched sampling outputs are indexed at ``index`` before decoding.

        Args:
            prepared: Realised candidate input and target correspondence.
            output: Sampled coordinates, confidence fractions, and optional trajectory.
            placement_map: Realised placement map linking generated and motif spans.
            index: Candidate position in a dense or ragged batched sampling output. Defaults to the first.

        Returns:
            Decoded [`RfDiffusion2DesignCandidate`][] with all-atom coordinates, placement map,
            pLDDT scores, and sequence predictions.
        """
        coordinates = output.coordinates[index].detach().cpu().double().numpy().reshape(-1, 3)
        atom = prepared.context.slots.atom
        valid = (atom >= 0) & prepared.context.scope.atoms[np.maximum(atom, 0)]
        structure, _ = decode_coordinates(
            prepared,
            coordinates,
            valid=valid,
            evidence=CoordinateEvidence.GENERATED,
        )
        plddt = floating_numpy(output.plddt_fraction[index]) * 100.0
        plddt = np.asarray(plddt, dtype=np.float32).reshape(-1)
        sequence_indices = output.sequence_indices[index].detach().cpu().numpy().astype(np.int64).reshape(-1)
        sequence = decode_sequence_indices(sequence_indices)
        system = prepared.context.structure.system
        layout = prepared.context.slots.layout
        trajectory = None
        source = output["trajectory"]
        if source is not None:
            trajectory = RfDiffusion2Trajectory(
                timesteps=source.timesteps[index],
                predicted_clean_coordinates=source.predicted_clean_coordinates[index],
                next_step_coordinates=source.next_step_coordinates[index],
                plddt_fraction=source.plddt_fraction[index],
                batch_size=[],
            )
        return RfDiffusion2DesignCandidate(
            structure=structure,
            placement_map=placement_map if placement_map is not None else {},
            scores={"mean_plddt": Score(float(np.mean(plddt)), unit="0-100", preferred="higher")},
            metrics={
                "plddt": Metric(
                    values=plddt,
                    axis=system.component_refs(layout.token_component),
                    unit="0-100",
                )
            },
            trajectory=trajectory,
            sequence=sequence,
            sequence_indices=sequence_indices,
        )


@dataclass
class RfDiffusion2PipelineInput:
    r"""The source, its design controls, and random stream shared by every candidate of one call."""

    source: Structure
    motif_mask: Tensor | np.ndarray | Sequence[bool] | None
    inpaint_sequence: Tensor | np.ndarray | Sequence[int] | None
    inpaint_structure: Tensor | np.ndarray | Sequence[int] | None
    timestep: float
    library: ComponentLibrary | None
    generator: torch.Generator | None


@dataclass(eq=False)
class RfDiffusion2DesignCandidate:
    r"""
    One decoded RFdiffusion2 all-atom design candidate, including surfaced sequence predictions.

    ``placement_map`` maps each prepared instance name to its token, motif, generated, and
    small-molecule token-index spans.
    """

    structure: Structure
    placement_map: dict[str, dict[str, tuple[object, ...]]]
    scores: dict[str, Score]
    metrics: dict[str, Metric]
    trajectory: RfDiffusion2Trajectory | None
    sequence: str = ""
    sequence_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


@dataclass(eq=False)
class RfDiffusion2DesignResult:
    r"""RFdiffusion2 design candidates in generation order."""

    candidates: tuple[RfDiffusion2DesignCandidate, ...]

    @property
    def best(self) -> RfDiffusion2DesignCandidate:
        r"""Return the earliest candidate with the highest mean pLDDT."""
        return best(self.candidates, "mean_plddt")
