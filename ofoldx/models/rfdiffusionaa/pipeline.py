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

r"""Pipelines for RFdiffusion All-Atom."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from os import PathLike

import numpy as np
import torch
from torch import Tensor

from ...chemistry.construction import PolymerSequence
from ...chemistry.definitions import ComponentLibrary
from ...chemistry.profile import NTOTAL
from ...data.residue_constants import AMINO_ACID_ATOM14_NAMES
from ...data.structure import CoordinateEvidence, Structure
from ...errors import RequestRef, fail
from ...pipelines import DesignPipeline, ModelPipeline, resolve_generator
from ...pipelines.input import resolve_polymer_input
from ...results import Metric, Score, best, floating_numpy
from ..preparation import PreparedInput, decode_coordinates
from .model import (
    RfDiffusionAAInput,
    RfDiffusionAAModel,
    RfDiffusionAASamplingOutput,
    RfDiffusionAATrajectory,
)
from .processor import RfDiffusionAAProcessor, decode_sequence_indices


class RfDiffusionAAPipeline(ModelPipeline[RfDiffusionAAModel, RfDiffusionAAProcessor], DesignPipeline):
    r"""
    All-atom biomolecular structure and sequence design pipeline for RFdiffusion All-Atom.

    The pipeline prepares a protein, nucleic-acid, or ligand-containing target, samples
    designs by reverse diffusion with autoregressive sequence decoding, and decodes the
    predicted all-atom coordinates back onto the prepared target.
    """

    model_architecture = "rfdiffusionaa"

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
    ) -> RfDiffusionAAPipelineInput:
        r"""
        Prepare the source target and design controls for RFdiffusion All-Atom.

        Args:
            structure: Target structure, polymer sequence(s), inline sequence, or path.
            motif_mask: Per-token fixed-motif mask; defaults to tokens with observed backbones.
            inpaint_sequence: Token positions whose identity is hidden from the model.
            inpaint_structure: Token positions whose coordinates are regenerated rather than fixed.
            timestep: Initial diffusion timestep stored on the prepared features.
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
        return RfDiffusionAAPipelineInput(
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
        prepared: RfDiffusionAAPipelineInput,
        *,
        num_candidates: int = 1,
        num_sampling_steps: int | None = None,
        final_step: int | None = None,
        partial_steps: int | None = None,
        translation_noise_scale: float | None = None,
        rotation_noise_scale: float | None = None,
        align_motif: bool | None = None,
        self_conditioning: bool | None = None,
        return_trajectory: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[RfDiffusionAADesignCandidate, ...]:
        r"""
        Realise, sample, and decode candidates in one continuous random stream.

        Args:
            prepared: Bound pipeline input holding the source and RNG stream.
            num_candidates: Number of independently realised designs.
            num_sampling_steps: Number of reverse diffusion steps; ``None`` uses the model configuration.
            final_step: Last reverse timestep executed; ``None`` uses the model configuration.
            partial_steps: Optional partial-diffusion start timestep.
            translation_noise_scale: Translation-noise scale.
            rotation_noise_scale: Rotation-noise scale.
            align_motif: Whether each step aligns the prediction onto the fixed motif.
            self_conditioning: Whether previous clean predictions condition the next step.
            return_trajectory: Whether every step's prediction is retained.
            seed: Optional seed overriding the prepared generator. Mutually exclusive with ``generator``.
            generator: Optional generator overriding the prepared stream. Mutually exclusive with ``seed``.

        Returns:
            Decoded design candidates in generation order.
        """
        if num_candidates <= 0:
            fail("value_invalid", RequestRef("num_candidates", str(num_candidates)))
        if seed is not None or generator is not None:
            sampling = resolve_generator(device=self.processor.device, seed=seed, generator=generator)
            prepared = replace(prepared, generator=sampling)
        if align_motif is None:
            align_motif = bool(self.model.config.inference.align_motif)
        if self_conditioning is None:
            self_conditioning = bool(self.model.config.inference.structure_self_conditioning)
        candidates = []
        for _candidate in range(num_candidates):
            realized, placement_map = self.prepare_candidate(prepared)
            sample = self.model.sample(
                realized.features,
                num_sampling_steps=num_sampling_steps,
                final_step=final_step,
                partial_steps=partial_steps,
                translation_noise_scale=translation_noise_scale,
                rotation_noise_scale=rotation_noise_scale,
                align_motif=align_motif,
                self_conditioning=self_conditioning,
                return_trajectory=return_trajectory,
                generator=prepared.generator,
            )
            candidates.append(self.decode_candidate(realized, sample, placement_map))
        return tuple(candidates)

    def postprocess(
        self,
        prepared: RfDiffusionAAPipelineInput,
        output: tuple[RfDiffusionAADesignCandidate, ...],
    ) -> RfDiffusionAADesignResult:
        r"""
        Collect independently realised candidates in generation order.

        Args:
            prepared: Bound pipeline input that produced ``output``.
            output: Decoded candidates returned by :meth:`forward`.

        Returns:
            The packaged [`RfDiffusionAADesignResult`][].
        """
        del prepared
        return RfDiffusionAADesignResult(output)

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
        final_step: int | None = None,
        partial_steps: int | None = None,
        translation_noise_scale: float | None = None,
        rotation_noise_scale: float | None = None,
        align_motif: bool | None = None,
        self_conditioning: bool | None = None,
        return_trajectory: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionAADesignResult:
        r"""
        Generate independent RFdiffusion All-Atom designs.

        Args:
            structure: Target structure, polymer sequence(s), inline sequence, or path.
            motif_mask: Per-token fixed-motif mask; defaults to observed backbone tokens.
            inpaint_sequence: Token positions whose identity is hidden from the model.
            inpaint_structure: Token positions whose coordinates are regenerated rather than fixed.
            timestep: Initial diffusion timestep stored on the prepared features.
            library: Component definitions used when building structures from sequences.
            num_candidates: Number of independently realised designs.
            num_sampling_steps: Number of reverse diffusion steps; ``None`` uses the model configuration.
            final_step: Last reverse timestep executed; ``None`` uses the model configuration.
            partial_steps: Optional partial-diffusion start timestep.
            translation_noise_scale: Translation-noise scale.
            rotation_noise_scale: Rotation-noise scale.
            align_motif: Whether each step aligns to the fixed motif.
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
            final_step=final_step,
            partial_steps=partial_steps,
            translation_noise_scale=translation_noise_scale,
            rotation_noise_scale=rotation_noise_scale,
            align_motif=align_motif,
            self_conditioning=self_conditioning,
            return_trajectory=return_trajectory,
        )
        return self.postprocess(prepared, output)

    def prepare_candidate(
        self,
        prepared: RfDiffusionAAPipelineInput,
    ) -> tuple[PreparedInput[RfDiffusionAAInput], dict[str, dict[str, tuple[object, ...]]]]:
        r"""
        Realise one candidate target into its numeric input and placement map.

        Args:
            prepared: Bound pipeline input holding target declarations.

        Returns:
            A ``(prepared_input, placement_map)`` pair for one realised candidate.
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
        prepared: PreparedInput[RfDiffusionAAInput],
        output: RfDiffusionAASamplingOutput,
        placement_map: dict[str, dict[str, tuple[object, ...]]],
    ) -> RfDiffusionAADesignCandidate:
        r"""
        Decode one all-atom design from raw model outputs.

        Args:
            prepared: Realised candidate input and target correspondence.
            output: Batch-one sampled coordinates, confidence fractions, and optional trajectory.
            placement_map: Realised placement map linking generated and motif spans.

        Returns:
            Decoded [`RfDiffusionAADesignCandidate`][] with all-atom coordinates, pLDDT scores,
            the decoded sequence string and token indices, and the nonempty placement map.
        """
        sampled = output.coordinates.detach().cpu().numpy()
        atom14 = len(AMINO_ACID_ATOM14_NAMES["ALA"])
        if sampled.ndim != 3 or sampled.shape[-2:] != (atom14, 3):
            fail("value_invalid", RequestRef("coordinates", str(tuple(sampled.shape))))
        tokens = sampled.shape[0]
        sequence_tensor = (
            output.sequence_indices.detach().cpu().long()
            if isinstance(output.sequence_indices, Tensor)
            else output.sequence_indices
        )
        sequence_indices = np.asarray(sequence_tensor, dtype=np.int64).reshape(-1)
        if sequence_indices.shape[0] != tokens:
            fail(
                "value_invalid",
                RequestRef("sequence_indices", str(tuple(sequence_indices.shape))),
                expected=(tokens,),
            )
        sequence = decode_sequence_indices(sequence_indices)
        full = np.zeros((tokens, NTOTAL, 3), dtype=np.float64)
        full[:, :atom14] = sampled
        coordinates = full.reshape(-1, 3)
        atom = prepared.context.slots.atom
        slot_axis = np.arange(len(atom)) % NTOTAL
        valid = (atom >= 0) & (slot_axis < atom14) & prepared.context.scope.atoms[np.maximum(atom, 0)]
        structure, _report = decode_coordinates(
            prepared,
            coordinates,
            valid=valid,
            evidence=CoordinateEvidence.GENERATED,
        )
        plddt = floating_numpy(output.plddt_fraction) * 100.0
        plddt = np.asarray(plddt, dtype=np.float32).reshape(-1)
        system = prepared.context.structure.system
        layout = prepared.context.slots.layout
        return RfDiffusionAADesignCandidate(
            structure=structure,
            placement_map=placement_map,
            scores={"mean_plddt": Score(float(np.mean(plddt)), unit="0-100", preferred="higher")},
            metrics={
                "plddt": Metric(
                    values=plddt,
                    axis=system.component_refs(layout.token_component),
                    unit="0-100",
                )
            },
            trajectory=output["trajectory"] if "trajectory" in output else None,
            sequence=sequence,
            sequence_indices=sequence_indices,
        )


@dataclass
class RfDiffusionAAPipelineInput:
    r"""The source, its design controls, and random stream shared by every candidate of one call."""

    source: Structure
    motif_mask: Tensor | np.ndarray | Sequence[bool] | None
    inpaint_sequence: Tensor | np.ndarray | Sequence[int] | None
    inpaint_structure: Tensor | np.ndarray | Sequence[int] | None
    timestep: float
    library: ComponentLibrary | None
    generator: torch.Generator | None


@dataclass(eq=False)
class RfDiffusionAADesignCandidate:
    r"""
    One decoded RFdiffusion All-Atom design candidate.

    ``structure`` carries the decoded all-atom geometry on the prepared target topology.
    ``sequence`` and ``sequence_indices`` carry the decoded canonical 72-class token sequence;
    element identities for ligand atom tokens are carried separately in the model features and
    chemistry rows. ``decode_sequence_indices`` gives the one-letter string. ``placement_map`` maps
    each prepared instance name to its token,
    motif, generated, and small-molecule token-index spans.
    """

    structure: Structure
    placement_map: dict[str, dict[str, tuple[object, ...]]]
    scores: dict[str, Score]
    metrics: dict[str, Metric]
    trajectory: RfDiffusionAATrajectory | None
    sequence: str = ""
    sequence_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


@dataclass(eq=False)
class RfDiffusionAADesignResult:
    r"""RFdiffusion All-Atom design candidates in generation order."""

    candidates: tuple[RfDiffusionAADesignCandidate, ...]

    @property
    def best(self) -> RfDiffusionAADesignCandidate:
        r"""Return the earliest candidate with the highest mean pLDDT."""
        return best(self.candidates, "mean_plddt")
