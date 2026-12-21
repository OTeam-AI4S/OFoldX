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

r"""Pipelines for DiffDock-L.

Receptor residue identity features use the canonical 72-class ``TOKENS`` vocabulary and
residue features consume caller-supplied precomputed embeddings of the configured width.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ...chemistry.definitions import ChemicalComponent, ComponentLibrary
from ...errors import RequestRef, fail
from ...pipelines import FoldPipeline, ModelPipeline
from ...pipelines.generator import resolve_generator, resolve_generators
from ...pipelines.input import StructureInput, resolve_structure_input
from ...results import FoldPrediction, FoldResult, Score
from ..preparation import PreparedInput, decode_coordinates
from .model import DiffDockInput, DiffDockModel, DiffDockSamplingOutput
from .processor import DiffDockProcessor


class DiffDockPipeline(ModelPipeline[DiffDockModel, DiffDockProcessor], FoldPipeline):
    r"""
    Protein-ligand docking pipeline for DiffDock-L.

    Preparation emits ligand and all-atom receptor geometry features together with canonical
    72-class receptor token classes. Callers may additionally provide precomputed
    configured-width residue embeddings for the score and confidence graphs.
    """

    model_architecture = "diffdock"

    @property
    def supports_sampling_steps(self) -> bool:
        return True

    def prepare(
        self,
        structure: StructureInput,
        *,
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
        lm_embeddings: Tensor | NDArray[np.floating] | None = None,
        confidence_lm_embeddings: Tensor | NDArray[np.floating] | None = None,
        generator: torch.Generator | np.random.Generator | None = None,
    ) -> PreparedInput[DiffDockInput]:
        r"""
        Prepare one protein-ligand complex for DiffDock-L.

        Args:
            structure: Structure, typed polymer input, ``Recipe``, or inline recipe
                (see ``resolve_structure_input``) containing protein and ligand components.
            library: Component library for building a target. Defaults to the configured CCD.
            components: Additional component definitions for building a target.
            lm_embeddings: Optional residue-axis precomputed embeddings ``(num_residues, residue_feature_size)``
                for the score graph.
            confidence_lm_embeddings: Optional residue-axis precomputed embeddings for the confidence graph.
                Defaults to ``lm_embeddings``.
            generator: Optional preparation RNG used to seed missing reference conformers.

        Returns:
            Prepared model input and ligand correspondence.
        """
        target, _ = resolve_structure_input(structure, library=library, components=components)
        return self.processor.prepare_input(
            target,
            lm_embeddings=lm_embeddings,
            confidence_lm_embeddings=confidence_lm_embeddings,
            generator=generator,
        )

    def forward(
        self,
        prepared: PreparedInput[DiffDockInput],
        *,
        num_samples: int | None = None,
        num_sampling_steps: int | None = None,
        num_actual_steps: int | None = None,
        batch_size: int | None = None,
        deterministic: bool | None = None,
        ode: bool | None = None,
        final_step_noise: bool | None = None,
        time_schedule: str | None = None,
        compute_confidence: bool = True,
        schedule_alpha: float | None = None,
        schedule_beta: float | None = None,
        initial_noise_std_proportion: float | None = None,
        translation_temperature: float | None = None,
        rotation_temperature: float | None = None,
        torsion_temperature: float | None = None,
        translation_damping: float | None = None,
        rotation_damping: float | None = None,
        torsion_damping: float | None = None,
        translation_data_scale: float | None = None,
        rotation_data_scale: float | None = None,
        torsion_data_scale: float | None = None,
        generator: torch.Generator | None = None,
        seed: int | None = None,
    ) -> DiffDockSamplingOutput:
        r"""
        Run reverse-diffusion docking for the prepared complex.

        Args:
            prepared: Prepared complex input.
            num_samples: Number of docking poses. ``None`` uses the inference configuration.
            num_sampling_steps: Diffusion inference-schedule entries. ``None`` uses the configured value.
            num_actual_steps: Number of reverse-diffusion transitions actually executed.
            batch_size: Number of poses evaluated per denoiser mini-batch.
            deterministic: Disable stochastic noise during reverse diffusion.
            ode: Integrate the probability-flow ODE instead of SDE sampling.
            final_step_noise: Whether the final reverse-diffusion transition injects noise.
            time_schedule: Noise-schedule name (``"expbeta"`` or ``"linear"``).
            compute_confidence: Evaluate the confidence module on each sampled pose.
            schedule_alpha: Optional inference-schedule alpha override.
            schedule_beta: Optional inference-schedule beta override.
            initial_noise_std_proportion: Optional initial ligand translation noise scale.
            translation_temperature: Optional translation temperature override.
            rotation_temperature: Optional rotation temperature override.
            torsion_temperature: Optional torsion temperature override.
            translation_damping: Optional translation damping override.
            rotation_damping: Optional rotation damping override.
            torsion_damping: Optional torsion damping override.
            translation_data_scale: Optional translation data-scale override.
            rotation_data_scale: Optional rotation data-scale override.
            torsion_data_scale: Optional torsion data-scale override.
            generator: Optional random generator controlling sampling. Mutually exclusive with ``seed``.
            seed: Optional integer sampling seed. Mutually exclusive with ``generator``.

        Returns:
            Sampled ligand positions and optional confidence scores.
        """
        torch_generator = resolve_generator(
            device=self.processor.device,
            seed=seed,
            generator=generator,
        )
        return self.model.sample(
            prepared.features,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            num_actual_steps=num_actual_steps,
            batch_size=batch_size,
            deterministic=deterministic,
            ode=ode,
            final_step_noise=final_step_noise,
            time_schedule=time_schedule,
            compute_confidence=compute_confidence,
            generator=torch_generator,
            schedule_alpha=schedule_alpha,
            schedule_beta=schedule_beta,
            initial_noise_std_proportion=initial_noise_std_proportion,
            translation_temperature=translation_temperature,
            rotation_temperature=rotation_temperature,
            torsion_temperature=torsion_temperature,
            translation_damping=translation_damping,
            rotation_damping=rotation_damping,
            torsion_damping=torsion_damping,
            translation_data_scale=translation_data_scale,
            rotation_data_scale=rotation_data_scale,
            torsion_data_scale=torsion_data_scale,
        )

    def postprocess(self, prepared: PreparedInput[DiffDockInput], output: DiffDockSamplingOutput) -> FoldResult:
        r"""
        Decode the sampled ligand poses and confidence scores into predictions.

        Args:
            prepared: Prepared complex input whose centered frame produced the samples.
            output: Sampled ligand positions and optional confidence logits and affinity scores.

        Returns:
            Docking predictions in sampling order decoded onto the input structure.

        Notes:
            The model returns ligand coordinates in the centered complex frame with a leading batch axis
            (``B = 1`` for one prepared target) and a sample axis; postprocessing restores the source receptor
            frame using the preparation's ``reference_center`` before decoding only ligand slots onto the
            target structure, preserving receptor coordinates and unavailable semantics unchanged.
            Confidence is emitted as a higher-is-better scalar score using column zero of the
            confidence head. When optional ``affinity_scores`` are present, each prediction carries an
            affinity score (higher is better); with parallel affinity samples one aggregate affinity score
            is shared by all poses in its exact ``P``-pose group, and trailing poses beyond complete groups
            have no group affinity.
        """
        positions = output.ligand_positions.detach().cpu().double().numpy()
        if positions.ndim == 4:
            if positions.shape[0] != 1:
                fail(
                    "value_invalid",
                    RequestRef("output.ligand_positions", str(tuple(positions.shape))),
                    expected="single-target batch dimension",
                )
            positions = positions[0]
        center_raw = prepared.features.reference_center
        if center_raw is not None:
            center = (
                center_raw.detach().cpu().double().numpy()
                if isinstance(center_raw, Tensor)
                else np.asarray(center_raw, dtype=np.float64)
            )
            positions = positions + np.asarray(center, dtype=np.float64).reshape(1, 1, 3)

        confidence = output.confidence_scores
        confidence_array = None
        if confidence is not None:
            values = confidence.detach().cpu().double().numpy()
            if values.ndim == 3:
                if values.shape[0] != 1:
                    fail(
                        "value_invalid",
                        RequestRef("output.confidence_scores", str(tuple(values.shape))),
                        expected="single-target batch dimension",
                    )
                values = values[0]
            confidence_array = values[:, 0] if values.ndim == 2 else values.reshape(-1)

        affinity = output.affinity_scores
        affinity_array = None
        if affinity is not None:
            values = affinity.detach().cpu().double().numpy()
            if values.ndim == 3:
                if values.shape[0] != 1:
                    fail(
                        "value_invalid",
                        RequestRef("output.affinity_scores", str(tuple(values.shape))),
                        expected="single-target batch dimension",
                    )
                values = values[0]
            if values.ndim == 2:
                if values.shape[0] != 1:
                    fail(
                        "value_invalid",
                        RequestRef("output.affinity_scores", str(tuple(values.shape))),
                        expected="single-target batch dimension",
                    )
                values = values[0]
            affinity_array = values.reshape(-1)

        features = prepared.features
        slot_atom = prepared.context.slots.atom
        bound = slot_atom >= 0
        slot_count = len(slot_atom)
        atom_to_slot = np.full(len(prepared.context.structure.system.atom_symbol), -1, dtype=np.int64)
        atom_to_slot[slot_atom[bound]] = np.flatnonzero(bound)
        ligand_atoms = (
            features.ligand_atom_index.detach().cpu().numpy()
            if isinstance(features.ligand_atom_index, Tensor)
            else np.asarray(features.ligand_atom_index)
        )
        ligand_slots = atom_to_slot[np.asarray(ligand_atoms, dtype=np.int64).reshape(-1)]
        if np.any(ligand_slots < 0):
            fail("value_invalid", RequestRef("prepared.features.ligand_atom_index", "unbound ligand atom"))
        valid_slots = np.zeros(slot_count, dtype=bool)
        valid_slots[ligand_slots] = True
        base_coords = np.zeros((slot_count, 3), dtype=np.float64)

        predictions = []
        for index, sample_positions in enumerate(positions):
            pose_coords = base_coords.copy()
            pose_coords[ligand_slots] = np.asarray(sample_positions, dtype=np.float64)
            structure, _ = decode_coordinates(prepared, pose_coords, valid=valid_slots)
            sample_scores: dict[str, Score] = {}
            if confidence_array is not None and index < len(confidence_array):
                sample_scores["confidence"] = Score(
                    float(confidence_array[index]),
                    preferred="higher",
                )
            if affinity_array is not None:
                parallel = int(getattr(self.model.config.confidence, "parallel_affinity_samples", 1))
                affinity_index = index // parallel if parallel > 1 else index
                if affinity_index < len(affinity_array):
                    sample_scores["affinity"] = Score(
                        float(affinity_array[affinity_index]),
                        preferred="higher",
                    )
            predictions.append(FoldPrediction(structure, sample_scores, {}, {}))
        return FoldResult(predictions=tuple(predictions))

    def fold(
        self,
        structure: StructureInput,
        *,
        library: ComponentLibrary | None = None,
        components: Mapping[str, ChemicalComponent] | None = None,
        num_samples: int | None = None,
        num_sampling_steps: int | None = None,
        num_actual_steps: int | None = None,
        batch_size: int | None = None,
        deterministic: bool | None = None,
        ode: bool | None = None,
        final_step_noise: bool | None = None,
        time_schedule: str | None = None,
        compute_confidence: bool = True,
        schedule_alpha: float | None = None,
        schedule_beta: float | None = None,
        initial_noise_std_proportion: float | None = None,
        translation_temperature: float | None = None,
        rotation_temperature: float | None = None,
        torsion_temperature: float | None = None,
        translation_damping: float | None = None,
        rotation_damping: float | None = None,
        torsion_damping: float | None = None,
        translation_data_scale: float | None = None,
        rotation_data_scale: float | None = None,
        torsion_data_scale: float | None = None,
        lm_embeddings: Tensor | NDArray[np.floating] | None = None,
        confidence_lm_embeddings: Tensor | NDArray[np.floating] | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> FoldResult:
        r"""
        Dock one ligand into the target protein with DiffDock-L.

        Args:
            structure: Structure, typed polymer input, ``Recipe``, or inline recipe
                (see ``resolve_structure_input``) containing protein and ligand components.
            library: Component library for building a target. Defaults to the configured CCD.
            components: Additional component definitions for building a target.
            num_samples: Number of docking poses. ``None`` uses the inference configuration.
            num_sampling_steps: Diffusion inference steps. ``None`` uses the configured value.
            num_actual_steps: Number of reverse-diffusion transitions actually executed. ``None`` uses
                the configured release schedule.
            batch_size: Number of poses evaluated per denoiser mini-batch.
            deterministic: Disable stochastic noise during reverse diffusion.
            ode: Integrate the probability-flow ODE instead of SDE sampling.
            final_step_noise: Whether the final reverse-diffusion transition injects noise.
            time_schedule: Noise-schedule name (``"expbeta"`` or ``"linear"``).
            compute_confidence: Evaluate the confidence module on each sampled pose.
            schedule_alpha: Optional inference-schedule alpha override.
            schedule_beta: Optional inference-schedule beta override.
            initial_noise_std_proportion: Optional initial ligand translation noise scale.
            translation_temperature: Optional translation temperature override.
            rotation_temperature: Optional rotation temperature override.
            torsion_temperature: Optional torsion temperature override.
            translation_damping: Optional translation damping override.
            rotation_damping: Optional rotation damping override.
            torsion_damping: Optional torsion damping override.
            translation_data_scale: Optional translation data-scale override.
            rotation_data_scale: Optional rotation data-scale override.
            torsion_data_scale: Optional torsion data-scale override.
            lm_embeddings: Optional residue-axis precomputed embeddings ``(num_residues, residue_feature_size)``
                for the score graph.
            confidence_lm_embeddings: Optional residue-axis precomputed embeddings for the confidence
                module.
            seed: Optional seed for preparation and docking. Mutually exclusive with ``generator``.
            generator: Optional generator for preparation and docking. Mutually exclusive with ``seed``.

        Returns:
            Docking predictions in sampling order, decoded onto the input structure in its
                original coordinate frame. Each prediction carries a ``confidence`` score whose
                higher value selects better poses through ``FoldResult.best_by``.
        """
        sampling, preparation = resolve_generators(
            device=self.processor.device,
            seed=seed,
            generator=generator,
        )
        prepared = self.prepare(
            structure,
            library=library,
            components=components,
            lm_embeddings=lm_embeddings,
            confidence_lm_embeddings=confidence_lm_embeddings,
            generator=preparation,
        )
        output = self.forward(
            prepared,
            num_samples=num_samples,
            num_sampling_steps=num_sampling_steps,
            num_actual_steps=num_actual_steps,
            batch_size=batch_size,
            deterministic=deterministic,
            ode=ode,
            final_step_noise=final_step_noise,
            time_schedule=time_schedule,
            compute_confidence=compute_confidence,
            schedule_alpha=schedule_alpha,
            schedule_beta=schedule_beta,
            initial_noise_std_proportion=initial_noise_std_proportion,
            translation_temperature=translation_temperature,
            rotation_temperature=rotation_temperature,
            torsion_temperature=torsion_temperature,
            translation_damping=translation_damping,
            rotation_damping=rotation_damping,
            torsion_damping=torsion_damping,
            translation_data_scale=translation_data_scale,
            rotation_data_scale=rotation_data_scale,
            torsion_data_scale=torsion_data_scale,
            generator=sampling,
        )
        return self.postprocess(prepared, output)
