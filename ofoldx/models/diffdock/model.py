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

r"""PyTorch DiffDock-L model."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, field, fields
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from multimolecule.graph import radius, radius_graph, scatter_mean
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn

from ...chemistry.topology import torsion_masks
from ...data.graph import HeteroData, batch_graphs
from ...errors import RequestRef, fail
from ...functions.diffusion import draw_normal, reverse_ve_step
from ...functions.equivariant import spherical_harmonics as _degree_spherical_harmonics
from ...functions.geometry import (
    axis_angle_to_matrix,
    modify_conformer_batch,
    modify_conformer_torsion_angles,
    uniform_random_rotation,
)
from ...modules.diffusion import get_timestep_embedding
from ...modules.diffusion.schedule import inference_time_schedule, noise_level_from_time
from ...modules.embedding import GaussianSmearing
from ...modules.embedding.esm import build_esm2_encoder, esm_token_embedding
from ...modules.equivariant import (
    ChunkedTensorProductConvLayer,
    FullTensorProduct,
    Irreps,
    Linear,
    TensorProductConvLayer,
    irrep_sequence,
)
from ..base import Model
from ..processing import gather_model_coordinates
from ..tensors import OptionalTensor, TensorCollection
from .config import (
    DiffDockConfidenceConfig,
    DiffDockConfig,
    DiffDockScoreConfig,
)
from .score_norm import (
    SO3_SCORE_NORM_BINS,
    TORUS_SCORE_NORM_BINS,
    build_so3_score_norms,
    build_torus_score_norms,
    lookup_so3_score_norm,
    lookup_torus_score_norm,
    so3_sample_vec,
    so3_score_vec,
    torus_score,
)


class DiffDockModel(Model):
    r"""
    Dock small-molecule ligands into a protein receptor with DiffDock-L.

    Training ``forward`` accepts [`DiffDockInput`][] and [`DiffDockStructureTarget`][].
    It returns [`DiffDockTrainingOutput`][].
    Sampling returns [`DiffDockSamplingOutput`][].
    [`DiffDockPipeline`][ofoldx.models.diffdock.DiffDockPipeline] prepares inputs and
    decodes sampling tensors into public results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Receptor residue identity features and token-indexed embeddings use the 72 canonical classes
        of ``ofoldx.data.tokenization.TOKENS``; ligand and atom geometry features use fixed
        released-order categorical vocabularies exposed through category widths in
        [`DiffDockAtomFeaturesConfig`][ofoldx.models.diffdock.DiffDockAtomFeaturesConfig]. Sampled
        ligand coordinates remain in the centered complex frame until decoding restores the source
        structure frame.

        Prepared inputs use batch-first tensors with a leading batch axis ``B`` (``B = 1`` for the
        dense single-complex preparation). Batch preparations with
        :func:`ofoldx.models.training.collate` turn variable-extent fields into
        ``danling.tensors.NestedTensor`` values on their declared ragged axes. Score, confidence,
        training, and sampling outputs are ``TensorCollection`` objects with a uniform leading
        batch axis ``B`` and a sample axis ``S`` after it for sampling outputs. Outputs stay on the
        active device and model dtype until a caller or the pipeline postprocess converts them.

    Examples:
        >>> import torch
        >>> from ofoldx.models.diffdock import DiffDockConfig, DiffDockModel
        >>> with torch.device("meta"):
        ...     model = DiffDockModel(DiffDockConfig())
        >>> model.training
        True
    """

    config_class = DiffDockConfig
    config: DiffDockConfig

    def __init__(self, config: DiffDockConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        self.score_module = DiffDockScoreModule(
            config.score,
            t_to_sigma=self.t_to_sigma,
            timestep_emb_func=get_timestep_embedding(
                embedding_type=config.score.noise_embedding_type,
                embedding_size=config.score.noise_embedding_size,
                embedding_scale=config.score.noise_embedding_scale,
            ),
        )
        self.confidence_module = DiffDockConfidenceModule(
            config.confidence,
            timestep_emb_func=get_timestep_embedding(
                embedding_type=config.confidence.noise_embedding_type,
                embedding_size=config.confidence.noise_embedding_size,
                embedding_scale=config.confidence.noise_embedding_scale,
            ),
        )
        self.esm_encoder = None if config.esm is None else build_esm2_encoder(config.esm)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize categorical atom embeddings and deterministic score-norm lookup buffers."""
        for module in self.modules():
            if isinstance(module, (DiffDockAtomEncoder, DiffDockConfidenceAtomEncoder)):
                for raw_embedding in module.categorical_embeddings:
                    embedding = cast(nn.Embedding, raw_embedding)
                    nn.init.xavier_uniform_(embedding.weight.data)
        if (
            not any(parameter.is_meta for parameter in self.score_module.parameters())
            and not self.score_module.so3_score_norms.is_meta
        ):
            self.score_module.so3_score_norms.copy_(
                build_so3_score_norms().to(
                    device=self.score_module.so3_score_norms.device,
                    dtype=self.score_module.so3_score_norms.dtype,
                )
            )
            self.score_module.torus_score_norms.copy_(
                build_torus_score_norms().to(
                    device=self.score_module.torus_score_norms.device,
                    dtype=self.score_module.torus_score_norms.dtype,
                )
            )

    def load_repository_state_dict(
        self,
        state_dict: Mapping[str, Tensor],
        *,
        token: str | None = None,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        r"""Restore repository state and rebuild deterministic non-persistent buffers."""
        super().load_repository_state_dict(
            state_dict, token=token, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self.rebuild_deterministic_buffers()

    def rebuild_deterministic_buffers(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        r"""Rebuild configuration-derived buffers on the target device and dtype."""
        parameters = list(self.parameters())
        target_device = torch.device("cpu") if device is None else torch.device(device)
        if device is None and parameters:
            target_device = parameters[0].device
        target_dtype = torch.get_default_dtype() if dtype is None else dtype
        if dtype is None and parameters:
            target_dtype = parameters[0].dtype
        for raw_module in self.modules():
            module = cast(Any, raw_module)
            smearing_parameters = getattr(module, "_diffdock_smearing", None)
            if smearing_parameters is not None:
                start, stop, count = smearing_parameters
                offset = torch.linspace(start, stop, count, device=target_device, dtype=target_dtype)
                module.register_buffer("offset", offset, persistent=False)
            if hasattr(module, "output_mask") and hasattr(module, "instructions") and hasattr(module, "irreps_out"):
                parts: list[Tensor] = []
                for out_index, (mul, irrep) in enumerate(module.irreps_out):
                    active = any(
                        getattr(instruction, "i_out", None) == out_index
                        and float(getattr(instruction, "path_weight", 1.0)) != 0.0
                        and 0 not in tuple(getattr(instruction, "path_shape", ()))
                        for instruction in module.instructions
                    )
                    channel_width = int(mul) * int(irrep.dim)
                    parts.append(
                        torch.ones(channel_width, device=target_device, dtype=target_dtype)
                        if active
                        else torch.zeros(channel_width, device=target_device, dtype=target_dtype)
                    )
                mask = torch.cat(parts) if parts else torch.ones(0, device=target_device, dtype=target_dtype)
                module.register_buffer("output_mask", mask, persistent=False)
            for name, buffer in list(module.named_buffers(recurse=False)):
                if not buffer.is_meta:
                    continue
                if name == "offset" and smearing_parameters is not None:
                    continue
                if name == "output_mask" and hasattr(module, "instructions"):
                    continue
                persistent = name not in getattr(module, "_non_persistent_buffers_set", set())
                module.register_buffer(
                    name,
                    torch.zeros(buffer.shape, device=target_device, dtype=target_dtype),
                    persistent=persistent,
                )

    def t_to_sigma(self, t_tr: Any, t_rot: Any, t_tor: Any) -> tuple[Any, Any, Any]:
        r"""Translate translation, rotation and torsion diffusion times to noise levels."""
        return _diffdock_t_to_sigma(t_tr, t_rot, t_tor, self.config.score)

    def forward(
        self,
        input: DiffDockInput,
        target: DiffDockStructureTarget,
        *,
        generator: torch.Generator | None = None,
    ) -> DiffDockTrainingOutput:
        r"""
        Corrupt target ligand poses and return denoising score-matching predictions.

        Args:
            input: Prepared batch-first model input.
            target: Canonical structure target on the full atom axis.
            generator: Optional random generator for diffusion time, rigid/torsion noise,
                and target-score computation.

        Returns:
            Predicted translation, rotation, and torsion scores together with their
            denoising-score targets and per-sample noise scales.
        """
        if not isinstance(target, DiffDockStructureTarget):
            fail(
                "value_invalid",
                RequestRef("target", type(target).__name__),
                expected="DiffDockStructureTarget",
            )
        graph = _packed_graph(self._embed(input))
        batch_size = int(graph.num_graphs)
        device = graph["ligand"].pos.device
        dtype = graph["ligand"].pos.dtype
        initial_ligand_batch = graph["ligand"].batch.to(dtype=torch.long)
        initial_ligand_counts = torch.bincount(initial_ligand_batch, minlength=batch_size)
        gathered, gathered_mask = gather_model_coordinates(
            target.coordinates,
            target.coordinate_mask,
            input.ligand_atom_index,
            input.ligand_atom_mask,
            feature="DiffDock training target",
        )
        if isinstance(gathered, NestedTensor):
            target_ligand_positions_all = gathered.values()
            resolved_atom_flat = gathered_mask.values().bool()
        else:
            target_ligand_positions_all = gathered.reshape(-1, 3)
            resolved_atom_flat = gathered_mask.reshape(-1).bool()
        if target_ligand_positions_all.shape[0] != graph["ligand"].pos.shape[0]:
            fail(
                "value_invalid",
                RequestRef("target.coordinates", str(tuple(target_ligand_positions_all.shape))),
                expected=graph["ligand"].pos.shape[0],
            )
        resolved_reference = input.ligand_atom_mask if isinstance(input.ligand_atom_mask, NestedTensor) else None
        resolved_atom_mask = _pack_ragged_vector(
            resolved_atom_flat.to(device=device),
            [int(value) for value in initial_ligand_counts.tolist()],
            resolved_reference,
        )
        resolved_per_target = torch.bincount(
            initial_ligand_batch[resolved_atom_flat.to(device=device)],
            minlength=batch_size,
        )
        if bool((resolved_per_target == 0).any()):
            fail(
                "value_invalid",
                RequestRef("target.coordinates", "unresolved ligand"),
                reason="every target must have at least one resolved ligand atom",
            )
        if not bool(resolved_atom_flat.all()):
            graph = _filter_training_ligand_graph(graph, resolved_atom_flat.to(device=device))
            target_ligand_positions = target_ligand_positions_all[resolved_atom_flat.to(device=device)]
        else:
            target_ligand_positions = target_ligand_positions_all
        ligand_batch = graph["ligand"].batch.to(dtype=torch.long)
        ligand_counts_tensor = torch.bincount(ligand_batch, minlength=batch_size)
        ligand_counts = [int(value) for value in ligand_counts_tensor.tolist()]
        ligand_offsets = torch.cumsum(ligand_counts_tensor, dim=0) - ligand_counts_tensor
        graph["ligand"].pos = (
            target_ligand_positions.to(device=device, dtype=dtype) - graph.original_center[ligand_batch]
        ).clone()

        times = torch.rand(batch_size, device=device, dtype=dtype, generator=generator)
        translation_sigma, rotation_sigma, torsion_noise_level = self.t_to_sigma(times, times, times)
        translation_sigma = torch.as_tensor(translation_sigma, device=device, dtype=dtype).reshape(batch_size)
        rotation_sigma = torch.as_tensor(rotation_sigma, device=device, dtype=dtype).reshape(batch_size)
        torsion_noise_level = torch.as_tensor(torsion_noise_level, device=device, dtype=dtype).reshape(batch_size)
        translation_update = draw_normal(
            (batch_size, 3), device=device, dtype=dtype, generator=generator
        ) * translation_sigma.unsqueeze(1)
        rotation_updates_64 = torch.stack(
            [
                so3_sample_vec(
                    float(rotation_sigma[index].detach()),
                    device=device,
                    dtype=torch.float64,
                    generator=generator,
                )
                for index in range(batch_size)
            ]
        )
        rotation_update = rotation_updates_64.to(device=device, dtype=dtype)
        target_rotation = torch.stack(
            [
                so3_score_vec(float(rotation_sigma[index].detach()), rotation_updates_64[index])
                for index in range(batch_size)
            ]
        ).to(device=device, dtype=dtype)
        single_atom = torch.tensor([count == 1 for count in ligand_counts], device=device, dtype=torch.bool)
        target_rotation = torch.where(single_atom.unsqueeze(1), torch.zeros_like(target_rotation), target_rotation)

        edge_index = graph["ligand", "lig_bond", "ligand"].edge_index.to(dtype=torch.long)
        edge_mask = graph["ligand"].edge_mask.bool()
        rotatable_bonds = edge_index[:, edge_mask] if edge_index.shape[1] else edge_index.new_empty((2, 0))
        total_torsions = int(rotatable_bonds.shape[1])
        rotatable_bond_batch = (
            ligand_batch[rotatable_bonds[0]] if total_torsions else torch.empty(0, dtype=torch.long, device=device)
        )
        bond_torsion_sigma = (
            torsion_noise_level[rotatable_bond_batch] if total_torsions else torch.empty(0, device=device, dtype=dtype)
        )
        torsion_edges: list[tuple[int, int, Tensor]] = []
        for target_index in range(batch_size):
            raw_mask = graph["ligand"].mask_rotate[target_index]
            mask_rotate = torch.as_tensor(raw_mask, dtype=torch.bool, device=device)
            if mask_rotate.ndim == 1:
                mask_rotate = mask_rotate.unsqueeze(0)
            elif mask_rotate.ndim == 3:
                mask_rotate = mask_rotate[0]
            selected = torch.nonzero(rotatable_bond_batch == target_index, as_tuple=False).reshape(-1)
            offset = int(ligand_offsets[target_index].item())
            for local_index, global_index in enumerate(selected.tolist()):
                if local_index < mask_rotate.shape[0]:
                    row = mask_rotate[local_index]
                else:
                    row = torch.ones(ligand_counts[target_index], dtype=torch.bool, device=device)
                selection = torch.nonzero(row, as_tuple=False).reshape(-1) + offset
                torsion_edges.append(
                    (
                        int(rotatable_bonds[0, global_index].item()),
                        int(rotatable_bonds[1, global_index].item()),
                        selection,
                    )
                )
        torsion_updates = (
            draw_normal((total_torsions,), device=device, dtype=dtype, generator=generator) * bond_torsion_sigma
            if total_torsions
            else torch.empty(0, device=device, dtype=dtype)
        )
        predict_torsions = bool(self.score_module.predict_torsions) and total_torsions > 0
        if predict_torsions:
            target_torsion = (
                torus_score(torsion_updates.detach(), bond_torsion_sigma.detach())
                .to(device=device, dtype=dtype)
                .reshape(-1)
            )
        else:
            target_torsion = torch.empty(0, device=device, dtype=dtype)
        graph["ligand"].pos = _modify_packed_ligand_positions(
            graph,
            translation_update,
            rotation_update,
            torsion_updates if predict_torsions else None,
            torsion_edges,
            no_torsion=not predict_torsions,
        )
        graph.complex_t = {"tr": times, "rot": times, "tor": times}
        for name in ("receptor", "ligand"):
            batch_ids = graph[name].batch.to(dtype=torch.long)
            graph[name].node_t = {
                "tr": times[batch_ids],
                "rot": times[batch_ids],
                "tor": times[batch_ids],
            }
        with torch.autocast(device_type=device.type, enabled=False):
            translation, rotation, torsion, sidechain = self.score_module(graph)
        torsion_counts = (
            [int(value) for value in torch.bincount(rotatable_bond_batch, minlength=batch_size).tolist()]
            if predict_torsions
            else [0] * batch_size
        )
        reference = input.ligand_positions if isinstance(input.ligand_positions, NestedTensor) else None
        torsion_scores = _pack_ragged_vector(torsion, torsion_counts, reference)
        target_torsion_scores = _pack_ragged_vector(target_torsion, torsion_counts, reference)
        torsion_sigma = _pack_ragged_vector(
            bond_torsion_sigma if predict_torsions else bond_torsion_sigma.new_empty(0),
            torsion_counts,
            reference,
        )
        target_translation = -translation_update / (translation_sigma.unsqueeze(1) ** 2)
        values: dict[str, Any] = {
            "translation_scores": translation,
            "rotation_scores": rotation,
            "torsion_scores": torsion_scores,
            "target_translation_scores": target_translation,
            "target_rotation_scores": target_rotation,
            "target_torsion_scores": target_torsion_scores,
            "translation_sigma": translation_sigma,
            "rotation_sigma": rotation_sigma,
            "torsion_sigma": torsion_sigma,
            "resolved_atom_mask": resolved_atom_mask,
        }
        if sidechain is not None:
            values["sidechain_scores"] = sidechain
        return DiffDockTrainingOutput(**values, batch_size=[batch_size])  # type: ignore[arg-type]

    def score(self, data: DiffDockInput) -> DiffDockOutput:
        r"""Return score predictions for one prepared complex or a nested batch."""
        return self._score_output(data)

    def confidence(self, data: DiffDockInput) -> DiffDockConfidenceOutput:
        r"""Return confidence and optional affinity predictions for one prepared complex or nested batch."""
        graph = _packed_graph(self._embed(data), confidence=True)
        with torch.autocast(device_type=graph["ligand"].pos.device.type, enabled=False):
            output = self.confidence_module(graph)
        affinity: Tensor | None = None
        if isinstance(output, tuple):
            confidence_scores, affinity = output
        else:
            confidence_scores = output
        values: dict[str, Any] = {"confidence_scores": confidence_scores}
        if affinity is not None:
            values["affinity_scores"] = affinity
        return DiffDockConfidenceOutput(**values, batch_size=[int(graph.num_graphs)])  # type: ignore[arg-type]

    @torch.no_grad()
    def sample(
        self,
        data: DiffDockInput,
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
    ) -> DiffDockSamplingOutput:
        r"""
        Run multi-sample reverse diffusion for one prepared complex.

        Args:
            data: Prepared DiffDock input.
            num_samples: Number of ligand poses to sample.
            num_sampling_steps: Number of inference-schedule entries.
            num_actual_steps: Number of reverse-diffusion transitions actually executed.
            batch_size: Number of poses evaluated per denoiser mini-batch.
            deterministic: Disable stochastic noise during reverse diffusion.
            ode: Integrate the probability-flow ODE instead of SDE sampling.
            final_step_noise: Whether the final reverse-diffusion transition injects noise.
            time_schedule: Inference time-schedule name.
            compute_confidence: Evaluate the confidence module on each sampled pose.
            schedule_alpha: Inference-schedule alpha override.
            schedule_beta: Inference-schedule beta override.
            initial_noise_std_proportion: Initial ligand translation noise scale.
            translation_temperature: Translation temperature scale override.
            rotation_temperature: Rotation temperature scale override.
            torsion_temperature: Torsion temperature scale override.
            translation_damping: Translation damping scale override.
            rotation_damping: Rotation damping scale override.
            torsion_damping: Torsion damping scale override.
            translation_data_scale: Translation data-scale override.
            rotation_data_scale: Rotation data-scale override.
            torsion_data_scale: Torsion data-scale override.
            generator: Optional random generator controlling sampling randomness.

        Returns:
            Sampled ligand coordinates in the centered complex frame and optional confidence scores.
            Dense inputs produce ``ligand_positions`` with shape ``(1, S, L, 3)`` and optional
            ``confidence_scores`` with shape ``(1, S, C)``. Ragged batches produce a batch-leading
            ``NestedTensor`` of per-target ``(S, L_i, 3)`` positions and dense ``(B, S, C)`` confidence.
            When affinity prediction is enabled, optional ``affinity_scores`` has shape ``(B, G)``:
            one aggregate score per exact parallel group of ``P`` sampled poses (``P = 1`` gives one
            score per pose with ``G = S``). Parallel affinity groups pack complete ligand copies with
            sampled pose coordinates; when ``S`` is not divisible by ``P``, only complete groups
            contribute affinity and trailing poses receive confidence only.

        Notes:
            Coordinates remain in the centered complex frame used by DiffDock; callers add
            ``reference_center`` when realizing coordinates in the source structure frame. Model outputs
            preserve the active device and dtype; postprocessing converts them to NumPy ``float64``.
        """
        inference = self.config.inference
        samples = int(inference.num_samples if num_samples is None else num_samples)
        if samples < 1:
            fail("value_invalid", RequestRef("num_samples", str(samples)), minimum=1)
        steps = int(inference.num_sampling_steps if num_sampling_steps is None else num_sampling_steps)
        if num_actual_steps is not None:
            run_steps = int(num_actual_steps)
        elif steps == int(inference.num_sampling_steps):
            run_steps = int(inference.num_actual_steps)
        else:
            run_steps = steps
        if run_steps < 1 or run_steps > steps:
            fail(
                "value_invalid",
                RequestRef("num_actual_steps", str(run_steps)),
                minimum=1,
                maximum=steps,
            )
        chunk = int(inference.batch_size if batch_size is None else batch_size)
        schedule_name = str(inference.time_schedule if time_schedule is None else time_schedule)
        alpha = float(inference.schedule_alpha if schedule_alpha is None else schedule_alpha)
        beta = float(inference.schedule_beta if schedule_beta is None else schedule_beta)
        schedule = inference_time_schedule(
            schedule_name,
            steps,
            schedule_alpha=alpha,
            schedule_beta=beta,
        )
        actual_deterministic = bool(inference.deterministic if deterministic is None else deterministic)
        actual_ode = bool(inference.ode if ode is None else ode)
        final_noise = bool(inference.final_step_noise if final_step_noise is None else final_step_noise)
        noise_proportion = float(
            inference.initial_noise_std_proportion
            if initial_noise_std_proportion is None
            else initial_noise_std_proportion
        )
        translation_temperature_value = float(
            inference.translation_temperature if translation_temperature is None else translation_temperature
        )
        rotation_temperature_value = float(
            inference.rotation_temperature if rotation_temperature is None else rotation_temperature
        )
        torsion_temperature_value = float(
            inference.torsion_temperature if torsion_temperature is None else torsion_temperature
        )
        translation_damping_value = float(
            inference.translation_damping if translation_damping is None else translation_damping
        )
        rotation_damping_value = float(inference.rotation_damping if rotation_damping is None else rotation_damping)
        torsion_damping_value = float(inference.torsion_damping if torsion_damping is None else torsion_damping)
        translation_data_scale_value = float(
            inference.translation_data_scale if translation_data_scale is None else translation_data_scale
        )
        rotation_data_scale_value = float(
            inference.rotation_data_scale if rotation_data_scale is None else rotation_data_scale
        )
        torsion_data_scale_value = float(
            inference.torsion_data_scale if torsion_data_scale is None else torsion_data_scale
        )

        data = self._embed(data)
        nested = isinstance(data.ligand_positions, NestedTensor)
        base_graph = _packed_graph(data)
        base_graphs = _unbatch_graph(base_graph)
        confidence_base_graph = _packed_graph(data, confidence=True) if compute_confidence else None
        parallel_affinity = compute_confidence and int(self.config.confidence.parallel_affinity_samples) > 1
        base_confidence_graphs = _unbatch_graph(confidence_base_graph) if confidence_base_graph is not None else None
        device = base_graph["ligand"].pos.device
        data_list = [copy.deepcopy(graph) for graph in base_graphs for _ in range(samples)]
        _randomize_position(
            data_list,
            self.score_module.predict_torsions,
            actual_deterministic,
            float(self.config.score.translation_sigma_max),
            initial_noise_std_proportion=noise_proportion,
            generator=generator,
        )
        confidence_list = (
            [copy.deepcopy(graph) for graph in base_confidence_graphs for _ in range(samples)]
            if base_confidence_graphs is not None and not parallel_affinity
            else None
        )
        sampled, confidence_tensor, affinity_tensor = _sampling(
            data_list=data_list,
            model=self.score_module,
            num_actual_steps=run_steps,
            tr_schedule=schedule,
            rot_schedule=schedule,
            tor_schedule=schedule,
            device=device,
            t_to_sigma=self.t_to_sigma,
            model_args=self.config.score,
            deterministic=actual_deterministic,
            ode=actual_ode,
            confidence_module=(self.confidence_module if compute_confidence and not parallel_affinity else None),
            confidence_data_list=confidence_list,
            confidence_args=self.config.confidence,
            batch_size=chunk,
            final_step_noise=final_noise,
            translation_temperature=translation_temperature_value,
            rotation_temperature=rotation_temperature_value,
            torsion_temperature=torsion_temperature_value,
            translation_damping=translation_damping_value,
            rotation_damping=rotation_damping_value,
            torsion_damping=torsion_damping_value,
            translation_data_scale=translation_data_scale_value,
            rotation_data_scale=rotation_data_scale_value,
            torsion_data_scale=torsion_data_scale_value,
            uniform_topologies=len(base_graphs) == 1,
            generator=generator,
        )
        batch = len(base_graphs)
        if nested:
            reference = cast(NestedTensor, data.ligand_positions)
            lengths = reference.element_sizes(device=device)[:, 0].to(dtype=torch.long)
            total_tokens = int(lengths.sum().item())
            token_offsets = torch.cumsum(lengths, dim=0) - lengths
            token_batch = torch.repeat_interleave(
                torch.arange(batch, device=device, dtype=torch.long), lengths, output_size=total_tokens
            )
            token_local = torch.arange(total_tokens, device=device, dtype=torch.long) - token_offsets[token_batch]
            flat_sampled = torch.cat([item["ligand"].pos for item in sampled], dim=0)
            output_tokens = torch.repeat_interleave(
                torch.arange(total_tokens, device=device, dtype=torch.long), samples, output_size=total_tokens * samples
            )
            output_samples = torch.arange(samples, device=device, dtype=torch.long).repeat(total_tokens)
            output_batch = token_batch[output_tokens]
            source_index = (
                samples * token_offsets[output_batch]
                + output_samples * lengths[output_batch]
                + token_local[output_tokens]
            )
            packed_positions = flat_sampled.index_select(0, source_index).reshape(total_tokens, samples, 3)
            template = reference.unsqueeze(1).expand(batch, samples, *reference.shape[1:])
            positions: Tensor | NestedTensor = cast(Any, template).packed_with_static_tail(packed_positions)
        else:
            positions = torch.stack([item["ligand"].pos for item in sampled]).unflatten(0, (batch, samples))
        confidence_result: Tensor | None = None
        affinity_result: Tensor | None = None
        if parallel_affinity:
            confidence_result, affinity_result = _parallel_affinity_confidences(
                self.confidence_module,
                cast(HeteroData, confidence_base_graph),
                sampled,
                samples,
                batch,
                confidence_args=self.config.confidence,
            )
        elif confidence_tensor is not None:
            values = confidence_tensor.unsqueeze(-1) if confidence_tensor.ndim == 1 else confidence_tensor
            confidence_result = values.reshape(batch, samples, -1)
            if affinity_tensor is not None:
                affinity_result = affinity_tensor.reshape(batch, samples)
        output_values: dict[str, Any] = {"ligand_positions": positions}
        if confidence_result is not None:
            output_values["confidence_scores"] = confidence_result
        if affinity_result is not None:
            output_values["affinity_scores"] = affinity_result
        return DiffDockSamplingOutput(**output_values, batch_size=[batch])  # type: ignore[arg-type]

    def _embed(self, data: DiffDockInput) -> DiffDockInput:
        r"""Compute missing receptor embeddings once for the score and confidence graphs."""
        if self.esm_encoder is None or data.esm_tokens is None:
            return data
        if data.esm_mask is None or data.token_to_esm_residue is None or data.token_has_esm is None:
            fail("value_invalid", RequestRef("esm_tokens", "incomplete_esm_features"))
        embeddings = esm_token_embedding(
            self.esm_encoder, data.esm_tokens, data.esm_mask, data.token_to_esm_residue, data.token_has_esm
        )
        return cast(DiffDockInput, cast(TensorClass, data).replace(receptor_embeddings=embeddings))

    def _score_output(self, data: DiffDockInput) -> DiffDockOutput:
        r"""Return score predictions for one prepared complex or a nested batch."""
        graph = _packed_graph(self._embed(data))
        with torch.autocast(device_type=graph["ligand"].pos.device.type, enabled=False):
            translation, rotation, torsion, sidechain = self.score_module(graph)
        batch_size = int(graph.num_graphs)
        if not isinstance(data.ligand_positions, NestedTensor):
            torsion_scores: Tensor | NestedTensor = torsion.reshape(batch_size, -1)
        else:
            masks = data.ligand_torsion_masks
            if not self.score_module.predict_torsions:
                counts = torch.zeros(batch_size, dtype=torch.long, device="cpu")
            elif isinstance(masks, NestedTensor):
                counts = masks.element_sizes()[:, 0]
            else:
                counts = torch.full((batch_size,), masks.shape[1], dtype=torch.long, device="cpu")
            torsion_scores = data.ligand_positions.packed_with_lengths(torsion, counts)
        sidechain_scores: Tensor | NestedTensor | None = None
        if sidechain is not None:
            if isinstance(data.receptor_positions, NestedTensor):
                sidechain_scores = data.receptor_positions.packed_with_static_tail(sidechain)
            else:
                sidechain_scores = sidechain.reshape(batch_size, sidechain.shape[0] // batch_size, sidechain.shape[-1])
        output: dict[str, Any] = {
            "translation_scores": translation,
            "rotation_scores": rotation,
            "torsion_scores": torsion_scores,
        }
        if sidechain_scores is not None:
            output["sidechain_scores"] = sidechain_scores
        return DiffDockOutput(**output, batch_size=[batch_size])  # type: ignore[arg-type]


class DiffDockGraphModule(nn.Module):
    r"""Shared graph construction and equivariant readout helpers for DiffDock score modules."""

    timestep_emb_func: Callable[[Tensor], Any]
    in_lig_edge_features: int
    ligand_max_radius: float
    receptor_max_radius: float
    hidden_size: int
    scale_by_noise_level: bool
    smooth_edge_weights: bool
    separate_noise_schedules: bool
    asynchronous_noise_schedule: bool
    sh_irreps: Any
    ligand_distance_embedding: nn.Module
    center_distance_embedding: nn.Module
    torsion_edge_embedding: nn.Module
    torsion_tensor_product: nn.Module
    torsion_convolution: nn.Module
    torsion_output: nn.Module
    so3_score_norms: Tensor
    torus_score_norms: Tensor

    def get_edge_weight(self, edge_vec: Tensor, max_norm: Any) -> float | Tensor:
        r"""Return smoothed radial edge weights or constant unit weights."""
        if self.smooth_edge_weights:
            normalised_norm = torch.clip(edge_vec.norm(dim=-1) * np.pi / max_norm, max=np.pi)
            return 0.5 * (torch.cos(normalised_norm) + 1.0).unsqueeze(-1)
        return 1.0

    def build_ligand_conv_graph(self, data: Any) -> tuple[Tensor, Tensor, Tensor, Tensor, float | Tensor]:
        ligand = data["ligand"]
        ligand.node_sigma_emb = self._node_sigma("ligand", data)
        parallel = int(getattr(self, "parallel_affinity_samples", 1))
        if parallel > 1:
            counts = torch.bincount(ligand.batch.to(dtype=torch.long), minlength=int(data.num_graphs))
            if bool((counts % parallel != 0).any()):
                fail(
                    "value_invalid",
                    RequestRef("ligand.batch", str(counts.tolist())),
                    reason=f"ligand node counts must be divisible by parallel affinity samples ({parallel})",
                )
            starts = torch.cumsum(counts, dim=0) - counts
            local_index = torch.arange(len(ligand.batch), device=ligand.batch.device) - starts[ligand.batch]
            chunk = counts[ligand.batch] // parallel
            ligand.batch_parallel = ligand.batch.to(dtype=torch.long) * parallel + local_index // chunk
            radius_batch = ligand.batch_parallel
        else:
            ligand.batch_parallel = ligand.batch.to(dtype=torch.long)
            radius_batch = ligand.batch
        radius_edges = radius_graph(
            ligand.pos,
            self.ligand_max_radius,
            radius_batch,
        )
        bond_edge_attr = data["ligand", "lig_bond", "ligand"].edge_attr
        if bond_edge_attr.shape[1] != self.in_lig_edge_features:
            fail(
                "value_invalid",
                RequestRef("ligand.bond_features", str(tuple(bond_edge_attr.shape))),
                expected=int(self.in_lig_edge_features),
            )
        edge_index = torch.cat([data["ligand", "lig_bond", "ligand"].edge_index, radius_edges], 1).long()
        edge_attr = torch.cat(
            [
                bond_edge_attr,
                torch.zeros(
                    radius_edges.shape[-1],
                    self.in_lig_edge_features,
                    device=data["ligand"].x.device,
                    dtype=data["ligand"].x.dtype,
                ),
            ],
            0,
        )
        edge_sigma_emb = ligand.node_sigma_emb[edge_index[0].long()]
        edge_attr = torch.cat([edge_attr, edge_sigma_emb], 1)
        node_attr = torch.cat([ligand.x, ligand.node_sigma_emb], 1)

        src, dst = edge_index
        edge_vec = ligand.pos[dst.long()] - ligand.pos[src.long()]
        edge_length_emb = self.ligand_distance_embedding(edge_vec.norm(dim=-1))
        edge_attr = torch.cat([edge_attr, edge_length_emb], 1)
        edge_sh = _spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization="component")
        edge_weight = self.get_edge_weight(edge_vec, self.ligand_max_radius)
        return node_attr, edge_index, edge_attr, edge_sh, edge_weight

    def build_center_convolution_graph(self, data: Any) -> tuple[Tensor, Tensor, Tensor]:
        ligand = data["ligand"]
        edge_index = torch.cat(
            [
                ligand.batch.unsqueeze(0),
                torch.arange(len(ligand.batch), device=ligand.x.device).unsqueeze(0),
            ],
            dim=0,
        )
        center_pos = torch.zeros((data.num_graphs, 3), device=ligand.x.device, dtype=ligand.pos.dtype)
        center_pos.index_add_(0, index=ligand.batch, source=ligand.pos)
        center_pos = center_pos / torch.bincount(ligand.batch).unsqueeze(1)
        edge_vec = ligand.pos[edge_index[1]] - center_pos[edge_index[0]]
        edge_attr = self.center_distance_embedding(edge_vec.norm(dim=-1))
        edge_sigma_emb = ligand.node_sigma_emb[edge_index[1].long()]
        edge_attr = torch.cat([edge_attr, edge_sigma_emb], 1)
        edge_sh = _spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization="component")
        return edge_index, edge_attr, edge_sh

    def build_bond_convolution_graph(self, data: Any) -> tuple[Tensor, Tensor, Tensor, Tensor, float | Tensor]:
        ligand = data["ligand"]
        indices = torch.nonzero_static(ligand.edge_mask, size=_torsion_count(ligand)).flatten()
        bonds = data["ligand", "lig_bond", "ligand"].edge_index.index_select(1, indices).long()
        bond_pos = (ligand.pos[bonds[0]] + ligand.pos[bonds[1]]) / 2
        bond_batch = ligand.batch[bonds[0]]
        edge_index = radius(
            ligand.pos,
            bond_pos,
            self.ligand_max_radius,
            batch_x=ligand.batch,
            batch_y=bond_batch,
        )
        edge_vec = ligand.pos[edge_index[1]] - bond_pos[edge_index[0]]
        edge_attr = self.ligand_distance_embedding(edge_vec.norm(dim=-1))
        edge_attr = self.torsion_edge_embedding(edge_attr)
        edge_sh = _spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization="component")
        edge_weight = self.get_edge_weight(edge_vec, self.ligand_max_radius)
        return bonds, edge_index, edge_attr, edge_sh, edge_weight

    def _time_embedding(self, time: Tensor) -> Tensor:
        embedding = self.timestep_emb_func(time)
        if not isinstance(embedding, Tensor):
            embedding = torch.as_tensor(embedding, device=time.device, dtype=time.dtype)
        return embedding.to(device=time.device, dtype=time.dtype)

    def _node_sigma(self, store_name: str, data: Any) -> Tensor:
        store = data[store_name]
        if self.separate_noise_schedules:
            return torch.cat([self._time_embedding(store.node_t[noise]) for noise in ("tr", "rot", "tor")], dim=1)
        if self.asynchronous_noise_schedule:
            return self._time_embedding(store.node_t.get("t", store.node_t["tr"]))
        return self._time_embedding(store.node_t["tr"])

    def _predict_torsions(self, data: Any, lig_node_attr: Tensor, tor_sigma: Tensor) -> Tensor:
        tor_bonds, tor_edge_index, tor_edge_attr, tor_edge_sh, tor_edge_weight = self.build_bond_convolution_graph(data)
        tor_bond_vec = data["ligand"].pos[tor_bonds[1]] - data["ligand"].pos[tor_bonds[0]]
        tor_bond_attr = lig_node_attr[tor_bonds[0]] + lig_node_attr[tor_bonds[1]]
        tor_bonds_sh = _spherical_harmonics("2e", tor_bond_vec, normalize=True, normalization="component")
        tor_edge_sh = self.torsion_tensor_product(tor_edge_sh, tor_bonds_sh[tor_edge_index[0]])
        tor_edge_attr = torch.cat(
            [
                tor_edge_attr,
                lig_node_attr[tor_edge_index[1], : self.hidden_size],
                tor_bond_attr[tor_edge_index[0], : self.hidden_size],
            ],
            -1,
        )
        tor_pred = self.torsion_convolution(
            lig_node_attr,
            tor_edge_index,
            tor_edge_attr,
            tor_edge_sh,
            out_nodes=tor_bonds.shape[1],
            reduce="mean",
            edge_weight=tor_edge_weight,
        )
        tor_pred = self.torsion_output(tor_pred).squeeze(1)
        if self.scale_by_noise_level:
            edge_sigma = tor_sigma[data["ligand"].batch[tor_bonds[0]]]
            tor_pred = tor_pred * lookup_torus_score_norm(edge_sigma, self.torus_score_norms).sqrt().to(
                device=tor_pred.device, dtype=tor_pred.dtype
            )
        return tor_pred


class DiffDockScoreModule(DiffDockGraphModule):
    r"""
    DiffDock-L equivariant score module.

    Receptor residue token embeddings use the canonical ``len(TOKENS)`` 72-class axis; ligand and
    atom geometry embeddings use categorical atom and ligand vocabularies.
    """

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        config: DiffDockScoreConfig | None = None,
        *,
        t_to_sigma: Callable[[Any, Any, Any], tuple[Any, Any, Any]] | None = None,
        timestep_emb_func: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = DiffDockScoreConfig()
        self.config = config
        self.gradient_checkpointing = False
        self.register_buffer("so3_score_norms", torch.empty(SO3_SCORE_NORM_BINS, dtype=torch.float32))
        self.register_buffer("torus_score_norms", torch.empty(TORUS_SCORE_NORM_BINS, dtype=torch.float32))
        sigma_embed_base = int(config.noise_embedding_size)
        separate_noise_schedule = bool(config.separate_noise_schedules)
        noise_embedding_size = sigma_embed_base * (3 if separate_noise_schedule else 1)
        self.in_lig_edge_features = int(config.in_lig_edge_features)
        self.ligand_max_radius = float(config.ligand_max_radius)
        self.receptor_max_radius = float(config.receptor_max_radius)
        self.max_cross_distance = float(config.max_cross_distance)
        self.dynamic_cross_distance = bool(config.dynamic_cross_distance)
        self.max_center_distance = float(config.max_center_distance)
        self.distance_embedding_size = int(config.distance_embedding_size)
        self.cross_distance_embedding_size = int(config.cross_distance_embedding_size)
        self.sh_irreps = Irreps.spherical_harmonics(lmax=int(config.max_spherical_harmonics_degree))
        self.hidden_size = int(config.hidden_size)
        self.vector_channels = int(config.vector_channels)
        self.scale_by_noise_level = bool(config.scale_by_noise_level)
        self.predict_torsions = bool(config.predict_torsions)
        self.smooth_edge_weights = bool(config.smooth_edge_weights)
        self.odd_parity_only = bool(config.odd_parity_only)
        self.separate_noise_schedules = separate_noise_schedule
        self.num_layers = int(config.num_layers)
        self.num_embedding_layers = int(config.num_embedding_layers)
        self.asynchronous_noise_schedule = bool(config.asynchronous_noise_schedule)
        self.center_uses_destination_features = bool(config.center_uses_destination_features)
        self.use_amino_acid_identities = bool(config.use_amino_acid_identities)
        self.separate_edge_convolutions = bool(config.separate_edge_convolutions)
        self.reduce_pseudoscalar_channels = bool(config.reduce_pseudoscalar_channels)
        self.predict_sidechain = bool(config.predict_sidechain)
        self.dropout = float(config.dropout)
        self.batch_norm = bool(config.batch_norm)
        self.t_to_sigma = t_to_sigma or _diffdock_t_to_sigma_binder(config)
        if timestep_emb_func is None:
            timestep_emb_func = get_timestep_embedding(
                embedding_type=str(config.noise_embedding_type),
                embedding_size=sigma_embed_base,
                embedding_scale=float(config.noise_embedding_scale),
            )
        self.timestep_emb_func = timestep_emb_func

        residue_feature_size = int(config.residue_feature_size)
        self.residue_feature_size = residue_feature_size

        dropout = self.dropout
        ns = self.hidden_size
        noise_embedding_size_value = noise_embedding_size
        batch_norm = self.batch_norm
        atom_features = config.atom_features
        self.ligand_node_embedding = DiffDockAtomEncoder(
            hidden_size=ns,
            feature_dims=atom_features.ligand_feature_dims,
            noise_embedding_size=noise_embedding_size_value,
        )
        self.receptor_node_embedding = DiffDockAtomEncoder(
            hidden_size=ns,
            feature_dims=atom_features.receptor_residue_feature_dims,
            noise_embedding_size=0,
            residue_feature_size=residue_feature_size,
        )
        self.ligand_edge_embedding = nn.Sequential(
            nn.Linear(self.in_lig_edge_features + noise_embedding_size_value + self.distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.receptor_edge_embedding = nn.Sequential(
            nn.Linear(self.distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.receptor_noise_embedding = nn.Sequential(
            nn.Linear(noise_embedding_size_value, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )

        self.ligand_receptor_edge_embedding = nn.Sequential(
            nn.Linear(noise_embedding_size_value + self.cross_distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )

        self.ligand_distance_embedding = _gaussian_smearing(0.0, self.ligand_max_radius, self.distance_embedding_size)
        self.receptor_distance_embedding = _gaussian_smearing(
            0.0, self.receptor_max_radius, self.distance_embedding_size
        )
        self.cross_distance_embedding = _gaussian_smearing(
            0.0, self.max_cross_distance, self.cross_distance_embedding_size
        )

        irrep_seq = irrep_sequence(
            ns, self.vector_channels, bool(config.use_second_order_representations), self.reduce_pseudoscalar_channels
        )
        faster = int(config.max_spherical_harmonics_degree) == 1 and not bool(config.use_second_order_representations)
        tp_weights_layers = int(config.tensor_product_weight_layers)
        depthwise = bool(config.depthwise_convolutions)

        rec_emb_layers = []
        for i in range(self.num_embedding_layers):
            in_irreps = irrep_seq[min(i, len(irrep_seq) - 1)]
            out_irreps = irrep_seq[min(i + 1, len(irrep_seq) - 1)]
            rec_emb_layers.append(
                TensorProductConvLayer(
                    in_irreps=in_irreps,
                    sh_irreps=self.sh_irreps,
                    out_irreps=out_irreps,
                    edge_size=3 * ns,
                    hidden_size=3 * ns,
                    residual=True,
                    batch_norm=batch_norm,
                    dropout=dropout,
                    faster=faster,
                    num_edge_weight_layers=tp_weights_layers,
                    num_edge_groups=1,
                    depthwise=depthwise,
                )
            )
        self.receptor_embedding_layers = nn.ModuleList(rec_emb_layers)

        self.receptor_embedding_layers = nn.ModuleList(rec_emb_layers)

        lig_emb_layers = []
        for i in range(self.num_embedding_layers):
            in_irreps = irrep_seq[min(i, len(irrep_seq) - 1)]
            out_irreps = irrep_seq[min(i + 1, len(irrep_seq) - 1)]
            lig_emb_layers.append(
                TensorProductConvLayer(
                    in_irreps=in_irreps,
                    sh_irreps=self.sh_irreps,
                    out_irreps=out_irreps,
                    edge_size=3 * ns,
                    hidden_size=3 * ns,
                    residual=True,
                    batch_norm=batch_norm,
                    dropout=dropout,
                    faster=faster,
                    num_edge_weight_layers=tp_weights_layers,
                    num_edge_groups=1,
                    depthwise=depthwise,
                )
            )
        self.ligand_embedding_layers = nn.ModuleList(lig_emb_layers)

        conv_layers = []
        for i in range(self.num_embedding_layers, self.num_embedding_layers + self.num_layers):
            in_irreps = irrep_seq[min(i, len(irrep_seq) - 1)]
            out_irreps = irrep_seq[min(i + 1, len(irrep_seq) - 1)]
            edge_groups = (
                1
                if not self.separate_edge_convolutions
                else (2 if i == self.num_embedding_layers + self.num_layers - 1 else 4)
            )
            conv_layers.append(
                TensorProductConvLayer(
                    in_irreps=in_irreps,
                    sh_irreps=self.sh_irreps,
                    out_irreps=out_irreps,
                    edge_size=3 * ns,
                    hidden_size=3 * ns,
                    residual=True,
                    batch_norm=batch_norm,
                    dropout=dropout,
                    faster=faster,
                    num_edge_weight_layers=tp_weights_layers,
                    num_edge_groups=edge_groups,
                    depthwise=depthwise,
                )
            )
        self.convolution_layers = nn.ModuleList(conv_layers)

        if self.predict_sidechain:
            self.sidechain_output = Linear(
                irreps_in=irrep_seq[min(self.num_embedding_layers + self.num_layers, len(irrep_seq) - 1)],
                irreps_out="4x0e + 2x1e + 4x0o + 2x1o",
                internal_weights=True,
                shared_weights=True,
            )

        self.center_distance_embedding = _gaussian_smearing(0.0, self.max_center_distance, self.distance_embedding_size)
        self.center_edge_embedding = nn.Sequential(
            nn.Linear(self.distance_embedding_size + noise_embedding_size_value, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.output_convolution = TensorProductConvLayer(
            in_irreps=self.convolution_layers[-1].out_irreps,
            sh_irreps=self.sh_irreps,
            out_irreps="2x1o + 2x1e" if not self.odd_parity_only else "1x1o + 1x1e",
            edge_size=2 * ns,
            residual=False,
            dropout=dropout,
            batch_norm=batch_norm,
        )
        self.translation_output = nn.Sequential(
            nn.Linear(1 + noise_embedding_size_value, ns), nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns, 1)
        )
        self.rotation_output = nn.Sequential(
            nn.Linear(1 + noise_embedding_size_value, ns), nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns, 1)
        )
        if self.predict_torsions:
            self.torsion_edge_embedding = nn.Sequential(
                nn.Linear(self.distance_embedding_size, ns),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(ns, ns),
            )
            self.torsion_tensor_product = FullTensorProduct(self.sh_irreps, "2e")
            self.torsion_convolution = TensorProductConvLayer(
                in_irreps=self.convolution_layers[-1].out_irreps,
                sh_irreps=self.torsion_tensor_product.irreps_out,
                out_irreps=f"{ns}x0o + {ns}x0e" if not self.odd_parity_only else f"{ns}x0o",
                edge_size=3 * ns,
                residual=False,
                dropout=dropout,
                batch_norm=batch_norm,
            )
            self.torsion_output = nn.Sequential(
                nn.Linear(2 * ns if not self.odd_parity_only else ns, ns, bias=False),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(ns, 1, bias=False),
            )

        _mark_deterministic_buffers_non_persistent(self)

    def build_receptor_conv_graph(self, data: Any) -> tuple[Tensor, Tensor, Tensor, float | Tensor]:
        node_attr = data["receptor"].x
        edge_index = data["receptor", "rec_contact", "receptor"].edge_index
        src, dst = edge_index
        edge_vec = data["receptor"].pos[dst.long()] - data["receptor"].pos[src.long()]
        edge_length_emb = self.receptor_distance_embedding(edge_vec.norm(dim=-1))
        edge_attr = edge_length_emb
        edge_sh = _spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization="component")
        edge_weight = self.get_edge_weight(edge_vec, self.receptor_max_radius)
        return node_attr, edge_attr, edge_sh, edge_weight

    def build_cross_convolution_graph(
        self, data: Any, cross_distance_cutoff: Tensor | float
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, float | Tensor]:
        receptor_pos = data["receptor"].pos
        ligand_pos = data["ligand"].pos
        if torch.is_tensor(cross_distance_cutoff):
            cutoff = cast(Tensor, cross_distance_cutoff).to(device=receptor_pos.device, dtype=receptor_pos.dtype)
            edge_index = radius(
                receptor_pos / cutoff[data["receptor"].batch],
                ligand_pos / cutoff[data["ligand"].batch],
                1,
                data["receptor"].batch,
                data["ligand"].batch,
                max_num_neighbors=10000,
            )
        else:
            edge_index = radius(
                receptor_pos,
                ligand_pos,
                float(cross_distance_cutoff),
                data["receptor"].batch,
                data["ligand"].batch,
                max_num_neighbors=10000,
            )
        src, dst = edge_index
        edge_vec = data["receptor"].pos[dst.long()] - data["ligand"].pos[src.long()]
        edge_length_emb = self.cross_distance_embedding(edge_vec.norm(dim=-1))
        edge_sigma_emb = data["ligand"].node_sigma_emb[src.long()]
        edge_attr = torch.cat([edge_sigma_emb, edge_length_emb], 1)
        edge_sh = _spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization="component")
        rev_edge_sh = _spherical_harmonics(self.sh_irreps, -edge_vec, normalize=True, normalization="component")
        cutoff_d = (
            cast(Tensor, cross_distance_cutoff)[data["ligand"].batch[src]].squeeze(-1)
            if torch.is_tensor(cross_distance_cutoff)
            else cross_distance_cutoff
        )
        edge_weight = self.get_edge_weight(edge_vec, cutoff_d)
        return edge_index, edge_attr, edge_sh, rev_edge_sh, edge_weight

    def ligand_embedding(self, data: Any) -> tuple[Tensor, Tensor, Tensor, Tensor, float | Tensor]:
        lig_node_attr, lig_edge_index, lig_edge_attr, lig_edge_sh, lig_edge_weight = self.build_ligand_conv_graph(data)
        lig_node_attr = self.ligand_node_embedding(lig_node_attr)
        lig_edge_attr = self.ligand_edge_embedding(lig_edge_attr)
        for layer_index in range(len(self.ligand_embedding_layers)):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                lig_node_attr = self._gradient_checkpointing_func(
                    self._ligand_embedding_step,
                    layer_index,
                    lig_node_attr,
                    lig_edge_index,
                    lig_edge_attr,
                    lig_edge_sh,
                    lig_edge_weight,
                )
            else:
                lig_node_attr = self._ligand_embedding_step(
                    layer_index,
                    lig_node_attr,
                    lig_edge_index,
                    lig_edge_attr,
                    lig_edge_sh,
                    lig_edge_weight,
                )
        return lig_node_attr, lig_edge_index, lig_edge_attr, lig_edge_sh, lig_edge_weight

    def embedding(self, data: Any) -> tuple[Any, ...]:
        if data["receptor"].get("rec_node_attr") is None:
            rec_node_attr, rec_edge_attr, rec_edge_sh, rec_edge_weight = self.build_receptor_conv_graph(data)
            rec_node_attr = self.receptor_node_embedding(rec_node_attr)
            rec_edge_attr = self.receptor_edge_embedding(rec_edge_attr)
            rec_edges = data["receptor", "rec_contact", "receptor"].edge_index
            for layer_index in range(len(self.receptor_embedding_layers)):
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    rec_node_attr = self._gradient_checkpointing_func(
                        self._receptor_embedding_step,
                        layer_index,
                        rec_node_attr,
                        rec_edges,
                        rec_edge_attr,
                        rec_edge_sh,
                        rec_edge_weight,
                    )
                else:
                    rec_node_attr = self._receptor_embedding_step(
                        layer_index,
                        rec_node_attr,
                        rec_edges,
                        rec_edge_attr,
                        rec_edge_sh,
                        rec_edge_weight,
                    )
            data["receptor"].rec_node_attr = rec_node_attr
            data["receptor", "rec_contact", "receptor"].rec_edge_attr = rec_edge_attr
            data["receptor", "rec_contact", "receptor"].edge_sh = rec_edge_sh
            data["receptor", "rec_contact", "receptor"].edge_weight = rec_edge_weight

        rec_sigma_emb = self.receptor_noise_embedding(self._node_sigma("receptor", data))
        rec_node_attr = data["receptor"].rec_node_attr + 0
        rec_node_attr[:, : self.hidden_size] = rec_node_attr[:, : self.hidden_size] + rec_sigma_emb
        rec_edges = data["receptor", "rec_contact", "receptor"].edge_index
        rec_edge_attr = data["receptor", "rec_contact", "receptor"].rec_edge_attr + rec_sigma_emb[rec_edges[0]]

        lig_node_attr, lig_edge_index, lig_edge_attr, lig_edge_sh, lig_edge_weight = self.ligand_embedding(data)
        return (
            lig_node_attr,
            lig_edge_index,
            lig_edge_attr,
            lig_edge_sh,
            lig_edge_weight,
            rec_node_attr,
            rec_edges,
            rec_edge_attr,
            data["receptor", "rec_contact", "receptor"].edge_sh,
            data["receptor", "rec_contact", "receptor"].edge_weight,
        )

    def graph_sigma_embedding(self, data: Any) -> Tensor:
        if self.separate_noise_schedules:
            embedding = torch.cat(
                [self._time_embedding(data.complex_t[noise]) for noise in ("tr", "rot", "tor")], dim=1
            )
        elif self.asynchronous_noise_schedule:
            embedding = self._time_embedding(data.complex_t.get("t", data.complex_t["tr"]))
        else:
            embedding = self._time_embedding(data.complex_t["tr"])
        data.graph_sigma_emb = embedding
        return embedding

    def forward(self, data: Any) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        if not self.use_amino_acid_identities:
            data["receptor"].x = data["receptor"].x * 0

        tr_sigma, rot_sigma, tor_sigma = self.t_to_sigma(*[data.complex_t[noise] for noise in ("tr", "rot", "tor")])

        (
            lig_node_attr,
            lig_edge_index,
            lig_edge_attr,
            lig_edge_sh,
            lig_edge_weight,
            rec_node_attr,
            rec_edge_index,
            rec_edge_attr,
            rec_edge_sh,
            rec_edge_weight,
        ) = self.embedding(data)

        if self.dynamic_cross_distance:
            cross_cutoff: Tensor | float = (tr_sigma * 3 + 20).unsqueeze(1)
        else:
            cross_cutoff = self.max_cross_distance
        lr_edge_index, lr_edge_attr, lr_edge_sh, rev_lr_edge_sh, lr_edge_weight = self.build_cross_convolution_graph(
            data, cross_cutoff
        )
        lr_edge_attr = self.ligand_receptor_edge_embedding(lr_edge_attr)

        n_lig = len(lig_node_attr)
        node_attr = torch.cat([lig_node_attr, rec_node_attr], dim=0)
        lr_edge_index = lr_edge_index.clone()
        lr_edge_index[1] = lr_edge_index[1] + n_lig
        edge_index = torch.cat(
            [
                lig_edge_index,
                lr_edge_index,
                rec_edge_index + n_lig,
                torch.flip(lr_edge_index, dims=[0]),
            ],
            dim=1,
        )
        edge_attr = torch.cat([lig_edge_attr, lr_edge_attr, rec_edge_attr, lr_edge_attr], dim=0)
        edge_sh = torch.cat([lig_edge_sh, lr_edge_sh, rec_edge_sh, rev_lr_edge_sh], dim=0)
        edge_weight = (
            torch.cat(
                [cast(Tensor, weight) for weight in (lig_edge_weight, lr_edge_weight, rec_edge_weight, lr_edge_weight)],
                dim=0,
            )
            if torch.is_tensor(lig_edge_weight)
            else torch.ones((len(edge_index[0]), 1), device=edge_index.device, dtype=edge_attr.dtype)
        )
        s1 = len(lig_edge_index[0])
        s2 = s1 + len(lr_edge_index[0])
        s3 = s2 + len(rec_edge_index[0])

        for layer_index in range(len(self.convolution_layers)):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                node_attr = self._gradient_checkpointing_func(
                    self._convolution_step,
                    layer_index,
                    node_attr,
                    edge_index,
                    edge_attr,
                    edge_sh,
                    edge_weight,
                    s1,
                    s2,
                    s3,
                )
            else:
                node_attr = self._convolution_step(
                    layer_index,
                    node_attr,
                    edge_index,
                    edge_attr,
                    edge_sh,
                    edge_weight,
                    s1,
                    s2,
                    s3,
                )
        lig_node_attr = node_attr[:n_lig]
        center_edge_index, center_edge_attr, center_edge_sh = self.build_center_convolution_graph(data)
        center_edge_attr = self.center_edge_embedding(center_edge_attr)
        if self.center_uses_destination_features:
            center_edge_attr = torch.cat(
                [center_edge_attr, lig_node_attr[center_edge_index[1], : self.hidden_size]], -1
            )
        else:
            center_edge_attr = torch.cat(
                [center_edge_attr, lig_node_attr[center_edge_index[0], : self.hidden_size]], -1
            )
        global_pred = self.output_convolution(
            lig_node_attr,
            center_edge_index,
            center_edge_attr,
            center_edge_sh,
            out_nodes=data.num_graphs,
        )
        tr_pred = global_pred[:, :3] + (global_pred[:, 6:9] if not self.odd_parity_only else 0)
        rot_pred = global_pred[:, 3:6] + (global_pred[:, 9:] if not self.odd_parity_only else 0)
        graph_sigma_emb = self.graph_sigma_embedding(data)

        tr_norm = torch.linalg.vector_norm(tr_pred, dim=1).unsqueeze(1)
        tr_pred = tr_pred / tr_norm * self.translation_output(torch.cat([tr_norm, graph_sigma_emb], dim=1))
        rot_norm = torch.linalg.vector_norm(rot_pred, dim=1).unsqueeze(1)
        rot_pred = rot_pred / rot_norm * self.rotation_output(torch.cat([rot_norm, graph_sigma_emb], dim=1))
        if self.scale_by_noise_level:
            tr_pred = tr_pred / tr_sigma.to(device=tr_pred.device, dtype=tr_pred.dtype).unsqueeze(1)
            rot_pred = rot_pred * lookup_so3_score_norm(rot_sigma, self.so3_score_norms).unsqueeze(1).to(
                device=rot_pred.device, dtype=rot_pred.dtype
            )

        sidechain_pred: Tensor | None = None
        if self.predict_sidechain:
            rec_node_attr = node_attr[n_lig:]
            sidechain_pred = self.sidechain_output(rec_node_attr)
            sidechain_pred = sidechain_pred[:, :10] + sidechain_pred[:, 10:]

        if not self.predict_torsions or _torsion_count(data["ligand"]) == 0:
            return (
                tr_pred,
                rot_pred,
                torch.empty(0, device=data["ligand"].x.device, dtype=tr_pred.dtype),
                sidechain_pred,
            )

        tor_pred = self._predict_torsions(data, lig_node_attr, tor_sigma)
        return tr_pred, rot_pred, tor_pred, sidechain_pred

    def _ligand_embedding_step(
        self,
        layer_index: int,
        lig_node_attr: Tensor,
        lig_edge_index: Tensor,
        lig_edge_attr: Tensor,
        lig_edge_sh: Tensor,
        lig_edge_weight: float | Tensor,
    ) -> Tensor:
        edge_attr_ = torch.cat(
            [
                lig_edge_attr,
                lig_node_attr[lig_edge_index[0], : self.hidden_size],
                lig_node_attr[lig_edge_index[1], : self.hidden_size],
            ],
            -1,
        )
        return self.ligand_embedding_layers[layer_index](
            lig_node_attr,
            lig_edge_index,
            edge_attr_,
            lig_edge_sh,
            edge_weight=lig_edge_weight,
        )

    def _receptor_embedding_step(
        self,
        layer_index: int,
        rec_node_attr: Tensor,
        rec_edge_index: Tensor,
        rec_edge_attr: Tensor,
        rec_edge_sh: Tensor,
        rec_edge_weight: float | Tensor,
    ) -> Tensor:
        edge_attr_ = torch.cat(
            [
                rec_edge_attr,
                rec_node_attr[rec_edge_index[0], : self.hidden_size],
                rec_node_attr[rec_edge_index[1], : self.hidden_size],
            ],
            -1,
        )
        return self.receptor_embedding_layers[layer_index](
            rec_node_attr,
            rec_edge_index,
            edge_attr_,
            rec_edge_sh,
            edge_weight=rec_edge_weight,
        )

    def _convolution_step(
        self,
        layer_index: int,
        node_attr: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        edge_sh: Tensor,
        edge_weight: Tensor,
        s1: int,
        s2: int,
        s3: int,
    ) -> Tensor:
        if layer_index < len(self.convolution_layers) - 1:
            edge_attr_ = torch.cat(
                [edge_attr, node_attr[edge_index[0], : self.hidden_size], node_attr[edge_index[1], : self.hidden_size]],
                -1,
            )
            if self.separate_edge_convolutions:
                edge_attr_input: Tensor | list[Tensor] = [
                    edge_attr_[:s1],
                    edge_attr_[s1:s2],
                    edge_attr_[s2:s3],
                    edge_attr_[s3:],
                ]
            else:
                edge_attr_input = edge_attr_
            node_attr = self.convolution_layers[layer_index](
                node_attr, edge_index, edge_attr_input, edge_sh, edge_weight=edge_weight
            )
        else:
            edge_attr_ = torch.cat(
                [
                    edge_attr[:s2],
                    node_attr[edge_index[0, :s2], : self.hidden_size],
                    node_attr[edge_index[1, :s2], : self.hidden_size],
                ],
                -1,
            )
            edge_attr_input = [edge_attr_[:s1], edge_attr_[s1:s2]] if self.separate_edge_convolutions else edge_attr_
            node_attr = self.convolution_layers[layer_index](
                node_attr,
                edge_index[:, :s2],
                edge_attr_input,
                edge_sh[:s2],
                edge_weight=edge_weight[:s2],
            )

        return node_attr


class DiffDockConfidenceModule(DiffDockGraphModule):
    r"""
    DiffDock-L all-atom confidence module.

    Receptor residue tokens use the canonical ``len(TOKENS)`` 72-class axis in both the residue
    encoder and the all-atom atom encoder; atom geometry features use categorical atom and ligand
    vocabularies.
    """

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        config: DiffDockConfidenceConfig | None = None,
        *,
        timestep_emb_func: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = DiffDockConfidenceConfig()
        self.config = config
        self.gradient_checkpointing = False
        sigma_embed_base = int(config.noise_embedding_size)
        separate_noise_schedule = bool(config.separate_noise_schedules)
        noise_embedding_size = sigma_embed_base * (3 if separate_noise_schedule else 1)
        self.in_lig_edge_features = int(config.in_lig_edge_features)
        self.ligand_max_radius = float(config.ligand_max_radius)
        self.receptor_max_radius = float(config.receptor_max_radius)
        self.max_cross_distance = float(config.max_cross_distance)
        self.dynamic_cross_distance = bool(config.dynamic_cross_distance)
        self.distance_embedding_size = int(config.distance_embedding_size)
        self.cross_distance_embedding_size = int(config.cross_distance_embedding_size)
        self.sh_irreps = Irreps.spherical_harmonics(lmax=int(config.max_spherical_harmonics_degree))
        self.hidden_size = int(config.hidden_size)
        self.vector_channels = int(config.vector_channels)
        self.smooth_edge_weights = bool(config.smooth_edge_weights)
        self.num_layers = int(config.num_layers)
        self.separate_noise_schedules = separate_noise_schedule
        self.asynchronous_noise_schedule = bool(config.asynchronous_noise_schedule)
        self.reduce_pseudoscalar_channels = bool(config.reduce_pseudoscalar_channels)
        self.affinity_prediction = bool(config.affinity_prediction)
        self.parallel_affinity_samples = int(config.parallel_affinity_samples)
        self.affinity_aggregators = str(config.affinity_aggregators).split()
        self.use_amino_acid_identities = bool(config.use_amino_acid_identities)
        self.dropout = float(config.dropout)
        self.batch_norm = bool(config.batch_norm)
        if timestep_emb_func is None:
            timestep_emb_func = get_timestep_embedding(
                embedding_type=str(config.noise_embedding_type),
                embedding_size=sigma_embed_base,
                embedding_scale=float(config.noise_embedding_scale),
            )
        self.timestep_emb_func = timestep_emb_func
        self.residue_feature_size = int(config.residue_feature_size)
        dropout = self.dropout
        ns = self.hidden_size
        noise_embedding_size_value = noise_embedding_size
        batch_norm = self.batch_norm
        atom_features = config.atom_features
        self.ligand_node_embedding = DiffDockConfidenceAtomEncoder(
            hidden_size=ns,
            feature_dims=atom_features.ligand_feature_dims,
            noise_embedding_size=noise_embedding_size_value,
        )
        self.receptor_node_embedding = DiffDockConfidenceAtomEncoder(
            hidden_size=ns,
            feature_dims=atom_features.receptor_residue_feature_dims,
            noise_embedding_size=noise_embedding_size_value,
            residue_feature_size=self.residue_feature_size if self.residue_feature_size > 0 else None,
        )
        self.receptor_atom_node_embedding = DiffDockConfidenceAtomEncoder(
            hidden_size=ns,
            feature_dims=atom_features.receptor_atom_feature_dims,
            noise_embedding_size=noise_embedding_size_value,
        )
        self.ligand_edge_embedding = nn.Sequential(
            nn.Linear(self.in_lig_edge_features + noise_embedding_size_value + self.distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.receptor_edge_embedding = nn.Sequential(
            nn.Linear(noise_embedding_size_value + self.distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.receptor_atom_edge_embedding = nn.Sequential(
            nn.Linear(noise_embedding_size_value + self.distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.ligand_receptor_edge_embedding = nn.Sequential(
            nn.Linear(noise_embedding_size_value + self.cross_distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.atom_receptor_edge_embedding = nn.Sequential(
            nn.Linear(noise_embedding_size_value + self.distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.ligand_atom_edge_embedding = nn.Sequential(
            nn.Linear(noise_embedding_size_value + self.cross_distance_embedding_size, ns),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ns, ns),
        )
        self.ligand_distance_embedding = _gaussian_smearing(0.0, self.ligand_max_radius, self.distance_embedding_size)
        self.receptor_distance_embedding = _gaussian_smearing(
            0.0, self.receptor_max_radius, self.distance_embedding_size
        )
        self.cross_distance_embedding = _gaussian_smearing(
            0.0, self.max_cross_distance, self.cross_distance_embedding_size
        )
        irrep_seq = irrep_sequence(
            ns,
            self.vector_channels,
            bool(config.use_second_order_representations),
            bool(config.reduce_pseudoscalar_channels),
        )
        conv_layers = []
        for i in range(self.num_layers):
            in_irreps = irrep_seq[min(i, len(irrep_seq) - 1)]
            out_irreps = irrep_seq[min(i + 1, len(irrep_seq) - 1)]
            parameters: dict[str, Any] = {
                "in_irreps": in_irreps,
                "sh_irreps": self.sh_irreps,
                "out_irreps": out_irreps,
                "edge_size": 3 * ns,
                "residual": False,
                "batch_norm": batch_norm,
                "dropout": dropout,
            }
            for _ in range(9):
                conv_layers.append(ChunkedTensorProductConvLayer(**parameters))
        self.convolution_layers = nn.ModuleList(conv_layers)

        confidence_dropout = float(config.confidence_head_dropout)
        confidence_no_batchnorm = not bool(config.confidence_head_batch_norm)
        if self.affinity_prediction:
            output_confidence_dim = (
                1 + ns if self.parallel_affinity_samples > 1 else int(config.num_confidence_outputs) + 1
            )
        else:
            output_confidence_dim = int(config.num_confidence_outputs)
        confidence_input_size = (
            self.hidden_size + (self.vector_channels if self.reduce_pseudoscalar_channels else self.hidden_size)
            if self.num_layers >= 3
            else self.hidden_size
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(confidence_input_size, ns),
            nn.BatchNorm1d(ns) if not confidence_no_batchnorm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(confidence_dropout),
            nn.Linear(ns, ns),
            nn.BatchNorm1d(ns) if not confidence_no_batchnorm else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(confidence_dropout),
            nn.Linear(ns, output_confidence_dim),
        )
        if self.parallel_affinity_samples > 1:
            self.affinity_head = nn.Sequential(
                nn.Linear(len(self.affinity_aggregators) * ns, ns),
                nn.BatchNorm1d(ns) if not confidence_no_batchnorm else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(confidence_dropout),
                nn.Linear(ns, ns),
                nn.BatchNorm1d(ns) if not confidence_no_batchnorm else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(confidence_dropout),
                nn.Linear(ns, 1),
            )

        _mark_deterministic_buffers_non_persistent(self)

    def build_receptor_conv_graph(self, data: Any) -> tuple[Tensor, Tensor, Tensor, Tensor, float | Tensor]:
        receptor = data["receptor"]
        receptor.node_sigma_emb = self._node_sigma("receptor", data)
        categorical_size = self.receptor_node_embedding.num_categorical_features
        expected = categorical_size + self.residue_feature_size
        if receptor.x.shape[1] != expected:
            fail(
                "value_invalid",
                RequestRef("receptor_features", str(tuple(receptor.x.shape))),
                expected=expected,
            )
        node_attr = torch.cat([receptor.x, receptor.node_sigma_emb], dim=1)
        edge_index = data["receptor", "rec_contact", "receptor"].edge_index
        src, dst = edge_index
        edge_vec = receptor.pos[dst.long()] - receptor.pos[src.long()]
        edge_length_emb = self.receptor_distance_embedding(edge_vec.norm(dim=-1))
        edge_sigma_emb = receptor.node_sigma_emb[edge_index[0].long()]
        edge_attr = torch.cat([edge_sigma_emb, edge_length_emb], 1)
        edge_sh = _spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization="component")
        edge_weight = self.get_edge_weight(edge_vec, self.receptor_max_radius)
        return node_attr, edge_index, edge_attr, edge_sh, edge_weight

    def build_atom_convolution_graph(self, data: Any) -> tuple[Tensor, Tensor, Tensor, Tensor, float | Tensor]:
        atom = data["atom"]
        atom.node_sigma_emb = self._node_sigma("atom", data)
        node_attr = torch.cat([atom.x, atom.node_sigma_emb], 1)
        edge_index = data["atom", "atom_contact", "atom"].edge_index
        src, dst = edge_index
        edge_vec = atom.pos[dst.long()] - atom.pos[src.long()]
        edge_length_emb = self.ligand_distance_embedding(edge_vec.norm(dim=-1))
        edge_sigma_emb = atom.node_sigma_emb[edge_index[0].long()]
        edge_attr = torch.cat([edge_sigma_emb, edge_length_emb], 1)
        edge_sh = _spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization="component")
        edge_weight = self.get_edge_weight(edge_vec, self.ligand_max_radius)
        return node_attr, edge_index, edge_attr, edge_sh, edge_weight

    def build_cross_convolution_graph(self, data: Any, lr_cross_distance_cutoff: Tensor | float) -> tuple[Any, ...]:
        receptor_pos = data["receptor"].pos
        ligand_pos = data["ligand"].pos
        atom_pos = data["atom"].pos
        if torch.is_tensor(lr_cross_distance_cutoff):
            cutoff = cast(Tensor, lr_cross_distance_cutoff).to(device=receptor_pos.device, dtype=receptor_pos.dtype)
            lr_edge_index = radius(
                receptor_pos / cutoff[data["receptor"].batch],
                ligand_pos / cutoff[data["ligand"].batch],
                1,
                data["receptor"].batch,
                data["ligand"].batch,
                max_num_neighbors=10000,
            )
        else:
            lr_edge_index = radius(
                receptor_pos,
                ligand_pos,
                float(lr_cross_distance_cutoff),
                data["receptor"].batch,
                data["ligand"].batch,
                max_num_neighbors=10000,
            )
        lr_edge_vec = data["receptor"].pos[lr_edge_index[1].long()] - data["ligand"].pos[lr_edge_index[0].long()]
        lr_edge_length_emb = self.cross_distance_embedding(lr_edge_vec.norm(dim=-1))
        lr_edge_sigma_emb = data["ligand"].node_sigma_emb[lr_edge_index[0].long()]
        lr_edge_attr = torch.cat([lr_edge_sigma_emb, lr_edge_length_emb], 1)
        lr_edge_sh = _spherical_harmonics(self.sh_irreps, lr_edge_vec, normalize=True, normalization="component")
        cutoff_d = (
            cast(Tensor, lr_cross_distance_cutoff)[data["ligand"].batch[lr_edge_index[0]]].squeeze(-1)
            if torch.is_tensor(lr_cross_distance_cutoff)
            else lr_cross_distance_cutoff
        )
        lr_edge_weight = self.get_edge_weight(lr_edge_vec, cutoff_d)

        la_edge_index = radius(
            atom_pos,
            ligand_pos,
            self.ligand_max_radius,
            data["atom"].batch,
            data["ligand"].batch,
            max_num_neighbors=10000,
        )
        la_edge_vec = data["atom"].pos[la_edge_index[1].long()] - data["ligand"].pos[la_edge_index[0].long()]
        la_edge_length_emb = self.cross_distance_embedding(la_edge_vec.norm(dim=-1))
        la_edge_sigma_emb = data["ligand"].node_sigma_emb[la_edge_index[0].long()]
        la_edge_attr = torch.cat([la_edge_sigma_emb, la_edge_length_emb], 1)
        la_edge_sh = _spherical_harmonics(self.sh_irreps, la_edge_vec, normalize=True, normalization="component")
        la_edge_weight = self.get_edge_weight(la_edge_vec, self.ligand_max_radius)

        ar_edge_index = data["atom", "atom_rec_contact", "receptor"].edge_index
        ar_edge_vec = data["receptor"].pos[ar_edge_index[1].long()] - data["atom"].pos[ar_edge_index[0].long()]
        ar_edge_length_emb = self.receptor_distance_embedding(ar_edge_vec.norm(dim=-1))
        ar_edge_sigma_emb = data["atom"].node_sigma_emb[ar_edge_index[0].long()]
        ar_edge_attr = torch.cat([ar_edge_sigma_emb, ar_edge_length_emb], 1)
        ar_edge_sh = _spherical_harmonics(self.sh_irreps, ar_edge_vec, normalize=True, normalization="component")
        ar_edge_weight: float = 1
        return (
            lr_edge_index,
            lr_edge_attr,
            lr_edge_sh,
            lr_edge_weight,
            la_edge_index,
            la_edge_attr,
            la_edge_sh,
            la_edge_weight,
            ar_edge_index,
            ar_edge_attr,
            ar_edge_sh,
            ar_edge_weight,
        )

    def forward(self, data: Any) -> Tensor | tuple[Tensor, Tensor]:
        if self.parallel_affinity_samples > 1 and not bool(getattr(data["ligand"], "affinity_replicated", None)):
            data = _repeat_ligand_topology(data, self.parallel_affinity_samples)
        if not self.use_amino_acid_identities:
            data["receptor"].x = data["receptor"].x * 0
        tr_sigma = data.complex_t["tr"]

        lig_node_attr, lig_edge_index, lig_edge_attr, lig_edge_sh, lig_edge_weight = self.build_ligand_conv_graph(data)
        lig_node_attr = self.ligand_node_embedding(lig_node_attr)
        lig_edge_attr = self.ligand_edge_embedding(lig_edge_attr)

        rec_node_attr, rec_edge_index, rec_edge_attr, rec_edge_sh, rec_edge_weight = self.build_receptor_conv_graph(
            data
        )
        rec_node_attr = self.receptor_node_embedding(rec_node_attr)
        rec_edge_attr = self.receptor_edge_embedding(rec_edge_attr)

        atom_node_attr, atom_edge_index, atom_edge_attr, atom_edge_sh, atom_edge_weight = (
            self.build_atom_convolution_graph(data)
        )
        atom_node_attr = self.receptor_atom_node_embedding(atom_node_attr)
        atom_edge_attr = self.receptor_atom_edge_embedding(atom_edge_attr)

        cross_cutoff: Tensor | float = (
            (tr_sigma * 3 + 20).unsqueeze(1) if self.dynamic_cross_distance else self.max_cross_distance
        )
        (
            lr_edge_index,
            lr_edge_attr,
            lr_edge_sh,
            lr_edge_weight,
            la_edge_index,
            la_edge_attr,
            la_edge_sh,
            la_edge_weight,
            ar_edge_index,
            ar_edge_attr,
            ar_edge_sh,
            ar_edge_weight,
        ) = self.build_cross_convolution_graph(data, cross_cutoff)
        lr_edge_attr = self.ligand_receptor_edge_embedding(lr_edge_attr)
        la_edge_attr = self.ligand_atom_edge_embedding(la_edge_attr)
        ar_edge_attr = self.atom_receptor_edge_embedding(ar_edge_attr)

        for layer_index in range(self.num_layers):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                lig_node_attr, atom_node_attr, rec_node_attr = self._gradient_checkpointing_func(
                    self._convolution_step,
                    layer_index,
                    lig_node_attr,
                    atom_node_attr,
                    rec_node_attr,
                    lig_edge_index,
                    lig_edge_attr,
                    lig_edge_sh,
                    lig_edge_weight,
                    rec_edge_index,
                    rec_edge_attr,
                    rec_edge_sh,
                    rec_edge_weight,
                    atom_edge_index,
                    atom_edge_attr,
                    atom_edge_sh,
                    atom_edge_weight,
                    lr_edge_index,
                    lr_edge_attr,
                    lr_edge_sh,
                    lr_edge_weight,
                    la_edge_index,
                    la_edge_attr,
                    la_edge_sh,
                    la_edge_weight,
                    ar_edge_index,
                    ar_edge_attr,
                    ar_edge_sh,
                    ar_edge_weight,
                )
            else:
                lig_node_attr, atom_node_attr, rec_node_attr = self._convolution_step(
                    layer_index,
                    lig_node_attr,
                    atom_node_attr,
                    rec_node_attr,
                    lig_edge_index,
                    lig_edge_attr,
                    lig_edge_sh,
                    lig_edge_weight,
                    rec_edge_index,
                    rec_edge_attr,
                    rec_edge_sh,
                    rec_edge_weight,
                    atom_edge_index,
                    atom_edge_attr,
                    atom_edge_sh,
                    atom_edge_weight,
                    lr_edge_index,
                    lr_edge_attr,
                    lr_edge_sh,
                    lr_edge_weight,
                    la_edge_index,
                    la_edge_attr,
                    la_edge_sh,
                    la_edge_weight,
                    ar_edge_index,
                    ar_edge_attr,
                    ar_edge_sh,
                    ar_edge_weight,
                )
        scalar_width = self.vector_channels if self.reduce_pseudoscalar_channels else self.hidden_size
        scalar_lig_attr = (
            torch.cat([lig_node_attr[:, : self.hidden_size], lig_node_attr[:, -scalar_width:]], dim=1)
            if self.num_layers >= 3
            else lig_node_attr[:, : self.hidden_size]
        )
        batch_index = (
            data["ligand"].batch_parallel if self.parallel_affinity_samples > 1 else data["ligand"].batch
        ).to(dtype=torch.long)
        confidence = self.confidence_head(scatter_mean(scalar_lig_attr, batch_index, dim=0)).squeeze(dim=-1)
        if self.parallel_affinity_samples > 1:
            value, affinity = confidence[:, 0], confidence[:, 1:]
            value = value.reshape(data.num_graphs, self.parallel_affinity_samples)
            affinity = affinity.reshape(data.num_graphs, self.parallel_affinity_samples, -1)
            aggregators = {
                "mean": lambda x: torch.mean(x, dim=1),
                "max": lambda x: torch.max(x, dim=1)[0],
                "min": lambda x: torch.min(x, dim=1)[0],
                "std": lambda x: torch.std(x, dim=1),
            }
            affinity = torch.cat([aggregators[agg](affinity) for agg in self.affinity_aggregators], dim=-1)
            affinity = self.affinity_head(affinity).squeeze(dim=-1)
            return value, affinity
        if self.affinity_prediction:
            outputs = confidence.unsqueeze(-1) if confidence.ndim == 1 else confidence
            confidence = outputs[:, :-1]
            affinity = outputs[:, -1]
            if confidence.shape[-1] == 1:
                confidence = confidence.squeeze(-1)
            return confidence, affinity
        return confidence

    def _convolution_step(
        self,
        layer_index: int,
        lig_node_attr: Tensor,
        atom_node_attr: Tensor,
        rec_node_attr: Tensor,
        lig_edge_index: Tensor,
        lig_edge_attr: Tensor,
        lig_edge_sh: Tensor,
        lig_edge_weight: float | Tensor,
        rec_edge_index: Tensor,
        rec_edge_attr: Tensor,
        rec_edge_sh: Tensor,
        rec_edge_weight: float | Tensor,
        atom_edge_index: Tensor,
        atom_edge_attr: Tensor,
        atom_edge_sh: Tensor,
        atom_edge_weight: float | Tensor,
        lr_edge_index: Tensor,
        lr_edge_attr: Tensor,
        lr_edge_sh: Tensor,
        lr_edge_weight: float | Tensor,
        la_edge_index: Tensor,
        la_edge_attr: Tensor,
        la_edge_sh: Tensor,
        la_edge_weight: float | Tensor,
        ar_edge_index: Tensor,
        ar_edge_attr: Tensor,
        ar_edge_sh: Tensor,
        ar_edge_weight: float | Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        lig_edge_attr_ = torch.cat(
            [
                lig_edge_attr,
                lig_node_attr[lig_edge_index[0], : self.hidden_size],
                lig_node_attr[lig_edge_index[1], : self.hidden_size],
            ],
            -1,
        )
        lig_update = self.convolution_layers[9 * layer_index](
            lig_node_attr,
            lig_edge_index,
            lig_edge_attr_,
            lig_edge_sh,
            edge_weight=lig_edge_weight,
        )
        lr_edge_attr_ = torch.cat(
            [
                lr_edge_attr,
                lig_node_attr[lr_edge_index[0], : self.hidden_size],
                rec_node_attr[lr_edge_index[1], : self.hidden_size],
            ],
            -1,
        )
        lr_update = self.convolution_layers[9 * layer_index + 1](
            rec_node_attr,
            lr_edge_index,
            lr_edge_attr_,
            lr_edge_sh,
            out_nodes=lig_node_attr.shape[0],
            edge_weight=lr_edge_weight,
        )
        la_edge_attr_ = torch.cat(
            [
                la_edge_attr,
                lig_node_attr[la_edge_index[0], : self.hidden_size],
                atom_node_attr[la_edge_index[1], : self.hidden_size],
            ],
            -1,
        )
        la_update = self.convolution_layers[9 * layer_index + 2](
            atom_node_attr,
            la_edge_index,
            la_edge_attr_,
            la_edge_sh,
            out_nodes=lig_node_attr.shape[0],
            edge_weight=la_edge_weight,
        )

        if layer_index != self.num_layers - 1:
            atom_edge_attr_ = torch.cat(
                [
                    atom_edge_attr,
                    atom_node_attr[atom_edge_index[0], : self.hidden_size],
                    atom_node_attr[atom_edge_index[1], : self.hidden_size],
                ],
                -1,
            )
            atom_update = self.convolution_layers[9 * layer_index + 3](
                atom_node_attr,
                atom_edge_index,
                atom_edge_attr_,
                atom_edge_sh,
                edge_weight=atom_edge_weight,
            )
            al_edge_attr_ = torch.cat(
                [
                    la_edge_attr,
                    atom_node_attr[la_edge_index[1], : self.hidden_size],
                    lig_node_attr[la_edge_index[0], : self.hidden_size],
                ],
                -1,
            )
            al_update = self.convolution_layers[9 * layer_index + 4](
                lig_node_attr,
                torch.flip(la_edge_index, dims=[0]),
                al_edge_attr_,
                la_edge_sh,
                out_nodes=atom_node_attr.shape[0],
                edge_weight=la_edge_weight,
            )
            ar_edge_attr_ = torch.cat(
                [
                    ar_edge_attr,
                    atom_node_attr[ar_edge_index[0], : self.hidden_size],
                    rec_node_attr[ar_edge_index[1], : self.hidden_size],
                ],
                -1,
            )
            ar_update = self.convolution_layers[9 * layer_index + 5](
                rec_node_attr,
                ar_edge_index,
                ar_edge_attr_,
                ar_edge_sh,
                out_nodes=atom_node_attr.shape[0],
                edge_weight=ar_edge_weight,
            )
            rec_edge_attr_ = torch.cat(
                [
                    rec_edge_attr,
                    rec_node_attr[rec_edge_index[0], : self.hidden_size],
                    rec_node_attr[rec_edge_index[1], : self.hidden_size],
                ],
                -1,
            )
            rec_update = self.convolution_layers[9 * layer_index + 6](
                rec_node_attr,
                rec_edge_index,
                rec_edge_attr_,
                rec_edge_sh,
                edge_weight=rec_edge_weight,
            )
            rl_edge_attr_ = torch.cat(
                [
                    lr_edge_attr,
                    rec_node_attr[lr_edge_index[1], : self.hidden_size],
                    lig_node_attr[lr_edge_index[0], : self.hidden_size],
                ],
                -1,
            )
            rl_update = self.convolution_layers[9 * layer_index + 7](
                lig_node_attr,
                torch.flip(lr_edge_index, dims=[0]),
                rl_edge_attr_,
                lr_edge_sh,
                out_nodes=rec_node_attr.shape[0],
                edge_weight=lr_edge_weight,
            )
            ra_edge_attr_ = torch.cat(
                [
                    ar_edge_attr,
                    rec_node_attr[ar_edge_index[1], : self.hidden_size],
                    atom_node_attr[ar_edge_index[0], : self.hidden_size],
                ],
                -1,
            )
            ra_update = self.convolution_layers[9 * layer_index + 8](
                atom_node_attr,
                torch.flip(ar_edge_index, dims=[0]),
                ra_edge_attr_,
                ar_edge_sh,
                out_nodes=rec_node_attr.shape[0],
                edge_weight=ar_edge_weight,
            )

        lig_node_attr = F.pad(lig_node_attr, (0, lig_update.shape[-1] - lig_node_attr.shape[-1]))
        lig_node_attr = lig_node_attr + lig_update + la_update + lr_update
        if layer_index != self.num_layers - 1:
            atom_node_attr = F.pad(atom_node_attr, (0, atom_update.shape[-1] - atom_node_attr.shape[-1]))
            atom_node_attr = atom_node_attr + atom_update + al_update + ar_update
            rec_node_attr = F.pad(rec_node_attr, (0, rec_update.shape[-1] - rec_node_attr.shape[-1]))
            rec_node_attr = rec_node_attr + rec_update + ra_update + rl_update

        return lig_node_attr, atom_node_attr, rec_node_attr


class DiffDockAtomEncoder(nn.Module):
    r"""Embed DiffDock categorical atom features and scalar conditioning features."""

    def __init__(
        self,
        hidden_size: int,
        feature_dims: tuple[list[int], int],
        noise_embedding_size: int,
        residue_feature_size: int = 0,
    ) -> None:
        super().__init__()
        self.categorical_embeddings = nn.ModuleList()
        self.num_categorical_features = len(feature_dims[0])
        self.additional_features_dim = feature_dims[1] + noise_embedding_size + residue_feature_size
        for dim in feature_dims[0]:
            self.categorical_embeddings.append(nn.Embedding(dim, hidden_size))
        if self.additional_features_dim > 0:
            self.feature_projection = nn.Linear(self.additional_features_dim + hidden_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        expected = self.num_categorical_features + self.additional_features_dim
        if x.shape[1] != expected:
            fail("value_invalid", RequestRef("x", str(tuple(x.shape))), expected=expected)
        x_embedding: Tensor | int = 0
        for i in range(self.num_categorical_features):
            x_embedding = x_embedding + cast(nn.Embedding, self.categorical_embeddings[i])(x[:, i].long())
        embedding_tensor = cast(Tensor, x_embedding)
        if self.additional_features_dim > 0:
            embedding_tensor = self.feature_projection(
                torch.cat([embedding_tensor, x[:, self.num_categorical_features :]], dim=1)
            )
        return embedding_tensor


class DiffDockConfidenceAtomEncoder(nn.Module):
    r"""
    Embed DiffDock categorical atom features with separate scalar and language-model projections.

    Categorical embeddings use the canonical token axis for receptor residues and atom geometry vocabularies for
    atom features. Input channels contain categorical features, scalar conditioning features, and language-model
    features, in that order.
    """

    def __init__(
        self,
        hidden_size: int,
        feature_dims: tuple[list[int], int],
        noise_embedding_size: int,
        residue_feature_size: int | None = None,
    ) -> None:
        super().__init__()
        self.categorical_embeddings = nn.ModuleList([nn.Embedding(dim, hidden_size) for dim in feature_dims[0]])
        self.num_categorical_features = len(feature_dims[0])
        self.num_scalar_features = feature_dims[1] + noise_embedding_size
        self.residue_feature_size = int(residue_feature_size) if residue_feature_size is not None else 0
        if residue_feature_size is not None and self.residue_feature_size < 1:
            fail(
                "value_invalid",
                RequestRef("residue_feature_size", str(residue_feature_size)),
                minimum=1,
            )
        self.has_language_model = residue_feature_size is not None
        if self.num_scalar_features > 0:
            self.scalar_projection = nn.Linear(self.num_scalar_features, hidden_size)
        if self.has_language_model:
            self.language_model_projection = nn.Linear(self.residue_feature_size + hidden_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        expected = self.num_categorical_features + self.num_scalar_features + self.residue_feature_size
        if x.shape[1] != expected:
            fail("value_invalid", RequestRef("x", str(tuple(x.shape))), expected=expected)
        start = self.num_categorical_features
        scalar_end = start + self.num_scalar_features
        x_embedding: Tensor | int = 0
        for i in range(self.num_categorical_features):
            x_embedding = x_embedding + cast(nn.Embedding, self.categorical_embeddings[i])(x[:, i].long())
        embedding_tensor = cast(Tensor, x_embedding)
        if self.num_scalar_features > 0:
            embedding_tensor = embedding_tensor + self.scalar_projection(x[:, start:scalar_end])
        if self.has_language_model:
            embedding_tensor = self.language_model_projection(torch.cat([embedding_tensor, x[:, scalar_end:]], dim=1))
        return embedding_tensor


def _diffdock_t_to_sigma(t_tr: Any, t_rot: Any, t_tor: Any, args: Any) -> tuple[Any, Any, Any]:
    r"""Map DiffDock translation, rotation, and torsion times to configured noise levels."""
    return (
        noise_level_from_time(t_tr, "exponential", args.translation_sigma_min, args.translation_sigma_max),
        noise_level_from_time(t_rot, "exponential", args.rotation_sigma_min, args.rotation_sigma_max),
        noise_level_from_time(t_tor, "exponential", args.torsion_sigma_min, args.torsion_sigma_max),
    )


def _diffdock_t_to_sigma_binder(
    config: DiffDockScoreConfig | DiffDockConfidenceConfig,
) -> Callable[[Any, Any, Any], tuple[Any, Any, Any]]:
    r"""Bind a DiffDock configuration to its time-to-noise mapping."""

    def bound(t_tr: Any, t_rot: Any, t_tor: Any) -> tuple[Any, Any, Any]:
        return _diffdock_t_to_sigma(t_tr, t_rot, t_tor, config)

    return bound


def _spherical_harmonics(
    irreps: Irreps | str,
    vectors: Tensor,
    *,
    normalize: bool = True,
    normalization: str = "component",
) -> Tensor:
    r"""Evaluate spherical harmonics over an irrep sequence."""
    parsed = Irreps(irreps)
    degrees = [mul_ir.ir.degree for mul_ir in parsed for _ in range(mul_ir.mul)]
    return _degree_spherical_harmonics(degrees, vectors, normalize=normalize, normalization=normalization)


def _torsion_count(ligand: Any) -> int:
    r"""Count mask rows whose correspondence with selected edges was checked at graph construction."""
    masks = ligand.get("mask_rotate")
    if isinstance(masks, NestedTensor):
        if masks.ragged_dims == (0, 1):
            return masks.ragged_level_offsets(1).numel() - 1
        if masks.ragged_dims == (0,):
            return masks.values().shape[0]
    if isinstance(masks, Tensor) and masks.ndim == 3:
        return masks.shape[0] * masks.shape[1]
    return int(ligand.edge_mask.sum())


def _pack_ragged_vector(
    values: Tensor,
    counts: Sequence[int],
    reference: NestedTensor | None,
) -> Tensor | NestedTensor:
    r"""Pack one flat per-target vector as dense rows or a batch-leading NestedTensor."""
    if reference is None:
        return values.reshape(len(counts), -1) if sum(counts) else values.new_empty((len(counts), 0))
    lengths = torch.tensor(counts, dtype=torch.long)
    packed = values if sum(counts) else values.new_empty((0, *values.shape[1:]))
    return reference.packed_with_lengths(packed, lengths)


def _time_column(value: Any, count: int, *, device: torch.device | str, dtype: torch.dtype) -> Tensor:
    scalar = torch.as_tensor(value, device=device, dtype=dtype).reshape(1)
    return scalar.expand(count).clone()


def _set_time(
    complex_graphs: Any,
    t_tr: Any,
    t_rot: Any,
    t_tor: Any,
    batchsize: int,
    all_atoms: bool,
    device: torch.device | str,
    dtype: torch.dtype,
) -> None:
    r"""Attach per-node and per-graph translation, rotation, and torsion times."""
    for name in ("ligand", "receptor"):
        count = complex_graphs[name].num_nodes
        complex_graphs[name].node_t = {
            "tr": _time_column(t_tr, count, device=device, dtype=dtype),
            "rot": _time_column(t_rot, count, device=device, dtype=dtype),
            "tor": _time_column(t_tor, count, device=device, dtype=dtype),
        }
    complex_graphs.complex_t = {
        "tr": _time_column(t_tr, batchsize, device=device, dtype=dtype),
        "rot": _time_column(t_rot, batchsize, device=device, dtype=dtype),
        "tor": _time_column(t_tor, batchsize, device=device, dtype=dtype),
    }
    if all_atoms and "atom" in complex_graphs:
        count = complex_graphs["atom"].num_nodes
        complex_graphs["atom"].node_t = {
            "tr": _time_column(t_tr, count, device=device, dtype=dtype),
            "rot": _time_column(t_rot, count, device=device, dtype=dtype),
            "tor": _time_column(t_tor, count, device=device, dtype=dtype),
        }


def _subgraph(mask: Tensor, edge_index: Tensor) -> Tensor:
    r"""Keep edges with both endpoints selected and relabel selected nodes to ``0..K-1``."""
    if edge_index.numel() == 0:
        return edge_index.clone()
    row, col = edge_index[0], edge_index[1]
    keep = mask[row] & mask[col]
    rows = row[keep]
    cols = col[keep]
    remap = torch.cumsum(mask.long(), dim=0) - 1
    return torch.stack([remap[rows], remap[cols]], dim=0)


def _crop_beyond(complex_graph: Any, cutoff: Tensor | float, all_atoms: bool) -> Any:
    r"""Remove DiffDock receptor residues and optional atom nodes farther than ``cutoff`` from the ligand."""
    ligand_pos = complex_graph["ligand"].pos
    receptor_pos = complex_graph["receptor"].pos
    distances_sq = torch.sum((ligand_pos.unsqueeze(0) - receptor_pos.unsqueeze(1)) ** 2, dim=-1)
    cutoff_tensor = torch.as_tensor(cutoff, device=receptor_pos.device, dtype=receptor_pos.dtype)
    if cutoff_tensor.ndim > 0:
        cutoff_tensor = cutoff_tensor.reshape(-1)
        if cutoff_tensor.numel() == 1:
            cutoff_tensor = cutoff_tensor[0]
    residues_to_keep = torch.any(distances_sq < cutoff_tensor**2, dim=1)
    if not bool(residues_to_keep.any()) and receptor_pos.shape[0] > 0:
        nearest = torch.argmin(torch.min(distances_sq, dim=1)[0])
        residues_to_keep = residues_to_keep.clone()
        residues_to_keep[nearest] = True

    if all_atoms:
        atom_to_res_mapping = complex_graph["atom", "atom_rec_contact", "receptor"].edge_index[1]
        atoms_to_keep = residues_to_keep[atom_to_res_mapping]
        rec_remapper = torch.cumsum(residues_to_keep.long(), dim=0) - 1
        atom_to_res_new_mapping = rec_remapper[atom_to_res_mapping][atoms_to_keep]
        atom_res_edge_index = torch.stack(
            [
                torch.arange(len(atom_to_res_new_mapping), device=atom_to_res_new_mapping.device),
                atom_to_res_new_mapping,
            ]
        )

    receptor_store = complex_graph["receptor"]
    receptor_edges = complex_graph["receptor", "rec_contact", "receptor"]
    old_edge_index = receptor_edges.edge_index
    edge_keep = (
        residues_to_keep[old_edge_index[0].long()] & residues_to_keep[old_edge_index[1].long()]
        if old_edge_index.numel()
        else torch.zeros(0, dtype=torch.bool, device=old_edge_index.device)
    )
    cached_node_attr = receptor_store.get("rec_node_attr")
    receptor_store.pos = receptor_pos[residues_to_keep]
    receptor_store.x = receptor_store.x[residues_to_keep]
    if "side_chain_vecs" in receptor_store:
        receptor_store.side_chain_vecs = receptor_store.side_chain_vecs[residues_to_keep]
    if (
        isinstance(cached_node_attr, Tensor)
        and cached_node_attr.ndim > 0
        and cached_node_attr.shape[0] == residues_to_keep.shape[0]
    ):
        receptor_store.rec_node_attr = cached_node_attr[residues_to_keep]
    for attr_name in ("rec_edge_attr", "edge_sh", "edge_weight"):
        cached_edge_attr = receptor_edges.get(attr_name)
        if (
            isinstance(cached_edge_attr, Tensor)
            and cached_edge_attr.ndim > 0
            and cached_edge_attr.shape[0] == old_edge_index.shape[1]
        ):
            setattr(receptor_edges, attr_name, cached_edge_attr[edge_keep])
    receptor_edges.edge_index = _subgraph(residues_to_keep, old_edge_index)

    if all_atoms:
        complex_graph["atom"].x = complex_graph["atom"].x[atoms_to_keep]
        complex_graph["atom"].pos = complex_graph["atom"].pos[atoms_to_keep]
        complex_graph["atom", "atom_contact", "atom"].edge_index = _subgraph(
            atoms_to_keep,
            complex_graph["atom", "atom_contact", "atom"].edge_index,
        )
        complex_graph["atom", "atom_rec_contact", "receptor"].edge_index = atom_res_edge_index
    return complex_graph


def _randomize_position(
    data_list: list[Any],
    predict_torsions: bool,
    deterministic: bool,
    translation_sigma_max: float,
    initial_noise_std_proportion: float = -1.0,
    generator: torch.Generator | None = None,
) -> None:
    r"""Place each ligand at the receptor center with randomized torsions, orientation, and translation."""
    if predict_torsions:
        for complex_graph in data_list:
            ligand_pos = complex_graph["ligand"].pos
            n_edges = int(complex_graph["ligand"].edge_mask.sum().item())
            random_device = ligand_pos.device if generator is None else generator.device
            torsion_updates = (
                torch.rand(n_edges, device=random_device, dtype=ligand_pos.dtype, generator=generator).to(
                    ligand_pos.device
                )
                * (2.0 * torch.pi)
                - torch.pi
            )
            raw_mask_rotate = complex_graph["ligand"].mask_rotate
            if isinstance(raw_mask_rotate, (list, tuple)):
                raw_mask_rotate = raw_mask_rotate[0]
            if isinstance(raw_mask_rotate, Tensor):
                mask_rotate = raw_mask_rotate.to(device=ligand_pos.device, dtype=torch.bool)
            else:
                mask_rotate = torch.as_tensor(np.asarray(raw_mask_rotate), dtype=torch.bool, device=ligand_pos.device)
            if mask_rotate.ndim == 3:
                mask_rotate = mask_rotate[0]
            complex_graph["ligand"].pos = modify_conformer_torsion_angles(
                ligand_pos,
                complex_graph["ligand", "lig_bond", "ligand"].edge_index[:, complex_graph["ligand"].edge_mask],
                mask_rotate,
                torsion_updates,
            ).to(device=ligand_pos.device, dtype=ligand_pos.dtype)

    for complex_graph in data_list:
        center_pocket = complex_graph["receptor"].pos.mean(dim=0)
        ligand_pos = complex_graph["ligand"].pos
        molecule_center = torch.mean(ligand_pos, dim=0, keepdim=True)
        random_rotation = uniform_random_rotation(
            1,
            device=ligand_pos.device,
            dtype=ligand_pos.dtype,
            generator=generator,
        ).squeeze(0)
        complex_graph["ligand"].pos = (ligand_pos - molecule_center) @ random_rotation.T + center_pocket
        if not deterministic:
            std: float | Tensor
            if initial_noise_std_proportion >= 0.0:
                std_rec = torch.sqrt(torch.mean(torch.sum(complex_graph["receptor"].pos ** 2, dim=1)))
                std = std_rec * initial_noise_std_proportion / 1.73
            else:
                std = -initial_noise_std_proportion * translation_sigma_max
            tr_update = (
                draw_normal(
                    (1, 3),
                    device=complex_graph["ligand"].pos.device,
                    dtype=complex_graph["ligand"].pos.dtype,
                    generator=generator,
                )
                * std
            )
            complex_graph["ligand"].pos = complex_graph["ligand"].pos + tr_update


def _mask_rotate_tensor(data_list: list[Any], device: torch.device | str) -> Tensor:
    raw = data_list[0]["ligand"].mask_rotate
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
    if isinstance(raw, Tensor):
        tensor = raw
    else:
        tensor = torch.as_tensor(np.asarray(raw))
    if tensor.ndim > 2:
        tensor = tensor[0]
    return tensor.to(device=device)


def _filter_training_ligand_graph(graph: HeteroData, keep_mask: Tensor) -> HeteroData:
    r"""Remove unresolved ligand atoms and their bonds from one packed training graph."""
    ligand = graph["ligand"]
    old_nodes = int(ligand.pos.shape[0])
    keep = keep_mask.to(device=ligand.pos.device, dtype=torch.bool).reshape(-1)
    if keep.shape[0] != old_nodes:
        fail(
            "value_invalid",
            RequestRef("resolved_atom_mask", str(tuple(keep.shape))),
            expected=old_nodes,
        )
    keep_indices = torch.nonzero(keep, as_tuple=False).reshape(-1)
    remap = torch.full((old_nodes,), -1, dtype=torch.long, device=ligand.pos.device)
    remap[keep_indices] = torch.arange(len(keep_indices), dtype=torch.long, device=ligand.pos.device)
    old_batch = ligand.batch.to(dtype=torch.long)
    batch_size = int(graph.num_graphs)
    edge_store = graph["ligand", "lig_bond", "ligand"]
    old_edge_index = edge_store.edge_index.to(dtype=torch.long)
    edge_keep = keep[old_edge_index[0]] & keep[old_edge_index[1]]
    new_ligand = type(ligand)("ligand")
    for name, value in ligand.items():
        if name in {"batch", "node_t", "mask_rotate", "edge_mask"}:
            continue
        if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == old_nodes:
            setattr(new_ligand, name, value[keep_indices].clone())
        else:
            setattr(new_ligand, name, copy.deepcopy(value))
    new_ligand.batch = old_batch[keep_indices].clone()
    new_edge_index = remap[old_edge_index[:, edge_keep]]
    new_counts = torch.bincount(new_ligand.batch, minlength=batch_size)
    new_offsets = torch.cumsum(new_counts, dim=0) - new_counts
    new_edge_batch = new_ligand.batch[new_edge_index[0]] if new_edge_index.shape[1] else new_edge_index.new_empty(0)
    new_edge_mask = torch.zeros(new_edge_index.shape[1], dtype=torch.bool, device=ligand.pos.device)
    new_mask_rotate: list[Tensor] = []
    for target_index in range(batch_size):
        selected = torch.nonzero(new_edge_batch == target_index, as_tuple=False).reshape(-1)
        local_edges = (
            new_edge_index[:, selected] - new_offsets[target_index]
            if selected.numel()
            else new_edge_index.new_empty((2, 0))
        )
        edge_mask_local, mask_rotate_local = torsion_masks(
            local_edges,
            num_nodes=int(new_counts[target_index].item()),
        )
        new_edge_mask[selected] = edge_mask_local.to(device=ligand.pos.device, dtype=torch.bool)
        new_mask_rotate.append(mask_rotate_local.to(device=ligand.pos.device, dtype=torch.bool))
    new_ligand.mask_rotate = new_mask_rotate
    new_ligand.edge_mask = new_edge_mask
    new_edge_store = type(edge_store)(("ligand", "lig_bond", "ligand"))
    new_edge_store.edge_index = new_edge_index.to(device=ligand.pos.device, dtype=torch.long)
    for name, value in edge_store.items():
        if name == "edge_index":
            continue
        if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == old_edge_index.shape[1]:
            setattr(new_edge_store, name, value[edge_keep].clone())
        else:
            setattr(new_edge_store, name, copy.deepcopy(value))
    new_graph = copy.deepcopy(graph)
    new_graph["ligand"] = new_ligand
    new_graph["ligand", "lig_bond", "ligand"] = new_edge_store
    new_graph.num_graphs = batch_size
    return new_graph


def _modify_packed_ligand_positions(
    complex_graph_batch: Any,
    tr_update: Tensor,
    rot_update: Tensor,
    torsion_updates: Tensor | None,
    torsion_edges: list[tuple[int, int, Tensor]],
    no_torsion: bool,
) -> Tensor:
    r"""Apply rigid and torsion updates to a packed batch with heterogeneous ligand sizes."""
    positions = complex_graph_batch["ligand"].pos
    position_dtype = positions.dtype
    position_device = positions.device
    batch_ids = complex_graph_batch["ligand"].batch.to(device=position_device, dtype=torch.long)
    batch_size = int(complex_graph_batch.num_graphs)
    counts = torch.bincount(batch_ids, minlength=batch_size).to(dtype=position_dtype)
    safe_counts = counts.clamp_min(1.0)

    center = torch.zeros((batch_size, 3), device=position_device, dtype=position_dtype)
    center.index_add_(0, batch_ids, positions)
    center = center / safe_counts.unsqueeze(1)
    rotation = axis_angle_to_matrix(rot_update.to(device=position_device, dtype=position_dtype))
    rigid_positions = (
        torch.einsum("nij,nj->ni", rotation[batch_ids], positions - center[batch_ids])
        + center[batch_ids]
        + tr_update.to(device=position_device, dtype=position_dtype)[batch_ids]
    )
    if no_torsion or torsion_updates is None or not torsion_edges:
        return rigid_positions

    flexible_positions = rigid_positions.clone()
    for index, (src, dst, selection) in enumerate(torsion_edges):
        if selection.numel() == 0:
            continue
        sel = selection.to(device=position_device)
        rot_vec = flexible_positions[src] - flexible_positions[dst]
        norm = torch.linalg.vector_norm(rot_vec)
        if norm <= 0:
            continue
        angle = torsion_updates[index].to(device=position_device, dtype=position_dtype)
        edge_rotation = axis_angle_to_matrix(rot_vec / norm * angle)
        flexible_positions[sel] = (flexible_positions[sel] - flexible_positions[dst]) @ edge_rotation.transpose(
            0, 1
        ) + flexible_positions[dst]

    rigid_center = torch.zeros((batch_size, 3), device=position_device, dtype=position_dtype)
    rigid_center.index_add_(0, batch_ids, rigid_positions)
    rigid_center = rigid_center / safe_counts.unsqueeze(1)
    flexible_center = torch.zeros((batch_size, 3), device=position_device, dtype=position_dtype)
    flexible_center.index_add_(0, batch_ids, flexible_positions)
    flexible_center = flexible_center / safe_counts.unsqueeze(1)
    rigid_centered = rigid_positions - rigid_center[batch_ids]
    flexible_centered = flexible_positions - flexible_center[batch_ids]
    covariance = torch.zeros((batch_size, 3, 3), device=position_device, dtype=position_dtype)
    covariance.index_add_(0, batch_ids, torch.einsum("ni,nj->nij", flexible_centered, rigid_centered))
    single_batches = counts <= 1
    if bool(single_batches.any()):
        covariance = torch.where(
            single_batches[:, None, None],
            torch.eye(3, device=position_device, dtype=position_dtype).expand(batch_size, 3, 3),
            covariance,
        )
    svd_dtype = torch.promote_types(covariance.dtype, torch.float32)
    u, _, vt = torch.linalg.svd(covariance.to(dtype=svd_dtype))
    u = u.to(dtype=position_dtype)
    vt = vt.to(dtype=position_dtype)
    rotation = torch.bmm(vt.transpose(1, 2), u.transpose(1, 2))
    reflection = torch.diag(torch.tensor([1.0, 1.0, -1.0], device=position_device, dtype=position_dtype))
    reflected = torch.bmm(vt.transpose(1, 2) @ reflection, u.transpose(1, 2))
    det = torch.linalg.det(rotation.to(dtype=svd_dtype)).to(dtype=position_dtype)
    rotation = torch.where(det[:, None, None] < 0, reflected, rotation)
    translation = torch.bmm(-rotation, flexible_center.unsqueeze(-1)).squeeze(-1) + rigid_center
    aligned = torch.einsum("nij,nj->ni", rotation[batch_ids], flexible_positions) + translation[batch_ids]
    if bool(single_batches.any()):
        aligned = torch.where(single_batches[batch_ids].unsqueeze(1), rigid_positions, aligned)
    return aligned.to(dtype=position_dtype)


def _nan_sanitize(score: Tensor) -> None:
    mean_scores = torch.mean(score, dim=-1)
    if torch.sum(torch.isnan(mean_scores)) > 0:
        finite = score.abs()
        finite = finite[~torch.isnan(finite)]
        eps = 0.01 * (
            torch.nanmean(score.abs()) if finite.numel() else torch.tensor(0.0, device=score.device, dtype=score.dtype)
        )
        eps_value = float(eps)
        score.nan_to_num_(nan=eps_value, posinf=eps_value, neginf=-eps_value)


def _sampling(
    data_list: list[Any],
    model: nn.Module,
    num_actual_steps: int,
    tr_schedule: np.ndarray | Tensor,
    rot_schedule: np.ndarray | Tensor,
    tor_schedule: np.ndarray | Tensor,
    device: torch.device | str,
    t_to_sigma: Callable[[Any, Any, Any], tuple[Any, Any, Any]],
    model_args: Any,
    deterministic: bool = False,
    ode: bool = False,
    confidence_module: nn.Module | None = None,
    confidence_data_list: list[Any] | None = None,
    confidence_args: Any = None,
    batch_size: int = 32,
    final_step_noise: bool = False,
    translation_temperature: float = 1.0,
    rotation_temperature: float = 1.0,
    torsion_temperature: float = 1.0,
    translation_damping: float = 0.0,
    rotation_damping: float = 0.0,
    torsion_damping: float = 0.0,
    translation_data_scale: float = 0.5,
    rotation_data_scale: float = 0.5,
    torsion_data_scale: float = 0.5,
    uniform_topologies: bool = True,
    generator: torch.Generator | None = None,
) -> tuple[list[Any], Tensor | None, Tensor | None]:
    r"""Run DiffDock reverse diffusion over complex graphs using shared variance-exploding steps."""
    N = len(data_list)
    if uniform_topologies:
        topology = data_list[0]
        rotation_mask = _mask_rotate_tensor(data_list, device).bool()
        edges = topology["ligand", "lig_bond", "ligand"].edge_index
        selected_edges = edges[:, topology["ligand"].edge_mask.bool()]

    confidence: list[Tensor] | None = [] if confidence_module is not None else None
    affinity: list[Tensor] | None = [] if confidence_module is not None else None
    confidence_offset = 0

    no_torsion = not bool(model_args.predict_torsions)
    crop_beyond_value = model_args.receptor_crop_distance

    with torch.no_grad():
        for batch_start in range(0, N, batch_size):
            graph_batch = data_list[batch_start : batch_start + batch_size]
            complex_graph_batch = batch_graphs(graph_batch).to(device)
            b = complex_graph_batch.num_graphs
            ligand_counts = [int(graph["ligand"].num_nodes) for graph in graph_batch]
            ligand_offsets: list[int] = []
            running_offset = 0
            for count in ligand_counts:
                ligand_offsets.append(running_offset)
                running_offset += count
            torsion_edges: list[tuple[int, int, Tensor]] = []
            if not uniform_topologies and not no_torsion:
                for graph_index, graph in enumerate(graph_batch):
                    edge_mask = graph["ligand"].edge_mask.bool().detach().cpu()
                    bonds = graph["ligand", "lig_bond", "ligand"].edge_index[:, edge_mask].detach().cpu()
                    mask = graph["ligand"].mask_rotate
                    if isinstance(mask, (list, tuple)):
                        mask = mask[0]
                    if isinstance(mask, Tensor):
                        mask = mask.detach().cpu().bool()
                    else:
                        mask = torch.as_tensor(np.asarray(mask), dtype=torch.bool)
                    if mask.ndim == 1:
                        mask = mask.unsqueeze(0)
                    elif mask.ndim == 3:
                        mask = mask[0]
                    offset = ligand_offsets[graph_index]
                    for edge_index in range(int(bonds.shape[1])):
                        selection = torch.nonzero(mask[edge_index], as_tuple=False).reshape(-1) + offset
                        torsion_edges.append(
                            (
                                offset + int(bonds[0, edge_index]),
                                offset + int(bonds[1, edge_index]),
                                selection,
                            )
                        )

            for t_idx in range(num_actual_steps):
                t_tr = tr_schedule[t_idx]
                t_rot = rot_schedule[t_idx]
                t_tor = tor_schedule[t_idx]
                dt_tr = (
                    tr_schedule[t_idx] - tr_schedule[t_idx + 1] if t_idx < num_actual_steps - 1 else tr_schedule[t_idx]
                )
                dt_rot = (
                    rot_schedule[t_idx] - rot_schedule[t_idx + 1]
                    if t_idx < num_actual_steps - 1
                    else rot_schedule[t_idx]
                )
                dt_tor = (
                    tor_schedule[t_idx] - tor_schedule[t_idx + 1]
                    if t_idx < num_actual_steps - 1
                    else tor_schedule[t_idx]
                )

                tr_sigma, rot_sigma, tor_sigma = t_to_sigma(t_tr, t_rot, t_tor)

                if crop_beyond_value is not None:
                    cutoff = tr_sigma * 3 + crop_beyond_value
                    mod_list = copy.deepcopy(complex_graph_batch).to_data_list()
                    for graph in mod_list:
                        _crop_beyond(graph, cutoff, False)
                    mod_complex_graph_batch = batch_graphs(mod_list).to(device)
                else:
                    mod_complex_graph_batch = complex_graph_batch

                _set_time(
                    mod_complex_graph_batch,
                    t_tr,
                    t_rot,
                    t_tor,
                    b,
                    False,
                    device,
                    mod_complex_graph_batch["ligand"].pos.dtype,
                )

                with torch.autocast(device_type=torch.device(device).type, enabled=False):
                    tr_score, rot_score, tor_score = model(mod_complex_graph_batch)[:3]
                _nan_sanitize(tr_score)
                _nan_sanitize(rot_score)
                _nan_sanitize(tor_score)

                last_step_noise = deterministic or (not final_step_noise and t_idx == num_actual_steps - 1)
                if ode:
                    tr_noise = torch.zeros((b, 3), device=device, dtype=tr_score.dtype)
                    rot_noise = torch.zeros((b, 3), device=device, dtype=rot_score.dtype)
                else:
                    tr_noise = (
                        torch.zeros((b, 3), device=device, dtype=tr_score.dtype)
                        if last_step_noise
                        else draw_normal(
                            (b, 3),
                            device=torch.device(device),
                            dtype=tr_score.dtype,
                            generator=generator,
                        )
                    )
                    rot_noise = (
                        torch.zeros((b, 3), device=device, dtype=rot_score.dtype)
                        if last_step_noise
                        else draw_normal(
                            (b, 3),
                            device=torch.device(device),
                            dtype=rot_score.dtype,
                            generator=generator,
                        )
                    )

                tr_perturb = reverse_ve_step(
                    tr_score,
                    sigma=tr_sigma,
                    sigma_min=model_args.translation_sigma_min,
                    sigma_max=model_args.translation_sigma_max,
                    dt=dt_tr,
                    noise=tr_noise,
                    ode=ode,
                    temperature=translation_temperature,
                    temp_psi=translation_damping,
                    temp_sigma_data=translation_data_scale,
                )
                rot_perturb = reverse_ve_step(
                    rot_score,
                    sigma=rot_sigma,
                    sigma_min=model_args.rotation_sigma_min,
                    sigma_max=model_args.rotation_sigma_max,
                    dt=dt_rot,
                    noise=rot_noise,
                    ode=ode,
                    temperature=rotation_temperature,
                    temp_psi=rotation_damping,
                    temp_sigma_data=rotation_data_scale,
                )

                if not no_torsion:
                    if ode:
                        tor_noise = torch.zeros(tor_score.shape, device=device, dtype=tor_score.dtype)
                    else:
                        tor_noise = (
                            torch.zeros(tor_score.shape, device=device, dtype=tor_score.dtype)
                            if last_step_noise
                            else draw_normal(
                                tuple(tor_score.shape),
                                device=torch.device(device),
                                dtype=tor_score.dtype,
                                generator=generator,
                            )
                        )
                    tor_perturb = reverse_ve_step(
                        tor_score,
                        sigma=tor_sigma,
                        sigma_min=model_args.torsion_sigma_min,
                        sigma_max=model_args.torsion_sigma_max,
                        dt=dt_tor,
                        noise=tor_noise,
                        ode=ode,
                        temperature=torsion_temperature,
                        temp_psi=torsion_damping,
                        temp_sigma_data=torsion_data_scale,
                    )
                else:
                    tor_perturb = None

                position_dtype = complex_graph_batch["ligand"].pos.dtype
                position_device = complex_graph_batch["ligand"].pos.device
                if uniform_topologies:
                    ligand = complex_graph_batch["ligand"]
                    atom_count = int(ligand.num_nodes) // b
                    svd_dtype = torch.promote_types(position_dtype, torch.float32)
                    updated_positions = modify_conformer_batch(
                        ligand.pos.reshape(b, atom_count, 3).to(dtype=svd_dtype),
                        tr_perturb.to(device=position_device, dtype=svd_dtype),
                        rot_perturb.to(device=position_device, dtype=svd_dtype),
                        edge_index=selected_edges,
                        rotation_mask=rotation_mask,
                        torsion_updates=(
                            tor_perturb.reshape(b, -1).to(device=position_device, dtype=svd_dtype)
                            if not no_torsion and tor_perturb is not None
                            else None
                        ),
                    )
                    ligand.pos = updated_positions.reshape(-1, 3).to(device=position_device, dtype=position_dtype)
                else:
                    complex_graph_batch["ligand"].pos = _modify_packed_ligand_positions(
                        complex_graph_batch,
                        tr_perturb,
                        rot_perturb,
                        tor_perturb,
                        torsion_edges,
                        no_torsion,
                    )

            position_offset = 0
            for i, count in enumerate(ligand_counts):
                data_list[batch_start + i]["ligand"].pos = (
                    complex_graph_batch["ligand"].pos[position_offset : position_offset + count].clone()
                )
                position_offset += count

            if confidence_module is not None:
                if confidence_data_list is not None:
                    conf_batch_graphs = confidence_data_list[confidence_offset : confidence_offset + b]
                    confidence_offset += b
                    confidence_complex_graph_batch = batch_graphs(conf_batch_graphs)
                    confidence_complex_graph_batch["ligand"].pos = complex_graph_batch["ligand"].pos
                    conf_crop = confidence_args.receptor_crop_distance
                    if conf_crop is not None:
                        conf_list = confidence_complex_graph_batch.to_data_list()
                        for graph in conf_list:
                            _crop_beyond(graph, conf_crop, "atom" in graph)
                        confidence_complex_graph_batch = batch_graphs(conf_list)
                    confidence_complex_graph_batch = confidence_complex_graph_batch.to(device)
                    _set_time(
                        confidence_complex_graph_batch,
                        0,
                        0,
                        0,
                        b,
                        "atom" in confidence_complex_graph_batch,
                        device,
                        confidence_complex_graph_batch["ligand"].pos.dtype,
                    )
                    out = confidence_module(confidence_complex_graph_batch)
                else:
                    out = confidence_module(complex_graph_batch)
                if isinstance(out, tuple):
                    out_conf, out_aff = out
                    assert confidence is not None
                    confidence.append(out_conf)
                    if affinity is not None:
                        affinity.append(out_aff.reshape(-1))
                else:
                    assert confidence is not None
                    confidence.append(out)

    if confidence_module is not None:
        confidence_tensor = torch.cat(confidence, dim=0) if confidence else torch.empty(0)
        confidence_tensor = torch.nan_to_num(confidence_tensor, nan=-1000)
        affinity_tensor = torch.cat(affinity, dim=0) if affinity else None
    else:
        confidence_tensor = None
        affinity_tensor = None
    return data_list, confidence_tensor, affinity_tensor


def _prepare_parallel_confidence_graph(
    replicated: HeteroData,
    confidence_args: Any,
    parallel: int,
) -> HeteroData:
    r"""Apply the same confidence cropping and zero-time reset as non-parallel sampling."""
    batch_size = int(replicated.num_graphs)
    conf_crop = getattr(confidence_args, "receptor_crop_distance", None) if confidence_args is not None else None
    if conf_crop is not None:
        conf_list = _unbatch_graph(replicated)
        for graph in conf_list:
            _crop_beyond(graph, conf_crop, "atom" in graph)
        replicated = batch_graphs(conf_list)
        replicated["ligand"].affinity_replicated = int(parallel)
    device = replicated["ligand"].pos.device
    _set_time(
        replicated,
        0,
        0,
        0,
        batch_size,
        "atom" in replicated,
        device,
        replicated["ligand"].pos.dtype,
    )
    return replicated


def _parallel_affinity_confidences(
    confidence_module: nn.Module,
    confidence_graph: HeteroData,
    sampled: list[Any],
    samples_per_target: int,
    batch_size: int,
    confidence_args: Any = None,
) -> tuple[Tensor, Tensor | None]:
    r"""
    Evaluate confidence and affinity with upstream parallel ligand-copy packing.

    Each exact group of ``P`` sampled poses per target is packed as ``P`` complete ligand copies
    with their own bond topology and positions, matching ``utils/sampling.py:compute_affinity``
    and the upstream ``batch_parallel`` ligand grouping. When the sample count is not divisible by
    ``P``, only complete groups contribute affinity aggregates; trailing poses receive confidence
    without padding or participating in group affinity aggregation.
    """
    parallel = int(getattr(confidence_module, "parallel_affinity_samples", 1))
    if parallel < 1:
        fail("value_invalid", RequestRef("parallel_affinity_samples", str(parallel)), minimum=1)
    if samples_per_target < parallel:
        fail(
            "value_invalid",
            RequestRef("num_samples", str(samples_per_target)),
            minimum=parallel,
        )
    full_groups = samples_per_target // parallel
    remainder = samples_per_target - full_groups * parallel
    confidence_result: Tensor | None = None
    affinity_result: Tensor | None = None

    for group in range(full_groups):
        start = group * parallel
        position_parts: list[Tensor] = []
        for target in range(batch_size):
            base = target * samples_per_target
            for sample_copy in range(parallel):
                position_parts.append(sampled[base + start + sample_copy]["ligand"].pos)
        positions = torch.cat(position_parts, dim=0)
        replicated = _repeat_ligand_topology(confidence_graph, parallel, positions=positions)
        replicated = _prepare_parallel_confidence_graph(replicated, confidence_args, parallel)
        output = confidence_module(replicated)
        if isinstance(output, tuple):
            confidence_group, affinity_group = output
        else:
            confidence_group, affinity_group = output, None
        if confidence_group.ndim == 1:
            confidence_group = confidence_group.unsqueeze(0)
        if confidence_result is None:
            confidence_result = torch.zeros(
                batch_size,
                samples_per_target,
                dtype=confidence_group.dtype,
                device=confidence_group.device,
            )
        if affinity_group is not None and affinity_result is None:
            affinity_result = torch.zeros(
                batch_size,
                full_groups,
                dtype=affinity_group.dtype,
                device=affinity_group.device,
            )
        confidence_result[:, start : start + parallel] = confidence_group[:, :parallel]
        if affinity_group is not None and affinity_result is not None:
            affinity_result[:, group] = affinity_group.to(device=affinity_result.device, dtype=affinity_result.dtype)

    if remainder:
        start = full_groups * parallel
        position_parts = []
        for target in range(batch_size):
            base = target * samples_per_target
            for sample_copy in range(parallel):
                sample_index = start + min(sample_copy, remainder - 1)
                position_parts.append(sampled[base + sample_index]["ligand"].pos)
        positions = torch.cat(position_parts, dim=0)
        replicated = _repeat_ligand_topology(confidence_graph, parallel, positions=positions)
        replicated = _prepare_parallel_confidence_graph(replicated, confidence_args, parallel)
        output = confidence_module(replicated)
        confidence_group = output[0] if isinstance(output, tuple) else output
        if confidence_group.ndim == 1:
            confidence_group = confidence_group.unsqueeze(0)
        if confidence_result is None:
            confidence_result = torch.zeros(
                batch_size,
                samples_per_target,
                dtype=confidence_group.dtype,
                device=confidence_group.device,
            )
        confidence_result[:, start : start + remainder] = confidence_group[:, :remainder]

    if confidence_result is None:
        fail("value_invalid", RequestRef("confidence_module", "parallel affinity evaluation failed"))
    confidence_result = torch.nan_to_num(confidence_result, nan=-1000)
    return confidence_result.unsqueeze(-1), affinity_result


def _gaussian_smearing(start: float, stop: float, count: int) -> GaussianSmearing:
    r"""Create a Gaussian radial-basis embedding with a rebuildable non-persistent offset."""
    module = GaussianSmearing(start, stop, count)
    module_any = cast(Any, module)
    module_any._diffdock_smearing = (start, stop, count)
    module.register_buffer("offset", cast(Tensor, module_any.offset), persistent=False)
    return module


def _mark_deterministic_buffers_non_persistent(module: nn.Module) -> None:
    r"""Mark configuration-derived deterministic buffers as non-persistent."""
    for child in module.modules():
        for name, buffer in list(child.named_buffers(recurse=False)):
            if name in {"output_mask", "offset"} or buffer.numel() == 0:
                child.register_buffer(name, buffer, persistent=False)


def _required_input_values(inputs: DiffDockInput) -> dict[str, Any]:
    r"""Read all declared DiffDock input fields and reject missing required values."""
    if not isinstance(inputs, DiffDockInput):
        fail("value_invalid", RequestRef("data", type(inputs).__name__), expected="DiffDockInput")
    values: dict[str, Any] = {}
    for name, required in _INPUT_FIELDS:
        value = getattr(inputs, name)
        if required and value is None:
            fail("value_invalid", RequestRef(name, "None"), reason="required input field is missing")
        values[name] = value
    return values


def _field_batch_size(value: Any, name: str) -> int:
    r"""Return the leading batch extent of one dense or nested batch-first field."""
    if isinstance(value, NestedTensor):
        return len(value)
    if isinstance(value, Tensor):
        if value.ndim < 1:
            fail("value_invalid", RequestRef(name, str(tuple(value.shape))), expected="leading batch axis")
        return int(value.shape[0])
    fail("value_invalid", RequestRef(name, type(value).__name__), expected="Tensor or NestedTensor")


def _node_counts(value: Any, batch_size: int) -> Tensor:
    r"""Return per-graph node counts from one batch-first dense or nested field."""
    if isinstance(value, NestedTensor):
        return value.element_sizes(device=value.device, dtype=torch.long)[:, 0]
    if not isinstance(value, Tensor) or value.ndim < 2 or int(value.shape[0]) != batch_size:
        fail("value_invalid", RequestRef("data", type(value).__name__), expected="batch-first node field")
    return torch.full((batch_size,), int(value.shape[1]), dtype=torch.long, device=value.device)


def _edge_counts(value: Any, batch_size: int) -> Tensor:
    r"""Return per-graph edge counts from one batch-first dense or nested edge-index field."""
    if isinstance(value, NestedTensor):
        return value.element_sizes(device=value.device, dtype=torch.long)[:, 1]
    if (
        not isinstance(value, Tensor)
        or value.ndim != 3
        or int(value.shape[0]) != batch_size
        or int(value.shape[1]) != 2
    ):
        fail("value_invalid", RequestRef("data", str(tuple(getattr(value, "shape", ())))), expected=("B", 2, "E"))
    return torch.full((batch_size,), int(value.shape[2]), dtype=torch.long, device=value.device)


def _node_values(value: Any, batch_size: int) -> Tensor:
    r"""Return packed node-major values from one batch-first dense or nested field."""
    if isinstance(value, NestedTensor):
        return value.values()
    if not isinstance(value, Tensor) or value.ndim < 2 or int(value.shape[0]) != batch_size:
        fail(
            "value_invalid",
            RequestRef("data", str(tuple(getattr(value, "shape", ())))),
            expected="batch-first node field",
        )
    return value.reshape(batch_size * int(value.shape[1]), *value.shape[2:])


def _edge_values(value: Any, batch_size: int) -> Tensor:
    r"""Return packed ``(2, E)`` edge indices from one batch-first dense or nested field."""
    if isinstance(value, NestedTensor):
        return value.values().transpose(0, 1).contiguous()
    if (
        not isinstance(value, Tensor)
        or value.ndim != 3
        or int(value.shape[0]) != batch_size
        or int(value.shape[1]) != 2
    ):
        fail("value_invalid", RequestRef("data", str(tuple(getattr(value, "shape", ())))), expected=("B", 2, "E"))
    return value.permute(1, 0, 2).reshape(2, batch_size * int(value.shape[2])).contiguous()


def _node_offsets(counts: Tensor) -> Tensor:
    return torch.cumsum(counts, dim=0) - counts


def _batch_ids(counts: Tensor, total: int) -> Tensor:
    return torch.repeat_interleave(counts, output_size=total)


def _offset_edges(edge_index: Tensor, edge_batch: Tensor, offsets: Tensor) -> Tensor:
    shifted = edge_index.clone().to(dtype=torch.long)
    add = offsets.to(device=shifted.device, dtype=torch.long)[edge_batch.to(device=shifted.device)]
    shifted[0] = shifted[0] + add
    shifted[1] = shifted[1] + add
    return shifted


def _time_values(value: Tensor | None, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    if value is None:
        return torch.zeros(batch_size, device=device, dtype=dtype)
    if isinstance(value, NestedTensor):
        value = value.values()
    tensor = torch.as_tensor(value, device=device)
    if tensor.numel() != batch_size:
        fail("value_invalid", RequestRef("time", str(tuple(tensor.shape))), expected=batch_size)
    return tensor.reshape(batch_size).to(dtype=dtype)


def _repeat_ligand_topology(
    graph: HeteroData,
    copies: int,
    positions: Tensor | None = None,
) -> HeteroData:
    r"""Repeat each target's ligand topology ``copies`` times with optional flattened pose positions."""
    if copies < 1:
        fail("value_invalid", RequestRef("copies", str(copies)), minimum=1)
    ligand = graph["ligand"]
    old_batch = ligand.batch.to(dtype=torch.long)
    device = old_batch.device
    batch_size = int(graph.num_graphs)
    counts = torch.bincount(old_batch, minlength=batch_size)
    starts = torch.cumsum(counts, dim=0) - counts
    new_counts = counts * copies
    new_starts = torch.cumsum(new_counts, dim=0) - new_counts
    order_parts: list[Tensor] = []
    for index in range(batch_size):
        block = torch.arange(int(counts[index].item()), device=device, dtype=torch.long) + starts[index]
        order_parts.append(block.repeat(copies))
    order = torch.cat(order_parts, dim=0) if order_parts else torch.empty(0, dtype=torch.long, device=device)
    old_num_nodes = int(ligand.x.shape[0])
    new_num_nodes = old_num_nodes * copies
    edge_store = graph["ligand", "lig_bond", "ligand"]
    old_edge_index = edge_store.edge_index.to(dtype=torch.long)
    old_edge_count = int(old_edge_index.shape[1])
    edge_target = (
        old_batch[old_edge_index[0].to(device=device)]
        if old_edge_count
        else torch.empty(0, dtype=torch.long, device=device)
    )
    edge_order_parts: list[Tensor] = []
    edge_index_parts: list[Tensor] = []
    for target in range(batch_size):
        selected = (
            torch.nonzero(edge_target == target, as_tuple=False).reshape(-1)
            if old_edge_count
            else torch.empty(0, dtype=torch.long, device=device)
        )
        for copy_index in range(copies):
            edge_order_parts.append(selected)
            if selected.numel():
                offset = new_starts[target] - starts[target] + copy_index * counts[target]
                edge_index_parts.append(old_edge_index[:, selected] + offset)
    edge_order = (
        torch.cat(edge_order_parts, dim=0) if edge_order_parts else torch.empty(0, dtype=torch.long, device=device)
    )
    new_edge_index = (
        torch.cat(edge_index_parts, dim=1) if edge_index_parts else torch.empty((2, 0), dtype=torch.long, device=device)
    )

    new_ligand = type(ligand)("ligand")
    for name, value in ligand.items():
        if name in {"x", "pos", "batch", "node_t", "edge_mask", "mask_rotate", "affinity_replicated", "batch_parallel"}:
            continue
        if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == old_num_nodes:
            setattr(new_ligand, name, value[order].clone())
        elif isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == old_edge_count:
            setattr(new_ligand, name, value[edge_order].clone())
        else:
            setattr(new_ligand, name, copy.deepcopy(value))
    new_ligand.x = ligand.x[order].clone()
    if positions is None:
        new_ligand.pos = ligand.pos[order].clone()
    else:
        if not isinstance(positions, Tensor) or tuple(positions.shape) != (new_num_nodes, 3):
            fail(
                "value_invalid",
                RequestRef("positions", str(tuple(getattr(positions, "shape", ())))),
                expected=(new_num_nodes, 3),
            )
        new_ligand.pos = positions.to(device=device, dtype=ligand.pos.dtype).clone()
    new_ligand.batch = old_batch[order].clone()
    new_ligand.node_t = {key: timing[order].clone() for key, timing in ligand.node_t.items()}
    if "edge_mask" in ligand:
        edge_mask = ligand.edge_mask
        if isinstance(edge_mask, Tensor) and edge_mask.ndim > 0 and edge_mask.shape[0] == old_edge_count:
            new_ligand.edge_mask = edge_mask[edge_order].clone()
        else:
            new_ligand.edge_mask = copy.deepcopy(edge_mask)
    if "mask_rotate" in ligand:
        mask_rotate = ligand.mask_rotate
        if isinstance(mask_rotate, list):
            new_ligand.mask_rotate = [copy.deepcopy(mask) for mask in mask_rotate for _ in range(copies)]
        elif isinstance(mask_rotate, NestedTensor):
            new_ligand.mask_rotate = NestedTensor(
                [item.clone() for item in mask_rotate.unbind(0) for _ in range(copies)],
                ragged_dims=mask_rotate.ragged_dims,
            )
        elif isinstance(mask_rotate, Tensor) and mask_rotate.ndim >= 1 and mask_rotate.shape[0] == batch_size:
            new_ligand.mask_rotate = mask_rotate.repeat_interleave(copies, dim=0).clone()
        else:
            new_ligand.mask_rotate = copy.deepcopy(mask_rotate)
    new_ligand.affinity_replicated = int(copies)

    new_edge_store = type(edge_store)(("ligand", "lig_bond", "ligand"))
    new_edge_store.edge_index = new_edge_index.to(device=device, dtype=torch.long)
    for name, value in edge_store.items():
        if name == "edge_index":
            continue
        if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == old_edge_count:
            setattr(new_edge_store, name, value[edge_order].clone())
        else:
            setattr(new_edge_store, name, copy.deepcopy(value))

    new_graph = copy.deepcopy(graph)
    new_graph["ligand"] = new_ligand
    new_graph["ligand", "lig_bond", "ligand"] = new_edge_store
    new_graph.num_graphs = batch_size
    return new_graph


def _packed_graph(inputs: DiffDockInput, *, confidence: bool = False) -> HeteroData:
    r"""Build one packed heterogeneous graph from canonical batch-first input fields."""
    values = _required_input_values(inputs)
    batch_size = _field_batch_size(values["receptor_positions"], "receptor_positions")
    if batch_size < 1:
        fail("value_invalid", RequestRef("data", "empty batch"))
    for name, value in values.items():
        if value is not None:
            size = _field_batch_size(value, name)
            if size != batch_size:
                fail("value_invalid", RequestRef(name, str(size)), expected_batch=batch_size)

    ligand_positions = _node_values(values["ligand_positions"], batch_size)
    receptor_positions = _node_values(values["receptor_positions"], batch_size)
    ligand_features = _node_values(values["ligand_features"], batch_size)
    if ligand_positions.ndim != 2 or receptor_positions.ndim != 2 or ligand_features.ndim != 2:
        fail(
            "value_invalid",
            RequestRef("data", "graph feature shapes"),
            expected="dense node arrays with shape (N, C)",
        )
    device = ligand_positions.device
    dtype = ligand_positions.dtype
    ligand_counts = _node_counts(values["ligand_positions"], batch_size).to(device=device)
    receptor_counts = _node_counts(values["receptor_positions"], batch_size).to(device=device)
    ligand_offsets = _node_offsets(ligand_counts)
    receptor_offsets = _node_offsets(receptor_counts)
    ligand_batch = _batch_ids(ligand_counts, ligand_positions.shape[0])
    receptor_batch = _batch_ids(receptor_counts, receptor_positions.shape[0])

    receptor_tokens = _node_values(values["receptor_tokens"], batch_size)
    if receptor_tokens.ndim == 1:
        receptor_tokens = receptor_tokens.unsqueeze(-1)
    receptor_embeddings = _node_values(values["receptor_embeddings"], batch_size)
    if receptor_embeddings.ndim == 1:
        receptor_embeddings = receptor_embeddings.unsqueeze(-1)
    if confidence:
        confidence_embeddings = values["confidence_receptor_embeddings"]
        if confidence_embeddings is None:
            confidence_embeddings = values["receptor_embeddings"]
        if confidence_embeddings is None:
            fail(
                "value_invalid",
                RequestRef("confidence_receptor_embeddings", "None"),
                reason="required confidence field is missing",
            )
        embeddings = _node_values(confidence_embeddings, batch_size)
        required = (
            values["confidence_receptor_atom_features"],
            values["confidence_receptor_atom_positions"],
            values["confidence_receptor_atom_edge_index"],
            values["confidence_atom_receptor_edge_index"],
        )
        if any(value is None for value in required):
            fail("value_invalid", RequestRef("data", "missing confidence features"))
    else:
        embeddings = receptor_embeddings
    if embeddings.ndim == 1:
        embeddings = embeddings.unsqueeze(-1)
    receptor_x = receptor_tokens.to(device=device, dtype=dtype)
    if embeddings.shape[1] > 0:
        receptor_x = torch.cat([receptor_x, embeddings.to(device=device, dtype=dtype)], dim=1)

    receptor_edges = _edge_values(values["receptor_edge_index"], batch_size)
    receptor_edge_counts = _edge_counts(values["receptor_edge_index"], batch_size).to(device=device)
    receptor_edge_batch = _batch_ids(receptor_edge_counts, receptor_edges.shape[1])
    ligand_bond_edges = _edge_values(values["ligand_bond_edge_index"], batch_size)
    ligand_bond_counts = _edge_counts(values["ligand_bond_edge_index"], batch_size).to(device=device)
    ligand_bond_batch = _batch_ids(ligand_bond_counts, ligand_bond_edges.shape[1])
    ligand_bond_features = _node_values(values["ligand_bond_features"], batch_size)
    ligand_rotatable_mask = _node_values(values["ligand_rotatable_bond_mask"], batch_size)
    if (
        receptor_edges.ndim != 2
        or ligand_bond_edges.ndim != 2
        or ligand_bond_features.ndim != 2
        or ligand_rotatable_mask.ndim != 1
    ):
        fail(
            "value_invalid",
            RequestRef("data", "graph edge shapes"),
            expected="dense edge arrays with shape (2, E), (E, C), and (E,)",
        )

    graph = HeteroData()
    graph["receptor"].x = receptor_x
    graph["receptor"].pos = receptor_positions.to(device=device, dtype=dtype).clone()
    graph["receptor"].batch = receptor_batch
    graph["receptor", "rec_contact", "receptor"].edge_index = _offset_edges(
        receptor_edges, receptor_edge_batch, receptor_offsets
    ).to(device=device, dtype=torch.long)
    if values["receptor_side_chain_vecs"] is not None:
        side_chain = _node_values(values["receptor_side_chain_vecs"], batch_size)
        if side_chain.shape[0] != receptor_x.shape[0]:
            fail(
                "value_invalid",
                RequestRef("receptor_side_chain_vecs", str(tuple(side_chain.shape))),
                expected=receptor_x.shape[0],
            )
        graph["receptor"].side_chain_vecs = side_chain.to(device=device, dtype=dtype).clone()

    graph["ligand"].x = ligand_features.to(device=device, dtype=dtype).clone()
    graph["ligand"].pos = ligand_positions.to(device=device, dtype=dtype).clone()
    graph["ligand"].batch = ligand_batch
    graph["ligand"].edge_mask = ligand_rotatable_mask.to(device=device).bool()
    graph["ligand"].atom_index = (
        _node_values(values["ligand_atom_index"], batch_size).to(device=device, dtype=torch.long).clone()
    )
    graph["ligand"].atom_mask = _node_values(values["ligand_atom_mask"], batch_size).to(device=device).bool().clone()
    torsion_masks = values["ligand_torsion_masks"]
    if torsion_masks.ndim != 3 or torsion_masks.shape[0] != batch_size:
        fail(
            "value_invalid",
            RequestRef("ligand_torsion_masks", str(tuple(torsion_masks.shape))),
            expected=(batch_size, "T", "L"),
        )
    rows = _node_counts(torsion_masks, batch_size).to(device=device)
    selected = torch.zeros_like(rows).scatter_add_(0, ligand_bond_batch, graph["ligand"].edge_mask.long())
    if torch.compiler.is_compiling():
        torch._assert_async((rows == selected).all(), "torsion mask rows must match the rotatable bonds in each graph")
    elif not (rows.is_cuda and torch.cuda.is_current_stream_capturing()) and not bool((rows == selected).all()):
        fail(
            "value_invalid",
            RequestRef("ligand_torsion_masks", str(rows.tolist())),
            expected=selected.tolist(),
            reason="torsion mask rows must match the rotatable bonds in each graph",
        )
    graph["ligand"].mask_rotate = torsion_masks.to(device=device).clone()
    graph["ligand", "lig_bond", "ligand"].edge_index = _offset_edges(
        ligand_bond_edges, ligand_bond_batch, ligand_offsets
    ).to(device=device, dtype=torch.long)
    graph["ligand", "lig_bond", "ligand"].edge_attr = ligand_bond_features.to(device=device, dtype=dtype).clone()

    if confidence:
        atom_features = _node_values(cast(Tensor, values["confidence_receptor_atom_features"]), batch_size)
        atom_positions = _node_values(cast(Tensor, values["confidence_receptor_atom_positions"]), batch_size)
        atom_counts = _node_counts(cast(Tensor, values["confidence_receptor_atom_features"]), batch_size).to(
            device=device
        )
        atom_offsets = _node_offsets(atom_counts)
        atom_batch = _batch_ids(atom_counts, atom_features.shape[0])
        atom_edges = _edge_values(cast(Tensor, values["confidence_receptor_atom_edge_index"]), batch_size)
        atom_edge_counts = _edge_counts(cast(Tensor, values["confidence_receptor_atom_edge_index"]), batch_size).to(
            device=device
        )
        atom_edge_batch = _batch_ids(atom_edge_counts, atom_edges.shape[1])
        atom_receptor_edges = _edge_values(cast(Tensor, values["confidence_atom_receptor_edge_index"]), batch_size)
        atom_receptor_counts = _edge_counts(cast(Tensor, values["confidence_atom_receptor_edge_index"]), batch_size).to(
            device=device
        )
        atom_receptor_batch = _batch_ids(atom_receptor_counts, atom_receptor_edges.shape[1])
        graph["atom"].x = atom_features.to(device=device, dtype=dtype).clone()
        graph["atom"].pos = atom_positions.to(device=device, dtype=dtype).clone()
        graph["atom"].batch = atom_batch
        if values["confidence_receptor_atom_index"] is not None:
            atom_index = _node_values(cast(Tensor, values["confidence_receptor_atom_index"]), batch_size)
            graph["atom"].atom_index = atom_index.to(device=device, dtype=torch.long).clone()
        graph["atom", "atom_contact", "atom"].edge_index = _offset_edges(atom_edges, atom_edge_batch, atom_offsets).to(
            device=device, dtype=torch.long
        )
        shifted_ar = atom_receptor_edges.clone().to(dtype=torch.long)
        shifted_ar[0] = shifted_ar[0] + atom_offsets.to(device=device)[atom_receptor_batch]
        shifted_ar[1] = shifted_ar[1] + receptor_offsets.to(device=device)[atom_receptor_batch]
        graph["atom", "atom_rec_contact", "receptor"].edge_index = shifted_ar.to(device=device)

    translation_time = _time_values(values["translation_time"], batch_size, device, dtype)
    rotation_time = _time_values(values["rotation_time"], batch_size, device, dtype)
    torsion_time = _time_values(values["torsion_time"], batch_size, device, dtype)
    graph.complex_t = {"tr": translation_time, "rot": rotation_time, "tor": torsion_time}
    graph["receptor"].node_t = {
        "tr": translation_time[receptor_batch],
        "rot": rotation_time[receptor_batch],
        "tor": torsion_time[receptor_batch],
    }
    graph["ligand"].node_t = {
        "tr": translation_time[ligand_batch],
        "rot": rotation_time[ligand_batch],
        "tor": torsion_time[ligand_batch],
    }
    if confidence:
        atom_batch = graph["atom"].batch
        graph["atom"].node_t = {
            "tr": translation_time[atom_batch],
            "rot": rotation_time[atom_batch],
            "tor": torsion_time[atom_batch],
        }
    center = values["reference_center"]
    if isinstance(center, NestedTensor):
        center = center.values()
    center_tensor = torch.as_tensor(center, device=device)
    if center_tensor.numel() != batch_size * 3:
        fail(
            "value_invalid",
            RequestRef("reference_center", str(tuple(center_tensor.shape))),
            expected=(batch_size, 3),
        )
    graph.original_center = center_tensor.reshape(batch_size, 3).to(dtype=dtype).clone()
    graph.num_graphs = batch_size
    graph.success = True
    return graph


def _unbatch_graph(graph: HeteroData) -> list[HeteroData]:
    r"""Split one packed graph back into per-target graphs for sampling."""
    batch_size = int(graph.num_graphs)
    if batch_size <= 0:
        fail("value_invalid", RequestRef("data", "empty graph batch"))
    if batch_size == 1:
        item = copy.deepcopy(graph)
        item.num_graphs = 1
        return [item]
    center = graph.original_center
    items: list[HeteroData] = []
    for index in range(batch_size):
        item = HeteroData()
        item.num_graphs = 1
        item.success = True
        maps: dict[str, Tensor] = {}
        for node_type in graph.node_types:
            source = graph[node_type]
            store = item[node_type]
            if "batch" not in source or not isinstance(source.batch, Tensor):
                for name, value in source.items():
                    setattr(store, name, value.clone() if isinstance(value, Tensor) else copy.deepcopy(value))
                device = next(
                    (value.device for _, value in source.items() if isinstance(value, Tensor)),
                    torch.device("cpu"),
                )
                maps[node_type] = torch.zeros(source.num_nodes, dtype=torch.long, device=device)
                continue
            mask = source.batch.to(dtype=torch.long) == index
            indices = torch.nonzero(mask, as_tuple=False).reshape(-1)
            mapping = torch.full((source.num_nodes,), -1, dtype=torch.long, device=source.batch.device)
            mapping[indices] = torch.arange(len(indices), dtype=torch.long, device=source.batch.device)
            maps[node_type] = mapping
            for name, value in source.items():
                if name == "batch":
                    store.batch = torch.zeros(len(indices), dtype=torch.long, device=value.device)
                elif name == "node_t":
                    store.node_t = {key: timing[indices].clone() for key, timing in value.items()}
                elif name == "mask_rotate" and (
                    isinstance(value, list) or isinstance(value, Tensor) and value.ndim == 3
                ):
                    store.mask_rotate = copy.deepcopy(value[index])
                elif isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == source.num_nodes:
                    setattr(store, name, value[indices].clone())
                elif isinstance(value, Tensor) and value.ndim > 0:
                    sliced = False
                    for edge_key in graph.edge_types:
                        if edge_key[0] != node_type or edge_key[2] != node_type:
                            continue
                        edge_index = graph[edge_key].edge_index.to(dtype=torch.long)
                        if edge_index.shape[1] == value.shape[0]:
                            edge_target = graph[node_type].batch[edge_index[0]].to(dtype=torch.long)
                            keep = edge_target == index
                            setattr(store, name, value[keep].clone())
                            sliced = True
                            break
                    if not sliced:
                        setattr(store, name, copy.deepcopy(value))
                else:
                    setattr(store, name, copy.deepcopy(value))
        for edge_type in graph.edge_types:
            source = graph[edge_type]
            store = item[edge_type]
            src_name, _, dst_name = edge_type
            edge_index = source.edge_index.to(dtype=torch.long)
            mapped_src = maps.get(src_name, torch.arange(edge_index.shape[1], dtype=torch.long))[edge_index[0]]
            mapped_dst = maps.get(dst_name, torch.arange(edge_index.shape[1], dtype=torch.long))[edge_index[1]]
            keep = (mapped_src >= 0) & (mapped_dst >= 0)
            store.edge_index = torch.stack([mapped_src[keep], mapped_dst[keep]], dim=0)
            for name, value in source.items():
                if name == "edge_index":
                    continue
                if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == edge_index.shape[1]:
                    setattr(store, name, value[keep].clone())
                else:
                    setattr(store, name, copy.deepcopy(value))
        item.complex_t = {key: value[index : index + 1].clone() for key, value in graph.complex_t.items()}
        item.original_center = (
            center[index : index + 1].clone() if isinstance(center, Tensor) and center.ndim > 0 else center
        )
        items.append(item)
    return items


@tensorclass
class DiffDockStructureTarget:
    r"""
    Canonical structure truth for DiffDock-L training.

    ``B`` is batch size and ``A_system`` is the number of canonical system atoms.

    Attributes:
        coordinates: Canonical atom coordinates with shape ``(B, A_system, 3)`` in angstroms.
        coordinate_mask: Resolved-coordinate mask with shape ``(B, A_system)``.
    """

    coordinates: Tensor
    coordinate_mask: Tensor


@tensorclass
class DiffDockInput:
    r"""
    Input tensors for DiffDock-L.

    Prepared inputs use an empty tensorclass batch size and leading batch axis ``B``. Dense
    single-complex preparations have ``B = 1``. The shared training collator batches preparations
    by concatenating static fields and converting variable-extent fields to
    ``danling.tensors.NestedTensor`` on the ragged axes declared below.

    Attributes:
        receptor_tokens: Receptor residue token class indices ``[B, R, 1]``.
        receptor_embeddings: Receptor residue feature matrix ``[B, R, D]``; width zero disables features.
        receptor_positions: Receptor residue coordinates ``[B, R, 3]`` in the centered complex frame.
        receptor_edge_index: Receptor residue neighbour graph ``[B, 2, E]``.
        ligand_features: Ligand atom categorical features ``[B, L, 16]``.
        ligand_positions: Ligand atom coordinates ``[B, L, 3]`` in the centered complex frame.
        ligand_atom_index: Canonical target atom index for each ligand atom ``[B, L]``.
        ligand_atom_mask: Valid ligand atom rows ``[B, L]``.
        ligand_bond_edge_index: Ligand bond graph ``[B, 2, Eb]``.
        ligand_bond_features: Ligand bond type one-hot features ``[B, Eb, 4]``.
        ligand_rotatable_bond_mask: Mask selecting rotatable ligand bond edges ``[B, Eb]``.
        ligand_torsion_masks: Per-rotatable-bond atom masks ``[B, T, L]``.
        reference_center: Translation removed from the receptor frame ``[B, 3]``.
        receptor_side_chain_vecs: Optional receptor backbone and chi-angle targets ``[B, R, 10]``.
        confidence_receptor_embeddings: Confidence residue feature matrix ``[B, R, D_conf]``.
        confidence_receptor_atom_features: All-atom receptor features ``[B, A, 4]``.
        confidence_receptor_atom_positions: All-atom receptor coordinates ``[B, A, 3]``.
        confidence_receptor_atom_edge_index: All-atom receptor neighbour graph ``[B, 2, Ea]``.
        confidence_atom_receptor_edge_index: All-atom atom-to-residue mapping ``[B, 2, A]``.
        confidence_receptor_atom_index: Canonical target atom index for each all-atom receptor atom ``[B, A]``.
        translation_time: Translation diffusion time ``[B]``.
        rotation_time: Rotation diffusion time ``[B]``.
        torsion_time: Torsion diffusion time ``[B]``.
        esm_tokens: Canonical protein sequences when embeddings were not supplied.
        esm_mask: Valid residues and boundary tokens of each ESM sequence.
        token_to_esm_residue: Flattened ESM residue index for each receptor residue.
        token_has_esm: Which receptor residues receive a protein embedding.
    """

    receptor_tokens: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    receptor_embeddings: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    receptor_positions: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    receptor_edge_index: Tensor | NestedTensor = field(metadata={"ragged_dims": (1,)})
    ligand_features: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    ligand_positions: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    ligand_atom_index: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    ligand_atom_mask: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    ligand_bond_edge_index: Tensor | NestedTensor = field(metadata={"ragged_dims": (1,)})
    ligand_bond_features: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    ligand_rotatable_bond_mask: Tensor | NestedTensor = field(metadata={"ragged_dims": (0,)})
    ligand_torsion_masks: Tensor | NestedTensor = field(metadata={"ragged_dims": (0, 1)})
    reference_center: Tensor = field(metadata={"ragged_dims": ()})
    receptor_side_chain_vecs: Tensor | NestedTensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    confidence_receptor_embeddings: Tensor | NestedTensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    confidence_receptor_atom_features: Tensor | NestedTensor | None = field(
        default=None, metadata={"ragged_dims": (0,)}
    )
    confidence_receptor_atom_positions: Tensor | NestedTensor | None = field(
        default=None, metadata={"ragged_dims": (0,)}
    )
    confidence_receptor_atom_edge_index: Tensor | NestedTensor | None = field(
        default=None, metadata={"ragged_dims": (1,)}
    )
    confidence_atom_receptor_edge_index: Tensor | NestedTensor | None = field(
        default=None, metadata={"ragged_dims": (1,)}
    )
    confidence_receptor_atom_index: Tensor | NestedTensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    translation_time: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    rotation_time: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    torsion_time: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    esm_tokens: OptionalTensor = field(default=None, metadata={"ragged_dims": (0, 1)})
    esm_mask: OptionalTensor = field(default=None, metadata={"ragged_dims": (0, 1)})
    token_to_esm_residue: OptionalTensor = field(default=None, metadata={"ragged_dims": (0,)})
    token_has_esm: OptionalTensor = field(default=None, metadata={"ragged_dims": (0,)})


_INPUT_FIELDS = tuple(
    (item.name, item.default is MISSING and item.default_factory is MISSING)
    for item in fields(DiffDockInput)  # type: ignore[arg-type]
)


class DiffDockOutput(TensorCollection):
    r"""
    Score predictions for one dense complex or a nested ragged batch.

    All fields carry a leading batch axis ``B`` (``B = 1`` for a dense single-complex input).
    ``translation_scores`` and ``rotation_scores`` are dense ``(B, 3)``. For a dense input
    ``torsion_scores`` is ``(B, T)`` and optional ``sidechain_scores`` is ``(B, R, 10)``.
    For a nested ragged batch ``torsion_scores`` and optional ``sidechain_scores`` are
    batch-leading ``NestedTensor`` fields retaining per-target rotatable-bond and residue axes.
    """

    translation_scores: Tensor
    rotation_scores: Tensor
    torsion_scores: Tensor | NestedTensor
    sidechain_scores: OptionalTensor


class DiffDockConfidenceOutput(TensorCollection):
    r"""
    Confidence and optional affinity predictions.

    ``confidence_scores`` has shape ``(B, C)`` (or ``(B,)`` when ``C = 1``); with parallel
    affinity samples it has shape ``(B, P)`` for the ``P`` parallel ligand samples per target.
    Optional ``affinity_scores`` has shape ``(B,)`` when affinity prediction is enabled.
    """

    confidence_scores: Tensor
    affinity_scores: OptionalTensor


class DiffDockTrainingOutput(TensorCollection):
    r"""
    Score-matching training predictions and their denoising targets.

    Translation and rotation fields have shape ``(B, 3)``. Torsion fields follow the
    rotatable-bond axis ``T``: dense ``(B, T)`` for a single dense input or a batch-leading
    ``NestedTensor`` of per-target ``(T_i,)`` values for a ragged batch. Noise scales are
    per-target for translation and rotation and per-rotatable-bond for torsion.
    ``resolved_atom_mask`` preserves the gathered per-ligand-atom target resolution mask;
    unresolved atoms are removed from the score graph and torsion edges before scoring.
    """

    translation_scores: Tensor
    rotation_scores: Tensor
    torsion_scores: Tensor | NestedTensor
    sidechain_scores: OptionalTensor
    target_translation_scores: Tensor
    target_rotation_scores: Tensor
    target_torsion_scores: Tensor | NestedTensor
    translation_sigma: Tensor
    rotation_sigma: Tensor
    torsion_sigma: Tensor | NestedTensor
    resolved_atom_mask: Tensor | NestedTensor


class DiffDockSamplingOutput(TensorCollection):
    r"""
    Reverse-diffusion ligand poses and optional confidence scores.

    All fields carry a leading batch axis ``B`` (``B = 1`` for a dense single-complex input)
    followed by the sample axis ``S``. For a dense input ``ligand_positions`` has shape
    ``(B, S, L, 3)`` on the active device and model dtype. For a nested ragged batch,
    ``ligand_positions`` is a batch-leading ``NestedTensor`` with elements ``(S, L_i, 3)``.
    Optional ``confidence_scores`` has shape ``(B, S, C)`` on the active device and dtype.
    Optional ``affinity_scores`` has shape ``(B, G)`` when affinity prediction is enabled:
    one aggregate affinity per exact parallel group of ``P`` sampled poses (``G = S`` for
    ``P = 1`` and ``G = floor(S / P)`` for parallel affinity, requiring ``S >= P``). Each
    parallel group packs complete replicated ligand copies with the corresponding sampled pose
    coordinates; trailing poses when ``S`` is not divisible by ``P`` receive confidence only.
    """

    ligand_positions: Tensor | NestedTensor
    confidence_scores: OptionalTensor
    affinity_scores: OptionalTensor
