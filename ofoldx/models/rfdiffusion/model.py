# flake8: noqa: E501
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

r"""PyTorch RFdiffusion model."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import field
from functools import cache, partial
from operator import attrgetter
from operator import index as integer_index
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, NotRequired, TypeAlias, cast

import numpy as np
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, einsum, nn

from ...chemistry import profile as chemistry_profile
from ...chemistry.profile import INIT_CRDS
from ...data.tokenization import STANDARD_AMINO_ACID_TOKEN_IDS, TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions import banded_pair_mask, radial_basis, weighted_mean
from ...functions.batch import flatten_batch, repeat_batch
from ...functions.chemistry import angle_features, dihedral_features, make_frame
from ...functions.diffusion.ddpm import ddpm_forward_step, ddpm_posterior
from ...functions.diffusion.igso3 import (
    so3_exp_map,
    so3_log_map,
    so3_project_to_rotation,
)
from ...functions.diffusion.sampling import draw_normal
from ...functions.geometry import (
    apply_rigid_transform,
    dihedral_angle,
    kabsch_transform,
    proper_svd_rotation,
    quaternion_to_rotation,
    rotation_from_two_vectors,
    virtual_beta_carbon,
)
from ...functions.neighbors import make_full_graph, make_topk_graph, pair_token_indices
from ...functions.residue.protein import build_all_atom, resolve_source_sequence, rigid_from_3_points
from ...metrics import categorical_expectation
from ...modules.attention import (
    AxialMsaRowAttentionWithBias,
    GatedMultiheadAttentionProjection,
    LengthNormalizedBiasedAxialAttention,
    MultiheadAttention,
    MultiheadAttentionProjection,
)
from ...modules.attention.msa import MsaColumnAttention, MsaColumnGlobalAttention
from ...modules.dropout import StructuredDropout
from ...modules.feedforward import FeedForward
from ...modules.init import lecun_normal_
from ...modules.msa import OuterProductMean
from ...modules.normalization import LayerNorm
from ...modules.se3 import Se3Transformer
from ...modules.transition import FeedForwardTransition
from ...reference.igso3 import calculate_igso3
from ..base import Model
from ..processing import (
    project_model_coordinates,
    project_model_features,
)
from ..tensors import TensorCollection
from .config import (
    _NUM_IGSO3_OMEGA,
    _NUM_IGSO3_SIGMA,
    RfDiffusionConfig,
    RfDiffusionPairwiseGeometryConfig,
    RfDiffusionPreprocessConfig,
    RfDiffusionSe3Config,
)


class RfDiffusionModel(Model):
    r"""
    Generate protein backbones with RFdiffusion.

    Training ``forward`` accepts [`RfDiffusionInput`][] and returns [`RfDiffusionOutput`][].
    Sampling returns [`RfDiffusionSamplingOutput`][].
    [`RfDiffusionPipeline`][ofoldx.models.rfdiffusion.RfDiffusionPipeline] prepares inputs and
    decodes sampling tensors into public design results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Reverse sampling requires at least 15 diffusion steps because the translation-noise schedule is
        defined over a minimum of 15 timesteps. Converted IGSO(3) lookup-table buffers preserve their
        source tensor dtypes and values; the released table is stored as float64 buffers.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rfdiffusion import RfDiffusionConfig, RfDiffusionModel
        >>> with torch.device("meta"):
        ...     model = RfDiffusionModel(RfDiffusionConfig())
        >>> model.training
        True
    """

    config_class = RfDiffusionConfig
    config: RfDiffusionConfig
    igso3_cdf: Tensor
    igso3_score_norm: Tensor
    igso3_exp_score_norms: Tensor
    igso3_discrete_omega: Tensor
    igso3_discrete_sigma: Tensor
    igso3_schedule_present: Tensor

    def __init__(self, config: RfDiffusionConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        denoiser, diffuser, preprocess = config.denoiser, config.diffuser, config.preprocess
        self.denoiser = RfDiffusionDenoiser(
            num_extra_blocks=denoiser.num_extra_blocks,
            num_main_blocks=denoiser.num_main_blocks,
            num_refinement_blocks=denoiser.num_refinement_blocks,
            msa_size=denoiser.msa_size,
            full_msa_size=denoiser.full_msa_size,
            pair_size=denoiser.pair_size,
            template_size=denoiser.template_size,
            num_msa_attention_heads=denoiser.num_msa_attention_heads,
            num_pair_attention_heads=denoiser.num_pair_attention_heads,
            num_template_attention_heads=denoiser.num_template_attention_heads,
            hidden_size=denoiser.hidden_size,
            template_hidden_size=denoiser.template_hidden_size,
            dropout=denoiser.dropout,
            template_single_feature_size=preprocess.template_single_feature_size,
            template_pair_feature_size=preprocess.template_pair_feature_size,
            freeze_track_motif=denoiser.freeze_track_motif,
            encoder_se3=denoiser.encoder_se3,
            refinement_se3=denoiser.refinement_se3,
            pairwise_geometry=denoiser.pairwise_geometry,
            num_template_blocks=denoiser.num_template_blocks,
            extra_msa_attention_head_size=denoiser.extra_msa_attention_head_size,
            refinement_neighbors=denoiser.refinement_neighbors,
            torsion_hidden_size=denoiser.torsion_hidden_size,
            num_plddt_bins=denoiser.num_plddt_bins,
        )
        self.num_timesteps = diffuser.num_timesteps
        self.sidechain_input = preprocess.sidechain_input
        self.structure_self_conditioning = preprocess.structure_self_conditioning
        self._hotspot_input, self._secondary_structure_input, self._block_adjacency_input = _preprocess_feature_flags(
            preprocess
        )
        self.atom14_reconstruction = RfDiffusionAtom14Reconstruction()
        self.register_buffer(
            "igso3_cdf",
            torch.zeros((diffuser.num_sigma, diffuser.num_omega)),
            persistent=True,
        )
        self.register_buffer(
            "igso3_score_norm",
            torch.zeros((diffuser.num_sigma, diffuser.num_omega)),
            persistent=True,
        )
        self.register_buffer(
            "igso3_exp_score_norms",
            torch.zeros(diffuser.num_sigma),
            persistent=True,
        )
        self.register_buffer(
            "igso3_discrete_omega",
            torch.zeros(diffuser.num_omega),
            persistent=True,
        )
        self.register_buffer(
            "igso3_discrete_sigma",
            torch.zeros(diffuser.num_sigma),
            persistent=True,
        )
        self.register_buffer(
            "igso3_schedule_present",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize all RFdiffusion parameters in their module construction order."""
        _initialize_parameters(self.denoiser)

    def forward(
        self,
        input: RfDiffusionInput,
        target: RfDiffusionStructureTarget | None = None,
        *,
        previous_single: Tensor | None = None,
        previous_pair: Tensor | None = None,
        previous_state: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionOutput:
        r"""
        Run one differentiable RFdiffusion denoising pass.

        ``B`` is batch size, ``N`` is residue count, and ``T`` is the number of
        structure-update blocks.

        When ``target`` is provided, ``forward`` runs in single-step DDPM training mode
        (paper-based training objective from Watson et al. 2023; upstream did not release
        training scripts): it samples a random diffusion timestep :math:`t \in \{1, \ldots, T\}`,
        corrupts unmasked residue frames and translations while keeping fixed motif residues
        intact, and runs one denoising pass on a shallow clone of ``input``.

        Args:
            input: Processed input containing noisy atom coordinates with shape ``(B, N, A, 3)`` in angstroms.
                Dense batches carry a leading batch axis; variable-length batches use ``NestedTensor`` residue
                fields and return matching nested output fields.
            target: Optional clean coordinate and token truth activating training-time forward noising.
            previous_single: Recycled single representation with shape
                ``(B, N, C_single)``, or `None` to start from zeros.
            previous_pair: Recycled pair representation with shape
                ``(B, N, N, C_pair)``, or `None` to start from zeros.
            previous_state: Recycled structure-state representation with shape
                ``(B, N, C_state)``, or `None` to start from zeros.
            generator: Optional random generator used when sampling training timesteps and noise.

        Returns:
            An [`RfDiffusionOutput`][] containing final backbone coordinates with shape
                ``(B, N, 3, 3)``, residue and pair representations, sequence and confidence
                logits, and batch-first structure trajectories with shape ``(B, T, N, ...)``.
        """
        if target is not None:
            input = self._corrupt_for_training(input, target, generator=generator)
        if isinstance(input.noisy_coordinate_mask, NestedTensor):
            backbone_available = input.noisy_coordinate_mask.values()[..., :3].all()
        else:
            backbone_available = input.noisy_coordinate_mask[..., :3].all()
        if torch.compiler.is_compiling():
            torch._assert_async(backbone_available, "RFdiffusion forward requires a complete noisy backbone")
        elif not bool(backbone_available):
            fail("value_invalid", RequestRef("noisy_coordinate_mask", "incomplete N/CA/C"))
        recycle = (previous_single, previous_pair, previous_state)
        if any(value is None for value in recycle) and not all(value is None for value in recycle):
            fail("value_invalid", RequestRef("previous_state", "partial recycle state"))

        (
            latent_msa,
            full_msa,
            template_single_features,
            template_pair_features,
            template_coordinates,
            template_torsion_features,
            template_coordinate_mask,
        ) = self._features(input)
        denoiser_output = self.denoiser(
            latent_msa,
            full_msa,
            input.residue_type_features,
            input.noisy_coordinates,
            input.residue_index,
            template_single_features=template_single_features,
            template_pair_features=template_pair_features,
            template_coordinates=template_coordinates,
            template_torsion_features=template_torsion_features,
            coordinate_mask=input.noisy_coordinate_mask,
            template_coordinate_mask=template_coordinate_mask,
            previous_msa=previous_single,
            previous_pair=previous_pair,
            previous_state=previous_state,
            fixed_structure_mask=input.motif_mask,
            cyclic_mask=input.cyclic_mask,
        )
        geometry_logits = denoiser_output.geometry_logits
        is_nested = isinstance(input.noisy_coordinates, NestedTensor)
        batched_output = RfDiffusionOutput(
            single=denoiser_output.single,
            pair=denoiser_output.pair,
            backbone_coordinates=denoiser_output.backbone_coordinates,
            state=denoiser_output.state,
            torsion_angles=denoiser_output.torsion_angles,
            sequence_logits=denoiser_output.sequence_logits,
            plddt_fraction=denoiser_output.plddt_fraction,
            distance_logits=(
                geometry_logits.distance_logits if is_nested else geometry_logits.distance_logits.movedim(1, -1)
            ),
            omega_logits=(geometry_logits.omega_logits if is_nested else geometry_logits.omega_logits.movedim(1, -1)),
            theta_logits=(geometry_logits.theta_logits if is_nested else geometry_logits.theta_logits.movedim(1, -1)),
            phi_logits=(geometry_logits.phi_logits if is_nested else geometry_logits.phi_logits.movedim(1, -1)),
            plddt_logits=(denoiser_output.plddt_logits if is_nested else denoiser_output.plddt_logits.movedim(1, -1)),
            resolved_log_odds=denoiser_output.resolved_log_odds,
            backbone_trajectory=denoiser_output.backbone_trajectory,
            torsion_trajectory=denoiser_output.torsion_trajectory,
            batch_size=[input.residue_type_features.shape[0]],
        )
        return batched_output

    def _corrupt_for_training(
        self,
        input: RfDiffusionInput,
        target: RfDiffusionStructureTarget,
        *,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionInput:
        r"""Sample random timestep ``t`` in ``{1, ..., T}`` and forward-noise unmasked residues."""
        device = input.noisy_coordinates.device
        dtype = input.noisy_coordinates.dtype
        batch_size = int(input.residue_type_features.shape[0])
        num_steps = max(int(self.num_timesteps), 1)
        timesteps = torch.randint(1, num_steps + 1, (batch_size,), device=device, dtype=torch.long, generator=generator)

        def noise_tokens(clean: Tensor, mask: Tensor, motif: Tensor, t_val: Tensor) -> Tensor:
            with torch.autocast(device_type=device.type, enabled=False):
                c = clean.to(device=device, dtype=torch.float32)  # (N, 14, 3)
                m = motif.to(device=device).bool()
                diff = ~m
                frac = t_val.to(torch.float32) / float(num_steps)
                # Compute residue frames and apply Euclidean + SO(3) axis-angle corruption.
                n_pt, ca_pt, c_pt = c[:, 0], c[:, 1], c[:, 2]
                e1 = c_pt - ca_pt
                e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                v2 = n_pt - ca_pt
                e2 = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
                e2 = e2 / e2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                e3 = torch.cross(e1, e2, dim=-1)
                rot = torch.stack((e1, e2, e3), dim=-1)  # (N, 3, 3)
                finite_rot = torch.isfinite(rot).all(dim=(-1, -2)) & (torch.linalg.det(rot).abs() > 0.5)
                eye = torch.eye(3, device=device, dtype=torch.float32).expand_as(rot)
                rot = torch.where(finite_rot[:, None, None], rot, eye)
                omega = torch.randn((c.shape[0], 3), device=device, dtype=torch.float32, generator=generator) * frac
                rot_noise = so3_exp_map(omega)
                trans_noise = torch.randn((c.shape[0], 3), device=device, dtype=torch.float32, generator=generator) * (
                    frac * 5.0
                )
                local = torch.einsum("nji,naj->nai", rot, c - ca_pt[:, None, :])
                rotated = torch.einsum("nij,naj->nai", rot @ rot_noise, local) + (ca_pt + trans_noise)[:, None, :]
                out = torch.where(diff[:, None, None], rotated, c)
                return torch.where(mask.to(device=device).bool().unsqueeze(-1), out, torch.zeros_like(out))

        noisy_coords = _apply_token_noise(
            noise_tokens, target.coordinates, input.noisy_coordinate_mask, input.motif_mask, timesteps
        ).to(dtype=dtype)
        cloned = input.clone(recurse=False)  # type: ignore[attr-defined]
        cloned.noisy_coordinates = noisy_coords
        cloned.timestep = timesteps.to(dtype=input.timestep.dtype)
        return cloned

    @torch.no_grad()
    def sample(
        self,
        input: RfDiffusionInput,
        *,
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
        generator: torch.Generator | None = None,
    ) -> RfDiffusionSamplingOutput:
        r"""
        Sample raw RFdiffusion backbones on the processed model axes.

        ``self_conditioning`` feeds the preceding predicted-clean backbone into
        the next denoising step. ``symmetric_self_conditioning`` first projects
        that backbone through the declared point group. Dense inputs batch along
        ``B``; ragged ``NestedTensor`` inputs retain one ragged residue axis and
        return nested outputs with the same batch order.

        Args:
            input: Processed candidate input, or a ragged ``NestedTensor`` input batch.
            num_sampling_steps: Number of reverse-diffusion steps. ``None`` uses the model configuration.
            final_step: Timestep sampling stops at.
            partial_steps: Number of partial-diffusion steps when diffusing an existing structure.
            noise_scale_ca: Translation-noise scale.
            final_noise_scale_ca: Translation-noise scale at the final step under ``ca_noise_schedule``.
            ca_noise_schedule: Schedule interpolating between initial and final translation-noise scales.
            noise_scale_frame: Rotation-noise scale.
            final_noise_scale_frame: Rotation-noise scale at the final step under ``frame_noise_schedule``.
            frame_noise_schedule: Schedule interpolating between initial and final rotation-noise scales.
            align_motif: Whether each step aligns the predicted structure onto the fixed motif.
            self_conditioning: Whether the preceding predicted-clean backbone conditions the next step.
            symmetric_self_conditioning: Whether self-conditioning first projects through the point group.
            return_trajectory: Whether to retain per-step trajectory coordinates and pLDDT fractions.
            symmetry_recenter: Whether symmetric copies are recentered each step.
            symmetry_radius_angstrom: Radial offset applied to recentered symmetric copies.
            guidance_scale: Scale applied to guidance-potential gradients.
            guidance_decay: Decay schedule of ``guidance_scale`` across reverse timesteps.
            generator: Optional PyTorch random generator controlling reverse sampling.

        Returns:
            An [`RfDiffusionSamplingOutput`][] containing sampled atom14 coordinates with shape
                ``(B, N, 14, 3)`` (or a ``NestedTensor`` over ``N`` for ragged inputs), per-residue
                pLDDT fractions, and an optional reverse trajectory.
        """
        sampler = RfDiffusionSampler(
            self.config,
            denoiser=self.denoiser,
            atom14_reconstruction=self.atom14_reconstruction,
            igso3_schedule=self._igso3_schedule(),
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
            symmetry_recenter=symmetry_recenter,
            symmetry_radius_angstrom=symmetry_radius_angstrom,
            guidance_scale=guidance_scale,
            guidance_decay=guidance_decay,
            backend=self.backend,
        )
        return sampler.sample(
            input,
            num_sampling_steps=num_sampling_steps,
            return_trajectory=return_trajectory,
            generator=generator,
        )

    def _features(
        self,
        input: RfDiffusionInput,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Build the MSA, template, and self-conditioning feature channels for one denoising pass."""
        preprocess = self.config.preprocess
        residue_type_features = input.residue_type_features
        dtype = residue_type_features.dtype
        latent_msa, full_msa = _base_msa_features(residue_type_features)
        visible_features, masked = _visible_residue_features(residue_type_features)
        time = _template_time_feature(
            input.timestep,
            self.num_timesteps,
            input.motif_mask,
            dtype,
        )
        template_single_features = _template_single_features(
            visible_features if isinstance(visible_features, NestedTensor) else visible_features[:, None],
            time,
            input.hotspot_mask,
            input.secondary_structure,
            hotspot_input=self._hotspot_input,
            secondary_structure_input=self._secondary_structure_input,
        )
        (
            template_coordinates,
            template_pair_features,
            template_torsion_features,
            template_coordinate_mask,
        ) = _template_inputs(
            input.noisy_coordinates,
            input.noisy_coordinate_mask,
            input.motif_mask,
            masked,
            input.residue_index,
            input.chain_index,
            template_single_features,
            sidechain_input=preprocess.sidechain_input,
            pair_distance_min=preprocess.pair_distance_min,
            pair_distance_max=preprocess.pair_distance_max,
            pair_distance_bins=preprocess.pair_distance_bins,
            backend=self.backend,
        )
        if self.structure_self_conditioning:
            template_pair_features = torch.zeros_like(template_pair_features)
            template_coordinates = torch.zeros_like(template_coordinates)
            template_coordinate_mask = torch.zeros_like(template_coordinate_mask)
        if self._block_adjacency_input:
            if isinstance(template_pair_features, NestedTensor):
                block_values = input.block_adjacency.values()
                template_pair_features = template_pair_features.packed_with_static_tail(
                    torch.cat(
                        (template_pair_features.values(), block_values.to(dtype=template_pair_features.dtype)),
                        dim=-1,
                    )
                )
            else:
                template_pair_features = torch.cat(
                    (template_pair_features, input.block_adjacency[:, None].to(dtype)),
                    dim=-1,
                )
        return (
            latent_msa,
            full_msa,
            template_single_features,
            template_pair_features,
            template_coordinates,
            template_torsion_features,
            template_coordinate_mask,
        )

    def _igso3_schedule(self) -> dict[str, Tensor] | None:
        r"""Return the converted IGSO(3) lookup table with its stored dtypes and values unchanged."""
        if bool(self.igso3_schedule_present):
            return {
                "cdf": self.igso3_cdf.detach().cpu().clone(),
                "score_norm": self.igso3_score_norm.detach().cpu().clone(),
                "exp_score_norms": self.igso3_exp_score_norms.detach().cpu().clone(),
                "discrete_omega": self.igso3_discrete_omega.detach().cpu().clone(),
                "discrete_sigma": self.igso3_discrete_sigma.detach().cpu().clone(),
            }
        return None


class RfDiffusionDenoiser(nn.Module):
    r"""RFdiffusion denoiser driving one denoising step."""

    def __init__(
        self,
        num_extra_blocks: int,
        num_main_blocks: int,
        num_refinement_blocks: int,
        msa_size: int,
        full_msa_size: int,
        pair_size: int,
        template_size: int,
        num_msa_attention_heads: int,
        num_pair_attention_heads: int,
        num_template_attention_heads: int,
        hidden_size: int,
        template_hidden_size: int,
        dropout: float,
        template_single_feature_size: int,
        template_pair_feature_size: int,
        freeze_track_motif: bool,
        encoder_se3: RfDiffusionSe3Config,
        refinement_se3: RfDiffusionSe3Config,
        *,
        pairwise_geometry: RfDiffusionPairwiseGeometryConfig | None = None,
        num_template_blocks: int,
        extra_msa_attention_head_size: int,
        refinement_neighbors: int,
        torsion_hidden_size: int,
        num_plddt_bins: int,
    ) -> None:
        super().__init__()
        state_size = refinement_se3.output_scalar_size

        self.freeze_track_motif = freeze_track_motif
        self.msa_embeddings = RfDiffusionMsaEmbeddings(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
            dropout=dropout,
        )
        self.extra_msa_embeddings = RfDiffusionExtraMsaEmbeddings(
            msa_size=full_msa_size,
            input_size=len(TOKENS) + 3,
            dropout=dropout,
        )
        self.recycling_embeddings = RfDiffusionRecyclingEmbeddings(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
        )
        self.template_embedder = RfDiffusionTemplateEmbedder(
            pair_size=pair_size,
            template_size=template_size,
            state_size=state_size,
            num_attention_heads=num_template_attention_heads,
            hidden_size=template_hidden_size,
            num_blocks=num_template_blocks,
            dropout=dropout,
            template_single_feature_size=template_single_feature_size,
            template_pair_feature_size=template_pair_feature_size,
        )
        self.encoder = RfDiffusionTrunk(
            num_extra_blocks=num_extra_blocks,
            num_main_blocks=num_main_blocks,
            num_refinement_blocks=num_refinement_blocks,
            msa_size=msa_size,
            full_msa_size=full_msa_size,
            pair_size=pair_size,
            hidden_size=hidden_size,
            num_msa_attention_heads=num_msa_attention_heads,
            num_pair_attention_heads=num_pair_attention_heads,
            encoder_se3=encoder_se3,
            refinement_se3=refinement_se3,
            dropout=dropout,
            extra_msa_attention_head_size=extra_msa_attention_head_size,
            refinement_neighbors=refinement_neighbors,
            torsion_hidden_size=torsion_hidden_size,
        )
        self.pairwise_geometry_head = RfDiffusionPairwiseGeometryHead(pair_size, config=pairwise_geometry)
        self.masked_token_head = RfDiffusionMaskedTokenHead(msa_size)
        self.predicted_lddt_head = RfDiffusionPredictedLddtHead(state_size, num_plddt_bins=num_plddt_bins)
        self.experimentally_resolved_head = RfDiffusionExperimentallyResolvedHead(msa_size, state_size)

    def forward(
        self,
        latent_msa: Tensor,
        full_msa: Tensor,
        residue_type_features: Tensor,
        coordinates: Tensor,
        residue_index: Tensor,
        template_single_features: Tensor | None = None,
        template_pair_features: Tensor | None = None,
        template_coordinates: Tensor | None = None,
        template_torsion_features: Tensor | None = None,
        previous_msa: Tensor | None = None,
        previous_pair: Tensor | None = None,
        previous_state: Tensor | None = None,
        fixed_structure_mask: Tensor | None = None,
        cyclic_mask: Tensor | None = None,
        coordinate_mask: Tensor | None = None,
        template_coordinate_mask: Tensor | None = None,
    ) -> RfDiffusionDenoiserOutput:
        template_features = (
            template_single_features,
            template_pair_features,
            template_coordinates,
            template_torsion_features,
        )
        if any(feature is None for feature in template_features):
            fail("value_invalid", RequestRef("template_features", "None"))
        if coordinate_mask is None:
            coordinate_mask = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        dtype = self.msa_embeddings.msa_projection.weight.dtype
        coordinates = project_model_coordinates(
            coordinates, coordinate_mask, dtype=dtype, feature="RFdiffusion denoiser coordinates"
        )
        latent_msa = project_model_features(
            latent_msa, torch.ones_like(latent_msa, dtype=torch.bool), dtype=dtype, feature="RFdiffusion latent MSA"
        )
        full_msa = project_model_features(
            full_msa, torch.ones_like(full_msa, dtype=torch.bool), dtype=dtype, feature="RFdiffusion full MSA"
        )
        residue_type_features = project_model_features(
            residue_type_features,
            torch.ones_like(residue_type_features, dtype=torch.bool),
            dtype=dtype,
            feature="RFdiffusion residue features",
        )
        is_nested = isinstance(latent_msa, NestedTensor)
        if is_nested:
            complete_backbone = coordinate_mask.values()[..., :3].all()
        else:
            complete_backbone = coordinate_mask[..., :3].all()
        if torch.compiler.is_compiling():
            torch._assert_async(complete_backbone, "RFdiffusion denoiser requires a complete noisy backbone")
        elif not bool(complete_backbone):
            fail("value_invalid", RequestRef("coordinate_mask", "incomplete N/CA/C"))
        if is_nested:
            batch_size = int(latent_msa.shape[0])
            num_residues = int(latent_msa.shape[1])
        else:
            batch_size, _, num_residues = latent_msa.shape[:3]
        latent_msa, pair, state = self.msa_embeddings(
            latent_msa,
            residue_type_features,
            residue_index,
            cyclic_mask,
        )
        full_msa = self.extra_msa_embeddings(full_msa, residue_type_features)

        if previous_msa is None:
            previous_msa = torch.zeros_like(latent_msa if is_nested else latent_msa[:, 0])
            previous_pair = torch.zeros_like(pair)
            previous_state = torch.zeros_like(state)
        msa_recycle, pair_recycle, state_recycle = self.recycling_embeddings(
            previous_msa,
            cast(Tensor, previous_pair),
            coordinates,
            cast(Tensor, previous_state),
        )
        if is_nested:
            latent_msa = latent_msa.packed_with_static_tail(latent_msa.values() + msa_recycle.values())  # type: ignore
            pair = pair.packed_with_static_tail(pair.values() + pair_recycle.values())
            state = state.packed_with_static_tail(state.values() + state_recycle.values())
        else:
            latent_msa[:, 0] = latent_msa[:, 0] + msa_recycle.reshape(batch_size, num_residues, -1)
            pair = pair + pair_recycle
            state = state + state_recycle

        # Time channels are supplied in the template single-feature input.
        pair, state = self.template_embedder(
            template_single_features,
            template_pair_features,
            template_torsion_features,
            template_coordinates,
            pair,
            state,
            coordinate_mask=template_coordinate_mask,
        )
        if fixed_structure_mask is None:
            if is_nested:
                mask_values = torch.zeros(
                    residue_index.values().shape,
                    dtype=torch.bool,
                    device=latent_msa.device,
                )
                fixed_structure_mask = residue_index.packed_with_static_tail(mask_values)  # type: ignore
            else:
                fixed_structure_mask = torch.zeros(
                    (batch_size, num_residues),
                    dtype=torch.bool,
                    device=latent_msa.device,
                )
        elif fixed_structure_mask.ndim == 1:
            fixed_structure_mask = fixed_structure_mask.unsqueeze(0).expand(batch_size, -1)
        frozen_mask = fixed_structure_mask if self.freeze_track_motif else torch.zeros_like(fixed_structure_mask)
        if is_nested:
            coordinates3 = coordinates.packed_with_static_tail(coordinates.values()[:, :3, :])  # type: ignore
        else:
            coordinates3 = coordinates[:, :, :3]
        encoder_output = self.encoder(
            latent_msa,
            full_msa,
            pair,
            coordinates3,
            state,
            residue_index,
            fixed_structure_mask=frozen_mask,
            cyclic_mask=cyclic_mask,
        )

        if isinstance(encoder_output.rotation_trajectory, NestedTensor):
            coordinate_values = coordinates.values()
            local_values = coordinate_values[:, :3, :] - coordinate_values[:, 1:2, :]
            local = coordinates3.packed_with_static_tail(local_values)
            rotation_values = encoder_output.rotation_trajectory.values()
            translation_values = encoder_output.translation_trajectory.values()
            backbone_values = torch.einsum("ntij,naj->ntai", rotation_values, local_values)
            backbone_values = backbone_values + translation_values.unsqueeze(-2)
            backbone_trajectory = encoder_output.rotation_trajectory.packed_like(backbone_values)
            final_coordinates = local.packed_with_static_tail(backbone_values[:, -1])
            torsion_angles = encoder_output.msa.packed_with_static_tail(
                encoder_output.torsion_trajectory.values()[:, -1]
            )
            msa_row = encoder_output.msa
        else:
            local = coordinates[:, :, :3] - coordinates[:, :, 1].unsqueeze(-2)
            backbone_trajectory = torch.einsum(  # type: ignore
                "btnij,bnaj->btnai",
                encoder_output.rotation_trajectory,
                local,
            )
            backbone_trajectory = backbone_trajectory + encoder_output.translation_trajectory.unsqueeze(-2)
            final_coordinates = backbone_trajectory[:, -1]
            torsion_angles = encoder_output.torsion_trajectory[:, -1]
            msa_row = encoder_output.msa[:, 0]

        geometry_logits = self.pairwise_geometry_head(encoder_output.pair)
        sequence_logits = self.masked_token_head(encoder_output.msa)
        if not isinstance(sequence_logits, NestedTensor):
            sequence_logits = sequence_logits.permute(0, 2, 1)
        plddt_logits = self.predicted_lddt_head(encoder_output.state)
        resolved_log_odds = self.experimentally_resolved_head(
            msa_row,
            encoder_output.state,
        )
        return RfDiffusionDenoiserOutput(
            single=encoder_output.msa if is_nested else encoder_output.msa[:, 0],
            pair=encoder_output.pair,
            backbone_coordinates=final_coordinates,
            state=encoder_output.state,
            torsion_angles=torsion_angles,
            sequence_logits=sequence_logits,
            plddt_fraction=_plddt_fraction(plddt_logits),
            geometry_logits=geometry_logits,
            plddt_logits=plddt_logits,
            resolved_log_odds=resolved_log_odds,
            backbone_trajectory=backbone_trajectory,
            torsion_trajectory=encoder_output.torsion_trajectory,
        )


class RfDiffusionTrunk(nn.Module):
    r"""RFdiffusion encoder: stacked iteration blocks plus a local structure refiner."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        num_extra_blocks: int = 4,
        num_main_blocks: int = 32,
        num_refinement_blocks: int = 4,
        msa_size: int = 256,
        full_msa_size: int = 64,
        pair_size: int = 128,
        hidden_size: int = 32,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        dropout: float = 0.15,
        *,
        encoder_se3: RfDiffusionSe3Config,
        refinement_se3: RfDiffusionSe3Config,
        extra_msa_attention_head_size: int,
        refinement_neighbors: int,
        torsion_hidden_size: int,
    ) -> None:
        super().__init__()

        self.num_refinement_blocks = num_refinement_blocks
        self.refinement_neighbors = refinement_neighbors
        self.gradient_checkpointing = False
        self.state_input_projection = nn.Linear(refinement_se3.output_scalar_size, encoder_se3.output_scalar_size)

        self.extra_blocks = nn.ModuleList(
            [
                RfDiffusionTrunkBlock(
                    msa_block=partial(
                        RfDiffusionMsaUpdate,
                        column_attention=MsaColumnGlobalAttention,
                        column_projection=attrgetter("attention"),
                    ),
                    msa_size=full_msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    msa_attention_head_size=extra_msa_attention_head_size,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    se3_config=encoder_se3,
                    torsion_hidden_size=torsion_hidden_size,
                )
                for _ in range(num_extra_blocks)
            ]
        )

        self.main_blocks = nn.ModuleList(
            [
                RfDiffusionTrunkBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    se3_config=encoder_se3,
                    torsion_hidden_size=torsion_hidden_size,
                )
                for _ in range(num_main_blocks)
            ]
        )

        self.state_output_projection = nn.Linear(encoder_se3.output_scalar_size, refinement_se3.output_scalar_size)
        if num_refinement_blocks > 0:
            self.refinement_update = RfDiffusionStructureUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                se3_config=refinement_se3,
                torsion_hidden_size=torsion_hidden_size,
            )

    def forward(
        self,
        msa: Tensor,
        full_msa: Tensor,
        pair: Tensor,
        initial_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        cyclic_mask: Tensor | None = None,
        fixed_structure_mask: Tensor | None = None,
    ) -> RfDiffusionEncoderOutput:
        fixed_structure_mask = (
            (
                residue_index.packed_with_static_tail(
                    torch.zeros(residue_index.values().shape, dtype=torch.bool, device=residue_index.device)
                )
                if isinstance(residue_index, NestedTensor)
                else torch.zeros_like(residue_index, dtype=torch.bool)
            )
            if fixed_structure_mask is None
            else fixed_structure_mask
        )
        if fixed_structure_mask.ndim == 1:
            fixed_structure_mask = fixed_structure_mask.unsqueeze(0).expand(residue_index.shape[0], -1)
        rotations, translations, local_coordinates = _initial_frames(initial_coordinates)
        if isinstance(state, NestedTensor):
            state = state.packed_with_static_tail(self.state_input_projection(state.values()))
        else:
            state = self.state_input_projection(state)

        rotation_steps: list[Tensor] = []
        translation_steps: list[Tensor] = []
        torsion_steps: list[Tensor] = []

        for block in self.extra_blocks:
            rotations = rotations.detach()
            translations = translations.detach()
            coordinates = _apply_rigid_transform(local_coordinates, rotations, translations)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                block_output = cast(
                    RfDiffusionTrunkBlockOutput,
                    self._gradient_checkpointing_func(
                        block.__call__,
                        full_msa,
                        pair,
                        rotations,
                        translations,
                        coordinates,
                        state,
                        residue_index,
                        fixed_structure_mask=fixed_structure_mask,
                        cyclic_mask=cyclic_mask,
                    ),
                )
            else:
                block_output = block(
                    full_msa,
                    pair,
                    rotations,
                    translations,
                    coordinates,
                    state,
                    residue_index,
                    fixed_structure_mask=fixed_structure_mask,
                    cyclic_mask=cyclic_mask,
                )
            full_msa = block_output.msa
            pair = block_output.pair
            rotations = block_output.rotations
            translations = block_output.translations
            state = block_output.state
            rotation_steps.append(rotations)
            translation_steps.append(translations)
            torsion_steps.append(block_output.torsion_angles)

        for block in self.main_blocks:
            rotations = rotations.detach()
            translations = translations.detach()
            coordinates = _apply_rigid_transform(local_coordinates, rotations, translations)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                block_output = cast(
                    RfDiffusionTrunkBlockOutput,
                    self._gradient_checkpointing_func(
                        block.__call__,
                        msa,
                        pair,
                        rotations,
                        translations,
                        coordinates,
                        state,
                        residue_index,
                        fixed_structure_mask=fixed_structure_mask,
                        cyclic_mask=cyclic_mask,
                    ),
                )
            else:
                block_output = block(
                    msa,
                    pair,
                    rotations,
                    translations,
                    coordinates,
                    state,
                    residue_index,
                    fixed_structure_mask=fixed_structure_mask,
                    cyclic_mask=cyclic_mask,
                )
            msa = block_output.msa
            pair = block_output.pair
            rotations = block_output.rotations
            translations = block_output.translations
            state = block_output.state
            rotation_steps.append(rotations)
            translation_steps.append(translations)
            torsion_steps.append(block_output.torsion_angles)

        if isinstance(state, NestedTensor):
            state = state.packed_with_static_tail(self.state_output_projection(state.values()))
        else:
            state = self.state_output_projection(state)
        for _ in range(self.num_refinement_blocks):
            rotations = rotations.detach()
            translations = translations.detach()
            coordinates = _apply_rigid_transform(local_coordinates, rotations, translations)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                structure_output = cast(
                    RfDiffusionStructureUpdateOutput,
                    self._gradient_checkpointing_func(
                        self.refinement_update.__call__,
                        msa,
                        pair,
                        rotations,
                        translations,
                        coordinates,
                        state,
                        residue_index,
                        num_neighbors=self.refinement_neighbors,
                        fixed_structure_mask=fixed_structure_mask,
                        cyclic_mask=cyclic_mask,
                    ),
                )
            else:
                structure_output = self.refinement_update(
                    msa,
                    pair,
                    rotations,
                    translations,
                    coordinates,
                    state,
                    residue_index,
                    num_neighbors=self.refinement_neighbors,
                    fixed_structure_mask=fixed_structure_mask,
                    cyclic_mask=cyclic_mask,
                )
            rotations = structure_output.rotations
            translations = structure_output.translations
            state = structure_output.state
            rotation_steps.append(rotations)
            translation_steps.append(translations)
            torsion_steps.append(structure_output.torsion_angles)
        if not rotation_steps:
            fail("value_invalid", RequestRef("num_main_blocks", "0"), reason="no_encoder_blocks")
        rotation_trajectory = torch.stack(rotation_steps, dim=1)
        translation_trajectory = torch.stack(translation_steps, dim=1)
        torsion_trajectory = torch.stack(torsion_steps, dim=1)
        return RfDiffusionEncoderOutput(
            msa=msa,
            pair=pair,
            rotation_trajectory=rotation_trajectory,
            translation_trajectory=translation_trajectory,
            torsion_trajectory=torsion_trajectory,
            state=state,
        )


class RfDiffusionMsaEmbeddings(nn.Module):
    r"""Embed the latent MSA, pair, and node-state representations from residue-type features."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 32,
        input_size: int = 2 * len(TOKENS) + 4,
        min_position: int = -32,
        max_position: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.msa_projection = nn.Linear(input_size, msa_size)
        self.query_embedding = nn.Embedding(len(TOKENS), msa_size)
        self.dropout = nn.Dropout(dropout)
        self.pair_left_embedding = nn.Embedding(len(TOKENS), pair_size)
        self.pair_right_embedding = nn.Embedding(len(TOKENS), pair_size)
        self.relative_position_embedding = RfDiffusionRelativePositionEmbedding(
            pair_size, min_position=min_position, max_position=max_position, dropout=dropout
        )
        self.state_embedding = nn.Embedding(len(TOKENS), state_size)

    def forward(
        self,
        msa: Tensor,
        residue_type_features: Tensor,
        residue_index: Tensor,
        cyclize: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if isinstance(msa, NestedTensor):
            device = msa.device
            lengths = msa.element_sizes(device="cpu", dtype=torch.long)[:, 0]
            lengths = lengths.to(device)
            offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
            pair_counts = lengths.square()
            total_pairs = int(pair_counts.sum())
            pair_batch = torch.repeat_interleave(
                torch.arange(lengths.numel(), device=device, dtype=torch.long),
                pair_counts,
                output_size=total_pairs,
            )
            pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)[:-1]))
            local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets.index_select(
                0, pair_batch
            )
            pair_lengths = lengths.index_select(0, pair_batch)
            row_token = offsets.index_select(0, pair_batch) + local // pair_lengths
            col_token = offsets.index_select(0, pair_batch) + local % pair_lengths
            residue_values = residue_type_features.values()
            msa_values = self.msa_projection(msa.values())
            query = _one_hot_lookup(residue_values, self.query_embedding)
            msa_output = msa.packed_with_static_tail(self.dropout(msa_values + query))
            left = _one_hot_lookup(residue_values, self.pair_left_embedding)
            right = _one_hot_lookup(residue_values, self.pair_right_embedding)
            base_pair_values = left.index_select(0, col_token) + right.index_select(0, row_token)
            base_pair = msa.packed_with_square_lengths(base_pair_values, lengths.detach().cpu())
            pair_output = self.relative_position_embedding(base_pair, residue_index, cyclize)
            state_values = self.dropout(_one_hot_lookup(residue_values, self.state_embedding))
            state_output = msa.packed_with_static_tail(state_values)
            return msa_output, pair_output, state_output
        return self._forward_dense(msa, residue_type_features, residue_index, cyclize)

    def _forward_dense(
        self,
        msa: Tensor,
        residue_type_features: Tensor,
        residue_index: Tensor,
        cyclize: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Embed the dense MSA, pair, and structure-state inputs."""
        msa_depth = msa.shape[1]
        msa = self.msa_projection(msa)
        query = _one_hot_lookup(residue_type_features, self.query_embedding).unsqueeze(1)
        msa = self.dropout(msa + query.expand(-1, msa_depth, -1, -1))

        left = _one_hot_lookup(residue_type_features, self.pair_left_embedding).unsqueeze(1)
        right = _one_hot_lookup(residue_type_features, self.pair_right_embedding).unsqueeze(2)
        pair = self.relative_position_embedding(left + right, residue_index, cyclize)

        state = self.dropout(_one_hot_lookup(residue_type_features, self.state_embedding))
        return msa, pair, state


class RfDiffusionExtraMsaEmbeddings(nn.Module):
    r"""Embed the extra (full) MSA stack from its raw features."""

    def __init__(
        self,
        msa_size: int = 256,
        input_size: int = len(TOKENS) + 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.msa_projection = nn.Linear(input_size, msa_size)
        self.query_embedding = nn.Embedding(len(TOKENS), msa_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, msa: Tensor, residue_type_features: Tensor) -> Tensor:
        if isinstance(msa, NestedTensor):
            msa_values = self.msa_projection(msa.values())
            query = _one_hot_lookup(residue_type_features.values(), self.query_embedding)
            return msa.packed_with_static_tail(self.dropout(msa_values + query))
        return self._forward_dense(msa, residue_type_features)

    def _forward_dense(self, msa: Tensor, residue_type_features: Tensor) -> Tensor:
        r"""Embed a dense extra MSA and add query features."""
        msa_depth = msa.shape[1]
        msa = self.msa_projection(msa)
        query = _one_hot_lookup(residue_type_features, self.query_embedding).unsqueeze(1)
        return self.dropout(msa + query.expand(-1, msa_depth, -1, -1))


class RfDiffusionRecyclingEmbeddings(nn.Module):
    r"""Fold the previous iteration's MSA, pair, state, and structure back into the encoder inputs."""

    def __init__(self, msa_size: int = 256, pair_size: int = 128, state_size: int = 32) -> None:
        super().__init__()
        self.state_norm = LayerNorm(state_size)
        self.pair_projection = nn.Linear(36 + state_size * 2, pair_size)
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        state = self.state_norm(state)
        cbeta = virtual_beta_carbon(coordinates[..., 0, :], coordinates[..., 1, :], coordinates[..., 2, :])
        distance = _radial_basis(_cdist(cbeta, cbeta))
        zero_pair = distance[..., :1] * 0
        left_state = state.unsqueeze(-2) + zero_pair
        right_state = state.unsqueeze(-3) + zero_pair
        distances = self.pair_projection(torch.cat((distance, left_state, right_state), dim=-1))

        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair) + distances
        return msa, pair, state


class RfDiffusionTemplateEmbedder(nn.Module):
    r"""Fold template features into the pair and node-state representations."""

    def __init__(
        self,
        template_single_feature_size: int,
        template_pair_feature_size: int,
        torsion_size: int = 30,
        pair_size: int = 128,
        state_size: int = 32,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        hidden_size: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.pair_projection = nn.Linear(template_single_feature_size * 2 + template_pair_feature_size, template_size)
        self.template_pair_stack = RfDiffusionTemplatePairStack(
            num_blocks=num_blocks,
            template_size=template_size,
            num_attention_heads=num_attention_heads,
            hidden_size=hidden_size,
            dropout=dropout,
        )
        self.template_pair_norm = LayerNorm(template_size)
        self.single_feed_forward = FeedForward(
            template_single_feature_size + torsion_size,
            template_size,
            template_size,
            activation="relu",
        )
        self.state_attention = MultiheadAttention(
            MultiheadAttentionProjection(
                hidden_size=state_size,
                num_attention_heads=num_attention_heads,
                head_size=hidden_size,
                query_size=state_size,
                key_size=template_size,
                value_size=template_size,
                query_bias=False,
                output_bias=True,
            )
        )
        self.pair_attention = MultiheadAttention(
            MultiheadAttentionProjection(
                hidden_size=pair_size,
                num_attention_heads=num_attention_heads,
                head_size=hidden_size,
                query_size=pair_size,
                key_size=template_size,
                value_size=template_size,
                query_bias=False,
                output_bias=True,
            )
        )

    def forward(
        self,
        template_single_features: Tensor,
        template_pair_features: Tensor,
        template_torsion_features: Tensor,
        template_coordinates: Tensor,
        pair: Tensor,
        state: Tensor,
        *,
        coordinate_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if isinstance(template_coordinates, NestedTensor):
            if coordinate_mask is None:
                mask_values = torch.ones(
                    template_coordinates.values().shape[:2],
                    dtype=torch.bool,
                    device=template_coordinates.device,
                )
                coordinate_mask = template_coordinates.packed_with_static_tail(mask_values)
            dtype = self.pair_projection.weight.dtype
            row_token, col_token = pair_token_indices(template_single_features, template_pair_features)

            single_values = project_model_features(
                template_single_features.values(),
                torch.ones_like(template_single_features.values(), dtype=torch.bool),
                dtype=dtype,
                feature="RFdiffusion template single features",
            )
            pair_feature_values = project_model_features(
                template_pair_features.values(),
                torch.ones_like(template_pair_features.values(), dtype=torch.bool),
                dtype=dtype,
                feature="RFdiffusion template pair features",
            )
            torsion_features_values = project_model_features(
                template_torsion_features.values(),
                torch.ones_like(template_torsion_features.values(), dtype=torch.bool),
                dtype=dtype,
                feature="RFdiffusion template torsion features",
            )

            left = single_values.index_select(0, row_token)
            right = single_values.index_select(0, col_token)
            template_pair = self.pair_projection(torch.cat((pair_feature_values, left, right), dim=-1))
            template_pair = template_pair_features.packed_with_static_tail(template_pair)  # type: ignore

            calpha = template_coordinates[..., 1, :]
            calpha_mask = coordinate_mask[..., 1]
            radial_features = (
                _radial_basis(_cdist(calpha, calpha))
                * (calpha_mask.unsqueeze(-1) & calpha_mask.unsqueeze(-2))[..., None]
            )

            template_pair = self.template_pair_stack(template_pair, radial_features)
            template_pair = template_pair_features.packed_with_static_tail(  # type: ignore
                self.template_pair_norm(template_pair.values())
            )
            template_single = template_single_features.packed_with_static_tail(  # type: ignore
                self.single_feed_forward(torch.cat((single_values, torsion_features_values), dim=-1))
            )

            state_query = state.values().unsqueeze(1)
            single_keys = template_single.values().unsqueeze(1)
            state_update = self.state_attention(state_query, single_keys, single_keys)
            state_output = state.packed_with_static_tail(state.values() + state_update.squeeze(1))  # type: ignore

            pair_query = pair.values().unsqueeze(1)
            pair_keys = template_pair.values().unsqueeze(1)
            torch._check(pair_query.shape[0] == pair_keys.shape[0])
            pair_update = self.pair_attention(pair_query, pair_keys, pair_keys)
            pair_output = pair.packed_with_static_tail(pair.values() + pair_update.squeeze(1))  # type: ignore
            return pair_output, state_output
        return self._forward_dense(
            template_single_features,
            template_pair_features,
            template_torsion_features,
            template_coordinates,
            pair,
            state,
            coordinate_mask=coordinate_mask,
        )

    def _forward_dense(
        self,
        template_single_features: Tensor,
        template_pair_features: Tensor,
        template_torsion_features: Tensor,
        template_coordinates: Tensor,
        pair: Tensor,
        state: Tensor,
        *,
        coordinate_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Embed and integrate dense template features."""
        if coordinate_mask is None:
            coordinate_mask = torch.ones_like(template_coordinates[..., 0], dtype=torch.bool)
        template_coordinates = project_model_coordinates(
            template_coordinates,
            coordinate_mask,
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion embedded template coordinates",
        )
        template_single_features = project_model_features(
            template_single_features,
            torch.ones_like(template_single_features, dtype=torch.bool),
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion template single features",
        )
        template_pair_features = project_model_features(
            template_pair_features,
            torch.ones_like(template_pair_features, dtype=torch.bool),
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion template pair features",
        )
        template_torsion_features = project_model_features(
            template_torsion_features,
            torch.ones_like(template_torsion_features, dtype=torch.bool),
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion template torsion features",
        )
        batch_size, num_templates, num_residues, _ = template_single_features.shape

        zero_pair = template_pair_features[..., :1] * 0
        left = template_single_features[:, :, :, None, :] + zero_pair
        right = template_single_features[:, :, None, :, :] + zero_pair
        template_pair = self.pair_projection(torch.cat((template_pair_features, left, right), dim=-1))

        if isinstance(template_coordinates, NestedTensor):
            if num_templates != 1:
                fail("value_invalid", RequestRef("template_coordinates", str(tuple(template_coordinates.shape))))
            coordinates = template_coordinates[:, 0]
            mask = coordinate_mask[:, 0]
            radial_features = _radial_basis(_cdist(coordinates[:, :, 1], coordinates[:, :, 1]))
            calpha_mask = mask[..., 1]
            radial_features = radial_features * (calpha_mask[:, :, None] & calpha_mask[:, None, :])[..., None]
            radial_features = radial_features.unsqueeze(1)
        else:
            template_coordinates = template_coordinates.reshape(batch_size * num_templates, num_residues, -1, 3)
            radial_features = _radial_basis(_cdist(template_coordinates[:, :, 1], template_coordinates[:, :, 1]))
            calpha_mask = coordinate_mask[..., 1].reshape(batch_size * num_templates, num_residues)
            radial_features = radial_features * (calpha_mask[:, :, None] & calpha_mask[:, None, :])[..., None]
        template_pair = self.template_pair_norm(self.template_pair_stack(template_pair, radial_features))

        template_single = torch.cat((template_single_features, template_torsion_features), dim=-1)
        template_single = self.single_feed_forward(template_single)

        if isinstance(template_pair, NestedTensor):
            state_query = state.unsqueeze(-2)
            template_single = template_single.transpose(1, 2)
            state_update = self.state_attention(state_query, template_single, template_single)
            state = state + state_update.squeeze(-2)
            template_pair = template_pair.permute(0, 2, 3, 1, 4)
            pair_query = pair.unsqueeze(-2)
            pair_update = self.pair_attention(pair_query, template_pair, template_pair)
            pair = pair + pair_update.squeeze(-2)
            return pair, state
        state_query = state.reshape(batch_size * num_residues, 1, -1)
        template_single = template_single.permute(0, 2, 1, 3).reshape(batch_size * num_residues, num_templates, -1)
        state_update = self.state_attention(state_query, template_single, template_single)
        state = state + state_update.reshape(batch_size, num_residues, -1)

        pair_query = pair.reshape(batch_size * num_residues * num_residues, 1, -1)
        template_pair = template_pair.permute(0, 2, 3, 1, 4).reshape(
            batch_size * num_residues * num_residues, num_templates, -1
        )
        pair_update = self.pair_attention(pair_query, template_pair, template_pair)
        pair = pair + pair_update.reshape(batch_size, num_residues, num_residues, -1)
        return pair, state


class RfDiffusionTemplatePairStack(nn.Module):
    r"""Stack of pair-update blocks that refines the template pair representation."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        hidden_size: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            RfDiffusionPairUpdate(
                pair_size=template_size,
                num_attention_heads=num_attention_heads,
                hidden_size=hidden_size,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        )

    def forward(self, template_pair: Tensor, radial_features: Tensor) -> Tensor:
        if isinstance(template_pair, NestedTensor):
            for block in self.blocks:
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    template_pair = cast(
                        Tensor,
                        self._gradient_checkpointing_func(block.__call__, template_pair, radial_features),
                    )
                else:
                    template_pair = block(template_pair, radial_features)
            return template_pair
        return self._forward_dense(template_pair, radial_features)

    def _forward_dense(self, template_pair: Tensor, radial_features: Tensor) -> Tensor:
        r"""Run template pair blocks on dense template features."""
        batch_size, num_templates, num_residues = template_pair.shape[:3]
        template_pair = template_pair.reshape(batch_size * num_templates, num_residues, num_residues, -1)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                template_pair = cast(
                    Tensor,
                    self._gradient_checkpointing_func(
                        block.__call__,
                        template_pair,
                        radial_features,
                    ),
                )
            else:
                template_pair = block(template_pair, radial_features)
        return template_pair.reshape(batch_size, num_templates, num_residues, num_residues, -1)


class RfDiffusionTrunkBlock(nn.Module):
    r"""One RFdiffusion iteration block over the MSA, pair, and structure representations."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        hidden_size: int = 32,
        msa_attention_head_size: int | None = None,
        dropout: float = 0.15,
        *,
        se3_config: RfDiffusionSe3Config,
        torsion_hidden_size: int,
        msa_block: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        msa_block = RfDiffusionMsaUpdate if msa_block is None else msa_block
        msa_attention_head_size = hidden_size if msa_attention_head_size is None else msa_attention_head_size
        state_size = se3_config.output_scalar_size

        self.msa_block = msa_block(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            state_size=state_size,
            head_size=msa_attention_head_size,
            dropout=dropout,
        )
        self.outer_product_mean = RfDiffusionOuterProductUpdate(
            msa_size=msa_size, hidden_size=hidden_size // 2, pair_size=pair_size
        )
        self.pair_block = RfDiffusionPairUpdate(
            pair_size=pair_size, num_attention_heads=num_pair_attention_heads, hidden_size=hidden_size, dropout=dropout
        )
        self.structure_update = RfDiffusionStructureUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            se3_config=se3_config,
            torsion_hidden_size=torsion_hidden_size,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        input_rotations: Tensor,
        input_translations: Tensor,
        coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        fixed_structure_mask: Tensor,
        cyclic_mask: Tensor | None = None,
    ) -> RfDiffusionTrunkBlockOutput:
        radial_features = _backbone_ca_radial_features(coordinates)
        if isinstance(msa, NestedTensor):
            msa = self.msa_block(msa, pair, radial_features, state)
            pair_update = self.outer_product_mean(msa)
            pair = pair.packed_with_static_tail(pair.values() + pair_update.values())  # type: ignore
        else:
            msa = self.msa_block(msa, pair, radial_features, state)
            pair = pair + self.outer_product_mean(msa)
        pair = self.pair_block(pair, radial_features)
        structure_output = self.structure_update(
            msa,
            pair,
            input_rotations,
            input_translations,
            coordinates,
            state,
            residue_index,
            fixed_structure_mask=fixed_structure_mask,
            cyclic_mask=cyclic_mask,
            num_neighbors=0,
        )
        return RfDiffusionTrunkBlockOutput(
            msa=msa,
            pair=pair,
            rotations=structure_output.rotations,
            translations=structure_output.translations,
            state=structure_output.state,
            torsion_angles=structure_output.torsion_angles,
        )


class RfDiffusionMsaUpdate(nn.Module):
    r"""Update the MSA representation from the pair, structure, and node-state signals."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        state_size: int = 16,
        head_size: int = 32,
        dropout: float = 0.15,
        *,
        column_attention: Callable[..., nn.Module] = MsaColumnAttention,
        column_projection: Callable[[nn.Module], GatedMultiheadAttentionProjection] = attrgetter(
            "attention.projection"
        ),
    ) -> None:
        super().__init__()
        self.pair_norm = LayerNorm(pair_size)
        self.pair_projection = nn.Linear(pair_size + 36, pair_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, msa_size)
        self.row_attention = AxialMsaRowAttentionWithBias(
            msa_size=msa_size, pair_size=pair_size, num_attention_heads=num_attention_heads, head_size=head_size
        )
        self.row_dropout = StructuredDropout(dropout, broadcast_dims=1)
        self.column_attention = column_attention(
            msa_size=msa_size, num_attention_heads=num_attention_heads, head_size=head_size
        )
        self._column_projection = column_projection
        self.transition = FeedForwardTransition(msa_size, expansion=4, dropout=dropout)

    def forward(self, msa: Tensor, pair: Tensor, radial_features: Tensor, state: Tensor) -> Tensor:
        pair_bias = self.pair_projection(torch.cat((self.pair_norm(pair), radial_features), dim=-1))
        query_update = self.state_projection(self.state_norm(state))
        single_row = msa.ndim == 3
        if single_row:
            msa = (msa + query_update).unsqueeze(1)
        else:
            msa = _query_state_update(msa, query_update.unsqueeze(1))
        msa = msa + self.row_dropout(self.row_attention(msa, pair_bias))
        msa = msa + self.column_attention(msa)
        msa = msa + self.transition(msa)
        return msa.squeeze(1) if single_row else msa


class RfDiffusionRelativePositionEmbedding(nn.Module):
    r"""Relative-position embedding added to the pair representation."""

    def __init__(self, hidden_size: int, min_position: int = -32, max_position: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.min_position = min_position
        self.max_position = max_position
        self.num_position_bins = abs(min_position) + max_position + 1
        self.embedding = nn.Embedding(self.num_position_bins, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, pair: Tensor, residue_index: Tensor, cyclize: Tensor | None = None) -> Tensor:
        if isinstance(pair, NestedTensor):
            device = pair.device
            lengths = pair.element_sizes(device="cpu", dtype=torch.long)[:, 0]
            lengths = lengths.to(device)
            offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
            pair_batch = pair.packed_batch_indices(device=device, dtype=torch.long)
            pair_offsets = pair.packed_offsets(device=device, dtype=torch.long)
            total_pairs = pair.values().shape[0]
            local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets.index_select(
                0, pair_batch
            )
            pair_lengths = lengths.index_select(0, pair_batch)
            row_token = offsets.index_select(0, pair_batch) + local // pair_lengths
            col_token = offsets.index_select(0, pair_batch) + local % pair_lengths
            index_values = residue_index.values()
            sequence_separation = index_values.index_select(0, col_token) - index_values.index_select(0, row_token)
            boundaries = torch.arange(self.min_position, self.max_position, device=device)

            if cyclize is not None:
                if isinstance(cyclize, NestedTensor):
                    cyclic_values = cyclize.values().to(device=device, dtype=torch.bool)
                else:
                    cyclic = cyclize.to(device=device, dtype=torch.bool)
                    token_batch = residue_index.packed_batch_indices(device=device, dtype=torch.long)  # type: ignore
                    token_local = residue_index.packed_local_indices(device=device, dtype=torch.long)  # type: ignore
                    if cyclic.ndim == 0:
                        cyclic_values = cyclic.expand(index_values.shape[0])
                    elif cyclic.ndim == 1:
                        if cyclic.shape[0] == 1:
                            cyclic_values = cyclic.expand(index_values.shape[0])
                        elif cyclic.shape[0] == index_values.shape[0]:
                            cyclic_values = cyclic
                        else:
                            cyclic_values = cyclic.index_select(0, token_local)
                    else:
                        if cyclic.shape[0] == 1:
                            cyclic = cyclic.expand(int(residue_index.shape[0]), -1)
                        cyclic_values = cyclic[token_batch, token_local]
            else:
                cyclic_values = None

            if cyclic_values is not None:
                chain_values = _chain_indices(residue_index).values()
                same_chain = chain_values.index_select(0, row_token) == chain_values.index_select(0, col_token)
                row_cycle = cyclic_values.index_select(0, row_token)
                col_cycle = cyclic_values.index_select(0, col_token)
                same_cycle = same_chain & row_cycle & col_cycle
                cyclic_counts = torch.zeros(index_values.shape[0], dtype=torch.long, device=device).index_add_(
                    0, row_token, (same_chain & col_cycle).to(dtype=torch.long)
                )
                cycle_length = cyclic_counts.index_select(0, row_token)
                half = cycle_length // 2
                sequence_separation = torch.where(
                    same_cycle & (sequence_separation > half), sequence_separation - cycle_length, sequence_separation
                )
                sequence_separation = torch.where(
                    same_cycle & (sequence_separation < -half), sequence_separation + cycle_length, sequence_separation
                )
            relative_position_bins = torch.bucketize(sequence_separation, boundaries).long()
            return pair.packed_with_static_tail(self.dropout(pair.values() + self.embedding(relative_position_bins)))
        return self._forward_dense(pair, residue_index, cyclize)

    def _forward_dense(
        self,
        pair: Tensor,
        residue_index: Tensor,
        cyclize: Tensor | None = None,
    ) -> Tensor:
        r"""Add relative-position features to the dense pair representation."""
        boundaries = torch.arange(self.min_position, self.max_position, device=pair.device)
        sequence_separation = residue_index[:, None, :] - residue_index[:, :, None]
        cyclic_residues = _cyclic_mask(cyclize, residue_index)

        if cyclic_residues is not None:
            chain_indices = _chain_indices(residue_index)
            same_chain_mask = chain_indices[:, :, None] == chain_indices[:, None, :]
            same_cycle = same_chain_mask & cyclic_residues[:, :, None] & cyclic_residues[:, None, :]
            cycle_length = (same_chain_mask & cyclic_residues[:, None, :]).sum(dim=-1)[:, :, None]
            half = cycle_length // 2
            sequence_separation = torch.where(
                same_cycle & (sequence_separation > half), sequence_separation - cycle_length, sequence_separation
            )
            sequence_separation = torch.where(
                same_cycle & (sequence_separation < -half), sequence_separation + cycle_length, sequence_separation
            )

        relative_position_bins = torch.bucketize(sequence_separation, boundaries).long()
        return self.dropout(pair + self.embedding(relative_position_bins))


class RfDiffusionOuterProductUpdate(OuterProductMean):
    r"""Compute the MSA outer-product update for the pair representation."""

    def __init__(
        self,
        msa_size: int = 256,
        hidden_size: int = 32,
        pair_size: int = 128,
    ) -> None:
        super().__init__(
            msa_size=msa_size,
            hidden_size=hidden_size,
            pair_size=pair_size,
        )
        self.left_projection = nn.Linear(msa_size, hidden_size)
        self.right_projection = nn.Linear(msa_size, hidden_size)

    def forward(self, msa: Tensor) -> Tensor:  # type: ignore
        if not isinstance(msa, NestedTensor):
            return super().forward(msa)
        device = msa.device
        lengths = msa.element_sizes(device="cpu", dtype=torch.long)[:, 0]
        lengths_dev = lengths.to(device)
        normalized = self.msa_norm(msa.values())
        left = self.left_projection(normalized)
        right = self.right_projection(normalized)
        offsets = torch.cat((lengths_dev.new_zeros(1), lengths_dev.cumsum(0)))
        pair_counts = lengths_dev.square()
        total_pairs = int(pair_counts.sum())
        pair_batch = torch.repeat_interleave(
            torch.arange(lengths_dev.numel(), device=device, dtype=torch.long),
            pair_counts,
            output_size=total_pairs,
        )
        pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)[:-1]))
        local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets.index_select(0, pair_batch)
        pair_lengths = lengths_dev.index_select(0, pair_batch)
        row_token = offsets.index_select(0, pair_batch) + local // pair_lengths
        col_token = offsets.index_select(0, pair_batch) + local % pair_lengths
        outer = (
            left.index_select(0, row_token)[..., :, None] * right.index_select(0, col_token)[..., None, :]
        ).flatten(-2)
        return msa.packed_with_square_lengths(self.output_projection(outer), lengths)


class RfDiffusionPairUpdate(nn.Module):
    r"""Update the pair representation with structure-biased axial attention."""

    def __init__(
        self,
        pair_size: int = 128,
        num_attention_heads: int = 4,
        hidden_size: int = 32,
        rbf_size: int = 36,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.radial_feed_forward = FeedForward(rbf_size, hidden_size, pair_size, activation="relu")
        self.row_attention = LengthNormalizedBiasedAxialAttention(
            pair_size, pair_size, num_attention_heads, hidden_size, is_row=True
        )
        self.row_dropout = StructuredDropout(dropout, broadcast_dims=1)
        self.column_attention = LengthNormalizedBiasedAxialAttention(
            pair_size, pair_size, num_attention_heads, hidden_size, is_row=False
        )
        self.column_dropout = StructuredDropout(dropout, broadcast_dims=2)
        self.transition = FeedForwardTransition(pair_size, expansion=2, dropout=0.1)

    def forward(self, pair: Tensor, radial_features: Tensor) -> Tensor:
        if isinstance(pair, NestedTensor):
            device = pair.device
            lengths = pair.element_sizes(device="cpu", dtype=torch.long)[:, 0]
            lengths_dev = lengths.to(device)
            offsets = torch.cat((lengths_dev.new_zeros(1), lengths_dev.cumsum(0)))
            pair_counts = lengths_dev.square()
            total_pairs = int(pair_counts.sum())
            total_tokens = int(lengths.sum())
            pair_batch = torch.repeat_interleave(
                torch.arange(lengths_dev.numel(), device=device, dtype=torch.long),
                pair_counts,
                output_size=total_pairs,
            )
            pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)[:-1]))
            local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets.index_select(
                0, pair_batch
            )
            pair_lengths = lengths_dev.index_select(0, pair_batch)
            row_token = offsets.index_select(0, pair_batch) + local // pair_lengths
            col_token = offsets.index_select(0, pair_batch) + local % pair_lengths
            pair_values = pair.values()
            structure_bias = cast(NestedTensor, radial_features).packed_with_static_tail(
                self.radial_feed_forward(radial_features.values())
            )
            row_update = self.row_attention(pair, structure_bias)
            if self.training and self.row_dropout.dropout.p > 0:
                row_mask = self.row_dropout(
                    row_update.values().new_ones((total_tokens, 1, row_update.values().shape[-1]))
                ).squeeze(1)
                row_update_values = row_update.values() * row_mask.index_select(0, col_token)
            else:
                row_update_values = row_update.values()
            pair_vals = pair_values + row_update_values
            pair_after_row = pair.packed_with_static_tail(pair_vals)
            column_update = self.column_attention(pair_after_row, structure_bias)
            if self.training and self.column_dropout.dropout.p > 0:
                column_mask = self.column_dropout(
                    column_update.values().new_ones((total_tokens, column_update.values().shape[-1], 1))
                ).squeeze(-1)
                column_update_values = column_update.values() * column_mask.index_select(0, row_token)
            else:
                column_update_values = column_update.values()
            pair_vals = pair_after_row.values() + column_update_values
            pair_after_column = pair.packed_with_static_tail(pair_vals)
            return pair.packed_with_static_tail(
                pair_after_column.values() + self.transition(pair_after_column.values())
            )
        return self._forward_dense(pair, radial_features)

    def _forward_dense(self, pair: Tensor, radial_features: Tensor) -> Tensor:
        r"""Update the dense pair representation with structure conditioning."""
        structure_bias = self.radial_feed_forward(radial_features)
        pair = pair + self.row_dropout(self.row_attention(pair, structure_bias))
        pair = pair + self.column_dropout(self.column_attention(pair, structure_bias))
        return pair + self.transition(pair)


class RfDiffusionStructureUpdate(nn.Module):
    r"""Structure-update module: refine backbone frames with an SE(3)-equivariant transformer."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        *,
        se3_config: RfDiffusionSe3Config,
        torsion_hidden_size: int,
    ) -> None:
        super().__init__()
        input_scalar_size = se3_config.input_scalar_size
        state_size = se3_config.output_scalar_size
        edge_size = se3_config.edge_size

        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)
        self.node_projection = nn.Linear(msa_size + state_size, input_scalar_size)
        self.node_norm = LayerNorm(input_scalar_size)
        self.pair_norm = LayerNorm(pair_size)
        self.pair_projection = nn.Linear(pair_size, edge_size)
        self.pair_edge_norm = LayerNorm(edge_size)
        self.geometry_projection = nn.Linear(edge_size + 36 + 1, edge_size)
        self.geometry_norm = LayerNorm(edge_size)
        self.se3_transformer = Se3Transformer(
            **cast(Any, _se3_parameters(se3_config)),
            output_projection_type="convolution",
            radial_feature="distance",
        )
        self.torsion_head = RfDiffusionTorsionHead(
            msa_size=msa_size, state_size=state_size, hidden_size=torsion_hidden_size
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        input_rotations: Tensor,
        input_translations: Tensor,
        coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        fixed_structure_mask: Tensor | None,
        *,
        cyclic_mask: Tensor | None = None,
        num_neighbors: int,
    ) -> RfDiffusionStructureUpdateOutput:
        # SE(3)/frame geometry must run in fp32; disable autocast device-generically. A "cuda"-hardcoded
        # guard is a no-op on CPU/MPS/XPU, where an ambient autocast would silently downcast this math.
        with torch.autocast(device_type=msa.device.type, enabled=False):
            structure_dtype = self.node_projection.weight.dtype
            if isinstance(msa, NestedTensor):
                return self._forward_nested(
                    msa,
                    pair,  # type: ignore
                    input_rotations,  # type: ignore
                    input_translations,  # type: ignore
                    coordinates,  # type: ignore
                    state,  # type: ignore
                    residue_index,  # type: ignore
                    fixed_structure_mask,
                    cyclic_mask,
                    num_neighbors=num_neighbors,
                    structure_dtype=structure_dtype,
                )
            msa = msa.to(dtype=structure_dtype)
            pair = pair.to(dtype=structure_dtype)
            input_rotations = input_rotations.to(dtype=structure_dtype)
            input_translations = input_translations.to(dtype=structure_dtype)
            coordinates = coordinates.to(dtype=structure_dtype)
            state = state.to(dtype=structure_dtype)
            batch_size, _, num_residues = msa.shape[:3]
            fixed_structure_mask = (
                torch.zeros_like(residue_index, dtype=torch.bool)
                if fixed_structure_mask is None
                else fixed_structure_mask
            )
            if fixed_structure_mask.ndim == 1:
                fixed_structure_mask = fixed_structure_mask.unsqueeze(0).expand(batch_size, -1)

            node = torch.cat((self.msa_norm(msa[:, 0]), self.state_norm(state)), dim=-1)
            node = self.node_norm(self.node_projection(node))
            pair = self.pair_edge_norm(self.pair_projection(self.pair_norm(pair)))

            neighbor = _sequence_separation(residue_index, cyclic_mask)
            pair = torch.cat((pair, _backbone_ca_radial_features(coordinates), neighbor), dim=-1)
            pair = self.geometry_norm(self.geometry_projection(pair))

            ca_coordinates = coordinates[:, :, 1, :]
            graph, edge_features = (
                make_topk_graph(
                    ca_coordinates.detach(),
                    pair,
                    residue_index,
                    top_k=num_neighbors,
                    local_cutoff=32,
                    include_local_in_top_k=False,
                    self_loops_when_full=True,
                )
                if num_neighbors != 0
                else make_full_graph(ca_coordinates.detach(), pair, residue_index)
            )
            vector_features = (coordinates - ca_coordinates.unsqueeze(2)).reshape(batch_size * num_residues, -1, 3)
            shift = self.se3_transformer(
                graph,
                node.reshape(batch_size * num_residues, -1, 1),
                vector_features,
                edge_features,
            )
            state = shift["0"].reshape(batch_size, num_residues, -1)
            offset = shift["1"].reshape(batch_size, num_residues, 2, 3)
            offset = offset.masked_fill(fixed_structure_mask[:, :, None, None], 0)
            translations = offset[:, :, 0, :] / 10.0
            rotation_vector = offset[:, :, 1, :] / 100.0
            quaternion = torch.cat((torch.ones_like(rotation_vector[..., :1]), rotation_vector), dim=-1)
            delta_rotations = quaternion_to_rotation(quaternion).to(device=coordinates.device)
            rotations = einsum("bnij,bnjk->bnik", delta_rotations, input_rotations)
            translations = translations + input_translations
            torsion_angles = self.torsion_head(msa[:, 0], state)
            return RfDiffusionStructureUpdateOutput(
                rotations=rotations,
                translations=translations,
                state=state,
                torsion_angles=torsion_angles,
            )

    def _forward_nested(
        self,
        msa: NestedTensor,
        pair: NestedTensor,
        input_rotations: NestedTensor,
        input_translations: NestedTensor,
        coordinates: NestedTensor,
        state: NestedTensor,
        residue_index: NestedTensor,
        fixed_structure_mask: Tensor | None,
        cyclic_mask: Tensor | None,
        *,
        num_neighbors: int,
        structure_dtype: torch.dtype,
    ) -> RfDiffusionStructureUpdateOutput:
        r"""Update packed backbone frames, node state, and torsion pairs."""
        msa_values = msa.values().to(dtype=structure_dtype)
        pair_values = pair.values().to(dtype=structure_dtype)
        state_values = state.values().to(dtype=structure_dtype)
        coordinate_values = coordinates.values().to(dtype=structure_dtype)
        rotation_values = input_rotations.values().to(dtype=structure_dtype)
        translation_values = input_translations.values().to(dtype=structure_dtype)
        if fixed_structure_mask is None:
            fixed_values = torch.zeros(
                residue_index.values().shape,
                dtype=torch.bool,
                device=msa.device,
            )
        elif isinstance(fixed_structure_mask, NestedTensor):
            fixed_values = fixed_structure_mask.values().to(device=msa.device, dtype=torch.bool)
        else:
            fixed_values = torch.as_tensor(fixed_structure_mask, device=msa.device, dtype=torch.bool).reshape(-1)

        node = torch.cat((self.msa_norm(msa_values), self.state_norm(state_values)), dim=-1)
        node = self.node_norm(self.node_projection(node))
        pair = self.pair_edge_norm(self.pair_projection(self.pair_norm(pair_values)))
        neighbor = (
            _sequence_separation(residue_index, cyclic_mask).values().to(dtype=structure_dtype, device=msa.device)
        )
        radial = _backbone_ca_radial_features(coordinates).values().to(dtype=structure_dtype, device=msa.device)
        pair = torch.cat((pair, radial, neighbor), dim=-1)  # type: ignore
        pair = self.geometry_norm(self.geometry_projection(pair))
        pair_nested = msa.packed_with_square_lengths(
            pair,
            msa.element_sizes(device="cpu", dtype=torch.long)[:, 0],
        )
        ca_values = coordinate_values[:, 1, :]
        ca_nested = coordinates.packed_with_static_tail(ca_values.detach())
        graph, edge_features = (
            make_topk_graph(
                ca_nested,
                pair_nested,
                residue_index,
                top_k=num_neighbors,
                local_cutoff=32,
                include_local_in_top_k=False,
                self_loops_when_full=True,
            )
            if num_neighbors != 0
            else make_full_graph(ca_nested, pair_nested, residue_index)
        )
        vector_features = coordinate_values - ca_values[:, None, :]
        shift = self.se3_transformer(graph, node.unsqueeze(-1), vector_features, edge_features)
        state_output = state.packed_with_static_tail(shift["0"].squeeze(-1))
        offset = shift["1"].masked_fill(fixed_values[:, None, None], 0)
        translations = offset[:, 0, :] / 10.0 + translation_values
        rotation_vector = offset[:, 1, :] / 100.0
        quaternion = torch.cat((torch.ones_like(rotation_vector[:, :1]), rotation_vector), dim=-1)
        delta_rotations = quaternion_to_rotation(quaternion).to(device=coordinates.device)
        rotations = input_rotations.packed_with_static_tail(
            torch.einsum("tij,tjk->tik", delta_rotations, rotation_values)
        )
        translations = input_translations.packed_with_static_tail(translations)
        torsion_angles = self.torsion_head(msa, state_output)
        return RfDiffusionStructureUpdateOutput(
            rotations=rotations,
            translations=translations,
            state=state_output,
            torsion_angles=torsion_angles,
        )


class RfDiffusionCoordinateConverter(nn.Module):
    r"""Convert between backbone coordinates and torsion representations."""

    torsion_indices: Tensor
    torsion_can_flip: Tensor
    reference_angles: Tensor
    base_indices: Tensor
    base_transforms: Tensor
    base_coordinates: Tensor
    canonical_to_source: Tensor

    def __init__(self, canonical_to_source: Tensor | list[int] | tuple[int, ...] | None = None) -> None:
        super().__init__()
        geometry = _protein_geometry()
        source = (
            chemistry_profile.canonical_protein_chemistry_rows() if canonical_to_source is None else canonical_to_source
        )
        self.register_buffer("torsion_indices", geometry.torsion_indices.clone(), persistent=False)
        self.register_buffer("torsion_can_flip", geometry.torsion_can_flip.clone(), persistent=False)
        self.register_buffer("reference_angles", geometry.reference_angles.clone(), persistent=False)
        self.register_buffer("base_indices", geometry.base_indices.clone(), persistent=False)
        self.register_buffer("base_transforms", geometry.base_transforms.clone(), persistent=False)
        self.register_buffer("base_coordinates", geometry.base_coordinates.clone(), persistent=False)
        self.register_buffer(
            "canonical_to_source",
            torch.as_tensor(source, dtype=torch.long, device="cpu"),
            persistent=False,
        )

    def compute_all_atom(
        self,
        sequence_tokens: Tensor,
        backbone_coordinates: Tensor,
        torsions: Tensor,
        non_ideal: bool = True,
        include_hydrogens: bool = True,
        *,
        source_ids: bool = False,
    ) -> tuple[Tensor, Tensor]:
        r"""Compute torsional frames and all-atom coordinates for each residue."""
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        return build_all_atom(
            chemistry_rows,
            backbone_coordinates,
            torsions,
            base_indices=self.base_indices,
            base_transforms=self.base_transforms,
            base_coordinates=self.base_coordinates,
            non_ideal=non_ideal,
            include_hydrogens=include_hydrogens,
        )

    def get_torsion_mask(
        self, sequence_tokens: Tensor, atom_mask: Tensor | None = None, *, source_ids: bool = False
    ) -> Tensor:
        r"""Return the validity mask for the ten torsion pairs."""
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        return self._torsion_mask(chemistry_rows, self.torsion_indices[chemistry_rows], atom_mask)

    def get_torsions(
        self,
        coordinates: Tensor,
        sequence_tokens: Tensor,
        atom_mask: Tensor | None = None,
        *,
        source_ids: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Compute torsion pairs, alternate pairs, validity masks, and planar flags."""
        batch_size, num_tokens = coordinates.shape[:2]
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        torsion_indices = self.torsion_indices[chemistry_rows]
        torsion_mask = self._torsion_mask(chemistry_rows, torsion_indices, atom_mask)
        planar_mask = torch.zeros((batch_size, num_tokens, 10), dtype=torch.bool, device=coordinates.device)
        planar_mask[:, :, 5] = chemistry_rows == chemistry_profile.aa2num["TYR"]
        idealized = coordinates.clone()
        rotations, translations = rigid_from_3_points(idealized[..., 0, :], idealized[..., 1, :], idealized[..., 2, :])
        ideal_nitrogen = torch.tensor([-0.5272, 1.3593, 0.000], device=coordinates.device, dtype=idealized.dtype)
        ideal_carbon = torch.tensor([1.5233, 0.000, 0.000], device=coordinates.device, dtype=idealized.dtype)
        idealized[..., 0, :] = torch.einsum("brij,j->bri", rotations, ideal_nitrogen) + translations
        idealized[..., 2, :] = torch.einsum("brij,j->bri", rotations, ideal_carbon) + translations
        torsions = torch.zeros((batch_size, num_tokens, 10, 2), device=idealized.device, dtype=idealized.dtype)
        torsions[:, 0, 1, 0] = 1.0
        torsions[:, -1, 0, 0] = 1.0
        nitrogen, alpha_carbon, carbon, oxygen = idealized[:, :, :4].unbind(2)
        torsions[:, :-1, 0] = dihedral_features(
            alpha_carbon[:, :-1], carbon[:, :-1], nitrogen[:, 1:], alpha_carbon[:, 1:]
        )
        torsions[:, 1:, 1] = dihedral_features(carbon[:, :-1], nitrogen[:, 1:], alpha_carbon[:, 1:], carbon[:, 1:])
        torsions[:, :, 2] = -dihedral_features(nitrogen, alpha_carbon, carbon, oxygen)
        indices = torsion_indices.flatten(-2)
        torsion_atoms = idealized.gather(2, indices[..., None].expand(-1, -1, -1, 3)).unflatten(2, (4, 4))
        torsions[:, :, 3:7, :] = dihedral_features(*torsion_atoms.unbind(3))
        midpoint = 0.5 * (nitrogen + carbon)
        beta_carbon = idealized[:, :, 4, :3]
        midpoint_offset = midpoint - alpha_carbon
        direction = carbon - nitrogen
        projection = torch.sum(direction * midpoint_offset, dim=-1, keepdim=True) / torch.sum(
            midpoint_offset * midpoint_offset, dim=-1, keepdim=True
        )
        perpendicular = direction - projection * midpoint_offset
        gamma_carbon = idealized[:, :, 5, :3]
        angles = torch.stack(
            (
                angle_features(beta_carbon - alpha_carbon, midpoint_offset),
                angle_features(beta_carbon - alpha_carbon, perpendicular),
                angle_features(gamma_carbon - beta_carbon, alpha_carbon - beta_carbon),
            ),
            dim=-2,
        )
        reference = self.reference_angles.to(device=chemistry_rows.device)[chemistry_rows]
        torsions[..., 7:10, 0] = torch.sum(angles * reference, dim=-1)
        torsions[..., 7:10, 1] = angles[..., 0] * reference[..., 1] - angles[..., 1] * reference[..., 0]
        torsion_mask = torsion_mask & (~torch.isnan(torsions[..., 0])) & (~torch.isnan(torsions[..., 1]))
        torsions = torch.nan_to_num(torsions)
        alternate_torsions = torsions.clone()
        alternate_torsions[self.torsion_can_flip[chemistry_rows, :]] *= -1
        return torsions, alternate_torsions, torsion_mask, planar_mask

    @staticmethod
    def _torsion_mask(chemistry_rows: Tensor, torsion_indices: Tensor, atom_mask: Tensor | None) -> Tensor:
        r"""Mask unavailable torsions using source chemistry rows and atom observations."""
        batch_size, num_tokens = chemistry_rows.shape[:2]
        torsion_mask = torch.ones((batch_size, num_tokens, 10), dtype=torch.bool, device=chemistry_rows.device)
        torsion_mask[..., 3:7] = torsion_indices[..., -1] > 0
        torsion_mask[:, 0, 1] = False
        torsion_mask[:, -1, 0] = False
        has_beta_carbon = chemistry_rows != chemistry_profile.aa2num["GLY"]
        torsion_mask[..., 7:9] = has_beta_carbon[..., None]
        torsion_mask[..., 9] = has_beta_carbon & (chemistry_rows != chemistry_profile.aa2num["ALA"])
        torsion_mask[:, :, 9] &= (chemistry_rows != chemistry_profile.aa2num["UNK"]) & (
            chemistry_rows != chemistry_profile.aa2num["MAS"]
        )
        if atom_mask is not None:
            indices = torsion_indices.flatten(-2)
            torsion_mask[..., 3:7] &= atom_mask.gather(2, indices).unflatten(2, (4, 4)).all(dim=-1)
            if atom_mask.shape[-1] > 4:
                torsion_mask[..., 7:9] &= atom_mask[..., 4:5]
            if atom_mask.shape[-1] > 5:
                torsion_mask[:, :, 9] &= atom_mask[:, :, 5]
        return torsion_mask


class RfDiffusionAtom14Reconstruction(nn.Module):
    r"""
    Reconstruct atom14 coordinates from backbone frames and raw predicted ``(cos, sin)`` torsion pairs.

    Uses the shared protein chemistry kinematics and atom14 slot layouts.
    """

    def __init__(self) -> None:
        super().__init__()
        self.builder = RfDiffusionCoordinateBuilder()

    def forward(
        self,
        sequence: Tensor,
        coordinates: Tensor,
        alphas: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        sequence = sequence.long()
        if isinstance(coordinates, NestedTensor):
            if alphas is None:
                torsion_angle_values = torch.zeros(
                    (coordinates.values().shape[0], 10, 2),
                    dtype=coordinates.dtype,
                    device=coordinates.device,
                )
                torsion_angle_values[..., 0] = 1.0
                alphas = coordinates.packed_with_static_tail(torsion_angle_values)
            sequence_values = sequence.values()
            coordinates_values = coordinates.values()
            torsion_angle_values = alphas.values()
            builder = self.builder.to(device=coordinates.device, dtype=coordinates.dtype)
            frames_values, coordinates_out_values = builder(
                sequence_values.unsqueeze(0),
                coordinates_values.unsqueeze(0),
                torsion_angle_values.unsqueeze(0),
                non_ideal=False,
                include_hydrogens=False,
            )
            return (
                coordinates.packed_with_static_tail(frames_values[0]),
                coordinates.packed_with_static_tail(coordinates_out_values[0]),
            )
        batch_size, num_residues = coordinates.shape[:2]
        if alphas is None:
            alphas = torch.zeros((batch_size, num_residues, 10, 2), dtype=coordinates.dtype, device=coordinates.device)
            alphas[..., 0] = 1.0
        builder = self.builder.to(device=coordinates.device, dtype=coordinates.dtype)
        return builder(sequence, coordinates, alphas, non_ideal=False, include_hydrogens=False)


class RfDiffusionCoordinateBuilder(nn.Module):
    r"""Reconstruct all-atom coordinates from backbone frames and torsion predictions."""

    base_indices: Tensor
    base_transforms: Tensor
    base_coordinates: Tensor
    canonical_to_source: Tensor

    def __init__(self, canonical_to_source: Tensor | list[int] | tuple[int, ...] | None = None) -> None:
        super().__init__()
        geometry = _protein_geometry()
        source = (
            chemistry_profile.canonical_protein_chemistry_rows() if canonical_to_source is None else canonical_to_source
        )
        self.register_buffer("base_indices", geometry.base_indices.clone(), persistent=False)
        self.register_buffer("base_transforms", geometry.base_transforms.clone(), persistent=False)
        self.register_buffer("base_coordinates", geometry.base_coordinates.clone(), persistent=False)
        self.register_buffer(
            "canonical_to_source",
            torch.as_tensor(source, dtype=torch.long, device="cpu"),
            persistent=False,
        )

    def forward(
        self,
        sequence_tokens: Tensor,
        backbone_coordinates: Tensor,
        torsions: Tensor,
        non_ideal: bool = False,
        include_hydrogens: bool = True,
        *,
        source_ids: bool = False,
    ) -> tuple[Tensor, Tensor]:
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        return build_all_atom(
            chemistry_rows,
            backbone_coordinates,
            torsions,
            base_indices=self.base_indices,
            base_transforms=self.base_transforms,
            base_coordinates=self.base_coordinates,
            non_ideal=non_ideal,
            include_hydrogens=include_hydrogens,
        )


class RfDiffusionTorsionHead(nn.Module):
    r"""
    Predict ten raw ``(cos, sin)`` torsion pairs from the MSA row and node state.

    All-atom reconstruction owns pair normalization and the zero-pair identity convention.
    """

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        msa_size: int = 256,
        state_size: int = 32,
        *,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.msa_norm = LayerNorm(msa_size)
        self.msa_projection = nn.Linear(msa_size, hidden_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, hidden_size)
        self.blocks = nn.ModuleList(RfDiffusionTorsionBlock(hidden_size) for _ in range(2))
        self.output_projection = nn.Linear(hidden_size, 20)

    def forward(self, query_msa: Tensor, state: Tensor) -> Tensor:
        if isinstance(query_msa, NestedTensor):
            hidden = self.msa_projection(self.msa_norm(query_msa.values())) + self.state_projection(
                self.state_norm(state.values())
            )
            for block in self.blocks:
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    hidden = cast(Tensor, self._gradient_checkpointing_func(block.__call__, hidden))
                else:
                    hidden = block(hidden)
            output = self.output_projection(F.relu_(hidden)).unflatten(-1, (10, 2))
            return state.packed_with_static_tail(output)  # type: ignore
        hidden = self.msa_projection(self.msa_norm(query_msa)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = cast(Tensor, self._gradient_checkpointing_func(block.__call__, hidden))
            else:
                hidden = block(hidden)
        return self.output_projection(F.relu_(hidden)).unflatten(-1, (10, 2))


class RfDiffusionTorsionBlock(nn.Module):
    r"""One residual ReLU feed-forward unit in the torsion head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = F.relu(hidden)
        return hidden + self.feed_forward(hidden)


class RfDiffusionPairwiseGeometryHead(nn.Module):
    r"""Predict RFdiffusion distance and orientation logits from the pair representation."""

    def __init__(self, input_size: int, *, config: RfDiffusionPairwiseGeometryConfig | None = None) -> None:
        super().__init__()
        config = RfDiffusionPairwiseGeometryConfig() if config is None else config
        self.asymmetric_bins = (config.num_theta_bins, config.num_phi_bins)
        self.symmetric_bins = (config.num_distance_bins, config.num_omega_bins)
        self.asymmetric_projection = nn.Linear(input_size, sum(self.asymmetric_bins))
        self.symmetric_projection = nn.Linear(input_size, sum(self.symmetric_bins))

    def forward(
        self,
        pair: Tensor,
    ) -> _RfDiffusionGeometryLogits:
        if isinstance(pair, NestedTensor):
            values = pair.values()
            device = values.device
            lengths = pair.element_sizes(device="cpu", dtype=torch.long)[:, 0].to(device)
            pair_counts = lengths.square()
            total_pairs = int(pair_counts.sum())
            pair_batch = torch.repeat_interleave(
                torch.arange(lengths.numel(), device=device, dtype=torch.long),
                pair_counts,
                output_size=total_pairs,
            )
            pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)[:-1]))
            local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets.index_select(
                0, pair_batch
            )
            pair_lengths = lengths.index_select(0, pair_batch)
            row_local = local // pair_lengths
            col_local = local % pair_lengths
            transpose_index = pair_offsets.index_select(0, pair_batch) + col_local * pair_lengths + row_local
            theta_logits, phi_logits = self.asymmetric_projection(values).split(self.asymmetric_bins, dim=-1)
            symmetric_logits = self.symmetric_projection(values)
            symmetric_logits = symmetric_logits + symmetric_logits.index_select(0, transpose_index)
            distance_logits, omega_logits = symmetric_logits.split(self.symmetric_bins, dim=-1)
            return _RfDiffusionGeometryLogits(
                distance_logits=pair.packed_with_static_tail(distance_logits),
                omega_logits=pair.packed_with_static_tail(omega_logits),
                theta_logits=pair.packed_with_static_tail(theta_logits),
                phi_logits=pair.packed_with_static_tail(phi_logits),
            )
        return self._forward_dense(pair)

    def _forward_dense(self, pair: Tensor) -> _RfDiffusionGeometryLogits:
        r"""Project dense pair features to distance and orientation logits."""
        theta_logits, phi_logits = self.asymmetric_projection(pair).split(self.asymmetric_bins, dim=-1)

        symmetric_logits = self.symmetric_projection(pair)
        symmetric_logits = symmetric_logits + symmetric_logits.transpose(1, 2)
        distance_logits, omega_logits = symmetric_logits.split(self.symmetric_bins, dim=-1)
        return _RfDiffusionGeometryLogits(
            distance_logits=_channel_first(distance_logits),
            omega_logits=_channel_first(omega_logits),
            theta_logits=_channel_first(theta_logits),
            phi_logits=_channel_first(phi_logits),
        )


class RfDiffusionMaskedTokenHead(nn.Module):
    r"""Predict per-position logits over the canonical classes from the MSA representation."""

    trained_classes: Tensor

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_size, len(TOKENS))
        trained = torch.zeros(len(TOKENS), dtype=torch.bool, device="cpu")
        trained[list(STANDARD_AMINO_ACID_TOKEN_IDS)] = True
        trained[TOKEN_INDEX["X"]] = True
        self.register_buffer("trained_classes", trained, persistent=False)

    def forward(self, msa: Tensor) -> Tensor:
        if isinstance(msa, NestedTensor):
            logits = self.projection(msa.values()).masked_fill(~self.trained_classes.to(msa.device), -torch.inf)
            return msa.packed_with_static_tail(logits)
        batch_size, msa_depth, num_residues = msa.shape[:3]
        logits = self.projection(msa).masked_fill(~self.trained_classes.to(msa.device), -torch.inf).movedim(-1, 1)
        return logits.reshape(batch_size, len(TOKENS), msa_depth * num_residues)


class RfDiffusionPredictedLddtHead(nn.Module):
    r"""Predict binned per-residue pLDDT logits from the node state."""

    def __init__(self, input_size: int, num_plddt_bins: int = 50) -> None:
        super().__init__()
        self.projection = nn.Linear(input_size, num_plddt_bins)

    def forward(self, state: Tensor) -> Tensor:
        if isinstance(state, NestedTensor):
            return state.packed_with_static_tail(self.projection(state.values()))
        return self.projection(state).movedim(-1, 1)


class RfDiffusionExperimentallyResolvedHead(nn.Module):
    r"""Predict the per-residue "experimentally resolved" logit from the MSA row and node state."""

    def __init__(self, msa_size: int, state_size: int) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)
        self.projection = nn.Linear(msa_size + state_size, 1)

    def forward(self, query_msa: Tensor, state: Tensor) -> Tensor:
        if isinstance(query_msa, NestedTensor):
            normalized_query_msa = self.msa_norm(query_msa.values())
            normalized_state = self.state_norm(state.values())
            logits = self.projection(torch.cat((normalized_query_msa, normalized_state), dim=-1)).squeeze(-1)
            return query_msa.packed_with_static_tail(logits)
        normalized_query_msa = self.msa_norm(query_msa)
        normalized_state = self.state_norm(state)
        logits = self.projection(torch.cat((normalized_query_msa, normalized_state), dim=-1))
        return logits.squeeze(-1)


class RfDiffusionTranslationDiffuser:
    r"""Discrete Gaussian translation diffuser for backbone CA positions."""

    def __init__(
        self,
        num_timesteps: int,
        beta_initial: float,
        beta_final: float,
    ) -> None:
        self.num_timesteps = integer_index(num_timesteps)
        self.beta_schedule, _, _ = _beta_schedule(
            self.num_timesteps,
            beta_initial,
            beta_final,
        )

    def apply_kernel(
        self,
        coordinates: Tensor,
        t: int,
        *,
        diffusion_mask: Tensor | None = None,
        variance_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        timestep_index = t - 1
        beta_t = self.beta_schedule.to(device=coordinates.device, dtype=coordinates.dtype)[timestep_index]
        if isinstance(coordinates, NestedTensor):
            values = coordinates.values()
            ca_values = values[:, 1, :]
            mean = torch.sqrt(1 - beta_t) * ca_values
            standard_deviation = torch.sqrt(torch.ones_like(ca_values) * beta_t * variance_scale)
            rng_device = ca_values.device if generator is None else generator.device
            noise_values = draw_normal(
                ca_values.shape,
                dtype=ca_values.dtype,
                device=rng_device,
                generator=generator,
            ).to(ca_values.device)
            sampled = mean + standard_deviation * noise_values
            delta_values = sampled - ca_values
            if diffusion_mask is not None:
                mask_values = diffusion_mask.to(device=delta_values.device).bool().values()
                delta_values = delta_values.masked_fill(mask_values[:, None], 0)
            next_values = values + delta_values[:, None, :]
            return coordinates.packed_with_static_tail(next_values), coordinates.packed_with_static_tail(delta_values)
        ca_coordinates = coordinates[..., 1, :]
        _, delta = ddpm_forward_step(
            ca_coordinates,
            beta_t,
            variance_scale=variance_scale,
            generator=generator,
        )
        if diffusion_mask is not None:
            delta = delta.masked_fill(diffusion_mask.to(device=delta.device).bool().unsqueeze(-1), 0)
        return coordinates + delta.unsqueeze(-2), delta

    def diffuse_translations(
        self,
        coordinates: Tensor,
        *,
        diffusion_mask: Tensor | None = None,
        variance_scale: float = 1.0,
        num_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        bb_stack: list[Tensor] = []
        delta_stack: list[Tensor] = []
        current = coordinates
        num_steps = self.num_timesteps if num_steps is None else integer_index(num_steps)
        if not 1 <= num_steps <= self.num_timesteps:
            fail("value_invalid", RequestRef("num_steps", str(num_steps)))
        for t in range(1, num_steps + 1):
            current, delta = self.apply_kernel(
                current,
                t,
                diffusion_mask=diffusion_mask,
                variance_scale=variance_scale,
                generator=generator,
            )
            bb_stack.append(current)
            delta_stack.append(delta)
        if isinstance(current, NestedTensor):
            bb_trajectory = current.packed_with_static_tail(torch.stack([step.values() for step in bb_stack], dim=1))
            delta_trajectory = delta_stack[-1].packed_with_static_tail(  # type: ignore
                torch.stack([step.values() for step in delta_stack], dim=1)
            )
            return bb_trajectory, delta_trajectory
        return torch.movedim(torch.stack(bb_stack), 0, -3), torch.movedim(torch.stack(delta_stack), 0, -2)


class RfDiffusionRotationDiffuser(nn.Module):
    r"""
    Isotropic-Gaussian-on-SO(3) (IGSO3) rotation diffuser and reverse sampler.

    The IGSO(3) lookup table is held in non-persistent buffers with supplied or generated dtypes and values
    unchanged. Direct construction without a table calculates it once in float64.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rfdiffusion.model import RfDiffusionRotationDiffuser, calculate_igso3
        >>> raw = calculate_igso3(num_sigma=4, min_sigma=0.02, max_sigma=1.5, num_omega=8, num_terms=8)
        >>> schedule = {k: torch.as_tensor(v) for k, v in raw.items()}
        >>> diffuser = RfDiffusionRotationDiffuser(
        ...     num_timesteps=10, min_rotation_sigma=0.02, max_rotation_sigma=1.5,
        ...     min_rotation_beta=1.5, max_rotation_beta=2.5,
        ...     num_sigma=4, num_omega=8, num_terms=8, schedule="exponential", igso3_schedule=schedule,
        ... )
        >>> with torch.no_grad():
        ...     frame = torch.eye(3).unsqueeze(0)
        ...     diffuser.reverse_sample_vectorized(frame, frame, 5, 0.0).shape
        torch.Size([1, 3, 3])
        >>> direct = RfDiffusionRotationDiffuser(
        ...     num_timesteps=10, min_rotation_sigma=0.02, max_rotation_sigma=1.5,
        ...     min_rotation_beta=1.5, max_rotation_beta=2.5,
        ...     num_sigma=4, num_omega=8, num_terms=8, schedule="exponential",
        ... )
        >>> direct.cdf.shape
        torch.Size([4, 8])
    """

    cdf: Tensor
    score_norm_table: Tensor
    exp_score_norms: Tensor
    discrete_omega: Tensor
    discrete_sigma: Tensor

    def __init__(
        self,
        *,
        num_timesteps: int,
        min_rotation_sigma: float,
        max_rotation_sigma: float,
        min_rotation_beta: float,
        max_rotation_beta: float,
        num_omega: int = _NUM_IGSO3_OMEGA,
        num_sigma: int = _NUM_IGSO3_SIGMA,
        schedule: Literal["linear", "exponential"] = "linear",
        num_terms: int = 2000,
        igso3_schedule: Mapping[str, Tensor | np.ndarray] | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if schedule not in {"linear", "exponential"}:
            fail("value_invalid", RequestRef("schedule", str(schedule)))
        self.backend = backend
        self.num_timesteps = integer_index(num_timesteps)
        self.schedule = schedule
        self.min_rotation_sigma = float(min_rotation_sigma)
        self.max_rotation_sigma = float(max_rotation_sigma)
        self.min_rotation_beta = float(min_rotation_beta)
        self.max_rotation_beta = float(max_rotation_beta)
        if self.schedule == "linear":
            self.max_rotation_sigma = (
                self.min_rotation_sigma
                + self.min_rotation_beta
                + 0.5 * (self.max_rotation_beta - self.min_rotation_beta)
            )
        self.num_omega = integer_index(num_omega)
        self.num_sigma = integer_index(num_sigma)
        self.num_terms = integer_index(num_terms)
        self.step_size = 1 / self.num_timesteps
        if igso3_schedule is None:
            igso3_schedule = calculate_igso3(
                num_sigma=self.num_sigma,
                min_sigma=self.min_rotation_sigma,
                max_sigma=self.max_rotation_sigma,
                num_omega=self.num_omega,
                num_terms=self.num_terms,
            )
        self.register_buffer("cdf", torch.as_tensor(igso3_schedule["cdf"], device="cpu"), persistent=False)
        self.register_buffer(
            "score_norm_table",
            torch.as_tensor(igso3_schedule["score_norm"], device="cpu"),
            persistent=False,
        )
        self.register_buffer(
            "exp_score_norms",
            torch.as_tensor(igso3_schedule["exp_score_norms"], device="cpu"),
            persistent=False,
        )
        self.register_buffer(
            "discrete_omega",
            torch.as_tensor(igso3_schedule["discrete_omega"], device="cpu"),
            persistent=False,
        )
        self.register_buffer(
            "discrete_sigma",
            torch.as_tensor(igso3_schedule["discrete_sigma"], device="cpu"),
            persistent=False,
        )

    def sample(
        self,
        timesteps: np.ndarray,
        *,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if np.any(np.asarray(timesteps) == 0):
            fail("value_invalid", RequestRef("timesteps", "zero timestep"))
        device = self.discrete_omega.device
        rng_device = device if generator is None else generator.device
        all_samples = []
        for t in timesteps:
            sigma_index = int(self.timestep_to_index(int(t)))
            cdf = self.cdf[sigma_index]
            uniform = torch.rand(num_samples, device=rng_device, generator=generator)
            all_samples.append(
                _interp1d(
                    uniform.to(device=device, dtype=self.discrete_omega.dtype),
                    cdf,
                    self.discrete_omega,
                )
            )
        return torch.stack(all_samples, dim=0)

    def diffuse_frames(
        self,
        coordinates: Tensor | np.ndarray,
        *,
        timesteps: np.ndarray | None = None,
        diffusion_mask: np.ndarray | Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        device = self.discrete_omega.device
        if isinstance(coordinates, NestedTensor):
            values = coordinates.values().to(dtype=self.discrete_omega.dtype, device=device)
            if values.shape[-1] != 3:
                fail("value_invalid", RequestRef("coordinates", str(tuple(coordinates.shape))))
            t_values = np.arange(self.num_timesteps) + 1 if timesteps is None else np.asarray(timesteps, dtype=np.int64)
            atom_a_values = values[:, 0, :]
            ca_values = values[:, 1, :]
            atom_c_values = values[:, 2, :]
            rotation_true_values = rotation_from_two_vectors(
                atom_c_values - ca_values,
                atom_a_values - ca_values,
                backend=self.backend,
            )
            total = int(values.shape[0])
            sampled_rots = self.sample_vec(t_values, num_samples=total, generator=generator).to(device=device)
            if diffusion_mask is not None:
                mask = diffusion_mask.to(device=device, dtype=values.dtype)  # type: ignore
                if isinstance(mask, NestedTensor):
                    mask_values = mask.values()
                else:
                    lengths = coordinates.packed_offsets()[1:] - coordinates.packed_offsets()[:-1]
                    if int(lengths.min()) != int(lengths.max()) or mask.shape[-1] != int(lengths.max()):
                        fail("value_invalid", RequestRef("diffusion_mask", str(tuple(mask.shape))))
                    mask_values = mask.reshape(-1)
                sampled_rots = sampled_rots * (1 - mask_values.unsqueeze(0).unsqueeze(-1))
            rotation_sampled = so3_exp_map(sampled_rots.reshape(-1, 3)).reshape(len(t_values), total, 3, 3)
            rotation_perturbed = rotation_sampled @ rotation_true_values.unsqueeze(0)
            local_values = values - ca_values[:, None, :]
            perturbed = local_values.unsqueeze(0) @ rotation_sampled.transpose(-1, -2) + ca_values.unsqueeze(
                0
            ).unsqueeze(-2)
            return (
                coordinates.packed_with_static_tail(perturbed.transpose(0, 1)),
                coordinates.packed_with_static_tail(rotation_perturbed.transpose(0, 1)),
            )
        coordinate_tensor = torch.as_tensor(coordinates, dtype=self.discrete_omega.dtype, device=device)
        if coordinate_tensor.ndim < 2 or coordinate_tensor.shape[-1] != 3:
            fail("value_invalid", RequestRef("coordinates", str(tuple(coordinate_tensor.shape))))
        t_values = np.arange(self.num_timesteps) + 1 if timesteps is None else np.asarray(timesteps, dtype=np.int64)
        leading_shape = tuple(coordinate_tensor.shape[:-3])
        num_residues = int(coordinate_tensor.shape[-3])
        atom_a = coordinate_tensor[..., 0, :]
        ca_a = coordinate_tensor[..., 1, :]
        atom_c = coordinate_tensor[..., 2, :]
        R_true = rotation_from_two_vectors(atom_c - ca_a, atom_a - ca_a, backend=self.backend)
        total = math.prod(leading_shape) * num_residues if leading_shape else num_residues
        sampled_rots = self.sample_vec(t_values, num_samples=total, generator=generator)
        sampled_rots = sampled_rots.reshape(len(t_values), *leading_shape, num_residues, 3)
        if diffusion_mask is not None:
            mask = torch.as_tensor(diffusion_mask, dtype=coordinate_tensor.dtype, device=device)
            sampled_rots = sampled_rots * (1 - mask.unsqueeze(0).unsqueeze(-1))
        R_sampled = so3_exp_map(sampled_rots.reshape(-1, 3)).reshape(len(t_values), *leading_shape, num_residues, 3, 3)
        R_perturbed = R_sampled @ R_true
        local = coordinate_tensor[..., :3, :] - ca_a.unsqueeze(-2)
        perturbed = local.unsqueeze(0) @ R_sampled.transpose(-1, -2) + ca_a.unsqueeze(0).unsqueeze(-2)
        return perturbed.movedim(0, -3), R_perturbed.movedim(0, -3)

    def diffusion_coefficient(self, t: float | Tensor) -> Tensor:
        dtype = self._schedule_dtype(t)
        device = t.device if isinstance(t, Tensor) else self.discrete_sigma.device
        with torch.inference_mode(False), torch.enable_grad():
            t_tensor = (
                t.detach().to(device=device, dtype=dtype).clone()
                if isinstance(t, Tensor)
                else torch.tensor(t, device=device, dtype=dtype)
            ).requires_grad_(True)
            sigma_sq = self.sigma(t_tensor) ** 2
            grad = torch.autograd.grad(sigma_sq.sum(), t_tensor)[0]
            result = torch.sqrt(grad)
        return result.clone() if torch.is_inference_mode_enabled() else result

    def reverse_sample_vectorized(
        self,
        rotations_t: Tensor | np.ndarray,
        rotations_0: Tensor | np.ndarray,
        t: int,
        noise_level: float,
        *,
        mask: Tensor | None = None,
        return_perturb: bool = False,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        R_t_raw = torch.as_tensor(rotations_t)
        svd_dtype = torch.promote_types(R_t_raw.dtype, torch.float32) if R_t_raw.is_floating_point() else torch.float32
        R_t_t = R_t_raw.to(dtype=svd_dtype)
        R_0_t = torch.as_tensor(rotations_0, dtype=svd_dtype, device=R_t_t.device)
        with torch.autocast(device_type=R_t_t.device.type, enabled=False):
            R_0t = torch.einsum("...ij,...kj->...ik", R_t_t, R_0_t)
            rotvec = so3_log_map(so3_project_to_rotation(R_0t), backend=self.backend).to(dtype=R_t_t.dtype)
            omega_value = torch.linalg.norm(rotvec, dim=-1)
            minimum = float(self.discrete_omega[0])
            if minimum <= 0.0:
                minimum = float(torch.finfo(self.discrete_omega.dtype).eps)
            denom = omega_value.to(self.discrete_omega).clamp_min(minimum)
            score_norm = self.score_norm(t, denom)
            scale = score_norm / denom
            score = rotvec * scale.to(device=rotvec.device, dtype=rotvec.dtype)[..., None]
            rotation_diffusion_coefficient = self.diffusion_coefficient(
                torch.as_tensor(t / self.num_timesteps, dtype=svd_dtype)
            ).to(device=score.device, dtype=score.dtype)
            rng_device = score.device if generator is None else generator.device
            z = torch.randn(score.shape, dtype=score.dtype, device=rng_device, generator=generator).to(score.device)
            z = z * noise_level
            delta_r = (rotation_diffusion_coefficient**2) * self.step_size * score
            perturb_tangent = delta_r + rotation_diffusion_coefficient * math.sqrt(self.step_size) * z
            if mask is not None:
                perturb_tangent = perturb_tangent * (1 - mask.long()).to(device=perturb_tangent.device).unsqueeze(-1)
            perturb = so3_exp_map(perturb_tangent)
            if return_perturb:
                return perturb
            return torch.einsum("...ij,...jk->...ik", perturb, R_t_t)

    def sample_vec(
        self,
        timesteps: np.ndarray,
        *,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        rng_device = self.discrete_omega.device if generator is None else generator.device
        axes = torch.randn((len(timesteps), num_samples, 3), device=rng_device, generator=generator)
        axes = axes.to(device=self.discrete_omega.device, dtype=self.discrete_omega.dtype)
        axes = axes / torch.linalg.vector_norm(axes, dim=-1, keepdim=True)
        return axes * self.sample(timesteps, num_samples=num_samples, generator=generator)[..., None]

    def score_norm(self, t: int, omega: Tensor) -> Tensor:
        omega_tensor = torch.as_tensor(
            omega,
            dtype=self.discrete_omega.dtype,
            device=self.discrete_omega.device,
        )
        sigma_index = int(self.timestep_to_index(t))
        scores = self.score_norm_table[sigma_index]
        interpolated = _interp1d(omega_tensor, self.discrete_omega, scores)
        first = self.discrete_omega[0]
        if float(first) > 0.0:
            return torch.where(omega_tensor <= first, scores[0] * omega_tensor / first, interpolated)
        return torch.where(omega_tensor <= 0, torch.zeros_like(omega_tensor), interpolated)

    def sigma(self, t: Tensor | float) -> Tensor:
        t_tensor = torch.as_tensor(t, dtype=self._schedule_dtype(t))
        if torch.any(t_tensor < 0) or torch.any(t_tensor > 1):
            fail("value_invalid", RequestRef("t", str(t)))
        if self.schedule == "exponential":
            sigma = t_tensor * math.log10(self.max_rotation_sigma) + (1 - t_tensor) * math.log10(
                self.min_rotation_sigma
            )
            return 10**sigma
        return (
            self.min_rotation_sigma
            + t_tensor * self.min_rotation_beta
            + 0.5 * (t_tensor**2) * (self.max_rotation_beta - self.min_rotation_beta)
        )

    def sigma_index(self, sigma: Tensor | float) -> Tensor:
        sigma_tensor = torch.as_tensor(
            sigma,
            dtype=self.discrete_sigma.dtype,
            device=self.discrete_sigma.device,
        )
        return torch.searchsorted(self.discrete_sigma, sigma_tensor, right=True) - 1

    def timestep_to_index(self, t: int | Tensor) -> Tensor:
        dtype = self._schedule_dtype(t)
        sigma = self.sigma(torch.as_tensor(t, dtype=dtype) / self.num_timesteps).to(
            dtype=self.discrete_sigma.dtype,
            device=self.discrete_sigma.device,
        )
        return self.sigma_index(sigma)

    def _schedule_dtype(self, value: Tensor | float | int) -> torch.dtype:
        r"""Choose the working dtype for rotation schedule evaluation."""
        base_dtype = self.discrete_sigma.dtype
        if isinstance(value, Tensor) and value.is_floating_point():
            return torch.promote_types(value.dtype, base_dtype)
        return base_dtype


class RfDiffusionPoseDiffuser:
    r"""RFdiffusion forward pose diffuser coupling translation and rotation noise."""

    def __init__(
        self,
        num_timesteps: int,
        beta_initial: float,
        beta_final: float,
        min_rotation_sigma: float,
        max_rotation_sigma: float,
        min_rotation_beta: float,
        max_rotation_beta: float,
        rotation_schedule_type: Literal["linear", "exponential"],
        coordinate_scale: float,
        *,
        variance_scale: float = 1.0,
        partial_timesteps: int | None = None,
        num_terms: int = 2000,
        num_omega: int = _NUM_IGSO3_OMEGA,
        num_sigma: int = _NUM_IGSO3_SIGMA,
        igso3_schedule: Mapping[str, Tensor | np.ndarray] | None = None,
        backend: str = "auto",
    ) -> None:
        self.backend = backend
        self.num_timesteps = integer_index(num_timesteps)
        self.partial_timesteps = None if partial_timesteps is None else integer_index(partial_timesteps)
        if self.partial_timesteps is not None and not 0 < self.partial_timesteps <= self.num_timesteps:
            fail("value_invalid", RequestRef("partial_timesteps", str(partial_timesteps)))
        self.min_rotation_sigma = float(min_rotation_sigma)
        self.max_rotation_sigma = float(max_rotation_sigma)
        self.coordinate_scale = float(coordinate_scale)
        self.variance_scale = float(variance_scale)
        self.translation_diffuser = RfDiffusionTranslationDiffuser(
            self.num_timesteps,
            beta_initial,
            beta_final,
        )
        self.rotation_diffuser = RfDiffusionRotationDiffuser(
            num_timesteps=self.num_timesteps,
            min_rotation_sigma=self.min_rotation_sigma,
            max_rotation_sigma=self.max_rotation_sigma,
            schedule=rotation_schedule_type,
            min_rotation_beta=min_rotation_beta,
            max_rotation_beta=max_rotation_beta,
            num_terms=num_terms,
            num_omega=num_omega,
            num_sigma=num_sigma,
            igso3_schedule=igso3_schedule,
            backend=backend,
        )

    def diffuse_pose(
        self,
        coordinates: Tensor,
        atom_mask: Tensor,
        *,
        include_motif_sidechains: bool = True,
        diffusion_mask: Tensor | None = None,
        timesteps: np.ndarray | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        if isinstance(coordinates, NestedTensor):
            state_mask_values = atom_mask.values().bool().clone()
            state_mask_values[..., :3] = True
            state_mask = atom_mask.packed_with_static_tail(state_mask_values)  # type: ignore
            projected_values = project_model_coordinates(
                coordinates.values(), state_mask_values, feature="RFdiffusion forward diffusion state"
            )
            coordinates = coordinates.packed_with_static_tail(projected_values)
            values = coordinates.values()
            offsets = coordinates.packed_offsets(device=values.device, dtype=torch.long)
            lengths = offsets[1:] - offsets[:-1]
            batch_indices = coordinates.packed_batch_indices(device=values.device, dtype=torch.long)
            num_items = int(lengths.shape[0])
            if diffusion_mask is None:
                mask_values = values.new_zeros(values.shape[0])
                diffusion_mask = coordinates.packed_with_static_tail(mask_values)
            diffusion_mask_bool_values = diffusion_mask.values().to(device=values.device, dtype=torch.bool)
            mask_values = diffusion_mask_bool_values.to(dtype=values.dtype)
            ca = values[:, 1, :]
            den = values.new_zeros((num_items,))
            den.index_add_(0, batch_indices, mask_values)
            num = values.new_zeros((num_items, 3))
            num.index_add_(0, batch_indices, ca * mask_values[:, None])
            motif_center = num / den.clamp_min(1)[:, None]
            all_center = values.new_zeros((num_items, 3))
            all_center.index_add_(0, batch_indices, ca)
            all_center = all_center / lengths.to(device=values.device, dtype=values.dtype)[:, None]
            center = torch.where((den > 0)[:, None], motif_center, all_center)
            values = values - center.index_select(0, batch_indices)[:, None, :]
            coordinates = coordinates.packed_with_static_tail(values)
            true_coordinates = coordinates
            t_values = (
                np.arange(1, self.num_timesteps + 1, dtype=np.int64)
                if timesteps is None
                else np.asarray(timesteps, dtype=np.int64)
            )
            if (
                t_values.ndim != 1
                or len(t_values) == 0
                or np.any(t_values < 1)
                or np.any(t_values > self.num_timesteps)
            ):
                fail("value_invalid", RequestRef("timesteps", str(t_values.tolist())))
            max_step = int(t_values.max())
            scaled_values = values * self.coordinate_scale
            backbone = coordinates.packed_with_static_tail(scaled_values[:, :3, :])
            _diffused_T, deltas = self.translation_diffuser.diffuse_translations(
                backbone,
                diffusion_mask=diffusion_mask,
                variance_scale=self.variance_scale,
                num_steps=max_step,
                generator=generator,
            )
            delta_values = deltas.values() / self.coordinate_scale
            cumulative_values = delta_values.cumsum(dim=1)
            requested = torch.as_tensor(t_values - 1, dtype=torch.long, device=cumulative_values.device)
            cumulative_values = cumulative_values.index_select(1, requested)
            frame_coordinates, _frames = self.rotation_diffuser.diffuse_frames(
                backbone,
                diffusion_mask=diffusion_mask,
                timesteps=t_values,
                generator=generator,
            )
            frame_values = (
                frame_coordinates.values().to(device=coordinates.device, dtype=coordinates.dtype)
                / self.coordinate_scale
            )
            diffused_bb_values = frame_values + cumulative_values[:, :, None, :]
            t_steps = len(t_values)
            total = values.shape[0]
            packed_full_atom = values.new_full((total, t_steps, 27, 3), float("nan"))
            packed_full_atom[:, :, :3, :] = diffused_bb_values
            if include_motif_sidechains:
                preserve = diffusion_mask_bool_values[:, None] & atom_mask.values().to(
                    device=coordinates.device, dtype=torch.bool
                )
                packed_full_atom = torch.where(
                    preserve[:, None, :, None],
                    true_coordinates.values()[:, None, :, :],
                    packed_full_atom,
                )
            lengths = coordinates.element_sizes(device="cpu", dtype=torch.long)[:, 0]
            diffused_fa = NestedTensor.from_packed(
                packed_full_atom,
                F.pad(lengths.cumsum(0), (1, 0)),
                torch.cat(
                    (
                        torch.full((lengths.numel(), 1), t_steps, dtype=torch.long),
                        lengths[:, None],
                        torch.tensor(packed_full_atom.shape[2:], dtype=torch.long).expand(lengths.numel(), -1),
                    ),
                    dim=1,
                ),
                ragged_dims=(1,),
                batch_first=coordinates.batch_first,
                padding_value=coordinates.padding_value,
                mask_value=coordinates.mask_value,
            )
            return diffused_fa, true_coordinates
        state_mask = atom_mask.bool().clone()
        state_mask[..., :3] = True
        coordinates = project_model_coordinates(coordinates, state_mask, feature="RFdiffusion forward diffusion state")
        if diffusion_mask is None:
            diffusion_mask = torch.zeros(coordinates.shape[:-2], dtype=torch.bool, device=coordinates.device)
        diffusion_mask = diffusion_mask.to(device=coordinates.device).bool()
        mask_f = diffusion_mask.to(dtype=coordinates.dtype)
        ca = coordinates[..., 1, :]
        motif_center = (ca * mask_f.unsqueeze(-1)).sum(dim=-2) / mask_f.sum(dim=-1, keepdim=True).clamp_min(1)
        all_center = ca.mean(dim=-2)
        center = torch.where(diffusion_mask.any(dim=-1).unsqueeze(-1), motif_center, all_center)
        coordinates = coordinates - center.unsqueeze(-2).unsqueeze(-2)
        true_coordinates = coordinates  # type: ignore
        t_values = (
            np.arange(1, self.num_timesteps + 1, dtype=np.int64)
            if timesteps is None
            else np.asarray(timesteps, dtype=np.int64)
        )
        if t_values.ndim != 1 or len(t_values) == 0 or np.any(t_values < 1) or np.any(t_values > self.num_timesteps):
            fail("value_invalid", RequestRef("timesteps", str(t_values.tolist())))
        max_step = int(t_values.max())
        scaled = coordinates * self.coordinate_scale
        backbone = scaled[..., :3, :]  # type: ignore
        _diffused_T, deltas = self.translation_diffuser.diffuse_translations(
            backbone,
            diffusion_mask=diffusion_mask,
            variance_scale=self.variance_scale,
            num_steps=max_step,
            generator=generator,
        )
        deltas = deltas / self.coordinate_scale
        frame_coordinates, _frames = self.rotation_diffuser.diffuse_frames(
            backbone,
            diffusion_mask=diffusion_mask,
            timesteps=t_values,
            generator=generator,
        )
        frame_coordinates = (
            frame_coordinates.to(device=coordinates.device, dtype=coordinates.dtype) / self.coordinate_scale
        )
        translation_time_axis = deltas.ndim - 2
        cum_delta = deltas.cumsum(dim=translation_time_axis)
        requested = torch.as_tensor(t_values - 1, dtype=torch.long, device=cum_delta.device)
        cum_delta = cum_delta.index_select(translation_time_axis, requested)
        diffused_bb = frame_coordinates + cum_delta.unsqueeze(-2)
        diffused_bb = diffused_bb.movedim(diffused_bb.ndim - 3, 0)
        t_steps = diffused_bb.shape[0]
        leading_shape = tuple(diffused_bb.shape[1:-3])
        num_residues = int(diffused_bb.shape[-3])
        diffused_fa = torch.full(  # type: ignore
            (t_steps, *leading_shape, num_residues, 27, 3),
            float("nan"),
            dtype=coordinates.dtype,
            device=coordinates.device,
        )
        diffused_fa[..., :3, :] = diffused_bb
        if include_motif_sidechains:
            preserve = diffusion_mask[..., None] & atom_mask.to(device=coordinates.device, dtype=torch.bool)
            diffused_fa = torch.where(  # type: ignore
                preserve.unsqueeze(0).unsqueeze(-1),
                true_coordinates.unsqueeze(0),
                diffused_fa,
            )
        return diffused_fa, true_coordinates


class RfDiffusionSampler:
    r"""PyTorch reverse-diffusion loop over dense batched or ragged nested RFdiffusion inputs."""

    def __init__(
        self,
        config: RfDiffusionConfig,
        *,
        denoiser: RfDiffusionDenoiser,
        atom14_reconstruction: RfDiffusionAtom14Reconstruction,
        igso3_schedule: Mapping[str, Tensor | np.ndarray] | None = None,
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
        symmetry_recenter: bool = True,
        symmetry_radius_angstrom: float = 10.0,
        guidance_scale: float = 10.0,
        guidance_decay: str = "constant",
        backend: str = "auto",
    ) -> None:
        self.backend = backend
        final_step = integer_index(final_step)
        partial_steps = None if partial_steps is None else integer_index(partial_steps)
        if not 1 <= final_step <= config.diffuser.num_timesteps:
            fail("value_invalid", RequestRef("final_step", str(final_step)))
        if partial_steps is not None and not 1 <= partial_steps <= config.diffuser.num_timesteps:
            fail("value_invalid", RequestRef("partial_steps", str(partial_steps)))
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            fail("value_invalid", RequestRef("guidance_scale", str(guidance_scale)))
        if guidance_decay not in {"constant", "linear", "quadratic", "cubic"}:
            fail("value_invalid", RequestRef("guidance_decay", str(guidance_decay)))
        self.config = config
        self.denoiser = denoiser
        self.atom14_reconstruction = atom14_reconstruction
        self.igso3_schedule = igso3_schedule
        self.final_step = final_step
        self.partial_steps = partial_steps
        self.noise_scale_ca = float(noise_scale_ca)
        self.final_noise_scale_ca = self.noise_scale_ca if final_noise_scale_ca is None else float(final_noise_scale_ca)
        self.ca_noise_schedule = ca_noise_schedule
        self.noise_scale_frame = float(noise_scale_frame)
        self.final_noise_scale_frame = (
            self.noise_scale_frame if final_noise_scale_frame is None else float(final_noise_scale_frame)
        )
        self.frame_noise_schedule = frame_noise_schedule
        if ca_noise_schedule not in ("constant", "linear"):
            fail("value_invalid", RequestRef("ca_noise_schedule", str(ca_noise_schedule)))
        if frame_noise_schedule not in ("constant", "linear"):
            fail("value_invalid", RequestRef("frame_noise_schedule", str(frame_noise_schedule)))
        if (
            ca_noise_schedule == "constant"
            and final_noise_scale_ca is not None
            and self.final_noise_scale_ca != self.noise_scale_ca
        ):
            fail("value_invalid", RequestRef("final_noise_scale_ca", str(self.final_noise_scale_ca)))
        if (
            frame_noise_schedule == "constant"
            and final_noise_scale_frame is not None
            and self.final_noise_scale_frame != self.noise_scale_frame
        ):
            fail("value_invalid", RequestRef("final_noise_scale_frame", str(self.final_noise_scale_frame)))
        self.align_motif = align_motif
        self.self_conditioning = self_conditioning
        self.symmetric_self_conditioning = symmetric_self_conditioning
        self.symmetry_recenter = symmetry_recenter
        self.symmetry_radius_angstrom = float(symmetry_radius_angstrom)
        self.guidance_scale = float(guidance_scale)
        self.guidance_decay = guidance_decay

    def sample(
        self,
        input: RfDiffusionInput,
        *,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionSamplingOutput:
        return self._sample_normalized(
            input,
            num_sampling_steps=num_sampling_steps,
            return_trajectory=return_trajectory,
            generator=generator,
        )

    def _make_diffuser(self, num_timesteps: int) -> RfDiffusionPoseDiffuser:
        r"""Construct the coupled translation-and-rotation forward diffuser."""
        config = self.config.diffuser
        return RfDiffusionPoseDiffuser(
            num_timesteps=num_timesteps,
            beta_initial=config.beta_initial,
            beta_final=config.beta_final,
            min_rotation_sigma=config.min_rotation_sigma,
            max_rotation_sigma=config.max_rotation_sigma,
            min_rotation_beta=config.min_rotation_beta,
            max_rotation_beta=config.max_rotation_beta,
            rotation_schedule_type=config.rotation_schedule_type,
            coordinate_scale=config.coordinate_scale,
            partial_timesteps=self.partial_steps,
            num_sigma=config.num_sigma,
            num_omega=config.num_omega,
            igso3_schedule=self.igso3_schedule,
            backend=self.backend,
        )

    def _make_sampler_step(
        self,
        *,
        diffuser: RfDiffusionPoseDiffuser,
        guidance: RfDiffusionPotentialInput | None,
    ) -> RfDiffusionSamplerStep:
        r"""Construct the reverse-diffusion pose updater."""
        config = self.config.diffuser
        return RfDiffusionSamplerStep(
            num_timesteps=diffuser.num_timesteps,
            diffuser=diffuser,
            beta_initial=config.beta_initial,
            beta_final=config.beta_final,
            noise_scale_ca=self.noise_scale_ca,
            final_noise_scale_ca=self.final_noise_scale_ca,
            ca_noise_schedule=self.ca_noise_schedule,
            noise_scale_frame=self.noise_scale_frame,
            final_noise_scale_frame=self.final_noise_scale_frame,
            frame_noise_schedule=self.frame_noise_schedule,
            coordinate_scale=config.coordinate_scale,
            partial_timesteps=self.partial_steps,
            guidance=guidance,
            guidance_scale=self.guidance_scale,
            guidance_decay=self.guidance_decay,
            backend=self.backend,
        )

    def _preprocess(
        self,
        residue_type_features: Tensor,
        noisy_coordinates: Tensor,
        timestep: int,
        *,
        noisy_coordinate_mask: Tensor,
        residue_index: Tensor,
        chain_index: Tensor,
        fixed_structure_mask: Tensor,
        diffuser: RfDiffusionPoseDiffuser,
        previous_prediction: Tensor | None,
        secondary_structure: Tensor,
        block_adjacency: Tensor,
        hotspot_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Build batched MSA, template, and self-conditioning features for one reverse-diffusion step."""
        preprocess = self.config.preprocess
        dtype = residue_type_features.dtype
        batch_size, num_residues = residue_type_features.shape[:2]
        hotspot_input, secondary_structure_input, block_adjacency_input = _preprocess_feature_flags(preprocess)
        latent_msa_features, full_msa_features = _base_msa_features(residue_type_features)
        visible_features, masked = _visible_residue_features(residue_type_features)
        time = _template_time_feature(
            timestep,
            diffuser.num_timesteps,
            fixed_structure_mask,
            dtype,
        )
        template_single_features = _template_single_features(
            visible_features if isinstance(visible_features, NestedTensor) else visible_features[:, None],
            time,
            hotspot_mask,
            secondary_structure,
            hotspot_input=hotspot_input,
            secondary_structure_input=secondary_structure_input,
        )
        (
            template_coordinates,
            template_pair_features,
            template_torsion_features,
            template_coordinate_mask,
        ) = _template_inputs(
            noisy_coordinates,
            noisy_coordinate_mask,
            fixed_structure_mask,
            masked,
            residue_index,
            chain_index,
            template_single_features,
            sidechain_input=preprocess.sidechain_input,
            pair_distance_min=preprocess.pair_distance_min,
            pair_distance_max=preprocess.pair_distance_max,
            pair_distance_bins=preprocess.pair_distance_bins,
            backend=self.backend,
        )
        noisy_coordinates_input = (
            template_coordinates if isinstance(template_coordinates, NestedTensor) else template_coordinates[:, 0]
        )
        if self.self_conditioning:
            if previous_prediction is not None and (
                timestep < diffuser.num_timesteps and timestep != self.partial_steps
            ):
                if isinstance(previous_prediction, NestedTensor):
                    previous_values = previous_prediction.values()
                    zeros_values = previous_values.new_zeros((previous_values.shape[0], 24, 3))
                    template_coordinates = previous_prediction.packed_with_static_tail(
                        torch.cat((previous_values, zeros_values), dim=-2)
                    )
                    mask_values = torch.zeros(
                        (template_coordinates.values().shape[0], 27),
                        dtype=torch.bool,
                        device=template_coordinates.device,
                    )
                    mask_values[..., :3] = True
                    template_coordinate_mask = previous_prediction.packed_with_static_tail(mask_values)
                else:
                    previous_coordinates = previous_prediction.unsqueeze(1)
                    zeros = previous_coordinates.new_zeros((batch_size, 1, num_residues, 24, 3))
                    template_coordinates = torch.cat((previous_coordinates, zeros), dim=-2)
                    template_coordinate_mask = torch.zeros_like(template_coordinates[..., 0], dtype=torch.bool)
                    template_coordinate_mask[..., :3] = True
                template_pair_features = _template_pair_features(
                    template_coordinates,
                    coordinate_mask=template_coordinate_mask,
                    min_distance=preprocess.pair_distance_min,
                    max_distance=preprocess.pair_distance_max,
                    num_distance_bins=preprocess.pair_distance_bins,
                    backend=self.backend,
                )
            else:
                template_pair_features = torch.zeros_like(template_pair_features)
                template_coordinates = torch.zeros_like(template_coordinates)
                template_coordinate_mask = torch.zeros_like(template_coordinate_mask)
        if block_adjacency_input:
            if isinstance(template_pair_features, NestedTensor):
                template_pair_features = template_pair_features.packed_with_static_tail(
                    torch.cat(
                        (
                            template_pair_features.values(),
                            block_adjacency.values().to(dtype=template_pair_features.dtype),
                        ),
                        dim=-1,
                    )
                )
            else:
                template_pair_features = torch.cat(
                    (
                        template_pair_features,
                        block_adjacency[:, None].to(dtype=template_pair_features.dtype),
                    ),
                    dim=-1,
                )
        return (
            latent_msa_features,
            full_msa_features,
            residue_type_features,
            noisy_coordinates_input,
            template_single_features,
            template_pair_features,
            template_coordinates,
            template_torsion_features,
            template_coordinate_mask,
        )

    def _sample_normalized(
        self,
        input: RfDiffusionInput,
        *,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionSamplingOutput:
        r"""Run reverse diffusion on the normalized model inputs."""
        active_steps = (
            self.config.diffuser.num_timesteps if num_sampling_steps is None else integer_index(num_sampling_steps)
        )
        if active_steps <= 0:
            fail("value_invalid", RequestRef("num_sampling_steps", str(active_steps)))
        stop_t = self.final_step
        batch_size = input.residue_type_features.shape[0]
        is_nested = isinstance(input.noisy_coordinates, NestedTensor)
        mask_sequence = input.sequence_visible_mask
        mask_structure = input.motif_mask
        diffusion_mask = mask_structure
        diffuser = self._make_diffuser(active_steps)
        num_residues = input.noisy_coordinates.shape[1]
        if is_nested:
            noisy_values = input.noisy_coordinates.values()
            coordinate_values = input.noisy_coordinate_mask.values()
            total_residues = noisy_values.shape[0]
            coordinates27_values = noisy_values.new_full((total_residues, 27, 3), float("nan"))
            coordinates27_values[:, :14, :] = noisy_values.masked_fill(~coordinate_values[..., None], float("nan"))
            coordinates27 = input.noisy_coordinates.packed_with_static_tail(coordinates27_values)  # type: ignore
            atom_mask_values = torch.zeros((total_residues, 27), dtype=torch.bool, device=coordinates27_values.device)
            atom_mask_values[:, :14] = coordinate_values
            atom_mask = input.noisy_coordinate_mask.packed_with_static_tail(atom_mask_values)  # type: ignore
            original_sequence = input.residue_type_features.packed_with_static_tail(  # type: ignore
                input.residue_type_features.values().argmax(dim=-1)
            )
            fallback_values = torch.isfinite(coordinates27_values[:, 1, :]).all(dim=-1)
            batch_indices = coordinates27.packed_batch_indices(device=coordinates27_values.device, dtype=torch.long)
            offsets = coordinates27.packed_offsets(device=coordinates27_values.device, dtype=torch.long)
            num_items = int(offsets.shape[0] - 1)
            diffusion_mask_values = diffusion_mask.values().to(device=coordinates27_values.device, dtype=torch.bool)
            motif_counts = coordinates27_values.new_zeros((num_items,), dtype=torch.long)
            motif_counts.index_add_(0, batch_indices, diffusion_mask_values.to(dtype=torch.long))
            has_motif = motif_counts > 0
            center_mask_bool = torch.where(
                has_motif.index_select(0, batch_indices), diffusion_mask_values, fallback_values
            )
            center_mask = coordinates27.packed_with_static_tail(center_mask_bool)
            center_mask_values = center_mask_bool.to(dtype=coordinates27_values.dtype)
            center_ca = torch.where(
                center_mask_bool[:, None],
                coordinates27_values[:, 1, :],
                torch.zeros_like(coordinates27_values[:, 1, :]),
            )
            center_den = coordinates27_values.new_zeros((num_items,))
            center_den.index_add_(0, batch_indices, center_mask_values)
            center_num = coordinates27_values.new_zeros((num_items, 3))
            center_num.index_add_(0, batch_indices, center_ca)
            center = center_num / center_den.clamp_min(1)[:, None]
            center = torch.where((center_den > 0)[:, None], center, torch.zeros_like(center))
        else:
            coordinates27 = input.noisy_coordinates.new_full((batch_size, num_residues, 27, 3), float("nan"))
            coordinates27[..., :14, :] = input.noisy_coordinates.masked_fill(
                ~input.noisy_coordinate_mask[..., None],
                float("nan"),
            )
            atom_mask = torch.zeros((batch_size, num_residues, 27), dtype=torch.bool, device=coordinates27.device)
            atom_mask[..., :14] = input.noisy_coordinate_mask
            original_sequence = input.residue_type_features.argmax(dim=-1)
            fallback_mask = torch.isfinite(coordinates27[..., 1, :]).all(dim=-1)
            center_mask = torch.where(diffusion_mask.any(dim=-1, keepdim=True), diffusion_mask, fallback_mask)
            center_values = torch.where(
                center_mask[..., None],
                coordinates27[..., 1, :],
                torch.zeros_like(coordinates27[..., 1, :]),
            )
            center = center_values.sum(dim=1) / center_mask.sum(dim=1, keepdim=True).clamp_min(1)
            center = torch.where(center_mask.any(dim=-1, keepdim=True), center, torch.zeros_like(center))
        if self.partial_steps is not None:
            available = (
                input.noisy_coordinate_mask.values()[..., :3].all()
                if is_nested
                else input.noisy_coordinate_mask[..., :3].all()
            )
            if not bool(available):
                fail("value_invalid", RequestRef("partial_diffusion", "unobserved N/CA/C coordinates"))
            initial_coordinates = coordinates27
        else:
            initial_coordinates = (
                _initial_coordinates(coordinates27) if is_nested else _initial_coordinates(coordinates27[:, None])[:, 0]
            )

        trajectory_steps = active_steps
        if self.partial_steps is not None:
            if self.partial_steps > trajectory_steps:
                fail("value_invalid", RequestRef("partial_steps", str(self.partial_steps)))
            trajectory_steps = self.partial_steps
        start_t = trajectory_steps
        if not 1 <= stop_t <= start_t:
            fail("value_invalid", RequestRef("final_step", str(stop_t)))
        if is_nested:
            sequence_values = original_sequence.values()
            mask_values_sequence = mask_sequence.values() if isinstance(mask_sequence, NestedTensor) else mask_sequence
            sequence_values = torch.where(
                mask_values_sequence.bool(),
                sequence_values,
                torch.full_like(sequence_values, TOKEN_INDEX["<mask>"]),
            )
            one_hot = _one_hot_sequence(sequence_values, dtype=input.residue_type_features.dtype)
            residue_type_features = input.residue_type_features.packed_with_static_tail(one_hot)  # type: ignore
        else:
            residue_type_features = original_sequence.clone()
            residue_type_features[~mask_sequence] = TOKEN_INDEX["<mask>"]
            residue_type_features = _one_hot_sequence(
                residue_type_features,
                dtype=input.residue_type_features.dtype,
            )
        diffused, _clean = diffuser.diffuse_pose(
            initial_coordinates,
            atom_mask,
            diffusion_mask=diffusion_mask,
            timesteps=np.arange(1, start_t + 1),
            include_motif_sidechains=self.config.preprocess.motif_sidechain_input,
            generator=generator,
        )
        if is_nested:
            noisy_coordinates = input.noisy_coordinates.packed_with_static_tail(diffused.values()[:, -1, :14, :])  # type: ignore
            noisy_coordinate_mask_values = input.noisy_coordinate_mask.values().clone()
            noisy_coordinate_mask_values[:, :3] = True
            if self.config.preprocess.motif_sidechain_input:
                noisy_coordinate_mask_values[:, 3:] = (
                    input.noisy_coordinate_mask.values()[:, 3:] & diffusion_mask.values()[..., None]
                )
            noisy_coordinate_mask = input.noisy_coordinate_mask.packed_with_static_tail(noisy_coordinate_mask_values)  # type: ignore
        else:
            noisy_coordinates = diffused[-1, ..., :14, :]
            # Diffusion constructs every backbone. Only retained motif sidechains are observed.
            noisy_coordinate_mask = torch.zeros_like(input.noisy_coordinate_mask)
            noisy_coordinate_mask[..., :3] = True
            if self.config.preprocess.motif_sidechain_input:
                noisy_coordinate_mask[..., 3:] = input.noisy_coordinate_mask[..., 3:] & diffusion_mask[..., None]
        has_symmetry = input.symmetry_residue_index.numel() > 0
        symmetry_rows = input.symmetry_residue_index.to(device=input.noisy_coordinates.device)
        if has_symmetry:
            noisy_coordinates, residue_type_features = _apply_rfdiffusion_symmetry(
                noisy_coordinates,
                residue_type_features,
                symmetry_rows,
                input.symmetry_rotation,
                input.symmetry_radial_axis,
                input.symmetry_radial_mask,
                recenter=self.symmetry_recenter,
                radius_angstrom=self.symmetry_radius_angstrom,
            )
            if isinstance(noisy_coordinate_mask, NestedTensor):
                (
                    row_global,
                    row_base_global,
                    _row_item,
                    _row_unit,
                    _row_unit_local,
                    _row_lengths,
                    _total_rows,
                    _total_units,
                ) = _symmetry_packed_layout(symmetry_rows, noisy_coordinate_mask, device=noisy_coordinate_mask.device)
                mask_values = noisy_coordinate_mask.values()
                base_mask = mask_values.index_select(0, row_base_global)
                noisy_coordinate_mask = noisy_coordinate_mask.packed_with_static_tail(
                    mask_values.index_copy(0, row_global, base_mask.to(dtype=mask_values.dtype))
                )
            else:
                units = symmetry_rows.shape[0]
                noisy_coordinate_mask[:, symmetry_rows.reshape(-1)] = (
                    noisy_coordinate_mask[:, symmetry_rows[0]]
                    .unsqueeze(1)
                    .expand(-1, units, -1, -1)
                    .reshape(batch_size, -1, noisy_coordinate_mask.shape[-1])
                )
        guidance = input.potentials if _has_rfdiffusion_potentials(input.potentials) else None
        sampler_step = self._make_sampler_step(
            diffuser=diffuser,
            guidance=guidance,
        )

        if return_trajectory:
            timesteps: list[int] = []
            plddt_trajectory: list[Tensor] = []
            denoised_trajectory: list[Tensor] = []
            next_coordinates_trajectory: list[Tensor] = []
        previous_prediction: Tensor | None = None
        residue_index = input.residue_index
        chain_index = input.chain_index
        if has_symmetry:
            residue_index = _symmetry_residue_index(residue_index, symmetry_rows)
        secondary_structure = input.secondary_structure
        block_adjacency = input.block_adjacency
        hotspot_mask = input.hotspot_mask
        cyclic_mask = input.cyclic_mask
        for timestep in range(start_t, stop_t - 1, -1):
            (
                latent_msa_features,
                full_msa_features,
                denoiser_residue_type_features,
                noisy_coordinates_input,
                template_single_features,
                template_pair_features,
                template_coordinates,
                template_torsion_features,
                template_coordinate_mask,
            ) = self._preprocess(
                residue_type_features,
                noisy_coordinates,
                timestep,
                noisy_coordinate_mask=noisy_coordinate_mask,
                residue_index=residue_index,
                chain_index=chain_index,
                fixed_structure_mask=mask_structure,
                diffuser=diffuser,
                previous_prediction=previous_prediction,
                secondary_structure=secondary_structure,
                block_adjacency=block_adjacency,
                hotspot_mask=hotspot_mask,
            )
            denoiser_coordinate_mask = (
                noisy_coordinate_mask.packed_with_static_tail(
                    F.pad(noisy_coordinate_mask.values(), (0, 13), value=False)
                )
                if is_nested
                else F.pad(noisy_coordinate_mask, (0, 13), value=False)
            )
            output = self.denoiser(
                latent_msa_features,
                full_msa_features,
                denoiser_residue_type_features,
                noisy_coordinates_input,
                residue_index,
                template_single_features=template_single_features,
                template_pair_features=template_pair_features,
                template_coordinates=template_coordinates,
                template_torsion_features=template_torsion_features,
                coordinate_mask=denoiser_coordinate_mask,
                template_coordinate_mask=template_coordinate_mask,
                previous_msa=None,
                previous_pair=None,
                previous_state=None,
                fixed_structure_mask=diffusion_mask,
                cyclic_mask=cyclic_mask,
            )
            predicted_backbone = output.backbone_coordinates
            torsion_angles = output.torsion_angles
            plddt = output.plddt_fraction
            if is_nested:
                sequence_tokens = denoiser_residue_type_features.packed_with_static_tail(  # type: ignore
                    denoiser_residue_type_features.values().argmax(dim=-1)
                )
            else:
                sequence_tokens = denoiser_residue_type_features.argmax(dim=-1)
            _frames, predicted_all_atom_coordinates = self.atom14_reconstruction(
                sequence_tokens, predicted_backbone, torsion_angles
            )
            if is_nested:
                predicted_coordinates = predicted_all_atom_coordinates.packed_with_static_tail(
                    predicted_all_atom_coordinates.values()[:, :14, :]
                )
            else:
                predicted_coordinates = predicted_all_atom_coordinates[..., :14, :]
            if has_symmetry and self.self_conditioning and self.symmetric_self_conditioning:
                symmetric_coordinates, _symmetric_residue_type_features = _apply_rfdiffusion_symmetry(
                    predicted_coordinates,
                    residue_type_features,
                    symmetry_rows,
                    input.symmetry_rotation,
                    input.symmetry_radial_axis,
                    input.symmetry_radial_mask,
                    recenter=self.symmetry_recenter,
                    radius_angstrom=self.symmetry_radius_angstrom,
                )
                if is_nested:
                    previous_prediction = symmetric_coordinates.packed_with_static_tail(  # type: ignore
                        symmetric_coordinates.values()[:, :3, :]
                    ).detach()
                else:
                    previous_prediction = symmetric_coordinates[..., :3, :].detach()
                _frames, predicted_all_atom_coordinates = self.atom14_reconstruction(
                    sequence_tokens,
                    previous_prediction,
                    torsion_angles,
                )
                if is_nested:
                    predicted_coordinates = predicted_all_atom_coordinates.packed_with_static_tail(
                        predicted_all_atom_coordinates.values()[:, :14, :]
                    )
                else:
                    predicted_coordinates = predicted_all_atom_coordinates[..., :14, :]
            else:
                previous_prediction = predicted_backbone.detach()
                if isinstance(previous_prediction, NestedTensor):
                    previous_prediction = (
                        previous_prediction.packed_with_static_tail(previous_prediction.values())
                        if previous_prediction.ragged_dims
                        else previous_prediction.clone()
                    )
            denoised_coordinates = predicted_coordinates
            if timestep > stop_t:
                noisy_coordinates, denoised_coordinates = sampler_step.get_next_pose(
                    noisy_coordinates=noisy_coordinates,
                    predicted_coordinates=predicted_coordinates,
                    t=timestep,
                    diffusion_mask=diffusion_mask,
                    align_motif=self.align_motif,
                    include_motif_sidechains=self.config.preprocess.motif_sidechain_input,
                    generator=generator,
                )
            else:
                noisy_coordinates = predicted_coordinates
            if has_symmetry:
                noisy_coordinates, residue_type_features = _apply_rfdiffusion_symmetry(
                    noisy_coordinates,
                    residue_type_features,
                    symmetry_rows,
                    input.symmetry_rotation,
                    input.symmetry_radial_axis,
                    input.symmetry_radial_mask,
                    recenter=self.symmetry_recenter,
                    radius_angstrom=self.symmetry_radius_angstrom,
                )
            final_plddt = plddt
            final_denoised_coordinates = denoised_coordinates
            final_next_coordinates = noisy_coordinates
            if return_trajectory:
                timesteps.append(timestep)
                plddt_trajectory.append(final_plddt.detach())
                denoised_trajectory.append(final_denoised_coordinates.detach())
                next_coordinates_trajectory.append(final_next_coordinates.detach())
        if is_nested:
            final_values = final_next_coordinates.values()
            center_values = center.index_select(0, batch_indices)
            coordinates_out = final_next_coordinates.packed_with_static_tail(final_values + center_values[:, None, :])
            if return_trajectory:
                num_trajectory_steps = len(timesteps)
                timesteps_tensor = (
                    torch.tensor(timesteps, dtype=torch.int64, device=input.noisy_coordinates.device)
                    .unsqueeze(0)
                    .expand(batch_size, -1)
                )
                plddt_values = torch.stack([step.values() for step in plddt_trajectory], dim=1)
                trajectory_lengths = plddt_trajectory[-1].element_sizes(device="cpu", dtype=torch.long)[:, 0]  # type: ignore
                trajectory_offsets = F.pad(trajectory_lengths.cumsum(0), (1, 0))
                trajectory_steps = torch.full((trajectory_lengths.numel(), 1), num_trajectory_steps, dtype=torch.long)  # type: ignore
                plddt_trajectory_tensor = NestedTensor.from_packed(
                    plddt_values,
                    trajectory_offsets,
                    torch.cat((trajectory_steps, trajectory_lengths[:, None]), dim=1),  # type: ignore
                    ragged_dims=(1,),
                    batch_first=plddt_trajectory[-1].batch_first,  # type: ignore
                    padding_value=plddt_trajectory[-1].padding_value,  # type: ignore
                    mask_value=plddt_trajectory[-1].mask_value,  # type: ignore
                )
                denoised_values = torch.stack([step.values() for step in denoised_trajectory], dim=1)
                denoised_values = denoised_values + center_values[:, None, None, :]
                denoised_trajectory_tensor = NestedTensor.from_packed(
                    denoised_values,
                    trajectory_offsets,
                    torch.cat(
                        (  # type: ignore
                            trajectory_steps,
                            trajectory_lengths[:, None],
                            torch.tensor(denoised_values.shape[2:], dtype=torch.long).expand(
                                trajectory_lengths.numel(), -1
                            ),
                        ),
                        dim=1,
                    ),
                    ragged_dims=(1,),
                    batch_first=denoised_trajectory[-1].batch_first,  # type: ignore
                    padding_value=denoised_trajectory[-1].padding_value,  # type: ignore
                    mask_value=denoised_trajectory[-1].mask_value,  # type: ignore
                )
                next_values = torch.stack([step.values() for step in next_coordinates_trajectory], dim=1)
                next_values = next_values + center_values[:, None, None, :]
                next_trajectory_tensor = NestedTensor.from_packed(
                    next_values,
                    trajectory_offsets,
                    torch.cat(
                        (  # type: ignore
                            trajectory_steps,
                            trajectory_lengths[:, None],
                            torch.tensor(next_values.shape[2:], dtype=torch.long).expand(
                                trajectory_lengths.numel(), -1
                            ),
                        ),
                        dim=1,
                    ),
                    ragged_dims=(1,),
                    batch_first=next_coordinates_trajectory[-1].batch_first,  # type: ignore
                    padding_value=next_coordinates_trajectory[-1].padding_value,  # type: ignore
                    mask_value=next_coordinates_trajectory[-1].mask_value,  # type: ignore
                )
                trajectory = RfDiffusionTrajectory(
                    timesteps=timesteps_tensor,
                    plddt_fraction=plddt_trajectory_tensor,
                    predicted_clean_coordinates=denoised_trajectory_tensor,
                    next_step_coordinates=next_trajectory_tensor,
                    batch_size=[batch_size],
                )
                return RfDiffusionSamplingOutput(
                    coordinates=coordinates_out,
                    plddt_fraction=final_plddt,
                    trajectory=trajectory,
                    batch_size=[batch_size],
                )
            return RfDiffusionSamplingOutput(
                coordinates=coordinates_out,
                plddt_fraction=final_plddt,
                trajectory=None,
                batch_size=[batch_size],
            )
        added_center = center[:, None, None, :]
        if return_trajectory:
            timesteps_tensor = (
                torch.tensor(timesteps, dtype=torch.int64, device=input.noisy_coordinates.device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )
            trajectory_center = center[:, None, None, None, :]
            trajectory = RfDiffusionTrajectory(
                timesteps=timesteps_tensor,
                plddt_fraction=torch.stack(plddt_trajectory, dim=1),
                predicted_clean_coordinates=torch.stack(denoised_trajectory, dim=1) + trajectory_center,
                next_step_coordinates=torch.stack(next_coordinates_trajectory, dim=1) + trajectory_center,
                batch_size=[batch_size],
            )
            return RfDiffusionSamplingOutput(
                coordinates=final_next_coordinates + added_center,
                plddt_fraction=final_plddt,
                trajectory=trajectory,
                batch_size=[batch_size],
            )
        return RfDiffusionSamplingOutput(
            coordinates=final_next_coordinates + added_center,
            plddt_fraction=final_plddt,
            trajectory=None,
            batch_size=[batch_size],
        )


class RfDiffusionSamplerStep:
    r"""Reverse RFdiffusion pose updater stepping ``x_t`` toward ``x_{t-1}``."""

    def __init__(
        self,
        num_timesteps: int,
        diffuser: RfDiffusionPoseDiffuser,
        *,
        beta_initial: float,
        beta_final: float,
        noise_scale_ca: float,
        final_noise_scale_ca: float | None,
        ca_noise_schedule: Literal["constant", "linear"],
        noise_scale_frame: float,
        final_noise_scale_frame: float | None,
        frame_noise_schedule: Literal["constant", "linear"],
        coordinate_scale: float,
        partial_timesteps: int | None,
        guidance: RfDiffusionPotentialInput | None,
        guidance_scale: float,
        guidance_decay: str,
        backend: str = "auto",
    ) -> None:
        self.backend = backend
        self.num_timesteps = integer_index(num_timesteps)
        self.partial_timesteps = None if partial_timesteps is None else integer_index(partial_timesteps)
        if self.partial_timesteps is not None and not 0 < self.partial_timesteps <= self.num_timesteps:
            fail("value_invalid", RequestRef("partial_timesteps", str(partial_timesteps)))
        self.diffuser = diffuser
        self.beta_initial = float(beta_initial)
        self.beta_final = float(beta_final)
        self.coordinate_scale = float(coordinate_scale)
        self.noise_scale_ca = float(noise_scale_ca)
        self.final_noise_scale_ca = self.noise_scale_ca if final_noise_scale_ca is None else float(final_noise_scale_ca)
        self.ca_noise_schedule = ca_noise_schedule
        self.noise_scale_frame = float(noise_scale_frame)
        self.final_noise_scale_frame = (
            self.noise_scale_frame if final_noise_scale_frame is None else float(final_noise_scale_frame)
        )
        self.frame_noise_schedule = frame_noise_schedule
        if (
            ca_noise_schedule == "constant"
            and final_noise_scale_ca is not None
            and self.final_noise_scale_ca != self.noise_scale_ca
        ):
            fail("value_invalid", RequestRef("final_noise_scale_ca", str(self.final_noise_scale_ca)))
        if (
            frame_noise_schedule == "constant"
            and final_noise_scale_frame is not None
            and self.final_noise_scale_frame != self.noise_scale_frame
        ):
            fail("value_invalid", RequestRef("final_noise_scale_frame", str(self.final_noise_scale_frame)))
        self.guidance = guidance
        self.guidance_scale = guidance_scale
        self.guidance_decay = guidance_decay
        self.schedule, _, self.alpha_bar_schedule = _beta_schedule(
            self.num_timesteps,
            self.beta_initial,
            self.beta_final,
        )

    @staticmethod
    def align_prediction_to_noisy_motif(
        predicted_coordinates: Tensor, final_coordinates: Tensor, diffusion_mask: Tensor, *, backend: str = "auto"
    ) -> Tensor:
        r"""Align batched or single residual predictions onto their fixed motif coordinates."""
        if isinstance(predicted_coordinates, NestedTensor):
            device = predicted_coordinates.device
            predicted_values = predicted_coordinates.values()
            final_values = final_coordinates.values()
            mask_values = diffusion_mask.to(device=device).bool().values()
            if not bool(mask_values.any()):
                return predicted_coordinates
            output_dtype = predicted_coordinates.dtype
            working_dtype = torch.promote_types(
                torch.float32, torch.promote_types(predicted_coordinates.dtype, final_coordinates.dtype)
            )
            working_predicted = predicted_values.to(dtype=working_dtype)
            working_final = final_values.to(device=device, dtype=working_dtype)
            atom_mask = ~torch.isnan(predicted_values)
            offsets = predicted_coordinates.packed_offsets(device=device, dtype=torch.long)
            batch_indices = predicted_coordinates.packed_batch_indices(device=device, dtype=torch.long)
            num_items = int(offsets.shape[0] - 1)
            weights = mask_values.to(dtype=working_dtype)
            source_points = working_predicted[:, :3, :].reshape(-1, 3)
            target_points = working_final[:, :3, :].reshape(-1, 3)
            point_batch = batch_indices.unsqueeze(1).expand(-1, 3).reshape(-1)
            point_weight = weights.unsqueeze(1).expand(-1, 3).reshape(-1)
            source_points = source_points.masked_fill(
                (point_weight == 0)[:, None] & ~torch.isfinite(source_points), 0.0
            )
            target_points = target_points.masked_fill(
                (point_weight == 0)[:, None] & ~torch.isfinite(target_points), 0.0
            )
            counts = working_predicted.new_zeros((num_items,))
            counts.index_add_(0, point_batch, point_weight)
            source_sum = working_predicted.new_zeros((num_items, 3))
            source_sum.index_add_(0, point_batch, source_points * point_weight[:, None])
            target_sum = working_predicted.new_zeros((num_items, 3))
            target_sum.index_add_(0, point_batch, target_points * point_weight[:, None])
            present = counts > 0
            source_centroid = torch.where(
                present[:, None], source_sum / counts.clamp_min(1)[:, None], torch.zeros_like(source_sum)
            )
            target_centroid = torch.where(
                present[:, None], target_sum / counts.clamp_min(1)[:, None], torch.zeros_like(target_sum)
            )
            source_centered = source_points - source_centroid.index_select(0, point_batch)
            target_centered = target_points - target_centroid.index_select(0, point_batch)
            products = target_centered.unsqueeze(-1) * source_centered.unsqueeze(-2)
            covariance = working_predicted.new_zeros((num_items, 3, 3))
            covariance.index_add_(0, point_batch, products * point_weight[:, None, None])
            covariance = torch.where(
                present[:, None, None],
                covariance / counts.clamp_min(1)[:, None, None],
                torch.zeros_like(covariance),
            )
            with torch.autocast(device_type=predicted_coordinates.device.type, enabled=False):
                u, _, vh = _linalg_svd(covariance, driver="gesvd" if covariance.is_cuda else None)
                rotation, _ = proper_svd_rotation(u, vh)
                flat = torch.nan_to_num(working_predicted).reshape(-1, 3)
                atom_batch = batch_indices.unsqueeze(1).expand(-1, 14).reshape(-1)
                centered = flat - source_centroid.index_select(0, atom_batch)
                aligned = torch.einsum(
                    "nij,nj->ni", rotation.index_select(0, atom_batch), centered
                ) + target_centroid.index_select(0, atom_batch)
            aligned = aligned.reshape_as(working_predicted)
            aligned = torch.where(atom_mask, aligned, torch.full_like(aligned, float("nan"))).to(dtype=output_dtype)
            present_residue = present.index_select(0, batch_indices)
            final = torch.where(present_residue[:, None, None], aligned, predicted_values)
            return predicted_coordinates.packed_with_static_tail(final)
        leading = predicted_coordinates.shape[:-3]
        coordinate_shape = predicted_coordinates.shape[-3:]
        predictions = predicted_coordinates.reshape(-1, *coordinate_shape)
        finals = final_coordinates.reshape(-1, *coordinate_shape)
        masks = diffusion_mask.reshape(-1, diffusion_mask.shape[-1])
        has_motif = masks.any(dim=-1)
        if not bool(has_motif.any()):
            return predicted_coordinates
        output_dtype = predicted_coordinates.dtype
        working_dtype = torch.promote_types(
            torch.float32, torch.promote_types(predicted_coordinates.dtype, final_coordinates.dtype)
        )
        working_predictions = predictions.to(dtype=working_dtype)
        working_finals = finals.to(dtype=working_dtype)
        atom_mask = ~torch.isnan(predictions)
        weights = masks.unsqueeze(-1).expand(-1, -1, 3).reshape(predictions.shape[0], -1).to(dtype=working_dtype)
        source = working_predictions[..., :3, :].reshape(predictions.shape[0], -1, 3)
        target = working_finals[..., :3, :].reshape(predictions.shape[0], -1, 3)
        with torch.autocast(device_type=predicted_coordinates.device.type, enabled=False):
            rotation, prediction_centroid, target_centroid = kabsch_transform(
                source=source,
                target=target,
                weight=weights,
                backend=backend,
            )
            flat = torch.nan_to_num(working_predictions).reshape(predictions.shape[0], -1, 3)
            aligned = (flat - prediction_centroid) @ rotation.mT + target_centroid
        aligned = aligned.reshape_as(working_predictions)
        aligned = torch.where(atom_mask, aligned, torch.full_like(aligned, float("nan")))
        aligned = aligned.to(dtype=output_dtype)
        aligned = torch.where(has_motif[:, None, None, None], aligned, predictions)
        return aligned.reshape(*leading, *coordinate_shape)

    def get_next_pose(
        self,
        noisy_coordinates: Tensor,
        predicted_coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor,
        *,
        align_motif: bool = True,
        include_motif_sidechains: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        if isinstance(diffusion_mask, NestedTensor):
            diffusion_mask = diffusion_mask.packed_with_static_tail(
                diffusion_mask.values().to(device=noisy_coordinates.device, dtype=torch.bool)
            )
        else:
            diffusion_mask = diffusion_mask.to(device=noisy_coordinates.device).bool()
        if align_motif and bool(
            diffusion_mask.values().any() if isinstance(diffusion_mask, NestedTensor) else diffusion_mask.any()
        ):
            predicted_coordinates = self.align_prediction_to_noisy_motif(
                predicted_coordinates, noisy_coordinates, diffusion_mask, backend=self.backend
            )
        if isinstance(predicted_coordinates, NestedTensor):
            predicted_coordinates = predicted_coordinates.packed_with_static_tail(
                predicted_coordinates.values().to(device=noisy_coordinates.device, dtype=noisy_coordinates.dtype)
            )
        else:
            predicted_coordinates = predicted_coordinates.to(
                device=noisy_coordinates.device, dtype=noisy_coordinates.dtype
            )
        noise_scale_ca = _noise_scale(
            t,
            self.num_timesteps,
            self.noise_scale_ca,
            self.final_noise_scale_ca,
            self.ca_noise_schedule,
        )
        _out, ca_deltas = _next_alpha_carbon(
            noisy_coordinates,
            predicted_coordinates,
            t,
            diffusion_mask,
            coordinate_scale=self.coordinate_scale,
            beta_schedule=self.schedule,
            alpha_bar_schedule=self.alpha_bar_schedule,
            noise_scale=noise_scale_ca,
            generator=generator,
        )
        noise_scale_frame = _noise_scale(
            t,
            self.num_timesteps,
            self.noise_scale_frame,
            self.final_noise_scale_frame,
            self.frame_noise_schedule,
        )
        frames_next = _next_frames(
            noisy_coordinates,
            predicted_coordinates,
            t,
            diffuser=self.diffuser,
            diffusion_mask=diffusion_mask,
            noise_scale=noise_scale_frame,
            backend=self.backend,
            generator=generator,
        )
        if self.guidance is not None and self.guidance_scale:
            with torch.inference_mode(False), torch.enable_grad():
                guided_coordinates = noisy_coordinates.detach().clone().requires_grad_(True)
                potential = _rfdiffusion_potential(self.guidance, guided_coordinates, backend=self.backend)
                gradient = torch.autograd.grad(potential, guided_coordinates)[0].sum(dim=-2)
            if isinstance(gradient, NestedTensor):
                mask_values = diffusion_mask.to(device=gradient.device).bool().values()
                gradient = gradient.packed_with_static_tail(gradient.values().masked_fill(mask_values[:, None], 0))
            else:
                gradient = gradient.masked_fill(diffusion_mask.unsqueeze(-1), 0)
            fraction = t / self.num_timesteps
            decay = {
                "constant": 1.0,
                "linear": fraction,
                "quadratic": fraction**2,
                "cubic": fraction**3,
            }[self.guidance_decay]
            ca_deltas = ca_deltas + self.guidance_scale * decay * gradient
        if isinstance(frames_next, NestedTensor):
            frames_next = frames_next.packed_with_static_tail(frames_next.values() + ca_deltas.values()[:, None, :])
        else:
            frames_next = frames_next + ca_deltas.unsqueeze(-2)
        if isinstance(noisy_coordinates, NestedTensor):
            fullatom_values = noisy_coordinates.values().new_full(noisy_coordinates.values().shape, float("nan"))
            fullatom_values[:, :3, :] = frames_next.values()
            if include_motif_sidechains:
                mask_values = diffusion_mask.to(device=noisy_coordinates.device).bool().values()
                fullatom_values = torch.where(mask_values[:, None, None], noisy_coordinates.values(), fullatom_values)
            return noisy_coordinates.packed_with_static_tail(fullatom_values), predicted_coordinates
        fullatom_next = torch.full_like(noisy_coordinates, float("nan"))
        fullatom_next[..., :3, :] = frames_next
        if include_motif_sidechains:
            fullatom_next = torch.where(
                diffusion_mask[..., None, None],
                noisy_coordinates[..., :14, :],
                fullatom_next,
            )
        return fullatom_next[..., :14, :], predicted_coordinates


def rfdiffusion_secondary_structure(calpha: Tensor, *, backend: str = "auto") -> Tensor:
    r"""
    Assign helix, strand, and loop secondary-structure labels from alpha-carbon coordinates.

    Args:
        calpha: Single-chain alpha-carbon coordinates with shape ``(N, 3)`` in angstroms.
        backend: Execution backend forwarded to geometric primitives.

    Returns:
        Integer secondary-structure labels ``(N,)`` with ``0`` (helix), ``1`` (strand), and ``2`` (loop).
    """
    num_residues = calpha.shape[0]
    labels = torch.full((num_residues,), 2, dtype=torch.int64, device=calpha.device)
    if num_residues < 5:
        return labels

    d2 = calpha.new_full((num_residues,), float("nan"))
    d3 = calpha.new_full((num_residues,), float("nan"))
    d4 = calpha.new_full((num_residues,), float("nan"))
    radius_angle = calpha.new_full((num_residues,), float("nan"))
    torsion = calpha.new_full((num_residues,), float("nan"))
    for index in range(1, num_residues - 1):
        d2[index] = torch.linalg.vector_norm(calpha[index + 1] - calpha[index - 1])
        left = calpha[index - 1] - calpha[index]
        right = calpha[index + 1] - calpha[index]
        radius_angle[index] = torch.acos(
            torch.dot(left, right) / (torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right))
        )
    for index in range(1, num_residues - 2):
        d3[index] = torch.linalg.vector_norm(calpha[index + 2] - calpha[index - 1])
        torsion[index] = dihedral_angle(
            calpha[index - 1], calpha[index], calpha[index + 1], calpha[index + 2], backend=backend
        )
    for index in range(1, num_residues - 3):
        d4[index] = torch.linalg.vector_norm(calpha[index + 3] - calpha[index - 1])

    degrees = math.pi / 180
    potential_helix = ((d3 >= 4.8) & (d3 <= 5.8) & (d4 >= 5.8) & (d4 <= 7.0)) | (
        (radius_angle >= 77 * degrees)
        & (radius_angle <= 101 * degrees)
        & (torsion >= 30 * degrees)
        & (torsion <= 70 * degrees)
    )
    helix = torch.zeros(num_residues, dtype=torch.bool, device=calpha.device)
    consecutive = 0
    for index in range(num_residues):
        if bool(potential_helix[index]):
            consecutive += 1
        else:
            if consecutive >= 5:
                helix[index - consecutive : index] = True
            consecutive = 0
    for index in torch.where(helix)[0].tolist():
        labels[index] = 0
        if index > 0 and (
            4.8 <= float(d3[index - 1]) <= 5.8 or 77 * degrees <= float(radius_angle[index - 1]) <= 101 * degrees
        ):
            labels[index - 1] = 0
        if index + 1 < num_residues and (
            4.8 <= float(d3[index + 1]) <= 5.8 or 77 * degrees <= float(radius_angle[index + 1]) <= 101 * degrees
        ):
            labels[index + 1] = 0

    potential_strand = ((d2 >= 6.1) & (d2 <= 7.3) & (d3 >= 9.0) & (d3 <= 10.8) & (d4 >= 11.3) & (d4 <= 13.5)) | (
        (radius_angle >= 110 * degrees)
        & (radius_angle <= 138 * degrees)
        & (
            ((torsion >= -180 * degrees) & (torsion <= -125 * degrees))
            | ((torsion >= 145 * degrees) & (torsion <= 180 * degrees))
        )
    )
    strand = torch.zeros(num_residues, dtype=torch.bool, device=calpha.device)
    consecutive = 0
    contacts = 0
    for index in range(num_residues):
        if bool(potential_strand[index]):
            consecutive += 1
            distances = torch.linalg.vector_norm(calpha - calpha[index], dim=-1)
            contacts += int(((distances >= 4.2) & (distances <= 5.2)).sum())
        else:
            if consecutive >= 4 or (consecutive == 3 and contacts >= 5):
                strand[index - consecutive : index] = True
            consecutive = 0
            contacts = 0
    for index in torch.where(strand)[0].tolist():
        labels[index] = 1
        if index > 0 and 9.0 <= float(d3[index - 1]) <= 10.8:
            labels[index - 1] = 1
        if index + 1 < num_residues and 9.0 <= float(d3[index + 1]) <= 10.8:
            labels[index + 1] = 1
    return labels


def _se3_parameters(config: Any) -> dict[str, int]:
    r"""Build shared SE(3)-Transformer keyword arguments from canonical configuration fields."""
    return {
        "num_blocks": int(config.num_blocks),
        "hidden_size": int(config.hidden_size),
        "num_degrees": int(config.num_degrees),
        "num_attention_heads": int(config.num_attention_heads),
        "channel_reduction_factor": int(config.channel_reduction_factor),
        "input_scalar_size": int(config.input_scalar_size),
        "output_scalar_size": int(config.output_scalar_size),
        "input_vector_size": int(config.input_vector_size),
        "output_vector_size": int(config.output_vector_size),
        "edge_size": int(config.edge_size),
    }


def _cdist(x: Tensor, y: Tensor) -> Tensor:
    r"""Compute pairwise distances, promoting CPU half/bfloat16 inputs for unsupported kernels."""
    dtype = x.dtype
    if x.device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
        return torch.cdist(x.to(dtype=torch.float32), y.to(dtype=torch.float32)).to(dtype=dtype)
    return torch.cdist(x, y)


def _linalg_svd(matrix: Tensor, *, driver: str | None = None) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute SVD in a supported linear-algebra dtype and restore the input dtype."""
    dtype = matrix.dtype
    work = matrix.to(dtype=torch.promote_types(dtype, torch.float32))
    if driver is None:
        u, singular, vh = torch.linalg.svd(work)
    else:
        u, singular, vh = torch.linalg.svd(work, driver=driver)
    return u.to(dtype=dtype), singular.to(dtype=dtype), vh.to(dtype=dtype)


def _zero_linear(linear: nn.Linear) -> None:
    r"""Zero a linear projection's weight and bias."""
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)


def _zero_bias(linear: nn.Linear) -> None:
    r"""Zero the bias of a linear layer in place."""
    nn.init.zeros_(linear.bias)


def _one_hot_lookup(one_hot: Tensor, embedding: nn.Embedding) -> Tensor:
    r"""Look up embedding rows via a one-hot matmul, including soft residue-type features."""
    return torch.matmul(one_hot, embedding.weight)


def _channel_first(logits: Tensor) -> Tensor:
    r"""Move the last (channel) axis of ``logits`` to position 1, matching the channel-first head convention."""
    return logits.movedim(-1, 1)


def _query_state_update(msa: Tensor, state: Tensor) -> Tensor:
    r"""Add the projected node ``state`` into the query (row 0) slot of ``msa``."""
    query_index = torch.zeros(1, dtype=torch.long, device=state.device)
    return msa.index_add(1, query_index, state)


def _plddt_fraction(logits: Tensor) -> Tensor:
    r"""Decode confidence logits to expected pLDDT fractions in ``[0, 1]``."""
    if isinstance(logits, NestedTensor):
        num_plddt_bins = int(logits.shape[-1])
        bins = torch.linspace(1.0 / num_plddt_bins, 1.0, num_plddt_bins, dtype=logits.dtype, device=logits.device)
        values = categorical_expectation(logits.values().softmax(dim=-1), bins)
        return logits.packed_with_static_tail(values)
    num_plddt_bins = logits.shape[1]
    bins = torch.linspace(1.0 / num_plddt_bins, 1.0, num_plddt_bins, dtype=logits.dtype, device=logits.device)
    return categorical_expectation(logits.movedim(1, -1).softmax(dim=-1), bins)


def _initialize_relu_transition(transition: FeedForwardTransition) -> None:
    r"""Initialize a ReLU feed-forward transition with Kaiming-normal input weights and zero output weights."""
    nn.init.kaiming_normal_(transition.feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(transition.feed_forward.input_projection.bias)
    nn.init.zeros_(transition.feed_forward.output_projection.weight)
    nn.init.zeros_(transition.feed_forward.output_projection.bias)


def _interp1d(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    r"""Linearly interpolate increasing one-dimensional samples, clamping out-of-range queries to endpoints."""
    index = torch.searchsorted(xp, x, right=True).clamp(1, xp.shape[-1] - 1)
    left = xp[index - 1]
    right = xp[index]
    slope = (fp[index] - fp[index - 1]) / (right - left)
    interpolated = fp[index - 1] + slope * (x - left)
    interpolated = torch.where(x <= xp[0], fp[0], interpolated)
    return torch.where(x >= xp[-1], fp[-1], interpolated)


def _initial_frames(coordinates: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build identity rotations, CA translations, and CA-centered local coordinates from backbone coordinates."""
    if isinstance(coordinates, NestedTensor):
        values = coordinates.values()
        total = values.shape[0]
        rotations = (
            torch.eye(3, device=coordinates.device, dtype=coordinates.dtype).reshape(1, 3, 3).expand(total, -1, -1)
        )
        translations = values[:, 1, :]
        local_coordinates = values - translations[:, None, :]
        return (
            coordinates.packed_with_static_tail(rotations),
            coordinates.packed_with_static_tail(translations),
            coordinates.packed_with_static_tail(local_coordinates),
        )
    batch_size, num_residues = coordinates.shape[:2]
    rotations = (
        torch.eye(3, device=coordinates.device, dtype=coordinates.dtype)
        .reshape(1, 1, 3, 3)
        .expand(batch_size, num_residues, -1, -1)
    )
    translations = coordinates[:, :, 1]
    local_coordinates = coordinates - translations.unsqueeze(-2)
    return rotations, translations, local_coordinates


def _apply_rigid_transform(points: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    r"""Apply rigid transforms to dense or packed coordinate values."""
    if not any(isinstance(value, NestedTensor) for value in (points, rotation, translation)):
        return apply_rigid_transform(points, rotation, translation)
    reference = next(value for value in (points, rotation, translation) if isinstance(value, NestedTensor))
    if not isinstance(points, NestedTensor):
        result = apply_rigid_transform(points, rotation.values(), translation.values())
        return reference.packed_with_static_tail(result)
    result = apply_rigid_transform(points.values(), rotation.values(), translation.values())
    return reference.packed_with_static_tail(result)


def _radial_basis(distances: Tensor) -> Tensor:
    r"""Expand pairwise distances over the 36-bin RFdiffusion radial basis spanning ``[0, 20]`` angstroms."""
    return radial_basis(distances, num_bins=36, lower_bound=0.0, upper_bound=20.0)


def _backbone_ca_radial_features(coordinates: Tensor) -> Tensor:
    r"""Return 36 continuous Gaussian features of backbone CA-CA distances across ``[0, 20]`` angstroms."""
    if isinstance(coordinates, NestedTensor):
        ca = coordinates[..., 1, :]
        return _radial_basis(_cdist(ca, ca))
    return _radial_basis(_cdist(coordinates[:, :, 1], coordinates[:, :, 1]))


@cache
def _protein_geometry() -> _RfDiffusionProteinGeometry:
    r"""Build the reference frames and torsion tables for the protein chemistry profile."""
    profile = chemistry_profile
    num_rows = len(profile.aa2long)
    num_atoms = len(profile.aa2long[0])
    base_indices = torch.zeros((num_rows, num_atoms), dtype=torch.long, device="cpu")
    torsion_indices = torch.zeros((num_rows, 4, 4), dtype=torch.long, device="cpu")
    torsion_can_flip = torch.zeros((num_rows, 10), dtype=torch.bool, device="cpu")
    # Ideal protein geometry is a deterministic reference table; model conversion casts these buffers.
    geometry_dtype = torch.get_default_dtype()
    base_coordinates = torch.ones((num_rows, num_atoms, 4), dtype=geometry_dtype, device="cpu")
    base_transforms = torch.eye(4, dtype=geometry_dtype, device="cpu").repeat(num_rows, 7, 1, 1)
    reference_angles = torch.ones((num_rows, 3, 2), dtype=geometry_dtype, device="cpu")
    x_axis = base_coordinates.new_tensor([1.0, 0.0, 0.0])
    for row, atom_names in enumerate(profile.aa2long):
        positions = base_coordinates[row, :, :3]
        for name, base, coordinates in profile.ideal_coords[row]:
            index = atom_names.index(name)
            base_indices[row, index] = base  # type: ignore
            positions[index] = positions.new_tensor(coordinates)
        transforms = base_transforms[row]
        transforms[1, :3, :3] = make_frame(positions[0] - positions[1], x_axis)
        transforms[1, :3, 3] = positions[0]
        transforms[2, :3, :3] = make_frame(positions[2] - positions[1], positions[1] - positions[0])
        transforms[2, :3, 3] = positions[2]
        for index, names in enumerate(profile.torsions[row]):
            if names is None:
                continue
            indices = [atom_names.index(name) for name in names]
            torsion_indices[row, index] = torsion_indices.new_tensor(indices)
            torsion_can_flip[row, index + 3] = any(
                position != profile.aa2longalt[row].index(name) for position, name in zip(indices, names, strict=True)
            )
            first, second, third, _ = indices
            if index == 0 or (index == 2 and row in (profile.aa2num["TYR"], profile.aa2num["HIS"])):
                frame = make_frame(positions[third] - positions[second], positions[first] - positions[second])
            else:
                frame = make_frame(positions[third], -x_axis)
            transforms[index + 3, :3, :3] = frame
            transforms[index + 3, :3, 3] = positions[third]
        midpoint = 0.5 * (positions[0] + positions[2])
        direction = positions[2] - positions[0]
        perpendicular = direction - torch.dot(direction, midpoint) / torch.dot(midpoint, midpoint) * midpoint
        reference_angles[row, 0] = angle_features(positions[4] - positions[1], midpoint - positions[1])
        reference_angles[row, 1] = angle_features(positions[4] - positions[1], perpendicular)
        reference_angles[row, 2] = angle_features(positions[5], -x_axis)
    torsion_can_flip[profile.aa2num["HIS"], 4] = False
    return _RfDiffusionProteinGeometry(
        base_indices, base_transforms, base_coordinates, torsion_indices, torsion_can_flip, reference_angles
    )


def _initial_coordinates(template_coordinates: Tensor) -> Tensor:
    r"""Fill missing template coordinates using the shared ideal frame placed near the nearest observed CA."""
    if isinstance(template_coordinates, NestedTensor):
        legacy_template_axis = template_coordinates.ndim == 5
        if legacy_template_axis:
            sizes = template_coordinates.element_sizes(device="cpu", dtype=torch.long)
            lengths = sizes[:, 1].clone()
            raw_values = template_coordinates.values()[:, 0]
            with torch.inference_mode(False):
                offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
                shape = torch.cat(
                    (
                        lengths[:, None],
                        torch.tensor([raw_values.shape[1], raw_values.shape[2]], dtype=torch.long).expand(
                            lengths.numel(), 2
                        ),
                    ),
                    dim=1,
                )
            coordinates = NestedTensor.from_packed(
                raw_values,
                offsets,
                shape,
                ragged_dims=(0,),
                batch_first=template_coordinates.batch_first,
                padding_value=template_coordinates.padding_value,
                mask_value=template_coordinates.mask_value,
            )
        else:
            coordinates = template_coordinates
        values = coordinates.values()
        offsets = coordinates.packed_offsets(device=values.device, dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        batch_indices = coordinates.packed_batch_indices(device=values.device, dtype=torch.long)
        num_items = int(lengths.shape[0])
        total = values.shape[0]
        init = INIT_CRDS.to(device=values.device, dtype=values.dtype).reshape(1, 27, 3).expand(total, -1, -1).clone()

        def pack_result(result: Tensor) -> Tensor:
            if not legacy_template_axis:
                return coordinates.packed_with_static_tail(result)
            with torch.inference_mode(False):
                old_offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
                old_shape = torch.cat(
                    (
                        torch.ones((lengths.numel(), 1), dtype=torch.long),
                        lengths[:, None],
                        torch.tensor(result.shape[1:], dtype=torch.long).expand(lengths.numel(), len(result.shape) - 1),
                    ),
                    dim=1,
                )
            return NestedTensor.from_packed(
                result.unsqueeze(1),
                old_offsets,
                old_shape,
                ragged_dims=(1,),
                batch_first=template_coordinates.batch_first,
                padding_value=template_coordinates.padding_value,
                mask_value=template_coordinates.mask_value,
            )

        if bool(torch.isnan(values).all()):
            return pack_result(init)
        missing = torch.isnan(values[:, :3, :]).any(dim=-1).any(dim=-1)
        observed = ~missing
        positions = torch.arange(total, device=values.device) - offsets.index_select(0, batch_indices)
        ca = torch.where(observed[:, None], values[:, 1, :], torch.zeros_like(values[:, 1, :]))
        observed_f = observed.to(dtype=values.dtype)
        counts = values.new_zeros((num_items,))
        counts.index_add_(0, batch_indices, observed_f)
        center_sum = values.new_zeros((num_items, 3))
        center_sum.index_add_(0, batch_indices, ca * observed_f[:, None])
        center = center_sum / counts.clamp_min(1)[:, None]
        center = torch.where((counts > 0)[:, None], center, torch.zeros_like(center))
        centered = values - center.index_select(0, batch_indices)[:, None, :]
        item_start = offsets.index_select(0, batch_indices)
        item_end = offsets.index_select(0, batch_indices + 1)
        global_index = torch.arange(total, device=values.device)
        prev_candidates = torch.where(observed, global_index, torch.full_like(global_index, -1))
        prev = torch.cummax(prev_candidates, dim=0).values
        prev_valid = prev >= item_start
        next_candidates = torch.where(observed, global_index, torch.full_like(global_index, total))
        next_values = torch.flip(
            torch.cummin(torch.flip(next_candidates, dims=(0,)), dim=0).values,
            dims=(0,),
        )
        next_valid = next_values < item_end
        prev_distance = positions - (prev - item_start)
        next_distance = (next_values - item_start) - positions
        use_prev = prev_valid & (~next_valid | (prev_distance <= next_distance))
        nearest = torch.where(use_prev, prev, next_values)
        nearest = torch.where(prev_valid | next_valid, nearest, item_start)
        nearest = nearest.clamp(0, total - 1)
        offset = centered.index_select(0, nearest)[:, 1, :]
        has_observed = (counts > 0).index_select(0, batch_indices)
        offset = torch.where(has_observed[:, None], offset, torch.zeros_like(offset))
        init = init + offset[:, None, :]
        final = torch.where(missing[:, None, None], init, centered)
        return pack_result(final)
    batch_size, num_templates, num_residues = template_coordinates.shape[:3]
    init = (
        INIT_CRDS.to(device=template_coordinates.device, dtype=template_coordinates.dtype)
        .reshape(1, 1, 1, 27, 3)
        .repeat(batch_size, num_templates, num_residues, 1, 1)
    )
    if torch.isnan(template_coordinates).all():
        return init
    missing = torch.isnan(template_coordinates[:, :, :, :3]).any(dim=-1).any(dim=-1)
    center_ca = weighted_mean(
        template_coordinates[:, :, :, 1].movedim(-2, -1), (~missing).unsqueeze(-2), backend="eager"
    )
    # Empty templates keep the ideal frame; they have no observed centroid.
    center_ca = torch.where((~missing).any(dim=-1, keepdim=True), center_ca, torch.zeros_like(center_ca))
    centered_coordinates = template_coordinates - center_ca.reshape(batch_size, num_templates, 1, 1, 3)
    observed = ~missing
    positions = torch.arange(num_residues, device=template_coordinates.device)
    prev_candidates = torch.where(observed, positions, torch.full_like(positions, -1))
    prev = torch.cummax(prev_candidates, dim=-1).values
    next_candidates = torch.where(observed, positions, torch.full_like(positions, num_residues))
    next_values = torch.flip(
        torch.cummin(torch.flip(next_candidates, dims=(-1,)), dim=-1).values,
        dims=(-1,),
    )
    prev_valid = prev >= 0
    next_valid = next_values < num_residues
    prev_distance = positions - prev
    next_distance = next_values - positions
    use_prev = prev_valid & (~next_valid | (prev_distance <= next_distance))
    nearest = torch.where(use_prev, prev, next_values)
    nearest = torch.where(prev_valid | next_valid, nearest, torch.zeros_like(nearest))
    nearest = nearest.clamp(0, num_residues - 1)
    ca_coordinates = centered_coordinates[..., 1, :]
    offset = torch.gather(ca_coordinates, 2, nearest[..., None].expand(-1, -1, -1, 3))
    offset = offset * observed.any(dim=-1, keepdim=True).unsqueeze(-1).to(dtype=offset.dtype)
    init = init + offset.unsqueeze(-2)
    return torch.where(missing[..., None, None], init, centered_coordinates)


def _geometry_converter(device: torch.device, dtype: torch.dtype) -> RfDiffusionCoordinateConverter:
    r"""Return a cached shared protein torsion converter on the active device and dtype."""
    key = (device, dtype)
    converter = _GEOMETRY_CONVERTERS.get(key)
    if converter is None:
        converter = RfDiffusionCoordinateConverter().to(device=device, dtype=dtype)
        _GEOMETRY_CONVERTERS[key] = converter
    return converter


def _sequence_separation_dense(residue_index: Tensor, cyclic: Tensor | None = None) -> Tensor:
    r"""Build signed sequence-neighbor edge features on dense residue indices."""
    sequence_separation = residue_index[:, None, :] - residue_index[:, :, None]
    neigh = torch.where(torch.abs(sequence_separation) > 1, torch.zeros_like(sequence_separation), sequence_separation)

    cyclic_mask = _cyclic_mask(cyclic, residue_index)
    if cyclic_mask is not None:
        chain_indices = _chain_indices(residue_index)
        same_chain_mask = chain_indices[:, :, None] == chain_indices[:, None, :]
        positions = torch.arange(residue_index.shape[1], device=residue_index.device)
        earlier = positions[None, None, :] < positions[None, :, None]
        later = positions[None, None, :] > positions[None, :, None]
        cyclic_peers = same_chain_mask & cyclic_mask[:, None, :]
        first = cyclic_mask & ~(cyclic_peers & earlier).any(dim=-1)
        last = cyclic_mask & ~(cyclic_peers & later).any(dim=-1)
        forward_closure = last[:, :, None] & first[:, None, :] & same_chain_mask
        reverse_closure = first[:, :, None] & last[:, None, :] & same_chain_mask
        neigh = torch.where(forward_closure, torch.ones_like(neigh), neigh)
        neigh = torch.where(reverse_closure, -torch.ones_like(neigh), neigh)
    return neigh.unsqueeze(-1)


def _sequence_separation(residue_index: Tensor, cyclic: Tensor | None = None) -> Tensor:
    r"""Build signed sequence-neighbor edge features, closing terminal links on cyclic chains."""
    if isinstance(residue_index, NestedTensor):
        device = residue_index.device
        values = residue_index.values()
        lengths = residue_index.element_sizes(device="cpu", dtype=torch.long)[:, 0]
        lengths_dev = lengths.to(device)
        offsets = torch.cat((lengths_dev.new_zeros(1), lengths_dev.cumsum(0)))
        token_batch = residue_index.packed_batch_indices(device=device, dtype=torch.long)
        token_local = residue_index.packed_local_indices(device=device, dtype=torch.long)
        pair_counts = lengths_dev.square()
        total_pairs = int(pair_counts.sum())
        pair_batch = torch.repeat_interleave(
            torch.arange(lengths_dev.numel(), device=device, dtype=torch.long),
            pair_counts,
            output_size=total_pairs,
        )
        pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)[:-1]))
        local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets.index_select(0, pair_batch)
        pair_lengths = lengths_dev.index_select(0, pair_batch)
        row_token = offsets.index_select(0, pair_batch) + local // pair_lengths
        col_token = offsets.index_select(0, pair_batch) + local % pair_lengths
        sequence_separation = values.index_select(0, col_token) - values.index_select(0, row_token)
        neigh = torch.where(
            torch.abs(sequence_separation) > 1, torch.zeros_like(sequence_separation), sequence_separation
        )
        if cyclic is not None:
            if isinstance(cyclic, NestedTensor):
                cyclic_values = cyclic.values().to(device=device, dtype=torch.bool)
            else:
                cyclic_tensor = cyclic.to(device=device, dtype=torch.bool)
                token_count = values.shape[0]
                if cyclic_tensor.ndim == 0:
                    cyclic_values = cyclic_tensor.expand(token_count)
                elif cyclic_tensor.ndim == 1:
                    if cyclic_tensor.shape[0] == 1:
                        cyclic_values = cyclic_tensor.expand(token_count)
                    elif cyclic_tensor.shape[0] == token_count:
                        cyclic_values = cyclic_tensor
                    else:
                        cyclic_values = cyclic_tensor.index_select(0, token_local)
                else:
                    if cyclic_tensor.shape[0] == 1:
                        cyclic_tensor = cyclic_tensor.expand(int(residue_index.shape[0]), -1)
                    cyclic_values = cyclic_tensor[token_batch, token_local]
            chain_values = _chain_indices(residue_index).values()
            same_chain = chain_values.index_select(0, row_token) == chain_values.index_select(0, col_token)
            col_cycle = cyclic_values.index_select(0, col_token)
            row_position = token_local.index_select(0, row_token)
            col_position = token_local.index_select(0, col_token)
            earlier = col_position < row_position
            later = col_position > row_position
            cyclic_peers = same_chain & col_cycle
            earlier_counts = torch.zeros(values.shape[0], dtype=torch.long, device=device).index_add_(
                0, row_token, (cyclic_peers & earlier).to(dtype=torch.long)
            )
            later_counts = torch.zeros(values.shape[0], dtype=torch.long, device=device).index_add_(
                0, row_token, (cyclic_peers & later).to(dtype=torch.long)
            )
            first = cyclic_values & (earlier_counts == 0)
            last = cyclic_values & (later_counts == 0)
            forward_closure = last.index_select(0, row_token) & first.index_select(0, col_token) & same_chain
            reverse_closure = first.index_select(0, row_token) & last.index_select(0, col_token) & same_chain
            neigh = torch.where(forward_closure, torch.ones_like(neigh), neigh)
            neigh = torch.where(reverse_closure, -torch.ones_like(neigh), neigh)
        return residue_index.packed_with_square_lengths(neigh.unsqueeze(-1), lengths)
    return _sequence_separation_dense(residue_index, cyclic)


def _planar_angle(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    r"""Compute the planar angle at vertex ``b`` of point triples ``(a, b, c)`` in radians."""
    v = a - b
    w = c - b
    v = v / torch.norm(v, dim=-1, keepdim=True)
    w = w / torch.norm(w, dim=-1, keepdim=True)
    return torch.acos(torch.sum(v * w, dim=-1))


def _backbone_pair_geometry(
    coordinates: Tensor,
    *,
    coordinate_mask: Tensor | None = None,
    max_distance: float,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Convert N/CA/C backbone coordinates into pairwise CB distance and orientation geometry."""
    if coordinate_mask is None:
        coordinate_mask = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
    coordinates = project_model_coordinates(coordinates, coordinate_mask, feature="RFdiffusion backbone geometry")
    available = coordinate_mask.all(-1)
    nitrogen, alpha_carbon, carbon = coordinates[..., 0, :], coordinates[..., 1, :], coordinates[..., 2, :]
    available = available & (
        torch.linalg.vector_norm(torch.cross(carbon - alpha_carbon, nitrogen - alpha_carbon, dim=-1), dim=-1) > 0
    )
    beta_carbon = virtual_beta_carbon(nitrogen, alpha_carbon, carbon)
    distance = _cdist(beta_carbon, beta_carbon)
    distance = torch.where(torch.isnan(distance), 999.9, distance)
    distance = distance + 999.9 * banded_pair_mask(available, 0)
    valid = (distance < max_distance) & available[..., :, None] & available[..., None, :]
    connector = beta_carbon[..., None, :, :] - beta_carbon[..., :, None, :]
    left_plane = torch.cross(alpha_carbon[..., :, None, :] - beta_carbon[..., :, None, :], connector, dim=-1)
    right_plane = torch.cross(connector, alpha_carbon[..., None, :, :] - beta_carbon[..., None, :, :], dim=-1)
    valid = (
        valid & (torch.linalg.vector_norm(left_plane, dim=-1) > 0) & (torch.linalg.vector_norm(right_plane, dim=-1) > 0)
    )
    scope = valid[..., None]
    zero_one_one = torch.tensor((0.0, 1.0, 1.0), device=coordinates.device, dtype=coordinates.dtype)
    zero_one_zero = torch.tensor((0.0, 1.0, 0.0), device=coordinates.device, dtype=coordinates.dtype)
    zero_zero_zero = torch.tensor((0.0, 0.0, 0.0), device=coordinates.device, dtype=coordinates.dtype)
    one_zero_zero = torch.tensor((1.0, 0.0, 0.0), device=coordinates.device, dtype=coordinates.dtype)
    one_zero_one = torch.tensor((1.0, 0.0, 1.0), device=coordinates.device, dtype=coordinates.dtype)
    left_n = torch.where(scope, nitrogen[..., :, None, :], zero_one_one)
    left_ca = torch.where(scope, alpha_carbon[..., :, None, :], zero_one_zero)
    left_cb = torch.where(scope, beta_carbon[..., :, None, :], zero_zero_zero)
    right_cb = torch.where(scope, beta_carbon[..., None, :, :], one_zero_zero)
    right_ca = torch.where(scope, alpha_carbon[..., None, :, :], one_zero_one)
    theta = torch.where(valid, dihedral_angle(left_ca, left_cb, right_cb, right_ca, backend=backend), 0)
    phi = torch.where(valid, dihedral_angle(left_n, left_ca, left_cb, right_cb, backend=backend), 0)
    omega = torch.where(valid, _planar_angle(left_ca, left_cb, right_cb), 0)
    distance = torch.where(valid, distance, 999.9)
    pair_geometry = torch.cat((distance[..., None], theta[..., None], phi[..., None], omega[..., None]), dim=-1)
    return pair_geometry, valid.to(dtype=coordinates.dtype)


def _distance_one_hot(
    distance: Tensor,
    *,
    min_distance: float = 2.0,
    max_distance: float = 20.0,
    num_distance_bins: int = 36,
) -> Tensor:
    r"""Bin a pairwise distance map into one-hot features with an overflow bin."""
    if isinstance(distance, NestedTensor):
        distance = distance.masked_fill(torch.isnan(distance), 999.9)
    else:
        distance = torch.nan_to_num(distance, nan=999.9)
    bin_width = (max_distance - min_distance) / num_distance_bins
    boundaries = torch.linspace(
        min_distance + bin_width,
        max_distance,
        num_distance_bins,
        dtype=distance.dtype,
        device=distance.device,
    )
    distance_for_bins = distance if isinstance(distance, NestedTensor) else distance.contiguous()
    bins = torch.bucketize(distance_for_bins, boundaries).long()
    return F.one_hot(bins, num_classes=num_distance_bins + 1).to(dtype=distance.dtype)


def _chain_indices(residue_index: Tensor, threshold: int = 35) -> Tensor:
    r"""Assign a chain id per residue by detecting large jumps (> ``threshold``) in the residue index."""
    if isinstance(residue_index, NestedTensor):
        values = residue_index.values()
        offsets = residue_index.packed_offsets(device=values.device, dtype=torch.long)
        batch_indices = residue_index.packed_batch_indices(device=values.device, dtype=torch.long)
        positions = torch.arange(values.shape[0], device=values.device) - offsets.index_select(0, batch_indices)
        delta = torch.zeros_like(values)
        if values.shape[0] > 1:
            delta[1:] = values[1:] - values[:-1]
        starts = ((delta > threshold) & (positions != 0)).to(torch.int64)
        cumulative = starts.cumsum(dim=0)
        base = cumulative.index_select(0, offsets[:-1])
        chains = cumulative - base.index_select(0, batch_indices)
        return residue_index.packed_with_static_tail(chains)
    starts = (residue_index[:, 1:] - residue_index[:, :-1] > threshold).to(torch.int64)
    return torch.cat((torch.zeros_like(residue_index[:, :1]), starts), dim=1).cumsum(dim=1)


def _cyclic_mask(cyclize: Tensor | None, residue_index: Tensor) -> Tensor | None:
    r"""Broadcast a cyclic-residue mask to `[B, L]` on ``residue_index``'s device, or return `None` when unset."""
    if cyclize is None:
        return None
    cyclize = cyclize.to(device=residue_index.device, dtype=torch.bool)
    if isinstance(residue_index, NestedTensor):
        if isinstance(cyclize, NestedTensor):
            return cyclize
        if cyclize.ndim == 1:
            batch_indices = residue_index.packed_batch_indices(device=residue_index.device, dtype=torch.long)
            if cyclize.shape[0] != 1 and cyclize.shape[0] != int(residue_index.shape[1]):
                fail("value_invalid", RequestRef("cyclic_mask", str(tuple(cyclize.shape))))
            return residue_index.packed_with_static_tail(cyclize.expand(batch_indices.shape[0]))
        return residue_index.packed_with_static_tail(cyclize)
    if cyclize.ndim == 1:
        cyclize = cyclize.unsqueeze(0).expand(residue_index.shape[0], -1)
    return cyclize


def _base_msa_features(residue_type_features: Tensor) -> tuple[Tensor, Tensor]:
    r"""Build the latent and extra MSA feature planes from canonical residue one-hot features."""
    if isinstance(residue_type_features, NestedTensor):
        values = residue_type_features.values()
        offsets = residue_type_features.packed_offsets(device=values.device, dtype=torch.long)
        batch_indices = residue_type_features.packed_batch_indices(device=values.device, dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        positions = torch.arange(values.shape[0], device=values.device) - offsets.index_select(0, batch_indices)
        first = positions == 0
        last = positions == lengths.index_select(0, batch_indices) - 1
        latent = values.new_zeros((values.shape[0], 2 * len(TOKENS) + 4))
        latent[:, : len(TOKENS)] = values
        latent[:, len(TOKENS) : 2 * len(TOKENS)] = values
        latent[first, 2 * len(TOKENS) + 2] = 1
        latent[last, 2 * len(TOKENS) + 3] = 1
        full = values.new_zeros((values.shape[0], len(TOKENS) + 3))
        full[:, : len(TOKENS)] = values
        full[first, len(TOKENS) + 1] = 1
        full[last, len(TOKENS) + 2] = 1
        return (
            residue_type_features.packed_with_static_tail(latent),
            residue_type_features.packed_with_static_tail(full),
        )
    batch_size, num_residues = residue_type_features.shape[:2]
    latent = residue_type_features.new_zeros((batch_size, 1, num_residues, 2 * len(TOKENS) + 4))
    latent[:, :, :, : len(TOKENS)] = residue_type_features[:, None]
    latent[:, :, :, len(TOKENS) : 2 * len(TOKENS)] = residue_type_features[:, None]
    latent[:, :, 0, 2 * len(TOKENS) + 2] = 1
    latent[:, :, -1, 2 * len(TOKENS) + 3] = 1
    full = residue_type_features.new_zeros((batch_size, 1, num_residues, len(TOKENS) + 3))
    full[:, :, :, : len(TOKENS)] = residue_type_features[:, None]
    full[:, :, 0, len(TOKENS) + 1] = 1
    full[:, :, -1, len(TOKENS) + 2] = 1
    return latent, full


def _visible_residue_features(residue_type_features: Tensor) -> tuple[Tensor, Tensor]:
    r"""Replace hidden ``<mask>`` identities by unknown ``X`` and return both features and the hidden mask."""
    if isinstance(residue_type_features, NestedTensor):
        values = residue_type_features.values()
        masked_values = values[..., TOKEN_INDEX["<mask>"]] > 0.5
        visible_values = values.clone()
        visible_values[:, TOKEN_INDEX["<mask>"]] = 0
        visible_values[:, TOKEN_INDEX["X"]] = visible_values[:, TOKEN_INDEX["X"]].masked_fill(masked_values, 1)
        return (
            residue_type_features.packed_with_static_tail(visible_values),
            residue_type_features.packed_with_static_tail(masked_values),
        )
    masked = residue_type_features[..., TOKEN_INDEX["<mask>"]] > 0.5
    visible = residue_type_features.clone()
    visible[..., TOKEN_INDEX["<mask>"]] = 0
    visible[..., TOKEN_INDEX["X"]] = visible[..., TOKEN_INDEX["X"]].masked_fill(masked, 1)
    return visible, masked


def _template_time_feature(
    timestep: Tensor | int,
    num_timesteps: int,
    motif_mask: Tensor,
    dtype: torch.dtype,
) -> Tensor:
    r"""Return per-residue diffusion time, with fixed motif positions held at the clean endpoint."""
    if isinstance(motif_mask, NestedTensor):
        values = motif_mask.values()
        batch_size = int(motif_mask.shape[0])
        batch_indices = motif_mask.packed_batch_indices(device=values.device, dtype=torch.long)
        source = timestep.values() if isinstance(timestep, NestedTensor) else torch.as_tensor(timestep)
        if source.dtype == torch.bool or source.is_complex():
            fail("value_invalid", RequestRef("timestep", str(source.dtype)))
        source = source.to(device=values.device)
        if source.ndim == 0:
            time = (1 - source.to(dtype=dtype) / float(num_timesteps)).expand(values.shape)
        else:
            if source.ndim == 2 and source.shape[-1] == 1:
                source = source.squeeze(-1)
            if source.ndim != 1 or source.shape[0] != batch_size:
                fail(
                    "value_invalid",
                    RequestRef("timestep", str(tuple(source.shape))),
                    batch_size=batch_size,
                )
            time = (1 - source.to(dtype=dtype) / float(num_timesteps)).index_select(0, batch_indices)
        time = motif_mask.packed_like(time)
        return time.masked_fill(motif_mask, 1)
    source = timestep.values() if isinstance(timestep, NestedTensor) else torch.as_tensor(timestep)
    source = source.to(device=motif_mask.device)
    if source.dtype == torch.bool or source.is_complex():
        fail("value_invalid", RequestRef("timestep", str(source.dtype)))
    time = 1 - source.to(dtype=dtype) / float(num_timesteps)
    if time.ndim == 0:
        time = time.expand(motif_mask.shape[0])
    elif time.ndim == 2 and time.shape[-1] == 1:
        time = time.squeeze(-1)
    if time.ndim != 1 or time.shape[0] != motif_mask.shape[0]:
        fail(
            "value_invalid",
            RequestRef("timestep", str(tuple(time.shape))),
            batch_size=motif_mask.shape[0],
        )
    return time[:, None].expand_as(motif_mask).masked_fill(motif_mask, 1)


def _template_single_features(
    visible_features: Tensor,
    time: Tensor,
    hotspot_mask: Tensor,
    secondary_structure: Tensor,
    *,
    hotspot_input: bool,
    secondary_structure_input: bool,
) -> Tensor:
    r"""Append time and configured conditioning channels to template single features."""
    if isinstance(visible_features, NestedTensor):
        values = visible_features.values()
        time_values = time.values() if isinstance(time, NestedTensor) else time.reshape(values.shape[0])
        feature_values = torch.cat((values, time_values.to(dtype=visible_features.dtype)[:, None]), dim=-1)
        if hotspot_input:
            hotspot_values = (
                hotspot_mask.values() if isinstance(hotspot_mask, NestedTensor) else hotspot_mask.reshape(-1)
            )
            feature_values = torch.cat(
                (
                    feature_values,
                    torch.zeros_like(feature_values[..., :1]),
                    hotspot_values.to(feature_values.dtype)[:, None],
                ),
                dim=-1,
            )
        if secondary_structure_input:
            secondary_values = (
                secondary_structure.values()
                if isinstance(secondary_structure, NestedTensor)
                else secondary_structure.reshape(-1, secondary_structure.shape[-1])
            )
            feature_values = torch.cat((feature_values, secondary_values.to(feature_values.dtype)), dim=-1)
        return visible_features.packed_with_static_tail(feature_values)
    features = torch.cat((visible_features, time[:, None, :, None]), dim=-1)
    if hotspot_input:
        features = torch.cat(
            (
                features,
                torch.zeros_like(features[..., :1]),
                hotspot_mask.to(visible_features.dtype)[:, None, :, None],
            ),
            dim=-1,
        )
    if secondary_structure_input:
        features = torch.cat(
            (features, secondary_structure.to(visible_features.dtype)[:, None]),
            dim=-1,
        )
    return features


def _template_inputs(
    noisy_coordinates: Tensor,
    noisy_coordinate_mask: Tensor,
    motif_mask: Tensor,
    masked: Tensor,
    residue_index: Tensor,
    chain_index: Tensor,
    template_single_features: Tensor,
    *,
    sidechain_input: bool,
    pair_distance_min: float,
    pair_distance_max: float,
    pair_distance_bins: int,
    backend: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Build fixed atom-slot template coordinates, pair geometry, torsions, and their availability mask."""
    if isinstance(noisy_coordinates, NestedTensor):
        coordinate_mask_values = noisy_coordinate_mask.values().clone()
        if sidechain_input:
            coordinate_mask_values[:, 3:] &= ~masked.values()[:, None]
        else:
            coordinate_mask_values[:, 3:] &= motif_mask.values()[:, None]
        template_coordinate_mask = noisy_coordinate_mask.packed_with_static_tail(  # type: ignore
            F.pad(coordinate_mask_values, (0, 13), value=False)
        )
        coordinates_values = noisy_coordinates.values().masked_fill(~coordinate_mask_values[..., None], float("nan"))
        nan_tail = coordinates_values.new_full(
            (coordinates_values.shape[0], 13, coordinates_values.shape[-1]), float("nan")
        )
        template_coordinates = noisy_coordinates.packed_with_static_tail(
            torch.cat((coordinates_values, nan_tail), dim=1)
        )
        template_pair_features = _template_pair_features(
            template_coordinates,
            coordinate_mask=template_coordinate_mask,
            min_distance=pair_distance_min,
            max_distance=pair_distance_max,
            num_distance_bins=pair_distance_bins,
            backend=backend,
        )
        template_sequence = template_single_features.packed_with_static_tail(  # type: ignore
            template_single_features.values()[..., : len(TOKENS)].argmax(dim=-1)
        )
        template_torsion_features = _template_torsion_features(
            template_coordinates,
            template_sequence,
            template_coordinate_mask,
            residue_index,
            chain_index,
        )
        return (
            template_coordinates,
            template_pair_features,
            template_torsion_features,
            template_coordinate_mask,
        )
    coordinate_mask = noisy_coordinate_mask.clone()
    if sidechain_input:
        coordinate_mask[..., 3:] &= ~masked[..., None]
    else:
        coordinate_mask[..., 3:] &= motif_mask[..., None]
    coordinates = noisy_coordinates.masked_fill(~coordinate_mask[..., None], float("nan"))
    template_coordinates = torch.cat(  # type: ignore
        (
            coordinates[:, None],
            torch.full_like(coordinates[:, None, :, :1, :].expand(-1, -1, -1, 13, -1), float("nan")),
        ),
        dim=3,
    )
    template_coordinate_mask = F.pad(coordinate_mask[:, None], (0, 13), value=False)
    template_pair_features = _template_pair_features(
        template_coordinates,
        coordinate_mask=template_coordinate_mask,
        min_distance=pair_distance_min,
        max_distance=pair_distance_max,
        num_distance_bins=pair_distance_bins,
        backend=backend,
    )
    template_sequence = template_single_features[..., : len(TOKENS)].argmax(dim=-1).squeeze(1)
    template_torsion_features = _template_torsion_features(
        template_coordinates,
        template_sequence,
        template_coordinate_mask,
        residue_index,
        chain_index,
    )
    return (
        template_coordinates,
        template_pair_features,
        template_torsion_features,
        template_coordinate_mask,
    )


def _template_pair_features(
    template_coordinates: Tensor,
    *,
    coordinate_mask: Tensor | None = None,
    min_distance: float,
    max_distance: float,
    num_distance_bins: int,
    backend: str = "auto",
) -> Tensor:
    r"""Build template pairwise distance, orientation, and validity features from template backbones."""
    if coordinate_mask is None:
        coordinate_mask = torch.ones_like(template_coordinates[..., 0], dtype=torch.bool)
    pair_geometry, mask = _backbone_pair_geometry(
        template_coordinates[..., :3, :],
        coordinate_mask=coordinate_mask[..., :3],
        max_distance=max_distance,
        backend=backend,
    )
    mask = mask.unsqueeze(-1)
    distance = _distance_one_hot(
        pair_geometry[..., 0], min_distance=min_distance, max_distance=max_distance, num_distance_bins=num_distance_bins
    )
    orientation = torch.cat((torch.sin(pair_geometry[..., 1:]), torch.cos(pair_geometry[..., 1:])), dim=-1) * mask
    valid = coordinate_mask[..., :3].all(-1)
    valid = valid[..., :, None] & valid[..., None, :]
    template_pair_features = torch.cat(
        (
            distance,
            orientation,
            valid.unsqueeze(-1).to(dtype=pair_geometry.dtype),
        ),
        dim=-1,
    )
    return template_pair_features.masked_fill(torch.isnan(template_pair_features), 0.0)


def _torsion_features(
    coordinates: Tensor,
    sequence: Tensor,
    atom_mask: Tensor,
    residue_index: Tensor | None = None,
    chain_index: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Encode template torsions using chemical applicability and neutral angles for missing sites."""
    del residue_index, chain_index
    nested = isinstance(coordinates, NestedTensor)
    if nested:
        xyz = coordinates.values().unsqueeze(0)
        sequence = sequence.values().unsqueeze(0)
        atom_mask = atom_mask.values().unsqueeze(0)
    else:
        xyz = coordinates
    xyz = project_model_coordinates(xyz, atom_mask, feature="RFdiffusion torsion coordinates")
    atom_mask_bool = atom_mask.bool()
    sequence = sequence.long().reshape_as(xyz[..., 0, 0])
    converter = _geometry_converter(xyz.device, xyz.dtype)
    features, _, observed, _ = converter.get_torsions(xyz, sequence, atom_mask_bool)
    mask = converter.get_torsion_mask(sequence)
    backbone = atom_mask_bool[..., :3].all(dim=-1)
    backbone &= (
        torch.linalg.vector_norm(
            torch.cross(xyz[..., 2, :] - xyz[..., 1, :], xyz[..., 0, :] - xyz[..., 1, :], dim=-1), dim=-1
        )
        > 0
    )
    # Released RFdiffusion checkpoints compute backbone omega/phi across contiguous residue rows
    # without masking chain or residue-index breaks (only batch boundaries in ragged batches).
    connected = backbone[:, :-1] & backbone[:, 1:]
    if nested:
        nested_coordinates = cast(NestedTensor, coordinates)
        batch = nested_coordinates.packed_batch_indices()
        connected &= batch[1:] == batch[:-1]
    mask[:, :-1, 0] = connected
    mask[:, 1:, 1] = connected
    mask[..., 2] = backbone
    # The model reads the angle even when its chemical mask is zero.
    observed[..., :2] = mask[..., :2]
    observed[..., 2] = backbone & atom_mask_bool[..., 3]
    observed[..., 3:7] |= ~mask[..., 3:7]
    observed[..., 7:9] = backbone[..., None] & atom_mask_bool[..., 4:5]
    observed[..., 9] = backbone & atom_mask_bool[..., 4] & atom_mask_bool[..., 5]
    features[..., 0].masked_fill_(~observed, 1.0)
    features[..., 1].masked_fill_(~observed, 0.0)
    if nested:
        nested_coordinates = cast(NestedTensor, coordinates)
        return (
            nested_coordinates.packed_with_static_tail(features[0]),
            nested_coordinates.packed_with_static_tail(mask[0]),
        )
    return features, mask


def _template_torsion_features(
    template_coordinates: Tensor,
    sequence: Tensor,
    atom_mask: Tensor,
    residue_index: Tensor | None = None,
    chain_index: Tensor | None = None,
) -> Tensor:
    r"""Build flattened template torsion features and validity masks across templates."""
    if isinstance(template_coordinates, NestedTensor):
        alpha, alpha_mask = _torsion_features(
            template_coordinates,
            sequence,
            atom_mask,
            residue_index,
            chain_index,
        )
        alpha_values = alpha.values()
        mask_values = alpha_mask.values().unsqueeze(-1).to(dtype=alpha.dtype)
        return alpha.packed_with_static_tail(torch.cat((alpha_values, mask_values), dim=-1).flatten(-2))  # type: ignore
    batch_size, num_templates = template_coordinates.shape[:2]
    flat_sequence = flatten_batch(sequence) if sequence.ndim == 3 else repeat_batch(sequence, num_templates)
    alpha, alpha_mask = _torsion_features(
        flatten_batch(template_coordinates),
        flat_sequence,
        flatten_batch(atom_mask),
        None if residue_index is None else repeat_batch(residue_index, num_templates),
        None if chain_index is None else repeat_batch(chain_index, num_templates),
    )
    alpha = alpha.unflatten(0, (batch_size, num_templates))
    alpha_mask = alpha_mask.unflatten(0, (batch_size, num_templates)).unsqueeze(-1).to(dtype=alpha.dtype)
    return torch.cat((alpha, alpha_mask), dim=-1).flatten(-2)


def _beta_schedule(
    num_timesteps: int,
    beta_initial: float,
    beta_final: float,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build the RFdiffusion translation-noise beta, alpha, and cumulative alpha-bar schedules."""
    if num_timesteps < 15:
        fail("value_invalid", RequestRef("num_timesteps", str(num_timesteps)))  # the beta schedule needs at least 15
    beta0 = beta_initial * 200 / num_timesteps
    beta_t = beta_final * 200 / num_timesteps
    beta = torch.linspace(beta0, beta_t, num_timesteps)
    alpha = 1 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    return beta, alpha, alpha_bar


def _next_frames(
    noisy_coordinates: Tensor,
    predicted_coordinates: Tensor,
    t: int,
    diffuser: RfDiffusionPoseDiffuser,
    diffusion_mask: Tensor,
    *,
    noise_scale: float = 1.0,
    backend: str = "auto",
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Update backbone frames one reverse IGSO(3) step from ``noisy_coordinates`` toward predicted ``x_0``."""
    if isinstance(noisy_coordinates, NestedTensor):
        noisy_values = noisy_coordinates.values()
        predicted_values = predicted_coordinates.values()
        device = noisy_coordinates.device
        svd_dtype = torch.promote_types(noisy_coordinates.dtype, torch.float32)
        rotations_0 = rotation_from_two_vectors(
            predicted_values[:, 2, :] - predicted_values[:, 1, :],
            predicted_values[:, 0, :] - predicted_values[:, 1, :],
            backend=backend,
        )
        ca_t = noisy_values[:, 1, :]
        rotations_t = rotation_from_two_vectors(
            noisy_values[:, 2, :] - ca_t,
            noisy_values[:, 0, :] - ca_t,
            backend=backend,
        )
        with torch.autocast(device_type=device.type, enabled=False):
            R_0 = so3_project_to_rotation(rotations_0.to(dtype=svd_dtype))
            R_t = so3_project_to_rotation(rotations_t.to(dtype=svd_dtype))
            mask_bool = diffusion_mask.to(device=device).bool()
            mobile = ~mask_bool.values()
            transitions = torch.eye(3, dtype=svd_dtype, device=device).expand(R_t.shape[0], 3, 3).clone()
            if bool(mobile.any()):
                transitions[mobile] = diffuser.rotation_diffuser.reverse_sample_vectorized(
                    R_t[mobile],
                    R_0[mobile],
                    t,
                    noise_level=noise_scale,
                    return_perturb=True,
                    generator=generator,
                ).to(dtype=svd_dtype)
            ca_t = ca_t.to(dtype=svd_dtype)
            noisy_bb = noisy_values[:, :3, :].to(dtype=svd_dtype)
            local = noisy_bb - ca_t[:, None, :]
            rotated = torch.einsum("nij,naj->nai", transitions, local)
            next_coordinates = rotated + ca_t[:, None, :]
        return noisy_coordinates.packed_with_static_tail(
            next_coordinates.to(dtype=noisy_coordinates.dtype, device=device)
        )
    rotations_0 = rotation_from_two_vectors(
        predicted_coordinates[..., 2, :] - predicted_coordinates[..., 1, :],
        predicted_coordinates[..., 0, :] - predicted_coordinates[..., 1, :],
        backend=backend,
    )
    ca_t = noisy_coordinates[..., 1, :]
    rotations_t = rotation_from_two_vectors(
        noisy_coordinates[..., 2, :] - ca_t,
        noisy_coordinates[..., 0, :] - ca_t,
        backend=backend,
    )
    device = noisy_coordinates.device
    svd_dtype = torch.promote_types(noisy_coordinates.dtype, torch.float32)
    with torch.autocast(device_type=device.type, enabled=False):
        R_0 = so3_project_to_rotation(rotations_0.to(dtype=svd_dtype))
        R_t = so3_project_to_rotation(rotations_t.to(dtype=svd_dtype))
        diffusion_mask = diffusion_mask.to(device=device).bool()
        mobile = ~diffusion_mask
        transitions = torch.eye(3, dtype=svd_dtype, device=device).expand(*R_t.shape[:-2], 3, 3).clone()
        if bool(mobile.any()):
            transitions[mobile] = diffuser.rotation_diffuser.reverse_sample_vectorized(
                R_t[mobile],
                R_0[mobile],
                t,
                noise_level=noise_scale,
                return_perturb=True,
                generator=generator,
            ).to(dtype=svd_dtype)
        ca_t = ca_t.to(dtype=svd_dtype)
        noisy_bb = noisy_coordinates[..., :3, :].to(dtype=svd_dtype)
        local = noisy_bb - ca_t.unsqueeze(-2)
        rotated = torch.einsum("...nij,...naj->...nai", transitions, local)
        next_coordinates = rotated + ca_t.unsqueeze(-2)
    return next_coordinates.to(dtype=noisy_coordinates.dtype, device=noisy_coordinates.device)


def _next_alpha_carbon(
    noisy_coordinates: Tensor,
    predicted_coordinates: Tensor,
    t: int,
    diffusion_mask: Tensor,
    coordinate_scale: float,
    beta_schedule: Tensor,
    alpha_bar_schedule: Tensor,
    *,
    noise_scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Sample the reverse alpha-carbon DDPM translation update for one timestep."""
    if isinstance(noisy_coordinates, NestedTensor):
        noisy_values = noisy_coordinates.values()
        predicted_values = predicted_coordinates.values()
        scaled_noisy_values = noisy_values * coordinate_scale
        scaled_predicted_values = predicted_values * coordinate_scale
        noisy_ca = scaled_noisy_values[:, 1, :]
        predicted_ca = scaled_predicted_values[:, 1, :]
        mu, sigma = ddpm_posterior(
            noisy_ca,
            predicted_ca,
            t,
            beta_schedule,
            alpha_bar_schedule,
            eps=1e-6,
        )
        standard_deviation = torch.sqrt(sigma) * noise_scale**0.5
        sampled = mu + draw_normal(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator) * standard_deviation
        delta = sampled - noisy_ca
        mask_values = diffusion_mask.to(device=delta.device).bool().values()
        delta = delta.masked_fill(mask_values[:, None], 0)
        out = scaled_noisy_values + delta[:, None, :]
        out = noisy_coordinates.packed_with_static_tail((out / coordinate_scale).to(dtype=noisy_coordinates.dtype))
        delta_out = noisy_coordinates.packed_with_static_tail(
            (delta / coordinate_scale).to(dtype=noisy_coordinates.dtype)
        )
        return out, delta_out
    scaled_predicted_coordinates = predicted_coordinates * coordinate_scale
    scaled_noisy_coordinates = noisy_coordinates * coordinate_scale
    mu, sigma = ddpm_posterior(
        scaled_noisy_coordinates[..., 1, :],
        scaled_predicted_coordinates[..., 1, :],
        t,
        beta_schedule,
        alpha_bar_schedule,
        eps=1e-6,
    )
    standard_deviation = torch.sqrt(sigma) * noise_scale**0.5
    sampled = mu + draw_normal(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator) * standard_deviation
    delta = sampled - scaled_noisy_coordinates[..., 1, :]
    delta = delta.masked_fill(diffusion_mask.to(device=delta.device).bool().unsqueeze(-1), 0)
    out = scaled_noisy_coordinates + delta.unsqueeze(-2)
    return out / coordinate_scale, delta / coordinate_scale


def _noise_scale(
    timestep: int,
    num_timesteps: int,
    initial_noise: float,
    final_noise: float,
    schedule_type: Literal["constant", "linear"],
) -> float:
    r"""Evaluate the constant or linearly interpolated reverse-diffusion noise scale at ``timestep``."""
    if schedule_type == "constant":
        return initial_noise
    return ((timestep - 1) / (num_timesteps - 1)) * (initial_noise - final_noise) + final_noise


def _one_hot_sequence(
    sequence: Tensor,
    *,
    num_classes: int = len(TOKENS),
    dtype: torch.dtype,
) -> Tensor:
    r"""Encode canonical residue token IDs as floating-point one-hot features."""
    return F.one_hot(sequence.long(), num_classes=num_classes).to(dtype=dtype)


def _symmetry_packed_layout(
    symmetry_rows: Tensor,
    reference: NestedTensor,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int]:
    r"""Resolve shared or per-item symmetry row programs against packed nested residues."""
    num_items = int(reference.shape[0])
    offsets = reference.packed_offsets(device=device, dtype=torch.long)
    lengths = offsets[1:] - offsets[:-1]
    if isinstance(symmetry_rows, NestedTensor):
        sizes = symmetry_rows.element_sizes().to(device=device, dtype=torch.long)
        unit_counts = sizes[:, 0]
        rows_per_unit = sizes[:, 1]
        rows_values = symmetry_rows.values().to(device=device, dtype=torch.long).reshape(-1)
    else:
        rows_dense = symmetry_rows.to(device=device, dtype=torch.long)
        units = int(rows_dense.shape[0]) if rows_dense.ndim > 1 else 0
        width = int(rows_dense.shape[1]) if rows_dense.ndim > 1 else 0
        unit_counts = torch.full((num_items,), units, dtype=torch.long, device=device)
        rows_per_unit = torch.full((num_items,), width, dtype=torch.long, device=device)
        rows_values = rows_dense.reshape(-1).repeat(num_items) if num_items else rows_dense.reshape(-1)
    total_units = int(unit_counts.sum())
    if total_units == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty, empty, empty, empty, 0, 0
    item_row_counts = unit_counts * rows_per_unit
    item_row_offsets = torch.cat((item_row_counts.new_zeros(1), item_row_counts.cumsum(0)))
    total_rows = int(item_row_counts.sum())
    row_item = torch.repeat_interleave(torch.arange(num_items, device=device, dtype=torch.long), item_row_counts)
    local_row = torch.arange(total_rows, device=device, dtype=torch.long) - item_row_offsets.index_select(0, row_item)
    rows_per_row = rows_per_unit.index_select(0, row_item)
    unit_local = torch.div(local_row, rows_per_row, rounding_mode="floor")
    row_in_unit = torch.remainder(local_row, rows_per_row)
    unit_offsets = torch.cat((unit_counts.new_zeros(1), unit_counts.cumsum(0)))
    row_unit = unit_offsets.index_select(0, row_item) + unit_local
    item_row_offset = item_row_offsets.index_select(0, row_item)
    base_row_values = rows_values.index_select(0, item_row_offset + row_in_unit)
    item_residue_offset = offsets[:-1].index_select(0, row_item)
    row_global = item_residue_offset + rows_values
    row_base_global = item_residue_offset + base_row_values
    unit_item = torch.repeat_interleave(torch.arange(num_items, device=device, dtype=torch.long), unit_counts)
    unit_local_index = torch.arange(total_units, device=device, dtype=torch.long) - unit_offsets.index_select(
        0, unit_item
    )
    row_unit_local = unit_local_index.index_select(0, row_unit)
    row_lengths = lengths.index_select(0, row_item)
    return (
        row_global,
        row_base_global,
        row_item,
        row_unit,
        row_unit_local,
        row_lengths,
        total_rows,
        total_units,
    )


def _apply_rfdiffusion_symmetry(
    coordinates: Tensor,
    residue_type_features: Tensor,
    residue_index: Tensor,
    rotation: Tensor,
    radial_axis: Tensor,
    radial_mask: Tensor,
    *,
    recenter: bool,
    radius_angstrom: float,
) -> tuple[Tensor, Tensor]:
    r"""Project one base unit onto the numeric point-group rows."""
    if isinstance(coordinates, NestedTensor):
        device = coordinates.device
        coordinate_values = coordinates.values()
        (
            row_global,
            row_base_global,
            _row_item,
            row_unit,
            _row_unit_local,
            _row_lengths,
            total_rows,
            total_units,
        ) = _symmetry_packed_layout(residue_index, coordinates, device=device)
        if total_units == 0:
            return coordinates.clone(), residue_type_features.clone()
        if isinstance(rotation, NestedTensor):
            rotations = rotation.values().to(device=device, dtype=coordinates.dtype)
            axes = radial_axis.values().to(device=device, dtype=coordinates.dtype)
            masks = radial_mask.values().to(device=device, dtype=torch.bool)
        else:
            num_items = int(coordinates.shape[0])
            rotations = (
                rotation.to(device=device, dtype=coordinates.dtype)
                .unsqueeze(0)
                .expand(num_items, -1, -1, -1)
                .reshape(total_units, 3, 3)
            )
            axes = (
                radial_axis.to(device=device, dtype=coordinates.dtype)
                .unsqueeze(0)
                .expand(num_items, -1, -1)
                .reshape(total_units, 3)
            )
            masks = (
                radial_mask.to(device=device, dtype=torch.bool).unsqueeze(0).expand(num_items, -1).reshape(total_units)
            )
        base_coordinates = coordinate_values.index_select(0, row_base_global)
        rotation_per_row = rotations.index_select(0, row_unit)
        projected = torch.einsum("maj,mkj->mak", base_coordinates, rotation_per_row)
        if recenter and bool(masks.any()):
            row_centers = projected[:, 1, :]
            center_sums = coordinate_values.new_zeros((total_units, 3))
            center_sums.index_add_(0, row_unit, row_centers)
            row_counts = coordinate_values.new_zeros((total_units,)).index_add_(
                0, row_unit, torch.ones_like(row_unit, dtype=coordinates.dtype)
            )
            centers = center_sums / row_counts.clamp_min(1)[:, None]
            offsets = axes * radius_angstrom
            radial = torch.where(masks[:, None], offsets, torch.zeros_like(offsets))
            projected = (
                projected - centers.index_select(0, row_unit)[:, None, :] + radial.index_select(0, row_unit)[:, None, :]
            )
        output_values = coordinate_values.index_copy(
            0, row_global, projected.reshape(total_rows, *coordinate_values.shape[1:])
        )
        output_coordinates = coordinates.packed_with_static_tail(output_values)
        feature_values = residue_type_features.values()
        base_sequence = feature_values.index_select(0, row_base_global)
        output_feature_values = feature_values.index_copy(0, row_global, base_sequence.to(dtype=feature_values.dtype))
        output_sequence = residue_type_features.packed_with_static_tail(output_feature_values)  # type: ignore
        return output_coordinates, output_sequence
    rows = residue_index.to(device=coordinates.device)
    rotations = rotation.to(device=coordinates.device, dtype=coordinates.dtype)
    leading = coordinates.shape[:-3]
    base_coordinates = coordinates[..., rows[0], :, :]
    projected = torch.einsum("...maj,ukj->...umak", base_coordinates, rotations)
    if recenter and bool(radial_mask.any()):
        centers = projected[..., 1, :].mean(dim=-2)
        offsets = radial_axis.to(device=coordinates.device, dtype=coordinates.dtype) * radius_angstrom
        radial = torch.where(
            radial_mask.to(device=coordinates.device)[:, None],
            offsets,
            torch.zeros_like(offsets),
        )
        projected = projected - centers.unsqueeze(-2).unsqueeze(-2) + radial.unsqueeze(-2).unsqueeze(-2)
    row_indices = rows.reshape(-1)
    unit_rows = projected.reshape(*leading, -1, *projected.shape[-2:])
    output_coordinates = coordinates.clone()  # type: ignore
    output_coordinates[..., row_indices, :, :] = unit_rows
    output_sequence = residue_type_features.clone()
    base_sequence = residue_type_features[..., rows[0], :].unsqueeze(len(leading))
    expanded = base_sequence.expand(*leading, rows.shape[0], rows.shape[1], base_sequence.shape[-1]).reshape(
        *leading, -1, base_sequence.shape[-1]
    )
    output_sequence[..., row_indices, :] = expanded
    return output_coordinates, output_sequence


def _symmetry_residue_index(residue_index: Tensor, symmetry_rows: Tensor) -> Tensor:
    r"""Offset residue indices across symmetric copies so distinct units never share sequence neighbors."""
    if isinstance(residue_index, NestedTensor):
        device = residue_index.device
        values = residue_index.values()
        (
            row_global,
            _row_base_global,
            _row_item,
            _row_unit,
            row_unit_local,
            row_lengths,
            _total_rows,
            total_units,
        ) = _symmetry_packed_layout(symmetry_rows, residue_index, device=device)
        if total_units == 0:
            return residue_index.clone()
        deltas = ((row_unit_local + 1) * row_lengths).to(dtype=values.dtype)
        result_values = values.index_add(0, row_global, deltas)
        return residue_index.packed_with_static_tail(result_values)
    result = residue_index.clone()
    rows = symmetry_rows.to(device=result.device)
    offsets = torch.arange(1, rows.shape[0] + 1, device=result.device, dtype=result.dtype) * result.shape[-1]
    result[:, rows.reshape(-1)] += offsets[:, None].expand_as(rows).reshape(-1)
    return result


def _has_rfdiffusion_potentials(potentials: RfDiffusionPotentialInput) -> bool:
    r"""Return whether any geometric-guidance potential terms are populated."""
    values = (
        potentials.coordination_center,
        potentials.radius_threshold,
        potentials.substrate_parameters,
    )
    return any(value.values().numel() if isinstance(value, NestedTensor) else value.numel() for value in values)


def _potential_field(
    field: Tensor,
    num_items: int,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Flatten one per-item potential field into item-major values and lengths."""
    if isinstance(field, NestedTensor):
        sizes = field.element_sizes().to(device=device, dtype=torch.long)
        lengths = sizes[:, 0]
        values = field.values().to(device=device).clone()
    else:
        dense = field.to(device=device)
        lengths = torch.full((num_items,), dense.shape[0], dtype=torch.long, device=device)
        if num_items:
            values = dense.unsqueeze(0).expand(num_items, *dense.shape).reshape(-1, *dense.shape[1:]).clone()
        else:
            values = dense.new_empty((0, *dense.shape[1:]))
    item_ids = torch.repeat_interleave(torch.arange(num_items, device=device, dtype=torch.long), lengths)
    return values, lengths, item_ids


def _potential_segments(
    index_values: Tensor,
    starts: Tensor,
    ends: Tensor,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Expand per-term index ranges into concatenated values and segment metadata."""
    lengths = ends - starts
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    total = int(lengths.sum())
    if total == 0:
        return (
            index_values.new_empty((0,)),
            torch.empty(0, dtype=torch.long, device=device),
            offsets,
            lengths,
        )
    term_ids = torch.repeat_interleave(torch.arange(lengths.shape[0], device=device), lengths)
    positions = starts.index_select(0, term_ids) + (
        torch.arange(total, device=device) - offsets.index_select(0, term_ids)
    )
    return index_values.index_select(0, positions), term_ids, offsets, lengths


def _potential_pointer_groups(
    pointer_field: Tensor,
    index_field: Tensor,
    num_items: int,
    point_offsets: Tensor,
    *,
    stride: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    r"""Resolve per-item pointer programs into global point-index groups."""
    pointer_values, pointer_lengths, pointer_item = _potential_field(pointer_field, num_items, device=device)
    index_values, index_lengths, index_item = _potential_field(index_field, num_items, device=device)
    index_global = index_values.to(dtype=torch.long) + point_offsets.index_select(0, index_item)
    index_offsets = torch.cat((index_lengths.new_zeros(1), index_lengths.cumsum(0)))
    pointer_global = pointer_values.to(dtype=torch.long) + index_offsets.index_select(0, pointer_item)
    term_counts = (pointer_lengths - 1) // stride
    term_offsets = torch.cat((term_counts.new_zeros(1), term_counts.cumsum(0)))
    total_terms = int(term_counts.sum())
    if total_terms == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return index_global, term_counts, empty, empty, empty if stride == 2 else None
    term_item = torch.repeat_interleave(torch.arange(num_items, device=device, dtype=torch.long), term_counts)
    term_local = torch.arange(total_terms, device=device) - term_offsets.index_select(0, term_item)
    pointer_offsets = torch.cat((pointer_lengths.new_zeros(1), pointer_lengths.cumsum(0)))
    pointer_base = pointer_offsets.index_select(0, term_item)
    start_position = pointer_base + stride * term_local
    left_start = pointer_global.index_select(0, start_position)
    left_end = pointer_global.index_select(0, start_position + 1)
    right_start = left_end if stride == 2 else None
    right_end = pointer_global.index_select(0, start_position + 2) if stride == 2 else None
    return index_global, term_counts, left_start, left_end, (right_start, right_end) if stride == 2 else None  # type: ignore


def _rfdiffusion_potential(
    potentials: RfDiffusionPotentialInput,
    coordinates: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Evaluate the weighted sum of coordination, radial, and substrate guidance potentials."""
    if isinstance(coordinates, NestedTensor):
        device = coordinates.device
        coordinate_values = coordinates.values()
        residue_offsets = coordinates.packed_offsets(device=device, dtype=torch.long)
        num_items = int(residue_offsets.shape[0] - 1)
        atom_count = coordinates.shape[-2]
        item_coordinate_offsets = residue_offsets[:-1] * atom_count
        item_atom_counts = (residue_offsets[1:] - residue_offsets[:-1]) * atom_count
        flat_coordinates = coordinate_values.reshape(-1, 3)
    else:
        device = coordinates.device
        dense_coordinates = coordinates if coordinates.ndim == 4 else coordinates.unsqueeze(0)
        num_items = int(dense_coordinates.shape[0])
        num_residues = int(dense_coordinates.shape[1])
        atom_count = int(dense_coordinates.shape[-2])
        item_coordinate_offsets = torch.arange(num_items, device=device, dtype=torch.long) * (num_residues * atom_count)
        item_atom_counts = torch.full((num_items,), num_residues * atom_count, dtype=torch.long, device=device)
        flat_coordinates = dense_coordinates.reshape(-1, 3)

    point_values, point_lengths, point_item = _potential_field(potentials.point_atom_index, num_items, device=device)
    point_offsets = torch.cat((point_lengths.new_zeros(1), point_lengths.cumsum(0)))
    total_points = int(point_offsets[-1])
    potential = flat_coordinates.sum() * 0.0
    if total_points == 0:
        return potential
    local_values, local_lengths, _ = _potential_field(potentials.point_local_coordinates, num_items, device=device)
    del local_lengths
    point_atom = point_values.to(dtype=torch.long)
    point_item_offset = item_coordinate_offsets.index_select(0, point_item)
    internal = point_atom >= 0
    internal_indices = torch.where(internal, point_item_offset + point_atom, torch.zeros_like(point_atom))
    points_internal = flat_coordinates.index_select(0, internal_indices.clamp_min(0))
    points = torch.where(
        internal[:, None],
        points_internal,
        local_values.to(device=device, dtype=flat_coordinates.dtype),
    )
    external = ~internal
    if bool(external.any()):
        frame_values, frame_lengths, _ = _potential_field(potentials.frame_atom_index, num_items, device=device)
        del frame_lengths
        frame_matrix = frame_values.to(dtype=torch.long).reshape(num_items, 3)
        frame_local = frame_matrix.index_select(0, point_item)
        external_index = torch.where(external)[0]
        selected_frame = frame_local.index_select(0, external_index)
        selected_offsets = point_item_offset.index_select(0, external_index)
        selected_counts = item_atom_counts.index_select(0, point_item.index_select(0, external_index))
        frame_global = torch.where(
            selected_frame >= 0,
            selected_offsets[:, None] + selected_frame,
            selected_offsets[:, None] + selected_counts[:, None] + selected_frame,
        )
        frame_coordinates = flat_coordinates.index_select(0, frame_global.reshape(-1)).reshape(-1, 3, 3)
        center = frame_coordinates[:, 1, :]
        rotation = rotation_from_two_vectors(
            frame_coordinates[:, 2, :] - center,
            frame_coordinates[:, 0, :] - center,
            eps=0,
            backend=backend,
        )
        local_points = local_values.index_select(0, external_index).to(device=device, dtype=flat_coordinates.dtype)
        transformed = torch.einsum("pi,pji->pj", local_points, rotation) + center
        transformed_full = points.new_zeros(points.shape)
        transformed_full = transformed_full.index_copy(0, external_index, transformed)
        points = torch.where(external[:, None], transformed_full, points)

    coordinate_index, coordinate_counts, coordinate_left_start, coordinate_left_end, coordinate_right = (
        _potential_pointer_groups(
            potentials.coordination_ptr,
            potentials.coordination_point_index,
            num_items,
            point_offsets,
            stride=2,
            device=device,
        )
    )
    coordination_terms = int(coordinate_counts.sum())
    if coordination_terms > 0:
        assert coordinate_right is not None
        coordinate_right_start, coordinate_right_end = coordinate_right
        left_ids, left_term, left_offsets, left_lengths = _potential_segments(
            coordinate_index, coordinate_left_start, coordinate_left_end, device=device
        )
        right_ids, _, right_offsets, right_lengths = _potential_segments(
            coordinate_index, coordinate_right_start, coordinate_right_end, device=device
        )
        pair_counts = left_lengths * right_lengths
        total_pairs = int(pair_counts.sum())
        if total_pairs > 0:
            pair_term = torch.repeat_interleave(torch.arange(coordination_terms, device=device), pair_counts)
            pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)))
            pair_position = torch.arange(total_pairs, device=device) - pair_offsets.index_select(0, pair_term)
            right_count = right_lengths.index_select(0, pair_term)
            left_occurrence = left_offsets.index_select(0, pair_term) + pair_position // right_count
            right_occurrence = right_offsets.index_select(0, pair_term) + pair_position % right_count
            left_coordinates = points.index_select(0, left_ids.index_select(0, left_occurrence))
            right_coordinates = points.index_select(0, right_ids.index_select(0, right_occurrence))
            distances = torch.linalg.vector_norm(left_coordinates - right_coordinates, dim=-1)
            center = _potential_field(potentials.coordination_center, num_items, device=device)[0]
            scale = _potential_field(potentials.coordination_scale, num_items, device=device)[0]
            weight = _potential_field(potentials.coordination_weight, num_items, device=device)[0]
            scaled = (distances - center.index_select(0, pair_term).to(dtype=distances.dtype)) / scale.index_select(
                0, pair_term
            ).to(dtype=distances.dtype)
            pair_values = 1.0 / (1.0 + scaled.pow(6))
            term_values = torch.zeros(coordination_terms, dtype=distances.dtype, device=device).index_add_(
                0, pair_term, pair_values
            )
            potential = potential + (term_values * weight.to(dtype=term_values.dtype)).sum()

    radius_index, radius_counts, radius_left_start, radius_left_end, _ = _potential_pointer_groups(
        potentials.radius_ptr,
        potentials.radius_point_index,
        num_items,
        point_offsets,
        stride=1,
        device=device,
    )
    radius_terms = int(radius_counts.sum())
    if radius_terms > 0:
        selected_ids, selected_term, _, selected_lengths = _potential_segments(
            radius_index, radius_left_start, radius_left_end, device=device
        )
        total_selected = int(selected_lengths.sum())
        if total_selected > 0:
            selected_coordinates = points.index_select(0, selected_ids)
            counts = selected_lengths.to(dtype=selected_coordinates.dtype).clamp_min(1)
            sums = torch.zeros((radius_terms, 3), dtype=selected_coordinates.dtype, device=device).index_add_(
                0, selected_term, selected_coordinates
            )
            centers = sums / counts[:, None]
            distances = torch.linalg.vector_norm(selected_coordinates - centers.index_select(0, selected_term), dim=-1)
            threshold = _potential_field(potentials.radius_threshold, num_items, device=device)[0]
            weight = _potential_field(potentials.radius_weight, num_items, device=device)[0]
            clamped = torch.clamp_min(distances, threshold.index_select(0, selected_term).to(dtype=distances.dtype))
            squared_sum = torch.zeros(radius_terms, dtype=distances.dtype, device=device).index_add_(
                0, selected_term, clamped.square()
            )
            values = torch.sqrt(squared_sum / counts)
            potential = potential - (values * weight.to(dtype=values.dtype)).sum()

    substrate_index, substrate_counts, substrate_left_start, substrate_left_end, substrate_right = (
        _potential_pointer_groups(
            potentials.substrate_ptr,
            potentials.substrate_point_index,
            num_items,
            point_offsets,
            stride=2,
            device=device,
        )
    )
    substrate_terms = int(substrate_counts.sum())
    if substrate_terms > 0:
        assert substrate_right is not None
        substrate_right_start, substrate_right_end = substrate_right
        left_ids, left_term, left_offsets, left_lengths = _potential_segments(
            substrate_index, substrate_left_start, substrate_left_end, device=device
        )
        right_ids, _, right_offsets, right_lengths = _potential_segments(
            substrate_index, substrate_right_start, substrate_right_end, device=device
        )
        pair_counts = left_lengths * right_lengths
        total_pairs = int(pair_counts.sum())
        if total_pairs > 0:
            pair_term = torch.repeat_interleave(torch.arange(substrate_terms, device=device), pair_counts)
            pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)))
            pair_position = torch.arange(total_pairs, device=device) - pair_offsets.index_select(0, pair_term)
            right_count = right_lengths.index_select(0, pair_term)
            left_occurrence = left_offsets.index_select(0, pair_term) + pair_position // right_count
            right_occurrence = right_offsets.index_select(0, pair_term) + pair_position % right_count
            left_coordinates = points.index_select(0, left_ids.index_select(0, left_occurrence))
            right_coordinates = points.index_select(0, right_ids.index_select(0, right_occurrence))
            distances = torch.linalg.vector_norm(left_coordinates - right_coordinates, dim=-1)
            total_left = int(left_ids.shape[0])
            left_occurrence_term = left_term
            nearest = torch.full((total_left,), float("inf"), dtype=distances.dtype, device=device).scatter_reduce(
                0, left_occurrence, distances, reduce="amin", include_self=True
            )
            parameters = _potential_field(potentials.substrate_parameters, num_items, device=device)[0].to(
                device=device, dtype=distances.dtype
            )
            center = parameters[:, 0]
            scale = parameters[:, 1]
            attraction_strength = parameters[:, 2]
            repulsion_slope = parameters[:, 3]
            repulsion_cutoff = parameters[:, 4]
            weight = parameters[:, 5]
            nearest_only = _potential_field(potentials.substrate_nearest_only, num_items, device=device)[0].to(
                device=device, dtype=torch.bool
            )

            nearest_center = center.index_select(0, left_occurrence_term)
            nearest_scale = scale.index_select(0, left_occurrence_term)
            attraction = attraction_strength.index_select(0, left_occurrence_term) / (
                1.0 + ((nearest - nearest_center) / nearest_scale).pow(6)
            )
            attraction_terms = torch.zeros(substrate_terms, dtype=distances.dtype, device=device).index_add_(
                0, left_occurrence_term, attraction
            )

            def repulsion(distances_in: Tensor, term_index: Tensor) -> Tensor:
                slope = repulsion_slope.index_select(0, term_index)
                cutoff = repulsion_cutoff.index_select(0, term_index)
                return slope.square() * torch.clamp_min(cutoff - distances_in, 0).pow(1.5) / (1.5 * cutoff.pow(0.5))

            nearest_mask = nearest_only.index_select(0, left_occurrence_term)
            nearest_repulsion = repulsion(nearest, left_occurrence_term) * nearest_mask.to(dtype=distances.dtype)
            pair_mask = ~nearest_only.index_select(0, pair_term)
            pair_repulsion = repulsion(distances, pair_term) * pair_mask.to(dtype=distances.dtype)
            repulsion_terms = torch.zeros(substrate_terms, dtype=distances.dtype, device=device).index_add_(
                0, left_occurrence_term, nearest_repulsion
            )
            repulsion_terms = repulsion_terms.index_add_(0, pair_term, pair_repulsion)
            potential = potential + ((attraction_terms - repulsion_terms) * weight).sum()
    return potential


def _preprocess_feature_flags(preprocess: RfDiffusionPreprocessConfig) -> tuple[bool, bool, bool]:
    r"""Resolve hotspot, secondary-structure, and block-adjacency feature presence from validated widths."""
    extra_single = preprocess.template_single_feature_size - (len(TOKENS) + 1)
    hotspot = extra_single >= 2
    secondary_structure = extra_single >= 6
    block_adjacency = preprocess.template_pair_feature_size > 44
    return hotspot, secondary_structure, block_adjacency


_GEOMETRY_CONVERTERS: dict[tuple[torch.device, torch.dtype], RfDiffusionCoordinateConverter] = {}


def _init_RfDiffusionDenoiser(module: RfDiffusionDenoiser) -> None:
    r"""Initialize the denoiser embeddings, encoder, template embedder, and prediction heads."""
    _initialize_parameters(module.msa_embeddings)
    _initialize_parameters(module.extra_msa_embeddings)
    _initialize_parameters(module.recycling_embeddings)
    _initialize_parameters(module.template_embedder)
    _initialize_parameters(module.encoder)
    _initialize_parameters(module.pairwise_geometry_head)
    _initialize_parameters(module.masked_token_head)
    _initialize_parameters(module.predicted_lddt_head)
    _initialize_parameters(module.experimentally_resolved_head)


def _init_RfDiffusionTrunk(module: RfDiffusionTrunk) -> None:
    r"""Initialize encoder blocks, refinement update, and state projections."""
    for block in module.extra_blocks:
        _initialize_parameters(block)  # type: ignore
    for block in module.main_blocks:
        _initialize_parameters(block)  # type: ignore
    if hasattr(module, "refinement_update"):
        _initialize_parameters(module.refinement_update)
    lecun_normal_(module.state_input_projection.weight)
    nn.init.zeros_(module.state_input_projection.bias)
    lecun_normal_(module.state_output_projection.weight)
    nn.init.zeros_(module.state_output_projection.bias)


def _init_RfDiffusionMsaUpdate(module: RfDiffusionMsaUpdate) -> None:
    r"""Initialize MSA row/column attentions, projections, and transition."""
    _initialize_parameters(module.row_attention)
    _initialize_relu_transition(module.transition)
    lecun_normal_(module.pair_projection.weight)
    lecun_normal_(module.state_projection.weight)
    nn.init.zeros_(module.pair_projection.bias)
    nn.init.zeros_(module.state_projection.bias)
    projection = module._column_projection(module.column_attention)
    nn.init.xavier_uniform_(projection.query_projection.weight)
    nn.init.xavier_uniform_(projection.key_projection.weight)
    nn.init.xavier_uniform_(projection.value_projection.weight)
    nn.init.zeros_(projection.gate_projection.weight)
    if projection.gate_projection.bias is not None:
        nn.init.ones_(projection.gate_projection.bias)
    nn.init.zeros_(projection.output_projection.weight)
    nn.init.zeros_(projection.output_projection.bias)


def _init_RfDiffusionTrunkBlock(module: RfDiffusionTrunkBlock) -> None:
    r"""Initialize the MSA block, outer-product mean, pair block, and structure update."""
    _initialize_parameters(module.msa_block)  # type: ignore
    _initialize_parameters(module.outer_product_mean)
    _initialize_parameters(module.pair_block)
    _initialize_parameters(module.structure_update)


def _init_RfDiffusionMsaEmbeddings(module: RfDiffusionMsaEmbeddings) -> None:
    r"""Initialize the MSA and pair input embeddings."""
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.query_embedding.weight)
    lecun_normal_(module.pair_left_embedding.weight)
    lecun_normal_(module.pair_right_embedding.weight)
    lecun_normal_(module.state_embedding.weight)
    _zero_bias(module.msa_projection)


def _init_RfDiffusionExtraMsaEmbeddings(module: RfDiffusionExtraMsaEmbeddings) -> None:
    r"""Initialize the extra MSA input projection."""
    lecun_normal_(module.msa_projection.weight)
    _zero_bias(module.msa_projection)


def _init_RfDiffusionRecyclingEmbeddings(module: RfDiffusionRecyclingEmbeddings) -> None:
    r"""Initialize the recycling pair projection."""
    lecun_normal_(module.pair_projection.weight)
    _zero_bias(module.pair_projection)


def _init_RfDiffusionTemplateEmbedder(module: RfDiffusionTemplateEmbedder) -> None:
    r"""Initialize the template single/pair projections and template attention."""
    lecun_normal_(module.pair_projection.weight)
    _zero_bias(module.pair_projection)
    _initialize_parameters(module.template_pair_stack)
    nn.init.kaiming_normal_(module.single_feed_forward.input_projection.weight, nonlinearity="relu")
    _zero_bias(module.single_feed_forward.input_projection)
    lecun_normal_(module.single_feed_forward.output_projection.weight)
    _zero_bias(module.single_feed_forward.output_projection)
    for attention in (module.state_attention, module.pair_attention):
        projection = attention.projection
        nn.init.xavier_uniform_(projection.query_projection.weight)
        nn.init.xavier_uniform_(projection.key_projection.weight)
        nn.init.xavier_uniform_(projection.value_projection.weight)
        nn.init.zeros_(projection.output_projection.weight)
        nn.init.zeros_(projection.output_projection.bias)


def _init_RfDiffusionTemplatePairStack(module: RfDiffusionTemplatePairStack) -> None:
    r"""Initialize every template pair block."""
    for block in module.blocks:
        _initialize_parameters(block)  # type: ignore


def _init_RfDiffusionPairUpdate(module: RfDiffusionPairUpdate) -> None:
    r"""Initialize pair axial attentions, structure bias, and transition."""
    _initialize_parameters(module.row_attention)
    _initialize_parameters(module.column_attention)
    _initialize_relu_transition(module.transition)
    nn.init.kaiming_normal_(module.radial_feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.radial_feed_forward.input_projection.bias)
    lecun_normal_(module.radial_feed_forward.output_projection.weight)
    nn.init.zeros_(module.radial_feed_forward.output_projection.bias)


def _init_RfDiffusionOuterProductUpdate(module: RfDiffusionOuterProductUpdate) -> None:
    r"""Initialize the outer-product pair update projections."""
    lecun_normal_(module.left_projection.weight)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    nn.init.zeros_(module.right_projection.bias)
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RfDiffusionStructureUpdate(module: RfDiffusionStructureUpdate) -> None:
    r"""Initialize structure-update projections, SE(3) transformer, and torsion head."""
    _initialize_parameters(module.se3_transformer)
    _initialize_parameters(module.torsion_head)
    lecun_normal_(module.node_projection.weight)
    lecun_normal_(module.pair_projection.weight)
    lecun_normal_(module.geometry_projection.weight)
    nn.init.zeros_(module.node_projection.bias)
    nn.init.zeros_(module.pair_projection.bias)
    nn.init.zeros_(module.geometry_projection.bias)


def _init_RfDiffusionTorsionBlock(module: RfDiffusionTorsionBlock) -> None:
    r"""Initialize the feed-forward input with Kaiming-normal weights and zero the output."""
    nn.init.kaiming_normal_(module.feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.feed_forward.input_projection.bias)
    nn.init.zeros_(module.feed_forward.output_projection.weight)
    nn.init.zeros_(module.feed_forward.output_projection.bias)


def _init_RfDiffusionTorsionHead(module: RfDiffusionTorsionHead) -> None:
    r"""Initialize torsion-head projections and residual blocks."""
    for block in module.blocks:
        _initialize_parameters(block)  # type: ignore
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.state_projection.weight)
    lecun_normal_(module.output_projection.weight)
    nn.init.zeros_(module.msa_projection.bias)
    nn.init.zeros_(module.state_projection.bias)
    nn.init.zeros_(module.output_projection.bias)


def _init_RfDiffusionPairwiseGeometryHead(module: RfDiffusionPairwiseGeometryHead) -> None:
    r"""Zero-initialize the pairwise geometry projection heads."""
    _zero_linear(module.symmetric_projection)
    _zero_linear(module.asymmetric_projection)


def _init_RfDiffusionMaskedTokenHead(module: RfDiffusionMaskedTokenHead) -> None:
    r"""Zero-initialize the masked-token head."""
    _zero_linear(module.projection)


def _init_RfDiffusionPredictedLddtHead(module: RfDiffusionPredictedLddtHead) -> None:
    r"""Zero-initialize the pLDDT head."""
    _zero_linear(module.projection)


def _init_RfDiffusionExperimentallyResolvedHead(module: RfDiffusionExperimentallyResolvedHead) -> None:
    r"""Zero-initialize the experimentally-resolved head."""
    _zero_linear(module.projection)


_PARAMETER_INITIALIZERS: dict[type[nn.Module], Callable[[Any], None]] = {
    RfDiffusionDenoiser: _init_RfDiffusionDenoiser,
    RfDiffusionTrunk: _init_RfDiffusionTrunk,
    RfDiffusionMsaUpdate: _init_RfDiffusionMsaUpdate,
    RfDiffusionTrunkBlock: _init_RfDiffusionTrunkBlock,
    RfDiffusionMsaEmbeddings: _init_RfDiffusionMsaEmbeddings,
    RfDiffusionExtraMsaEmbeddings: _init_RfDiffusionExtraMsaEmbeddings,
    RfDiffusionRecyclingEmbeddings: _init_RfDiffusionRecyclingEmbeddings,
    RfDiffusionTemplateEmbedder: _init_RfDiffusionTemplateEmbedder,
    RfDiffusionTemplatePairStack: _init_RfDiffusionTemplatePairStack,
    RfDiffusionPairUpdate: _init_RfDiffusionPairUpdate,
    RfDiffusionOuterProductUpdate: _init_RfDiffusionOuterProductUpdate,
    RfDiffusionStructureUpdate: _init_RfDiffusionStructureUpdate,
    RfDiffusionTorsionBlock: _init_RfDiffusionTorsionBlock,
    RfDiffusionTorsionHead: _init_RfDiffusionTorsionHead,
    RfDiffusionPairwiseGeometryHead: _init_RfDiffusionPairwiseGeometryHead,
    RfDiffusionMaskedTokenHead: _init_RfDiffusionMaskedTokenHead,
    RfDiffusionPredictedLddtHead: _init_RfDiffusionPredictedLddtHead,
    RfDiffusionExperimentallyResolvedHead: _init_RfDiffusionExperimentallyResolvedHead,
}


def _initialize_parameters(module: nn.Module) -> None:
    r"""Apply one module's custom parameter initialization through its class initializer."""
    for cls in type(module).__mro__:
        initializer = _PARAMETER_INITIALIZERS.get(cls)
        if initializer is not None:
            initializer(module)
            return
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()


def _apply_token_noise(
    operation: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
    coordinates: Tensor,
    mask: Tensor,
    fixed: Tensor | None,
    timesteps: Tensor,
) -> Tensor:
    r"""Apply a token-wise noise transform with each sample's timestep."""
    nested = isinstance(coordinates, NestedTensor)

    def flatten(value: Tensor) -> Tensor:
        if isinstance(value, NestedTensor):
            return value.values() if value.ragged_dims else value.values().flatten(0, 1)
        if nested and coordinates.ragged_dims and value.ndim == 2:
            batch = coordinates.packed_batch_indices(device=value.device)
            local = coordinates.packed_local_indices()
            return value[batch, local]
        return value.flatten(0, 1)

    points = flatten(coordinates)
    if nested and coordinates.ragged_dims:
        times = timesteps[coordinates.packed_batch_indices(device=timesteps.device)]
    elif nested:
        times = timesteps.repeat_interleave(coordinates.values().shape[1])
    else:
        times = timesteps.repeat_interleave(coordinates.shape[1])
    frozen = points.new_zeros(points.shape[0], dtype=torch.bool) if fixed is None else flatten(fixed)
    result = operation(points, flatten(mask), frozen, times[:, None])
    if nested:
        return coordinates.packed_like(result.reshape_as(coordinates.values()))
    return result.reshape_as(coordinates)


class _RfDiffusionProteinGeometry(NamedTuple):
    r"""Protein chemistry tables used to reconstruct coordinates and torsions."""

    base_indices: Tensor
    base_transforms: Tensor
    base_coordinates: Tensor
    torsion_indices: Tensor
    torsion_can_flip: Tensor
    reference_angles: Tensor


class RfDiffusionStructureUpdateOutput(NamedTuple):
    r"""Updated backbone frames, node state, and torsion pairs from one structure-update block."""

    rotations: Tensor
    translations: Tensor
    state: Tensor
    torsion_angles: Tensor


class RfDiffusionTrunkBlockOutput(NamedTuple):
    r"""Updated MSA, pair, frame, state, and torsion tensors from one RFdiffusion iteration block."""

    msa: Tensor
    pair: Tensor
    rotations: Tensor
    translations: Tensor
    state: Tensor
    torsion_angles: Tensor


class RfDiffusionEncoderOutput(NamedTuple):
    r"""Representations and per-block frame and torsion trajectories from the RFdiffusion encoder."""

    msa: Tensor
    pair: Tensor
    rotation_trajectory: Tensor
    translation_trajectory: Tensor
    torsion_trajectory: Tensor
    state: Tensor


class _RfDiffusionGeometryLogits(NamedTuple):
    r"""Channel-first pairwise distance and orientation bin logits."""

    distance_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor


class RfDiffusionDenoiserOutput(NamedTuple):
    r"""Representations, coordinates, logits, and trajectories produced by ``RfDiffusionDenoiser``."""

    single: Tensor
    pair: Tensor
    backbone_coordinates: Tensor
    state: Tensor
    torsion_angles: Tensor
    sequence_logits: Tensor
    plddt_fraction: Tensor
    geometry_logits: _RfDiffusionGeometryLogits
    plddt_logits: Tensor
    resolved_log_odds: Tensor
    backbone_trajectory: Tensor
    torsion_trajectory: Tensor


@tensorclass
class RfDiffusionPotentialInput:
    r"""Numeric geometric-potential program over RFdiffusion atom14 points."""

    point_atom_index: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    point_local_coordinates: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    frame_atom_index: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    coordination_point_index: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    coordination_ptr: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    coordination_center: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    coordination_scale: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    coordination_weight: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    radius_point_index: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    radius_ptr: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    radius_threshold: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    radius_weight: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    substrate_point_index: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    substrate_ptr: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    substrate_parameters: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    substrate_nearest_only: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})


@tensorclass
class RfDiffusionInput:
    r"""
    Input tensors for RFdiffusion.

    ``B`` is batch size, ``N`` is residue count, ``U`` is symmetry unit count, and ``R`` is residues per
    symmetry unit. Dense inputs carry an explicit leading batch axis; ragged inputs store residue-axis fields as
    ``NestedTensor`` values with batch-first elements ordered by item.

    Attributes:
        noisy_coordinates: Atom14 input coordinates with shape ``(B, N, 14, 3)`` in angstroms.
        noisy_coordinate_mask: Available atom14 coordinates with shape ``(B, N, 14)``.
        residue_type_features: One-hot residue features with shape ``(B, N, len(TOKENS))`` in canonical token order.
            Positions with hidden identities use ``<mask>``.
        residue_index: Residue sequence indices with shape ``(B, N)``.
        chain_index: Chain indices with shape ``(B, N)``.
        motif_mask: Fixed structure positions with shape ``(B, N)``.
        sequence_visible_mask: Visible sequence identities with shape ``(B, N)``.
        hotspot_mask: Hotspot positions with shape ``(B, N)``.
        cyclic_mask: Cyclic-chain residue mask with shape ``(B, N)``.
        secondary_structure: Secondary-structure features with shape ``(B, N, 4)``.
        block_adjacency: Block adjacency features with shape ``(B, N, N, 3)``.
        timestep: Diffusion timesteps as a scalar or with shape ``(B,)``.
        symmetry_residue_index: Residue rows by symmetry unit with shape ``(U, R)``.
        symmetry_rotation: Symmetry rotations with shape ``(U, 3, 3)``.
        symmetry_radial_axis: Symmetry radial axes with shape ``(U, 3)``.
        symmetry_radial_mask: Radial axis mask with shape ``(U,)``.
        potentials: Prepared geometric-potential tensors.
    """

    noisy_coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    noisy_coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_type_features: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_index: Tensor = field(metadata={"ragged_dims": (0,)})
    chain_index: Tensor = field(metadata={"ragged_dims": (0,)})
    motif_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    sequence_visible_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    hotspot_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    cyclic_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    secondary_structure: Tensor = field(metadata={"ragged_dims": (0,)})
    block_adjacency: Tensor = field(metadata={"ragged_dims": (0, 1)})
    timestep: Tensor = field(metadata={"ragged_dims": ()})
    symmetry_residue_index: Tensor = field(metadata={"batched": False, "ragged_dims": (0, 1)})
    symmetry_rotation: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    symmetry_radial_axis: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    symmetry_radial_mask: Tensor = field(metadata={"batched": False, "ragged_dims": (0,)})
    potentials: RfDiffusionPotentialInput  # type: ignore


class RfDiffusionOutput(TensorCollection):
    r"""
    Predictions from one RFdiffusion denoising pass.

    The output includes intermediate representations.

    ``B`` is batch size, ``N`` is residue count, and ``T`` is the number of
    structure-update blocks.

    Attributes:
        single: Per-residue representation with shape ``(B, N, C_single)``.
        pair: Pair representation with shape ``(B, N, N, C_pair)``.
        backbone_coordinates: Predicted ``(N, CA, C)`` coordinates with shape
            ``(B, N, 3, 3)`` in angstroms.
        state: Final structure-state representation with shape ``(B, N, C_state)``.
        torsion_angles: Ten raw ``(cos, sin)`` torsion pairs with shape
            ``(B, N, 10, 2)``.
        sequence_logits: Per-residue logits with shape ``(B, N, len(TOKENS))`` in canonical token order.
            Classes outside the 20 standard amino acids and ``X`` have logit ``-inf``.
        plddt_fraction: Expected per-residue pLDDT fraction with shape ``(B, N)``
            on the 0--1 scale.
        distance_logits: Pairwise distance-bin logits with shape
            ``(B, N, N, D_distance)``.
        omega_logits: Pairwise omega-bin logits with shape
            ``(B, N, N, D_omega)``.
        theta_logits: Pairwise theta-bin logits with shape
            ``(B, N, N, D_theta)``.
        phi_logits: Pairwise phi-bin logits with shape ``(B, N, N, D_phi)``.
        plddt_logits: Per-residue pLDDT-bin logits with shape ``(B, N, D_plddt)``.
        resolved_log_odds: Per-residue experimentally-resolved log-odds with
            shape ``(B, N)``.
        backbone_trajectory: Batch-first backbone coordinates with shape
            ``(B, T, N, 3, 3)`` in angstroms.
        torsion_trajectory: Batch-first torsion pairs with shape ``(B, T, N, 10, 2)``.

    Ragged ``NestedTensor`` inputs return nested fields with the same batch-first axes and per-item
    residue layout; trajectories have logical shape ``(B, T, N, ...)`` over the ragged residue axis.
    """

    single: Tensor
    pair: Tensor
    backbone_coordinates: Tensor
    state: Tensor
    torsion_angles: Tensor
    sequence_logits: Tensor
    plddt_fraction: Tensor
    distance_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor
    plddt_logits: Tensor
    resolved_log_odds: Tensor
    backbone_trajectory: Tensor
    torsion_trajectory: Tensor


class RfDiffusionTrajectory(TensorCollection):
    r"""
    One RFdiffusion reverse-sampling trajectory.

    Trajectories are batch-first and final-first for both dense and ragged batches. Dense fields have
    shape ``(B, S, ...)``; ragged fields are ``NestedTensor`` values with logical shape
    ``(B, S, N, ...)`` over the ragged residue axis ``N``.

    Attributes:
        timesteps: Descending diffusion timesteps with shape ``(B, S)``.
        plddt_fraction: Per-step, per-residue pLDDT fractions with shape ``(B, S, N)`` for dense batches,
            or a ``NestedTensor`` with logical shape ``(B, S, N)`` over a ragged residue axis.
        predicted_clean_coordinates: Predicted clean atom coordinates with shape ``(B, S, N, A, 3)`` in
            angstroms, or a ``NestedTensor`` with logical shape ``(B, S, N, A, 3)`` for ragged batches.
        next_step_coordinates: Next-step atom coordinates with shape ``(B, S, N, A, 3)`` in angstroms, or the
            corresponding ragged ``NestedTensor``.
    """

    timesteps: Tensor
    plddt_fraction: Tensor
    predicted_clean_coordinates: Tensor
    next_step_coordinates: Tensor


if TYPE_CHECKING:
    _OptionalRfDiffusionTrajectory: TypeAlias = RfDiffusionTrajectory | None
else:
    _OptionalRfDiffusionTrajectory = NotRequired[RfDiffusionTrajectory]


class RfDiffusionSamplingOutput(TensorCollection):
    r"""
    Predictions from one RFdiffusion sampling call.

    ``B`` is batch size, ``N`` is residue count, and ``A`` is the atom-slot count.

    Attributes:
        coordinates: Final atom14 coordinates with shape ``(B, N, 14, 3)`` in angstroms, or a ``NestedTensor``
            with logical shape ``(B, N, 14, 3)`` and a ragged residue axis for ragged inputs.
        plddt_fraction: Per-residue pLDDT fractions with shape ``(B, N)`` on the 0--1 scale, or a nested
            residue-axis tensor.
        trajectory: Reverse-sampling trajectory with batch-first dense ``(B, S, ...)`` or nested
            ``(B, S, N, ...)`` fields, present when ``return_trajectory=True``.
    """

    coordinates: Tensor
    plddt_fraction: Tensor
    trajectory: _OptionalRfDiffusionTrajectory


@tensorclass
class RfDiffusionStructureTarget:
    r"""
    Clean atom14 coordinate and token truth for RFdiffusion training.

    Upstream RFdiffusion did not release training scripts; this target contract
    supports the paper-based training objective from Watson et al. (2023).

    Attributes:
        coordinates: Target atom14 coordinates with shape ``(B, N, 14, 3)`` in angstroms.
        coordinate_mask: Resolved atom14 coordinate mask with shape ``(B, N, 14)``.
        token_mask: Valid residue mask with shape ``(B, N)``.
        token_ids: Unmasked canonical token class indices with shape ``(B, N)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_ids: Tensor = field(metadata={"ragged_dims": (0,)})
