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

r"""PyTorch RFantibody model."""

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
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, einsum, nn
from torch.nn import functional as F

from ...chemistry import profile as chemistry_profile
from ...chemistry.profile import (
    aa2long,
    aa2num,
    canonical_protein_chemistry_rows,
    num2aa,
)
from ...data.residue_constants import AMINO_ACID_CHI_ATOM_INDICES, atom_types
from ...data.tokenization import (
    STANDARD_AMINO_ACID_TOKEN_IDS,
    STANDARD_AMINO_ACID_TOKENS,
    TOKEN_INDEX,
    TOKENS,
    residue_name_to_token_id,
)
from ...errors import RequestRef, fail
from ...functions import banded_pair_mask, radial_basis, weighted_mean
from ...functions.batch import flatten_batch, repeat_batch
from ...functions.chemistry import angle_features, dihedral_features, make_frame
from ...functions.diffusion.ddpm import ddpm_forward_step, ddpm_posterior
from ...functions.diffusion.igso3 import so3_exp_map, so3_log_map, so3_project_to_rotation
from ...functions.diffusion.sampling import draw_normal
from ...functions.embedding.position import sequence_separation
from ...functions.geometry import (
    apply_rigid_transform,
    dihedral_angle,
    kabsch_transform,
    quaternion_to_rotation,
    rotation_from_two_vectors,
    smoothed_vector_norm,
    virtual_beta_carbon,
)
from ...functions.kinematics.protein import normalize_quaternions, quaternions_to_rotations
from ...functions.neighbors import make_full_graph, make_protein_topk_graph, make_topk_graph, pair_token_indices
from ...functions.potential import (
    flat_bottom_radial_potential,
    smooth_coordination_potential,
    substrate_interaction_potential,
)
from ...functions.radial import uniform_radial_basis
from ...functions.residue.protein import build_all_atom, get_cb, resolve_source_sequence, rigid_from_3_points
from ...functions.symmetry import update_symmetric_rotations, update_symmetry_subunits
from ...metrics import categorical_expectation
from ...modules.attention import (
    GatedMultiheadAttentionProjection,
    MultiheadAttention,
    MultiheadAttentionProjection,
)
from ...modules.attention.axial import (
    Attention,
    AxialMsaColumnAttention,
    AxialMsaColumnGlobalAttention,
    AxialMsaRowAttentionWithBias,
    AxialTransition,
    BiasedAxialAttention,
    LengthNormalizedBiasedAxialAttention,
)
from ...modules.attention.msa import MsaColumnAttention, MsaColumnGlobalAttention
from ...modules.dropout import AxialDropout, StructuredDropout
from ...modules.feedforward import FeedForward
from ...modules.init import lecun_normal_
from ...modules.msa import OuterProductMean
from ...modules.normalization import LayerNorm
from ...modules.pair import LengthNormalizedTriangleMultiplication
from ...modules.se3 import Se3Transformer
from ...modules.transition import FeedForwardTransition
from ...reference.igso3 import calculate_igso3
from ..base import Model
from ..processing import (
    project_model_coordinates,
    project_model_features,
)
from ..proteinmpnn import (
    ProteinMpnnDesignOutput,
    ProteinMpnnInput,
    ProteinMpnnModel,
    ProteinMpnnOutput,
    ProteinMpnnSamplingOutput,
)
from ..tensors import TensorCollection
from .config import (
    RfAntibodyConfig,
    RfAntibodyPairwiseGeometryConfig,
    RfAntibodySe3Config,
)

# Fixed dimensions of the RFdiffusion IGSO(3) lookup table (num_sigma x num_omega). The
# table cannot be regenerated exactly from stored parameters, so it is stored as persistent float32 buffers.
IGSO3_NUM_SIGMA = 500


IGSO3_NUM_OMEGA = 1000


IGSO3_SCHEDULE_FIELDS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("cdf", (IGSO3_NUM_SIGMA, IGSO3_NUM_OMEGA)),
    ("score_norm", (IGSO3_NUM_SIGMA, IGSO3_NUM_OMEGA)),
    ("exp_score_norms", (IGSO3_NUM_SIGMA,)),
    ("discrete_omega", (IGSO3_NUM_OMEGA,)),
    ("discrete_sigma", (IGSO3_NUM_SIGMA,)),
)


_PAIR_MIN_DISTANCE = 2.0


_PAIR_MAX_DISTANCE = 20.0


_NUM_PAIR_DISTANCE_BINS = 36


RFANTIBODY_RESIDUE_TYPES = tuple(num2aa)


#: Index into the parallel atom14 geometry tables.
RFANTIBODY_RESIDUE_TYPE_INDEX = dict(aa2num)


_UNKNOWN_ATOM14_ROW = RFANTIBODY_RESIDUE_TYPE_INDEX["UNK"]


_MASK_ATOM14_ROW = RFANTIBODY_RESIDUE_TYPE_INDEX["MAS"]


RFANTIBODY_UNKNOWN_TOKEN_ID = TOKEN_INDEX["X"]


RFANTIBODY_MASK_TOKEN_ID = TOKEN_INDEX["<mask>"]


ATOM14_ROWS_BY_TOKEN = torch.tensor(canonical_protein_chemistry_rows(), dtype=torch.int64)


_nonstandard_tokens = torch.ones(len(TOKENS), dtype=torch.bool)


_nonstandard_tokens[list(STANDARD_AMINO_ACID_TOKEN_IDS)] = False


_nonstandard_tokens[RFANTIBODY_MASK_TOKEN_ID] = False


ATOM14_ROWS_BY_TOKEN[_nonstandard_tokens] = _UNKNOWN_ATOM14_ROW


RFANTIBODY_ATOM14_NAMES = tuple(
    tuple(None if atom is None or not str(atom).strip() else str(atom).strip() for atom in row[:14])
    for row in aa2long[: len(RFANTIBODY_RESIDUE_TYPES)]
)


_CHI_ATOM_NAMES: tuple[tuple[tuple[str, ...] | None, ...], ...] = tuple(
    tuple(
        None if not any(int(index) for index in chi) else tuple(atom_types[int(index)] for index in chi)
        for chi in AMINO_ACID_CHI_ATOM_INDICES[row]
    )
    for row in range(len(AMINO_ACID_CHI_ATOM_INDICES))
) + (
    (None, None, None, None),
)


_INITIAL_COORDINATES = torch.full((27, 3), float("nan"))


_INITIAL_COORDINATES[0] = torch.tensor([-0.5272, 1.3593, 0.0000])


_INITIAL_COORDINATES[1] = torch.tensor([0.0000, 0.0000, 0.0000])


_INITIAL_COORDINATES[2] = torch.tensor([1.5233, 0.0000, 0.0000])


_INITIAL_COORDINATES[3] = torch.tensor([2.0505, 1.3593, 0.0000])


_INITIAL_COORDINATES[4] = torch.tensor([-0.5291, -0.7749, -1.2056])


class RfAntibodyModel(Model):
    r"""
    Generate antibody backbones with RFantibody.

    Training ``forward`` accepts [`RfAntibodyInput`][] and returns [`RfAntibodyOutput`][].
    Sampling returns [`RfAntibodySamplingOutput`][].
    [`RfAntibodyPipeline`][ofoldx.models.rfantibody.RfAntibodyPipeline] prepares inputs and
    decodes sampling tensors into public design results.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rfantibody import RfAntibodyConfig, RfAntibodyModel
        >>> with torch.device("meta"):
        ...     model = RfAntibodyModel(RfAntibodyConfig())
        >>> model.training
        True
    """

    config_class = RfAntibodyConfig
    config: RfAntibodyConfig
    igso3_cdf: Tensor
    igso3_score_norm: Tensor
    igso3_exp_score_norms: Tensor
    igso3_discrete_omega: Tensor
    igso3_discrete_sigma: Tensor
    igso3_schedule_present: Tensor

    def __init__(self, config: RfAntibodyConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        denoiser, preprocess = config.denoiser, config.preprocess
        self.denoiser = RfAntibodyDenoiser(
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
            trunk_se3=denoiser.trunk_se3,
            refinement_se3=denoiser.refinement_se3,
            pairwise_geometry=denoiser.pairwise_geometry,
        )
        self.num_timesteps = config.diffuser.num_timesteps
        self.template_single_feature_size = preprocess.template_single_feature_size
        self.template_pair_feature_size = preprocess.template_pair_feature_size
        self.sidechain_input = preprocess.sidechain_input
        self.structure_self_conditioning = preprocess.structure_self_conditioning
        self.atom14_reconstruction = RfAntibodyAtom14Reconstruction()
        rf2 = config.rf2
        self.rf2 = RfAntibodyIterativeModule(
            num_extra_blocks=rf2.num_extra_blocks,
            num_main_blocks=rf2.num_main_blocks,
            num_refinement_blocks=rf2.num_refinement_blocks,
            msa_size=rf2.msa_size,
            full_msa_size=rf2.full_msa_size,
            pair_size=rf2.pair_size,
            template_size=rf2.template_size,
            num_msa_attention_heads=rf2.num_msa_attention_heads,
            num_pair_attention_heads=rf2.num_pair_attention_heads,
            num_template_attention_heads=rf2.num_template_attention_heads,
            hidden_size=rf2.hidden_size,
            template_hidden_size=rf2.template_hidden_size,
            dropout=rf2.dropout,
            template_single_feature_size=rf2.template_single_feature_size,
            template_pair_feature_size=rf2.template_pair_feature_size,
            se3_param_full=_se3_parameters(rf2.trunk_se3),
            se3_param_topk=_se3_parameters(rf2.refinement_se3),
            pair_attention_binder=rf2.pair_attention_binder,
            vocab_size=len(TOKENS),
            output_vocab_size=len(TOKENS),
        )
        self.mpnn = ProteinMpnnModel(config.mpnn)
        self.rf2_num_recycles = rf2.num_recycles
        self.rf2_num_plddt_bins = rf2.num_plddt_bins
        self.rf2_num_pae_bins = rf2.num_pae_bins
        # Conversion fills these persistent buffers from the released IGSO(3)
        # lookup table before the model repository is saved.
        for name, shape in IGSO3_SCHEDULE_FIELDS:
            self.register_buffer(f"igso3_{name}", torch.zeros(shape), persistent=True)
        self.register_buffer(
            "igso3_schedule_present",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize all RFantibody parameters in their module construction order."""
        for module in self.modules():
            if module is not self:
                _initialize_parameters(module)

    def forward(
        self,
        input: RfAntibodyInput,
        target: RfAntibodyStructureTarget | None = None,
        *,
        previous_single: Tensor | None = None,
        previous_pair: Tensor | None = None,
        previous_state: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> RfAntibodyOutput:
        r"""
        Run one differentiable RFantibody denoising pass.

        ``B`` is batch size, ``N`` is residue count, and ``T`` is the number of
        structure-update blocks.

        When ``target`` is provided, ``forward`` runs in single-step DDPM training mode
        (paper-based training objective from Bennett et al. 2024/2025; upstream did not
        release training scripts): it samples a random diffusion timestep
        :math:`t \in \{1, \ldots, T\}`, corrupts unmasked residue frames and translations
        while keeping fixed motif/framework residues intact, and runs one denoising pass
        on a shallow clone of ``input``.

        Args:
            input: Processed input containing noisy atom coordinates with shape
                ``(B, N, A, 3)`` in angstroms and one diffusion timestep per batch item.
                Dense batches carry a leading batch axis; variable-length batches use
                ``NestedTensor`` residue fields and return matching nested output fields.
            target: Optional clean atom14 coordinate and token truth activating training mode.
            previous_single: Recycled single representation with shape
                ``(B, N, C_single)``, or `None` to start from zeros.
            previous_pair: Recycled pair representation with shape
                ``(B, N, N, C_pair)``, or `None` to start from zeros.
            previous_state: Recycled structure-state representation with shape
                ``(B, N, C_state)``, or `None` to start from zeros.
            generator: Optional random generator used when sampling training timesteps and noise.

        Returns:
            An [`RfAntibodyOutput`][] containing final backbone coordinates with shape
                ``(B, N, 3, 3)``, residue and pair representations, sequence and confidence
                logits, and dense ``T``-leading trajectories or batch-first nested
                trajectories with shape ``(B, T, N, ...)`` for ragged inputs.
        """
        if target is not None:
            input = self._corrupt_for_training(input, target, generator=generator)
        is_nested = isinstance(input.noisy_coordinates, NestedTensor)
        if is_nested:
            backbone_available = input.noisy_coordinate_mask.values()[..., :3].all()
        else:
            backbone_available = input.noisy_coordinate_mask[..., :3].all()
        if torch.compiler.is_compiling():
            torch._assert_async(backbone_available, "RFantibody forward requires a complete noisy backbone")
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
        return RfAntibodyOutput(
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
            batch_size=[],
        )

    def _corrupt_for_training(
        self,
        input: RfAntibodyInput,
        target: RfAntibodyStructureTarget,
        *,
        generator: torch.Generator | None = None,
    ) -> RfAntibodyInput:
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
                r_clean, t_clean = rigid_from_3_points(c[None, :, 0], c[None, :, 1], c[None, :, 2])
                r_clean = r_clean[0]
                t_clean = t_clean[0]
                finite_rot = torch.isfinite(r_clean).all(dim=(-1, -2)) & (torch.linalg.det(r_clean).abs() > 0.5)
                eye = torch.eye(3, device=device, dtype=torch.float32).expand_as(r_clean)
                r_clean = torch.where(finite_rot[:, None, None], r_clean, eye)
                t_clean = torch.where(
                    torch.isfinite(t_clean).all(dim=-1, keepdim=True), t_clean, torch.zeros_like(t_clean)
                )
                omega = torch.randn((c.shape[0], 3), device=device, dtype=torch.float32, generator=generator) * frac
                rot_noise = so3_exp_map(omega)
                trans_noise = torch.randn((c.shape[0], 3), device=device, dtype=torch.float32, generator=generator) * (
                    frac * 5.0
                )
                local = torch.einsum("nji,naj->nai", r_clean, c - t_clean[:, None, :])
                rotated = torch.einsum("nij,naj->nai", r_clean @ rot_noise, local) + (t_clean + trans_noise)[:, None, :]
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
        input: RfAntibodyInput,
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
    ) -> RfAntibodySamplingOutput:
        r"""
        Sample raw RFantibody backbones on the processed model axes.

        ``self_conditioning`` feeds the preceding predicted-clean backbone into
        the next denoising step. ``symmetric_self_conditioning`` first projects
        that backbone through the declared point group.

        Args:
            input: Single-item processed candidate input (`B=1`).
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
            An [`RfAntibodySamplingOutput`][] containing sampled atom14 coordinates, pLDDT fractions, and
                an optional reverse trajectory.

        Raises:
            ModelCapacityError: ``model_capacity`` if ``input`` has batch size other than 1.
        """
        if input.residue_type_features.shape[0] != 1:
            fail("model_capacity", RequestRef("input", f"batch of {input.residue_type_features.shape[0]}"))
        sampler = RfAntibodySampler(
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

    @torch.no_grad()
    def design_sequences(
        self,
        input: ProteinMpnnInput,
        *,
        num_candidates: int | None = None,
        num_decoding_orders: int = 1,
        temperature: float | None = None,
        coordinate_noise: float | None = None,
        global_logit_bias: Tensor | None = None,
        global_omit_token_mask: Tensor | None = None,
        omit_aas: str | None = None,
        pssm_mixture: float = 0.0,
        pssm_log_odds_threshold: float | None = None,
        generator: torch.Generator | None = None,
    ) -> ProteinMpnnDesignOutput:
        r"""Sample ProteinMPNN sequences and score the input sequence in one call."""
        config = self.config.mpnn
        if global_omit_token_mask is None:
            omitted = config.omit_aas if omit_aas is None else omit_aas
            global_omit_token_mask = _rfantibody_omit_mask(omitted, device=input.sequence_tokens.device)
        return self.mpnn.design(
            input,
            num_candidates=config.num_sequences if num_candidates is None else num_candidates,
            num_decoding_orders=num_decoding_orders,
            temperature=config.temperature if temperature is None else temperature,
            coordinate_noise=config.noise_level if coordinate_noise is None else coordinate_noise,
            global_logit_bias=global_logit_bias,
            global_omit_token_mask=global_omit_token_mask,
            pssm_mixture=pssm_mixture,
            pssm_log_odds_threshold=pssm_log_odds_threshold,
            generator=generator,
        )

    def predict_mpnn(
        self,
        input: ProteinMpnnInput,
        *,
        decoding_ranks: Tensor | None = None,
        coordinate_noise: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> ProteinMpnnOutput:
        r"""Evaluate ProteinMPNN sequence logits for one processed complex."""
        return self.mpnn.forward(
            input,
            decoding_ranks=decoding_ranks,
            coordinate_noise=coordinate_noise,
            generator=generator,
        )

    @torch.no_grad()
    def predict_rf2(
        self,
        input: RfAntibodyRf2Input,
        *,
        num_recycles: int | None = None,
    ) -> RfAntibodyRf2Output:
        r"""
        Predict an antibody-target complex with the antibody-conditioned RF2 network.

        The inputs are the batched tensors produced by the RF2 preprocessor. The
        network recycles its structure prediction ``num_recycles + 1`` times,
        reconstructing all atoms from each refinement and returning the cycle
        with the highest mean predicted LDDT.

        Args:
            input: Batched RF2 network inputs. ``seq`` uses canonical
                ``TOKENS`` residue ids and ``template_single_features`` has ``len(TOKENS) + 2``
                channels, ``template_pair_features`` 44 channels, and ``template_torsion_features`` 30 channels.
            num_recycles: Number of recycling predictions after the initial
                pass. ``None`` uses the configured default.

        Returns:
            An [`RfAntibodyRf2Output`][] with decoded LDDT, PAE, binder
            probability, canonical sequence logits, and all-atom coordinates.
        """
        parameter = next(self.rf2.parameters())
        device, dtype = parameter.device, parameter.dtype
        msa_latent = input.msa_latent.to(device=device, dtype=dtype)
        msa_full = input.msa_full.to(device=device, dtype=dtype)
        sequence_tokens = input.seq.to(device=device, dtype=torch.long)
        residue_index = input.idx.to(device=device, dtype=torch.long)
        template_single_features = input.template_single_features.to(device=device, dtype=dtype)
        template_pair_features = input.template_pair_features.to(device=device, dtype=dtype)
        template_coordinates_all = input.template_coordinates.to(device=device, dtype=dtype)
        template_torsion_features = input.template_torsion_features.to(device=device, dtype=dtype)
        template_pair_mask = input.template_pair_mask.to(device=device, dtype=dtype)
        same_chain = input.same_chain.to(device=device).bool()
        if msa_latent.ndim == 3:
            msa_latent = msa_latent.unsqueeze(0)
        if msa_full.ndim == 3:
            msa_full = msa_full.unsqueeze(0)
        if sequence_tokens.ndim == 1:
            sequence_tokens = sequence_tokens.unsqueeze(0)
        if residue_index.ndim == 1:
            residue_index = residue_index.unsqueeze(0)
        if template_single_features.ndim == 3:
            template_single_features = template_single_features.unsqueeze(0)
        if template_pair_features.ndim == 4:
            template_pair_features = template_pair_features.unsqueeze(0)
        if template_coordinates_all.ndim == 4:
            template_coordinates_all = template_coordinates_all.unsqueeze(0)
        if template_torsion_features.ndim == 3:
            template_torsion_features = template_torsion_features.unsqueeze(0)
        if template_pair_mask.ndim == 3:
            template_pair_mask = template_pair_mask.unsqueeze(0)
        if same_chain.ndim == 2:
            same_chain = same_chain.unsqueeze(0)
        batch, length = sequence_tokens.shape[:2]
        if (
            template_coordinates_all.ndim >= 4
            and template_coordinates_all.shape[-1] == 3
            and template_coordinates_all.shape[-2] in (27, 3)
        ):
            template_coordinates_ca = template_coordinates_all[..., 1, :]
        else:
            template_coordinates_ca = template_coordinates_all
        if template_coordinates_ca.shape[-1] != 3:
            fail("value_invalid", RequestRef("template_coordinates", str(tuple(template_coordinates_all.shape))))
        current_coordinates = (
            input.xyz_prev.to(device=device, dtype=dtype)
            if input.xyz_prev is not None
            else template_coordinates_all[:, 0].clone()
        )
        if current_coordinates.ndim == 3:
            current_coordinates = current_coordinates.unsqueeze(0)
        mask_recycle = input.mask_recycle
        if mask_recycle is not None:
            mask_recycle = mask_recycle.to(device=device, dtype=dtype)
            if mask_recycle.ndim == 2:
                mask_recycle = mask_recycle.unsqueeze(0)
        cycles = self.rf2_num_recycles if num_recycles is None else int(num_recycles)
        if cycles < 0:
            fail("value_invalid", RequestRef("num_recycles", str(cycles)))
        converter = RfAntibodyCoordinateConverter(canonical_to_source=ATOM14_ROWS_BY_TOKEN).to(device=device)
        lddt_probability_cycle: list[Tensor] = []
        lddt_logits_cycle: list[Tensor] = []
        lddt_cycle: list[Tensor] = []
        pae_logits_cycle: list[Tensor] = []
        pae_cycle: list[Tensor] = []
        binder_cycle: list[Tensor] = []
        sequence_logits_cycle: list[Tensor] = []
        resolved_cycle: list[Tensor] = []
        distance_cycle: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        refined_cycle: list[Tensor] = []
        coordinates_cycle: list[Tensor] = []
        torsion_angles_cycle: list[Tensor] = []
        msa_cycle: list[Tensor] = []
        pair_cycle: list[Tensor] = []
        state_cycle: list[Tensor] = []
        msa_prev: Tensor | None = None
        pair_prev: Tensor | None = None
        state_prev: Tensor | None = None
        for _ in range(cycles + 1):
            output = self.rf2(
                msa_latent=msa_latent,
                msa_full=msa_full,
                seq=sequence_tokens,
                idx=residue_index,
                xyz_prev=current_coordinates,
                template_single_features=template_single_features,
                template_pair_features=template_pair_features,
                template_coordinates=template_coordinates_ca,
                template_torsion_features=template_torsion_features,
                template_pair_mask=template_pair_mask,
                same_chain=same_chain,
                msa_prev=msa_prev,
                pair_prev=pair_prev,
                state_prev=state_prev,
                mask_recycle=mask_recycle,
            )
            (
                distance_logits,
                sequence_logits,
                resolved_logits,
                pae_logits,
                binder_probability,
                predicted_coordinates,
                predicted_torsion_angles,
                _symmetry_subunit_map,
                lddt_logits,
                msa_output,
                pair_output,
                state_output,
            ) = output
            predicted_backbone = predicted_coordinates[-1]
            current_torsion_angles = predicted_torsion_angles[-1]
            msa_prev, pair_prev, state_prev = msa_output, pair_output, state_output
            mask_recycle = None
            _, all_atom = converter.compute_all_atom(sequence_tokens, predicted_backbone, current_torsion_angles)
            current_coordinates = all_atom
            lddt_bins_count = lddt_logits.shape[1]
            lddt_bins = torch.linspace(1.0 / lddt_bins_count, 1.0, lddt_bins_count, device=device, dtype=dtype)
            lddt_bins = lddt_bins - 0.5 / lddt_bins_count
            lddt_probability = lddt_logits.softmax(dim=1)
            predicted_lddt = (lddt_probability * lddt_bins[None, :, None]).sum(dim=1)
            pae_bins_count = pae_logits.shape[1]
            pae_bins = torch.linspace(0.5, 0.5 * (pae_bins_count - 1), pae_bins_count, device=device, dtype=dtype)
            pae = (pae_logits.softmax(dim=1) * pae_bins[None, :, None, None]).sum(dim=1)
            if sequence_logits.ndim == 3 and sequence_logits.shape[1] == len(TOKENS):
                vocabulary_logits = sequence_logits
            else:
                vocabulary_logits = sequence_logits.reshape(batch, len(TOKENS), length)
            canonical_sequence_logits = vocabulary_logits.transpose(1, 2)
            binder_scores = binder_probability.detach().to(dtype=dtype).reshape(-1)
            if binder_scores.numel() != batch:
                binder_scores = binder_scores.mean().expand(batch)
            lddt_probability_cycle.append(lddt_probability)
            lddt_logits_cycle.append(lddt_logits)
            lddt_cycle.append(predicted_lddt)
            pae_logits_cycle.append(pae_logits)
            pae_cycle.append(pae)
            binder_cycle.append(binder_scores)
            sequence_logits_cycle.append(canonical_sequence_logits)
            resolved_cycle.append(resolved_logits)
            distance_cycle.append(distance_logits)
            refined_cycle.append(predicted_backbone)
            coordinates_cycle.append(all_atom)
            torsion_angles_cycle.append(current_torsion_angles)
            msa_cycle.append(msa_output)
            pair_cycle.append(pair_output)
            state_cycle.append(state_output)

        cycle_scores = torch.stack(tuple(lddt_cycle), dim=0).mean(dim=-1)  # (cycles+1, B)
        best_cycle = cycle_scores.argmax(dim=0)
        batch_indices = torch.arange(batch, device=device)

        def select(values: list[Tensor]) -> Tensor:
            stacked = torch.stack(values, dim=0)
            return stacked[best_cycle, batch_indices]

        predicted_lddt = select(lddt_cycle)
        lddt_logits_best = select(lddt_logits_cycle)
        lddt_probability_best = select(lddt_probability_cycle)
        pae_logits_best = select(pae_logits_cycle)
        pae_best = select(pae_cycle)
        binder_best = select(binder_cycle)
        sequence_best = select(sequence_logits_cycle)
        resolved_best = select(resolved_cycle)
        refined_best = select(refined_cycle)
        coordinates_best = select(coordinates_cycle)
        torsion_angles_best = select(torsion_angles_cycle)
        msa_best = select(msa_cycle)
        pair_best = select(pair_cycle)
        state_best = select(state_cycle)
        distance_best = tuple(select([value[i] for value in distance_cycle]) for i in range(4))
        interaction_mask = ~same_chain
        interaction_count = interaction_mask.sum(dim=(-1, -2)).clamp_min(1).to(dtype)
        interaction_pae = (pae_best * interaction_mask.to(dtype)).sum(dim=(-1, -2)) / interaction_count
        return RfAntibodyRf2Output(
            distance_logits=distance_best[0],
            omega_logits=distance_best[1],
            theta_logits=distance_best[2],
            phi_logits=distance_best[3],
            sequence_logits=sequence_best,
            resolved_logits=resolved_best,
            pae_logits=pae_logits_best,
            pae=pae_best,
            interaction_pae=interaction_pae,
            binder_probability=binder_best,
            predicted_lddt=predicted_lddt,
            lddt_logits=lddt_logits_best,
            lddt_probability=lddt_probability_best,
            coordinates=coordinates_best,
            refined_coordinates=refined_best,
            torsion_angles=torsion_angles_best,
            msa=msa_best,
            pair=pair_best,
            state=state_best,
            best_cycle=best_cycle,
            coordinate_cycles=torch.stack(coordinates_cycle, dim=0),
            predicted_lddt_cycles=torch.stack(lddt_cycle, dim=0),
            batch_size=[],
        )

    @torch.no_grad()
    def sample_sequences(
        self,
        input: ProteinMpnnInput,
        *,
        num_samples: int | None = None,
        temperature: float | None = None,
        decoding_ranks: Tensor | None = None,
        coordinate_noise: float | None = None,
        global_logit_bias: Tensor | None = None,
        global_omit_token_mask: Tensor | None = None,
        omit_aas: str | None = None,
        pssm_mixture: float = 0.0,
        pssm_log_odds_threshold: float | None = None,
        generator: torch.Generator | None = None,
    ) -> ProteinMpnnSamplingOutput:
        r"""Sample interface sequences with ProteinMPNN under configuration defaults."""
        config = self.config.mpnn
        if global_omit_token_mask is None:
            omitted = config.omit_aas if omit_aas is None else omit_aas
            global_omit_token_mask = _rfantibody_omit_mask(omitted, device=input.sequence_tokens.device)
        return self.mpnn.sample(
            input,
            num_samples=config.num_sequences if num_samples is None else num_samples,
            temperature=config.temperature if temperature is None else temperature,
            decoding_ranks=decoding_ranks,
            coordinate_noise=config.noise_level if coordinate_noise is None else coordinate_noise,
            global_logit_bias=global_logit_bias,
            global_omit_token_mask=global_omit_token_mask,
            pssm_mixture=pssm_mixture,
            pssm_log_odds_threshold=pssm_log_odds_threshold,
            generator=generator,
        )

    def score_sequences(
        self,
        input: ProteinMpnnInput,
        *,
        num_decoding_orders: int = 1,
        decoding_ranks: Tensor | None = None,
        coordinate_noise: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> ProteinMpnnOutput:
        r"""Score an observed sequence over one or more ProteinMPNN decoding orders."""
        return self.mpnn.score(
            input,
            num_decoding_orders=num_decoding_orders,
            decoding_ranks=decoding_ranks,
            coordinate_noise=coordinate_noise,
            generator=generator,
        )

    def _features(
        self,
        input: RfAntibodyInput,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Build the exact MSA/template feature channels."""
        residue_type_features = input.residue_type_features
        if isinstance(residue_type_features, NestedTensor):
            return self._features_nested(input)
        latent_msa = torch.cat(
            (
                residue_type_features[:, None],
                residue_type_features[:, None],
                torch.zeros_like(residue_type_features[:, None, :, :4]),
            ),
            dim=-1,
        )
        latent_msa[:, :, 0, 2 * len(TOKENS) + 2] = 1
        latent_msa[:, :, -1, 2 * len(TOKENS) + 3] = 1
        full_msa = torch.cat(
            (residue_type_features[:, None], torch.zeros_like(residue_type_features[:, None, :, :3])), dim=-1
        )
        full_msa[:, :, 0, len(TOKENS) + 1] = 1
        full_msa[:, :, -1, len(TOKENS) + 2] = 1

        masked = residue_type_features[..., TOKEN_INDEX["<mask>"]] > 0.5
        visible_residue_type_features = residue_type_features.clone()
        visible_residue_type_features[..., TOKEN_INDEX["<mask>"]] = 0
        if not self.config.antibody.no_bugfix_template_single_mask:
            visible_residue_type_features[..., TOKEN_INDEX["X"]] = visible_residue_type_features[
                ..., TOKEN_INDEX["X"]
            ].masked_fill(masked, 1)
        template_single_features = visible_residue_type_features[:, None]
        step_fraction = (1 - input.timestep.to(residue_type_features.dtype) / float(self.num_timesteps))[
            :, None
        ].expand_as(input.motif_mask)
        time = step_fraction.masked_fill(
            input.motif_mask,
            1,
        )
        template_single_features = torch.cat((template_single_features, time[:, None, :, None]), dim=-1)
        extra_template_features = self.template_single_feature_size - len(TOKENS)
        if extra_template_features >= 2:
            # Antibody RFdiffusion appends the hotspot plane immediately after the
            # confidence/time plane (upstream template single features = protein tokens + confidence + hotspot).
            template_single_features = torch.cat(
                (
                    template_single_features,
                    (
                        input.hotspot_mask[:, None, :, None].to(residue_type_features.dtype)
                        if self.config.preprocess.hotspot_feature
                        else torch.zeros_like(time[:, None, :, None])
                    ),
                ),
                dim=-1,
            )
        if extra_template_features >= 3:
            template_single_features = torch.cat(
                (template_single_features, torch.zeros_like(time[:, None, :, None])),
                dim=-1,
            )
        if extra_template_features == 7:
            template_single_features = torch.cat((template_single_features, input.secondary_structure[:, None]), dim=-1)

        coordinate_mask = input.noisy_coordinate_mask.clone()
        if self.sidechain_input:
            coordinate_mask[:, :, 3:] &= ~masked[:, :, None]
        else:
            coordinate_mask[:, :, 3:] &= input.motif_mask[:, :, None]
            if not self.config.preprocess.motif_sidechain_input:
                coordinate_mask[:, :, 3:] = False
        coordinates = input.noisy_coordinates.masked_fill(~coordinate_mask[..., None], float("nan"))
        template_coordinates = torch.cat(
            (
                coordinates[:, None],
                torch.full_like(coordinates[:, None, :, :1, :].expand(-1, -1, -1, 13, -1), float("nan")),
            ),
            dim=3,
        )
        template_coordinate_mask = F.pad(coordinate_mask[:, None], (0, 13), value=False)
        template_pair_features = _template_pair_features(
            template_coordinates, coordinate_mask=template_coordinate_mask, backend=self.backend
        )
        chain_index = input.chain_index
        template_torsion_features = _template_torsion_features(
            template_coordinates,
            _atom14_residue_rows(template_single_features[..., : len(TOKENS)].argmax(dim=-1).squeeze(1)),
            F.pad(coordinate_mask[:, None], (0, 13), value=False),
            input.residue_index,
            chain_index,
            backend=self.backend,
        )
        antibody_metadata = (
            input.target_mask is not None or input.design_mask is not None or input.interchain_mask is not None
        )
        if antibody_metadata:
            template_single_features, template_pair_features, template_coordinates, template_coordinate_mask = (
                _rfantibody_templating(
                    self.config.antibody.t_scheme,
                    timestep_fraction=step_fraction,
                    target_mask=input.target_mask,
                    loop_mask=input.design_mask,
                    template_single_features=template_single_features,
                    template_pair_features=template_pair_features,
                    template_coordinates=template_coordinates,
                    template_coordinate_mask=template_coordinate_mask,
                    interchain_mask=input.interchain_mask,
                    hotspot_mask=input.hotspot_mask,
                    self_conditioned=False,
                    template_pair_feature_size=self.template_pair_feature_size,
                    template_single_feature_size=self.template_single_feature_size,
                )
            )
        elif self.template_pair_feature_size == 45:
            template_pair_features = torch.cat(
                (template_pair_features, template_pair_features.new_zeros((*template_pair_features.shape[:-1], 1))),
                dim=-1,
            )
        if self.structure_self_conditioning and not antibody_metadata:
            template_pair_features.zero_()
            template_coordinates = torch.zeros_like(template_coordinates)
            template_coordinate_mask = torch.zeros_like(template_coordinate_mask)
        if self.template_pair_feature_size == 47:
            template_pair_features = torch.cat((template_pair_features, input.block_adjacency[:, None]), dim=-1)
        return (
            latent_msa,
            full_msa,
            template_single_features,
            template_pair_features,
            template_coordinates,
            template_torsion_features,
            template_coordinate_mask,
        )

    def _features_nested(self, input: RfAntibodyInput) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Build MSA and template features natively on packed ragged residue batches."""
        residue_type_features = cast(NestedTensor, input.residue_type_features)
        values = residue_type_features.values()
        device = values.device
        dtype = values.dtype
        batch_size = int(residue_type_features.shape[0])
        max_residues = int(residue_type_features.shape[1])
        offsets = residue_type_features.packed_offsets(device=device, dtype=torch.long)
        batch_indices = residue_type_features.packed_batch_indices(device=device, dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        positions = torch.arange(values.shape[0], device=device) - offsets.index_select(0, batch_indices)
        first = positions == 0
        last = positions == lengths.index_select(0, batch_indices) - 1

        def token_values(value: Tensor | None, *, default: Tensor | None = None) -> Tensor | None:
            r"""Return packed per-token values for a nested or dense padded field."""
            if value is None:
                return default
            if isinstance(value, NestedTensor):
                packed = value.values()
                if packed.shape[0] == values.shape[0]:
                    return packed.to(device=device)
            dense = value.to(device=device)
            if dense.ndim == 0:
                return dense.expand(values.shape[0])
            if dense.ndim >= 2 and dense.shape[0] == batch_size and dense.shape[1] == max_residues:
                return dense[batch_indices, positions]
            if dense.ndim == 1 and dense.shape[0] == max_residues:
                return dense.index_select(0, positions)
            if dense.ndim == 1 and dense.shape[0] == batch_size:
                return dense.index_select(0, batch_indices)
            return dense.expand(values.shape[0], *dense.shape[1:])

        latent_values = values.new_zeros((values.shape[0], 1, 2 * len(TOKENS) + 4))
        latent_values[:, 0, : len(TOKENS)] = values
        latent_values[:, 0, len(TOKENS) : 2 * len(TOKENS)] = values
        latent_values[first, 0, 2 * len(TOKENS) + 2] = 1
        latent_values[last, 0, 2 * len(TOKENS) + 3] = 1
        latent_msa = residue_type_features.unsqueeze(1).packed_with_static_tail(latent_values)

        full_values = values.new_zeros((values.shape[0], 1, len(TOKENS) + 3))
        full_values[:, 0, : len(TOKENS)] = values
        full_values[first, 0, len(TOKENS) + 1] = 1
        full_values[last, 0, len(TOKENS) + 2] = 1
        full_msa = residue_type_features.unsqueeze(1).packed_with_static_tail(full_values)

        masked_values = values[..., TOKEN_INDEX["<mask>"]] > 0.5
        visible_values = values.clone()
        visible_values[..., TOKEN_INDEX["<mask>"]] = 0
        if not self.config.antibody.no_bugfix_template_single_mask:
            visible_values[..., TOKEN_INDEX["X"]] = visible_values[..., TOKEN_INDEX["X"]].masked_fill(masked_values, 1)

        motif_values = cast(Tensor, token_values(input.motif_mask)).bool()
        timestep = input.timestep.values() if isinstance(input.timestep, NestedTensor) else input.timestep
        timestep = timestep.to(device=device)
        if timestep.ndim == 0:
            step = timestep.to(dtype=dtype) / float(self.num_timesteps)
        else:
            if timestep.ndim == 2 and timestep.shape[-1] == 1:
                timestep = timestep.squeeze(-1)
            step = timestep.to(dtype=dtype).index_select(0, batch_indices) / float(self.num_timesteps)
        step_fraction_values = (1 - step).expand(values.shape[0])
        time_values = step_fraction_values.masked_fill(motif_values, 1)

        template_values = torch.cat((visible_values, time_values[:, None]), dim=-1)
        extra_template_features = self.template_single_feature_size - len(TOKENS)
        if extra_template_features >= 2:
            if self.config.preprocess.hotspot_feature:
                hotspot_values = cast(Tensor, token_values(input.hotspot_mask)).to(device=device, dtype=dtype)
            else:
                hotspot_values = torch.zeros_like(time_values)
            template_values = torch.cat((template_values, hotspot_values[:, None]), dim=-1)
        if extra_template_features >= 3:
            template_values = torch.cat((template_values, torch.zeros_like(time_values[:, None])), dim=-1)
        if extra_template_features == 7:
            secondary_values = cast(Tensor, token_values(input.secondary_structure)).to(device=device, dtype=dtype)
            template_values = torch.cat((template_values, secondary_values), dim=-1)
        template_single_features: Tensor = residue_type_features.packed_with_static_tail(template_values)

        coordinate_mask_values = cast(Tensor, token_values(input.noisy_coordinate_mask)).bool().clone()
        if self.sidechain_input:
            coordinate_mask_values[:, 3:] &= ~masked_values[:, None]
        else:
            coordinate_mask_values[:, 3:] &= motif_values[:, None]
            if not self.config.preprocess.motif_sidechain_input:
                coordinate_mask_values[:, 3:] = False
        noisy_coordinates = cast(NestedTensor, input.noisy_coordinates)
        coordinate_values = noisy_coordinates.values().to(dtype=dtype)
        coordinates_values = coordinate_values.masked_fill(~coordinate_mask_values[..., None], float("nan"))
        nan_tail = coordinates_values.new_full((coordinates_values.shape[0], 13, 3), float("nan"))
        template_coordinates: Tensor = noisy_coordinates.packed_with_static_tail(
            torch.cat((coordinates_values, nan_tail), dim=1)
        )
        template_coordinate_mask: Tensor = noisy_coordinates.packed_with_static_tail(
            F.pad(coordinate_mask_values, (0, 13), value=False)
        )
        template_pair_features = _template_pair_features(
            template_coordinates, coordinate_mask=template_coordinate_mask, backend=self.backend
        )
        template_sequence_values = _atom14_residue_rows(
            cast(NestedTensor, template_single_features).values()[..., : len(TOKENS)].argmax(dim=-1)
        )
        template_sequence = cast(NestedTensor, template_single_features).packed_with_static_tail(
            template_sequence_values
        )
        template_torsion_features = _template_torsion_features(
            template_coordinates,
            template_sequence,
            template_coordinate_mask,
            input.residue_index,
            input.chain_index,
            backend=self.backend,
        )

        antibody_metadata = (
            input.target_mask is not None or input.design_mask is not None or input.interchain_mask is not None
        )
        if antibody_metadata:
            step_fraction = residue_type_features.packed_with_static_tail(step_fraction_values)
            template_single_features, template_pair_features, template_coordinates, template_coordinate_mask = (
                _rfantibody_templating(
                    self.config.antibody.t_scheme,
                    timestep_fraction=step_fraction,
                    target_mask=input.target_mask,
                    loop_mask=input.design_mask,
                    template_single_features=template_single_features,
                    template_pair_features=template_pair_features,
                    template_coordinates=template_coordinates,
                    template_coordinate_mask=template_coordinate_mask,
                    interchain_mask=input.interchain_mask,
                    hotspot_mask=input.hotspot_mask,
                    self_conditioned=False,
                    template_pair_feature_size=self.template_pair_feature_size,
                    template_single_feature_size=self.template_single_feature_size,
                )
            )
        elif self.template_pair_feature_size == 45:
            pair_values = template_pair_features.values()
            template_pair_features = cast(NestedTensor, template_pair_features).packed_with_static_tail(
                torch.cat((pair_values, pair_values.new_zeros((pair_values.shape[0], 1))), dim=-1)
            )
        if self.structure_self_conditioning and not antibody_metadata:
            template_pair_features = torch.zeros_like(template_pair_features)
            template_coordinates = torch.zeros_like(template_coordinates)
            template_coordinate_mask = torch.zeros_like(template_coordinate_mask)
        if self.template_pair_feature_size == 47:
            pair_values = template_pair_features.values()
            if isinstance(input.block_adjacency, NestedTensor):
                block_values = input.block_adjacency.values()
            else:
                pair_counts = lengths.square()
                total_pairs = int(pair_counts.sum())
                pair_batch = torch.repeat_interleave(
                    torch.arange(batch_size, device=device, dtype=torch.long),
                    pair_counts,
                    output_size=total_pairs,
                )
                pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)[:-1]))
                local_pair = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets.index_select(
                    0, pair_batch
                )
                pair_lengths = lengths.index_select(0, pair_batch)
                row_local = local_pair // pair_lengths
                col_local = local_pair % pair_lengths
                block_values = input.block_adjacency.to(device=device)[pair_batch, row_local, col_local]
            template_pair_features = cast(NestedTensor, template_pair_features).packed_with_static_tail(
                torch.cat(
                    (pair_values, block_values.to(device=device, dtype=pair_values.dtype)),
                    dim=-1,
                )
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

    def _igso3_schedule(self) -> dict[str, np.ndarray] | None:
        r"""Return the converted IGSO(3) lookup table when present."""
        if bool(self.igso3_schedule_present):
            schedule: dict[str, np.ndarray] = {}
            for name, _ in IGSO3_SCHEDULE_FIELDS:
                buffer = getattr(self, f"igso3_{name}").detach().cpu()
                schedule[name] = buffer.to(dtype=torch.promote_types(buffer.dtype, torch.float32)).numpy()
            return schedule
        return None


class RfAntibodyDenoiser(nn.Module):
    r"""RoseTTAFold trunk driving one RFdiffusion denoising step."""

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
        trunk_se3: RfAntibodySe3Config,
        refinement_se3: RfAntibodySe3Config,
        *,
        pairwise_geometry: RfAntibodyPairwiseGeometryConfig | None = None,
    ) -> None:
        super().__init__()
        state_size = refinement_se3.output_scalar_size

        self.freeze_track_motif = freeze_track_motif
        self.msa_embeddings = RfAntibodyMsaEmbeddings(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
            dropout=dropout,
        )
        self.extra_msa_embeddings = RfAntibodyExtraMsaEmbeddings(
            msa_size=full_msa_size,
            input_size=len(TOKENS) + 3,
            dropout=dropout,
        )
        self.recycling_embeddings = RfAntibodyRecyclingEmbeddings(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
        )
        self.template_embedder = RfAntibodyTemplateEmbedder(
            pair_size=pair_size,
            template_size=template_size,
            state_size=state_size,
            num_attention_heads=num_template_attention_heads,
            hidden_size=template_hidden_size,
            dropout=0.25,
            template_single_feature_size=template_single_feature_size,
            template_pair_feature_size=template_pair_feature_size,
        )
        self.trunk = RfAntibodyTrunk(
            num_extra_blocks=num_extra_blocks,
            num_main_blocks=num_main_blocks,
            num_refinement_blocks=num_refinement_blocks,
            msa_size=msa_size,
            full_msa_size=full_msa_size,
            pair_size=pair_size,
            hidden_size=hidden_size,
            num_msa_attention_heads=num_msa_attention_heads,
            num_pair_attention_heads=num_pair_attention_heads,
            trunk_se3=trunk_se3,
            refinement_se3=refinement_se3,
            dropout=dropout,
        )
        self.pairwise_geometry_head = RfAntibodyPairwiseGeometryHead(pair_size, config=pairwise_geometry)
        self.masked_token_head = RfAntibodyMaskedTokenHead(msa_size)
        self.predicted_lddt_head = RfAntibodyPredictedLddtHead(state_size)
        self.experimentally_resolved_head = RfAntibodyExperimentallyResolvedHead(msa_size, state_size)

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
    ) -> RfAntibodyDenoiserOutput:
        if any(
            value is None
            for value in (
                template_single_features,
                template_pair_features,
                template_coordinates,
                template_torsion_features,
            )
        ):
            fail("value_invalid", RequestRef("template_features", "None"))
        if coordinate_mask is None:
            coordinate_mask = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        dtype = self.msa_embeddings.msa_projection.weight.dtype
        coordinates = project_model_coordinates(
            coordinates, coordinate_mask, dtype=dtype, feature="RFantibody denoiser coordinates"
        )
        latent_msa = project_model_features(
            latent_msa, torch.ones_like(latent_msa, dtype=torch.bool), dtype=dtype, feature="RFantibody latent MSA"
        )
        full_msa = project_model_features(
            full_msa, torch.ones_like(full_msa, dtype=torch.bool), dtype=dtype, feature="RFantibody full MSA"
        )
        residue_type_features = project_model_features(
            residue_type_features,
            torch.ones_like(residue_type_features, dtype=torch.bool),
            dtype=dtype,
            feature="RFantibody residue features",
        )
        is_nested = isinstance(latent_msa, NestedTensor)
        if is_nested:
            complete_backbone = coordinate_mask.values()[..., :3].all()
        else:
            complete_backbone = coordinate_mask[..., :3].all()
        if torch.compiler.is_compiling():
            torch._assert_async(complete_backbone, "RFantibody denoiser requires a complete noisy backbone")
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
            previous_msa = torch.zeros_like(latent_msa[:, 0])
        if previous_pair is None:
            previous_pair = torch.zeros_like(pair)
        if previous_state is None:
            previous_state = torch.zeros_like(state)
        msa_recycle, pair_recycle, state_recycle = self.recycling_embeddings(
            previous_msa,
            cast(Tensor, previous_pair),
            coordinates,
            cast(Tensor, previous_state),
        )
        if is_nested:
            msa_values = latent_msa.values().clone()
            msa_values[:, 0, :] = msa_values[:, 0, :] + msa_recycle.values()
            latent_msa = cast(NestedTensor, latent_msa).packed_with_static_tail(msa_values)
            pair = cast(NestedTensor, pair).packed_with_static_tail(pair.values() + pair_recycle.values())
            state = cast(NestedTensor, state).packed_with_static_tail(state.values() + state_recycle.values())
        else:
            latent_msa[:, 0] = latent_msa[:, 0] + msa_recycle.reshape(batch_size, num_residues, -1)
            pair = pair + pair_recycle
            state = state + state_recycle

        # Time features are injected by the sampler's preprocess(); no timestep_embedder here.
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
                zero_mask = torch.zeros(
                    residue_index.values().shape,
                    dtype=torch.bool,
                    device=latent_msa.device,
                )
                fixed_structure_mask = cast(NestedTensor, residue_index).packed_with_static_tail(zero_mask)
            else:
                fixed_structure_mask = torch.zeros(
                    (batch_size, num_residues),
                    dtype=torch.bool,
                    device=latent_msa.device,
                )
        elif fixed_structure_mask.ndim == 1:
            fixed_structure_mask = fixed_structure_mask.unsqueeze(0).expand(batch_size, -1)
        frozen_mask = fixed_structure_mask if self.freeze_track_motif else torch.zeros_like(fixed_structure_mask)
        coordinates3: Tensor
        if is_nested:
            coordinates3 = cast(NestedTensor, coordinates).packed_with_static_tail(coordinates.values()[:, :3, :])
        else:
            coordinates3 = coordinates[:, :, :3]
        trunk_output = self.trunk(
            residue_type_features,
            latent_msa,
            full_msa,
            pair,
            coordinates3,
            state,
            residue_index,
            fixed_structure_mask=frozen_mask,
            cyclic_mask=cyclic_mask,
        )

        local: Tensor
        backbone_trajectory: Tensor
        final_coordinates: Tensor
        torsion_angles: Tensor
        if isinstance(trunk_output.rotation_trajectory, NestedTensor):
            coords_values = coordinates.values()
            local_values = coords_values[:, :3, :] - coords_values[:, 1:2, :]
            local = cast(NestedTensor, coordinates3).packed_with_static_tail(local_values)
            rotation_values = trunk_output.rotation_trajectory.values()
            translation_values = trunk_output.translation_trajectory.values()
            backbone_values = torch.einsum("ntij,naj->ntai", rotation_values, local_values)
            backbone_values = backbone_values + translation_values.unsqueeze(-2)
            backbone_trajectory = trunk_output.rotation_trajectory.packed_like(backbone_values)
            final_coordinates = local.packed_with_static_tail(backbone_values[:, -1])
            msa_row = trunk_output.msa[:, 0]
            torsion_angles = msa_row.packed_with_static_tail(trunk_output.torsion_trajectory.values()[:, -1])
        else:
            local = coordinates[:, :, :3] - coordinates[:, :, 1].unsqueeze(-2)
            backbone_trajectory = torch.einsum(
                "sblij,blaj->sblai",
                trunk_output.rotation_trajectory,
                local,
            )
            backbone_trajectory = backbone_trajectory + trunk_output.translation_trajectory.unsqueeze(-2)
            final_coordinates = backbone_trajectory[-1]
            torsion_angles = trunk_output.torsion_trajectory[-1]
            msa_row = trunk_output.msa[:, 0]

        geometry_logits = self.pairwise_geometry_head(trunk_output.pair)
        sequence_logits = self.masked_token_head(trunk_output.msa)
        if not isinstance(sequence_logits, NestedTensor):
            sequence_logits = sequence_logits.permute(0, 2, 1)
        plddt_logits = self.predicted_lddt_head(trunk_output.state)
        resolved_log_odds = self.experimentally_resolved_head(
            msa_row,
            trunk_output.state,
        )
        return RfAntibodyDenoiserOutput(
            single=trunk_output.msa[:, 0],
            pair=trunk_output.pair,
            backbone_coordinates=final_coordinates,
            state=trunk_output.state,
            torsion_angles=torsion_angles,
            sequence_logits=sequence_logits,
            plddt_fraction=_plddt_expectation(plddt_logits),
            geometry_logits=geometry_logits,
            plddt_logits=plddt_logits,
            resolved_log_odds=resolved_log_odds,
            backbone_trajectory=backbone_trajectory,
            torsion_trajectory=trunk_output.torsion_trajectory,
        )


class RfAntibodyTrunk(nn.Module):
    r"""The RoseTTAFold track: stacked iteration blocks plus a top-k structure refiner."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        num_extra_blocks: int = 4,
        num_main_blocks: int = 12,
        num_refinement_blocks: int = 4,
        msa_size: int = 256,
        full_msa_size: int = 64,
        pair_size: int = 128,
        hidden_size: int = 32,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        dropout: float = 0.15,
        *,
        trunk_se3: RfAntibodySe3Config,
        refinement_se3: RfAntibodySe3Config,
    ) -> None:
        super().__init__()

        self.num_refinement_blocks = num_refinement_blocks
        self.gradient_checkpointing = False
        self.state_input_projection = nn.Linear(refinement_se3.output_scalar_size, trunk_se3.output_scalar_size)

        self.extra_blocks = nn.ModuleList(
            [
                RfAntibodyTrunkBlock(
                    msa_block=partial(
                        RfAntibodyMsaUpdate,
                        column_attention=MsaColumnGlobalAttention,
                        column_projection=attrgetter("attention"),
                    ),
                    msa_size=full_msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    msa_attention_head_size=8,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    se3_config=trunk_se3,
                )
                for _ in range(num_extra_blocks)
            ]
        )

        self.main_blocks = nn.ModuleList(
            [
                RfAntibodyTrunkBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    se3_config=trunk_se3,
                )
                for _ in range(num_main_blocks)
            ]
        )

        self.state_output_projection = nn.Linear(trunk_se3.output_scalar_size, refinement_se3.output_scalar_size)
        if num_refinement_blocks > 0:
            self.refinement_update = RfAntibodyStructureUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                se3_config=refinement_se3,
            )

        _initialize_parameters(self)

    def forward(
        self,
        residue_type_features: Tensor,
        msa: Tensor,
        full_msa: Tensor,
        pair: Tensor,
        initial_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        cyclic_mask: Tensor | None = None,
        fixed_structure_mask: Tensor | None = None,
    ) -> RfAntibodyTrunkOutput:
        if fixed_structure_mask is None:
            if isinstance(residue_index, NestedTensor):
                fixed_structure_mask = residue_index.packed_with_static_tail(
                    torch.zeros(
                        residue_index.values().shape,
                        dtype=torch.bool,
                        device=residue_index.device,
                    )
                )
            else:
                fixed_structure_mask = torch.zeros_like(residue_index, dtype=torch.bool)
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
                    RfAntibodyTrunkBlockOutput,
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
                    RfAntibodyTrunkBlockOutput,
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
                    RfAntibodyStructureUpdateOutput,
                    self._gradient_checkpointing_func(
                        self.refinement_update.__call__,
                        msa,
                        pair,
                        rotations,
                        translations,
                        coordinates,
                        state,
                        residue_index,
                        num_neighbors=64,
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
                    num_neighbors=64,
                    fixed_structure_mask=fixed_structure_mask,
                    cyclic_mask=cyclic_mask,
                )
            rotations = structure_output.rotations
            translations = structure_output.translations
            state = structure_output.state
            rotation_steps.append(rotations)
            translation_steps.append(translations)
            torsion_steps.append(structure_output.torsion_angles)
        step_dim = 1 if isinstance(rotations, NestedTensor) else 0
        rotation_trajectory = torch.stack(rotation_steps, dim=step_dim)
        translation_trajectory = torch.stack(translation_steps, dim=step_dim)
        torsion_trajectory = torch.stack(torsion_steps, dim=step_dim)
        return RfAntibodyTrunkOutput(
            msa=msa,
            pair=pair,
            rotation_trajectory=rotation_trajectory,
            translation_trajectory=translation_trajectory,
            torsion_trajectory=torsion_trajectory,
            state=state,
        )


class RfAntibodyIterativeModule(nn.Module):
    r"""Antibody-conditioned RoseTTAFold trunk and structure update module."""

    def __init__(
        self,
        num_extra_blocks=4,
        num_main_blocks=8,
        num_refinement_blocks=4,
        msa_size=256,
        full_msa_size=64,
        pair_size=128,
        template_size=64,
        num_msa_attention_heads=8,
        num_pair_attention_heads=4,
        num_template_attention_heads=4,
        hidden_size=32,
        template_hidden_size=64,
        dropout=0.15,
        template_single_feature_size=len(TOKENS) + 2,
        template_pair_feature_size=44,
        se3_param_full: Mapping[str, int] | None = None,
        se3_param_topk: Mapping[str, int] | None = None,
        pair_attention_binder=False,
        vocab_size=len(TOKENS),
        output_vocab_size=len(TOKENS),
    ):
        super().__init__()
        if se3_param_full is None:
            se3_param_full = {"input_scalar_size": 32, "output_scalar_size": 16, "edge_size": 32}
        if se3_param_topk is None:
            se3_param_topk = {"input_scalar_size": 32, "output_scalar_size": 16, "edge_size": 32}
        self.pair_attention_binder = pair_attention_binder
        #
        # Input Embeddings
        state_size = se3_param_topk["output_scalar_size"]
        self.vocab_size = vocab_size
        self.msa_embeddings = RfAntibodyMsaEmbedding(
            msa_size=msa_size, pair_size=pair_size, state_size=state_size, dropout=dropout, vocab_size=vocab_size
        )
        self.extra_msa_embeddings = RfAntibodyExtraMsaEmbedding(
            msa_size=full_msa_size, input_size=vocab_size + 3, dropout=dropout, vocab_size=vocab_size
        )
        self.template_embedder = RfAntibodyTemplateEmbedding(
            pair_size=pair_size,
            template_size=template_size,
            state_size=state_size,
            num_attention_heads=num_template_attention_heads,
            head_size=template_hidden_size,
            dropout=0.25,
            template_single_feature_size=template_single_feature_size,
            template_pair_feature_size=template_pair_feature_size,
        )
        # Update inputs with outputs from previous round
        self.recycling_embeddings = RfAntibodyRecycling(msa_size=msa_size, pair_size=pair_size, state_size=state_size)
        #
        self.trunk = RfAntibodyIterativeTrunk(
            num_extra_blocks=num_extra_blocks,
            num_main_blocks=num_main_blocks,
            num_refinement_blocks=num_refinement_blocks,
            msa_size=msa_size,
            full_msa_size=full_msa_size,
            pair_size=pair_size,
            hidden_size=hidden_size,
            num_msa_attention_heads=num_msa_attention_heads,
            num_pair_attention_heads=num_pair_attention_heads,
            se3_param_full=se3_param_full,
            se3_param_topk=se3_param_topk,
            dropout=dropout,
        )
        self.pairwise_geometry_head = RfAntibodyDistanceHead(pair_size, dropout=dropout)
        self.masked_token_head = RfAntibodyMsaTokenHead(msa_size, dropout=dropout, num_classes=output_vocab_size)
        self.predicted_lddt_head = RfAntibodyLddtLogitsHead(state_size)

        self.experimentally_resolved_head = RfAntibodyResolvedStateHead(msa_size, state_size)
        self.predicted_aligned_error_head = RfAntibodyAlignedErrorHead(pair_size)
        self.binder_head: nn.Module
        if self.pair_attention_binder:
            self.binder_head = RfAntibodyPairAttentionBinderHead(pair_size=pair_size, state_size=state_size)
        else:
            self.binder_head = RfAntibodyPaeBinderHead()

    def forward(
        self,
        msa_latent=None,
        msa_full=None,
        seq=None,
        xyz_prev=None,
        idx=None,
        template_single_features=None,
        template_pair_features=None,
        template_coordinates=None,
        template_torsion_features=None,
        template_pair_mask=None,
        same_chain=None,
        msa_prev=None,
        pair_prev=None,
        state_prev=None,
        mask_recycle=None,
        return_raw=False,
        return_full=False,
        p2p_crop=-1,
        topk_crop=-1,
        nc_cycle=False,
        symmetry_ids=None,
        symmetry_subunit_map=None,
        symmetry_rotations=None,
        symmetry_metadata=None,
        chunk_sizes=None,
        low_vram=False,
    ):
        sequence_tokens = seq
        residue_index = idx
        previous_coordinates = xyz_prev
        if symmetry_ids is None:
            symmetry_ids = torch.tensor([[0]], device=previous_coordinates.device)  # C1
        oligo = symmetry_ids.shape[0]

        B, N, L = msa_latent.shape[:3]
        dtype = msa_latent.dtype

        # Get embeddings
        if chunk_sizes is None:
            msa_embedding_chunk_size = -1
        else:
            msa_embedding_chunk_size = chunk_sizes["msa_embedding"]
        msa_latent, pair, state = self.msa_embeddings(
            msa_latent, sequence_tokens, residue_index, token_chunk_size=msa_embedding_chunk_size, nc_cycle=nc_cycle
        )
        msa_latent, pair, state = (msa_latent.to(dtype), pair.to(dtype), state.to(dtype))

        msa_full = self.extra_msa_embeddings(msa_full, sequence_tokens, residue_index, oligo)
        msa_full = msa_full.to(dtype)

        # Do recycling
        if msa_prev is None:
            msa_prev = torch.zeros_like(msa_latent[:, 0])
            pair_prev = torch.zeros_like(pair)
            state_prev = torch.zeros_like(state)
        else:
            msa_prev = msa_prev.to(msa_latent.device)
            pair_prev = pair_prev.to(pair.device)

        if chunk_sizes is None:
            recycling_chunk_size = -1
        else:
            recycling_chunk_size = chunk_sizes["recycling"]
        msa_recycle, pair_recycle, state_recycle = self.recycling_embeddings(
            sequence_tokens,
            msa_prev,
            pair_prev,
            state_prev,
            previous_coordinates,
            recycling_chunk_size,
            mask_recycle,
        )
        msa_recycle, pair_recycle = msa_recycle.to(dtype), pair_recycle.to(dtype)

        msa_latent[:, 0] += msa_recycle
        pair += pair_recycle
        state += state_recycle

        # free unused
        msa_prev, pair_prev, state_prev = None, None, None
        msa_recycle, pair_recycle, state_recycle = None, None, None

        #
        # add template embedding
        pair, state = self.template_embedder(
            template_single_features,
            template_pair_features,
            template_torsion_features,
            template_coordinates,
            template_pair_mask,
            pair,
            state,
            chunk_sizes=chunk_sizes,
            p2p_crop=p2p_crop,
            symmetry_ids=symmetry_ids,
        )

        # free unused
        (
            template_single_features,
            template_pair_features,
            template_torsion_features,
            template_coordinates,
            template_pair_mask,
        ) = (None, None, None, None, None)

        # Predict coordinates from given inputs
        msa, pair, rotations, translations, torsion_angles, state, symmetry_subunit_map = self.trunk(
            sequence_tokens,
            msa_latent,
            msa_full,
            pair,
            previous_coordinates[:, :, :3],
            state,
            residue_index,
            chunk_sizes,
            symmetry_ids,
            symmetry_subunit_map,
            symmetry_rotations,
            symmetry_metadata,
            p2p_crop=p2p_crop,
            topk_crop=topk_crop,
            low_vram=low_vram,
            nc_cycle=nc_cycle,
        )

        # get last structure
        last_coordinates = einsum(
            "blij,blaj->blai",
            rotations[-1],
            previous_coordinates - previous_coordinates[:, :, 1].unsqueeze(-2),
        ) + translations[-1].unsqueeze(-2)

        if return_raw:
            return msa[:, 0], pair, state, last_coordinates, torsion_angles[-1], None

        # predict masked amino acids
        sequence_logits = self.masked_token_head(msa)

        # predict distogram & orientograms
        geometry_logits = self.pairwise_geometry_head(pair)

        # predict PAE
        pae_logits = self.predicted_aligned_error_head(pair)

        # predict bind/no-bind
        if self.pair_attention_binder:
            radial_features = uniform_radial_basis(_cdist(last_coordinates[:, :, 1, :], last_coordinates[:, :, 1, :]))
            binder_probability = self.binder_head(pair, radial_features, state, same_chain)
        else:
            binder_probability = self.binder_head(pae_logits, same_chain)

        # Predict LDDT
        predicted_lddt_logits = self.predicted_lddt_head(state)

        # predict experimentally resolved or not
        resolved_logits = self.experimentally_resolved_head(msa[:, 0], state)

        # get all intermediate bb structures
        coordinates = einsum(
            "rblij,blaj->rblai",
            rotations,
            previous_coordinates - previous_coordinates[:, :, 1].unsqueeze(-2),
        ) + translations.unsqueeze(-2)

        return (
            geometry_logits,
            sequence_logits,
            resolved_logits,
            pae_logits,
            binder_probability,
            coordinates,
            torsion_angles,
            symmetry_subunit_map,
            predicted_lddt_logits,
            msa[:, 0],
            pair,
            state,
        )


class RfAntibodyMsaEmbeddings(nn.Module):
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
        self.relative_position_embedding = RfAntibodyRelativePositionEmbedding(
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
            nested_residue_features = cast(NestedTensor, residue_type_features)
            device = msa.device
            lengths = nested_residue_features.element_sizes(device="cpu", dtype=torch.long)[:, 0]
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
            residue_values = nested_residue_features.values()
            msa_values = self.msa_projection(msa.values())
            query = _one_hot_lookup(residue_values, self.query_embedding)
            msa_output = msa.packed_with_static_tail(self.dropout(msa_values + query.unsqueeze(1)))
            left = _one_hot_lookup(residue_values, self.pair_left_embedding)
            right = _one_hot_lookup(residue_values, self.pair_right_embedding)
            base_pair_values = left.index_select(0, col_token) + right.index_select(0, row_token)
            base_pair = nested_residue_features.packed_with_square_lengths(base_pair_values, lengths.detach().cpu())
            pair_output = self.relative_position_embedding(base_pair, residue_index, cyclize)
            state_values = self.dropout(_one_hot_lookup(residue_values, self.state_embedding))
            state_output = nested_residue_features.packed_with_static_tail(state_values)
            return msa_output, pair_output, state_output
        return self._forward_dense(msa, residue_type_features, residue_index, cyclize)

    def _forward_dense(
        self,
        msa: Tensor,
        residue_type_features: Tensor,
        residue_index: Tensor,
        cyclize: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        msa_depth = msa.shape[1]
        msa = self.msa_projection(msa)
        query = _one_hot_lookup(residue_type_features, self.query_embedding).unsqueeze(1)
        msa = self.dropout(msa + query.expand(-1, msa_depth, -1, -1))

        left = _one_hot_lookup(residue_type_features, self.pair_left_embedding).unsqueeze(1)
        right = _one_hot_lookup(residue_type_features, self.pair_right_embedding).unsqueeze(2)
        pair = self.relative_position_embedding(left + right, residue_index, cyclize)

        state = self.dropout(_one_hot_lookup(residue_type_features, self.state_embedding))
        return msa, pair, state


class RfAntibodyExtraMsaEmbeddings(nn.Module):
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
            return msa.packed_with_static_tail(self.dropout(msa_values + query.unsqueeze(1)))
        return self._forward_dense(msa, residue_type_features)

    def _forward_dense(self, msa: Tensor, residue_type_features: Tensor) -> Tensor:
        msa_depth = msa.shape[1]
        msa = self.msa_projection(msa)
        query = _one_hot_lookup(residue_type_features, self.query_embedding).unsqueeze(1)
        return self.dropout(msa + query.expand(-1, msa_depth, -1, -1))


class RfAntibodyRecyclingEmbeddings(nn.Module):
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
        pair_distance = self.pair_projection(torch.cat((distance, left_state, right_state), dim=-1))

        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair) + pair_distance
        return msa, pair, state


class RfAntibodyRecycling(nn.Module):
    r"""Embed previous MSA, pair, state, and C-beta distance features for recycling."""

    def __init__(self, msa_size=256, pair_size=128, state_size=32, radial_size=64):
        super().__init__()
        self.pair_projection = nn.Linear(radial_size + state_size * 2, pair_size)
        self.pair_norm = LayerNorm(pair_size)
        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)

        self.pair_size = pair_size
        self.msa_size = msa_size
        self.radial_size = radial_size

        _initialize_parameters(self)

    def forward(self, sequence_tokens, msa, pair, state, coordinates, token_chunk_size, mask_recycle=None):
        B, L = msa.shape[:2]
        dtype = msa.dtype

        # fd reduce memory in inference
        effective_chunk_size = L
        if not self.training and token_chunk_size > 0:
            effective_chunk_size = token_chunk_size

        state = self.state_norm(state)

        if effective_chunk_size < L:
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L))
                msa_chunk = msa[:, rows]
                msa[:, rows] = self.msa_norm(msa_chunk).to(dtype)

                pair_rows = pair[:, rows]
                pair[:, rows] = self.pair_norm(pair_rows).to(dtype)
        else:
            msa = self.msa_norm(msa).to(dtype)
            pair = self.pair_norm(pair).to(dtype)

        # SYMM
        left = state.to(dtype).unsqueeze(2).expand(-1, -1, L, -1)
        right = state.to(dtype).unsqueeze(1).expand(-1, L, -1, -1)

        # recreate virtual C-beta coordinates from N, CA, and C
        beta_carbon = get_cb(coordinates[:, :, :3])

        cb_distance = torch.zeros((B, L, L, self.radial_size), device=msa.device, dtype=dtype)

        if effective_chunk_size < L:
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L))
                cb_distance[:, rows] = uniform_radial_basis(_cdist(beta_carbon[:, rows], beta_carbon)).to(dtype)
        else:
            cb_distance = uniform_radial_basis(_cdist(beta_carbon, beta_carbon)).to(dtype)

        if mask_recycle is not None:
            cb_distance = mask_recycle[..., None].to(dtype) * cb_distance

        cb_distance = torch.cat((cb_distance, left, right), dim=-1)

        if effective_chunk_size < L:
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L))
                pair[:, rows] += self.pair_projection(cb_distance[:, rows])
        else:
            pair += self.pair_projection(cb_distance)

        return msa, pair, state


class RfAntibodyTemplateEmbedder(nn.Module):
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
        self.template_pair_stack = RfAntibodyTemplatePairStack(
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


class RfAntibodyTemplateEmbedding(nn.Module):
    # Get template embedding
    # Features are
    #   template_pair_features:
    #   - 37 distogram bins + 6 orientations (43)
    #   - Mask (missing/unaligned) (1)
    #   template_single_features:
    #   - tiled canonical token classes
    #   - confidence and hotspot planes
    #
    r"""Embed template 1D/2D features and mix them into query pair and state tracks."""

    def __init__(
        self,
        template_single_feature_size=len(TOKENS) + 2,
        template_pair_feature_size=43 + 1,
        torsion_size=30,
        pair_size=128,
        state_size=32,
        num_blocks=2,
        template_size=64,
        num_attention_heads=4,
        head_size=16,
        dropout=0.25,
    ):
        super().__init__()
        # process 2D features
        self.pair_projection = nn.Linear(template_single_feature_size * 2 + template_pair_feature_size, template_size)
        self.template_pair_stack = RfAntibodyRf2TemplatePairStack(
            num_blocks=num_blocks,
            template_size=template_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
            dropout=dropout,
            template_single_feature_size=template_single_feature_size,
        )

        self.pair_attention = Attention(pair_size, template_size, num_attention_heads, head_size, pair_size)

        # process torsion angles
        self.torsion_projection = nn.Linear(template_single_feature_size + torsion_size, template_size)
        self.state_attention = Attention(state_size, template_size, num_attention_heads, head_size, state_size)

        # fd
        self.radial_size = 64
        self.template_size = template_size

        _initialize_parameters(self)

    def forward(
        self,
        template_single_features,
        template_pair_features,
        template_torsion_features,
        template_coordinates,
        template_pair_mask,
        pair,
        state,
        chunk_sizes,
        p2p_crop=-1,
        symmetry_ids=None,
    ):
        # Input
        #   - template_single_features: 1D template info (B, T, L, len(TOKENS) + 2)
        #   - template_pair_features: 2D template info (B, T, L, L, 44)
        #   - template_torsion_features: torsion angle info (B, T, L, 30)
        #   - template_coordinates: template CA coordinates (B, T, L, 3)
        #   - template_pair_mask: is valid residue pair? (B, T, L, L)
        #   - pair: query pair features (B, L, L, pair_size)
        #   - state: query state features (B, L, state_size)
        B, T, L, _ = template_single_features.shape

        if chunk_sizes is None or self.training:
            template_embedding_chunk_size = -1
            template_attention_chunk_size = -1
        else:
            template_embedding_chunk_size = chunk_sizes["template_embedding"]
            template_attention_chunk_size = chunk_sizes["template_attention"]

        template_pair = self._get_template_embedding(
            template_single_features, template_pair_features, template_embedding_chunk_size
        )
        radial_features = self._get_template_radial_basis(
            template_coordinates, template_pair_mask, template_embedding_chunk_size
        )

        # process each template pair feature
        template_pair = self.template_pair_stack(
            template_pair, radial_features, template_single_features, chunk_sizes, p2p_crop=p2p_crop
        ).to(
            pair.dtype
        )  # (B, T, L, L, template_size)

        # Prepare 1D template torsion angle features
        template_single_features = torch.cat(
            (template_single_features, template_torsion_features), dim=-1
        )  # (B, T, L, len(TOKENS) + 2 + 30)
        template_single_features = self.torsion_projection(template_single_features)

        # mixing query state features to template state features
        state = state.reshape(B * L, 1, -1)  # (B*L, 1, state_size)
        template_single_features = template_single_features.permute(0, 2, 1, 3).reshape(B * L, T, -1)
        state_update = self.state_attention(
            state, template_single_features, template_single_features, template_attention_chunk_size
        ).reshape(B, L, -1)
        state = state.reshape(B, L, -1)
        if self.training:
            state = state + state_update
        else:
            state += state_update

        # mixing query pair features to template information (Template pointwise attention)
        pair = pair.reshape(B * L * L, 1, -1)
        template_pair = template_pair.permute(0, 2, 3, 1, 4).reshape(B * L * L, T, -1)
        pair_update = self.pair_attention(pair, template_pair, template_pair, template_attention_chunk_size).reshape(
            B, L, L, -1
        )
        #
        pair = pair.reshape(B, L, L, -1)
        if self.training:
            pair = pair + pair_update
        else:
            pair += pair_update

        return pair, state

    def _get_template_embedding(self, template_single_features, template_pair_features, token_chunk_size):
        B, T, L, _ = template_single_features.shape

        # fd reduce memory in inference
        effective_chunk_size = L
        if not self.training and token_chunk_size > 0:
            effective_chunk_size = token_chunk_size

        # Prepare 2D template features
        left = template_single_features.unsqueeze(3).expand(-1, -1, -1, L, -1)
        right = template_single_features.unsqueeze(2).expand(-1, -1, L, -1, -1)
        #
        template_pair = torch.cat(
            (template_pair_features.to(template_single_features.device), left, right), -1
        )  # (B, T, L, L, template_pair_feature_size + 2 * template_single_feature_size)
        if effective_chunk_size > 0 and effective_chunk_size < L:
            projected_template_pair = torch.zeros(
                (B, T, L, L, self.template_size),
                device=template_single_features.device,
                dtype=template_pair_features.dtype,
            )
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L))
                projected_template_pair[:, :, rows] = self.pair_projection(template_pair[:, :, rows])
        else:
            projected_template_pair = self.pair_projection(template_pair)

        return projected_template_pair  # Template pair features (B, T, L, L, template_size)

    def _get_template_radial_basis(self, template_coordinates, template_pair_mask, token_chunk_size):
        B, T, L = template_coordinates.shape[:3]

        # fd reduce memory in inference
        effective_chunk_size = L
        if not self.training and token_chunk_size > 0:
            effective_chunk_size = token_chunk_size

        # process each template features
        template_coordinates = template_coordinates.reshape(B * T, L, 3)
        template_pair_mask = template_pair_mask.reshape(B * T, L, L)

        radial_features = torch.zeros(
            (B * T, L, L, self.radial_size),
            device=template_coordinates.device,
            dtype=template_coordinates.dtype,
        )
        for i in range((L - 1) // effective_chunk_size + 1):
            rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L))

            radial_features_i = uniform_radial_basis(_cdist(template_coordinates[:, rows], template_coordinates))
            radial_features_i *= template_pair_mask[:, rows].unsqueeze(-1)

            radial_features[:, rows] = radial_features_i.to(template_coordinates.dtype)

        return radial_features


class RfAntibodyTemplatePairStack(nn.Module):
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
            RfAntibodyPairUpdate(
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


class RfAntibodyRf2TemplatePairStack(nn.Module):
    r"""Process RF2 template pair features with structure-biased pair blocks."""

    def __init__(
        self,
        num_blocks=2,
        template_size=64,
        num_attention_heads=4,
        head_size=16,
        template_single_feature_size=len(TOKENS) + 2,
        state_size=32,
        dropout=0.25,
    ):
        super().__init__()
        self.num_blocks = num_blocks
        self.state_projection = nn.Linear(template_single_feature_size, state_size)
        pair_blocks = [
            RfAntibodyPairToPair(
                pair_size=template_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
                state_size=state_size,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        ]
        self.blocks = nn.ModuleList(pair_blocks)
        self.template_pair_norm = LayerNorm(template_size)
        self.gradient_checkpointing = False
        _initialize_parameters(self)

        self.output_size = template_size

    def forward(self, template_pair, radial_features, template_single_features, chunk_sizes, p2p_crop=-1):
        B, T, L = template_pair.shape[:3]

        template_pair = template_pair.reshape(B * T, L, L, -1)
        template_single_features = template_single_features.reshape(B * T, L, -1)
        state = self.state_projection(template_single_features)
        checkpoint = (
            self._gradient_checkpointing_func
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            else None
        )

        for block in self.blocks:
            block_call = partial(block.__call__, chunk_sizes=chunk_sizes, crop=p2p_crop)
            if checkpoint is not None:
                template_pair = checkpoint(block_call, template_pair, radial_features, state)
            else:
                template_pair = block_call(template_pair, radial_features, state)

        # fd reduce memory in inference
        effective_chunk_size = L
        if chunk_sizes is not None and not self.training:
            effective_chunk_size = chunk_sizes["template_pair"]

        if effective_chunk_size > 0 and effective_chunk_size < L:
            normalized_template_pair = torch.zeros(
                (B * T, L, L, self.output_size),
                device=template_pair.device,
                dtype=template_single_features.dtype,
            )
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L))
                normalized_template_pair[:, :, rows] = self.template_pair_norm(template_pair[:, :, rows]).to(
                    template_single_features.dtype
                )
        else:
            normalized_template_pair = self.template_pair_norm(template_pair)

        return normalized_template_pair.reshape(B, T, L, L, -1)


class RfAntibodyIterativeTrunk(nn.Module):
    r"""Run extra-MSA, seed-MSA, and final structure-refinement blocks."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        num_extra_blocks=4,
        num_main_blocks=12,
        num_refinement_blocks=4,
        msa_size=256,
        full_msa_size=64,
        pair_size=128,
        hidden_size=32,
        num_msa_attention_heads=8,
        num_pair_attention_heads=4,
        se3_param_full: Mapping[str, int] | None = None,
        se3_param_topk: Mapping[str, int] | None = None,
        dropout=0.15,
    ):
        super().__init__()
        if se3_param_full is None:
            se3_param_full = {"input_scalar_size": 32, "output_scalar_size": 16, "edge_size": 32}
        if se3_param_topk is None:
            se3_param_topk = {"input_scalar_size": 32, "output_scalar_size": 16, "edge_size": 32}
        self.num_extra_blocks = num_extra_blocks
        self.num_main_blocks = num_main_blocks
        self.num_refinement_blocks = num_refinement_blocks
        self.gradient_checkpointing = False

        self.state_input_projection = nn.Linear(
            se3_param_topk["output_scalar_size"], se3_param_full["output_scalar_size"]
        )
        # Update with extra sequences
        self.extra_blocks = nn.ModuleList(
            [
                RfAntibodyIterationBlock(
                    msa_size=full_msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    msa_attention_head_size=8,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    use_global_attention=True,
                    se3_param=se3_param_full,
                )
                for _ in range(num_extra_blocks)
            ]
        )

        # Update with seed sequences
        self.main_blocks = nn.ModuleList(
            [
                RfAntibodyIterationBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    use_global_attention=False,
                    se3_param=se3_param_full,
                )
                for _ in range(num_main_blocks)
            ]
        )

        self.state_output_projection = nn.Linear(
            se3_param_full["output_scalar_size"], se3_param_topk["output_scalar_size"]
        )
        # Final SE(3) refinement
        if num_refinement_blocks > 0:
            self.refinement_update = RfAntibodyStructureRefiner(
                msa_size=msa_size,
                pair_size=pair_size,
                state_size=se3_param_topk["output_scalar_size"],
                se3_param=se3_param_topk,
                dropout=dropout,
            )

        _initialize_parameters(self)

    def forward(
        self,
        sequence_tokens,
        msa,
        msa_full,
        pair,
        input_coordinates,
        state,
        residue_index,
        chunk_sizes,
        symmetry_ids,
        symmetry_subunit_map,
        symmetry_rotations,
        symmetry_metadata,
        p2p_crop=-1,
        topk_crop=-1,
        low_vram=False,
        nc_cycle=False,
    ):
        # input:
        #   sequence_tokens: query sequence (B, L)
        #   msa: seed MSA embeddings (B, N, L, msa_size)
        #   msa_full: extra MSA embeddings (B, N, L, full_msa_size)
        #   pair: initial residue pair embeddings (B, L, L, pair_size)
        #   input_coordinates: initial BB coordinates (B, L, N/CA/C, 3)
        #   state: initial features with query sequence, sidechain, and accuracy info (B, L, state_size)
        #   residue_index: residue index
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            checkpoint = self._gradient_checkpointing_func
        else:
            checkpoint = None
        B, _, L = msa.shape[:3]

        if symmetry_subunit_map is not None:
            asymmetric_unit_length = L // symmetry_subunit_map.shape[0]
            initial_symmetry_subunit_map = symmetry_subunit_map.clone()
        else:
            asymmetric_unit_length = L
            initial_symmetry_subunit_map = None

        input_rotations = (
            torch.eye(3, device=input_coordinates.device, dtype=input_coordinates.dtype)
            .reshape(1, 1, 3, 3)
            .expand(B, L, -1, -1)
        )
        input_translations = input_coordinates[:, :, 1].clone()
        input_coordinates = input_coordinates - input_translations.unsqueeze(-2)

        state = self.state_input_projection(state)

        rotation_steps = []
        translation_steps = []
        torsion_steps = []
        for block in self.extra_blocks:
            input_rotations = input_rotations.detach()  # detach rotation (for stability)
            input_translations = input_translations.detach()  # detach rotation (for stability)
            # Get current BB structure
            coordinates = einsum("bnij,bnaj->bnai", input_rotations, input_coordinates) + input_translations.unsqueeze(
                -2
            )

            block_call = partial(
                block.__call__,
                chunk_sizes=chunk_sizes,
                symmetry_ids=symmetry_ids,
                initial_symmetry_subunit_map=initial_symmetry_subunit_map,
                symmetry_subunit_map=symmetry_subunit_map,
                symmetry_rotations=symmetry_rotations,
                symmetry_metadata=symmetry_metadata,
                crop=p2p_crop,
                topk=topk_crop,
                low_vram=low_vram,
                nc_cycle=nc_cycle,
            )
            if checkpoint is not None:
                (
                    msa_full,
                    pair,
                    input_rotations,
                    input_translations,
                    state,
                    torsion_angles,
                    symmetry_subunit_map,
                ) = checkpoint(
                    block_call, msa_full, pair, input_rotations, input_translations, coordinates, state, residue_index
                )
            else:
                (
                    msa_full,
                    pair,
                    input_rotations,
                    input_translations,
                    state,
                    torsion_angles,
                    symmetry_subunit_map,
                ) = block_call(msa_full, pair, input_rotations, input_translations, coordinates, state, residue_index)

            rotation_steps.append(input_rotations)
            translation_steps.append(input_translations)
            torsion_steps.append(torsion_angles)

        for block in self.main_blocks:
            input_rotations = input_rotations.detach()
            input_translations = input_translations.detach()  # detach rotation (for stability)
            # Get current BB structure
            coordinates = einsum("bnij,bnaj->bnai", input_rotations, input_coordinates) + input_translations.unsqueeze(
                -2
            )

            block_call = partial(
                block.__call__,
                chunk_sizes=chunk_sizes,
                symmetry_ids=symmetry_ids,
                initial_symmetry_subunit_map=initial_symmetry_subunit_map,
                symmetry_subunit_map=symmetry_subunit_map,
                symmetry_rotations=symmetry_rotations,
                symmetry_metadata=symmetry_metadata,
                crop=p2p_crop,
                topk=topk_crop,
                low_vram=low_vram,
                nc_cycle=nc_cycle,
            )
            if checkpoint is not None:
                (
                    msa,
                    pair,
                    input_rotations,
                    input_translations,
                    state,
                    torsion_angles,
                    symmetry_subunit_map,
                ) = checkpoint(
                    block_call, msa, pair, input_rotations, input_translations, coordinates, state, residue_index
                )
            else:
                (
                    msa,
                    pair,
                    input_rotations,
                    input_translations,
                    state,
                    torsion_angles,
                    symmetry_subunit_map,
                ) = block_call(msa, pair, input_rotations, input_translations, coordinates, state, residue_index)

            rotation_steps.append(input_rotations)
            translation_steps.append(input_translations)
            torsion_steps.append(torsion_angles)

        state = self.state_output_projection(state)
        for _ in range(self.num_refinement_blocks):
            input_rotations = input_rotations.detach()
            input_translations = input_translations.detach()  # detach rotation (for stability)
            coordinates = einsum("bnij,bnaj->bnai", input_rotations, input_coordinates) + input_translations.unsqueeze(
                -2
            )
            refinement_call = partial(self.refinement_update.__call__, top_k=64, nc_cycle=nc_cycle)
            if checkpoint is not None:
                input_rotations, input_translations, state, torsion_angles = checkpoint(
                    refinement_call,
                    msa,
                    pair,
                    input_rotations,
                    input_translations,
                    coordinates,
                    state,
                    residue_index,
                    chunk_sizes,
                )
            else:
                input_rotations, input_translations, state, torsion_angles = refinement_call(
                    msa, pair, input_rotations, input_translations, coordinates, state, residue_index, chunk_sizes
                )

            if initial_symmetry_subunit_map is not None and initial_symmetry_subunit_map.shape[0] > 1:
                input_rotations, input_translations = update_symmetric_rotations(
                    input_rotations,
                    input_translations,
                    asymmetric_unit_length,
                    initial_symmetry_subunit_map,
                    symmetry_subunit_map,
                    symmetry_rotations,
                )

            rotation_steps.append(input_rotations)
            translation_steps.append(input_translations)
            torsion_steps.append(torsion_angles)

        rotation_steps = torch.stack(rotation_steps, dim=0)
        translation_steps = torch.stack(translation_steps, dim=0)
        torsion_steps = torch.stack(torsion_steps, dim=0)

        return msa, pair, rotation_steps, translation_steps, torsion_steps, state, symmetry_subunit_map


class RfAntibodyMsaUpdate(nn.Module):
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
        if isinstance(msa, NestedTensor):
            pair_bias = self.pair_projection(
                torch.cat((self.pair_norm(pair.values()), radial_features.values()), dim=-1)
            )
            pair_bias_nested = pair.packed_with_static_tail(pair_bias)  # type: ignore
            msa_values = msa.values().clone()
            query_update = self.state_projection(self.state_norm(state.values())).unsqueeze(1)
            msa_values[:, 0, :] = msa_values[:, 0, :] + query_update[:, 0, :]
            nested_msa = msa.packed_with_static_tail(msa_values)
            row_update = self.row_attention(nested_msa, pair_bias_nested)
            row_values = row_update.values()
            if row_values.ndim < msa_values.ndim:
                row_values = row_values.unsqueeze(-2)
            msa_values = nested_msa.values() + self.row_dropout(row_values)
            nested_msa = nested_msa.packed_with_static_tail(msa_values)
            column_update = self.column_attention(nested_msa)
            column_values = column_update.values()
            if column_values.ndim < msa_values.ndim:
                column_values = column_values.unsqueeze(-2)
            msa_values = nested_msa.values() + column_values
            nested_msa = nested_msa.packed_with_static_tail(msa_values)
            return nested_msa.packed_with_static_tail(nested_msa.values() + self.transition(nested_msa.values()))
        return self._forward_dense(msa, pair, radial_features, state)

    def _forward_dense(self, msa: Tensor, pair: Tensor, radial_features: Tensor, state: Tensor) -> Tensor:
        batch_size, _, num_residues = msa.shape[:3]
        pair_bias = torch.cat((self.pair_norm(pair), radial_features), dim=-1)
        pair_bias = self.pair_projection(pair_bias)

        query_update = self.state_projection(self.state_norm(state)).reshape(batch_size, 1, num_residues, -1)
        msa = _query_state_update(msa, query_update)

        msa = msa + self.row_dropout(self.row_attention(msa, pair_bias))
        msa = msa + self.column_attention(msa)
        return msa + self.transition(msa)


class RfAntibodyTrunkBlock(nn.Module):
    r"""One RoseTTAFold iteration block over the MSA, pair, and structure representations."""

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
        se3_config: RfAntibodySe3Config,
        msa_block: Callable[..., nn.Module] = RfAntibodyMsaUpdate,
    ) -> None:
        super().__init__()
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
        self.outer_product_mean = OuterProductMean(
            msa_size=msa_size,
            hidden_size=hidden_size // 2,
            pair_size=pair_size,
            projection_bias=True,
        )
        self.pair_block = RfAntibodyPairUpdate(
            pair_size=pair_size, num_attention_heads=num_pair_attention_heads, hidden_size=hidden_size, dropout=dropout
        )
        self.structure_update = RfAntibodyStructureUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            se3_config=se3_config,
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
    ) -> RfAntibodyTrunkBlockOutput:
        radial_features = _backbone_ca_radial_features(coordinates)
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
        return RfAntibodyTrunkBlockOutput(
            msa=msa,
            pair=pair,
            rotations=structure_output.rotations,
            translations=structure_output.translations,
            state=structure_output.state,
            torsion_angles=structure_output.torsion_angles,
        )


class RfAntibodyIterationBlock(nn.Module):
    r"""One joint MSA, pair, and structure update block."""

    def __init__(
        self,
        msa_size=256,
        pair_size=128,
        radial_size=64,
        num_msa_attention_heads=8,
        num_pair_attention_heads=4,
        use_global_attention=False,
        hidden_size=32,
        msa_attention_head_size=None,
        dropout=0.15,
        se3_param: Mapping[str, int] | None = None,
    ):
        super().__init__()
        if se3_param is None:
            se3_param = {"input_scalar_size": 32, "output_scalar_size": 16, "edge_size": 32}
        if msa_attention_head_size is None:
            msa_attention_head_size = hidden_size

        self.sequence_separation = RfAntibodySequenceSeparation(radial_size)
        self.msa_block = RfAntibodyMsaPairToMsa(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            state_size=se3_param["output_scalar_size"],
            use_global_attention=use_global_attention,
            head_size=msa_attention_head_size,
            dropout=dropout,
        )
        self.outer_product_mean = RfAntibodyMsaToPair(
            msa_size=msa_size, pair_size=pair_size, hidden_size=hidden_size // 2, dropout=dropout
        )
        self.pair_block = RfAntibodyPairToPair(
            pair_size=pair_size,
            num_attention_heads=num_pair_attention_heads,
            state_size=se3_param["output_scalar_size"],
            head_size=hidden_size,
            dropout=dropout,
        )
        self.structure_update = RfAntibodyStructureRefiner(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=se3_param["output_scalar_size"],
            se3_param=se3_param,
            dropout=dropout,
        )
        self.radial_size = radial_size

    def forward(
        self,
        msa,
        pair,
        input_rotations,
        input_translations,
        coordinates,
        state,
        residue_index,
        chunk_sizes,
        symmetry_ids,
        initial_symmetry_subunit_map,
        symmetry_subunit_map,
        symmetry_rotations,
        symmetry_metadata,
        topk=0,
        crop=-1,
        low_vram=False,
        nc_cycle=False,
    ):
        B, L = pair.shape[:2]

        effective_chunk_size = L
        if chunk_sizes is not None:
            effective_chunk_size = chunk_sizes["iteration"]

        radial_features = torch.zeros((B, L, L, self.radial_size), device=msa.device, dtype=msa.dtype)
        for i in range((L - 1) // effective_chunk_size + 1):
            rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L), device=msa.device)
            for j in range((L - 1) // effective_chunk_size + 1):
                cols = torch.arange(j * effective_chunk_size, min((j + 1) * effective_chunk_size, L), device=msa.device)
                chunk_row_count, chunk_column_count = rows.shape[0], cols.shape[0]
                radial_features_ij = (
                    uniform_radial_basis(_cdist(coordinates[:, rows, 1], coordinates[:, cols, 1])).reshape(
                        B, chunk_row_count, chunk_column_count, -1
                    )
                    + self.sequence_separation(residue_index[:, rows], residue_index[:, cols], B, L, nc_cycle)
                ).to(radial_features.dtype)
                radial_features[:, rows[:, None], cols[None, :]] = radial_features_ij

        msa = self.msa_block(msa, pair, radial_features, state, chunk_sizes)
        pair = self.outer_product_mean(msa, pair, chunk_sizes)

        if low_vram and not self.training:
            msa = msa.cpu()  # temporarily move msa to CPU to free more memory for p2p
        pair = self.pair_block(pair, radial_features, state, chunk_sizes, crop)
        radial_features = None  # free memory
        if low_vram and not self.training:
            msa = msa.to(pair.device)

        rotations, translations, state, torsion_angles = self.structure_update(
            msa,
            pair,
            input_rotations,
            input_translations,
            coordinates,
            state,
            residue_index,
            chunk_sizes,
            top_k=topk,
            nc_cycle=nc_cycle,
        )

        # update contacting subunits
        # symmetrize pair features
        if symmetry_subunit_map is not None and symmetry_subunit_map.shape[0] > 1:
            rotations, translations, pair, symmetry_subunit_map = update_symmetry_subunits(
                rotations,
                translations,
                pair,
                symmetry_ids,
                initial_symmetry_subunit_map,
                symmetry_subunit_map,
                symmetry_rotations,
                symmetry_metadata,
            )

        return msa, pair, rotations, translations, state, torsion_angles, symmetry_subunit_map


class RfAntibodyRelativePositionEmbedding(nn.Module):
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
                    same_cycle & (sequence_separation > half),
                    sequence_separation - cycle_length,
                    sequence_separation,
                )
                sequence_separation = torch.where(
                    same_cycle & (sequence_separation < -half),
                    sequence_separation + cycle_length,
                    sequence_separation,
                )
            relative_positions = torch.bucketize(sequence_separation, boundaries).long()
            return pair.packed_with_static_tail(self.dropout(pair.values() + self.embedding(relative_positions)))
        return self._forward_dense(pair, residue_index, cyclize)

    def _forward_dense(
        self,
        pair: Tensor,
        residue_index: Tensor,
        cyclize: Tensor | None = None,
    ) -> Tensor:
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

        relative_positions = torch.bucketize(sequence_separation, boundaries).long()
        return self.dropout(pair + self.embedding(relative_positions))


class RfAntibodyPairUpdate(nn.Module):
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
        structure_bias = self.radial_feed_forward(radial_features)
        pair = pair + self.row_dropout(self.row_attention(pair, structure_bias))
        pair = pair + self.column_dropout(self.column_attention(pair, structure_bias))
        return pair + self.transition(pair)


class RfAntibodyStructureUpdate(nn.Module):
    r"""Structure-update module: refine backbone frames with an SE(3)-equivariant transformer."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        *,
        se3_config: RfAntibodySe3Config,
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
        self.torsion_head = RfAntibodyTorsionHead(msa_size=msa_size, state_size=state_size)
        _initialize_parameters(self)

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
        cyclic_mask: Tensor | None = None,
        num_neighbors: int = 64,
    ) -> RfAntibodyStructureUpdateOutput:
        # SE(3)/frame geometry must run in fp32; disable autocast device-generically. A "cuda"-hardcoded
        # guard is a no-op on CPU/MPS/XPU, where an ambient autocast would silently downcast this math.
        with torch.autocast(device_type=msa.device.type, enabled=False):
            struct_dtype = self.node_projection.weight.dtype
            if isinstance(msa, NestedTensor):
                return self._forward_nested(
                    msa,
                    cast(NestedTensor, pair),
                    cast(NestedTensor, input_rotations),
                    cast(NestedTensor, input_translations),
                    cast(NestedTensor, coordinates),
                    cast(NestedTensor, state),
                    cast(NestedTensor, residue_index),
                    fixed_structure_mask,
                    cyclic_mask,
                    num_neighbors=num_neighbors,
                    struct_dtype=struct_dtype,
                )
            msa = msa.to(dtype=struct_dtype)
            pair = pair.to(dtype=struct_dtype)
            input_rotations = input_rotations.to(dtype=struct_dtype)
            input_translations = input_translations.to(dtype=struct_dtype)
            coordinates = coordinates.to(dtype=struct_dtype)
            state = state.to(dtype=struct_dtype)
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
            return RfAntibodyStructureUpdateOutput(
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
        struct_dtype: torch.dtype,
    ) -> RfAntibodyStructureUpdateOutput:
        msa_token = cast(NestedTensor, msa[:, 0])
        msa_values = msa_token.values().to(dtype=struct_dtype)
        pair_values = pair.values().to(dtype=struct_dtype)
        state_values = state.values().to(dtype=struct_dtype)
        coordinate_values = coordinates.values().to(dtype=struct_dtype)
        rotation_values = input_rotations.values().to(dtype=struct_dtype)
        translation_values = input_translations.values().to(dtype=struct_dtype)
        if fixed_structure_mask is None:
            fixed_values = torch.zeros(residue_index.values().shape, dtype=torch.bool, device=msa.device)
        elif isinstance(fixed_structure_mask, NestedTensor):
            fixed_values = fixed_structure_mask.values().to(device=msa.device, dtype=torch.bool)
        else:
            fixed_values = torch.as_tensor(fixed_structure_mask, device=msa.device, dtype=torch.bool).reshape(-1)

        node = torch.cat((self.msa_norm(msa_values), self.state_norm(state_values)), dim=-1)
        node = self.node_norm(self.node_projection(node))
        pair_values = self.pair_edge_norm(self.pair_projection(self.pair_norm(pair_values)))
        neighbor_values = (
            _sequence_separation(residue_index, cyclic_mask).values().to(dtype=struct_dtype, device=msa.device)
        )
        radial_values = _backbone_ca_radial_features(coordinates).values().to(dtype=struct_dtype, device=msa.device)
        pair_values = torch.cat((pair_values, radial_values, neighbor_values), dim=-1)
        pair_values = self.geometry_norm(self.geometry_projection(pair_values))
        pair_nested = msa_token.packed_with_square_lengths(
            pair_values,
            msa_token.element_sizes(device="cpu", dtype=torch.long)[:, 0],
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
        torsion_angles = self.torsion_head(msa_token, state_output)
        return RfAntibodyStructureUpdateOutput(
            rotations=rotations,
            translations=translations,
            state=state_output,
            torsion_angles=torsion_angles,
        )


class RfAntibodyStructureRefiner(nn.Module):
    r"""Update backbone rigid frames through an SE(3) graph transformer."""

    def __init__(
        self,
        msa_size=256,
        pair_size=128,
        state_size=16,
        radial_size=64,
        se3_param: Mapping[str, int] | None = None,
        dropout=0.1,
    ):
        super().__init__()
        if se3_param is None:
            se3_param = {"input_scalar_size": 32, "output_scalar_size": 16, "edge_size": 32}

        # initial node & pair feature process
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.state_norm = LayerNorm(state_size)

        self.input_scalar_size = se3_param["input_scalar_size"]
        self.edge_size = se3_param["edge_size"]

        self.msa_node_projection = nn.Linear(msa_size, se3_param["input_scalar_size"])
        self.state_node_projection = nn.Linear(state_size, se3_param["input_scalar_size"])
        self.node_transition = AxialTransition(se3_param["input_scalar_size"], 2, dropout=dropout)
        self.node_norm = LayerNorm(se3_param["input_scalar_size"])

        self.pair_edge_projection = nn.Linear(pair_size, se3_param["edge_size"])
        self.geometry_edge_projection = nn.Linear(radial_size + 1, se3_param["edge_size"])
        self.edge_transition = AxialTransition(se3_param["edge_size"], 2, dropout=dropout)
        self.edge_norm = LayerNorm(se3_param["edge_size"])

        self.se3_transformer = Se3Transformer(**cast(Any, se3_param))
        self.torsion_head = RfAntibodySidechainPrediction(
            msa_size=msa_size, state_size=se3_param["output_scalar_size"], dropout=dropout
        )

        _initialize_parameters(self)

    def forward(
        self,
        msa,
        pair,
        input_rotations,
        input_translations,
        coordinates,
        state,
        residue_index,
        chunk_sizes,
        top_k=64,
        eps=1e-5,
        nc_cycle=False,
    ):
        B, N, L = msa.shape[:3]

        # node features
        if chunk_sizes is None:
            effective_chunk_size = L
            structure_transition_chunk_size = -1
        else:
            effective_chunk_size = chunk_sizes["structure_block"]
            structure_transition_chunk_size = chunk_sizes["structure_transition"]

        if effective_chunk_size > 0 and effective_chunk_size < L:
            node = torch.zeros((B, L, self.input_scalar_size), device=msa.device, dtype=msa.dtype)
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L), device=msa.device)
                sequence_chunk = self.msa_norm(msa[:, 0, rows])
                state[:, rows] = self.state_norm(state[:, rows]).to(state.dtype)  # update inplace
                node_chunk = self.msa_node_projection(sequence_chunk) + self.state_node_projection(state[:, rows])
                node_chunk += self.node_transition(node_chunk, structure_transition_chunk_size)
                node[:, rows] = self.node_norm(node_chunk)
        else:
            query_msa = self.msa_norm(msa[:, 0])
            state = self.state_norm(state)
            node = self.msa_node_projection(query_msa) + self.state_node_projection(state)
            node = node + self.node_transition(node)
            node = self.node_norm(node)

        node = node.reshape(B * L, -1, 1)

        # pair features
        sequence_separation_features = sequence_separation(residue_index, nc_cycle)

        if effective_chunk_size > 0 and effective_chunk_size < L:
            edge = torch.zeros((B, L, L, self.edge_size), device=msa.device, dtype=msa.dtype)
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L), device=msa.device)
                for j in range((L - 1) // effective_chunk_size + 1):
                    cols = torch.arange(
                        j * effective_chunk_size, min((j + 1) * effective_chunk_size, L), device=msa.device
                    )

                    chunk_row_count, chunk_column_count = rows.shape[0], cols.shape[0]
                    pair_chunk = self.pair_norm(pair[:, rows[:, None], cols[None, :]])
                    radial_features_ij = uniform_radial_basis(
                        _cdist(coordinates[:, rows, 1], coordinates[:, cols, 1])
                    ).reshape(B, chunk_row_count, chunk_column_count, -1)
                    radial_features_ij = torch.cat(
                        (radial_features_ij, sequence_separation_features[:, rows[:, None], cols[None, :]]), dim=-1
                    )
                    edge_chunk = self.pair_edge_projection(pair_chunk) + self.geometry_edge_projection(
                        radial_features_ij
                    )
                    edge_chunk += self.edge_transition(edge_chunk, structure_transition_chunk_size)
                    edge[:, rows[:, None], cols[None, :]] = self.edge_norm(edge_chunk).to(msa.dtype)
        else:
            pair = self.pair_norm(pair)
            radial_features = uniform_radial_basis(_cdist(coordinates[:, :, 1], coordinates[:, :, 1])).reshape(
                B, L, L, -1
            )
            radial_features = torch.cat((radial_features, sequence_separation_features), dim=-1)
            edge = self.pair_edge_projection(pair) + self.geometry_edge_projection(radial_features)
            edge = edge + self.edge_transition(edge)
            edge = self.edge_norm(edge)

        # define graph
        graph, edge_features = make_protein_topk_graph(
            coordinates[:, :, 1, :].detach(), edge, residue_index, top_k=top_k
        )
        edge = None

        # extra L1 features (CA-N and CA-C vectors)
        vector_features = torch.stack((coordinates[:, :, 0, :], coordinates[:, :, 2, :]), dim=-2)
        vector_features = vector_features - coordinates[:, :, 1, :].unsqueeze(2)
        vector_features = vector_features.reshape(B * L, -1, 3)

        # apply SE(3) Transformer & update coordinates
        shift = self.se3_transformer(graph, node, vector_features, edge_features)
        state = state + shift["0"].reshape(B, L, -1)  # (B, L, C)

        offset = shift["1"].reshape(B, L, 2, 3)
        translations = offset[:, :, 0, :] * 10.0  # translation
        quaternions = offset[:, :, 1, :]  # rotation

        quaternions = torch.cat(
            (torch.ones((B, L, 1), device=quaternions.device, dtype=quaternions.dtype), quaternions), dim=-1
        )
        quaternions = normalize_quaternions(quaternions)
        rotations = quaternions_to_rotations(quaternions)

        query_sequence = msa[:, 0]
        torsion_angles = self.torsion_head(query_sequence, state)

        rotations = einsum("bnij,bnjk->bnik", rotations, input_rotations)
        translations = translations + input_translations

        return rotations, translations, state, torsion_angles


class RfAntibodyCoordinateConverter(nn.Module):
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
        source = canonical_protein_chemistry_rows() if canonical_to_source is None else canonical_to_source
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
        r"""Compute torsional frames and all-atom coordinates for each token."""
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
        self, sequence_tokens: Tensor, input_mask: Tensor | None = None, *, source_ids: bool = False
    ) -> Tensor:
        r"""Return the defined-torsion mask for each token."""
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        return self._source_torsion_mask(chemistry_rows, self.torsion_indices[chemistry_rows], input_mask)

    def get_torsions(
        self,
        coordinates: Tensor,
        sequence_tokens: Tensor,
        input_mask: Tensor | None = None,
        *,
        source_ids: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Compute torsion angles, alternate angles, masks, and planar flags."""
        batch_size, num_tokens = coordinates.shape[:2]
        chemistry_rows = resolve_source_sequence(sequence_tokens, self.canonical_to_source, source_ids=source_ids)
        torsion_indices = self.torsion_indices[chemistry_rows]
        torsion_mask = self._source_torsion_mask(chemistry_rows, torsion_indices, input_mask)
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
    def _source_torsion_mask(chemistry_rows: Tensor, torsion_indices: Tensor, input_mask: Tensor | None) -> Tensor:
        r"""Return the defined-torsion mask for the source residue rows."""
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
        if input_mask is not None:
            indices = torsion_indices.flatten(-2)
            torsion_mask[..., 3:7] &= input_mask.gather(2, indices).unflatten(2, (4, 4)).all(dim=-1)
            if input_mask.shape[-1] > 4:
                torsion_mask[..., 7:9] &= input_mask[..., 4:5]
            if input_mask.shape[-1] > 5:
                torsion_mask[:, :, 9] &= input_mask[:, :, 5]
        return torsion_mask


class RfAntibodyAtom14Reconstruction(nn.Module):
    r"""
    Reconstruct RFdiffusion atom14 coordinates from backbone frames and raw predicted ``(cos, sin)`` torsion pairs.

    Nonzero pairs and chemistry axes normalize exactly; zero pairs and absent
    axes contribute identity rotations. Backbone frame vectors are nondegenerate.
    """

    base_frame_transforms: Tensor
    base_frame_coordinates: Tensor
    frame_indices: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.backend = "auto"
        frame_indices, base_frame_transforms, base_frame_coordinates = _RF_ATOM14_KINEMATICS
        self.register_buffer("base_frame_transforms", base_frame_transforms, persistent=False)
        self.register_buffer("base_frame_coordinates", base_frame_coordinates, persistent=False)
        self.register_buffer("frame_indices", frame_indices, persistent=False)

    def forward(
        self,
        sequence: Tensor,
        coordinates: Tensor,
        alphas: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        sequence = sequence.long()
        batch_size, num_residues = coordinates.shape[:2]
        if alphas is None:
            alphas = torch.zeros((batch_size, num_residues, 10, 2), dtype=coordinates.dtype, device=coordinates.device)
            alphas[..., 0] = 1.0
        alphas = alphas.to(device=coordinates.device, dtype=coordinates.dtype)

        translations = coordinates[..., 1, :]
        rotations = rotation_from_two_vectors(
            coordinates[..., 2, :] - translations,
            coordinates[..., 0, :] - translations,
            eps=0,
            backend=self.backend,
        )
        frame_0 = torch.eye(4, dtype=coordinates.dtype, device=coordinates.device).repeat(
            batch_size, num_residues, 1, 1
        )
        frame_0[:, :, :3, :3] = rotations
        frame_0[:, :, :3, 3] = translations

        x_axis = coordinates.new_tensor((1.0, 0.0, 0.0))
        z_axis = coordinates.new_tensor((0.0, 0.0, 1.0))
        reference_transforms = self.base_frame_transforms.to(device=coordinates.device, dtype=coordinates.dtype)[
            sequence
        ]
        frame_1 = torch.einsum(
            "blij,bljk,blkm->blim",
            frame_0,
            reference_transforms[:, :, 0],
            _rotation_about_axis(alphas[:, :, 0], x_axis),
        )
        frame_2 = torch.einsum(
            "blij,bljk,blkm->blim",
            frame_0,
            reference_transforms[:, :, 1],
            _rotation_about_axis(alphas[:, :, 1], x_axis),
        )
        frame_3 = torch.einsum(
            "blij,bljk,blkm->blim",
            frame_0,
            reference_transforms[:, :, 2],
            _rotation_about_axis(alphas[:, :, 2], x_axis),
        )

        base_coordinates = self.base_frame_coordinates.to(device=coordinates.device, dtype=coordinates.dtype)[sequence]
        nc_midpoint = 0.5 * (base_coordinates[:, :, 2, :3] + base_coordinates[:, :, 0, :3])
        ca_ref = base_coordinates[:, :, 1, :3]
        cb_ref = torch.where(
            (sequence != RFANTIBODY_RESIDUE_TYPE_INDEX["GLY"])[..., None], base_coordinates[:, :, 4, :3], ca_ref
        )
        cb_axis_1 = torch.cross(cb_ref - ca_ref, nc_midpoint - ca_ref, dim=-1)

        nc_projection = base_coordinates[:, :, 2, :3] - base_coordinates[:, :, 0, :3]
        nc_projection = nc_projection - (
            torch.sum(nc_projection * nc_midpoint, dim=-1, keepdim=True)
            / torch.sum(nc_midpoint * nc_midpoint, dim=-1, keepdim=True)
            * nc_midpoint
        )
        cb_axis_2 = torch.cross(cb_ref - ca_ref, nc_projection, dim=-1)
        cb_rot_1 = _rotation_about_axis(alphas[:, :, 7], cb_axis_1)
        cb_rot_2 = _rotation_about_axis(alphas[:, :, 8], cb_axis_2)
        frame_8 = torch.einsum("blij,bljk,blkm->blim", frame_0, cb_rot_1, cb_rot_2)

        frame_4 = torch.einsum(
            "blij,bljk,blkm,blmn->blin",
            frame_8,
            reference_transforms[:, :, 3],
            _rotation_about_axis(alphas[:, :, 3], x_axis),
            _rotation_about_axis(alphas[:, :, 9], z_axis),
        )
        frame_5 = torch.einsum(
            "blij,bljk,blkm->blim",
            frame_4,
            reference_transforms[:, :, 4],
            _rotation_about_axis(alphas[:, :, 4], x_axis),
        )
        frame_6 = torch.einsum(
            "blij,bljk,blkm->blim",
            frame_5,
            reference_transforms[:, :, 5],
            _rotation_about_axis(alphas[:, :, 5], x_axis),
        )
        frame_7 = torch.einsum(
            "blij,bljk,blkm->blim",
            frame_6,
            reference_transforms[:, :, 6],
            _rotation_about_axis(alphas[:, :, 6], x_axis),
        )
        frames = torch.stack((frame_0, frame_1, frame_2, frame_3, frame_4, frame_5, frame_6, frame_7, frame_8), dim=2)

        gather_indices = self.frame_indices.to(device=coordinates.device)[sequence][..., None, None].repeat(
            1, 1, 1, 4, 4
        )
        atom_frames = frames.gather(2, gather_indices)
        output_coordinates = torch.einsum("bltij,bltj->blti", atom_frames, base_coordinates)
        return frames, output_coordinates[..., :14, :3]


class RfAntibodyTorsionBlock(nn.Module):
    r"""One residual ReLU feed-forward unit in the torsion head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = F.relu(hidden)
        return hidden + self.feed_forward(hidden)


class RfAntibodyTorsionHead(nn.Module):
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
        self.blocks = nn.ModuleList(RfAntibodyTorsionBlock(hidden_size) for _ in range(2))
        self.output_projection = nn.Linear(hidden_size, 20)

    def forward(self, sequence: Tensor, state: Tensor) -> Tensor:
        if isinstance(sequence, NestedTensor):
            hidden = self.msa_projection(self.msa_norm(sequence.values())) + self.state_projection(
                self.state_norm(state.values())
            )
            for block in self.blocks:
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    hidden = cast(Tensor, self._gradient_checkpointing_func(block.__call__, hidden))
                else:
                    hidden = block(hidden)
            output = self.output_projection(F.relu_(hidden)).unflatten(-1, (10, 2))
            return state.packed_with_static_tail(output)  # type: ignore
        hidden = self.msa_projection(self.msa_norm(sequence)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = cast(Tensor, self._gradient_checkpointing_func(block.__call__, hidden))
            else:
                hidden = block(hidden)
        return self.output_projection(F.relu_(hidden)).unflatten(-1, (10, 2))


class RfAntibodySidechainPrediction(nn.Module):
    r"""Predict backbone and sidechain torsion angles from MSA and state features."""

    def __init__(self, msa_size=256, state_size=32, hidden_size=128, dropout=0.15):
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)
        self.msa_projection = nn.Linear(msa_size, hidden_size)
        self.state_projection = nn.Linear(state_size, hidden_size)

        # ResNet layers
        self.first_projection = nn.Linear(hidden_size, hidden_size)
        self.first_output_projection = nn.Linear(hidden_size, hidden_size)
        self.second_projection = nn.Linear(hidden_size, hidden_size)
        self.second_output_projection = nn.Linear(hidden_size, hidden_size)

        # Final outputs
        self.output_projection = nn.Linear(hidden_size, 20)

        _initialize_parameters(self)

    def forward(self, sequence_features, state):
        """
        Predict side-chain torsion angles along with backbone torsions
        Inputs:
            - sequence_features: hidden embeddings corresponding to query sequence (B, L, msa_size)
            - state: scalar feature output from the previous SE(3) layer (B, L, state_size)
        Outputs:
            - torsion_features: predicted torsion angles (phi, psi, omega, chi1~4 with cos/sin,
              C-beta bend, C-beta twist, CG) with shape ``(B, L, 10, 2)``
        """
        B, L = sequence_features.shape[:2]
        sequence_features = self.msa_norm(sequence_features)
        state = self.state_norm(state)
        torsion_features = self.msa_projection(sequence_features) + self.state_projection(state)

        torsion_features = torsion_features + self.first_output_projection(
            F.relu(self.first_projection(F.relu(torsion_features)))
        )
        torsion_features = torsion_features + self.second_output_projection(
            F.relu(self.second_projection(F.relu(torsion_features)))
        )

        torsion_features = self.output_projection(F.relu(torsion_features))
        return torsion_features.view(B, L, 10, 2)


class RfAntibodyDistanceHead(nn.Module):
    r"""Predict distogram, omega, theta, and phi logits from pair features."""

    def __init__(self, input_size, dropout=0.1):
        super().__init__()
        #
        self.symmetric_projection = nn.Linear(input_size, 37 * 2)
        self.asymmetric_projection = nn.Linear(input_size, 37 + 19)

        _initialize_parameters(self)

    def forward(self, x):
        # input: pair info (B, L, L, C)

        # predict theta, phi (non-symmetric)
        asymmetric_logits = self.asymmetric_projection(x)
        theta_logits = asymmetric_logits[:, :, :, :37].permute(0, 3, 1, 2)
        phi_logits = asymmetric_logits[:, :, :, 37:].permute(0, 3, 1, 2)

        # predict dist, omega
        symmetric_logits = self.symmetric_projection(x)
        symmetric_logits = symmetric_logits + symmetric_logits.permute(0, 2, 1, 3)
        distance_logits = symmetric_logits[:, :, :, :37].permute(0, 3, 1, 2)
        omega_logits = symmetric_logits[:, :, :, 37:].permute(0, 3, 1, 2)

        return distance_logits, omega_logits, theta_logits, phi_logits


class RfAntibodyPairwiseGeometryHead(nn.Module):
    r"""Predict RFdiffusion distance and orientation logits from the pair representation."""

    def __init__(self, input_size: int, *, config: RfAntibodyPairwiseGeometryConfig | None = None) -> None:
        super().__init__()
        config = RfAntibodyPairwiseGeometryConfig() if config is None else config
        self.asymmetric_bins = (config.num_theta_bins, config.num_phi_bins)
        self.symmetric_bins = (config.num_distance_bins, config.num_omega_bins)
        self.asymmetric_projection = nn.Linear(input_size, sum(self.asymmetric_bins))
        self.symmetric_projection = nn.Linear(input_size, sum(self.symmetric_bins))

    def forward(
        self,
        pair: Tensor,
    ) -> _RfAntibodyGeometryLogits:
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
            return _RfAntibodyGeometryLogits(
                distance_logits=pair.packed_with_static_tail(distance_logits),
                omega_logits=pair.packed_with_static_tail(omega_logits),
                theta_logits=pair.packed_with_static_tail(theta_logits),
                phi_logits=pair.packed_with_static_tail(phi_logits),
            )
        return self._forward_dense(pair)

    def _forward_dense(self, pair: Tensor) -> _RfAntibodyGeometryLogits:
        theta_logits, phi_logits = self.asymmetric_projection(pair).split(self.asymmetric_bins, dim=-1)

        symmetric_logits = self.symmetric_projection(pair)
        symmetric_logits = symmetric_logits + symmetric_logits.transpose(1, 2)
        distance_logits, omega_logits = symmetric_logits.split(self.symmetric_bins, dim=-1)
        return _RfAntibodyGeometryLogits(
            distance_logits=_channel_first(distance_logits),
            omega_logits=_channel_first(omega_logits),
            theta_logits=_channel_first(theta_logits),
            phi_logits=_channel_first(phi_logits),
        )


class RfAntibodyMaskedTokenHead(nn.Module):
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
            token_msa = cast(NestedTensor, msa[:, 0])
            logits = self.projection(token_msa.values()).masked_fill(~self.trained_classes.to(msa.device), -torch.inf)
            return token_msa.packed_with_static_tail(logits)
        batch_size, msa_depth, num_residues = msa.shape[:3]
        logits = self.projection(msa).masked_fill(~self.trained_classes.to(msa.device), -torch.inf).movedim(-1, 1)
        return logits.reshape(batch_size, len(TOKENS), msa_depth * num_residues)


class RfAntibodyPredictedLddtHead(nn.Module):
    r"""Predict binned per-residue pLDDT logits from the node state."""

    def __init__(self, input_size: int, num_plddt_bins: int = 50) -> None:
        super().__init__()
        self.projection = nn.Linear(input_size, num_plddt_bins)

    def forward(self, state: Tensor) -> Tensor:
        if isinstance(state, NestedTensor):
            return state.packed_with_static_tail(self.projection(state.values()))
        return self.projection(state).movedim(-1, 1)


class RfAntibodyLddtLogitsHead(nn.Module):
    r"""Predict per-token lDDT bins from the single state."""

    def __init__(self, input_size, hidden_size=128, num_plddt_bins=50):
        super().__init__()
        self.input_norm = LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.hidden_projection = nn.Linear(hidden_size, hidden_size)
        self.projection = nn.Linear(hidden_size, num_plddt_bins)

        _initialize_parameters(self)

    def forward(self, x):
        x = F.relu_(self.hidden_projection(F.relu_(self.input_projection(self.input_norm(x)))))
        logits = self.projection(x)  # (B, L, 50)

        return logits.permute(0, 2, 1)


class RfAntibodyResolvedStateHead(nn.Module):
    r"""Predict whether each residue is experimentally resolved."""

    def __init__(self, msa_size, state_size, dropout=0.1):
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)
        self.projection = nn.Linear(msa_size + state_size, 1)

        _initialize_parameters(self)

    def forward(self, msa_features, state):
        B, L = msa_features.shape[:2]

        msa_features = self.msa_norm(msa_features)
        state = self.state_norm(state)
        features = torch.cat((msa_features, state), dim=-1)
        logits = self.projection(features)
        return logits.reshape(B, L)


class RfAntibodyExperimentallyResolvedHead(nn.Module):
    r"""Predict the per-residue "experimentally resolved" logit from the MSA row and node state."""

    def __init__(self, msa_size: int, state_size: int) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)
        self.projection = nn.Linear(msa_size + state_size, 1)

    def forward(self, sequence: Tensor, state: Tensor) -> Tensor:
        if isinstance(sequence, NestedTensor):
            normalized_sequence = self.msa_norm(sequence.values())
            normalized_state = self.state_norm(state.values())
            logits = self.projection(torch.cat((normalized_sequence, normalized_state), dim=-1)).squeeze(-1)
            return sequence.packed_with_static_tail(logits)
        normalized_sequence = self.msa_norm(sequence)
        normalized_state = self.state_norm(state)
        logits = self.projection(torch.cat((normalized_sequence, normalized_state), dim=-1))
        return logits.squeeze(-1)


class RfAntibodyPaeBinderHead(nn.Module):
    r"""Predict binder probability from inter-chain PAE logits."""

    def __init__(self, *, num_bins: int = 64) -> None:
        super().__init__()
        self.output_projection = nn.Linear(num_bins, 1)

    def forward(self, pae_logits: Tensor, same_chain: Tensor) -> Tensor:
        batch_size = pae_logits.shape[0]
        logits = pae_logits.permute(0, 2, 3, 1)
        mask = torch.as_tensor(same_chain, device=pae_logits.device)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        mask = (~mask.bool())[..., None] & torch.ones_like(logits, dtype=torch.bool)
        counts = mask.any(dim=-1).sum(dim=(1, 2))
        sums = (logits * mask).sum(dim=(1, 2))
        pooled = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], torch.zeros_like(sums))
        return torch.sigmoid(self.output_projection(pooled))


class RfAntibodyPairAttentionBinderHead(nn.Module):
    r"""Predict binder probability by attending over inter-chain pair logits."""

    def __init__(self, pair_size: int = 128, state_size: int = 32, rbf_size: int = 64) -> None:
        super().__init__()
        self.radial_attention_projection = nn.Linear(rbf_size, 1)
        self.pair_projection = nn.Linear(pair_size + 2 * state_size, 1)

    def forward(
        self,
        pair: Tensor,
        radial_features: Tensor,
        state: Tensor,
        same_chain: Tensor,
    ) -> Tensor:
        batch_size, num_tokens = pair.shape[:2]
        attention = self.radial_attention_projection(radial_features)
        left = state.unsqueeze(2).expand(-1, -1, num_tokens, -1)
        right = state.unsqueeze(1).expand(-1, num_tokens, -1, -1)
        logits = self.pair_projection(torch.cat((pair, left, right), dim=-1))
        if int(torch.sum(same_chain == 0)) == 0:
            logits = logits.flatten()
            attention = attention.flatten()
        else:
            logits = logits[same_chain == 0]
            attention = attention[same_chain == 0]
        attention = F.softmax(attention, dim=-1)
        inter_chain_logits = torch.mean(logits * attention, dim=0).nan_to_num()
        probability = torch.sigmoid(inter_chain_logits)
        if int(torch.sum(same_chain == 0)) == 0:
            probability = probability.unsqueeze(0)
        return probability


class RfAntibodyTranslationDiffuser:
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
        ca_coordinates = coordinates[:, 1]
        beta_t = self.beta_schedule.to(device=coordinates.device, dtype=coordinates.dtype)[timestep_index]
        _, delta = ddpm_forward_step(
            ca_coordinates,
            beta_t,
            variance_scale=variance_scale,
            generator=generator,
        )
        if diffusion_mask is not None:
            delta[diffusion_mask.to(device=delta.device).bool()] = 0
        return coordinates + delta[:, None], delta

    def diffuse_translations(
        self,
        coordinates: Tensor,
        *,
        diffusion_mask: Tensor | None = None,
        variance_scale: float = 1.0,
        num_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        backbone_steps: list[Tensor] = []
        delta_steps: list[Tensor] = []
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
            backbone_steps.append(current)
            delta_steps.append(delta)
        return torch.stack(backbone_steps).transpose(0, 1), torch.stack(delta_steps).transpose(0, 1)


class RfAntibodyRotationDiffuser(nn.Module):
    r"""
    Isotropic-Gaussian-on-SO(3) (IGSO3) rotation diffuser and reverse sampler.

    The IGSO(3) lookup table is held in non-persistent buffers. Direct construction
    without a table calculates it once.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rfantibody.model import RfAntibodyRotationDiffuser, calculate_igso3
        >>> raw = calculate_igso3(num_sigma=4, min_sigma=0.02, max_sigma=1.5, num_omega=8, num_terms=8)
        >>> schedule = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in raw.items()}
        >>> diffuser = RfAntibodyRotationDiffuser(
        ...     num_timesteps=10, min_rotation_sigma=0.02, max_rotation_sigma=1.5,
        ...     min_rotation_beta=1.5, max_rotation_beta=2.5,
        ...     num_sigma=4, num_omega=8, num_terms=8, schedule="exponential", igso3_schedule=schedule,
        ... )
        >>> with torch.no_grad():
        ...     frame = torch.eye(3).unsqueeze(0)
        ...     diffuser.reverse_sample_vectorized(frame, frame, 5, 0.0).shape
        torch.Size([1, 3, 3])
    """

    # The score-norm table buffer avoids the ``score_norm`` method name; every other
    # ``calculate_igso3`` key registers under its own name.
    _BUFFER_NAMES: dict[str, str] = {"score_norm": "score_norm_table"}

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
        num_omega: int = IGSO3_NUM_OMEGA,
        num_sigma: int = IGSO3_NUM_SIGMA,
        schedule: str = "linear",
        num_terms: int = 2000,
        igso3_schedule: Mapping[str, Tensor | np.ndarray] | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_timesteps = integer_index(num_timesteps)
        self.schedule = schedule
        self.min_rotation_sigma = float(min_rotation_sigma)
        self.max_rotation_sigma = float(max_rotation_sigma)
        self.min_rotation_beta = float(min_rotation_beta)
        self.max_rotation_beta = float(max_rotation_beta)
        if self.schedule == "linear":
            self.max_rotation_sigma = float(self.sigma(torch.tensor(1.0)))
        if self.schedule not in {"linear", "exponential"}:
            fail("value_invalid", RequestRef("schedule", str(schedule)))
        self.num_omega = integer_index(num_omega)
        self.num_sigma = integer_index(num_sigma)
        self.num_terms = integer_index(num_terms)
        self.step_size = 1 / self.num_timesteps
        if igso3_schedule is None:
            igso3_schedule = {
                key: torch.as_tensor(value)
                for key, value in calculate_igso3(
                    num_sigma=self.num_sigma,
                    min_sigma=self.min_rotation_sigma,
                    max_sigma=self.max_rotation_sigma,
                    num_omega=self.num_omega,
                    num_terms=self.num_terms,
                ).items()
            }
        for key, value in igso3_schedule.items():
            self.register_buffer(
                self._BUFFER_NAMES.get(key, key),
                torch.as_tensor(value),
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
        all_samples = []
        for t in timesteps:
            sigma_index = int(self.timestep_to_index(int(t)))
            cdf = self.cdf[sigma_index]
            rng_device = torch.device("cpu") if generator is None else generator.device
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
        coordinate_tensor = torch.as_tensor(coordinates, dtype=self.discrete_omega.dtype, device=device)
        timestep_values = (
            np.arange(self.num_timesteps) + 1 if timesteps is None else np.asarray(timesteps, dtype=np.int64)
        )
        num_residues = coordinate_tensor.shape[0]
        nitrogen = coordinate_tensor[None, :, 0]
        alpha_carbon = coordinate_tensor[None, :, 1]
        carbon = coordinate_tensor[None, :, 2]
        true_rotations, true_alpha_carbon = (
            rotation_from_two_vectors(carbon - alpha_carbon, nitrogen - alpha_carbon, backend=self.backend),
            alpha_carbon,
        )
        true_rotations = true_rotations[0]
        true_alpha_carbon = true_alpha_carbon[0]
        sampled_rotation_vectors = self.sample_vec(timestep_values, num_samples=num_residues, generator=generator)
        if diffusion_mask is not None:
            mask = torch.as_tensor(diffusion_mask, dtype=coordinate_tensor.dtype, device=device)
            sampled_rotation_vectors = sampled_rotation_vectors * (1 - mask[None, :, None])
        sampled_rotations = so3_exp_map(sampled_rotation_vectors.reshape(-1, 3)).reshape(
            len(timestep_values), num_residues, 3, 3
        )
        perturbed_rotations = torch.einsum("tnij,njk->tnik", sampled_rotations, true_rotations)
        perturbed_coordinates = (
            torch.einsum("tnij,naj->tnai", sampled_rotations, coordinate_tensor[:, :3] - true_alpha_carbon[:, None])
            + true_alpha_carbon[None, :, None]
        )
        return perturbed_coordinates.transpose(0, 1), perturbed_rotations.transpose(0, 1)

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
        rotations_t_raw = torch.as_tensor(rotations_t)
        svd_dtype = (
            torch.promote_types(rotations_t_raw.dtype, torch.float32)
            if rotations_t_raw.is_floating_point()
            else torch.float32
        )
        rotations_t_float = rotations_t_raw.to(dtype=svd_dtype)
        rotations_0_float = torch.as_tensor(rotations_0, dtype=svd_dtype, device=rotations_t_float.device)
        with torch.autocast(device_type=rotations_t_float.device.type, enabled=False):
            relative_rotations = torch.einsum("...ij,...kj->...ik", rotations_t_float, rotations_0_float)
            # ``Rotation.from_matrix(...).as_rotvec()`` in pure torch: SVD-orthonormalise the
            # relative rotation in at least float32, then take the rotation logarithm.
            rotation_vector = so3_log_map(so3_project_to_rotation(relative_rotations), backend=self.backend).to(
                dtype=rotations_t_float.dtype
            )
            omega_value = torch.linalg.norm(rotation_vector, dim=-1)
            denom = omega_value.to(self.discrete_omega).clamp_min(self.discrete_omega[0])
            score_norm = self.score_norm(t, denom)
            scaling = score_norm / denom
            score = rotation_vector * scaling.to(device=rotation_vector.device, dtype=rotation_vector.dtype)[:, None]
            rotation_diffusion_coefficient = self.diffusion_coefficient(
                torch.as_tensor(t / self.num_timesteps, dtype=svd_dtype)
            ).to(device=score.device, dtype=score.dtype)
            rng_device = score.device if generator is None else generator.device
            z = torch.randn(score.shape, dtype=score.dtype, device=rng_device, generator=generator).to(score.device)
            z = z * noise_level
            tangent_drift = (rotation_diffusion_coefficient**2) * self.step_size * score
            perturb_tangent = tangent_drift + rotation_diffusion_coefficient * math.sqrt(self.step_size) * z
            if mask is not None:
                perturb_tangent = perturb_tangent * (1 - mask.long()).to(device=perturb_tangent.device)[:, None]
            perturbation = so3_exp_map(perturb_tangent)
            if return_perturb:
                return perturbation
            return torch.einsum("...ij,...jk->...ik", perturbation, rotations_t_float)

    def sample_vec(
        self,
        timesteps: np.ndarray,
        *,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        rng_device = torch.device("cpu") if generator is None else generator.device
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
        return torch.where(
            omega_tensor <= self.discrete_omega[0], scores[0] * omega_tensor / self.discrete_omega[0], interpolated
        )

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
        base_dtype = self.discrete_sigma.dtype if hasattr(self, "discrete_sigma") else torch.get_default_dtype()
        if isinstance(value, Tensor) and value.is_floating_point():
            return torch.promote_types(value.dtype, base_dtype)
        return base_dtype


class RfAntibodyPoseDiffuser:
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
        rotation_schedule_type: str,
        coordinate_scale: float,
        *,
        variance_scale: float = 1.0,
        partial_timesteps: int | None = None,
        num_terms: int = 2000,
        num_omega: int = IGSO3_NUM_OMEGA,
        num_sigma: int = IGSO3_NUM_SIGMA,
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
        self.rotation_diffuser = RfAntibodyRotationDiffuser(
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
        self.translation_diffuser = RfAntibodyTranslationDiffuser(
            self.num_timesteps,
            beta_initial,
            beta_final,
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
        state_mask = atom_mask.bool().clone()
        state_mask[..., :3] = True
        coordinates = project_model_coordinates(coordinates, state_mask, feature="RFantibody forward diffusion state")
        if diffusion_mask is None:
            diffusion_mask = torch.zeros(len(coordinates.squeeze()), dtype=torch.bool, device=coordinates.device)
        diffusion_mask = diffusion_mask.to(device=coordinates.device).bool()
        if diffusion_mask.any():
            motif_center_of_mass = coordinates[diffusion_mask, 1].mean(dim=0)
            coordinates = coordinates - motif_center_of_mass
        else:
            coordinates = coordinates - coordinates[:, 1].mean(dim=0)
        true_coordinates = coordinates
        timestep_values = (
            np.arange(1, self.num_timesteps + 1, dtype=np.int64)
            if timesteps is None
            else np.asarray(timesteps, dtype=np.int64)
        )
        if (
            timestep_values.ndim != 1
            or len(timestep_values) == 0
            or np.any(timestep_values < 1)
            or np.any(timestep_values > self.num_timesteps)
        ):
            fail("value_invalid", RequestRef("timesteps", str(timestep_values.tolist())))
        max_step = int(timestep_values.max())
        scaled_coordinates = coordinates * self.coordinate_scale
        _diffused_translations, coordinate_deltas = self.translation_diffuser.diffuse_translations(
            scaled_coordinates[:, :3],
            diffusion_mask=diffusion_mask,
            variance_scale=self.variance_scale,
            num_steps=max_step,
            generator=generator,
        )
        coordinate_deltas = coordinate_deltas / self.coordinate_scale
        frame_coordinates, _frames = self.rotation_diffuser.diffuse_frames(
            scaled_coordinates[:, :3],
            diffusion_mask=diffusion_mask,
            timesteps=timestep_values,
            generator=generator,
        )
        frame_coordinates = (
            frame_coordinates.to(device=coordinates.device, dtype=coordinates.dtype) / self.coordinate_scale
        )
        cumulative_delta = coordinate_deltas.cumsum(dim=1)
        requested = torch.as_tensor(timestep_values - 1, dtype=torch.long, device=cumulative_delta.device)
        cumulative_delta = cumulative_delta.index_select(1, requested)
        diffused_backbone = (frame_coordinates + cumulative_delta[:, :, None]).transpose(0, 1)
        num_diffusion_steps, num_residues = diffused_backbone.shape[:2]
        diffused_all_atom = torch.full(
            (num_diffusion_steps, num_residues, 27, 3),
            float("nan"),
            dtype=coordinates.dtype,
            device=coordinates.device,
        )
        diffused_all_atom[:, :, :3] = diffused_backbone
        if include_motif_sidechains:
            preserve = diffusion_mask[:, None] & atom_mask.to(device=coordinates.device, dtype=torch.bool)
            diffused_all_atom = torch.where(preserve[None, :, :, None], true_coordinates[None], diffused_all_atom)
        return diffused_all_atom, true_coordinates


class _RfAntibodyDecodeSchedule:
    r"""Distance-based autoregressive amino-acid decode schedule."""

    def __init__(self, length: int, visible: Tensor, amino_acid_decode_steps: int = 40) -> None:
        self.length = int(length)
        self.amino_acid_decode_steps = int(amino_acid_decode_steps)
        if torch.is_tensor(visible):
            self.visible = visible.detach().cpu().numpy().astype(bool).copy().reshape(-1)
        else:
            self.visible = np.asarray(visible, dtype=bool).reshape(-1).copy()
        self.decode_steps = np.full(self.length, 999, dtype=np.int64)
        self.decode_counts: list[int] = []
        if self.amino_acid_decode_steps > 0:
            diffused = int((~self.visible).sum())
            order = np.arange(diffused)
            np.random.shuffle(order)
            parts = np.array_split(order, self.amino_acid_decode_steps)
            np.random.shuffle(parts)
            self.decode_counts = [int(len(part)) for part in parts]

    def get_decode_positions(self, step_index: int, predicted_coordinates: Tensor) -> list[int]:
        if step_index < 0 or step_index >= len(self.decode_counts):
            return []
        count = self.decode_counts[step_index]
        options = np.flatnonzero(~self.visible)
        if len(options) == 0 or count <= 0:
            return []
        ca = predicted_coordinates[:, 1, :] if predicted_coordinates.shape[-2] >= 2 else predicted_coordinates[:, 0, :]
        diff = ca[None, :, :] - ca[:, None, :]
        distance_map = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
        decoded: list[int] = []
        for index in range(count):
            if index == 0:
                available = np.flatnonzero(~self.visible)
                if len(available) == 0:
                    break
                pick = int(available[np.random.randint(len(available))])
                decoded.append(pick)
                self.visible[pick] = True
                self.decode_steps[pick] = step_index + 1
                continue
            next_pick = self.get_next_position(decoded, distance_map)
            if next_pick is None:
                break
            decoded.append(next_pick)
            self.visible[next_pick] = True
            self.decode_steps[next_pick] = step_index + 1
        return decoded

    def get_next_position(self, current: list[int], distance_map: Tensor) -> int | None:
        options = np.flatnonzero(~self.visible)
        if len(options) == 0:
            return None
        rows = torch.as_tensor(current, dtype=torch.long, device=distance_map.device)
        cols = torch.as_tensor(options, dtype=torch.long, device=distance_map.device)
        mean_distances = distance_map[rows][:, cols].mean(dim=0)
        best = int(torch.argmax(mean_distances).item())
        return int(options[best])

    def reveal(
        self,
        current_sequence_tokens: Tensor,
        predicted_sequence_tokens: Tensor,
        predicted_coordinates: Tensor,
        t: int,
    ) -> Tensor:
        next_sequence_tokens = current_sequence_tokens.clone()
        if t <= self.amino_acid_decode_steps:
            positions = self.get_decode_positions(t - 1, predicted_coordinates)
            if positions:
                index = torch.as_tensor(positions, dtype=torch.long, device=next_sequence_tokens.device)
                next_sequence_tokens[index] = predicted_sequence_tokens.to(device=next_sequence_tokens.device)[index]
        return next_sequence_tokens


class RfAntibodySampler:
    r"""PyTorch reverse-diffusion loop over one canonical RFdiffusion input."""

    def __init__(
        self,
        config: RfAntibodyConfig,
        *,
        denoiser: RfAntibodyDenoiser,
        atom14_reconstruction: RfAntibodyAtom14Reconstruction,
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
        input: RfAntibodyInput,
        *,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfAntibodySamplingOutput:
        return self._sample_normalized(
            input,
            num_sampling_steps=num_sampling_steps,
            return_trajectory=return_trajectory,
            generator=generator,
        )

    def _make_diffuser(self, num_timesteps: int) -> RfAntibodyPoseDiffuser:
        r"""Construct the coupled translation-and-rotation forward diffuser."""
        config = self.config.diffuser
        return RfAntibodyPoseDiffuser(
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
            igso3_schedule=self.igso3_schedule,
            backend=self.backend,
        )

    def _make_sampler_step(
        self,
        *,
        diffuser: RfAntibodyPoseDiffuser,
        guidance: RfAntibodyPotentialInput | None,
    ) -> RfAntibodySamplerStep:
        r"""Construct the reverse-diffusion pose updater."""
        config = self.config.diffuser
        return RfAntibodySamplerStep(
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
        template_coordinates: Tensor,
        timestep: int,
        *,
        noisy_coordinate_mask: Tensor,
        residue_index: Tensor,
        chain_index: Tensor,
        fixed_structure_mask: Tensor,
        diffuser: RfAntibodyPoseDiffuser,
        previous_prediction: Tensor | None,
        secondary_structure: Tensor,
        block_adjacency: Tensor,
        hotspot_mask: Tensor,
        target_mask: Tensor | None = None,
        design_mask: Tensor | None = None,
        interchain_mask: Tensor | None = None,
        true_coordinates: Tensor | None = None,
        true_coordinate_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Build MSA, template, and self-conditioning features for one reverse-diffusion step."""
        num_residues = residue_type_features.shape[0]
        device = residue_type_features.device
        dtype = residue_type_features.dtype
        latent_msa_features = residue_type_features.new_zeros((1, 1, num_residues, 2 * len(TOKENS) + 4))
        latent_msa_features[:, :, :, : len(TOKENS)] = residue_type_features[None, None]
        latent_msa_features[:, :, :, len(TOKENS) : 2 * len(TOKENS)] = residue_type_features[None, None]
        latent_msa_features[:, :, 0, 2 * len(TOKENS) + 2] = 1.0
        latent_msa_features[:, :, -1, 2 * len(TOKENS) + 3] = 1.0
        full_msa_features = residue_type_features.new_zeros((1, 1, num_residues, len(TOKENS) + 3))
        full_msa_features[:, :, :, : len(TOKENS)] = residue_type_features[None, None]
        full_msa_features[:, :, 0, len(TOKENS) + 1] = 1.0
        full_msa_features[:, :, -1, len(TOKENS) + 2] = 1.0

        # The template single track mirrors upstream featurize(): when the
        # bugfix mask plane is active, masked/unrevealed positions occupy the
        # unknown/X token plane; otherwise they carry no token activation.
        visible_residue_type_features = residue_type_features.clone()
        mask_token_positions = visible_residue_type_features[:, TOKEN_INDEX["<mask>"]] == 1
        if not self.config.antibody.no_bugfix_template_single_mask:
            visible_residue_type_features[mask_token_positions, TOKEN_INDEX["X"]] = 1
        visible_residue_type_features[mask_token_positions, TOKEN_INDEX["<mask>"]] = 0
        template_single_features = visible_residue_type_features[None, None]

        time_feature = residue_type_features.new_zeros((num_residues,))
        fixed_mask = fixed_structure_mask.reshape(-1).bool().to(device=device)
        time_feature[fixed_mask] = 1
        time_feature[~fixed_mask] = 1 - timestep / diffuser.num_timesteps
        template_single_features = torch.cat((template_single_features, time_feature[None, None, :, None]), dim=-1)

        # Build the current 27-slot x_t template coordinates.
        coordinate_mask = noisy_coordinate_mask.to(device=device, dtype=torch.bool).clone()
        known_mask = coordinate_mask
        if known_mask.shape[-1] < 27:
            known_mask = F.pad(known_mask, (0, 27 - known_mask.shape[-1]), value=False)
        if self.config.preprocess.sidechain_input:
            known_mask[:, 3:] &= ~mask_token_positions[:, None]
        else:
            known_mask[:, 3:] &= fixed_mask[:, None]
        if not self.config.preprocess.motif_sidechain_input:
            known_mask[:, 3:] = False
        if design_mask is not None:
            design_mask_values = design_mask.reshape(-1).bool().to(device=device)
            known_mask = known_mask.clone()
            known_mask[design_mask_values, 3:] = False
        working_coordinates = torch.full((num_residues, 27, 3), float("nan"), dtype=dtype, device=device)
        working_coordinates[:, : template_coordinates.shape[-2]] = template_coordinates.to(device=device, dtype=dtype)
        working_coordinates = working_coordinates.masked_fill(~known_mask[..., None], float("nan"))
        noisy_coordinates_input = working_coordinates.masked_fill(torch.isnan(working_coordinates), 0.0)[None]
        template_coordinate_mask_current = torch.isfinite(working_coordinates).all(dim=-1)[None, None]
        template_coordinates_current = working_coordinates.masked_fill(
            ~torch.isfinite(working_coordinates), float("nan")
        )[None, None]

        # Base pairwise template features come from the original true coordinates.
        if true_coordinates is not None:
            true_coordinate_values = true_coordinates.to(device=device, dtype=dtype)
            if true_coordinate_values.ndim == 2:
                true_coordinate_values = true_coordinate_values.unsqueeze(0)
            if true_coordinate_values.shape[-2] < 27:
                padding = true_coordinate_values.new_full(
                    (*true_coordinate_values.shape[:-2], 27 - true_coordinate_values.shape[-2], 3), float("nan")
                )
                true_coordinate_values = torch.cat((true_coordinate_values, padding), dim=-2)
            if true_coordinate_mask is not None:
                true_mask_values = true_coordinate_mask.to(device=device, dtype=torch.bool)
                if true_mask_values.ndim == 1:
                    true_mask_values = true_mask_values.unsqueeze(0)
                if true_mask_values.shape[-1] < 27:
                    true_mask_values = F.pad(true_mask_values, (0, 27 - true_mask_values.shape[-1]), value=False)
            else:
                true_mask_values = torch.isfinite(true_coordinate_values).all(dim=-1)
            true_mask_values = true_mask_values & torch.isfinite(true_coordinate_values).all(dim=-1)
            masked_true_coordinates = true_coordinate_values.masked_fill(~true_mask_values[..., None], float("nan"))
            true_pair_features = _template_pair_features(
                masked_true_coordinates[None, None], coordinate_mask=true_mask_values[None, None], backend=self.backend
            )
        else:
            true_pair_features = _template_pair_features(
                template_coordinates_current,
                coordinate_mask=template_coordinate_mask_current,
                backend=self.backend,
            )

        # Torsions come from the current diffused structure before scheme templating.
        template_sequence = _atom14_residue_rows(
            template_single_features[..., : len(TOKENS)].argmax(dim=-1).reshape(1, num_residues)
        )
        template_torsion_features = _template_torsion_features(
            template_coordinates_current,
            template_sequence,
            template_coordinate_mask_current,
            residue_index,
            chain_index,
            backend=self.backend,
        )

        extra_template_features = self.config.preprocess.template_single_feature_size - len(TOKENS)
        if extra_template_features >= 2:
            template_single_features = torch.cat(
                (
                    template_single_features,
                    (
                        hotspot_mask.to(device=device, dtype=dtype)[None, None, :, None]
                        if self.config.preprocess.hotspot_feature
                        else torch.zeros_like(template_single_features[..., :1])
                    ),
                ),
                dim=-1,
            )
        if extra_template_features >= 3:
            template_single_features = torch.cat(
                (template_single_features, torch.zeros_like(template_single_features[..., :1])), dim=-1
            )
        if extra_template_features == 7:
            template_single_features = torch.cat(
                (template_single_features, secondary_structure[None, None].to(device=device, dtype=dtype)), dim=-1
            )

        antibody_metadata = target_mask is not None or design_mask is not None or interchain_mask is not None
        self_conditioned = previous_prediction is not None and (
            timestep < diffuser.num_timesteps and timestep != self.partial_steps
        )
        step_fraction = residue_type_features.new_full((num_residues,), 1 - timestep / diffuser.num_timesteps)
        template_pair_features = true_pair_features
        output_template_coordinates = template_coordinates_current
        output_template_coordinate_mask = template_coordinate_mask_current
        if antibody_metadata:
            (
                template_single_features,
                template_pair_features,
                output_template_coordinates,
                output_template_coordinate_mask,
            ) = _rfantibody_templating(
                self.config.antibody.t_scheme,
                timestep_fraction=step_fraction,
                target_mask=target_mask,
                loop_mask=design_mask,
                template_single_features=template_single_features,
                template_pair_features=template_pair_features,
                template_coordinates=template_coordinates_current,
                template_coordinate_mask=template_coordinate_mask_current,
                interchain_mask=interchain_mask,
                hotspot_mask=hotspot_mask,
                self_conditioned=False,
                template_pair_feature_size=self.config.preprocess.template_pair_feature_size,
                template_single_feature_size=self.config.preprocess.template_single_feature_size,
            )
            # Structural self-conditioning: replace the template track with the
            # preceding predicted backbone, restoring constant target/framework pairs.
            if self.self_conditioning and previous_prediction is not None:
                if self.config.antibody.t_scheme == "selfcond_emb":
                    pass
                elif self_conditioned:
                    previous_backbone = previous_prediction.to(device=device, dtype=dtype)
                    if previous_backbone.ndim == 2:
                        previous_backbone = previous_backbone.unsqueeze(0)
                    if previous_backbone.shape[-2] != num_residues:
                        previous_backbone = previous_backbone.reshape(-1, num_residues, 3, 3)
                    previous_backbone = previous_backbone.reshape(1, 1, num_residues, 3, 3)
                    zeros = previous_backbone.new_zeros((1, 1, num_residues, 24, 3))
                    self_conditioned_coordinates = torch.cat((previous_backbone, zeros), dim=-2)
                    self_conditioned_mask = torch.zeros((1, 1, num_residues, 27), dtype=torch.bool, device=device)
                    self_conditioned_mask[..., :3] = True
                    template_pair_features = _template_pair_features(
                        self_conditioned_coordinates,
                        coordinate_mask=self_conditioned_mask,
                        backend=self.backend,
                    )
                    if self.config.antibody.t_scheme in _ANTIBODY_CORRECTED_SCHEMES:
                        if template_pair_features.shape[-1] < 45:
                            template_pair_features = torch.cat(
                                (
                                    template_pair_features,
                                    torch.zeros_like(template_pair_features[..., :1]),
                                ),
                                dim=-1,
                            )
                        corrected_true = true_pair_features
                        if corrected_true.ndim == 4:
                            corrected_true = corrected_true.unsqueeze(0)
                        if corrected_true.shape[0] == 1 and template_pair_features.shape[0] != 1:
                            corrected_true = corrected_true.expand(
                                template_pair_features.shape[0], *corrected_true.shape[1:]
                            )
                        if corrected_true.shape[-1] < 45:
                            corrected_true = torch.cat(
                                (corrected_true, torch.zeros_like(corrected_true[..., :1])), dim=-1
                            )
                        template_pair_features = _correct_rfantibody_selfcond(
                            template_pair_features,
                            scheme=self.config.antibody.t_scheme,
                            true_pair=corrected_true,
                            loop_mask=design_mask,
                            target_mask=target_mask,
                            interchain_mask=interchain_mask,
                        )
                    template_pair_features = _resize_rfantibody_pair_features(
                        template_pair_features, self.config.preprocess.template_pair_feature_size
                    )
                    output_template_coordinates = self_conditioned_coordinates
                    output_template_coordinate_mask = self_conditioned_mask
        else:
            if self.self_conditioning:
                if previous_prediction is not None and self_conditioned:
                    previous_backbone = previous_prediction.to(device=device, dtype=dtype)
                    if previous_backbone.ndim == 2:
                        previous_backbone = previous_backbone.unsqueeze(0)
                    previous_backbone = previous_backbone.reshape(1, 1, num_residues, 3, 3)
                    zeros = previous_backbone.new_zeros((1, 1, num_residues, 24, 3))
                    output_template_coordinates = torch.cat((previous_backbone, zeros), dim=-2)
                    output_template_coordinate_mask = torch.zeros_like(
                        output_template_coordinates[..., 0], dtype=torch.bool
                    )
                    output_template_coordinate_mask[..., :3] = True
                    template_pair_features = _template_pair_features(
                        output_template_coordinates,
                        coordinate_mask=output_template_coordinate_mask,
                        backend=self.backend,
                    )
                else:
                    template_pair_features = torch.zeros_like(template_pair_features)
                    output_template_coordinates = torch.zeros_like(output_template_coordinates)
                    output_template_coordinate_mask = torch.zeros_like(output_template_coordinate_mask)

        if self.config.preprocess.template_pair_feature_size == 47:
            template_pair_features = _resize_rfantibody_pair_features(template_pair_features, 44)
            template_pair_features = torch.cat(
                (
                    template_pair_features,
                    block_adjacency[None, None].to(device=device, dtype=dtype),
                ),
                dim=-1,
            )
        else:
            template_pair_features = _resize_rfantibody_pair_features(
                template_pair_features, self.config.preprocess.template_pair_feature_size
            )
        return (
            latent_msa_features,
            full_msa_features,
            residue_type_features[None],
            noisy_coordinates_input,
            template_single_features,
            template_pair_features,
            output_template_coordinates,
            template_torsion_features,
            output_template_coordinate_mask,
        )

    def _sample_normalized(
        self,
        input: RfAntibodyInput,
        *,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfAntibodySamplingOutput:
        active_steps = (
            self.config.diffuser.num_timesteps if num_sampling_steps is None else integer_index(num_sampling_steps)
        )
        if active_steps <= 0:
            fail("value_invalid", RequestRef("num_sampling_steps", str(active_steps)))
        stop_t = self.final_step
        sequence_visible_mask = input.sequence_visible_mask
        motif_mask = input.motif_mask
        diffusion_mask = motif_mask.squeeze(0)
        diffuser = self._make_diffuser(active_steps)
        num_residues = input.noisy_coordinates.shape[1]
        coordinates27 = input.noisy_coordinates.new_full((num_residues, 27, 3), float("nan"))
        coordinates27[:, :14] = input.noisy_coordinates[0].masked_fill(
            ~input.noisy_coordinate_mask[0, ..., None],
            float("nan"),
        )
        atom_mask = torch.zeros((num_residues, 27), dtype=torch.bool, device=coordinates27.device)
        atom_mask[:, :14] = input.noisy_coordinate_mask[0]
        original_sequence = input.residue_type_features[0].argmax(dim=-1)
        sequence_init = _one_hot_sequence(original_sequence, dtype=input.residue_type_features.dtype)
        center_mask = diffusion_mask if bool(diffusion_mask.any()) else torch.isfinite(coordinates27[:, 1]).all(dim=-1)
        center = weighted_mean(coordinates27[:, 1].movedim(0, -1), center_mask.unsqueeze(0), backend="eager")
        center = torch.where(center_mask.any(), center, torch.zeros_like(center))
        if self.partial_steps is not None:
            if not bool(input.noisy_coordinate_mask[0, :, :3].all()):
                fail("value_invalid", RequestRef("partial_diffusion", "unobserved N/CA/C coordinates"))
            initial_coordinates = coordinates27
        else:
            initial_coordinates = _initial_coordinates(coordinates27[None, None]).squeeze(0).squeeze(0)

        trajectory_steps = active_steps
        if self.partial_steps is not None:
            if self.partial_steps > trajectory_steps:
                fail("value_invalid", RequestRef("partial_steps", str(self.partial_steps)))
            trajectory_steps = self.partial_steps
        start_t = trajectory_steps
        if not 1 <= stop_t <= start_t:
            fail("value_invalid", RequestRef("final_step", str(stop_t)))
        residue_type_features = sequence_init.clone()
        masked_sequence_positions = ~sequence_visible_mask.squeeze(0).bool()
        residue_type_features[masked_sequence_positions] = 0
        residue_type_features[masked_sequence_positions, TOKEN_INDEX["<mask>"]] = 1
        amino_acid_decode_steps = int(getattr(self.config.diffuser, "amino_acid_decode_steps", 40))
        if self.partial_steps is not None:
            amino_acid_decode_steps = min(amino_acid_decode_steps, self.partial_steps)
        decode_schedule = _RfAntibodyDecodeSchedule(num_residues, diffusion_mask, amino_acid_decode_steps)
        true_coordinates = coordinates27.detach().clone()
        true_coordinate_mask = atom_mask.detach().clone()
        diffused, _clean = diffuser.diffuse_pose(
            initial_coordinates,
            atom_mask,
            diffusion_mask=diffusion_mask,
            timesteps=np.arange(1, start_t + 1),
            include_motif_sidechains=self.config.preprocess.motif_sidechain_input,
            generator=generator,
        )
        noisy_coordinates = diffused[-1, :, :14]
        # Diffusion constructs every backbone. Only retained motif sidechains are observed.
        noisy_coordinate_mask = torch.zeros_like(input.noisy_coordinate_mask[0])
        noisy_coordinate_mask[:, :3] = True
        if self.config.preprocess.motif_sidechain_input:
            noisy_coordinate_mask[:, 3:] = input.noisy_coordinate_mask[0, :, 3:] & diffusion_mask[:, None]
        has_symmetry = input.symmetry_residue_index.numel() > 0
        if has_symmetry:
            noisy_coordinates, residue_type_features = _apply_rfantibody_symmetry(
                noisy_coordinates,
                residue_type_features,
                input.symmetry_residue_index,
                input.symmetry_rotation,
                input.symmetry_radial_axis,
                input.symmetry_radial_mask,
                recenter=self.symmetry_recenter,
                radius_angstrom=self.symmetry_radius_angstrom,
            )
            noisy_coordinate_mask[input.symmetry_residue_index] = noisy_coordinate_mask[input.symmetry_residue_index[0]]
        guidance = input.potentials if _has_rfantibody_potentials(input.potentials) else None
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
        previous_msa_single: Tensor | None = None
        use_msa_prev = bool(
            self.self_conditioning
            and getattr(self.config.preprocess, "selfcondition_msaprev", False)
            and getattr(self.config.preprocess, "msaprev_bugfix", False)
        )
        residue_index = input.residue_index
        chain_index = input.chain_index
        if has_symmetry:
            residue_index = _symmetry_residue_index(residue_index, input.symmetry_residue_index)
        secondary_structure = input.secondary_structure[0]
        block_adjacency = input.block_adjacency[0]
        hotspot_mask = input.hotspot_mask[0]
        cyclic_mask = input.cyclic_mask[0]
        target_mask = None if input.target_mask is None else input.target_mask[0]
        design_mask = None if input.design_mask is None else input.design_mask[0]
        interchain_mask = None if input.interchain_mask is None else input.interchain_mask[0]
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
                fixed_structure_mask=motif_mask,
                diffuser=diffuser,
                previous_prediction=previous_prediction,
                secondary_structure=secondary_structure,
                block_adjacency=block_adjacency,
                hotspot_mask=hotspot_mask,
                target_mask=target_mask,
                design_mask=design_mask,
                interchain_mask=interchain_mask,
                true_coordinates=true_coordinates,
                true_coordinate_mask=true_coordinate_mask,
            )
            msa_prev = (
                previous_msa_single
                if use_msa_prev and timestep < diffuser.num_timesteps and timestep != self.partial_steps
                else None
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
                coordinate_mask=F.pad(noisy_coordinate_mask[None], (0, 13), value=False),
                template_coordinate_mask=template_coordinate_mask,
                previous_msa=msa_prev,
                previous_pair=None,
                previous_state=None,
                fixed_structure_mask=diffusion_mask,
                cyclic_mask=cyclic_mask,
            )
            if use_msa_prev:
                previous_msa_single = output.single.detach()
            predicted_backbone = output.backbone_coordinates
            torsion_angles = output.torsion_angles
            plddt = output.plddt_fraction
            sequence_tokens = _atom14_residue_rows(denoiser_residue_type_features.argmax(dim=-1))
            _frames, predicted_all_atom_coordinates = self.atom14_reconstruction(
                sequence_tokens, predicted_backbone, torsion_angles
            )
            predicted_coordinates = predicted_all_atom_coordinates.squeeze(0)[:, :14]
            if has_symmetry and self.self_conditioning and self.symmetric_self_conditioning:
                symmetric_coordinates, _symmetric_residue_type_features = _apply_rfantibody_symmetry(
                    predicted_coordinates,
                    residue_type_features,
                    input.symmetry_residue_index,
                    input.symmetry_rotation,
                    input.symmetry_radial_axis,
                    input.symmetry_radial_mask,
                    recenter=self.symmetry_recenter,
                    radius_angstrom=self.symmetry_radius_angstrom,
                )
                previous_prediction = symmetric_coordinates[:, :3].detach()
                _frames, predicted_all_atom_coordinates = self.atom14_reconstruction(
                    sequence_tokens,
                    previous_prediction[None],
                    torsion_angles,
                )
                predicted_coordinates = predicted_all_atom_coordinates.squeeze(0)[:, :14]
            else:
                previous_prediction = predicted_backbone.squeeze(0).detach()
            denoised_coordinates = predicted_coordinates
            # Sample the residue identity at loop positions from the model's sequence logits.
            sequence_logits = output.sequence_logits.squeeze(0).to(dtype=input.residue_type_features.dtype)
            softmax_temperature = float(getattr(self.config.preprocess, "softmax_t", 1e-5))
            if not math.isfinite(softmax_temperature) or softmax_temperature <= 0:
                softmax_temperature = 1e-5
            probabilities = torch.softmax(sequence_logits / softmax_temperature, dim=-1)
            probabilities = torch.nan_to_num(probabilities, nan=0.0, posinf=0.0, neginf=0.0)
            invalid_rows = probabilities.sum(dim=-1) <= 0
            if bool(invalid_rows.any()):
                probabilities[invalid_rows] = 0
                probabilities[invalid_rows, original_sequence[invalid_rows]] = 1
            sampled_sequence = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
            predicted_sequence_features = _one_hot_sequence(sampled_sequence, dtype=input.residue_type_features.dtype)
            fixed_sequence_mask = sequence_visible_mask.squeeze(0).bool()
            predicted_sequence_features[fixed_sequence_mask] = sequence_init[fixed_sequence_mask]
            if timestep > stop_t:
                noisy_coordinates, residue_type_features, torsions_next, denoised_coordinates = (
                    sampler_step.get_next_pose(
                        noisy_coordinates=noisy_coordinates,
                        predicted_coordinates=predicted_coordinates,
                        t=timestep,
                        diffusion_mask=diffusion_mask,
                        align_motif=self.align_motif,
                        include_motif_sidechains=self.config.preprocess.motif_sidechain_input,
                        sequence_features=residue_type_features,
                        predicted_sequence_features=predicted_sequence_features,
                        sequence_diffusion_mask=fixed_sequence_mask,
                        diffuse_sidechains=self.config.preprocess.sidechain_input,
                        scheduler=decode_schedule,
                        generator=generator,
                    )
                )
            else:
                noisy_coordinates = predicted_coordinates
                residue_type_features = predicted_sequence_features
                torsions_next = torch.ones(
                    (num_residues, 10, 2),
                    dtype=input.residue_type_features.dtype,
                    device=input.residue_type_features.device,
                )
            if has_symmetry:
                noisy_coordinates, residue_type_features = _apply_rfantibody_symmetry(
                    noisy_coordinates,
                    residue_type_features,
                    input.symmetry_residue_index,
                    input.symmetry_rotation,
                    input.symmetry_radial_axis,
                    input.symmetry_radial_mask,
                    recenter=self.symmetry_recenter,
                    radius_angstrom=self.symmetry_radius_angstrom,
                )
            final_plddt = plddt.squeeze(0)
            final_denoised_coordinates = denoised_coordinates
            final_next_coordinates = noisy_coordinates
            if return_trajectory:
                timesteps.append(timestep)
                plddt_trajectory.append(final_plddt.detach())
                denoised_trajectory.append(final_denoised_coordinates.detach())
                next_coordinates_trajectory.append(final_next_coordinates.detach())
        final_sequence_tokens = residue_type_features.argmax(dim=-1).detach()
        if return_trajectory:
            trajectory = RfAntibodyTrajectory(
                timesteps=torch.tensor(timesteps, dtype=torch.int64, device=input.noisy_coordinates.device),
                plddt_fraction=torch.stack(plddt_trajectory),
                predicted_clean_coordinates=torch.stack(denoised_trajectory) + center,
                next_step_coordinates=torch.stack(next_coordinates_trajectory) + center,
                batch_size=[],
            )
            return RfAntibodySamplingOutput(
                coordinates=final_next_coordinates + center,
                plddt_fraction=final_plddt,
                trajectory=trajectory,
                sequence_tokens=final_sequence_tokens,
                sequence_features=residue_type_features.detach(),
                torsion_angles=torsions_next.detach(),
                batch_size=[],
            )
        return RfAntibodySamplingOutput(
            coordinates=final_next_coordinates + center,
            plddt_fraction=final_plddt,
            trajectory=None,
            sequence_tokens=final_sequence_tokens,
            sequence_features=residue_type_features.detach(),
            torsion_angles=torsions_next.detach(),
            batch_size=[],
        )


class RfAntibodySamplerStep:
    r"""Reverse RFdiffusion pose updater stepping ``x_t`` toward ``x_{t-1}``."""

    def __init__(
        self,
        num_timesteps: int,
        diffuser: RfAntibodyPoseDiffuser,
        *,
        beta_initial: float = 0.001,
        beta_final: float = 0.1,
        noise_scale_ca: float = 1.0,
        final_noise_scale_ca: float | None = None,
        ca_noise_schedule: Literal["constant", "linear"] = "constant",
        noise_scale_frame: float = 0.5,
        final_noise_scale_frame: float | None = None,
        frame_noise_schedule: Literal["constant", "linear"] = "constant",
        coordinate_scale: float = 1 / 15,
        partial_timesteps: int | None = None,
        guidance: RfAntibodyPotentialInput | None = None,
        guidance_scale: float = 10.0,
        guidance_decay: str = "constant",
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
        output_dtype = predicted_coordinates.dtype
        atom_mask = ~torch.isnan(predicted_coordinates)
        working_dtype = torch.promote_types(
            torch.float32, torch.promote_types(predicted_coordinates.dtype, final_coordinates.dtype)
        )
        working_coordinates = predicted_coordinates.to(dtype=working_dtype)
        fixed_structure_mask = diffusion_mask.to(device=predicted_coordinates.device, dtype=torch.bool)
        predicted_motif_coordinates = working_coordinates[fixed_structure_mask, :3].reshape(-1, 3)
        noisy_motif_coordinates = final_coordinates.to(device=predicted_coordinates.device, dtype=working_dtype)[
            fixed_structure_mask, :3
        ].reshape(-1, 3)
        if predicted_motif_coordinates.numel() == 0:
            return predicted_coordinates
        with torch.autocast(device_type=predicted_coordinates.device.type, enabled=False):
            rotation, predicted_coordinates_mean, noisy_coordinates_mean = kabsch_transform(
                source=predicted_motif_coordinates,
                target=noisy_motif_coordinates,
                weight=predicted_motif_coordinates.new_ones(predicted_motif_coordinates.shape[-2]),
                backend=backend,
            )
            aligned = (
                torch.nan_to_num(working_coordinates).reshape(-1, 3) - predicted_coordinates_mean
            ) @ rotation.mT + noisy_coordinates_mean
        aligned = torch.where(atom_mask, aligned.reshape_as(working_coordinates), torch.nan)
        return aligned.to(dtype=output_dtype)

    def get_next_pose(
        self,
        noisy_coordinates: Tensor,
        predicted_coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor,
        *,
        align_motif: bool = True,
        include_motif_sidechains: bool = True,
        sequence_features: Tensor | None = None,
        predicted_sequence_features: Tensor | None = None,
        sequence_diffusion_mask: Tensor | None = None,
        diffuse_sidechains: bool = False,
        scheduler: _RfAntibodyDecodeSchedule | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        diffusion_mask = diffusion_mask.to(device=noisy_coordinates.device).bool()
        if align_motif and diffusion_mask.any():
            predicted_coordinates = self.align_prediction_to_noisy_motif(
                predicted_coordinates, noisy_coordinates, diffusion_mask, backend=self.backend
            )
        predicted_coordinates = predicted_coordinates.to(device=noisy_coordinates.device, dtype=noisy_coordinates.dtype)
        noise_scale_ca = _noise_scale(
            t,
            self.num_timesteps,
            self.noise_scale_ca,
            self.final_noise_scale_ca,
            self.ca_noise_schedule,
        )
        _next_coordinates, ca_deltas = _next_alpha_carbon(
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
                potential = _rfantibody_potential(self.guidance, guided_coordinates, backend=self.backend)
                gradient = torch.autograd.grad(potential, guided_coordinates)[0].sum(dim=1)
            gradient = gradient.masked_fill(diffusion_mask[:, None], 0)
            fraction = t / self.num_timesteps
            decay = {
                "constant": 1.0,
                "linear": fraction,
                "quadratic": fraction**2,
                "cubic": fraction**3,
            }[self.guidance_decay]
            ca_deltas = ca_deltas + self.guidance_scale * decay * gradient
        frames_next = frames_next + ca_deltas[:, None]
        full_atom_next = torch.full_like(noisy_coordinates, float("nan")).unsqueeze(0)
        full_atom_next[:, :, :3] = frames_next[None]
        if include_motif_sidechains:
            full_atom_next[:, diffusion_mask, :14] = noisy_coordinates[None, diffusion_mask]
        length = noisy_coordinates.shape[0]
        torsions_next = torch.ones((length, 10, 2), dtype=noisy_coordinates.dtype, device=noisy_coordinates.device)
        if sequence_features is not None and predicted_sequence_features is not None:
            current_sequence_tokens = sequence_features.argmax(dim=-1)
            predicted_sequence_tokens = predicted_sequence_features.argmax(dim=-1)
            if scheduler is not None:
                next_tokens = scheduler.reveal(
                    current_sequence_tokens, predicted_sequence_tokens, predicted_coordinates, t
                )
            else:
                next_tokens = current_sequence_tokens.clone()
            if sequence_diffusion_mask is not None:
                fixed_mask = sequence_diffusion_mask.to(device=next_tokens.device, dtype=torch.bool).reshape(-1)
                if fixed_mask.shape[0] == next_tokens.shape[0]:
                    next_tokens = next_tokens.clone()
                    fixed_tokens = current_sequence_tokens.to(device=next_tokens.device)
                    next_tokens[fixed_mask] = fixed_tokens[fixed_mask]
            next_sequence_features = _one_hot_sequence(
                next_tokens, num_classes=len(TOKENS), dtype=sequence_features.dtype
            )
        else:
            next_sequence_features = (
                sequence_features
                if sequence_features is not None
                else torch.zeros((length, len(TOKENS)), dtype=noisy_coordinates.dtype, device=noisy_coordinates.device)
            )
        return full_atom_next.squeeze(0)[:, :14], next_sequence_features, torsions_next, predicted_coordinates


class RfAntibodyMsaTokenHead(nn.Module):
    r"""Predict masked residue-token classes from MSA features."""

    def __init__(self, input_size, dropout=0.1, num_classes=len(TOKENS)):
        super().__init__()
        self.projection = nn.Linear(input_size, num_classes)

        _initialize_parameters(self)

    def forward(self, x):
        B, N, L = x.shape[:3]
        logits = self.projection(x).permute(0, 3, 1, 2).reshape(B, -1, N * L)

        return logits


class RfAntibodyAlignedErrorHead(nn.Module):
    r"""Predict token-pair aligned or distance error bins from pair features."""

    def __init__(self, input_size, num_pae_bins=64):
        super().__init__()
        self.projection = nn.Linear(input_size, num_pae_bins)
        _initialize_parameters(self)

    def forward(self, x):
        logits = self.projection(x)  # (B, L, L, 64)

        return logits.permute(0, 3, 1, 2)


class RfAntibodySequenceSeparation(nn.Module):
    # Add relative positional encoding to pair features
    r"""Learned sequence-separation embedding for the structure edge track."""

    def __init__(self, hidden_size, min_position=-32, max_position=32):
        super().__init__()
        self.min_position = min_position
        self.max_position = max_position
        self.num_position_bins = abs(min_position) + max_position + 1
        self.embedding = nn.Embedding(self.num_position_bins, hidden_size)

    def forward(self, residue_index, other_residue_index=None, oligo=1, L=0, nc_cycle=False):
        if other_residue_index is None:
            other_residue_index = residue_index

        B, L1 = residue_index.shape[:2]
        L2 = other_residue_index.shape[1]
        if L == 0:
            L = L1

        bin_boundaries = torch.arange(self.min_position, self.max_position, device=residue_index.device)
        sequence_separation = torch.full((oligo, L1, L2), 100, dtype=residue_index.dtype, device=residue_index.device)
        sequence_separation[0] = other_residue_index[:, None, :] - residue_index[:, :, None]  # (B, L, L)
        if nc_cycle:
            sequence_separation[0] = (sequence_separation[0] + L // 2) % L - L // 2

        #
        bin_indices = torch.bucketize(sequence_separation, bin_boundaries).long()  # (B, L, L)
        embeddings = self.embedding(bin_indices)  # (B, L, L, hidden_size)
        return embeddings


# Update MSA with biased self-attention. bias from Pair & Str
class RfAntibodyMsaPairToMsa(nn.Module):
    r"""Update MSA rows using pair-coordinate bias and SE(3) state feedback."""

    def __init__(
        self,
        msa_size=256,
        pair_size=128,
        num_attention_heads=8,
        state_size=16,
        radial_size=64,
        head_size=32,
        dropout=0.15,
        use_global_attention=False,
    ):
        super().__init__()
        self.pair_norm = LayerNorm(pair_size)
        self.rbf_projection = nn.Linear(radial_size, pair_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, msa_size)
        self.row_dropout = AxialDropout(broadcast_dim=1, probability=dropout)
        self.row_attention = AxialMsaRowAttentionWithBias(
            msa_size=msa_size, pair_size=pair_size, num_attention_heads=num_attention_heads, head_size=head_size
        )
        if use_global_attention:
            self.column_attention = AxialMsaColumnGlobalAttention(
                msa_size=msa_size, num_attention_heads=num_attention_heads, head_size=head_size
            )
        else:
            self.column_attention = AxialMsaColumnAttention(
                msa_size=msa_size, num_attention_heads=num_attention_heads, head_size=head_size
            )
        self.transition = AxialTransition(msa_size, 4, dropout=dropout)

        # Do proper initialization
        _initialize_parameters(self)

    def forward(self, msa, pair, radial_features, state, chunk_sizes):
        """
        Inputs:
            - msa: MSA feature (B, N, L, msa_size)
            - pair: Pair feature (B, L, L, pair_size)
            - radial_features: CA-CA distance features calculated from coordinates (B, L, L, radial_size)
            - pair: pair features with shape (B, L, L, pair_size)
            - state: updated node features after SE(3)-Transformer layer (B, L, state_size)
        Output:
            - msa: Updated MSA feature (B, N, L, msa_size)
        """
        B, N, L, _ = msa.shape

        # prepare input bias feature by combining pair & coordinate info
        if chunk_sizes is None:
            effective_chunk_size = L
            msa_row_chunk_size = -1
            token_chunk_size = -1
            msa_column_chunk_size = -1
            msa_transition_chunk_size = -1
        else:
            effective_chunk_size = chunk_sizes["msa_block"]
            msa_row_chunk_size = chunk_sizes["msa_row"]
            token_chunk_size = chunk_sizes["msa_row_token"]
            msa_column_chunk_size = chunk_sizes["msa_column"]
            msa_transition_chunk_size = chunk_sizes["msa_transition"]

        pair_radial_features = torch.zeros_like(pair)
        for i in range((L - 1) // effective_chunk_size + 1):
            rows = torch.arange(i * effective_chunk_size, min((i + 1) * effective_chunk_size, L), device=msa.device)
            pair_rows = pair[:, rows]
            radial_features_i = radial_features[:, rows]
            pair_rows = self.pair_norm(pair_rows)
            pair_rows += self.rbf_projection(radial_features_i)
            pair_radial_features[:, rows] = pair_rows.to(dtype=pair.dtype)
        pair = pair_radial_features

        # update query sequence feature (first sequence in the MSA) with feedbacks (state) from SE3
        state = self.state_norm(state)
        state = self.state_projection(state).reshape(B, 1, L, -1)
        if self.training:
            msa = msa.type_as(state)
            msa = msa.index_add(
                1,
                torch.tensor(
                    [
                        0,
                    ],
                    device=state.device,
                ),
                state,
            )
            msa = msa + self.row_dropout(self.row_attention(msa, pair, msa_row_chunk_size, token_chunk_size))
            msa = msa + self.column_attention(msa, msa_column_chunk_size)
            msa = msa + self.transition(msa, msa_transition_chunk_size)
        else:
            msa.index_add_(
                1,
                torch.tensor(
                    [
                        0,
                    ],
                    device=state.device,
                ),
                state.to(msa.dtype),
            )
            msa += self.row_dropout(self.row_attention(msa, pair, msa_row_chunk_size, token_chunk_size))
            msa += self.column_attention(msa, msa_column_chunk_size)
            msa += self.transition(msa, msa_transition_chunk_size)

        return msa


class RfAntibodyPairToPair(nn.Module):
    r"""Update pair representations with state-gated coordinate features."""

    def __init__(
        self,
        pair_size=128,
        num_attention_heads=4,
        head_size=32,
        state_hidden_size=16,
        radial_size=64,
        state_size=32,
        dropout=0.15,
    ):
        super().__init__()

        self.state_norm = LayerNorm(state_size)
        self.left_projection = nn.Linear(state_size, state_hidden_size)
        self.right_projection = nn.Linear(state_size, state_hidden_size)
        self.gate_projection = nn.Linear(state_hidden_size * state_hidden_size, pair_size)

        self.rbf_projection = nn.Linear(radial_size, pair_size)

        self.row_dropout = AxialDropout(broadcast_dim=1, probability=dropout)
        self.column_dropout = AxialDropout(broadcast_dim=2, probability=dropout)

        self.triangle_multiplication_outgoing = LengthNormalizedTriangleMultiplication(
            pair_size, hidden_size=head_size, direction="outgoing"
        )
        self.triangle_multiplication_incoming = LengthNormalizedTriangleMultiplication(
            pair_size, head_size, direction="incoming"
        )

        self.row_attention = BiasedAxialAttention(pair_size, pair_size, num_attention_heads, head_size, is_row=True)
        self.column_attention = BiasedAxialAttention(pair_size, pair_size, num_attention_heads, head_size, is_row=False)

        self.transition = AxialTransition(pair_size, 2)

        self.pair_size = pair_size

        _initialize_parameters(self)

    def forward(self, pair, radial_features, state, chunk_sizes, crop=-1):
        B, L = pair.shape[:2]

        state = self.state_norm(state)
        left = self.left_projection(state)
        right = self.right_projection(state)

        if chunk_sizes is None:
            effective_chunk_size = L
            triangle_chunk_size = -1
            pair_axial_chunk_size = -1
            pair_transition_chunk_size = -1
        else:
            effective_chunk_size = chunk_sizes["pair_block"]
            triangle_chunk_size = chunk_sizes["triangle"]
            pair_axial_chunk_size = chunk_sizes["pair_axial"]
            pair_transition_chunk_size = chunk_sizes["pair_transition"]
        triangle_chunk = triangle_chunk_size if triangle_chunk_size > 0 else None

        if effective_chunk_size > 0 and effective_chunk_size < L:
            radial_features_out = torch.zeros(
                (B, L, L, self.pair_size), device=radial_features.device, dtype=radial_features.dtype
            )
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(
                    i * effective_chunk_size, min((i + 1) * effective_chunk_size, L), device=pair.device
                )
                for j in range((L - 1) // effective_chunk_size + 1):
                    cols = torch.arange(
                        j * effective_chunk_size, min((j + 1) * effective_chunk_size, L), device=pair.device
                    )
                    chunk_row_count, chunk_column_count = rows.shape[0], cols.shape[0]
                    gate_ij = einsum("bli,bmj->blmij", left[:, rows], right[:, cols]).reshape(
                        B, chunk_row_count, chunk_column_count, -1
                    )
                    gate_ij = torch.sigmoid(self.gate_projection(gate_ij))
                    radial_features_i = self.rbf_projection(radial_features[:, rows[:, None], cols[None, :]])
                    radial_features_out[:, rows[:, None], cols[None, :]] = (radial_features_i * gate_ij).to(
                        radial_features.dtype
                    )
            radial_features = radial_features_out
        else:
            radial_features = self.rbf_projection(radial_features)
            state = self.state_norm(state)
            left = self.left_projection(state)
            right = self.right_projection(state)
            gate = einsum("bli,bmj->blmij", left, right).reshape(B, L, L, -1)
            gate = torch.sigmoid(self.gate_projection(gate))
            radial_features = gate * radial_features

        crop = 2 * (crop // 2)  # make sure even
        if crop > 0 and crop <= L:
            pair = self.subblock(
                lambda x, y: self.row_dropout(self.triangle_multiplication_outgoing(x)), pair, radial_features, crop
            )

            pair = self.subblock(
                lambda x, y: self.row_dropout(self.triangle_multiplication_incoming(x)), pair, radial_features, crop
            )

            pair = self.subblock(lambda x, y: self.row_dropout(self.row_attention(x, y)), pair, radial_features, crop)

            pair = self.subblock(
                lambda x, y: self.column_dropout(self.column_attention(x, y)), pair, radial_features, crop
            )

            pair += self.transition(pair, pair_transition_chunk_size)

        else:
            if self.training:
                pair = pair + self.row_dropout(self.triangle_multiplication_outgoing(pair, chunk_size=triangle_chunk))
                pair = pair + self.row_dropout(self.triangle_multiplication_incoming(pair, chunk_size=triangle_chunk))
                pair = pair + self.row_dropout(self.row_attention(pair, radial_features, pair_axial_chunk_size))
                pair = pair + self.column_dropout(self.column_attention(pair, radial_features, pair_axial_chunk_size))
                pair = pair + self.transition(pair, pair_transition_chunk_size)
            else:
                pair += self.row_dropout(self.triangle_multiplication_outgoing(pair, chunk_size=triangle_chunk))
                pair += self.row_dropout(self.triangle_multiplication_incoming(pair, chunk_size=triangle_chunk))
                pair += self.row_dropout(self.row_attention(pair, radial_features, pair_axial_chunk_size))
                pair += self.column_dropout(self.column_attention(pair, radial_features, pair_axial_chunk_size))
                pair += self.transition(pair, pair_transition_chunk_size)

        return pair

    def subblock(self, operation, pair, radial_features, crop):
        N, L = pair.shape[:2]

        num_blocks = (L - 1) // (crop // 2) + 1
        block_indices = torch.triu_indices(num_blocks, num_blocks, 1, device=pair.device)
        num_crops = block_indices.shape[1]

        accumulated_pair = torch.zeros((N, L * L, pair.shape[-1]), device=pair.device, dtype=pair.dtype)
        accumulated_counts = torch.zeros((N, L * L), device=pair.device, dtype=torch.int)

        for i in range(num_crops):
            # reindex sub-blocks
            column_offset = torch.clamp(
                (1 + block_indices[1, i : (i + 1)]) * (crop // 2) - L, min=0
            )  # account for going past L
            row_offset = torch.zeros_like(column_offset)
            mask = (column_offset > 0) * ((block_indices[0, i] + 1) == block_indices[1, i])
            row_offset[mask] = column_offset[mask]
            pair_rowsndices = torch.zeros((1, crop), dtype=torch.long, device=pair.device)
            pair_rowsndices[:, : (crop // 2)] = (
                torch.arange(crop // 2, dtype=torch.long, device=pair.device)
                + block_indices[0, i : (i + 1), None] * (crop // 2)
                - row_offset[:, None]
            )
            pair_rowsndices[:, (crop // 2) :] = (
                torch.arange(crop // 2, dtype=torch.long, device=pair.device)
                + block_indices[1, i : (i + 1), None] * (crop // 2)
                - column_offset[:, None]
            )

            # do reindexing
            lower_indices, upper_indices = pair_rowsndices[:, :, None], pair_rowsndices[:, None, :]
            cropped_pair = pair[:, lower_indices, upper_indices, :].reshape(-1, crop, crop, pair.shape[-1])
            cropped_radial_features = radial_features[:, lower_indices, upper_indices, :].reshape(
                -1, crop, crop, radial_features.shape[-1]
            )

            # attn
            flat_indices = (lower_indices * L + upper_indices).flatten()
            cropped_pair = operation(cropped_pair, cropped_radial_features)
            cropped_pair = cropped_pair.reshape(N, flat_indices.shape[0], pair.shape[-1])

            # unindex
            accumulated_pair.index_add_(1, flat_indices, cropped_pair)
            accumulated_counts.index_add_(
                1,
                flat_indices,
                torch.ones((N, flat_indices.shape[0]), device=accumulated_counts.device, dtype=torch.int),
            )

        accumulated_pair = accumulated_pair.reshape(N, L, L, -1) / accumulated_counts.reshape(N, L, L, -1)

        for i in range((L - 1) // crop + 1):
            rows = torch.arange(i * crop, min((i + 1) * crop, L), device=pair.device)[:, None]
            for j in range((L - 1) // crop + 1):
                cols = torch.arange(j * crop, min((j + 1) * crop, L), device=pair.device)[None, :]
                pair[:, rows, cols] += accumulated_pair[:, rows, cols]

        return pair


class RfAntibodyMsaToPair(nn.Module):
    r"""Extract an outer-product coevolution signal from the MSA into the pair track."""

    def __init__(self, msa_size=256, pair_size=128, hidden_size=32, dropout=0.15):
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.left_projection = nn.Linear(msa_size, hidden_size)
        self.right_projection = nn.Linear(msa_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size * hidden_size, pair_size)
        self.hidden_size = hidden_size

        _initialize_parameters(self)

    def forward(self, msa, pair, chunk_sizes):
        B, N, L = msa.shape[:3]

        effective_chunk_size = L
        if chunk_sizes is not None:
            effective_chunk_size = chunk_sizes["msa_to_pair"]

        msa = self.msa_norm(msa)

        if effective_chunk_size > 0 and effective_chunk_size < L:
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(
                    i * effective_chunk_size, min((i + 1) * effective_chunk_size, L), device=pair.device
                )
                left = self.left_projection(msa[:, :, rows])
                for j in range((L - 1) // effective_chunk_size + 1):
                    cols = torch.arange(
                        j * effective_chunk_size, min((j + 1) * effective_chunk_size, L), device=pair.device
                    )
                    chunk_row_count, chunk_column_count = rows.shape[0], cols.shape[0]
                    right = self.right_projection(msa[:, :, cols])
                    right = right / float(N)

                    pair_update_ij = einsum("bsli,bsmj->blmij", left, right).reshape(
                        B, chunk_row_count, chunk_column_count, -1
                    )
                    pair_update_ij = self.output_projection(pair_update_ij)
                    pair[:, rows[:, None], cols[None, :]] += pair_update_ij
        else:
            left = self.left_projection(msa)
            right = self.right_projection(msa)
            right = right / float(N)
            pair_update = einsum("bsli,bsmj->blmij", left, right).reshape(B, L, L, -1)
            pair_update = self.output_projection(pair_update)
            pair = pair + pair_update

        return pair


# Module contains classes and functions to generate initial embeddings
class RfAntibodyRelativePositionEncoding(nn.Module):
    # Add relative positional encoding to pair features
    r"""Learned relative residue-position embedding for the pair track."""

    def __init__(self, hidden_size, min_position=-32, max_position=32):
        super().__init__()
        self.min_position = min_position
        self.max_position = max_position
        self.num_position_bins = abs(min_position) + max_position + 1
        self.embedding = nn.Embedding(self.num_position_bins, hidden_size)
        self.output_size = hidden_size

    def forward(self, residue_index, token_chunk_size, nc_cycle=False):
        B, L = residue_index.shape[:2]

        bin_boundaries = torch.arange(self.min_position, self.max_position, device=residue_index.device)

        sequence_separation = torch.full((B, L, L), 100, device=residue_index.device)
        sequence_separation[0] = residue_index[0, None, :] - residue_index[0, :, None]  # (B, L, L)
        if nc_cycle:
            sequence_separation[0] = (sequence_separation[0] + L // 2) % L - L // 2

        # fd reduce memory in inference
        effective_chunk_size = L
        if not self.training and token_chunk_size > 0:
            effective_chunk_size = token_chunk_size

        if effective_chunk_size > 0 and effective_chunk_size < L:
            embeddings = torch.zeros(
                (B, L, L, self.output_size), device=residue_index.device, dtype=self.embedding.weight.dtype
            )
            for i in range((L - 1) // effective_chunk_size + 1):
                rows = torch.arange(
                    i * effective_chunk_size, min((i + 1) * effective_chunk_size, L), device=residue_index.device
                )[:, None]
                for j in range((L - 1) // effective_chunk_size + 1):
                    cols = torch.arange(
                        j * effective_chunk_size, min((j + 1) * effective_chunk_size, L), device=residue_index.device
                    )[None, :]
                    bin_indices = torch.bucketize(sequence_separation[:, rows, cols], bin_boundaries).long()
                    embeddings[:, rows, cols] = self.embedding(bin_indices)
        else:
            bin_indices = torch.bucketize(sequence_separation, bin_boundaries).long()  # (B, L, L)
            embeddings = self.embedding(bin_indices)  # (B, L, L, hidden_size)

        return embeddings


class RfAntibodyMsaEmbedding(nn.Module):
    # Get initial seed MSA embedding
    r"""Embed the seed MSA, query sequence, pair track, and state track."""

    def __init__(
        self,
        msa_size=256,
        pair_size=128,
        state_size=32,
        input_size=None,
        vocab_size=len(TOKENS),
        min_position=-32,
        max_position=32,
        dropout=0.1,
    ):
        super().__init__()
        if input_size is None:
            input_size = 2 * vocab_size + 4
        self.vocab_size = vocab_size
        self.msa_projection = nn.Linear(input_size, msa_size)  # embedding for general MSA
        self.query_embedding = nn.Embedding(
            vocab_size, msa_size
        )  # embedding for query sequence -- used for MSA embedding
        self.pair_left_embedding = nn.Embedding(
            vocab_size, pair_size
        )  # embedding for query sequence -- used for pair embedding
        self.pair_right_embedding = nn.Embedding(
            vocab_size, pair_size
        )  # embedding for query sequence -- used for pair embedding
        self.state_embedding = nn.Embedding(vocab_size, state_size)
        self.relative_position_embedding = RfAntibodyRelativePositionEncoding(
            pair_size, min_position=min_position, max_position=max_position
        )

        self.input_size = input_size
        self.msa_size = msa_size

        _initialize_parameters(self)

    def forward(self, msa, sequence_tokens, residue_index, token_chunk_size, nc_cycle=None):
        # Inputs:
        #   - msa: Input MSA (B, N, L, input_size)
        #   - sequence_tokens: Input Sequence (B, L)
        #   - residue_index: Residue index
        # Outputs:
        #   - msa: Initial MSA embedding (B, N, L, msa_size)
        #   - pair: Initial Pair embedding (B, L, L, pair_size)

        B, N, L = msa.shape[:3]

        # msa embedding
        msa = self.msa_projection(msa)  # (B, N, L, hidden_size) # MSA embedding
        query_features = self.query_embedding(sequence_tokens).unsqueeze(1)  # (B, 1, L, hidden_size) -- query embedding
        msa = msa + query_features.expand(-1, N, -1, -1)  # adding query embedding to MSA

        # pair embedding
        left = self.pair_left_embedding(sequence_tokens)[:, None]  # (B, 1, L, pair_size)
        right = self.pair_right_embedding(sequence_tokens)[:, :, None]  # (B, L, 1, pair_size)
        pair = left + right  # (B, L, L, pair_size)
        pair += self.relative_position_embedding(residue_index, token_chunk_size, nc_cycle)  # add relative position

        # state embedding
        state = self.state_embedding(sequence_tokens)  # .repeat(oligo,1,1)

        return msa, pair, state


class RfAntibodyExtraMsaEmbedding(nn.Module):
    # Get initial seed MSA embedding
    r"""Embed extra MSA rows with a shared query-sequence bias."""

    def __init__(self, msa_size=256, input_size=None, vocab_size=len(TOKENS), dropout=0.1):
        super().__init__()
        if input_size is None:
            input_size = vocab_size + 3
        self.vocab_size = vocab_size
        self.msa_projection = nn.Linear(input_size, msa_size)  # embedding for general MSA
        self.query_embedding = nn.Embedding(vocab_size, msa_size)  # embedding for query sequence

        self.input_size = input_size
        self.msa_size = msa_size

        _initialize_parameters(self)

    def forward(self, msa, sequence_tokens, residue_index, oligo=1):
        # Inputs:
        #   - msa: Input MSA (B, N, L, input_size)
        #   - sequence_tokens: Input Sequence (B, L)
        #   - residue_index: Residue index
        # Outputs:
        #   - msa: Initial MSA embedding (B, N, L, msa_size)

        B, N, L = msa.shape[:3]

        msa = self.msa_projection(msa)  # (B, N, L, hidden_size) # MSA embedding
        sequence_tokens = self.query_embedding(sequence_tokens).unsqueeze(1)
        msa = msa + sequence_tokens.expand(-1, N, -1, -1)  # adding query embedding to MSA

        return msa


def rfantibody_secondary_structure(calpha: Tensor, *, backend: str = "auto") -> Tensor:
    r"""
    Assign P-SEA helix, strand, and loop secondary-structure labels from alpha-carbon coordinates.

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


def rfantibody_residue_token_id(residue_name: str) -> int:
    r"""
    Map a three-letter residue name to its canonical token ID.

    Args:
        residue_name: Three-letter residue name. Case is ignored.

    Returns:
        The index in the canonical vocabulary. ``MAS`` maps to ``<mask>`` and unrecognized names map to ``X``.
    """
    upper = residue_name.upper()
    if upper == "MAS":
        return RFANTIBODY_MASK_TOKEN_ID
    return residue_name_to_token_id(upper)


def _cdist(x: Tensor, y: Tensor) -> Tensor:
    r"""Compute pairwise distances, promoting CPU half/bfloat16 inputs for unsupported kernels."""
    dtype = x.dtype
    if x.device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
        return torch.cdist(x.to(dtype=torch.float32), y.to(dtype=torch.float32)).to(dtype=dtype)
    return torch.cdist(x, y)


def _zero_init(linear: nn.Linear) -> None:
    r"""Zero both the weight and bias of a linear head in place."""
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


def _plddt_expectation(logits: Tensor) -> Tensor:
    r"""Convert per-bin pLDDT logits `[B, num_plddt_bins, L]` into the expected pLDDT value `[B, L]`."""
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


def _interp1d(query: Tensor, grid: Tensor, values: Tensor) -> Tensor:
    r"""Linearly interpolate increasing one-dimensional samples, clamping out-of-range queries to endpoints."""
    index = torch.searchsorted(grid, query, right=True).clamp(1, grid.shape[-1] - 1)
    left = grid[index - 1]
    right = grid[index]
    slope = (values[index] - values[index - 1]) / (right - left)
    interpolated = values[index - 1] + slope * (query - left)
    interpolated = torch.where(query <= grid[0], values[0], interpolated)
    return torch.where(query >= grid[-1], values[-1], interpolated)


def _apply_rigid_transform(points: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    r"""Apply a rigid transform while preserving ``NestedTensor`` layout and autograd."""
    if not any(isinstance(value, NestedTensor) for value in (points, rotation, translation)):
        return apply_rigid_transform(points, rotation, translation)
    reference = next(value for value in (points, rotation, translation) if isinstance(value, NestedTensor))
    if not isinstance(points, NestedTensor):
        result = apply_rigid_transform(points, rotation.values(), translation.values())
        return reference.packed_with_static_tail(result)
    result = apply_rigid_transform(points.values(), rotation.values(), translation.values())
    return reference.packed_with_static_tail(result)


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


def _radial_basis(distances: Tensor) -> Tensor:
    r"""Expand pairwise distances over the 36-bin RoseTTAFold radial basis spanning ``[0, 20]`` angstroms."""
    return radial_basis(distances, num_bins=36, lower_bound=0.0, upper_bound=20.0)


def _backbone_ca_radial_features(coordinates: Tensor) -> Tensor:
    r"""Return 36 continuous Gaussian features of backbone CA-CA distances across ``[0, 20]`` angstroms."""
    if isinstance(coordinates, NestedTensor):
        ca = coordinates[..., 1, :]
        return _radial_basis(_cdist(ca, ca))
    return _radial_basis(_cdist(coordinates[:, :, 1], coordinates[:, :, 1]))


@cache
def _protein_geometry() -> _RfAntibodyProteinGeometry:
    r"""Build rigid-group geometry and torsion tables for source residue rows."""
    profile = chemistry_profile
    num_rows = len(profile.aa2long)
    num_atoms = len(profile.aa2long[0])
    base_indices = torch.zeros((num_rows, num_atoms), dtype=torch.long, device="cpu")
    torsion_indices = torch.zeros((num_rows, 4, 4), dtype=torch.long, device="cpu")
    torsion_can_flip = torch.zeros((num_rows, 10), dtype=torch.bool, device="cpu")
    base_coordinates = torch.ones((num_rows, num_atoms, 4), device="cpu")
    base_transforms = torch.eye(4, device="cpu").repeat(num_rows, 7, 1, 1)
    reference_angles = torch.ones((num_rows, 3, 2), device="cpu")
    x_axis = base_coordinates.new_tensor([1.0, 0.0, 0.0])
    for row, atom_names in enumerate(profile.aa2long):
        positions = base_coordinates[row, :, :3]
        for name, base, coords in profile.ideal_coords[row]:
            index = atom_names.index(name)
            base_indices[row, index] = int(cast(int, base))
            positions[index] = positions.new_tensor(coords)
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
    return _RfAntibodyProteinGeometry(
        base_indices, base_transforms, base_coordinates, torsion_indices, torsion_can_flip, reference_angles
    )


def _initial_coordinates(template_coordinates: Tensor) -> Tensor:
    r"""Fill missing template coordinates using the ideal residue frame placed near the nearest observed CA."""
    B, T, num_residues = template_coordinates.shape[:3]
    init = (
        _INITIAL_COORDINATES.to(device=template_coordinates.device, dtype=template_coordinates.dtype)
        .reshape(1, 1, 1, 27, 3)
        .repeat(B, T, num_residues, 1, 1)
    )
    if torch.isnan(template_coordinates).all():
        return init
    missing = torch.isnan(template_coordinates[:, :, :, :3]).any(dim=-1).any(dim=-1)
    center_ca = weighted_mean(
        template_coordinates[:, :, :, 1].movedim(-2, -1), (~missing).unsqueeze(-2), backend="eager"
    )
    # Empty templates keep the ideal frame; they have no observed centroid.
    center_ca = torch.where((~missing).any(dim=-1, keepdim=True), center_ca, torch.zeros_like(center_ca))
    centered_coordinates = template_coordinates - center_ca.reshape(B, T, 1, 1, 3)
    for batch_index in range(B):
        for template_index in range(T):
            if missing[batch_index, template_index].all():
                continue
            existing = torch.where(~missing[batch_index, template_index])[0]
            nearest = torch.argmin(
                (torch.arange(num_residues, device=template_coordinates.device)[:, None] - existing[None]).abs(), dim=-1
            )
            gather_indices = torch.gather(existing, 0, nearest)
            offset = torch.gather(
                centered_coordinates[batch_index, template_index, :, 1],
                0,
                gather_indices[:, None].expand(-1, 3),
            )
            init[batch_index, template_index] += offset.reshape(num_residues, 1, 3)
    return torch.where(missing.reshape(B, T, num_residues, 1, 1), init, centered_coordinates)


def _sequence_separation_dense(residue_index: Tensor, cyclic: Tensor | None = None) -> Tensor:
    r"""Build signed sequence-neighbor edge features on dense residue indices."""
    sequence_separation = residue_index[:, None, :] - residue_index[:, :, None]
    neighbor_features = torch.where(
        torch.abs(sequence_separation) > 1, torch.zeros_like(sequence_separation), sequence_separation
    )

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
        neighbor_features = torch.where(forward_closure, torch.ones_like(neighbor_features), neighbor_features)
        neighbor_features = torch.where(reverse_closure, -torch.ones_like(neighbor_features), neighbor_features)
    return neighbor_features.unsqueeze(-1)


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
        neighbor_features = torch.where(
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
            neighbor_features = torch.where(forward_closure, torch.ones_like(neighbor_features), neighbor_features)
            neighbor_features = torch.where(reverse_closure, -torch.ones_like(neighbor_features), neighbor_features)
        return residue_index.packed_with_square_lengths(neighbor_features.unsqueeze(-1), lengths)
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
    max_distance: float = _PAIR_MAX_DISTANCE,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Convert N/CA/C backbone coordinates into pairwise CB distance and orientation geometry."""
    if coordinate_mask is None:
        coordinate_mask = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
    coordinates = project_model_coordinates(coordinates, coordinate_mask, feature="RFantibody backbone geometry")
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


def _template_pair_features(
    template_coordinates: Tensor,
    *,
    coordinate_mask: Tensor | None = None,
    min_distance: float = _PAIR_MIN_DISTANCE,
    max_distance: float = _PAIR_MAX_DISTANCE,
    num_distance_bins: int = _NUM_PAIR_DISTANCE_BINS,
    backend: str = "auto",
) -> Tensor:
    r"""Build template pairwise distance, orientation, and validity features from template backbones."""
    if coordinate_mask is None:
        coordinate_mask = torch.ones_like(template_coordinates[..., 0], dtype=torch.bool)
    if isinstance(template_coordinates, NestedTensor):
        pair_geometry, mask = _backbone_pair_geometry(
            template_coordinates[..., :3, :],
            coordinate_mask=coordinate_mask[..., :3],
            max_distance=max_distance,
            backend=backend,
        )
        mask = mask.unsqueeze(-1)
        distance = _distance_one_hot(
            pair_geometry[..., 0],
            min_distance=min_distance,
            max_distance=max_distance,
            num_distance_bins=num_distance_bins,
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
    batch_size, num_templates = template_coordinates.shape[:2]
    pair_geometry, mask = _backbone_pair_geometry(
        flatten_batch(template_coordinates[..., :3, :]),
        coordinate_mask=flatten_batch(coordinate_mask[..., :3]),
        max_distance=max_distance,
        backend=backend,
    )
    pair_geometry = pair_geometry.unflatten(0, (batch_size, num_templates))
    mask = mask.unflatten(0, (batch_size, num_templates)).unsqueeze(-1)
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
    return torch.nan_to_num(template_pair_features, nan=0.0)


def _torsion_features(
    coordinates: Tensor,
    sequence: Tensor,
    atom_mask: Tensor,
    residue_index: Tensor | None = None,
    chain_index: Tensor | None = None,
    *,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Compute backbone and sidechain ``(cos, sin)`` torsion features and validity masks."""
    if isinstance(coordinates, NestedTensor):
        coordinate_values = coordinates.values()
        batch_indices = coordinates.packed_batch_indices(device=coordinate_values.device, dtype=torch.long)
        offsets = coordinates.packed_offsets(device=coordinate_values.device, dtype=torch.long)
        positions = torch.arange(coordinate_values.shape[0], device=coordinate_values.device) - offsets.index_select(
            0, batch_indices
        )

        def packed_field(field: Tensor | None) -> Tensor | None:
            if field is None:
                return None
            if isinstance(field, NestedTensor):
                return field.values().to(device=coordinate_values.device)
            field = field.to(device=coordinate_values.device)
            if (
                field.ndim >= 2
                and field.shape[0] == int(coordinates.shape[0])
                and field.shape[1] == int(coordinates.shape[1])
            ):
                return field[batch_indices, positions]
            if field.ndim == 1 and field.shape[0] == coordinate_values.shape[0]:
                return field
            if field.ndim == 1 and field.shape[0] == int(coordinates.shape[1]):
                return field.index_select(0, positions)
            return field.expand(coordinate_values.shape[0])

        sequence_values = cast(Tensor, packed_field(sequence)).long()
        atom_mask_values = cast(Tensor, packed_field(atom_mask)).bool()
        residue_index_values = packed_field(residue_index)
        chain_index_values = packed_field(chain_index)
        if chain_index_values is None:
            boundary_chain = batch_indices
        else:
            chain_index_values = chain_index_values.long()
            chain_min = int(chain_index_values.min()) if chain_index_values.numel() else 0
            chain_range = int(chain_index_values.max()) - chain_min if chain_index_values.numel() else 0
            boundary_chain = batch_indices * (chain_range + 1) + (chain_index_values - chain_min)
        dense_features, dense_mask = _torsion_features(
            coordinate_values.unsqueeze(0),
            sequence_values.unsqueeze(0),
            atom_mask_values.unsqueeze(0),
            None if residue_index_values is None else residue_index_values.unsqueeze(0),
            boundary_chain.unsqueeze(0),
            backend=backend,
        )
        return (
            coordinates.packed_with_static_tail(dense_features.squeeze(0)),
            coordinates.packed_with_static_tail(dense_mask.squeeze(0)),
        )
    sequence = sequence.long().reshape_as(coordinates[..., 0, 0])
    atom_mask = atom_mask.bool()
    coordinates = project_model_coordinates(coordinates, atom_mask, feature="RFantibody torsion coordinates")

    def normalize(value: Tensor) -> Tensor:
        r"""Normalize vectors using a smoothed Euclidean norm."""
        return value / smoothed_vector_norm(value, eps=1e-8, keepdim=True, backend=backend)

    def angle_pair(left: Tensor, right: Tensor) -> Tensor:
        r"""Encode the planar angle between two direction vectors as ``(cos, sin)``."""
        left = normalize(left)
        right = normalize(right)
        cosine = torch.clamp((left * right).sum(dim=-1), -1, 1)
        sine = torch.sqrt(1 - cosine.square() + 1e-8)
        return torch.stack((cosine, sine), dim=-1)

    def dihedral_pair(a: Tensor, b: Tensor, c: Tensor, d: Tensor, valid: Tensor) -> Tensor:
        r"""Encode valid four-atom dihedral angles as ``(cos, sin)`` pairs."""
        # Four coincident atoms are an undefined torsion and give the identity rotation ``(1, 0)``,
        # the same value the trailing ``nan_to_num`` assigns to an absent side chain spelled ``nan``.
        # Do not backpropagate through absent atoms or undefined chemical torsions.
        points = torch.stack((a, b, c, d), dim=-2)
        points = torch.where(
            valid[..., None, None],
            points,
            points.new_tensor(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0))),
        )
        angle = dihedral_angle(*points.unbind(dim=-2), backend=backend)
        return torch.where(
            valid[..., None],
            torch.stack((angle.cos(), angle.sin()), dim=-1),
            angle.new_tensor((1.0, 0.0)),
        )

    translation = coordinates[..., 1, :]
    backbone_mask = atom_mask[..., :3].all(dim=-1)
    backbone_mask &= (
        torch.linalg.vector_norm(
            torch.cross(
                coordinates[..., 2, :] - coordinates[..., 1, :],
                coordinates[..., 0, :] - coordinates[..., 1, :],
                dim=-1,
            ),
            dim=-1,
        )
        > 0
    )
    frame_coordinates = torch.where(
        backbone_mask[..., None, None],
        coordinates[..., :3, :],
        coordinates.new_tensor(((-0.5272, 1.3593, 0.0), (0.0, 0.0, 0.0), (1.5233, 0.0, 0.0))),
    )
    rotation = rotation_from_two_vectors(
        frame_coordinates[..., 2, :] - frame_coordinates[..., 1, :],
        frame_coordinates[..., 0, :] - frame_coordinates[..., 1, :],
        backend=backend,
    )
    ideal_nitrogen = coordinates.new_tensor((-0.5272, 1.3593, 0.0))
    ideal_carbon = coordinates.new_tensor((1.5233, 0.0, 0.0))
    coordinates = torch.cat(
        (
            (torch.einsum("...ij,j->...i", rotation, ideal_nitrogen) + translation).unsqueeze(-2),
            translation.unsqueeze(-2),
            (torch.einsum("...ij,j->...i", rotation, ideal_carbon) + translation).unsqueeze(-2),
            coordinates[..., 3:, :],
        ),
        dim=-2,
    )
    atom_mask = atom_mask.clone()
    atom_mask[..., 0] &= backbone_mask
    atom_mask[..., 2] &= backbone_mask

    mask = torch.zeros_like(backbone_mask.unsqueeze(-1).expand(-1, -1, 10))
    features = torch.zeros_like(mask.unsqueeze(-1).expand(-1, -1, -1, 2), dtype=coordinates.dtype)
    features[:, 0, 1, 0] = 1
    features[:, -1, 0, 0] = 1
    if coordinates.shape[1] > 1:
        connected = backbone_mask[:, :-1] & backbone_mask[:, 1:]
        if residue_index is not None:
            connected &= residue_index[:, 1:] - residue_index[:, :-1] == 1
        if chain_index is not None:
            connected &= chain_index[:, 1:] == chain_index[:, :-1]
        mask[:, :-1, 0] = connected
        mask[:, 1:, 1] = connected
        features[:, :-1, 0] = dihedral_pair(
            coordinates[:, :-1, 1],
            coordinates[:, :-1, 2],
            coordinates[:, 1:, 0],
            coordinates[:, 1:, 1],
            connected,
        )
        features[:, 1:, 1] = dihedral_pair(
            coordinates[:, :-1, 2],
            coordinates[:, 1:, 0],
            coordinates[:, 1:, 1],
            coordinates[:, 1:, 2],
            connected,
        )
    psi_mask = backbone_mask & atom_mask[:, :, 3]
    mask[:, :, 2] = psi_mask
    features[:, :, 2] = torch.where(
        psi_mask[..., None],
        -dihedral_pair(
            coordinates[:, :, 0], coordinates[:, :, 1], coordinates[:, :, 2], coordinates[:, :, 3], psi_mask
        ),
        features.new_tensor((1.0, 0.0)),
    )

    for residue_type_index, chi_atom_names in enumerate(_CHI_ATOM_NAMES):
        residue_type_positions = sequence == residue_type_index
        atom_names = RFANTIBODY_ATOM14_NAMES[residue_type_index]
        for chi_index, chi_atom_group in enumerate(chi_atom_names):
            if chi_atom_group is None:
                continue
            atom_indices = tuple(atom_names.index(atom_name) for atom_name in chi_atom_group)
            chi_mask = residue_type_positions & atom_mask[:, :, atom_indices].all(dim=-1)
            a, b, c, d = (coordinates[:, :, atom_index] for atom_index in atom_indices)
            chi = dihedral_pair(a, b, c, d, chi_mask)
            features[:, :, 3 + chi_index] = torch.where(
                residue_type_positions[..., None], chi, features[:, :, 3 + chi_index]
            )
            mask[:, :, 3 + chi_index] |= chi_mask
    for residue_type_index, chi_index, atom_indices in (
        (_atom14_residue_row("CYS"), 1, (1, 4, 5, 18)),
        (_atom14_residue_row("HIS"), 2, (7, 8, 19, 9)),
        (_atom14_residue_row("PRO"), 2, (4, 5, 6, 19)),
        (_atom14_residue_row("SER"), 1, (1, 4, 5, 15)),
        (_atom14_residue_row("THR"), 1, (1, 4, 5, 15)),
        (_atom14_residue_row("TYR"), 2, (8, 10, 11, 22)),
    ):
        residue_type_positions = sequence == residue_type_index
        chi_mask = residue_type_positions & atom_mask[:, :, atom_indices].all(dim=-1)
        a, b, c, d = (coordinates[:, :, atom_index] for atom_index in atom_indices)
        chi = dihedral_pair(a, b, c, d, chi_mask)
        features[:, :, 3 + chi_index] = torch.where(
            residue_type_positions[..., None], chi, features[:, :, 3 + chi_index]
        )
        mask[:, :, 3 + chi_index] |= chi_mask

    _, _, reference_coordinates = _RF_ATOM14_KINEMATICS
    reference_coordinates = reference_coordinates.to(device=coordinates.device, dtype=coordinates.dtype)
    reference_nc = 0.5 * (reference_coordinates[:, 0, :3] + reference_coordinates[:, 2, :3])
    reference_ca = reference_coordinates[:, 1, :3]
    reference_cb = reference_coordinates[:, 4, :3]
    reference_cg = reference_coordinates[:, 5, :3]
    reference_cb_bend = angle_pair(reference_cb - reference_ca, reference_nc - reference_ca)
    reference_nc_projection = reference_coordinates[:, 2, :3] - reference_coordinates[:, 0, :3]
    reference_nc_projection = reference_nc_projection - (
        (reference_nc_projection * reference_nc).sum(dim=-1, keepdim=True)
        / reference_nc.square().sum(dim=-1, keepdim=True)
        * reference_nc
    )
    reference_cb_twist = angle_pair(reference_cb - reference_ca, reference_nc_projection)
    reference_cg_bend = angle_pair(reference_cg, reference_coordinates.new_tensor((-1.0, 0.0, 0.0)))

    nc = 0.5 * (coordinates[:, :, 0] + coordinates[:, :, 2])
    ca = coordinates[:, :, 1]
    cb = coordinates[:, :, 4]
    cb_bend = angle_pair(cb - ca, nc - ca)
    nc_axis = nc - ca
    nc_projection = coordinates[:, :, 2] - coordinates[:, :, 0]
    nc_projection = nc_projection - (
        (nc_projection * nc_axis).sum(dim=-1, keepdim=True)
        / nc_axis.square().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        * nc_axis
    )
    cb_twist = angle_pair(cb - ca, nc_projection)
    cg_bend = angle_pair(coordinates[:, :, 5] - cb, ca - cb)
    for index, (observed, reference) in enumerate(
        (
            (cb_bend, reference_cb_bend),
            (cb_twist, reference_cb_twist),
            (cg_bend, reference_cg_bend),
        ),
        start=7,
    ):
        expected = reference[sequence]
        features[:, :, index] = torch.stack(
            (
                (observed * expected).sum(dim=-1),
                observed[..., 0] * expected[..., 1] - observed[..., 1] * expected[..., 0],
            ),
            dim=-1,
        )

    glycine = _atom14_residue_row("GLY")
    mask[:, :, 7] = (sequence != glycine) & atom_mask[:, :, (0, 1, 2, 4)].all(dim=-1)
    mask[:, :, 8] = mask[:, :, 7]
    mask[:, :, 9] = (
        (sequence != glycine)
        & (sequence != _atom14_residue_row("ALA"))
        & (sequence != _atom14_residue_row("UNK"))
        & (sequence != _MASK_ATOM14_ROW)
        & atom_mask[:, :, (1, 4, 5)].all(dim=-1)
    )
    features = torch.cat(
        (
            features[..., :7, :],
            torch.where(
                mask[..., 7:, None],
                features[..., 7:, :],
                features.new_tensor((1.0, 0.0)),
            ),
        ),
        dim=-2,
    )
    features = torch.stack(
        (
            torch.nan_to_num(features[..., 0], nan=1.0),
            torch.nan_to_num(features[..., 1], nan=0.0),
        ),
        dim=-1,
    )
    return features, mask


def _template_torsion_features(
    template_coordinates: Tensor,
    sequence: Tensor,
    atom_mask: Tensor,
    residue_index: Tensor | None = None,
    chain_index: Tensor | None = None,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Build flattened template torsion features and validity masks across templates."""
    if isinstance(template_coordinates, NestedTensor):
        torsions, torsion_mask = _torsion_features(
            template_coordinates,
            sequence,
            atom_mask,
            residue_index,
            chain_index,
            backend=backend,
        )
        torsion_mask_values = torsion_mask.values().unsqueeze(-1).to(dtype=torsions.dtype)
        combined = torch.cat((torsions.values(), torsion_mask_values), dim=-1).flatten(-2)
        return template_coordinates.packed_with_static_tail(combined)
    batch_size, num_templates = template_coordinates.shape[:2]
    flat_sequence = flatten_batch(sequence) if sequence.ndim == 3 else repeat_batch(sequence, num_templates)
    torsions, torsion_mask = _torsion_features(
        flatten_batch(template_coordinates),
        flat_sequence,
        flatten_batch(atom_mask),
        None if residue_index is None else repeat_batch(residue_index, num_templates),
        None if chain_index is None else repeat_batch(chain_index, num_templates),
        backend=backend,
    )
    torsions = torsions.unflatten(0, (batch_size, num_templates))
    torsion_mask = torsion_mask.unflatten(0, (batch_size, num_templates)).unsqueeze(-1).to(dtype=torsions.dtype)
    return torch.cat((torsions, torsion_mask), dim=-1).flatten(-2)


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
    diffuser: RfAntibodyPoseDiffuser,
    diffusion_mask: Tensor,
    *,
    noise_scale: float = 1.0,
    backend: str = "auto",
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Update backbone frames one reverse IGSO(3) step from ``noisy_coordinates`` toward predicted ``x_0``."""
    rotations_0 = rotation_from_two_vectors(
        predicted_coordinates[None, :, 2] - predicted_coordinates[None, :, 1],
        predicted_coordinates[None, :, 0] - predicted_coordinates[None, :, 1],
        backend=backend,
    )
    noisy_alpha_carbon = noisy_coordinates[None, :, 1]
    rotations_t = rotation_from_two_vectors(
        noisy_coordinates[None, :, 2] - noisy_alpha_carbon,
        noisy_coordinates[None, :, 0] - noisy_alpha_carbon,
        backend=backend,
    )
    device = noisy_coordinates.device
    svd_dtype = torch.promote_types(noisy_coordinates.dtype, torch.float32)
    with torch.autocast(device_type=device.type, enabled=False):
        # ``Rotation.from_matrix(...).as_matrix()`` in pure torch: project the near-orthonormal frames
        # onto the nearest proper rotation in at least float32.
        projected_predicted_rotations = so3_project_to_rotation(rotations_0.squeeze(0).to(dtype=svd_dtype))
        projected_noisy_rotations = so3_project_to_rotation(rotations_t.squeeze(0).to(dtype=svd_dtype))
        num_residues = projected_noisy_rotations.shape[0]
        diffusion_mask = diffusion_mask.to(device=device).bool()
        mobile = ~diffusion_mask
        transitions = torch.eye(3, dtype=svd_dtype, device=device).expand(num_residues, 3, 3).clone()
        if bool(mobile.any()):
            transitions[mobile] = diffuser.rotation_diffuser.reverse_sample_vectorized(
                projected_noisy_rotations[mobile],
                projected_predicted_rotations[mobile],
                t,
                noise_level=noise_scale,
                return_perturb=True,
                generator=generator,
            ).to(dtype=svd_dtype)
        transitions = transitions[:, None]
        noisy_alpha_carbon = noisy_alpha_carbon.squeeze(0).to(dtype=svd_dtype)
        noisy_backbone = noisy_coordinates[:, :3].to(dtype=svd_dtype)
        next_coordinates = (
            torch.einsum("lrij,laj->lrai", transitions, noisy_backbone - noisy_alpha_carbon[:, None])
            + noisy_alpha_carbon[:, None, None]
        ).squeeze(1)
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
    scaled_predicted_coordinates = predicted_coordinates * coordinate_scale
    scaled_noisy_coordinates = noisy_coordinates * coordinate_scale
    mu, sigma = ddpm_posterior(
        scaled_noisy_coordinates[:, 1],
        scaled_predicted_coordinates[:, 1],
        t,
        beta_schedule,
        alpha_bar_schedule,
        eps=1e-6,
    )
    standard_deviation = torch.sqrt(sigma) * noise_scale**0.5
    sampled = mu + draw_normal(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator) * standard_deviation
    delta = sampled - scaled_noisy_coordinates[:, 1]
    delta[diffusion_mask.to(device=delta.device).bool()] = 0
    next_coordinates = scaled_noisy_coordinates + delta[:, None]
    return next_coordinates / coordinate_scale, delta / coordinate_scale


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


def _rotation_about_axis(angle_pairs: Tensor, axis: Tensor) -> Tensor:
    r"""Build homogeneous Rodrigues rotation matrices from raw ``(cos, sin)`` pairs and rotation axes."""
    angle_pair = torch.where(
        angle_pairs.abs().amax(dim=-1, keepdim=True) != 0, angle_pairs, angle_pairs.new_tensor((1.0, 0.0))
    )
    angle_pair = angle_pair / angle_pair.detach().abs().amax(dim=-1, keepdim=True)
    angle_pair = angle_pair / torch.linalg.vector_norm(angle_pair, dim=-1, keepdim=True)
    axis_present = axis.abs().amax(dim=-1, keepdim=True) != 0
    unit_axis = torch.where(axis_present, axis, axis.new_tensor((1.0, 0.0, 0.0)))
    unit_axis = unit_axis / unit_axis.detach().abs().amax(dim=-1, keepdim=True)
    unit_axis = unit_axis / torch.linalg.vector_norm(unit_axis, dim=-1, keepdim=True)
    angle_pair = torch.where(axis_present, angle_pair, angle_pair.new_tensor((1.0, 0.0)))
    cos_theta, sin_theta = angle_pair.unbind(dim=-1)
    axis_x, axis_y, axis_z = unit_axis.unbind(dim=-1)

    batch_size, num_residues = angle_pairs.shape[:2]
    rotations = torch.eye(4, device=angle_pairs.device, dtype=angle_pairs.dtype).repeat(batch_size, num_residues, 1, 1)
    one_minus_cos = 1 - cos_theta
    rotations[:, :, 0, 0] = cos_theta + axis_x * axis_x * one_minus_cos
    rotations[:, :, 0, 1] = axis_x * axis_y * one_minus_cos - axis_z * sin_theta
    rotations[:, :, 0, 2] = axis_x * axis_z * one_minus_cos + axis_y * sin_theta
    rotations[:, :, 1, 0] = axis_x * axis_y * one_minus_cos + axis_z * sin_theta
    rotations[:, :, 1, 1] = cos_theta + axis_y * axis_y * one_minus_cos
    rotations[:, :, 1, 2] = axis_y * axis_z * one_minus_cos - axis_x * sin_theta
    rotations[:, :, 2, 0] = axis_x * axis_z * one_minus_cos - axis_y * sin_theta
    rotations[:, :, 2, 1] = axis_y * axis_z * one_minus_cos + axis_x * sin_theta
    rotations[:, :, 2, 2] = cos_theta + axis_z * axis_z * one_minus_cos
    return rotations


def _apply_rfantibody_symmetry(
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
    rows = residue_index.to(device=coordinates.device)
    rotations = rotation.to(device=coordinates.device, dtype=coordinates.dtype)
    base_coordinates = coordinates[rows[0]]
    projected = torch.einsum("maj,ukj->umak", base_coordinates, rotations)
    if recenter and bool(radial_mask.any()):
        centers = projected[:, :, 1].mean(dim=1)
        offsets = radial_axis.to(device=coordinates.device, dtype=coordinates.dtype) * radius_angstrom
        projected = (
            projected
            - centers[:, None, None]
            + torch.where(
                radial_mask.to(device=coordinates.device)[:, None],
                offsets,
                torch.zeros_like(offsets),
            )[:, None, None]
        )
    output_coordinates = coordinates.clone()
    output_coordinates[rows.reshape(-1)] = projected.reshape(-1, *coordinates.shape[1:])
    output_sequence = residue_type_features.clone()
    output_sequence[rows.reshape(-1)] = residue_type_features[rows[0]].repeat(rows.shape[0], 1)
    return output_coordinates, output_sequence


def _symmetry_residue_index(residue_index: Tensor, symmetry_rows: Tensor) -> Tensor:
    r"""Offset residue indices across symmetric copies so distinct units never share sequence neighbors."""
    result = residue_index.clone()
    rows = symmetry_rows.to(device=result.device)
    offsets = torch.arange(1, rows.shape[0] + 1, device=result.device, dtype=result.dtype) * result.shape[-1]
    result[:, rows.reshape(-1)] += offsets[:, None].expand_as(rows).reshape(-1)
    return result


def _has_rfantibody_potentials(potentials: RfAntibodyPotentialInput) -> bool:
    r"""Return whether any geometric-guidance potential terms are populated."""
    return any(
        value.numel()
        for value in (
            potentials.coordination_center,
            potentials.radius_threshold,
            potentials.substrate_parameters,
        )
    )


def _rfantibody_potential_points(
    potentials: RfAntibodyPotentialInput,
    coordinates: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Resolve internal atom14 sites and frame-anchored external points for potential evaluation."""
    flat_coordinates = coordinates.reshape(-1, 3)
    atom_index = potentials.point_atom_index.to(device=coordinates.device)
    points = potentials.point_local_coordinates.to(
        device=coordinates.device,
        dtype=coordinates.dtype,
    ).clone()
    internal = atom_index >= 0
    if bool(internal.any()):
        points[internal] = flat_coordinates[atom_index[internal]]
    external = ~internal
    if bool(external.any()):
        frame_index = potentials.frame_atom_index.to(device=coordinates.device)
        frame_coordinates = flat_coordinates[frame_index]
        center = frame_coordinates[1]
        rotation = rotation_from_two_vectors(
            frame_coordinates[2] - center, frame_coordinates[0] - center, eps=0, backend=backend
        )
        points[external] = (
            torch.einsum(
                "pi,ji->pj",
                points[external],
                rotation,
            )
            + center
        )
    return points


def _rfantibody_potential(
    potentials: RfAntibodyPotentialInput,
    coordinates: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Evaluate the weighted sum of coordination, radial, and substrate guidance potentials."""
    points = _rfantibody_potential_points(potentials, coordinates, backend=backend)
    potential = coordinates.new_zeros(())

    coordination_ptr = potentials.coordination_ptr.tolist()
    coordination_points = potentials.coordination_point_index.to(device=coordinates.device)
    for index in range(potentials.coordination_center.numel()):
        left = points[coordination_points[coordination_ptr[2 * index] : coordination_ptr[2 * index + 1]]]
        right = points[coordination_points[coordination_ptr[2 * index + 1] : coordination_ptr[2 * index + 2]]]
        value = smooth_coordination_potential(
            _cdist(left, right),
            float(potentials.coordination_center[index]),
            float(potentials.coordination_scale[index]),
        )
        potential = potential + float(potentials.coordination_weight[index]) * value

    radius_ptr = potentials.radius_ptr.tolist()
    radius_points = potentials.radius_point_index.to(device=coordinates.device)
    for index in range(potentials.radius_threshold.numel()):
        selected = points[radius_points[radius_ptr[index] : radius_ptr[index + 1]]]
        value = flat_bottom_radial_potential(
            selected,
            float(potentials.radius_threshold[index]),
        )
        potential = potential - float(potentials.radius_weight[index]) * value

    substrate_ptr = potentials.substrate_ptr.tolist()
    substrate_points = potentials.substrate_point_index.to(device=coordinates.device)
    for index in range(potentials.substrate_parameters.shape[0]):
        residues = points[substrate_points[substrate_ptr[2 * index] : substrate_ptr[2 * index + 1]]]
        substrate = points[substrate_points[substrate_ptr[2 * index + 1] : substrate_ptr[2 * index + 2]]]
        center, scale, attraction, repulsion, cutoff, weight = (
            potentials.substrate_parameters[index].to(coordinates).unbind()
        )
        value = substrate_interaction_potential(
            residues,
            substrate,
            center=float(center),
            scale=float(scale),
            attraction_strength=float(attraction),
            repulsion_slope=float(repulsion),
            repulsion_cutoff=float(cutoff),
            nearest_only_repulsion=bool(potentials.substrate_nearest_only[index]),
        )
        potential = potential + float(weight) * value
    return potential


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


def _build_rfantibody_ideal_atom14_coordinates() -> tuple[
    tuple[tuple[str, int, tuple[float, float, float]], ...],
    ...,
]:
    r"""Build atom14 ideal coordinates from the shared all-atom chemistry table in residue-name order."""
    rows: list[tuple[tuple[str, int, tuple[float, float, float]], ...]] = []
    for residue_index, atom_names in enumerate(RFANTIBODY_ATOM14_NAMES):
        by_name: dict[str, tuple[int, tuple[float, float, float]]] = {
            str(cast(str, atom)).strip(): (
                int(cast(int, frame)),
                cast(tuple[float, float, float], tuple(cast(tuple[float, ...], position))),
            )
            for atom, frame, position in chemistry_profile.ideal_coords[residue_index]
        }
        rows.append(tuple((name, *by_name[name]) for name in atom_names if name is not None and name in by_name))
    return tuple(rows)


def _rfantibody_templating(
    scheme: str,
    *,
    timestep_fraction: Tensor,
    target_mask: Tensor | None,
    loop_mask: Tensor | None,
    template_single_features: Tensor,
    template_pair_features: Tensor,
    template_coordinates: Tensor,
    template_coordinate_mask: Tensor,
    interchain_mask: Tensor | None,
    self_conditioned: bool,
    template_pair_feature_size: int,
    hotspot_mask: Tensor | None = None,
    template_single_feature_size: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Apply the upstream antibody template masking scheme to single, pair, and coordinate features."""
    valid = {
        "single_T",
        "single_T_better_confidence",
        "no_T",
        "fixed_dock",
        "noSeq_onlyT",
        "single_T_correct_selfcond",
        "noSeq_single_T_correct_selfcond",
        "selfcond_emb",
    }
    if scheme not in valid:
        fail("model_capacity", RequestRef("t_scheme", scheme))
    if isinstance(template_single_features, NestedTensor):
        return _rfantibody_templating_nested(
            scheme,
            timestep_fraction=timestep_fraction,
            target_mask=target_mask,
            loop_mask=loop_mask,
            template_single_features=template_single_features,
            template_pair_features=cast(NestedTensor, template_pair_features),
            template_coordinates=cast(NestedTensor, template_coordinates),
            template_coordinate_mask=template_coordinate_mask,
            interchain_mask=interchain_mask,
            template_pair_feature_size=template_pair_feature_size,
            hotspot_mask=hotspot_mask,
            template_single_feature_size=template_single_feature_size,
        )
    if target_mask is None:
        target_mask = torch.zeros_like(
            loop_mask if loop_mask is not None else template_single_features[..., 0], dtype=torch.bool
        )
    single = template_single_features.clone()
    pair = template_pair_features.clone()
    single_lead = single.shape[:-2]  # (..., 1) -> leading dims before N

    def feature_vector(value: Tensor) -> Tensor:
        value = value.bool()
        vector = value
        if vector.ndim == 1:
            return vector.reshape(*((1,) * len(single_lead)), vector.shape[-1])
        if vector.ndim == 2 and len(single_lead) == 2:
            if vector.shape[0] == single_lead[0]:
                return vector[:, None, :]
            if vector.shape[0] == single_lead[1]:
                return vector[None, :, :]
        return vector

    target = feature_vector(target_mask)
    loop = feature_vector(loop_mask if loop_mask is not None else torch.zeros_like(target_mask))
    has_target = bool(target.any())
    confidence_base = timestep_fraction.to(device=single.device, dtype=single.dtype)
    if confidence_base.ndim == 1:
        confidence_base = confidence_base.reshape(*((1,) * len(single_lead)), confidence_base.shape[-1])
    elif confidence_base.ndim == 2 and len(single_lead) == 2 and confidence_base.shape[0] == single_lead[0]:
        confidence_base = confidence_base[:, None, :]
    ones = torch.ones_like(confidence_base)
    if scheme in {"fixed_dock", "single_T"}:
        confidence = torch.where(loop, confidence_base, ones)
    elif scheme in _ANTIBODY_TARGET_CONFIDENCE_SCHEMES:
        if has_target:
            confidence = torch.where(target, ones, confidence_base)
        else:
            confidence = torch.where(loop, confidence_base, ones)
    elif scheme == "selfcond_emb":
        confidence = torch.where(target, ones, confidence_base) if has_target else confidence_base
    else:
        confidence = torch.where(loop, confidence_base, ones)
    single[..., len(TOKENS)] = confidence
    hotspot_index = len(TOKENS) + 1
    if template_single_feature_size is not None and template_single_feature_size > hotspot_index:
        if hotspot_mask is None:
            hotspot_values = torch.zeros_like(confidence)
        else:
            hotspot_values = feature_vector(hotspot_mask).to(device=single.device, dtype=single.dtype)
            if hotspot_values.shape[-1] != single.shape[-2]:
                hotspot_values = hotspot_values.expand(*single_lead, -1)
        if scheme == "fixed_dock" or not has_target:
            hotspot_values = torch.zeros_like(confidence)
        single[..., hotspot_index] = hotspot_values
    target_pair = target.bool()
    loop_pair = loop.bool()
    if target_pair.ndim < pair.ndim - 2:
        target_pair = target_pair.reshape(target_pair.shape[:-1] + (1, target_pair.shape[-1]))
        loop_pair = loop_pair.reshape(loop_pair.shape[:-1] + (1, loop_pair.shape[-1]))
    loop_rows = loop_pair[..., :, None]
    loop_cols = loop_pair[..., None, :]
    target_rows = target_pair[..., :, None]
    target_cols = target_pair[..., None, :]
    coordinates = template_coordinates
    if scheme == "fixed_dock":
        pair = pair.masked_fill((loop_rows | loop_cols)[..., None], 0)
    elif scheme in {
        "single_T",
        "single_T_better_confidence",
        "noSeq_onlyT",
        "single_T_correct_selfcond",
        "noSeq_single_T_correct_selfcond",
    }:
        pair = pair.masked_fill((loop_rows | loop_cols)[..., None], 0)
        if has_target:
            pair = pair.masked_fill((target_rows ^ target_cols)[..., None], 0)
        if scheme in _ANTIBODY_CORRECTED_SCHEMES and interchain_mask is not None:
            mask = interchain_mask.bool()
            while mask.ndim < pair.ndim - 1:
                mask = mask.unsqueeze(0)
            pair = pair.masked_fill(mask[..., None], 0)
    elif scheme == "no_T":
        pair = torch.zeros_like(pair)
        coordinates = torch.zeros_like(coordinates)
    elif scheme == "selfcond_emb":
        pair = pair.masked_fill((loop_rows | loop_cols)[..., None], 0)
        if has_target:
            pair = pair.masked_fill((target_rows | target_cols)[..., None], 0)
        if interchain_mask is not None:
            mask = interchain_mask.bool()
            while mask.ndim < pair.ndim - 1:
                mask = mask.unsqueeze(0)
            pair = pair.masked_fill(mask[..., None], 0)
        coordinates = torch.zeros_like(coordinates)
    if template_pair_feature_size == 45:
        # Corrected schemes add a template/self-conditioned marker plane, zero on
        # the initial templating pass and updated by the reversal loop per step.
        channel = torch.zeros((*pair.shape[:-1], 1), dtype=pair.dtype, device=pair.device)
        pair = torch.cat((pair, channel), dim=-1)
    return single, pair, coordinates, template_coordinate_mask


def _rfantibody_templating_nested(
    scheme: str,
    *,
    timestep_fraction: Tensor,
    target_mask: Tensor | None,
    loop_mask: Tensor | None,
    template_single_features: NestedTensor,
    template_pair_features: NestedTensor,
    template_coordinates: NestedTensor,
    template_coordinate_mask: Tensor,
    interchain_mask: Tensor | None,
    template_pair_feature_size: int,
    hotspot_mask: Tensor | None = None,
    template_single_feature_size: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Apply the antibody template masking scheme natively on packed ragged inputs."""
    single_values = template_single_features.values().clone()
    pair_values = template_pair_features.values().clone()
    device = single_values.device
    dtype = single_values.dtype
    batch_size = int(template_single_features.shape[0])
    max_length = int(template_single_features.shape[1])
    offsets = template_single_features.packed_offsets(device=device, dtype=torch.long)
    batch_indices = template_single_features.packed_batch_indices(device=device, dtype=torch.long)
    lengths = offsets[1:] - offsets[:-1]
    positions = torch.arange(single_values.shape[0], device=device) - offsets.index_select(0, batch_indices)
    lengths_dev = lengths.to(device)
    pair_counts = lengths_dev.square()
    total_pairs = int(pair_counts.sum())
    pair_batch = torch.repeat_interleave(
        torch.arange(lengths_dev.numel(), device=device, dtype=torch.long),
        pair_counts,
        output_size=total_pairs,
    )
    pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)[:-1]))
    local_pair = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets.index_select(0, pair_batch)
    pair_lengths = lengths_dev.index_select(0, pair_batch)
    row_local = local_pair // pair_lengths
    col_local = local_pair % pair_lengths
    row_token = offsets.index_select(0, pair_batch) + row_local
    col_token = offsets.index_select(0, pair_batch) + col_local

    def token_mask_values(mask: Tensor | None, default: Tensor | None = None) -> Tensor | None:
        if mask is None:
            return default
        if isinstance(mask, NestedTensor):
            values = mask.values().to(device=device)
        else:
            values = mask.to(device=device)
            if values.ndim >= 2 and values.shape[0] == batch_size and values.shape[1] == max_length:
                values = values[batch_indices, positions]
            elif values.ndim == 1 and values.shape[0] == max_length:
                values = values.index_select(0, positions)
            elif values.ndim == 1 and values.shape[0] == batch_size:
                values = values.index_select(0, batch_indices)
            elif values.ndim == 0:
                values = values.expand(single_values.shape[0])
        values = values.bool()
        if values.ndim > 1:
            values = values.squeeze(-1) if values.shape[-1] == 1 else values.reshape(values.shape[0], -1).any(dim=-1)
        return values

    def pair_mask_values(mask: Tensor | None) -> Tensor | None:
        if mask is None:
            return None
        if isinstance(mask, NestedTensor):
            return mask.values().to(device=device).bool().reshape(-1)
        values = mask.to(device=device).bool()
        if values.ndim == 0:
            return values.expand(total_pairs)
        if values.ndim == 2:
            return values[row_local, col_local]
        if values.ndim == 3 and values.shape[0] == batch_size:
            return values[pair_batch, row_local, col_local]
        if values.ndim == 1 and values.shape[0] == total_pairs:
            return values
        return values.reshape(-1).expand(total_pairs)

    if isinstance(timestep_fraction, NestedTensor):
        fraction_values = timestep_fraction.values().to(device=device, dtype=dtype)
    else:
        fraction = timestep_fraction.to(device=device, dtype=dtype)
        if fraction.ndim == 1 and fraction.shape[0] == single_values.shape[0]:
            fraction_values = fraction
        elif fraction.ndim == 1 and fraction.shape[0] == batch_size:
            fraction_values = fraction.index_select(0, batch_indices)
        elif fraction.ndim == 2 and fraction.shape[0] == batch_size and fraction.shape[1] == max_length:
            fraction_values = fraction[batch_indices, positions]
        elif fraction.ndim == 1 and fraction.shape[0] == max_length:
            fraction_values = fraction.index_select(0, positions)
        else:
            fraction_values = fraction.expand(single_values.shape[0])

    default_mask = torch.zeros(single_values.shape[0], dtype=torch.bool, device=device)
    target = cast(Tensor, token_mask_values(target_mask, default_mask))
    loop = cast(Tensor, token_mask_values(loop_mask, default_mask))
    has_target = bool(target.any())
    ones = torch.ones_like(fraction_values)
    if scheme in {"fixed_dock", "single_T"}:
        confidence = torch.where(loop, fraction_values, ones)
    elif scheme in _ANTIBODY_TARGET_CONFIDENCE_SCHEMES:
        confidence = (
            torch.where(target, ones, fraction_values) if has_target else torch.where(loop, fraction_values, ones)
        )
    elif scheme == "selfcond_emb":
        confidence = torch.where(target, ones, fraction_values) if has_target else fraction_values
    else:
        confidence = torch.where(loop, fraction_values, ones)
    single_values[..., len(TOKENS)] = confidence
    hotspot_index = len(TOKENS) + 1
    if template_single_feature_size is not None and template_single_feature_size > hotspot_index:
        if hotspot_mask is None:
            hotspot_values = torch.zeros_like(confidence)
        else:
            hotspot_values = cast(Tensor, token_mask_values(hotspot_mask)).to(device=device, dtype=dtype)
        if scheme == "fixed_dock" or not has_target:
            hotspot_values = torch.zeros_like(confidence)
        single_values[..., hotspot_index] = hotspot_values

    loop_rows = loop.index_select(0, row_token)
    loop_cols = loop.index_select(0, col_token)
    target_rows = target.index_select(0, row_token)
    target_cols = target.index_select(0, col_token)
    interchain = pair_mask_values(interchain_mask)
    coordinates: Tensor = template_coordinates
    if scheme == "fixed_dock":
        pair_values = pair_values.masked_fill((loop_rows | loop_cols)[:, None], 0)
    elif scheme in {
        "single_T",
        "single_T_better_confidence",
        "noSeq_onlyT",
        "single_T_correct_selfcond",
        "noSeq_single_T_correct_selfcond",
    }:
        masked_pairs = loop_rows | loop_cols
        if has_target:
            masked_pairs = masked_pairs | (target_rows ^ target_cols)
        if scheme in _ANTIBODY_CORRECTED_SCHEMES and interchain is not None:
            masked_pairs = masked_pairs | interchain
        pair_values = pair_values.masked_fill(masked_pairs[:, None], 0)
    elif scheme == "no_T":
        pair_values = torch.zeros_like(pair_values)
        coordinates = torch.zeros_like(coordinates)
    elif scheme == "selfcond_emb":
        masked_pairs = loop_rows | loop_cols
        if has_target:
            masked_pairs = masked_pairs | (target_rows | target_cols)
        if interchain is not None:
            masked_pairs = masked_pairs | interchain
        pair_values = pair_values.masked_fill(masked_pairs[:, None], 0)
        coordinates = torch.zeros_like(coordinates)
    if template_pair_feature_size == 45:
        channel = torch.zeros((pair_values.shape[0], 1), dtype=pair_values.dtype, device=pair_values.device)
        pair_values = torch.cat((pair_values, channel), dim=-1)
    return (
        template_single_features.packed_with_static_tail(single_values),
        template_pair_features.packed_with_static_tail(pair_values),
        coordinates,
        template_coordinate_mask,
    )


def _resize_rfantibody_pair_features(pair: Tensor, width: int) -> Tensor:
    r"""Pad or trim the final pairwise feature axis to the configured checkpoint width."""
    if pair.shape[-1] == width:
        return pair
    if pair.shape[-1] < width:
        padding = pair.new_zeros((*pair.shape[:-1], width - pair.shape[-1]))
        return torch.cat((pair, padding), dim=-1)
    return pair[..., :width]


def _correct_rfantibody_selfcond(
    pair: Tensor,
    *,
    scheme: str,
    true_pair: Tensor,
    loop_mask: Tensor | None,
    target_mask: Tensor | None,
    interchain_mask: Tensor | None,
) -> Tensor:
    r"""Restore target and binder-framework pair features from the true template after self-conditioning."""
    if scheme not in _ANTIBODY_CORRECTED_SCHEMES or target_mask is None or loop_mask is None:
        return pair
    if pair.ndim != 5:
        return pair
    batch_size, templates, length = pair.shape[:3]
    device = pair.device

    def vector(mask: Tensor) -> Tensor:
        value = mask.to(device=device, dtype=torch.bool)
        if value.ndim == 1:
            return value.reshape(1, 1, length).expand(batch_size, templates, length)
        if value.ndim == 2 and value.shape[-1] == length:
            if value.shape[0] == batch_size:
                return value[:, None, :].expand(batch_size, templates, length)
            if value.shape[0] == templates:
                return value[None, :, :].expand(batch_size, templates, length)
        return value.reshape(batch_size, templates, length)

    target = vector(target_mask)
    loop = vector(loop_mask)
    if interchain_mask is None:
        interchain = torch.zeros((batch_size, templates, length, length), dtype=torch.bool, device=device)
    else:
        interchain = interchain_mask.to(device=device, dtype=torch.bool)
        if interchain.ndim == 2:
            interchain = interchain.reshape(1, 1, length, length).expand(batch_size, templates, length, length)
        elif interchain.ndim == 3:
            interchain = interchain[:, None].expand(batch_size, templates, length, length)
        elif interchain.ndim == 4 and interchain.shape[0] != batch_size:
            interchain = interchain.expand(batch_size, templates, length, length)
    design = ~target & ~loop
    target_pair = target[..., :, None] & target[..., None, :]
    binder_pair = design[..., :, None] & design[..., None, :] & ~interchain
    replace = target_pair | binder_pair

    true_pair = true_pair.to(device=device, dtype=pair.dtype)
    if true_pair.ndim == 4:
        true_pair = true_pair.unsqueeze(0)
    if true_pair.shape[:2] != (batch_size, templates):
        if true_pair.shape[0] == 1:
            true_pair = true_pair.expand(batch_size, templates, *true_pair.shape[2:])
        else:
            true_pair = true_pair.reshape(batch_size, templates, length, length, -1)
    if true_pair.shape[-1] == pair.shape[-1] - 1:
        padding = true_pair.new_zeros((*true_pair.shape[:-1], 1))
        true_pair = torch.cat((true_pair, padding), dim=-1)
    elif true_pair.shape[-1] > pair.shape[-1]:
        true_pair = true_pair[..., : pair.shape[-1]]

    corrected = pair.clone()
    if corrected.shape[-1] >= 45:
        corrected[..., 44] = 1
        corrected[..., 43] = 0
    return torch.where(replace[..., None], true_pair, corrected)


def _rfantibody_omit_mask(tokens: str, *, device: torch.device) -> Tensor | None:
    r"""Build a canonical-token omission mask from a string of one-letter amino acids."""
    omitted = tuple(dict.fromkeys(token for token in tokens if token))
    if not omitted:
        return None
    allowed = {*STANDARD_AMINO_ACID_TOKENS, "X"}
    for token in omitted:
        if token not in allowed:
            fail("value_invalid", RequestRef("omit_aas", token))
    mask = torch.zeros(len(TOKENS), dtype=torch.bool, device=device)
    for token in omitted:
        mask[TOKEN_INDEX[token]] = True
    return mask


def _atom14_residue_row(residue_name: str) -> int:
    r"""Look up the geometry row for one residue name."""
    return RFANTIBODY_RESIDUE_TYPE_INDEX.get(residue_name.upper(), _UNKNOWN_ATOM14_ROW)


def _atom14_residue_rows(classes: Tensor) -> Tensor:
    r"""Map canonical classes to the atom14 geometry tables, using the unknown row for unlisted classes."""
    return ATOM14_ROWS_BY_TOKEN.to(classes.device)[classes]


def _build_rfantibody_atom14_kinematics(*, backend: str = "auto") -> tuple[Tensor, Tensor, Tensor]:
    r"""Build CPU lookup tables mapping ideal RFdiffusion atom14 coordinates onto rigid-group frames."""
    num_residue_types = len(RFANTIBODY_RESIDUE_TYPES)
    frame_indices = torch.zeros((num_residue_types, 14), dtype=torch.long, device="cpu")
    base_frame_coordinates = torch.ones((num_residue_types, 14, 4), device="cpu")
    base_frame_transforms = torch.eye(4, device="cpu").repeat(num_residue_types, 7, 1, 1)

    for residue_index, ideal_coordinates in enumerate(_RF_IDEAL_ATOM14_COORDINATES):
        atom_names = RFANTIBODY_ATOM14_NAMES[residue_index]
        for atom_name, frame_index, position in ideal_coordinates:
            atom_index = atom_names.index(atom_name)
            frame_indices[residue_index, atom_index] = frame_index
            base_frame_coordinates[residue_index, atom_index, :3] = base_frame_coordinates.new_tensor(position)

        nitrogen = base_frame_coordinates[residue_index, atom_names.index("N"), :3]
        alpha_carbon = base_frame_coordinates[residue_index, atom_names.index("CA"), :3]
        carbon = base_frame_coordinates[residue_index, atom_names.index("C"), :3]
        base_frame_transforms[residue_index, 1, :3, :3] = rotation_from_two_vectors(
            nitrogen - alpha_carbon, base_frame_coordinates.new_tensor((1.0, 0.0, 0.0)), eps=0, backend=backend
        )
        base_frame_transforms[residue_index, 1, :3, 3] = nitrogen
        base_frame_transforms[residue_index, 2, :3, :3] = rotation_from_two_vectors(
            carbon - alpha_carbon, alpha_carbon - nitrogen, eps=0, backend=backend
        )
        base_frame_transforms[residue_index, 2, :3, 3] = carbon

        for chi_index, chi_atom_group in enumerate(_CHI_ATOM_NAMES[residue_index]):
            if chi_atom_group is None:
                continue
            atom_indices = tuple(atom_names.index(atom_name) for atom_name in chi_atom_group[:3])
            first, second, third = (base_frame_coordinates[residue_index, index, :3] for index in atom_indices)
            if chi_index == 0:
                rotation = rotation_from_two_vectors(third - second, first - second, eps=0, backend=backend)
            else:
                rotation = rotation_from_two_vectors(
                    third, base_frame_coordinates.new_tensor((-1.0, 0.0, 0.0)), eps=0, backend=backend
                )
            base_frame_transforms[residue_index, 3 + chi_index, :3, :3] = rotation
            base_frame_transforms[residue_index, 3 + chi_index, :3, 3] = third

    # These released protonation/ring-closure torsions do not add atom14 sites,
    # but their frames remain observable in the reconstruction return value.
    for residue_name, chi_index, frame_atoms, special_case in (
        ("CYS", 1, ("CA", "CB", "SG"), False),
        ("PRO", 2, ("CB", "CG", "CD"), False),
        ("SER", 1, ("CA", "CB", "OG"), False),
        ("THR", 1, ("CA", "CB", "OG1"), False),
        ("TYR", 2, ("CE1", "CZ", "OH"), True),
    ):
        residue_index = RFANTIBODY_RESIDUE_TYPE_INDEX[residue_name]
        atom_names = RFANTIBODY_ATOM14_NAMES[residue_index]
        residue_coordinates = base_frame_coordinates[residue_index]
        first, second, third = (residue_coordinates[atom_names.index(atom_name), :3] for atom_name in frame_atoms)
        if special_case:
            rotation = rotation_from_two_vectors(third - second, first - second, eps=0, backend=backend)
        else:
            rotation = rotation_from_two_vectors(
                third, residue_coordinates.new_tensor((-1.0, 0.0, 0.0)), eps=0, backend=backend
            )
        base_frame_transforms[residue_index, 3 + chi_index, :3, :3] = rotation
        base_frame_transforms[residue_index, 3 + chi_index, :3, 3] = third

    # HIS group 6 follows the released protonation pseudo-torsion. HE1 is not
    # an atom14 output, but its ideal point defines the frame used by ND1/NE2.
    histidine_index = RFANTIBODY_RESIDUE_TYPE_INDEX["HIS"]
    histidine_atoms = RFANTIBODY_ATOM14_NAMES[histidine_index]
    histidine_coordinates = base_frame_coordinates[histidine_index]
    cd2 = histidine_coordinates[histidine_atoms.index("CD2"), :3]
    ce1 = histidine_coordinates[histidine_atoms.index("CE1"), :3]
    he1 = histidine_coordinates.new_tensor((2.8542, 1.5693, 0.0))
    base_frame_transforms[histidine_index, 5, :3, :3] = rotation_from_two_vectors(
        he1 - ce1, cd2 - ce1, eps=0, backend=backend
    )
    base_frame_transforms[histidine_index, 5, :3, 3] = he1
    return frame_indices, base_frame_transforms, base_frame_coordinates


_RF_IDEAL_ATOM14_COORDINATES = _build_rfantibody_ideal_atom14_coordinates()


_ANTIBODY_CORRECTED_SCHEMES = frozenset({"single_T_correct_selfcond", "noSeq_single_T_correct_selfcond"})


_ANTIBODY_TARGET_CONFIDENCE_SCHEMES = frozenset(
    {
        "single_T_better_confidence",
        "noSeq_onlyT",
        "single_T_correct_selfcond",
        "noSeq_single_T_correct_selfcond",
        "no_T",
    }
)


_RF_ATOM14_KINEMATICS = _build_rfantibody_atom14_kinematics(backend="eager")


def _init_RfAntibodyTrunk(module: RfAntibodyTrunk) -> None:
    lecun_normal_(module.state_input_projection.weight)
    nn.init.zeros_(module.state_input_projection.bias)
    lecun_normal_(module.state_output_projection.weight)
    nn.init.zeros_(module.state_output_projection.bias)


def _init_RfAntibodyIterativeTrunk(module: RfAntibodyIterativeTrunk) -> None:
    lecun_normal_(module.state_input_projection.weight)
    nn.init.zeros_(module.state_input_projection.bias)
    lecun_normal_(module.state_output_projection.weight)
    nn.init.zeros_(module.state_output_projection.bias)


def _init_RfAntibodyStructureRefiner(module: RfAntibodyStructureRefiner) -> None:
    # initialize weights to normal distribution
    lecun_normal_(module.msa_node_projection.weight)
    lecun_normal_(module.state_node_projection.weight)
    lecun_normal_(module.pair_edge_projection.weight)
    lecun_normal_(module.geometry_edge_projection.weight)

    # initialize bias to zeros
    nn.init.zeros_(module.msa_node_projection.bias)
    nn.init.zeros_(module.state_node_projection.bias)
    nn.init.zeros_(module.pair_edge_projection.bias)
    nn.init.zeros_(module.geometry_edge_projection.bias)


def _init_RfAntibodySidechainPrediction(module: RfAntibodySidechainPrediction) -> None:
    # normal initialization
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.state_projection.weight)
    lecun_normal_(module.output_projection.weight)
    nn.init.zeros_(module.msa_projection.bias)
    nn.init.zeros_(module.state_projection.bias)
    nn.init.zeros_(module.output_projection.bias)

    # right before relu activation: He initializer (kaiming normal)
    nn.init.kaiming_normal_(module.first_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.first_projection.bias)
    nn.init.kaiming_normal_(module.second_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.second_projection.bias)

    # right before residual connection: zero initialize
    nn.init.zeros_(module.first_output_projection.weight)
    nn.init.zeros_(module.first_output_projection.bias)
    nn.init.zeros_(module.second_output_projection.weight)
    nn.init.zeros_(module.second_output_projection.bias)


def _init_RfAntibodyMsaUpdate(module: RfAntibodyMsaUpdate) -> None:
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


def _init_RfAntibodyMsaEmbeddings(module: RfAntibodyMsaEmbeddings) -> None:
    r"""Initialize the MSA and pair input embeddings."""
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.query_embedding.weight)
    lecun_normal_(module.pair_left_embedding.weight)
    lecun_normal_(module.pair_right_embedding.weight)
    lecun_normal_(module.state_embedding.weight)
    _zero_bias(module.msa_projection)


def _init_RfAntibodyExtraMsaEmbeddings(module: RfAntibodyExtraMsaEmbeddings) -> None:
    r"""Initialize the extra MSA input projection."""
    lecun_normal_(module.msa_projection.weight)
    _zero_bias(module.msa_projection)


def _init_RfAntibodyRecyclingEmbeddings(module: RfAntibodyRecyclingEmbeddings) -> None:
    r"""Initialize the recycling pair projection."""
    lecun_normal_(module.pair_projection.weight)
    _zero_bias(module.pair_projection)


def _init_RfAntibodyTemplateEmbedder(module: RfAntibodyTemplateEmbedder) -> None:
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


def _init_RfAntibodyTemplateEmbedding(module: RfAntibodyTemplateEmbedding) -> None:
    lecun_normal_(module.pair_projection.weight)
    nn.init.zeros_(module.pair_projection.bias)

    nn.init.kaiming_normal_(module.torsion_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.torsion_projection.bias)


def _init_RfAntibodyRf2TemplatePairStack(module: RfAntibodyRf2TemplatePairStack) -> None:
    lecun_normal_(module.state_projection.weight)
    nn.init.zeros_(module.state_projection.bias)


def _init_RfAntibodyTemplatePairStack(module: RfAntibodyTemplatePairStack) -> None:
    r"""Initialize every template pair block."""
    for block in module.blocks:
        _initialize_parameters(block)  # type: ignore


def _init_RfAntibodyRecycling(module: RfAntibodyRecycling) -> None:
    # nn.init.zeros_(self.emb_rbf.bias)
    lecun_normal_(module.pair_projection.weight)
    nn.init.zeros_(module.pair_projection.bias)


def _init_RfAntibodyPairUpdate(module: RfAntibodyPairUpdate) -> None:
    r"""Initialize pair axial attentions, structure bias, and transition."""
    _initialize_parameters(module.row_attention)
    _initialize_parameters(module.column_attention)
    _initialize_relu_transition(module.transition)
    nn.init.kaiming_normal_(module.radial_feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.radial_feed_forward.input_projection.bias)
    lecun_normal_(module.radial_feed_forward.output_projection.weight)
    nn.init.zeros_(module.radial_feed_forward.output_projection.bias)


def _init_RfAntibodyStructureUpdate(module: RfAntibodyStructureUpdate) -> None:
    lecun_normal_(module.node_projection.weight)
    lecun_normal_(module.pair_projection.weight)
    lecun_normal_(module.geometry_projection.weight)
    nn.init.zeros_(module.node_projection.bias)
    nn.init.zeros_(module.pair_projection.bias)
    nn.init.zeros_(module.geometry_projection.bias)


def _init_RfAntibodyTorsionBlock(module: RfAntibodyTorsionBlock) -> None:
    r"""Initialize the feed-forward input with Kaiming-normal weights and zero the output."""
    nn.init.kaiming_normal_(module.feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.feed_forward.input_projection.bias)
    nn.init.zeros_(module.feed_forward.output_projection.weight)
    nn.init.zeros_(module.feed_forward.output_projection.bias)


def _init_RfAntibodyTorsionHead(module: RfAntibodyTorsionHead) -> None:
    r"""Initialize torsion-head projections and residual blocks."""
    for block in module.blocks:
        _initialize_parameters(block)  # type: ignore
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.state_projection.weight)
    lecun_normal_(module.output_projection.weight)
    nn.init.zeros_(module.msa_projection.bias)
    nn.init.zeros_(module.state_projection.bias)
    nn.init.zeros_(module.output_projection.bias)


def _init_RfAntibodyDistanceHead(module: RfAntibodyDistanceHead) -> None:
    # initialize linear layer for final logit prediction
    nn.init.zeros_(module.symmetric_projection.weight)
    nn.init.zeros_(module.asymmetric_projection.weight)
    nn.init.zeros_(module.symmetric_projection.bias)
    nn.init.zeros_(module.asymmetric_projection.bias)


def _init_RfAntibodyPairwiseGeometryHead(module: RfAntibodyPairwiseGeometryHead) -> None:
    r"""Zero-initialize the pairwise geometry projection heads."""
    _zero_init(module.symmetric_projection)
    _zero_init(module.asymmetric_projection)


def _init_RfAntibodyMaskedTokenHead(module: RfAntibodyMaskedTokenHead) -> None:
    r"""Zero-initialize the masked-token head."""
    _zero_init(module.projection)


def _init_RfAntibodyPredictedLddtHead(module: RfAntibodyPredictedLddtHead) -> None:
    r"""Zero-initialize the pLDDT head."""
    _zero_init(module.projection)


def _init_RfAntibodyLddtLogitsHead(module: RfAntibodyLddtLogitsHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)
    nn.init.kaiming_normal_(module.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.input_projection.bias)
    nn.init.kaiming_normal_(module.hidden_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.hidden_projection.bias)


def _init_RfAntibodyResolvedStateHead(module: RfAntibodyResolvedStateHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RfAntibodyExperimentallyResolvedHead(module: RfAntibodyExperimentallyResolvedHead) -> None:
    r"""Zero-initialize the experimentally-resolved head."""
    _zero_init(module.projection)


def _init_RfAntibodyPaeBinderHead(module: RfAntibodyPaeBinderHead) -> None:
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RfAntibodyPairAttentionBinderHead(module: RfAntibodyPairAttentionBinderHead) -> None:
    nn.init.zeros_(module.radial_attention_projection.weight)
    nn.init.zeros_(module.radial_attention_projection.bias)
    nn.init.zeros_(module.pair_projection.weight)
    nn.init.zeros_(module.pair_projection.bias)


def _init_RfAntibodyMsaTokenHead(module: RfAntibodyMsaTokenHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RfAntibodyAlignedErrorHead(module: RfAntibodyAlignedErrorHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RfAntibodyMsaPairToMsa(module: RfAntibodyMsaPairToMsa) -> None:
    # initialize weights to normal distrib
    lecun_normal_(module.rbf_projection.weight)
    lecun_normal_(module.state_projection.weight)

    # initialize bias to zeros
    nn.init.zeros_(module.rbf_projection.bias)
    nn.init.zeros_(module.state_projection.bias)


def _init_RfAntibodyPairToPair(module: RfAntibodyPairToPair) -> None:
    lecun_normal_(module.rbf_projection.weight)
    nn.init.zeros_(module.rbf_projection.bias)

    lecun_normal_(module.left_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.right_projection.bias)

    # gating: zero weights, one biases (mostly open gate at the beginning)
    nn.init.zeros_(module.gate_projection.weight)
    nn.init.ones_(module.gate_projection.bias)


def _init_RfAntibodyMsaToPair(module: RfAntibodyMsaToPair) -> None:
    # normal initialization
    lecun_normal_(module.left_projection.weight)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    nn.init.zeros_(module.right_projection.bias)

    # zero initialize output
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RfAntibodyMsaEmbedding(module: RfAntibodyMsaEmbedding) -> None:
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.query_embedding.weight)
    lecun_normal_(module.pair_left_embedding.weight)
    lecun_normal_(module.pair_right_embedding.weight)
    lecun_normal_(module.state_embedding.weight)

    nn.init.zeros_(module.msa_projection.bias)


def _init_RfAntibodyExtraMsaEmbedding(module: RfAntibodyExtraMsaEmbedding) -> None:
    lecun_normal_(module.msa_projection.weight)
    nn.init.zeros_(module.msa_projection.bias)


_PARAMETER_INITIALIZERS: dict[type[nn.Module], Callable[[Any], None]] = {
    RfAntibodyTrunk: _init_RfAntibodyTrunk,
    RfAntibodyIterativeTrunk: _init_RfAntibodyIterativeTrunk,
    RfAntibodyStructureRefiner: _init_RfAntibodyStructureRefiner,
    RfAntibodySidechainPrediction: _init_RfAntibodySidechainPrediction,
    RfAntibodyMsaUpdate: _init_RfAntibodyMsaUpdate,
    RfAntibodyMsaEmbeddings: _init_RfAntibodyMsaEmbeddings,
    RfAntibodyExtraMsaEmbeddings: _init_RfAntibodyExtraMsaEmbeddings,
    RfAntibodyRecyclingEmbeddings: _init_RfAntibodyRecyclingEmbeddings,
    RfAntibodyTemplateEmbedder: _init_RfAntibodyTemplateEmbedder,
    RfAntibodyTemplateEmbedding: _init_RfAntibodyTemplateEmbedding,
    RfAntibodyRf2TemplatePairStack: _init_RfAntibodyRf2TemplatePairStack,
    RfAntibodyTemplatePairStack: _init_RfAntibodyTemplatePairStack,
    RfAntibodyRecycling: _init_RfAntibodyRecycling,
    RfAntibodyPairUpdate: _init_RfAntibodyPairUpdate,
    RfAntibodyStructureUpdate: _init_RfAntibodyStructureUpdate,
    RfAntibodyTorsionBlock: _init_RfAntibodyTorsionBlock,
    RfAntibodyTorsionHead: _init_RfAntibodyTorsionHead,
    RfAntibodyDistanceHead: _init_RfAntibodyDistanceHead,
    RfAntibodyPairwiseGeometryHead: _init_RfAntibodyPairwiseGeometryHead,
    RfAntibodyMaskedTokenHead: _init_RfAntibodyMaskedTokenHead,
    RfAntibodyPredictedLddtHead: _init_RfAntibodyPredictedLddtHead,
    RfAntibodyLddtLogitsHead: _init_RfAntibodyLddtLogitsHead,
    RfAntibodyResolvedStateHead: _init_RfAntibodyResolvedStateHead,
    RfAntibodyExperimentallyResolvedHead: _init_RfAntibodyExperimentallyResolvedHead,
    RfAntibodyPaeBinderHead: _init_RfAntibodyPaeBinderHead,
    RfAntibodyPairAttentionBinderHead: _init_RfAntibodyPairAttentionBinderHead,
    RfAntibodyMsaTokenHead: _init_RfAntibodyMsaTokenHead,
    RfAntibodyAlignedErrorHead: _init_RfAntibodyAlignedErrorHead,
    RfAntibodyMsaPairToMsa: _init_RfAntibodyMsaPairToMsa,
    RfAntibodyPairToPair: _init_RfAntibodyPairToPair,
    RfAntibodyMsaToPair: _init_RfAntibodyMsaToPair,
    RfAntibodyMsaEmbedding: _init_RfAntibodyMsaEmbedding,
    RfAntibodyExtraMsaEmbedding: _init_RfAntibodyExtraMsaEmbedding,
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


class _RfAntibodyProteinGeometry(NamedTuple):
    r"""Rigid-group geometry and torsion tables for source residue rows."""

    base_indices: Tensor
    base_transforms: Tensor
    base_coordinates: Tensor
    torsion_indices: Tensor
    torsion_can_flip: Tensor
    reference_angles: Tensor


class RfAntibodyStructureUpdateOutput(NamedTuple):
    r"""Updated backbone frames, node state, and torsion pairs from one structure-update block."""

    rotations: Tensor
    translations: Tensor
    state: Tensor
    torsion_angles: Tensor


class RfAntibodyTrunkBlockOutput(NamedTuple):
    r"""Updated MSA, pair, frame, state, and torsion tensors from one RoseTTAFold iteration block."""

    msa: Tensor
    pair: Tensor
    rotations: Tensor
    translations: Tensor
    state: Tensor
    torsion_angles: Tensor


class RfAntibodyTrunkOutput(NamedTuple):
    r"""Representations and per-block frame and torsion trajectories from the RoseTTAFold trunk."""

    msa: Tensor
    pair: Tensor
    rotation_trajectory: Tensor
    translation_trajectory: Tensor
    torsion_trajectory: Tensor
    state: Tensor


class _RfAntibodyGeometryLogits(NamedTuple):
    r"""Channel-first pairwise distance and orientation bin logits."""

    distance_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor


class RfAntibodyDenoiserOutput(NamedTuple):
    r"""Representations, coordinates, logits, and trajectories produced by ``RfAntibodyDenoiser``."""

    single: Tensor
    pair: Tensor
    backbone_coordinates: Tensor
    state: Tensor
    torsion_angles: Tensor
    sequence_logits: Tensor
    plddt_fraction: Tensor
    geometry_logits: _RfAntibodyGeometryLogits
    plddt_logits: Tensor
    resolved_log_odds: Tensor
    backbone_trajectory: Tensor
    torsion_trajectory: Tensor


@tensorclass
class RfAntibodyPotentialInput:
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
class RfAntibodyInput:
    r"""
    Input tensors for RFantibody.

    ``B`` is batch size, ``N`` is residue count, ``U`` is symmetry unit count, and ``R`` is residues per
    symmetry unit. The processor prepares ``B=1``.

    Attributes:
        noisy_coordinates: Atom14 input coordinates with shape ``(B, N, 14, 3)`` in source-frame angstroms.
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
        timestep: Diffusion timesteps with shape ``(B,)``.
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
    potentials: RfAntibodyPotentialInput = field(metadata={"ragged_dims": ()})
    hlt_residue_number: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    framework_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    cdr_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    cdr_labels: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    design_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    epitope_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    target_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    interchain_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})


class RfAntibodyOutput(TensorCollection):
    r"""
    Predictions from one RFantibody denoising pass.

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
        backbone_trajectory: Backbone coordinates with shape
            ``(T, B, N, 3, 3)`` in angstroms.
        torsion_trajectory: Torsion pairs with shape ``(T, B, N, 10, 2)``.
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


class RfAntibodyTrajectory(TensorCollection):
    r"""
    One RFantibody reverse-sampling trajectory.

    Attributes:
        timesteps: Descending diffusion timesteps with shape ``(S,)``.
        plddt_fraction: Per-step, per-residue pLDDT fractions with shape ``(S, L)``.
        predicted_clean_coordinates: Predicted-clean ``pX0`` atom coordinates with
            shape ``(S, L, A, 3)`` in angstroms.
        next_step_coordinates: Next-step ``Xt-1`` atom coordinates with shape
            ``(S, L, A, 3)`` in angstroms.
    """

    timesteps: Tensor
    plddt_fraction: Tensor
    predicted_clean_coordinates: Tensor
    next_step_coordinates: Tensor


if TYPE_CHECKING:
    _OptionalRfAntibodyTrajectory: TypeAlias = RfAntibodyTrajectory | None
    _OptionalRfAntibodyTensor: TypeAlias = Tensor | None
else:
    _OptionalRfAntibodyTrajectory = NotRequired[RfAntibodyTrajectory]
    _OptionalRfAntibodyTensor = NotRequired[Tensor]


class RfAntibodySamplingOutput(TensorCollection):
    r"""
    Predictions from one RFantibody sampling call.

    ``N`` is residue count.

    Attributes:
        coordinates: Final atom14 coordinates with shape ``(N, 14, 3)`` in source-frame angstroms.
        plddt_fraction: Per-residue pLDDT fractions with shape ``(N,)`` on the 0--1 scale.
        trajectory: Reverse-sampling trajectory, present when ``return_trajectory=True``.
        sequence_tokens: Final canonical token ids with shape ``(N,)``.
        sequence_features: Final canonical token one-hot features with shape ``(N, len(TOKENS))``.
        torsion_angles: Final torsion pair predictions with shape ``(N, 10, 2)``.
    """

    coordinates: Tensor
    plddt_fraction: Tensor
    trajectory: _OptionalRfAntibodyTrajectory
    sequence_tokens: _OptionalRfAntibodyTensor
    sequence_features: _OptionalRfAntibodyTensor
    torsion_angles: _OptionalRfAntibodyTensor


@tensorclass
class RfAntibodyRf2Input:
    r"""
    Batched tensors consumed by the antibody RF2 predictor.

    ``B`` is batch size, ``L`` is residue count, and ``T`` is template count.

    Attributes:
        msa_latent: Latent MSA features with shape ``(B, 1, L, 2 * len(TOKENS) + 4)``.
        msa_full: Extra MSA features with shape ``(B, 1, L, len(TOKENS) + 3)``.
        seq: Canonical token ids with shape ``(B, L)``.
        idx: RF2 residue indices with shape ``(B, L)``.
        template_single_features: Template single features with shape ``(B, T, L, len(TOKENS) + 2)``.
        template_pair_features: Pairwise template features with shape ``(B, T, L, L, 44)``.
        template_coordinates: Initial template atom coordinates with shape ``(B, T, L, 27, 3)``
            (C-alpha only coordinates are also accepted by the predictor).
        template_torsion_features: Initial template torsion features with shape ``(B, T, L, 30)``.
        template_pair_mask: Template pair validity mask with shape ``(B, T, L, L)``.
        same_chain: Same-chain pair mask with shape ``(B, L, L)``.
        xyz_prev: Optional initial structure coordinates with shape ``(B, L, 27, 3)``.
        mask_recycle: Optional recycling pair mask with shape ``(B, L, L)``.
    """

    msa_latent: Tensor
    msa_full: Tensor
    seq: Tensor
    idx: Tensor
    template_single_features: Tensor
    template_pair_features: Tensor
    template_coordinates: Tensor
    template_torsion_features: Tensor
    template_pair_mask: Tensor
    same_chain: Tensor
    xyz_prev: Tensor | None = None
    mask_recycle: Tensor | None = None


class RfAntibodyRf2Output(TensorCollection):
    r"""
    Decoded predictions from the antibody RF2 predictor.

    Attributes:
        distance_logits: Distance-bin logits with shape ``(B, 37, L, L)``.
        omega_logits: Omega-bin logits with shape ``(B, 37, L, L)``.
        theta_logits: Theta-bin logits with shape ``(B, 37, L, L)``.
        phi_logits: Phi-bin logits with shape ``(B, 19, L, L)``.
        sequence_logits: Sequence logits in canonical token order with shape
            ``(B, L, len(TOKENS))``.
        resolved_logits: Experimentally-resolved logits with shape ``(B, L)``.
        pae_logits: Predicted-aligned-error bin logits with shape ``(B, 64, L, L)``.
        pae: Expected pairwise aligned error with shape ``(B, L, L)`` in angstroms.
        interaction_pae: Mean predicted aligned error over inter-chain pairs with shape ``(B,)``.
        binder_probability: Predicted binder probability with shape ``(B,)``.
        predicted_lddt: Expected per-residue pLDDT with shape ``(B, L)`` on the 0--1 scale.
        lddt_logits: Per-residue LDDT bin logits with shape ``(B, 50, L)``.
        lddt_probability: Per-residue LDDT bin probabilities with shape ``(B, 50, L)``.
        coordinates: Reconstructed all-atom coordinates of the best cycle with shape ``(B, L, 27, 3)``.
        refined_coordinates: Refined backbone/all-atom coordinates before reconstruction with shape
            ``(B, L, 27, 3)``.
        torsion_angles: Predicted torsion pairs of the best cycle with shape ``(B, L, 10, 2)``.
        msa: Final query MSA representation with shape ``(B, L, C_msa)``.
        pair: Final pair representation with shape ``(B, L, L, C_pair)``.
        state: Final structure-state representation with shape ``(B, L, C_state)``.
        best_cycle: Selected recycling cycle index per batch item with shape ``(B,)``.
        coordinate_cycles: Reconstructed coordinates for every recycling cycle with shape
            ``(cycles, B, L, 27, 3)``.
        predicted_lddt_cycles: Expected pLDDT for every recycling cycle with shape
            ``(cycles, B, L)``.
    """

    distance_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor
    sequence_logits: Tensor
    resolved_logits: Tensor
    pae_logits: Tensor
    pae: Tensor
    interaction_pae: Tensor
    binder_probability: Tensor
    predicted_lddt: Tensor
    lddt_logits: Tensor
    lddt_probability: Tensor
    coordinates: Tensor
    refined_coordinates: Tensor
    torsion_angles: Tensor
    msa: Tensor
    pair: Tensor
    state: Tensor
    best_cycle: Tensor
    coordinate_cycles: Tensor
    predicted_lddt_cycles: Tensor


@tensorclass
class RfAntibodyStructureTarget:
    r"""
    Clean atom14 coordinate and token truth for RFantibody backbone-diffusion training.

    Upstream ``RosettaCommons/RFantibody`` did not release training scripts; this target
    supports the paper-based training objective from Bennett et al. (2024/2025).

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
