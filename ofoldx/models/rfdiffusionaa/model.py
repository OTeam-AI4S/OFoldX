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

r"""PyTorch RFdiffusion All-Atom model."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable, Sequence
from dataclasses import field
from functools import partial
from typing import Any, cast

import torch
from danling.tensors import NestedTensor
from tensordict import TensorClass, tensorclass
from torch import Tensor, nn
from torch.nn import functional as F

from ...chemistry import profile as chemistry_profile
from ...chemistry.payload import ChemistryProfile, load_chemistry_state
from ...chemistry.profile import (
    NTOTAL,
    NTOTALDOFS,
    chemistry_row_ids,
    element_chemistry_row_start,
    get_chem_data,
    lennard_jones_correction_parameters,
    lennard_jones_parameters,
)
from ...data.residue_constants import AMINO_ACID_ATOM14_NAMES
from ...data.tokenization import (
    STANDARD_AMINO_ACID_TOKENS,
    STANDARD_DNA_TOKENS,
    STANDARD_RNA_TOKENS,
    TOKEN_INDEX,
    TOKENS,
)
from ...errors import RequestRef, fail
from ...functions.atom.allatom import idealize_reference_frame, rigid_from_3_points
from ...functions.atom.coordinates import torsion_mask
from ...functions.chemistry import (
    angle_features,
    dihedral_features,
    is_nucleic_token,
    is_protein_token,
)
from ...functions.diffusion.allatom import (
    axis_angle_to_matrix,
    get_beta_schedule,
    get_mu_xt_x0,
    matrix_to_axis_angle,
)
from ...functions.diffusion.ddpm import ddpm_forward_step
from ...functions.diffusion.sampling import draw_normal
from ...functions.geometry import (
    make_axis_rotation,
    make_rotation_x,
    make_rotation_z,
    stabilized_dihedral_angle,
    uniform_random_rotation,
)
from ...functions.kinematics.allatom import template_pair_features
from ...functions.neighbors import make_full_graph, make_topk_graph
from ...functions.radial import uniform_radial_basis
from ...functions.symmetry import (
    apply_coordinate_symmetry,
    apply_pair_symmetry,
    copy_main_repeat_1d,
    copy_main_repeat_2d,
    update_coordinate_symmetry_subunits,
)
from ...modules.attention.axial import (
    Attention,
    AxialMsaColumnAttention,
    AxialMsaColumnGlobalAttention,
    AxialMsaRowAttentionWithBias,
    AxialTransition,
    BiasedAxialAttention,
)
from ...modules.dropout import AxialDropout
from ...modules.feedforward import FeedForward
from ...modules.init import lecun_normal_
from ...modules.normalization import LayerNorm
from ...modules.pair import LengthNormalizedTriangleMultiplication
from ...modules.se3 import Se3Transformer
from ..base import Model
from ..tensors import OptionalTensor, TensorCollection
from .config import (
    RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT,
    RFDIFFUSIONAA_ELEMENT_TOKEN_OFFSET,
    RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES,
    RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES,
    RfDiffusionAAConfig,
)


class RfDiffusionAAModel(Model):
    r"""
    Design all-atom protein–ligand complexes with RFdiffusion All-Atom.

    Training ``forward`` accepts [`RfDiffusionAAInput`][] and returns [`RfDiffusionAAOutput`][].
    Sampling returns [`RfDiffusionAASamplingOutput`][].
    [`RfDiffusionAAPipeline`][ofoldx.models.rfdiffusionaa.RfDiffusionAAPipeline] prepares inputs and
    decodes sampling tensors into public design results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Inputs use the 72 canonical token classes of ``ofoldx.data.tokenization.TOKENS`` plus a canonical
        per-token ``element_ids`` field carrying the 47 all-atom element/ATM chemistry token identities, with
        36 atom slots per residue token; non-polymer heavy atoms are represented as one token each with the atom
        coordinate in slot 1. Sequence/template/MSA feature widths stay canonical (148/75/73/68/60);
        element rows are preserved in the combined 119-row token embeddings and companion element
        projections while the sequence head and public sequence outputs stay on the canonical 72 classes.
        Per-token ``chemistry_rows`` carry the full 80-row chemistry-table row for residues and ligand
        elements through the structure trunk, all-atom geometry conversion, and Lennard-Jones refinement.
        Each batch item is a single-sequence input with a batch-one diffusion pose. Dense batches carry
        equal-shaped leading ``B`` axes; variable-length batches use batch-first ``NestedTensor`` fields over the
        token axis, as produced by :func:`ofoldx.models.training.collate`. Batched forward and sampling
        operations run natively over the batch and preserve per-item masks and attention axes.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rfdiffusionaa import RfDiffusionAAConfig, RfDiffusionAAModel
        >>> with torch.device("meta"):
        ...     model = RfDiffusionAAModel(RfDiffusionAAConfig())
        >>> model.training
        True
    """

    config_class = RfDiffusionAAConfig
    config: RfDiffusionAAConfig

    def __init__(self, config: RfDiffusionAAConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        model_config = config.model
        preprocess = config.preprocess
        se3 = _se3_parameters(model_config.se3)
        se3_refiner = _se3_parameters(model_config.refiner_se3)
        state_size = se3["output_scalar_size"]
        chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
        chemistry_state = load_chemistry_state(ChemistryProfile.ALL_ATOM_CIF_TRP)

        self.coordinate_converter = RfDiffusionAACoordinateConverter()
        self.msa_embeddings = RfDiffusionAAMsaEmbeddings(
            input_size=preprocess.clustered_msa_channels,
            msa_size=model_config.msa_size,
            pair_size=model_config.pair_size,
            state_size=state_size,
            use_same_chain=model_config.use_same_chain,
            enable_same_chain=model_config.enable_same_chain,
        )
        self.extra_msa_embeddings = RfDiffusionAAExtraMsaEmbeddings(
            input_size=preprocess.extra_msa_channels,
            msa_size=model_config.extra_msa_size,
        )
        self.bond_embeddings = RfDiffusionAABondEmbeddings(pair_size=model_config.pair_size)
        self.recycling = _recycling_modules[model_config.recycling_type](
            msa_size=model_config.msa_size,
            pair_size=model_config.pair_size,
            state_size=state_size,
        )
        self.template_embeddings = RfDiffusionAATemplateEmbedder(
            template_single_channels=preprocess.total_template_single_channels,
            template_pair_channels=preprocess.template_pair_channels,
            torsion_channels=preprocess.template_torsion_channels,
            pair_size=model_config.pair_size,
            template_size=model_config.template_size,
            state_size=state_size,
            num_attention_heads=model_config.num_template_attention_heads,
            head_size=model_config.template_hidden_size,
            dropout=model_config.template_dropout,
            symmetrize_repeats=model_config.symmetrize_repeats,
            repeat_length=model_config.repeat_length,
            symmetry_subsample_k=model_config.symmetry_subsample_k,  # type: ignore
            symmetry_method=model_config.symmetry_method,
            main_repeat_block=model_config.main_repeat_block,
            copy_main_repeat_template=model_config.copy_main_repeat_template,
        )
        self.trunk = RfDiffusionAATrunk(
            num_extra_blocks=model_config.num_extra_blocks,
            num_main_blocks=model_config.num_main_blocks,
            num_refinement_blocks=model_config.num_refinement_blocks,
            msa_size=model_config.msa_size,
            extra_msa_size=model_config.extra_msa_size,
            pair_size=model_config.pair_size,
            hidden_size=model_config.hidden_size,
            num_msa_attention_heads=model_config.num_msa_attention_heads,
            num_pair_attention_heads=model_config.num_pair_attention_heads,
            se3=se3,
            refiner_se3=se3_refiner,
            dropout=model_config.dropout,
            all_atom_mask=chemistry.allatom_mask,
            lennard_jones_parameters=lennard_jones_parameters(ChemistryProfile.ALL_ATOM_CIF_TRP),
            lennard_jones_correction_parameters=lennard_jones_correction_parameters(ChemistryProfile.ALL_ATOM_CIF_TRP),
            num_bonds=chemistry_state["num_bonds"],
            lennard_jones_linear=model_config.lennard_jones_linear,
            use_lennard_jones_gradients=model_config.use_lennard_jones_gradients,
            use_chiral_gradients=model_config.use_chiral_gradients,
            symmetrize_repeats=model_config.symmetrize_repeats,
            repeat_length=model_config.repeat_length,
            symmetry_subsample_k=model_config.symmetry_subsample_k,
            symmetry_method=model_config.symmetry_method,
            use_same_chain=model_config.use_same_chain,
            enable_same_chain=model_config.enable_same_chain,
            refinement_top_k=model_config.refinement_top_k,
            fit=model_config.fit,
            translation_scale=model_config.translation_scale,
            coordinate_converter=self.coordinate_converter,
        )
        self.distogram_head = RfDiffusionAADistanceHead(model_config.pair_size)
        self.sequence_head = RfDiffusionAASequenceHead(model_config.msa_size, model_config.dropout)
        self.plddt_head = RfDiffusionAALddtHead(state_size)
        self.pae_head = RfDiffusionAAPaeHead(model_config.pair_size)
        self.pde_head = RfDiffusionAAPaeHead(model_config.pair_size)
        self.binder_head = RfDiffusionAAPaeBinderHead()

        self.use_atom_frames = model_config.use_atom_frames
        self.enable_same_chain = model_config.enable_same_chain
        self.get_quaternion = model_config.get_quaternion
        self.freeze_track_motif = model_config.freeze_track_motif
        self.assert_single_sequence_input = model_config.assert_single_sequence_input
        self.recycling_type = model_config.recycling_type

        self.diffuser = self._make_diffuser()
        self.post_init()

    def _corrupt_for_training(
        self,
        input: RfDiffusionAAInput,
        target: RfDiffusionAAStructureTarget,
        *,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionAAInput:
        r"""Sample random timestep ``t`` in ``{1, ..., T}`` and forward-noise unmasked all-atom frames."""
        device = input.coordinates.device
        dtype = input.coordinates.dtype
        batch_size = int(input.unmasked_token_ids.shape[0])
        num_steps = max(int(self.config.diffuser.num_timesteps), 1)
        timesteps = torch.randint(1, num_steps + 1, (batch_size,), device=device, dtype=torch.long, generator=generator)

        def noise_tokens(clean: Tensor, mask: Tensor, motif: Tensor, t_val: Tensor) -> Tensor:
            with torch.autocast(device_type=device.type, enabled=False):
                c = clean.to(device=device, dtype=torch.float32)  # (L, 36, 3)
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
                # Rodrigues rotation matrix from random axis-angle vector (precision-safe float32).
                omega = torch.randn((c.shape[0], 3), device=device, dtype=torch.float32, generator=generator) * frac
                theta = omega.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                axis = omega / theta
                kx, ky, kz = axis.unbind(-1)
                zeros = torch.zeros_like(kx)
                k_mat = torch.stack(
                    (
                        torch.stack((zeros, -kz, ky), dim=-1),
                        torch.stack((kz, zeros, -kx), dim=-1),
                        torch.stack((-ky, kx, zeros), dim=-1),
                    ),
                    dim=-2,
                )
                sin_t = torch.sin(theta)[..., None]
                cos_t = (1.0 - torch.cos(theta))[..., None]
                r_noise = eye + sin_t * k_mat + cos_t * (k_mat @ k_mat)
                trans_noise = torch.randn((c.shape[0], 3), device=device, dtype=torch.float32, generator=generator) * (
                    frac * 5.0
                )
                local = torch.einsum("nji,naj->nai", r_clean, c - t_clean[:, None, :])
                rotated = torch.einsum("nij,naj->nai", r_clean @ r_noise, local) + (t_clean + trans_noise)[:, None, :]
                out = torch.where(diff[:, None, None], rotated, c)
                return torch.where(mask.to(device=device).bool().unsqueeze(-1), out, torch.zeros_like(out))

        noisy_coords = _apply_token_noise(
            noise_tokens, target.coordinates, target.coordinate_mask, input.motif_mask, timesteps
        ).to(dtype=dtype)
        cloned = input.clone(recurse=False)  # type: ignore[attr-defined]
        cloned.coordinates = noisy_coords
        return cloned

    def initialize_parameters(self) -> None:
        r"""Initialize architecture-specific embedding, trunk, and prediction-head weights."""
        _initialize_parameters(self.msa_embeddings)
        _initialize_parameters(self.extra_msa_embeddings)
        _initialize_parameters(self.bond_embeddings)
        _initialize_parameters(self.recycling)  # type: ignore
        _initialize_parameters(self.template_embeddings)
        _initialize_parameters(self.trunk)
        _initialize_head_parameters(self.distogram_head)
        _initialize_head_parameters(self.sequence_head)
        _initialize_head_parameters(self.plddt_head)
        _initialize_head_parameters(self.pae_head)
        _initialize_head_parameters(self.pde_head)
        _initialize_head_parameters(self.binder_head)
        for module in self.trunk.modules():
            if isinstance(module, RfDiffusionAATorsionHead):
                _initialize_sidechain_head(module)

    def forward(
        self,
        input: RfDiffusionAAInput,
        target: RfDiffusionAAStructureTarget | None = None,
        *,
        num_recycles: int | None = None,
        pair_crop: int = -1,
        graph_top_k: int = 0,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionAAOutput:
        r"""
        Predict all-atom coordinates, representations, and auxiliary logits.

        When ``target`` is provided, ``forward`` runs in single-step DDPM training mode
        (paper-based training objective from Krishna et al. 2024; upstream did not release
        training scripts): it samples a random diffusion timestep :math:`t \in \{1, \ldots, T\}`,
        corrupts unmasked residue frames and translations while preserving fixed motif atoms,
        and runs one denoising pass on a shallow clone of ``input``.

        Args:
            input: Prepared RFdiffusion All-Atom input features. Dense batches carry a leading batch
                axis; batch-first ``NestedTensor`` inputs carry variable token lengths.
            target: Optional clean all-atom coordinate and token truth activating training mode.
            num_recycles: Number of recycle passes, including the final pass.
                ``None`` uses the configured inference default.
            pair_crop: Optional pair-to-pair crop width.
            graph_top_k: Optional top-k graph crop width.
            generator: Optional random generator used when sampling training timesteps and noise.

        Returns:
            Predicted all-atom coordinates, frame and torsion trajectories, and auxiliary logits,
            with the same dense or ragged nested batch layout as the input.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive or input layouts are inconsistent.
        """
        num_recycles = self.config.inference.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        if target is not None:
            input = self._corrupt_for_training(input, target, generator=generator)

        batch_size = input.unmasked_token_ids.shape[0]
        dtype = input.clustered_msa.dtype
        element_ids = input.element_ids
        input_coordinates = input.coordinates
        small_molecule_mask = cast(Tensor, input.small_molecule_mask)
        derived_chemistry = _chemistry_rows_from_tokens(input.unmasked_token_ids, element_ids)
        if input.chemistry_rows is None or element_ids is not None:
            chemistry_rows = derived_chemistry
        elif isinstance(input.chemistry_rows, NestedTensor):
            sm_values = (
                small_molecule_mask.values().bool()
                if isinstance(small_molecule_mask, NestedTensor)
                else small_molecule_mask.bool().reshape(-1)
            )
            chemistry_rows = input.chemistry_rows.packed_like(
                torch.where(sm_values, input.chemistry_rows.values().long(), derived_chemistry.values())
            )
        else:
            chemistry_rows = torch.where(small_molecule_mask.bool(), input.chemistry_rows.long(), derived_chemistry)
        is_protein = _protein_token_mask(input.unmasked_token_ids, small_molecule_mask)
        torsions = input.torsions
        recycle_mask = input.recycle_mask
        previous_msa = input.previous_msa
        previous_pair = input.previous_pair
        previous_state = input.previous_state
        motif = (
            input.motif_mask.bool()
            if input.motif_mask is not None and self.freeze_track_motif
            else torch.zeros_like(small_molecule_mask, dtype=torch.bool)
        )
        if self.assert_single_sequence_input:
            self._assert_single_sequence_shape(
                clustered_msa=input.clustered_msa,
                extra_msa=input.extra_msa,
                token_ids=input.token_ids,
                unmasked_token_ids=input.unmasked_token_ids,
                coordinates=input_coordinates,
                torsions=torsions,
                residue_indices=input.residue_indices,
                bond_features=input.bond_features,
                bond_distances=input.bond_distances,
                atom_frames=input.atom_frames,
                template_single_features=input.template_single_features,
                template_pair_features=input.template_pair_features,
                template_coordinates=input.template_coordinates,
                template_torsions=input.template_torsions,
                template_mask=input.template_mask,
                same_chain_matrix=input.same_chain_matrix,
            )

        for cycle in range(num_recycles):
            clustered_msa = self._feature_cycle(input.clustered_msa, cycle)
            extra_msa = self._feature_cycle(input.extra_msa, cycle)
            token_ids = self._token_cycle(input.token_ids, cycle)
            clustered_msa, pair, state = self.msa_embeddings(
                clustered_msa,
                token_ids,
                input.residue_indices,
                input.bond_features,
                input.bond_distances,
                chain_pair_mask=input.same_chain_matrix,
                element_ids=element_ids,
                small_molecule_mask=small_molecule_mask,
            )
            extra_msa = self.extra_msa_embeddings(extra_msa, token_ids, element_ids=element_ids)
            pair = pair + self.bond_embeddings(input.bond_features)
            clustered_msa = clustered_msa.to(dtype)
            pair = pair.to(dtype)
            state = state.to(dtype)
            extra_msa = extra_msa.to(dtype)

            recycle_msa = previous_msa if previous_msa is not None else torch.zeros_like(clustered_msa[:, 0])
            recycle_pair = previous_pair if previous_pair is not None else torch.zeros_like(pair)
            recycle_state = (
                previous_state
                if previous_state is not None and self.recycling_type != "msa_pair"
                else torch.zeros_like(state)
            )
            recycled_msa, recycled_pair, recycled_state = self.recycling(
                recycle_msa,
                recycle_pair,
                input_coordinates,
                recycle_state,
                torsions,
                recycle_mask,
            )
            recycled_msa = recycled_msa.to(dtype)
            recycled_pair = recycled_pair.to(dtype)
            if clustered_msa.shape[1] == 1:
                clustered_msa = clustered_msa + recycled_msa.unsqueeze(1)
            else:
                clustered_msa = clustered_msa.clone()
                clustered_msa[:, 0] = clustered_msa[:, 0] + recycled_msa
            pair = pair + recycled_pair
            state = state + recycled_state

            pair, state = self.template_embeddings(
                input.template_single_features,
                input.template_pair_features,
                input.template_torsions,
                input.template_coordinates,
                input.template_mask,
                pair,
                state,
                pair_crop=pair_crop,
                element_ids=element_ids,
                is_protein=is_protein,
            )
            msa, pair, frame_updates, torsion_stack, all_atom_coordinates, state, _, quaternions = self.trunk(
                token_ids,
                clustered_msa,
                extra_msa,
                pair,
                input_coordinates[:, :, :3],
                state,
                input.residue_indices,
                input.symmetry_ids,
                input.symmetry_subunits,
                input.symmetry_rotations,
                input.symmetry_metadata,
                input.bond_features,
                input.bond_distances,
                input.same_chain_matrix,
                input.chiral_constraints,
                motif,
                small_molecule_mask=small_molecule_mask,
                chemistry_rows=chemistry_rows,
                atom_frames=input.atom_frames,
                use_atom_frames=self.use_atom_frames,
                pair_crop=pair_crop,
                graph_top_k=graph_top_k,
            )
            if cycle + 1 < num_recycles:
                previous_msa = msa[:, 0]
                previous_pair = pair
                torsions = torsion_stack[-1]
                recycle_mask = None

        distogram_logits, logits_omega, logits_theta, logits_phi = self.distogram_head(pair)
        sequence_logits = self.sequence_head(msa)
        plddt_logits = self.plddt_head(state)
        pae_logits = self.pae_head(pair)
        pde_logits = self.pde_head(pair + pair.permute(0, 2, 1, 3))
        binder_probability = _binder_head_forward(self.binder_head, pae_logits, input.same_chain_matrix)
        optional = {"quaternions": quaternions} if self.get_quaternion else {}
        return RfDiffusionAAOutput(
            coordinates=all_atom_coordinates,
            backbone_frames=frame_updates.permute(1, 0, 2, 3, 4),
            torsions=torsion_stack.permute(1, 0, 2, 3, 4),
            distogram_logits=distogram_logits,
            omega_logits=logits_omega,
            theta_logits=logits_theta,
            phi_logits=logits_phi,
            sequence_logits=sequence_logits,
            pae_logits=pae_logits,
            pde_logits=pde_logits,
            binder_probability=binder_probability,
            plddt_logits=plddt_logits,
            msa=msa[:, 0],
            pair=pair,
            state=state,
            batch_size=[int(batch_size)],
            **optional,
        )

    @torch.no_grad()
    def sample(
        self,
        input: RfDiffusionAAInput,
        *,
        num_sampling_steps: int | None = None,
        final_step: int | None = None,
        partial_steps: int | None = None,
        translation_noise_scale: float | None = None,
        rotation_noise_scale: float | None = None,
        align_motif: bool | None = None,
        self_conditioning: bool | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionAASamplingOutput:
        r"""
        Run reverse diffusion over translations, rotations, and sequence identities.

        Args:
            input: Prepared RFdiffusion All-Atom features. Dense batches and variable-length
                batch-first ``NestedTensor`` batches are sampled natively in one batched pass.
            num_sampling_steps: Number of reverse-diffusion timesteps. ``None``
                uses ``config.diffuser.num_timesteps``.
            final_step: Last reverse timestep executed. ``None`` uses
                ``config.inference.final_step``.
            partial_steps: Optional partial-diffusion start timestep.
            translation_noise_scale: Translation-noise scale.
            rotation_noise_scale: Rotation-noise scale.
            align_motif: Whether each step aligns ``pX0`` to the fixed motif.
            self_conditioning: Whether predicted structures condition later steps.
            return_trajectory: Whether every step's coordinates and pLDDT are kept.
            generator: Optional PyTorch generator controlling all reverse-sampling and
                sequence-decoding draws. Batched calls draw for the packed batch, so the
                shared stream advances with the packed token order.

        Returns:
            A [`RfDiffusionAASamplingOutput`][] with final atom14 coordinates,
            decoded 72-class sequence one-hot features and token indices, pLDDT fraction, and an
            optional trajectory. Dense batch-one
            results use unbatched shapes; dense batches prepend ``B`` to every field; nested
            batches return batch-first ``NestedTensor`` fields matching the input token layout.
        """
        was_training = self.training
        self.eval()
        try:
            return self._sample_impl(
                input,
                num_sampling_steps=num_sampling_steps,
                final_step=final_step,
                partial_steps=partial_steps,
                translation_noise_scale=translation_noise_scale,
                rotation_noise_scale=rotation_noise_scale,
                align_motif=align_motif,
                self_conditioning=self_conditioning,
                return_trajectory=return_trajectory,
                generator=generator,
            )
        finally:
            self.train(was_training)

    def _assert_single_sequence_shape(
        self,
        *,
        clustered_msa: Tensor,
        extra_msa: Tensor,
        token_ids: Tensor,
        unmasked_token_ids: Tensor,
        coordinates: Tensor,
        torsions: Tensor,
        residue_indices: Tensor,
        bond_features: Tensor,
        bond_distances: Tensor,
        atom_frames: Tensor,
        template_single_features: Tensor,
        template_pair_features: Tensor,
        template_coordinates: Tensor,
        template_torsions: Tensor,
        template_mask: Tensor,
        same_chain_matrix: Tensor,
    ) -> None:
        r"""Validate the fixed single-sequence inference shapes."""
        preprocess = self.config.preprocess
        if isinstance(token_ids, NestedTensor):
            if not isinstance(clustered_msa, NestedTensor):
                fail(
                    "value_invalid", RequestRef("clustered_msa", type(clustered_msa).__name__), expected="NestedTensor"
                )
            batch = int(token_ids.shape[0])
            token_sizes = token_ids.element_sizes()
            if token_sizes.ndim != 2 or token_sizes.shape[1] != 1:
                fail("value_invalid", RequestRef("token_ids", str(tuple(token_ids.shape))))
            token_lengths = token_sizes[:, 0]
            checks: dict[str, tuple[Tensor, int, dict[int, int | None]]] = {
                "clustered_msa": (
                    clustered_msa,
                    3,
                    {0: 1, 1: None, 2: preprocess.clustered_msa_channels},
                ),
                "extra_msa": (
                    extra_msa,
                    3,
                    {0: 1, 1: None, 2: preprocess.extra_msa_channels},
                ),
                "token_ids": (token_ids, 1, {0: None}),
                "unmasked_token_ids": (unmasked_token_ids, 1, {0: None}),
                "coordinates": (coordinates, 3, {0: None, 1: NTOTAL, 2: 3}),
                "torsions": (torsions, 3, {0: None, 1: NTOTALDOFS, 2: 2}),
                "residue_indices": (residue_indices, 1, {0: None}),
                "bond_features": (bond_features, 2, {0: None, 1: None}),
                "bond_distances": (bond_distances, 2, {0: None, 1: None}),
                "atom_frames": (atom_frames, 3, {1: 3, 2: 2}),
                "template_single_features": (
                    template_single_features,
                    3,
                    {0: 1, 1: None, 2: preprocess.total_template_single_channels},
                ),
                "template_pair_features": (
                    template_pair_features,
                    4,
                    {0: 1, 1: None, 2: None, 3: preprocess.template_pair_channels},
                ),
                "template_coordinates": (template_coordinates, 3, {0: 1, 1: None, 2: 3}),
                "template_torsions": (
                    template_torsions,
                    3,
                    {0: 1, 1: None, 2: preprocess.template_torsion_channels},
                ),
                "template_mask": (template_mask, 3, {0: 1, 1: None, 2: None}),
                "same_chain_matrix": (same_chain_matrix, 2, {0: None, 1: None}),
            }
            for name, (tensor, rank, expected_sizes) in checks.items():
                if not isinstance(tensor, NestedTensor):
                    fail(
                        "value_invalid",
                        RequestRef(name, type(tensor).__name__),
                        expected="NestedTensor",
                    )
                sizes = tensor.element_sizes()
                if sizes.shape[0] != batch or sizes.ndim != 2 or sizes.shape[1] != rank:
                    fail("value_invalid", RequestRef(name, str(tuple(tensor.shape))))
                for column, expected in expected_sizes.items():
                    observed = sizes[:, column]
                    reference = token_lengths if expected is None else expected
                    if isinstance(reference, Tensor):
                        if not bool((observed == reference).all()):
                            fail("value_invalid", RequestRef(name, str(tuple(tensor.shape))))
                    elif not bool((observed == reference).all()):
                        fail("value_invalid", RequestRef(name, str(tuple(tensor.shape))))
            return
        B = int(token_ids.shape[0])
        L = int(token_ids.shape[1])
        A = int(atom_frames.shape[1])
        expected = {  # type: ignore
            "clustered_msa": (clustered_msa, (B, 1, L, preprocess.clustered_msa_channels)),
            "extra_msa": (extra_msa, (B, 1, L, preprocess.extra_msa_channels)),
            "token_ids": (token_ids, (B, L)),
            "unmasked_token_ids": (unmasked_token_ids, (B, L)),
            "coordinates": (coordinates, (B, L, NTOTAL, 3)),
            "torsions": (torsions, (B, L, NTOTALDOFS, 2)),
            "residue_indices": (residue_indices, (B, L)),
            "bond_features": (bond_features, (B, L, L)),
            "bond_distances": (bond_distances, (B, L, L)),
            "atom_frames": (atom_frames, (B, A, 3, 2)),
            "template_single_features": (
                template_single_features,
                (B, 1, L, preprocess.total_template_single_channels),
            ),
            "template_pair_features": (
                template_pair_features,
                (B, 1, L, L, preprocess.template_pair_channels),
            ),
            "template_coordinates": (template_coordinates, (B, 1, L, 3)),
            "template_torsions": (
                template_torsions,
                (B, 1, L, preprocess.template_torsion_channels),
            ),
            "template_mask": (template_mask, (B, 1, L, L)),
            "same_chain_matrix": (same_chain_matrix, (B, L, L)),
        }
        for name, (tensor, shape) in expected.items():  # type: ignore
            if tuple(tensor.shape) != shape:
                fail("value_invalid", RequestRef(name, str(tuple(tensor.shape))), expected=shape)

    def _feature_cycle(self, value: Tensor, cycle: int) -> Tensor:
        r"""Select a cycle slice when a feature tensor carries a cycle axis."""
        if value.ndim == 5:
            return value[:, min(cycle, value.shape[1] - 1)]
        return value

    def _make_diffuser(
        self,
        *,
        timesteps: int | None = None,
    ) -> RfDiffusionAAPoseDiffuser:
        r"""Build the configured translation and rotation forward diffuser."""
        config = self.config.diffuser
        num_timesteps = config.num_timesteps if timesteps is None else operator.index(timesteps)
        return RfDiffusionAAPoseDiffuser(
            num_timesteps=num_timesteps,
            beta_initial=config.beta_initial,
            beta_final=config.beta_final,
            min_rotation_sigma=config.min_rotation_sigma,
            max_rotation_sigma=config.max_rotation_sigma,
            min_rotation_beta=config.min_rotation_beta,
            max_rotation_beta=config.max_rotation_beta,
            translation_schedule_type=config.translation_schedule_type,
            rotation_schedule_type=config.rotation_schedule_type,
            so3_type=config.so3_type,
            coordinate_scale=config.coordinate_scale,
            truncation_level=config.truncation_level,
        )

    def _make_sampler(
        self,
        *,
        diffuser: RfDiffusionAAPoseDiffuser,
        L: int,
        visible: Tensor,
        amino_acid_decode_steps: int,
        translation_noise_scale: float | None = None,
        rotation_noise_scale: float | None = None,
        generator: torch.Generator | None,
    ) -> RfDiffusionAAReverseDiffusionSampler:
        r"""Build a length-specific reverse-diffusion sampler."""
        config = self.config
        diffuser_config = config.diffuser
        inference = config.inference
        return RfDiffusionAAReverseDiffusionSampler(
            num_timesteps=diffuser.num_timesteps,
            L=L,
            diffuser=diffuser,
            visible=visible,
            beta_initial=diffuser_config.beta_initial,
            beta_final=diffuser_config.beta_final,
            translation_schedule_type=diffuser_config.translation_schedule_type,
            so3_type=diffuser_config.so3_type,
            translation_noise_scale=(
                inference.translation_noise_scale if translation_noise_scale is None else float(translation_noise_scale)
            ),
            rotation_noise_scale=(
                inference.rotation_noise_scale if rotation_noise_scale is None else float(rotation_noise_scale)
            ),
            coordinate_scale=diffuser_config.coordinate_scale,
            amino_acid_decode_steps=amino_acid_decode_steps,
            generator=generator,
        )

    def _sample_impl(
        self,
        input: RfDiffusionAAInput,
        *,
        num_sampling_steps: int | None,
        final_step: int | None,
        partial_steps: int | None,
        translation_noise_scale: float | None,
        rotation_noise_scale: float | None,
        align_motif: bool | None,
        self_conditioning: bool | None,
        return_trajectory: bool,
        generator: torch.Generator | None,
    ) -> RfDiffusionAASamplingOutput:
        r"""Run batched reverse diffusion over backbone frames, torsions, and sequence tokens."""
        config = self.config
        inference = config.inference
        preprocess = config.preprocess
        token_reference = input.unmasked_token_ids
        nested = isinstance(token_reference, NestedTensor)
        if isinstance(token_reference, NestedTensor):
            token_offsets = token_reference.packed_offsets(device=token_reference.device, dtype=torch.long)
            token_lengths = token_offsets[1:] - token_offsets[:-1]
            batch = int(token_lengths.shape[0])
            total = int(token_offsets[-1].item()) if batch else 0
            max_length = int(token_lengths.max().item()) if batch else 0
            unbatched = False
        elif token_reference.ndim == 1:
            unbatched = True
            batch = 1
            max_length = int(token_reference.shape[0])
            total = max_length
        else:
            unbatched = False
            batch = int(token_reference.shape[0])
            max_length = int(token_reference.shape[1])
            total = batch * max_length
        device = input.coordinates.device
        dtype = input.coordinates.dtype
        token_ids = _flatten_token_field(input.token_ids, token_reference).to(device=device, dtype=torch.long)
        generated_mask = _flatten_token_field(input.generated_mask, token_reference).to(  # type: ignore
            device=device, dtype=torch.bool
        )
        small_molecule_mask = _flatten_token_field(input.small_molecule_mask, token_reference).to(  # type: ignore
            device=device, dtype=torch.bool
        )

        active_steps = (
            int(config.diffuser.num_timesteps) if num_sampling_steps is None else operator.index(num_sampling_steps)
        )
        if active_steps <= 0:
            fail("value_invalid", RequestRef("num_sampling_steps", str(active_steps)))
        partial_t = config.diffuser.partial_t if partial_steps is None else operator.index(partial_steps)
        if partial_t is not None and (partial_t <= 0 or partial_t > active_steps):
            fail("value_invalid", RequestRef("partial_steps", str(partial_t)))
        stop_t = int(inference.final_step if final_step is None else operator.index(final_step))
        start_t = active_steps if partial_t is None else int(partial_t)
        if not 1 <= stop_t <= start_t:
            fail("value_invalid", RequestRef("final_step", str(stop_t)))
        do_align = bool(inference.align_motif if align_motif is None else align_motif)
        do_self_cond = bool(inference.structure_self_conditioning if self_conditioning is None else self_conditioning)
        if translation_noise_scale is not None:
            inference = inference.clone()
            inference.translation_noise_scale = float(translation_noise_scale)
        if rotation_noise_scale is not None:
            inference = inference.clone()
            inference.rotation_noise_scale = float(rotation_noise_scale)
        diffuser = self._make_diffuser(timesteps=active_steps)
        amino_acid_decode_steps = min(int(config.diffuser.amino_acid_decode_steps), int(partial_t or 999))

        working_token_ids = token_ids.clone()
        working_token_ids[generated_mask] = TOKEN_INDEX["<mask>"]
        coordinates_values = _flatten_token_field(input.coordinates, token_reference).to(device=device, dtype=dtype)
        if partial_t is None and bool(generated_mask.any()):
            coordinates_values = _initial_coordinates_packed(coordinates_values, token_reference, generated_mask)
        fa_values, _coordinates_true = diffuser._diffuse_pose_packed(
            coordinates_values,
            token_reference,
            ~generated_mask,
            include_motif_sidechains=bool(preprocess.motif_sidechain_input),
            timesteps=range(1, start_t + 1),
            generator=generator,
        )
        noisy_coordinates = fa_values[-1, :, : len(AMINO_ACID_ATOM14_NAMES["ALA"])].clone()
        visible_field = _restore_token_field(~generated_mask, input.generated_mask, token_reference)
        sampler = self._make_sampler(
            diffuser=diffuser,
            L=max_length,
            visible=visible_field,
            amino_acid_decode_steps=amino_acid_decode_steps,
            translation_noise_scale=float(inference.translation_noise_scale),
            rotation_noise_scale=float(inference.rotation_noise_scale),
            generator=generator,
        )

        initial_sequence_one_hot = F.one_hot(working_token_ids, num_classes=RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES).to(
            dtype=dtype
        )
        previous_output: RfDiffusionAAOutput | None = None
        predicted_coordinates_stack: list[Tensor] = []
        noisy_coordinates_stack: list[Tensor] = []
        sequence_stack: list[Tensor] = []
        plddt_stack: list[Tensor] = []
        timesteps: list[int] = []
        next_sequence_state: Tensor | None = None
        plddt_fraction: Tensor | None = None

        for step, t in enumerate(range(start_t, stop_t - 1, -1)):
            rfi = self._step_features(
                input,
                token_reference,
                noisy_coordinates,
                working_token_ids,
                t,
                generated_mask,
                small_molecule_mask,
                dtype=dtype,
            )
            sequence_state = initial_sequence_one_hot.clone()
            if step > 0 and t != partial_t and do_self_cond:
                previous_output = cast(RfDiffusionAAOutput, previous_output)
                rfi = self._self_condition(rfi, previous_output, small_molecule_mask, token_reference)

            previous_output = self.forward(rfi, num_recycles=int(inference.num_recycles))
            predicted_coordinates = _flatten_token_field(previous_output.coordinates, token_reference)[
                :, : len(AMINO_ACID_ATOM14_NAMES["ALA"])
            ].to(device=device, dtype=dtype)
            sequence_logits = _flatten_token_field(previous_output.sequence_logits, token_reference).to(
                device=device, dtype=dtype
            )
            sequence_probabilities = F.softmax(sequence_logits / float(inference.sampling_temperature), dim=-1)
            if generator is not None and generator.device != sequence_probabilities.device:
                sampled_tokens = (
                    torch.multinomial(sequence_probabilities.to(generator.device), 1, generator=generator)
                    .squeeze(-1)
                    .to(device=sequence_probabilities.device)
                )
            else:
                sampled_tokens = torch.multinomial(sequence_probabilities, 1, generator=generator).squeeze(-1)
            predicted_sequence_one_hot = F.one_hot(sampled_tokens, num_classes=RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES).to(
                dtype=dtype
            )
            predicted_sequence_one_hot[~generated_mask] = initial_sequence_one_hot[~generated_mask]

            if nested:
                plddt_logits = previous_output.plddt_logits.values().to(device=device, dtype=dtype).reshape(total, -1)
            else:
                plddt_logits = (
                    previous_output.plddt_logits.permute(0, 2, 1).reshape(total, -1).to(device=device, dtype=dtype)
                )
            bin_count = plddt_logits.shape[-1]
            bin_weights = torch.linspace(
                1.0 / bin_count,
                1.0,
                bin_count,
                device=device,
                dtype=dtype,
            )
            plddt_fraction = (F.softmax(plddt_logits, dim=-1) * bin_weights).sum(dim=-1)

            if t > stop_t:
                next_noisy_coordinates, next_sequence_state, predicted_coordinates = sampler._get_next_pose_flat(
                    noisy_coordinates=noisy_coordinates,
                    predicted_coordinates=predicted_coordinates,
                    t=t,
                    diffusion_mask=~generated_mask,
                    sequence_state=sequence_state,
                    predicted_sequence_probs=predicted_sequence_one_hot,
                    align_motif=do_align,
                    include_motif_sidechains=bool(preprocess.motif_sidechain_input),
                )
                predicted_coordinates = predicted_coordinates.detach()
                next_noisy_coordinates = next_noisy_coordinates.detach().to(device=device, dtype=dtype)
                next_sequence_state = next_sequence_state.detach().to(device=device, dtype=dtype)
            else:
                predicted_coordinates = predicted_coordinates.clone()
                predicted_coordinates[~generated_mask] = noisy_coordinates[~generated_mask].to(
                    device=predicted_coordinates.device, dtype=predicted_coordinates.dtype
                )
                next_noisy_coordinates = predicted_coordinates.clone()
                next_sequence_state = predicted_sequence_one_hot.clone()

            predicted_coordinates_stack.append(predicted_coordinates.detach().cpu())
            noisy_coordinates_stack.append(next_noisy_coordinates.detach().cpu())
            sequence_stack.append(next_sequence_state.detach().cpu())
            plddt_stack.append(plddt_fraction.detach().cpu())
            timesteps.append(int(t))
            noisy_coordinates = next_noisy_coordinates

        final_sequence_state = cast(Tensor, next_sequence_state).clone().cpu()
        final_plddt = cast(Tensor, plddt_fraction)
        protein_classes = torch.tensor(
            [TOKEN_INDEX[token] for token in (*STANDARD_AMINO_ACID_TOKENS, "X", "<mask>")],
            dtype=torch.long,
        )
        protein_columns = torch.zeros(RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES, dtype=torch.bool)
        protein_columns[protein_classes] = True
        non_protein = ~protein_columns.to(final_sequence_state.device)
        mobile_rows = ~small_molecule_mask.cpu().to(final_sequence_state.device)
        final_sequence_state[mobile_rows] = final_sequence_state[mobile_rows].masked_fill(non_protein[None, :], 0)
        tokens = final_sequence_state.argmax(dim=-1)
        fallback = torch.tensor(
            [TOKEN_INDEX["<pad>"], TOKEN_INDEX["<unk>"], TOKEN_INDEX["X"], TOKEN_INDEX["<mask>"]],
            dtype=tokens.dtype,
            device=tokens.device,
        )
        tokens = torch.where(
            torch.isin(tokens, fallback),
            torch.full_like(tokens, TOKEN_INDEX["A"]),
            tokens,
        )

        denoised_flat = torch.flip(torch.stack(noisy_coordinates_stack, dim=0), dims=(0,))
        clean_flat = torch.flip(torch.stack(predicted_coordinates_stack, dim=0), dims=(0,))
        plddt_flat = torch.flip(torch.stack(plddt_stack, dim=0), dims=(0,))
        timeline = torch.tensor(list(reversed(timesteps)), dtype=torch.int64, device=device)

        trajectory = None
        if nested:
            assert isinstance(token_reference, NestedTensor)
            coordinates_out = token_reference.packed_with_static_tail(denoised_flat[0])
            sequence_indices_out = token_reference.packed_like(tokens)
            sequence_out = token_reference.packed_with_static_tail(
                F.one_hot(tokens, num_classes=RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES).to(dtype=dtype)
            )
            plddt_out = token_reference.packed_like(final_plddt.detach().cpu())
            if return_trajectory:
                clean_nested = token_reference.packed_with_static_tail(clean_flat.transpose(0, 1)).permute(
                    0, 2, 1, 3, 4
                )
                denoised_nested = token_reference.packed_with_static_tail(denoised_flat.transpose(0, 1)).permute(
                    0, 2, 1, 3, 4
                )
                plddt_nested = token_reference.packed_with_static_tail(plddt_flat.transpose(0, 1)).permute(0, 2, 1)
                timesteps_nested = timeline.unsqueeze(0).expand(batch, -1).clone()
                trajectory = RfDiffusionAATrajectory(
                    timesteps=timesteps_nested,
                    plddt_fraction=plddt_nested,
                    predicted_clean_coordinates=clean_nested,
                    next_step_coordinates=denoised_nested,
                    batch_size=[],
                )
            return RfDiffusionAASamplingOutput(
                coordinates=coordinates_out,
                sequence=sequence_out,
                sequence_indices=sequence_indices_out,
                plddt_fraction=plddt_out,
                trajectory=trajectory,
                batch_size=[],
            )
        if unbatched or batch == 1:
            length = max_length
            coordinates_out = denoised_flat[0].reshape(length, *denoised_flat.shape[2:])  # type: ignore
            sequence_indices_out = tokens.reshape(length)  # type: ignore
            sequence_out = F.one_hot(sequence_indices_out, num_classes=RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES).to(  # type: ignore
                dtype=dtype
            )
            plddt_out = final_plddt.detach().cpu().reshape(length)  # type: ignore
            if return_trajectory:
                trajectory = RfDiffusionAATrajectory(
                    timesteps=timeline,
                    plddt_fraction=plddt_flat,
                    predicted_clean_coordinates=clean_flat,
                    next_step_coordinates=denoised_flat,
                    batch_size=[],
                )
            return RfDiffusionAASamplingOutput(
                coordinates=coordinates_out,
                sequence=sequence_out,
                sequence_indices=sequence_indices_out,
                plddt_fraction=plddt_out,
                trajectory=trajectory,
                batch_size=[],
            )
        length = max_length
        steps = denoised_flat.shape[0]
        coordinates_out = denoised_flat[0].reshape(batch, length, *denoised_flat.shape[2:])  # type: ignore
        sequence_indices_out = tokens.reshape(batch, length)  # type: ignore
        sequence_out = F.one_hot(sequence_indices_out, num_classes=RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES).to(dtype=dtype)  # type: ignore
        plddt_out = final_plddt.detach().cpu().reshape(batch, length)  # type: ignore
        if return_trajectory:
            clean_batched = clean_flat.reshape(steps, batch, length, *clean_flat.shape[2:]).permute(1, 0, 2, 3, 4)
            denoised_batched = denoised_flat.reshape(steps, batch, length, *denoised_flat.shape[2:]).permute(
                1, 0, 2, 3, 4
            )
            plddt_batched = plddt_flat.reshape(steps, batch, length).permute(1, 0, 2)
            timesteps_batched = timeline.unsqueeze(0).expand(batch, -1).clone()
            trajectory = RfDiffusionAATrajectory(
                timesteps=timesteps_batched,
                plddt_fraction=plddt_batched,
                predicted_clean_coordinates=clean_batched,
                next_step_coordinates=denoised_batched,
                batch_size=[batch],
            )
        return RfDiffusionAASamplingOutput(
            coordinates=coordinates_out,
            sequence=sequence_out,
            sequence_indices=sequence_indices_out,
            plddt_fraction=plddt_out,
            trajectory=trajectory,
            batch_size=[batch],
        )

    def _self_condition(
        self,
        input: RfDiffusionAAInput,
        previous: RfDiffusionAAOutput,
        small_molecule_mask: Tensor,
        token_reference: Tensor,
    ) -> RfDiffusionAAInput:
        r"""Attach predicted backbone and template pair features for self-conditioning."""
        nested = isinstance(token_reference, NestedTensor)
        if isinstance(token_reference, NestedTensor):
            token_offsets = token_reference.packed_offsets(device=token_reference.device, dtype=torch.long)
            token_lengths = token_offsets[1:] - token_offsets[:-1]
            batch = int(token_lengths.shape[0])
            total = int(token_offsets[-1].item()) if batch else 0
            max_length = int(token_lengths.max().item()) if batch else 0
        else:
            if token_reference.ndim == 1:
                batch = 1
                max_length = int(token_reference.shape[0])
            else:
                batch = int(token_reference.shape[0])
                max_length = int(token_reference.shape[1])
            total = batch * max_length
        if nested:
            frame_values = previous.backbone_frames[:, -1].values()
        else:
            frame_values = previous.backbone_frames[:, -1].reshape(total, 3, 3)
        template_coordinates = self._wrap_template_field(
            frame_values[:, 1, :], input.template_coordinates, token_reference
        )
        pair_values = _template_pair_features_tokens(
            frame_values,
            token_reference,
            input.template_pair_features,
            small_molecule_mask,
            input.atom_frames,
        )
        if nested:
            assert isinstance(input.template_pair_features, NestedTensor)
            template_pair_features = input.template_pair_features.packed_with_static_tail(pair_values.unsqueeze(1))
        else:
            template_pair_features = pair_values.reshape(batch, max_length, max_length, -1).unsqueeze(1)  # type: ignore
        conditioned = cast(RfDiffusionAAInput, cast(TensorClass, input).clone(recurse=False))
        conditioned.template_coordinates = template_coordinates
        conditioned.template_pair_features = template_pair_features
        return conditioned

    def _step_features(
        self,
        input: RfDiffusionAAInput,
        token_reference: Tensor,
        coordinates14: Tensor,
        token_ids: Tensor,
        timestep: int,
        generated_mask: Tensor,
        small_molecule_mask: Tensor,
        *,
        dtype: torch.dtype,
    ) -> RfDiffusionAAInput:
        r"""Construct packed per-step reverse-diffusion features for dense or nested batches."""
        preprocess = self.config.preprocess
        device = coordinates14.device
        nested = isinstance(token_reference, NestedTensor)
        if isinstance(token_reference, NestedTensor):
            token_offsets = token_reference.packed_offsets(device=token_reference.device, dtype=torch.long)
            token_lengths = token_offsets[1:] - token_offsets[:-1]
            total = int(token_offsets[-1].item()) if int(token_lengths.shape[0]) else 0
        elif token_reference.ndim == 1:
            total = int(token_reference.shape[0])
        else:
            total = int(token_reference.shape[0]) * int(token_reference.shape[1])
        generated_mask = generated_mask.to(device=device, dtype=torch.bool).reshape(-1)
        small_molecule_mask = small_molecule_mask.to(device=device, dtype=torch.bool).reshape(-1)
        token_ids = token_ids.to(device=device, dtype=torch.long).reshape(-1)
        element_values = (
            _flatten_token_field(input.element_ids, token_reference).to(device=device, dtype=torch.long).reshape(-1)
            if input.element_ids is not None
            else None
        )
        element_positions = (
            (element_values >= 0) & (element_values < RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT)
            if element_values is not None
            else torch.zeros_like(token_ids, dtype=torch.bool)
        )
        size = len(TOKENS)
        one_hot = F.one_hot(token_ids.clamp(0, size - 1), num_classes=size).to(dtype=dtype)
        one_hot[element_positions] = 0
        num_indel_features = 1
        term = _flatten_token_field(
            input.terminus_types.to(device=device, dtype=torch.long), token_reference  # type: ignore
        ).reshape(-1)

        masked_msa_features = torch.zeros((total, preprocess.clustered_msa_channels), dtype=dtype, device=device)
        masked_msa_features[:, :size] = one_hot
        masked_msa_features[:, size : 2 * size] = one_hot
        masked_msa_features[:, 2 * size + 2 * num_indel_features] = (term == 1).to(dtype)
        masked_msa_features[:, 2 * size + 2 * num_indel_features + 1] = (term == 2).to(dtype)

        extra_msa = torch.zeros((total, preprocess.extra_msa_channels), dtype=dtype, device=device)
        extra_msa[:, :size] = one_hot
        extra_msa[:, size + num_indel_features] = (term == 1).to(dtype)
        extra_msa[:, size + num_indel_features + 1] = (term == 2).to(dtype)

        if self.config.inference.contig_as_guidepost:
            masked_msa_features[..., -2:] = 0
            extra_msa[..., -2:] = 0

        is_masked = token_ids == TOKEN_INDEX["<mask>"]
        template_single_tokens = torch.where(is_masked, torch.full_like(token_ids, TOKEN_INDEX["X"]), token_ids)
        template_single_features = F.one_hot(template_single_tokens, num_classes=size).to(dtype=dtype)
        template_single_features[element_positions] = 0
        strconf = torch.ones((total,), dtype=dtype, device=device)
        configured_steps = max(int(self.config.diffuser.num_timesteps), 1)
        strconf[generated_mask] = 1.0 - float(timestep) / float(configured_steps)
        template_single_features = torch.cat((template_single_features, strconf[:, None]), dim=-1)
        total_single_channels = preprocess.total_template_single_channels
        if total_single_channels > template_single_features.shape[-1]:
            padding = template_single_features.new_zeros(
                (total, total_single_channels - template_single_features.shape[-1])
            )
            template_single_features = torch.cat((template_single_features, padding), dim=-1)

        template_coordinates14 = coordinates14.to(dtype=dtype).clone()
        template_coordinates14[generated_mask, 3:, :] = float("nan")
        coordinate_pair = torch.full((total, NTOTAL, 3), float("nan"), dtype=dtype, device=device)
        coordinate_pair[:, : len(AMINO_ACID_ATOM14_NAMES["ALA"]), :] = template_coordinates14
        torsions_local, torsion_mask = _get_torsions_tokens(
            self.coordinate_converter,
            coordinate_pair,
            template_single_tokens,
            token_reference,
        )
        torsion_mask = torch.logical_and(torsion_mask, ~torch.isnan(torsions_local[..., 0]))
        torsions_local = torch.where(torch.isnan(torsions_local), torch.zeros_like(torsions_local), torsions_local)
        template_torsions = torch.cat((torsions_local, torsion_mask[..., None]), dim=-1).reshape(
            total, preprocess.template_torsion_channels
        )
        torsions = torch.zeros((total, NTOTALDOFS, 2), dtype=dtype, device=device)

        protein_motif_mask = (~generated_mask) & (~small_molecule_mask)
        coordinates = coordinate_pair.clone()
        coordinates[generated_mask & ~small_molecule_mask, 3:, :] = float("nan")
        coordinates[small_molecule_mask, len(AMINO_ACID_ATOM14_NAMES["ALA"]) :, :] = 0.0
        coordinates[protein_motif_mask, len(AMINO_ACID_ATOM14_NAMES["ALA"]) :, :] = 0.0

        token_fields = _restore_token_field(token_ids, input.token_ids, token_reference)
        unmasked_token_fields = _restore_token_field(token_ids, input.unmasked_token_ids, token_reference)
        element_field = (
            _restore_token_field(element_values, input.element_ids, token_reference)
            if element_values is not None
            else None
        )
        derived_rows = _chemistry_rows_from_tokens(unmasked_token_fields, element_field)
        if input.chemistry_rows is not None and element_field is None:
            existing_rows = (
                _flatten_token_field(input.chemistry_rows, token_reference)
                .to(device=device, dtype=torch.long)
                .reshape(-1)
            )
            derived_flat = (
                _flatten_token_field(derived_rows, token_reference).to(device=device, dtype=torch.long).reshape(-1)
            )
            chemistry_values = torch.where(small_molecule_mask, existing_rows, derived_flat)
            chemistry_field = _restore_token_field(chemistry_values, input.chemistry_rows, token_reference)
        else:
            chemistry_field = derived_rows
        clustered_msa = self._wrap_template_field(masked_msa_features, input.clustered_msa, token_reference)
        extra_msa_field = self._wrap_template_field(extra_msa, input.extra_msa, token_reference)
        template_single_field = self._wrap_template_field(
            template_single_features, input.template_single_features, token_reference
        )
        template_coordinates = self._wrap_template_field(
            torch.zeros((total, 3), dtype=dtype, device=device),
            input.template_coordinates,
            token_reference,
        )
        template_torsions_field = self._wrap_template_field(template_torsions, input.template_torsions, token_reference)
        template_pair_features = torch.zeros_like(input.template_pair_features, dtype=dtype)
        if nested:
            template_mask_ref = input.template_mask
            assert isinstance(template_mask_ref, NestedTensor)
            template_mask = template_mask_ref.packed_like(torch.ones_like(template_mask_ref.values(), dtype=torch.bool))
        else:
            if token_reference.ndim == 1:
                template_batch, template_length = 1, int(token_reference.shape[0])
            else:
                template_batch = int(token_reference.shape[0])
                template_length = int(token_reference.shape[1])
            template_mask = torch.ones(  # type: ignore
                (template_batch, 1, template_length, template_length),
                dtype=torch.bool,
                device=device,
            )
        coordinate_field = _restore_token_field(coordinates, input.coordinates, token_reference)
        torsions_field = _restore_token_field(torsions, input.torsions, token_reference)
        generated_field = _restore_token_field(generated_mask, input.generated_mask, token_reference)
        small_molecule_field = _restore_token_field(small_molecule_mask, input.small_molecule_mask, token_reference)
        motif_field = _restore_token_field(~generated_mask, input.motif_mask, token_reference)
        terminus_field = _restore_token_field(term, input.terminus_types, token_reference)

        return RfDiffusionAAInput(  # type: ignore
            clustered_msa=clustered_msa,
            extra_msa=extra_msa_field,
            token_ids=token_fields,
            unmasked_token_ids=unmasked_token_fields,
            element_ids=element_field,
            chemistry_rows=chemistry_field,
            coordinates=coordinate_field,
            torsions=torsions_field,
            residue_indices=input.residue_indices.to(device=device, dtype=torch.long),
            bond_features=input.bond_features.to(device=device, dtype=torch.long),
            bond_distances=input.bond_distances.to(device=device, dtype=dtype),
            chiral_constraints=input.chiral_constraints.to(device=device, dtype=dtype),
            atom_frames=input.atom_frames.to(device=device, dtype=torch.long),
            template_single_features=template_single_field,
            template_pair_features=template_pair_features,
            template_coordinates=template_coordinates,
            template_torsions=template_torsions_field,
            template_mask=template_mask,
            same_chain_matrix=input.same_chain_matrix.to(device=device, dtype=torch.long),
            generated_mask=generated_field,
            small_molecule_mask=small_molecule_field,
            terminus_types=terminus_field,
            motif_mask=motif_field,
            batch_size=[],
        )

    def _token_cycle(self, value: Tensor, cycle: int) -> Tensor:
        r"""Select a cycle slice of query sequence token indices."""
        if value.ndim == 3:
            return value[:, min(cycle, value.shape[1] - 1)]
        return value

    @staticmethod
    def _wrap_template_field(values: Tensor, reference: Tensor, token_reference: Tensor) -> Tensor:
        r"""Wrap per-token values into a template-axis field preserving batch layout."""
        if isinstance(token_reference, NestedTensor):
            assert isinstance(reference, NestedTensor)
            return reference.packed_with_static_tail(values.unsqueeze(1))
        if token_reference.ndim == 1:
            batch, max_length = 1, int(token_reference.shape[0])
        else:
            batch, max_length = int(token_reference.shape[0]), int(token_reference.shape[1])
        return values.reshape(batch, max_length, *values.shape[1:]).unsqueeze(1)


class RfDiffusionAATrunk(nn.Module):
    r"""Iterative MSA/pair/structure track followed by all-atom SE(3) refinement."""

    _gradient_checkpointing_func: Callable[..., Any] | None = None

    def __init__(
        self,
        coordinate_converter: RfDiffusionAACoordinateConverter,
        num_extra_blocks: int = 4,
        num_main_blocks: int = 12,
        num_refinement_blocks: int = 4,
        msa_size: int = 256,
        extra_msa_size: int = 64,
        pair_size: int = 128,
        hidden_size: int = 32,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        se3: dict | None = None,
        refiner_se3: dict | None = None,
        dropout: float = 0.15,
        all_atom_mask: Tensor | None = None,
        lennard_jones_parameters: Tensor | None = None,
        lennard_jones_correction_parameters: Tensor | None = None,
        num_bonds: Tensor | None = None,
        lennard_jones_linear: float = 0.6,
        use_same_chain: bool = False,
        enable_same_chain: bool = False,
        use_chiral_gradients: bool = True,
        use_lennard_jones_gradients: bool = False,
        refinement_top_k: int = 64,
        symmetrize_repeats: bool = False,
        repeat_length: int | None = None,
        symmetry_subsample_k: int | None = None,
        symmetry_method: str = "mean",
        fit: bool = False,
        translation_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if se3 is None:
            se3 = {}
        if refiner_se3 is None:
            refiner_se3 = {}
        self.num_extra_blocks = num_extra_blocks
        self.num_main_blocks = num_main_blocks
        self.num_refinement_blocks = num_refinement_blocks
        self.gradient_checkpointing = False
        for name, value in (
            ("all_atom_mask", all_atom_mask),
            ("lennard_jones_parameters", lennard_jones_parameters),
            ("lennard_jones_correction_parameters", lennard_jones_correction_parameters),
            ("num_bonds", num_bonds),
        ):
            if value is not None:
                self.register_buffer(name, value, persistent=False)
            else:
                setattr(self, name, None)
        self.lennard_jones_linear = lennard_jones_linear
        self.use_chiral_gradients = use_chiral_gradients
        self.use_lennard_jones_gradients = use_lennard_jones_gradients
        self.enable_same_chain = enable_same_chain
        self.fit = fit
        self.translation_scale = translation_scale
        self.refinement_top_k = refinement_top_k

        self.extra_blocks = nn.ModuleList(
            [
                RfDiffusionAATrunkBlock(
                    msa_size=extra_msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    msa_hidden_size=8,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    use_global_attention=True,
                    se3=se3,
                    extra_l1_features=3 if self.use_chiral_gradients else 0,
                    use_same_chain=use_same_chain,
                    enable_same_chain=enable_same_chain,
                    symmetrize_repeats=symmetrize_repeats,
                    repeat_length=repeat_length,
                    symmetry_subsample_k=symmetry_subsample_k,
                    symmetry_method=symmetry_method,
                    fit=fit,
                    translation_scale=translation_scale,
                )
                for _ in range(num_extra_blocks)
            ]
        )
        self.main_blocks = nn.ModuleList(
            [
                RfDiffusionAATrunkBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    use_global_attention=False,
                    se3=se3,
                    extra_l1_features=3 if self.use_chiral_gradients else 0,
                    use_same_chain=use_same_chain,
                    enable_same_chain=enable_same_chain,
                    symmetrize_repeats=symmetrize_repeats,
                    repeat_length=repeat_length,
                    symmetry_subsample_k=symmetry_subsample_k,
                    symmetry_method=symmetry_method,
                    fit=fit,
                    translation_scale=translation_scale,
                )
                for _ in range(num_main_blocks)
            ]
        )
        self.coordinate_converter = coordinate_converter
        if num_refinement_blocks > 0:
            extra_l0_features = 0
            extra_l1_features = 0
            if self.use_chiral_gradients:
                extra_l1_features += 3
            if self.use_lennard_jones_gradients:
                extra_l0_features += 2 * NTOTALDOFS
                extra_l1_features += 3
            self.refiner = RfDiffusionAAStructureUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                state_size=se3["output_scalar_size"],
                se3=refiner_se3,
                dropout=dropout,
                extra_l0_features=extra_l0_features,
                extra_l1_features=extra_l1_features,
            )

    def forward(
        self,
        unmasked_token_ids: Tensor,
        msa: Tensor,
        extra_msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        residue_indices: Tensor,
        symmetry_ids: Tensor | None,
        symmetry_subunits: Tensor | None,
        symmetry_rotations: Tensor | None,
        symmetry_metadata: Any,
        bond_features: Tensor,
        bond_distances: Tensor,
        same_chain_matrix: Tensor | None,
        chiral_constraints: Tensor,
        motif_mask: Tensor,
        small_molecule_mask: Tensor,
        chemistry_rows: Tensor | None = None,
        atom_frames: Tensor | None = None,
        use_atom_frames: bool = True,
        pair_crop: int = -1,
        graph_top_k: int = 0,
    ) -> tuple[Any, ...]:
        if not self.enable_same_chain:
            same_chain_matrix = None
        if chemistry_rows is None:
            chemistry_rows = _chemistry_rows_from_tokens(unmasked_token_ids, None)
        B, _, L = msa.shape[:3]
        asymmetric_unit_length = L // symmetry_subunits.shape[0] if symmetry_subunits is not None else L
        coordinate_steps: list[Tensor] = []
        torsion_steps: list[Tensor] = []
        quaternion_steps: list[Tensor] = []
        torsions: Tensor | None = None
        for block in self.extra_blocks:
            extra_l0 = None
            extra_l1 = None
            if self.use_chiral_gradients:
                extra_l1 = _chiral_constraint_gradient(coordinates, chiral_constraints)
            extra_msa, pair, coordinates, state, torsions, symmetry_subunits, quaternions = block(
                extra_msa,
                pair,
                coordinates,
                state,
                unmasked_token_ids,
                residue_indices,
                symmetry_ids,
                symmetry_subunits,
                symmetry_rotations,
                symmetry_metadata,
                bond_features,
                same_chain_matrix,
                top_k=graph_top_k,
                small_molecule_mask=small_molecule_mask,
                atom_frames=atom_frames,
                extra_l0=extra_l0,
                extra_l1=extra_l1,
                motif_mask=motif_mask,
                bond_distances=bond_distances,
                use_atom_frames=use_atom_frames,
                crop=pair_crop,
            )
            coordinate_steps.append(coordinates)
            torsion_steps.append(torsions)
            quaternion_steps.append(quaternions)

        for block in self.main_blocks:
            extra_l0 = None
            extra_l1 = None
            if self.use_chiral_gradients:
                extra_l1 = _chiral_constraint_gradient(coordinates, chiral_constraints)
            msa, pair, coordinates, state, torsions, symmetry_subunits, quaternions = block(
                msa,
                pair,
                coordinates,
                state,
                unmasked_token_ids,
                residue_indices,
                symmetry_ids,
                symmetry_subunits,
                symmetry_rotations,
                symmetry_metadata,
                bond_features,
                same_chain_matrix,
                top_k=graph_top_k,
                small_molecule_mask=small_molecule_mask,
                atom_frames=atom_frames,
                extra_l0=extra_l0,
                extra_l1=extra_l1,
                motif_mask=motif_mask,
                bond_distances=bond_distances,
                use_atom_frames=use_atom_frames,
                crop=pair_crop,
            )
            coordinate_steps.append(coordinates)
            torsion_steps.append(torsions)
            quaternion_steps.append(quaternions)

        torsions = cast(Tensor, torsions)
        _, all_atom_coordinates = _compute_all_atom(
            self.coordinate_converter, unmasked_token_ids, coordinates, torsions
        )

        for _ in range(self.num_refinement_blocks):
            extra_l0 = None
            extra_l1: list[Tensor] = []  # type: ignore
            if self.use_lennard_jones_gradients:
                dljdxyz, dljdalpha = self._lennard_jones_features(
                    unmasked_token_ids,
                    coordinates,
                    torsions,
                    bond_features,
                    bond_distances,
                    chemistry_rows,
                )
                if isinstance(dljdalpha, NestedTensor):
                    alpha_values = dljdalpha.values()
                    extra_l0 = dljdalpha.packed_with_static_tail(
                        alpha_values.reshape(alpha_values.shape[0], -1)
                    ).detach()
                else:
                    extra_l0 = dljdalpha.reshape(B, L, 2 * NTOTALDOFS).detach()
                extra_l1.append(dljdxyz.detach())  # type: ignore
            if self.use_chiral_gradients:
                extra_l1.append(_chiral_constraint_gradient(coordinates, chiral_constraints))  # type: ignore
            if extra_l1:
                if isinstance(extra_l1[0], NestedTensor):
                    extra_l1_tensor = torch.cat([item.values() for item in extra_l1], dim=1)
                else:
                    extra_l1_tensor = torch.cat(extra_l1, dim=-2)  # type: ignore
                extra_l1_features = extra_l1_tensor
            else:
                extra_l1_features = None
            coordinates, state, torsions, quaternions = self._call_block(
                self.refiner,
                msa,
                pair,
                coordinates.detach(),
                state,
                residue_indices,
                small_molecule_mask,
                bond_features,
                bond_distances,
                atom_frames,
                motif_mask,
                extra_l0,
                extra_l1_features,
                use_atom_frames=use_atom_frames,
                top_k=self.refinement_top_k,
            )
            if symmetry_subunits is not None and symmetry_subunits.shape[0] > 1:
                motif_coordinates = coordinates
                coordinates = apply_coordinate_symmetry(
                    coordinates,
                    asymmetric_unit_length,
                    symmetry_subunits,
                    symmetry_rotations,  # type: ignore
                    self.fit,
                    self.translation_scale,
                )
                coordinates = _restore_motif_coordinates(coordinates, motif_coordinates, motif_mask)
            coordinate_steps.append(coordinates)
            torsion_steps.append(torsions)
            quaternion_steps.append(quaternions)

        _, all_atom_coordinates = _compute_all_atom(
            self.coordinate_converter, unmasked_token_ids, coordinates, torsions
        )
        coordinates = torch.stack(coordinate_steps, dim=0)
        torsion_steps_tensor = torch.stack(torsion_steps, dim=0)
        quaternions = torch.stack(quaternion_steps, dim=1)
        return (
            msa,
            pair,
            coordinates,
            torsion_steps_tensor,
            all_atom_coordinates.clone(),
            state,
            symmetry_subunits,
            quaternions,
        )

    def _call_block(self, block: nn.Module, *args: Any, **kwargs: Any) -> Any:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            if self._gradient_checkpointing_func is None:
                raise RuntimeError("gradient checkpointing function is not configured")
            return self._gradient_checkpointing_func(partial(block.__call__, **kwargs), *args)
        return block(*args, **kwargs)

    def _lennard_jones_features(
        self,
        tokens: Tensor,
        backbone_coordinates: Tensor,
        alpha: Tensor,
        token_bond_types: Tensor,
        topological_bond_distances: Tensor,
        chemistry_rows: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Compute Lennard-Jones gradients, including inside inference mode."""
        if chemistry_rows is None:
            chemistry_rows = _chemistry_rows_from_tokens(tokens, None)

        def compute() -> tuple[Tensor, Tensor]:
            return _lennard_jones_gradient_tokens(
                tokens.detach().clone(),
                backbone_coordinates.detach().clone(),
                alpha.detach().clone(),
                self.coordinate_converter,
                token_bond_types.detach().clone(),
                topological_bond_distances.detach().clone(),
                self.all_atom_mask.detach().clone(),  # type: ignore
                self.lennard_jones_parameters.detach().clone(),  # type: ignore
                self.lennard_jones_correction_parameters.detach().clone(),  # type: ignore
                self.num_bonds.detach().clone(),  # type: ignore
                self.lennard_jones_linear,
                chemistry_rows.detach().clone(),
            )

        if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
            with torch.inference_mode(False), torch.enable_grad():
                coordinate_gradients, torsion_gradients = compute()
                return coordinate_gradients.detach().clone(), torsion_gradients.detach().clone()
        coordinate_gradients, torsion_gradients = compute()
        return coordinate_gradients.detach(), torsion_gradients.detach()


class RfDiffusionAAMsaEmbeddings(nn.Module):
    r"""Embed the latent MSA, query sequence, pair geometry, and state."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 32,
        input_size: int = 0,
        min_position: int = -32,
        max_position: int = 32,
        max_atom_position: int = 8,
        use_same_chain: bool = False,
        enable_same_chain: bool = False,
    ) -> None:
        if input_size == 0:
            input_size = 2 * len(TOKENS) + 4
        super().__init__()
        self.msa_projection = nn.Linear(input_size, msa_size)
        self.element_projection = nn.Linear(RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT, msa_size, bias=False)
        self.query_embedding = nn.Embedding(RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES, msa_size)
        self.pair_left_embedding = nn.Embedding(RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES, pair_size)
        self.pair_right_embedding = nn.Embedding(RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES, pair_size)
        self.relative_position_embedding = RfDiffusionAARelativePositionEmbedding(
            pair_size,
            min_position=min_position,
            max_position=max_position,
            max_atom_position=max_atom_position,
            use_same_chain=use_same_chain,
            enable_same_chain=enable_same_chain,
        )
        self.state_embedding = nn.Embedding(RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES, state_size)
        self.enable_same_chain = enable_same_chain

    def forward(
        self,
        msa: Tensor,
        sequence: Tensor,
        residue_index: Tensor,
        token_bond_types: Tensor,
        topological_bond_distances: Tensor,
        chain_pair_mask: Tensor | None = None,
        element_ids: Tensor | None = None,
        small_molecule_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not self.enable_same_chain:
            chain_pair_mask = None
        msa = self._embed_msa(msa, sequence, element_ids)
        pair = self._embed_pair(
            sequence,
            residue_index,
            token_bond_types,
            topological_bond_distances,
            chain_pair_mask=chain_pair_mask,
            small_molecule_mask=small_molecule_mask,
            element_ids=element_ids,
        )
        state = self._embed_state(sequence, element_ids)
        return msa, pair, state

    def _embed_msa(self, msa: Tensor, sequence: Tensor, element_ids: Tensor | None = None) -> Tensor:
        query = _embed_token_table(self.query_embedding, sequence, element_ids)
        element = _element_one_hot(element_ids, dtype=msa.dtype)
        if isinstance(msa, NestedTensor):
            values = self.msa_projection(msa.values())
            if element is not None:
                element_values = element.values() if isinstance(element, NestedTensor) else element
                values = values + self.element_projection(element_values).unsqueeze(1)
            query_values = query.values() if isinstance(query, NestedTensor) else query
            return msa.packed_with_static_tail(values + query_values.unsqueeze(1))
        num_alignments = msa.shape[1]
        msa = self.msa_projection(msa)
        if element is not None:
            msa = msa + self.element_projection(element).unsqueeze(1)
        return msa + query.unsqueeze(1).expand(-1, num_alignments, -1, -1)

    def _embed_pair(
        self,
        sequence: Tensor,
        residue_index: Tensor,
        token_bond_types: Tensor,
        topological_bond_distances: Tensor,
        chain_pair_mask: Tensor | None = None,
        small_molecule_mask: Tensor | None = None,
        element_ids: Tensor | None = None,
    ) -> Tensor:
        left = _embed_token_table(self.pair_left_embedding, sequence, element_ids)
        right = _embed_token_table(self.pair_right_embedding, sequence, element_ids)
        position = self.relative_position_embedding(
            sequence,
            residue_index,
            token_bond_types,
            topological_bond_distances,
            chain_pair_mask=chain_pair_mask,
            small_molecule_mask=small_molecule_mask,
        )
        if isinstance(position, NestedTensor):
            assert isinstance(sequence, NestedTensor)
            row, col = _token_pair_indices(sequence, position)
            left_values = left.values() if isinstance(left, NestedTensor) else left
            right_values = right.values() if isinstance(right, NestedTensor) else right
            return position.packed_like(position.values() + left_values[col] + right_values[row])
        return left[:, None] + right[:, :, None] + position

    def _embed_state(self, sequence: Tensor, element_ids: Tensor | None = None) -> Tensor:
        return _embed_token_table(self.state_embedding, sequence, element_ids)


class RfDiffusionAAExtraMsaEmbeddings(nn.Module):
    r"""Embed the extra MSA track."""

    def __init__(self, msa_size: int = 256, input_size: int = len(TOKENS) + 3) -> None:
        super().__init__()
        self.msa_projection = nn.Linear(input_size, msa_size)
        self.element_projection = nn.Linear(RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT, msa_size, bias=False)
        self.query_embedding = nn.Embedding(RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES, msa_size)

    def forward(
        self,
        msa: Tensor,
        sequence: Tensor,
        _residue_index: Tensor | None = None,
        element_ids: Tensor | None = None,
    ) -> Tensor:
        query = _embed_token_table(self.query_embedding, sequence, element_ids)
        element = _element_one_hot(element_ids, dtype=msa.dtype)
        if isinstance(msa, NestedTensor):
            values = self.msa_projection(msa.values())
            if element is not None:
                element_values = element.values() if isinstance(element, NestedTensor) else element
                values = values + self.element_projection(element_values).unsqueeze(1)
            query_values = query.values() if isinstance(query, NestedTensor) else query
            return msa.packed_with_static_tail(values + query_values.unsqueeze(1))
        num_alignments = msa.shape[1]
        msa = self.msa_projection(msa)
        if element is not None:
            msa = msa + self.element_projection(element).unsqueeze(1)
        return msa + query.unsqueeze(1).expand(-1, num_alignments, -1, -1)


class RfDiffusionAABondEmbeddings(nn.Module):
    r"""Embed discrete bond-type pair features."""

    def __init__(self, pair_size: int = 128, num_bond_types: int | None = None) -> None:
        super().__init__()
        if num_bond_types is None:
            num_bond_types = len(cast(Any, get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)).num2btype)
        self.num_bond_types = num_bond_types
        self.projection = nn.Linear(num_bond_types, pair_size)

    def forward(self, token_bond_types: Tensor) -> Tensor:
        onehot = _one_hot(token_bond_types, self.num_bond_types, dtype=self.projection.weight.dtype)
        return self.projection(onehot)


class RfDiffusionAAMsaPairRecycling(nn.Module):
    r"""Recycle the MSA and pair tracks from the previous cycle."""

    def __init__(self, msa_size: int = 256, pair_size: int = 128, state_size: int = 32, radial_size: int = 64) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.distance_projection = nn.Linear(radial_size, pair_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        torsions: Tensor,
        recycle_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair)
        cas = coordinates[:, :, 1]
        if isinstance(cas, NestedTensor):
            ca_distances = _uniform_radial_basis(_cdist(cas, cas))
        else:
            batch, length = cas.shape[:2]
            ca_distances = _uniform_radial_basis(_cdist(cas, cas)).reshape(batch, length, length, -1)
        if recycle_mask is not None:
            ca_distances = recycle_mask[..., None].to(dtype=ca_distances.dtype) * ca_distances
        pair = pair + self.distance_projection(ca_distances)
        return msa, pair, state


class RfDiffusionAAAllTrackRecycling(nn.Module):
    r"""Recycle MSA, pair, state, and side-chain torsion features."""

    def __init__(self, msa_size: int = 256, pair_size: int = 128, state_size: int = 32, radial_size: int = 64) -> None:
        super().__init__()
        self.state_norm = LayerNorm(state_size)
        self.distance_projection = nn.Linear(radial_size + state_size * 2, pair_size)
        self.pair_norm = LayerNorm(pair_size)
        self.torsion_projection = nn.Linear(2 * NTOTALDOFS, msa_size)
        self.msa_norm = LayerNorm(msa_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        torsions: Tensor,
        recycle_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        state = self.state_norm(state)
        ca_or_p = coordinates[:, :, 1].contiguous()
        distance = _uniform_radial_basis(_cdist(ca_or_p, ca_or_p))
        if recycle_mask is not None:
            distance = recycle_mask[..., None].to(dtype=distance.dtype) * distance
        left = _expand_to_reference(state.unsqueeze(2), distance)
        right = _expand_to_reference(state.unsqueeze(1), distance)
        distance = torch.cat((distance, left, right), dim=-1)
        distance = self.distance_projection(distance)
        pair = distance + self.pair_norm(pair)
        torsion_channels = 2 * NTOTALDOFS
        if isinstance(torsions, NestedTensor):
            flat_torsions = torsions.flatten(-2)
            torsion = self.torsion_projection(flat_torsions)
        else:
            batch = torsions.shape[0]
            torsion = self.torsion_projection(torsions.reshape(batch, -1, torsion_channels))
        msa = torsion + self.msa_norm(msa)
        return msa, pair, state


class RfDiffusionAATemplateEmbedder(nn.Module):
    r"""Embed and mix template pair, single, and torsion features into query features."""

    def __init__(
        self,
        template_single_channels: int,
        template_pair_channels: int,
        torsion_channels: int,
        pair_size: int = 128,
        state_size: int = 32,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        head_size: int = 16,
        dropout: float = 0.25,
        symmetrize_repeats: bool = False,
        repeat_length: int | None = None,
        symmetry_subsample_k: int = 1,
        symmetry_method: str = "mean",
        main_repeat_block: int | None = None,
        copy_main_repeat_template: bool = False,
    ) -> None:
        super().__init__()
        self.main_repeat_block = main_repeat_block
        self.copy_main_repeat_template = copy_main_repeat_template
        self.repeat_length = repeat_length
        self.template_projection = nn.Linear(template_single_channels * 2 + template_pair_channels, template_size)
        self.element_left_projection = nn.Linear(RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT, template_size, bias=False)
        self.element_right_projection = nn.Linear(RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT, template_size, bias=False)
        self.template_pair_stack = RfDiffusionAATemplatePairStack(
            num_blocks=num_blocks,
            template_size=template_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
            template_single_channels=template_single_channels,
            state_size=state_size,
            dropout=dropout,
            symmetrize_repeats=symmetrize_repeats,
            repeat_length=repeat_length,
            symmetry_subsample_k=symmetry_subsample_k,
            symmetry_method=symmetry_method,
        )
        self.pair_attention = Attention(pair_size, template_size, num_attention_heads, head_size, pair_size)
        self.single_input_projection = nn.Linear(template_single_channels + torsion_channels, template_size)
        self.single_element_projection = nn.Linear(RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT, template_size, bias=False)
        self.single_output_projection = nn.Linear(template_size, template_size)
        self.single_attention = Attention(state_size, template_size, num_attention_heads, head_size, state_size)

    def forward(
        self,
        template_single_features: Tensor,
        template_pair_features: Tensor,
        template_torsions: Tensor,
        template_coordinates: Tensor,
        template_mask: Tensor,
        pair: Tensor,
        state: Tensor,
        *,
        pair_crop: int = -1,
        element_ids: Tensor | None = None,
        is_protein: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        element_one_hot = _element_one_hot(element_ids, dtype=template_single_features.dtype)
        templates = self._embed_template_pair(template_single_features, template_pair_features, element_one_hot)
        radial_features = self._template_radial_features(template_coordinates, template_mask, template_pair_features)
        templates = self.template_pair_stack(
            templates,
            radial_features,
            template_single_features,
            pair_crop=pair_crop,
            element_one_hot=element_one_hot,
        )
        if self.copy_main_repeat_template:
            templates = _copy_main_repeat_protein_2d(
                templates,
                is_protein,
                cast(int, self.repeat_length),
                cast(int, self.main_repeat_block),
            )
        single_features = torch.cat((template_single_features, template_torsions), dim=-1)
        if isinstance(single_features, NestedTensor):
            assert isinstance(template_single_features, NestedTensor)
            hidden = self.single_input_projection(single_features.values())
            if element_one_hot is not None:
                element_values = (
                    element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
                )
                hidden = hidden + self.single_element_projection(element_values).unsqueeze(1)
            single_features = single_features.packed_with_static_tail(self.single_output_projection(F.relu(hidden)))
        else:
            hidden = self.single_input_projection(single_features)
            if element_one_hot is not None:
                element = element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
                hidden = hidden + self.single_element_projection(element).unsqueeze(1)
            single_features = self.single_output_projection(F.relu(hidden))
        if self.copy_main_repeat_template:
            single_features = _copy_main_repeat_protein_1d(
                single_features,
                is_protein,
                cast(int, self.repeat_length),
                cast(int, self.main_repeat_block),
            )
        if isinstance(state, NestedTensor) or any(
            isinstance(value, NestedTensor) for value in (templates, single_features, pair, template_single_features)
        ):
            single_query = state.unsqueeze(2)
            single_key_value = single_features.permute(0, 2, 1, 3)
            out = _attention_forward(self.single_attention, single_query, single_key_value, single_key_value)
            state = state + out.squeeze(-2)
            pair_query = pair.unsqueeze(-2)
            templates_key_value = templates.permute(0, 2, 3, 1, 4)
            out = _attention_forward(self.pair_attention, pair_query, templates_key_value, templates_key_value)
            pair = pair + out.squeeze(-2)
            return pair, state
        B, T, L, _ = template_single_features.shape
        state = state.reshape(B * L, 1, -1)
        single_features = single_features.permute(0, 2, 1, 3).reshape(B * L, T, -1)
        out = self.single_attention(state, single_features, single_features).reshape(B, L, -1)
        state = state.reshape(B, L, -1) + out
        pair = pair.reshape(B * L * L, 1, -1)
        templates = templates.permute(0, 2, 3, 1, 4).reshape(B * L * L, T, -1)
        out = self.pair_attention(pair, templates, templates).reshape(B, L, L, -1)
        pair = pair.reshape(B, L, L, -1) + out
        return pair, state

    def _embed_template_pair(
        self,
        template_single_features: Tensor,
        template_pair_features: Tensor,
        element_one_hot: Tensor | None = None,
    ) -> Tensor:
        if isinstance(template_single_features, NestedTensor) or isinstance(template_pair_features, NestedTensor):
            assert isinstance(template_single_features, NestedTensor)
            assert isinstance(template_pair_features, NestedTensor)
            if template_single_features.ragged_dims == (1,) and template_pair_features.ragged_dims == (1, 2):
                offsets = template_single_features.packed_offsets(device=template_single_features.device)
                lengths = offsets.diff()
                pair_offsets = template_pair_features.packed_offsets(device=template_pair_features.device)
                batch = template_pair_features.packed_batch_indices(device=template_pair_features.device)
                local = torch.arange(batch.numel(), device=batch.device) - pair_offsets[batch]
                row = offsets[batch] + local // lengths[batch]
                col = offsets[batch] + local % lengths[batch]
                single_values = template_single_features.values()
                pair_values = template_pair_features.values()
                left, right = single_values[row], single_values[col]
                values = self.template_projection(torch.cat((pair_values, left, right), -1))
                if element_one_hot is not None:
                    element_values = (
                        element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
                    )
                    contributions = (
                        self.element_left_projection(element_values)[row]
                        + self.element_right_projection(element_values)[col]
                    )
                    values = values + contributions.unsqueeze(1)
                return template_pair_features.packed_with_static_tail(values)
            if not template_single_features.ragged_dims and not template_pair_features.ragged_dims:
                single_dense = template_single_features.values()
                pair_dense = template_pair_features.values()
                length = single_dense.shape[2]
                left = single_dense.unsqueeze(3).expand(-1, -1, -1, length, -1)
                right = single_dense.unsqueeze(2).expand(-1, -1, length, -1, -1)
                out = self.template_projection(torch.cat((pair_dense, left, right), -1))
                if element_one_hot is not None:
                    element = element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
                    out = (
                        out
                        + self.element_left_projection(element).unsqueeze(1).unsqueeze(3)
                        + self.element_right_projection(element).unsqueeze(1).unsqueeze(2)
                    )
                return template_pair_features.packed_with_static_tail(out)
            sizes = template_single_features.element_sizes(device=template_single_features.device)
            depths, lengths = sizes[:, 0].long(), sizes[:, 1].long()
            single_offsets = torch.cat((lengths.new_zeros(1), (depths * lengths).cumsum(0)))
            pair_counts = depths * lengths.square()
            pair_offsets = torch.cat((lengths.new_zeros(1), pair_counts.cumsum(0)))
            batch = torch.repeat_interleave(torch.arange(lengths.numel(), device=lengths.device), pair_counts)
            local = torch.arange(batch.numel(), device=lengths.device) - pair_offsets[batch]
            width = lengths[batch]
            template_idx = local // (width * width)
            cell = local % (width * width)
            row = single_offsets[batch] + template_idx * width + cell // width
            col = single_offsets[batch] + template_idx * width + cell % width
            single_values = template_single_features.values()
            pair_values = template_pair_features.values()
            values = self.template_projection(torch.cat((pair_values, single_values[row], single_values[col]), -1))
            if element_one_hot is not None:
                elem_offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
                e_row = elem_offsets[batch] + cell // width
                e_col = elem_offsets[batch] + cell % width
                element_values = (
                    element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
                )
                values = (
                    values
                    + self.element_left_projection(element_values)[e_row]
                    + self.element_right_projection(element_values)[e_col]
                )
            return template_pair_features.packed_with_static_tail(values)
        length = template_single_features.shape[2]
        left = template_single_features.unsqueeze(3).expand(-1, -1, -1, length, -1)
        right = template_single_features.unsqueeze(2).expand(-1, -1, length, -1, -1)
        templates = torch.cat((template_pair_features, left, right), -1)
        out = self.template_projection(templates)
        if element_one_hot is not None:
            element = element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
            left_e = self.element_left_projection(element).unsqueeze(1).unsqueeze(3)
            right_e = self.element_right_projection(element).unsqueeze(1).unsqueeze(2)
            out = out + left_e + right_e
        return out

    def _template_radial_features(
        self,
        template_coordinates: Tensor,
        template_mask: Tensor,
        pair_reference: Tensor | None = None,
    ) -> Tensor:
        if isinstance(template_coordinates, NestedTensor) or isinstance(template_mask, NestedTensor):
            assert isinstance(template_mask, NestedTensor)
            assert isinstance(pair_reference, NestedTensor)
            if isinstance(template_coordinates, NestedTensor):
                if template_coordinates.ragged_dims == (1,) and pair_reference.ragged_dims == (1, 2):
                    offsets = template_coordinates.packed_offsets(device=template_coordinates.device)
                    lengths = offsets.diff()
                    pair_offsets = pair_reference.packed_offsets(device=pair_reference.device)
                    batch = pair_reference.packed_batch_indices(device=pair_reference.device)
                    local = torch.arange(batch.numel(), device=batch.device) - pair_offsets[batch]
                    row = offsets[batch] + local // lengths[batch]
                    col = offsets[batch] + local % lengths[batch]
                    coordinates = template_coordinates.values()
                elif not template_coordinates.ragged_dims and not pair_reference.ragged_dims:
                    coords_d = template_coordinates.values()
                    bs, nt, nl = coords_d.shape[:3]
                    coords_flat = coords_d.reshape(bs * nt, nl, 3).contiguous()
                    mask_flat = template_mask.values().reshape(bs * nt, nl, nl)
                    rad = _uniform_radial_basis(_cdist(coords_flat, coords_flat)) * mask_flat[..., None]
                    return pair_reference.packed_with_static_tail(rad.reshape(bs, nt, nl, nl, -1))
                else:
                    sizes = template_coordinates.element_sizes(device=template_coordinates.device)
                    depths, lengths = sizes[:, 0].long(), sizes[:, 1].long()
                    c_offsets = torch.cat((lengths.new_zeros(1), (depths * lengths).cumsum(0)))
                    p_counts = depths * lengths.square()
                    p_offsets = torch.cat((lengths.new_zeros(1), p_counts.cumsum(0)))
                    batch = torch.repeat_interleave(torch.arange(lengths.numel(), device=lengths.device), p_counts)
                    local = torch.arange(batch.numel(), device=lengths.device) - p_offsets[batch]
                    width = lengths[batch]
                    t_idx = local // (width * width)
                    cell = local % (width * width)
                    row = c_offsets[batch] + t_idx * width + cell // width
                    col = c_offsets[batch] + t_idx * width + cell % width
                    coordinates = template_coordinates.values()
            else:
                device = template_mask.device
                mask_offsets = template_mask.packed_offsets(device=device, dtype=torch.long)
                lengths = mask_offsets[1:] - mask_offsets[:-1]
                batch = int(lengths.shape[0])
                total = int(mask_offsets[-1].item()) if batch else 0
                pair_offsets = torch.cat(
                    (
                        torch.zeros(1, dtype=torch.long, device=device),
                        torch.cumsum(lengths * lengths, dim=0),
                    )
                )
                total_pairs = int(pair_offsets[-1].item())
                pair_batch = torch.repeat_interleave(
                    torch.arange(batch, device=device, dtype=torch.long),
                    lengths * lengths,
                )
                local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets[pair_batch]
                length_per_pair = lengths[pair_batch]
                row = mask_offsets[pair_batch] + local // length_per_pair
                col = mask_offsets[pair_batch] + local % length_per_pair
                coordinates = template_coordinates.reshape(total, *template_coordinates.shape[-2:])
            distances = torch.linalg.vector_norm(coordinates[row] - coordinates[col], dim=-1)
            mask_values = template_mask.values()
            features = (
                _uniform_radial_basis(distances) * mask_values.to(_uniform_radial_basis(distances).dtype)[..., None]
            )
            return pair_reference.packed_with_static_tail(features)
        batch_size, num_templates, num_tokens = template_coordinates.shape[:3]
        template_coordinates = template_coordinates.reshape(batch_size * num_templates, num_tokens, 3).contiguous()
        template_mask = template_mask.reshape(batch_size * num_templates, num_tokens, num_tokens)
        return _uniform_radial_basis(_cdist(template_coordinates, template_coordinates)) * template_mask[..., None]


class RfDiffusionAATemplatePairStack(nn.Module):
    r"""Stack of template pair-update blocks with a final layer norm."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        head_size: int = 32,
        template_single_channels: int = 0,
        state_size: int = 32,
        dropout: float = 0.25,
        symmetrize_repeats: bool = False,
        repeat_length: int | None = None,
        symmetry_subsample_k: int = 1,
        symmetry_method: str = "mean",
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.single_projection = nn.Linear(template_single_channels, state_size)
        self.element_projection = nn.Linear(RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT, state_size, bias=False)
        self.blocks = nn.ModuleList(
            [
                RfDiffusionAAPairUpdate(
                    pair_size=template_size,
                    num_attention_heads=num_attention_heads,
                    head_size=head_size,
                    state_size=state_size,
                    dropout=dropout,
                    symmetrize_repeats=symmetrize_repeats,
                    repeat_length=repeat_length,
                    symmetry_subsample_k=symmetry_subsample_k,
                    symmetry_method=symmetry_method,
                )
                for _ in range(num_blocks)
            ]
        )
        self.output_norm = LayerNorm(template_size)

    def forward(
        self,
        templates: Tensor,
        radial_features: Tensor,
        template_single_features: Tensor,
        *,
        pair_crop: int = -1,
        element_one_hot: Tensor | None = None,
    ) -> Tensor:
        if isinstance(templates, NestedTensor) or any(
            isinstance(value, NestedTensor) for value in (radial_features, template_single_features)
        ):
            assert isinstance(template_single_features, NestedTensor)
            state = self.single_projection(template_single_features.values())
            if element_one_hot is not None:
                element_values = (
                    element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
                )
                state = state + self.element_projection(element_values).unsqueeze(1)
            state = template_single_features.packed_with_static_tail(state)
            for block in self.blocks:
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    templates = self._gradient_checkpointing_func(
                        block.__call__, templates, radial_features, state, pair_crop
                    )
                else:
                    templates = block(templates, radial_features, state, pair_crop)
            return templates.packed_like(self.output_norm(templates.values()))  # type: ignore
        batch_size, num_templates, num_tokens = templates.shape[:3]
        templates = templates.reshape(batch_size * num_templates, num_tokens, num_tokens, -1)
        single_features = template_single_features.reshape(batch_size * num_templates, num_tokens, -1)
        state = self.single_projection(single_features)
        if element_one_hot is not None:
            element = element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
            element = (
                element.unsqueeze(1)
                .expand(batch_size, num_templates, num_tokens, -1)
                .reshape(batch_size * num_templates, num_tokens, -1)
            )
            state = state + self.element_projection(element)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                templates = self._gradient_checkpointing_func(
                    block.__call__, templates, radial_features, state, pair_crop
                )
            else:
                templates = block(templates, radial_features, state, pair_crop)
        return self.output_norm(templates).reshape(batch_size, num_templates, num_tokens, num_tokens, -1)


class RfDiffusionAATrunkBlock(nn.Module):
    r"""One combined MSA, pair, and structure update block."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        radial_size: int = 64,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        use_global_attention: bool = False,
        hidden_size: int = 32,
        msa_hidden_size: int | None = None,
        min_position: int = -32,
        max_position: int = 32,
        max_atom_position: int = 8,
        dropout: float = 0.15,
        se3: dict | None = None,
        extra_l0_features: int = 0,
        extra_l1_features: int = 0,
        use_same_chain: bool = False,
        enable_same_chain: bool = False,
        symmetrize_repeats: bool = False,
        repeat_length: int | None = None,
        symmetry_subsample_k: int | None = None,
        symmetry_method: str = "mean",
        fit: bool = False,
        translation_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if se3 is None:
            se3 = {"input_scalar_size": 32, "output_scalar_size": 16, "edge_size": 32}
        if msa_hidden_size is None:
            msa_hidden_size = hidden_size
        self.gradient_checkpointing = False
        self.fit = fit
        self.translation_scale = translation_scale
        self.relative_position_embedding = RfDiffusionAARelativePositionEmbedding(
            radial_size,
            min_position=min_position,
            max_position=max_position,
            max_atom_position=max_atom_position,
            use_same_chain=use_same_chain,
            enable_same_chain=enable_same_chain,
        )
        self.msa_update = RfDiffusionAAMsaUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            radial_size=radial_size,
            num_attention_heads=num_msa_attention_heads,
            state_size=se3["output_scalar_size"],
            use_global_attention=use_global_attention,
            head_size=msa_hidden_size,
            dropout=dropout,
        )
        self.msa_to_pair = RfDiffusionAAOuterProductUpdate(msa_size, pair_size, hidden_size // 2)
        self.pair_update = RfDiffusionAAPairUpdate(
            pair_size=pair_size,
            num_attention_heads=num_pair_attention_heads,
            radial_size=radial_size,
            state_size=se3["output_scalar_size"],
            head_size=hidden_size,
            dropout=dropout,
            symmetrize_repeats=symmetrize_repeats,
            repeat_length=repeat_length,
            symmetry_subsample_k=symmetry_subsample_k,
            symmetry_method=symmetry_method,
        )
        self.structure_update = RfDiffusionAAStructureUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            radial_size=radial_size,
            state_size=se3["output_scalar_size"],
            se3=se3,
            dropout=dropout,
            extra_l0_features=extra_l0_features,
            extra_l1_features=extra_l1_features,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        unmasked_token_ids: Tensor,
        residue_indices: Tensor,
        symmetry_ids: Tensor | None,
        symmetry_subunits: Tensor | None,
        symmetry_rotations: Tensor | None,
        symmetry_metadata: Any,
        bond_features: Tensor,
        same_chain_matrix: Tensor | None,
        motif_mask: Tensor,
        bond_distances: Tensor,
        small_molecule_mask: Tensor,
        top_k: int = 128,
        atom_frames: Tensor | None = None,
        extra_l0: Tensor | None = None,
        extra_l1: Tensor | None = None,
        use_atom_frames: bool = True,
        crop: int = -1,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor]:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            msa, pair, coordinates, state, torsions, quaternions = self._gradient_checkpointing_func(
                self._forward_updates,
                msa,
                pair,
                coordinates,
                state,
                unmasked_token_ids,
                residue_indices,
                bond_features,
                bond_distances,
                same_chain_matrix,
                small_molecule_mask,
                atom_frames,
                motif_mask,
                extra_l0,
                extra_l1,
                use_atom_frames,
                top_k,
                crop,
            )
        else:
            msa, pair, coordinates, state, torsions, quaternions = self._forward_updates(
                msa,
                pair,
                coordinates,
                state,
                unmasked_token_ids,
                residue_indices,
                bond_features,
                bond_distances,
                same_chain_matrix,
                small_molecule_mask,
                atom_frames,
                motif_mask,
                extra_l0,
                extra_l1,
                use_atom_frames,
                top_k,
                crop,
            )

        if symmetry_subunits is not None and symmetry_subunits.shape[0] > 1:
            motif_coordinates = coordinates
            coordinates, pair, symmetry_subunits = update_coordinate_symmetry_subunits(
                coordinates,
                pair,
                symmetry_ids,  # type: ignore
                symmetry_subunits,
                symmetry_rotations,  # type: ignore
                symmetry_metadata,
                self.fit,
                self.translation_scale,
            )
            coordinates = _restore_motif_coordinates(coordinates, motif_coordinates, motif_mask)
        return msa, pair, coordinates, state, torsions, symmetry_subunits, quaternions

    def _forward_updates(
        self,
        msa: Tensor,
        pair: Tensor,
        coordinates: Tensor,
        state: Tensor,
        unmasked_token_ids: Tensor,
        residue_indices: Tensor,
        bond_features: Tensor,
        bond_distances: Tensor,
        same_chain_matrix: Tensor | None,
        small_molecule_mask: Tensor,
        atom_frames: Tensor | None,
        motif_mask: Tensor,
        extra_l0: Tensor | None,
        extra_l1: Tensor | None,
        use_atom_frames: bool,
        top_k: int,
        crop: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        ca = coordinates[:, :, 1].contiguous()
        radial_features = _uniform_radial_basis(_cdist(ca, ca)) + self.relative_position_embedding(
            unmasked_token_ids,
            residue_indices,
            bond_features,
            bond_distances,
            same_chain_matrix,
            small_molecule_mask=small_molecule_mask,
        )
        msa = self.msa_update(msa, pair, radial_features, state)
        pair = self.msa_to_pair(msa, pair)
        pair = self.pair_update(pair, radial_features, state, crop)
        coordinates, state, torsions, quaternions = self.structure_update(
            msa,
            pair,
            coordinates.detach(),
            state,
            residue_indices,
            small_molecule_mask,
            bond_features,
            bond_distances,
            atom_frames,
            motif_mask,
            extra_l0,
            extra_l1,
            use_atom_frames,
            top_k=top_k,
        )
        return msa, pair, coordinates, state, torsions, quaternions


class RfDiffusionAAMsaUpdate(nn.Module):
    r"""Update the MSA track with row/column attention biased by pair and state features."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        state_size: int = 16,
        radial_size: int = 64,
        head_size: int = 32,
        dropout: float = 0.15,
        use_global_attention: bool = False,
    ) -> None:
        super().__init__()
        self.pair_norm = LayerNorm(pair_size)
        self.radial_projection = nn.Linear(radial_size, pair_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, msa_size)
        self.row_dropout = AxialDropout(broadcast_dim=1, probability=dropout)
        self.row_attention = AxialMsaRowAttentionWithBias(
            msa_size,
            pair_size,
            num_attention_heads,
            head_size,
        )
        column_attention = AxialMsaColumnGlobalAttention if use_global_attention else AxialMsaColumnAttention
        self.column_attention = column_attention(msa_size, num_attention_heads, head_size)
        self.transition = AxialTransition(msa_size, 4, dropout=dropout)

    def forward(self, msa: Tensor, pair: Tensor, radial_features: Tensor, state: Tensor) -> Tensor:
        pair = self.pair_norm(pair)
        pair = pair + self.radial_projection(radial_features)
        if isinstance(msa, NestedTensor):
            state = self.state_projection(self.state_norm(state))
            values = msa.values().clone()
            values[:, 0, :] = values[:, 0, :] + state.values()
            msa = msa.packed_like(values)
            row_update = self.row_attention(msa, pair)
            if isinstance(row_update, NestedTensor):
                row_update = msa.packed_like(self.row_dropout(row_update).values().reshape_as(msa.values()))  # type: ignore
            else:
                row_update = self.row_dropout(row_update)
            msa = msa + row_update
            column_update = self.column_attention(msa)
            if isinstance(column_update, NestedTensor):
                column_update = msa.packed_like(column_update.values().reshape_as(msa.values()))  # type: ignore
            msa = msa + column_update
            transition_update = self.transition(msa)
            if isinstance(transition_update, NestedTensor):
                transition_update = msa.packed_like(transition_update.values().reshape_as(msa.values()))  # type: ignore
            return msa + transition_update
        B, _, L = msa.shape[:3]
        state = self.state_norm(state)
        state = self.state_projection(state).reshape(B, 1, L, -1)
        msa = msa.type_as(state)
        msa = msa.index_add(1, torch.tensor([0], device=state.device), state)
        msa = msa + self.row_dropout(self.row_attention(msa, pair))
        msa = msa + self.column_attention(msa)
        msa = msa + self.transition(msa)
        return msa


class RfDiffusionAARelativePositionEmbedding(nn.Module):
    r"""Add relative sequence and atom-bond positional encodings to pair features."""

    def __init__(
        self,
        pair_size: int,
        min_position: int = -32,
        max_position: int = 32,
        max_atom_position: int = 8,
        use_same_chain: bool = False,
        enable_same_chain: bool = False,
    ) -> None:
        super().__init__()
        self.min_position = min_position
        self.max_position = max_position
        self.max_atom_position = max_atom_position
        self.num_residue_bins = abs(min_position) + max_position + 2
        self.num_atom_bins = max_atom_position + 2
        self.residue_embedding = nn.Embedding(self.num_residue_bins, pair_size)
        self.atom_embedding = nn.Embedding(self.num_atom_bins, pair_size)
        self.enable_same_chain = enable_same_chain
        if use_same_chain or enable_same_chain:
            self.chain_embedding = nn.Embedding(2, pair_size)

    def forward(
        self,
        sequence: Tensor,
        residue_index: Tensor,
        token_bond_types: Tensor,
        topological_bond_distances: Tensor,
        chain_pair_mask: Tensor | None = None,
        small_molecule_mask: Tensor | None = None,
    ) -> Tensor:
        if small_molecule_mask is None:
            small_molecule_mask_values = sequence == TOKEN_INDEX["OTHER"]
        else:
            small_molecule_mask_values = small_molecule_mask.to(device=sequence.device, dtype=torch.bool)
        residue_distances, atom_distances = _relative_position_distances(
            residue_index,
            token_bond_types,
            topological_bond_distances,
            small_molecule_mask_values,
            min_residue_position=self.min_position,
            max_residue_position=self.max_position,
            max_atom_position=self.max_atom_position,
        )

        residue_bins = torch.arange(self.min_position, self.max_position + 1, device=sequence.device)
        residue_bin_indices = torch.bucketize(residue_distances, residue_bins).long()

        atom_bins = torch.arange(0, self.max_atom_position + 1, device=sequence.device)
        atom_bin_indices = torch.bucketize(atom_distances, atom_bins).long()
        if isinstance(residue_bin_indices, NestedTensor):
            residue_embedding = self.residue_embedding(residue_bin_indices.values())
            atom_embedding = self.atom_embedding(atom_bin_indices.values())
            out = residue_bin_indices.packed_with_static_tail(residue_embedding + atom_embedding)
        else:
            residue_embedding = self.residue_embedding(residue_bin_indices)
            atom_embedding = self.atom_embedding(atom_bin_indices)
            out = residue_embedding + atom_embedding

        if self.enable_same_chain and chain_pair_mask is not None:
            if isinstance(out, NestedTensor):
                if isinstance(chain_pair_mask, NestedTensor):
                    chain = self.chain_embedding(chain_pair_mask.values().long())
                else:
                    chain = self.chain_embedding(chain_pair_mask.long())
                out = out.packed_like(out.values() + chain)
            else:
                out = out + self.chain_embedding(chain_pair_mask.long())
        return out


class RfDiffusionAAOuterProductUpdate(nn.Module):
    r"""Update pair features from outer products of MSA representations."""

    def __init__(self, msa_size: int = 256, pair_size: int = 128, hidden_size: int = 16) -> None:
        super().__init__()
        self.input_norm = LayerNorm(msa_size)
        self.left_projection = nn.Linear(msa_size, hidden_size)
        self.right_projection = nn.Linear(msa_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size * hidden_size, pair_size)

    def forward(self, msa: Tensor, pair: Tensor) -> Tensor:
        msa = self.input_norm(msa)
        left = self.left_projection(msa)
        right = self.right_projection(msa)
        if isinstance(msa, NestedTensor) and 0 in msa.ragged_dims:
            depth = msa.element_sizes(device=msa.device)[:, 0]
            right = right / depth[:, None, None, None]
        else:
            right = right / float(msa.shape[1])
        out = torch.einsum("bsli,bsmj->blmij", left, right).flatten(-2)
        return pair + self.output_projection(out)


class RfDiffusionAAPairUpdate(nn.Module):
    r"""Update pair features with state gating, triangle updates, and axial attention."""

    def __init__(
        self,
        pair_size: int = 128,
        num_attention_heads: int = 4,
        head_size: int = 32,
        state_hidden_size: int = 16,
        radial_size: int = 64,
        state_size: int = 32,
        dropout: float = 0.15,
        symmetrize_repeats: bool = False,
        repeat_length: int | None = None,
        symmetry_subsample_k: int | None = None,
        symmetry_method: str = "mean",
    ) -> None:
        super().__init__()
        self.symmetrize_repeats = symmetrize_repeats
        self.repeat_length = repeat_length
        self.symmetry_subsample_k = symmetry_subsample_k
        self.symmetry_method = symmetry_method
        self.state_norm = LayerNorm(state_size)
        self.left_projection = nn.Linear(state_size, state_hidden_size)
        self.right_projection = nn.Linear(state_size, state_hidden_size)
        self.gate_projection = nn.Linear(state_hidden_size * state_hidden_size, pair_size)
        self.radial_projection = nn.Linear(radial_size, pair_size)
        self.row_dropout = AxialDropout(broadcast_dim=-3, probability=dropout)
        self.column_dropout = AxialDropout(broadcast_dim=-2, probability=dropout)
        self.triangle_multiplication_outgoing = LengthNormalizedTriangleMultiplication(
            pair_size, head_size, direction="outgoing"
        )
        self.triangle_multiplication_incoming = LengthNormalizedTriangleMultiplication(
            pair_size, head_size, direction="incoming"
        )
        self.row_attention = BiasedAxialAttention(pair_size, pair_size, num_attention_heads, head_size, is_row=True)
        self.column_attention = BiasedAxialAttention(pair_size, pair_size, num_attention_heads, head_size, is_row=False)
        self.transition = AxialTransition(pair_size, 2, dropout=dropout)

    def forward(
        self,
        pair: Tensor,
        radial_features: Tensor,
        state: Tensor,
        crop: int = -1,
    ) -> Tensor:
        radial_features = self.radial_projection(radial_features)
        gate = _pair_gate(self, state, pair)
        if isinstance(radial_features, NestedTensor):
            radial_features = radial_features.packed_like(gate.values() * radial_features.values())
        else:
            radial_features = gate * radial_features
        token_reference: Tensor | None = state if isinstance(pair, NestedTensor) else None
        pair = _striped_pair_update(
            lambda x, y: self.row_dropout(self.triangle_multiplication_outgoing(x)), pair, radial_features, crop
        )
        pair = _striped_pair_update(
            lambda x, y: self.row_dropout(self.triangle_multiplication_incoming(x)), pair, radial_features, crop
        )
        pair = _striped_pair_update(
            lambda x, y: self.row_dropout(self.row_attention(x, y)), pair, radial_features, crop
        )
        pair = _striped_pair_update(
            lambda x, y: self.column_dropout(self.column_attention(x, y)), pair, radial_features, crop
        )
        pair = _striped_pair_transition(self.transition, pair, crop)
        if self.symmetrize_repeats:
            if token_reference is not None:
                pair = _apply_nested_pair_symmetry(
                    cast(NestedTensor, pair),
                    token_reference,
                    cast(int, self.repeat_length),
                    cast(int, self.symmetry_subsample_k),
                    self.symmetry_method,
                )
            else:
                pair = apply_pair_symmetry(
                    pair,
                    method=self.symmetry_method,
                    repeat_length=cast(int, self.repeat_length),
                    neighbor_count=cast(int, self.symmetry_subsample_k),
                )
        return pair


class RfDiffusionAAStructureUpdate(nn.Module):
    r"""Update backbone frames and side-chain torsions with an SE(3) transformer."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 16,
        radial_size: int = 64,
        se3: dict | None = None,
        extra_l0_features: int = 0,
        extra_l1_features: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if se3 is None:
            se3 = {"input_scalar_size": 32, "output_scalar_size": 16, "edge_size": 32}
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.state_norm = LayerNorm(state_size)
        self.node_projection = nn.Linear(msa_size + state_size, se3["input_scalar_size"])
        self.node_transition = AxialTransition(se3["input_scalar_size"], 2, dropout=dropout)
        self.node_norm = LayerNorm(se3["input_scalar_size"])
        self.edge_projection = nn.Linear(pair_size + radial_size + 1, se3["edge_size"])
        self.edge_transition = AxialTransition(se3["edge_size"], 2, dropout=dropout)
        self.edge_norm = LayerNorm(se3["edge_size"])

        se3_args = se3.copy()
        se3_args["input_scalar_size"] += extra_l0_features
        se3_args["input_vector_size"] += extra_l1_features
        self.se3_transformer = Se3Transformer(**se3_args)
        self.torsion_head = RfDiffusionAASidechainPredictor(
            msa_size,
            se3["output_scalar_size"],
            128,
            profile=ChemistryProfile.ALL_ATOM_NON_CIF_TRP,
        )
        self.extra_l0_features = extra_l0_features
        self.extra_l1_features = extra_l1_features

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        rotation_mask: Tensor,
        token_bond_types: Tensor,
        topological_bond_distances: Tensor,
        frame_atom_index: Tensor,
        motif_mask: Tensor,
        extra_l0: Tensor | None = None,
        extra_l1: Tensor | None = None,
        use_atom_frames: bool = True,
        top_k: int = 128,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        with torch.autocast(device_type=msa.device.type, enabled=False):
            sequence = msa[:, 0]
            nested = isinstance(sequence, NestedTensor)
            if nested:
                total_tokens = int(sequence.values().shape[0])
            else:
                batch_size, _, num_tokens = msa.shape[:3]
            token_features = self.msa_norm(sequence)
            pair = self.pair_norm(pair)
            state = self.state_norm(state)

            node = torch.cat((token_features, state), dim=-1)
            node = self.node_projection(node)
            node = node + self.node_transition(node)
            node = self.node_norm(node)

            neighbor = _sequence_separation(residue_index, token_bond_types, topological_bond_distances, rotation_mask)
            ca = backbone_coordinates[:, :, 1].contiguous()
            radial_features = _uniform_radial_basis(_cdist(ca, ca))
            edge = torch.cat((pair, radial_features, neighbor), dim=-1)
            edge = self.edge_projection(edge)
            edge = edge + self.edge_transition(edge)
            edge = self.edge_norm(edge)

            graph, edge_features = (
                make_topk_graph(backbone_coordinates[:, :, 1, :], edge, residue_index, top_k=top_k)
                if top_k > 0
                else make_full_graph(backbone_coordinates[:, :, 1, :], edge, residue_index)
            )

            if use_atom_frames:
                frame_coordinate_values = _replace_small_molecule_frames(
                    (
                        backbone_coordinates.values()
                        if nested
                        else backbone_coordinates.reshape(-1, *backbone_coordinates.shape[-2:])
                    ),
                    rotation_mask,
                    _flatten_token_field(rotation_mask, rotation_mask),
                    frame_atom_index,
                )
                if nested:
                    frame_coordinates = backbone_coordinates.packed_like(frame_coordinate_values)  # type: ignore
                else:
                    frame_coordinates = frame_coordinate_values.reshape_as(backbone_coordinates)
                l1_features = frame_coordinates - frame_coordinates[:, :, 1, :].unsqueeze(2)
            else:
                l1_features = backbone_coordinates - backbone_coordinates[:, :, 1, :].unsqueeze(2)

            if nested:
                l1_values = l1_features.values()
                if extra_l1 is not None:
                    extra_values = extra_l1.values() if isinstance(extra_l1, NestedTensor) else extra_l1
                    l1_values = torch.cat((l1_values, extra_values), dim=1)
                node_values = node.values().unsqueeze(-1)
                if extra_l0 is not None:
                    extra_values = extra_l0.values() if isinstance(extra_l0, NestedTensor) else extra_l0
                    node_values = torch.cat((node_values, extra_values.unsqueeze(-1)), dim=1)
                shift = self.se3_transformer(graph, node_values, l1_values, edge_features)
                state = state.packed_with_static_tail(shift["0"].squeeze(-1))  # type: ignore
                offset_values = shift["1"].reshape(total_tokens, 2, 3)
                motif_values = (
                    motif_mask.values().bool()
                    if isinstance(motif_mask, NestedTensor)
                    else motif_mask.bool().reshape(-1)
                )
                offset_values = offset_values.masked_fill(motif_values[:, None, None], 0.0)
                translation = offset_values[:, 0, :] / 10.0
                rotation = offset_values[:, 1, :] / 100.0
                norm = torch.sqrt(1 + torch.sum(rotation * rotation, dim=-1, keepdim=True))
                quaternion = torch.cat((torch.ones_like(rotation[:, :1]), rotation), dim=-1) / norm
                rotations_values = _quaternion_matrices(quaternion)
                rotation_mask_values = (
                    rotation_mask.values().bool()
                    if isinstance(rotation_mask, NestedTensor)
                    else rotation_mask.bool().reshape(-1)
                )
                eye = torch.eye(3, device=rotations_values.device, dtype=rotations_values.dtype).expand(
                    total_tokens, 3, 3
                )
                rotations_values = torch.where(rotation_mask_values[:, None, None], eye, rotations_values)
                coordinate_values = backbone_coordinates.values()
                vectors = coordinate_values - coordinate_values[:, 1:2, :]
                rotated_values = torch.einsum("tij,taj->tai", rotations_values, vectors)
                new_coordinate_values = rotated_values + coordinate_values[:, 1:2, :] + translation[:, None, :]
                backbone_coordinates = backbone_coordinates.packed_with_static_tail(new_coordinate_values)  # type: ignore
                quaternions = sequence.packed_with_static_tail(quaternion)  # type: ignore
            else:
                l1_features = l1_features.reshape(batch_size * num_tokens, -1, 3)
                if extra_l1 is not None:
                    l1_features = torch.cat((l1_features, extra_l1.reshape(batch_size * num_tokens, -1, 3)), dim=1)
                if extra_l0 is not None:
                    node = torch.cat((node, extra_l0), dim=2)
                shift = self.se3_transformer(
                    graph, node.reshape(batch_size * num_tokens, -1, 1), l1_features, edge_features
                )
                state = shift["0"].reshape(batch_size, num_tokens, -1)
                offset = shift["1"].reshape(batch_size, num_tokens, 2, 3)
                offset = offset.masked_fill(motif_mask.bool()[..., None, None], 0)
                translation = offset[:, :, 0, :] / 10
                rotation_parameters = offset[:, :, 1, :] / 100.0
                norm = torch.sqrt(1 + torch.sum(rotation_parameters * rotation_parameters, dim=-1, keepdim=True))
                quaternions = (
                    torch.cat((torch.ones_like(rotation_parameters[..., :1]), rotation_parameters), dim=-1) / norm
                )
                relative_coordinates = backbone_coordinates - backbone_coordinates[:, :, 1:2, :]
                rotations = _quaternion_matrices(quaternions)
                eye = torch.eye(3, device=rotations.device, dtype=rotations.dtype).expand(batch_size, num_tokens, 3, 3)
                rotations = torch.where(rotation_mask.reshape(batch_size, num_tokens, 1, 1), eye, rotations)
                rotated = torch.einsum("blij,blaj->blai", rotations, relative_coordinates)
                backbone_coordinates = rotated + backbone_coordinates[:, :, 1:2, :] + translation[:, :, None, :]

            torsions = _sidechain_torsion_forward(self.torsion_head, sequence, state)
            return backbone_coordinates, state, torsions, quaternions


class RfDiffusionAACoordinateConverter(nn.Module):
    r"""Convert backbone frames and torsion angles into all-atom coordinate frames."""

    torsion_indices: Tensor
    torsion_can_flip: Tensor
    ref_angles: Tensor
    base_indices: Tensor
    base_transforms: Tensor
    base_coordinates: Tensor

    def __init__(self) -> None:
        super().__init__()
        rows = torch.tensor(
            chemistry_profile.canonical_chemistry_rows(ChemistryProfile.ALL_ATOM_CIF_TRP),
            dtype=torch.long,
            device="cpu",
        )
        chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
        self.register_buffer("torsion_indices", chemistry.torsion_indices[rows], persistent=False)
        self.register_buffer("torsion_can_flip", chemistry.torsion_can_flip[rows].to(torch.int32), persistent=False)
        self.register_buffer("ref_angles", chemistry.reference_angles[rows], persistent=False)
        self.register_buffer("base_indices", chemistry.base_indices[rows], persistent=False)
        self.register_buffer("base_transforms", chemistry.RTs_by_torsion[rows], persistent=False)
        self.register_buffer("base_coordinates", chemistry.xyzs_in_base_frame[rows], persistent=False)

    def compute_all_atom(
        self, sequence_tokens: Tensor, backbone_coordinates: Tensor, torsions: Tensor
    ) -> tuple[Tensor, Tensor]:
        r"""Compute torsional frames and all-atom coordinates for each token."""
        batch_size, num_tokens = backbone_coordinates.shape[:2]
        is_nucleic = is_nucleic_token(sequence_tokens)
        rotations, translations = rigid_from_3_points(
            backbone_coordinates[..., 0, :],
            backbone_coordinates[..., 1, :],
            backbone_coordinates[..., 2, :],
            is_nucleic,
        )
        backbone_frames = torch.eye(4, device=rotations.device, dtype=rotations.dtype).repeat(
            batch_size, num_tokens, 1, 1
        )
        backbone_frames[:, :, :3, :3] = rotations
        backbone_frames[:, :, :3, 3] = translations

        def rotate_frame(prefix: Tensor, index: int) -> Tensor:
            torsion_index = index + 3 if index >= 9 else index
            return torch.einsum(
                "brij,brjk,brkl->bril",
                prefix,
                self.base_transforms[sequence_tokens, index, :],
                make_rotation_x(torsions[:, :, torsion_index, :]),
            )

        omega_frame = rotate_frame(backbone_frames, 0)
        phi_frame = rotate_frame(backbone_frames, 1)
        psi_frame = rotate_frame(backbone_frames, 2)
        base_coordinates = self.base_coordinates[sequence_tokens]
        nc_reference = 0.5 * (base_coordinates[:, :, 2, :3] + base_coordinates[:, :, 0, :3])
        ca_reference = base_coordinates[:, :, 1, :3]
        cb_reference = base_coordinates[:, :, 4, :3]
        cb_rotation_axis_1 = torch.cross(cb_reference - ca_reference, nc_reference - ca_reference, dim=-1)
        cb_rotation_axis_1 = cb_rotation_axis_1 / (torch.linalg.norm(cb_rotation_axis_1, dim=-1, keepdim=True) + 1e-8)
        nc_vector = base_coordinates[:, :, 2, :3] - base_coordinates[:, :, 0, :3]
        nc_perp = nc_vector - (
            torch.sum(nc_vector * nc_reference, dim=-1, keepdim=True)
            / torch.sum(nc_reference * nc_reference, dim=-1, keepdim=True)
            * nc_reference
        )
        cb_rotation_axis_2 = torch.cross(cb_reference - ca_reference, nc_perp, dim=-1)
        cb_rotation_axis_2 = cb_rotation_axis_2 / (torch.linalg.norm(cb_rotation_axis_2, dim=-1, keepdim=True) + 1e-8)
        cb_rotation_1 = make_axis_rotation(torsions[:, :, 7, :], cb_rotation_axis_1)
        cb_rotation_2 = make_axis_rotation(torsions[:, :, 8, :], cb_rotation_axis_2)
        beta_frame = torch.einsum("brij,brjk,brkl->bril", backbone_frames, cb_rotation_1, cb_rotation_2)
        chi1_frame = torch.einsum(
            "brij,brjk,brkl,brlm->brim",
            beta_frame,
            self.base_transforms[sequence_tokens, 3, :],
            make_rotation_x(torsions[:, :, 3, :]),
            make_rotation_z(torsions[:, :, 9, :]),
        )
        chi2_frame = rotate_frame(chi1_frame, 4)
        chi3_frame = rotate_frame(chi2_frame, 5)
        chi4_frame = rotate_frame(chi3_frame, 6)
        if not get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).params.use_phospate_frames_for_NA:
            frame_14 = rotate_frame(backbone_frames, 14)
            frame_15 = rotate_frame(backbone_frames, 15)
            frame_16 = rotate_frame(backbone_frames, 16)
            frame_13 = rotate_frame(frame_14, 13)
            frame_12 = rotate_frame(frame_13, 12)
            frame_11 = rotate_frame(frame_12, 11)
            frame_10 = rotate_frame(frame_11, 10)
            frame_9 = rotate_frame(frame_10, 9)
        else:
            frame_9 = rotate_frame(backbone_frames, 9)
            frame_10 = rotate_frame(frame_9, 10)
            frame_11 = rotate_frame(frame_10, 11)
            frame_12 = rotate_frame(frame_11, 12)
            frame_13 = rotate_frame(frame_11, 13)
            frame_14 = rotate_frame(frame_13, 14)
            frame_15 = rotate_frame(frame_14, 15)
            frame_16 = rotate_frame(frame_14, 16)
        frames = torch.stack(
            (
                backbone_frames,
                omega_frame,
                phi_frame,
                psi_frame,
                chi1_frame,
                chi2_frame,
                chi3_frame,
                chi4_frame,
                beta_frame,
                frame_9,
                frame_10,
                frame_11,
                frame_12,
                frame_13,
                frame_14,
                frame_15,
                frame_16,
            ),
            dim=2,
        )
        atom_coordinates = torch.einsum(
            "brtij,brtj->brti",
            frames.gather(2, self.base_indices[sequence_tokens][..., None, None].repeat(1, 1, 1, 4, 4)),
            base_coordinates,
        )
        return frames, atom_coordinates[..., :3]

    def get_torsion_mask(self, sequence_tokens: Tensor, mask_in: Tensor | None = None) -> Tensor:
        r"""Return the defined-torsion mask for each token."""
        return torsion_mask(self.torsion_indices[sequence_tokens], mask_in)

    def get_torsions(
        self, coordinates: Tensor, sequence_tokens: Tensor, mask_in: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Compute torsion angles, alternate angles, masks, and planar flags."""
        batch_size, num_tokens = coordinates.shape[:2]
        torsion_mask = self.get_torsion_mask(sequence_tokens, mask_in)
        idealized = idealize_reference_frame(sequence_tokens, coordinates, canonical_tokens=True)
        torsion_indices = self.torsion_indices[sequence_tokens]
        batch_indices = torch.arange(batch_size, device=coordinates.device)[:, None, None, None]
        token_indices = (
            torch.arange(num_tokens, device=coordinates.device)[None, :, None, None] - (torsion_indices < 0) * 1
        )
        atom_indices = torch.abs(torsion_indices)
        torsion_atoms = idealized[batch_indices, token_indices, atom_indices, :]
        dofs = chemistry_profile.NTOTALDOFS
        torsions = torch.zeros((batch_size, num_tokens, dofs, 2), device=coordinates.device, dtype=idealized.dtype)
        torsions[..., :7, :] = dihedral_features(
            torsion_atoms[..., :7, 0, :],
            torsion_atoms[..., :7, 1, :],
            torsion_atoms[..., :7, 2, :],
            torsion_atoms[..., :7, 3, :],
        )
        torsions[:, :, 2, :] = -1 * torsions[:, :, 2, :]
        torsions[..., 10:, :] = dihedral_features(
            torsion_atoms[..., 10:, 0, :],
            torsion_atoms[..., 10:, 1, :],
            torsion_atoms[..., 10:, 2, :],
            torsion_atoms[..., 10:, 3, :],
        )
        nitrogen_carbon = 0.5 * (idealized[:, :, 0, :3] + idealized[:, :, 2, :3])
        alpha_carbon = idealized[:, :, 1, :3]
        beta_carbon = idealized[:, :, 4, :3]
        angles = angle_features(beta_carbon - alpha_carbon, nitrogen_carbon - alpha_carbon)
        reference = self.ref_angles[sequence_tokens][..., 0, :]
        torsions[:, :, 7, :] = torch.stack(
            (
                torch.sum(angles * reference, dim=-1),
                angles[..., 0] * reference[..., 1] - angles[..., 1] * reference[..., 0],
            ),
            dim=-1,
        )
        nc_alpha = nitrogen_carbon - alpha_carbon
        nc_reference = idealized[:, :, 2, :3] - idealized[:, :, 0, :3]
        nc_perp = nc_reference - (
            torch.sum(nc_reference * nc_alpha, dim=-1, keepdim=True)
            / torch.sum(nc_alpha * nc_alpha, dim=-1, keepdim=True)
            * nc_alpha
        )
        angles = angle_features(beta_carbon - alpha_carbon, nc_perp)
        reference = self.ref_angles[sequence_tokens][..., 1, :]
        torsions[:, :, 8, :] = torch.stack(
            (
                torch.sum(angles * reference, dim=-1),
                angles[..., 0] * reference[..., 1] - angles[..., 1] * reference[..., 0],
            ),
            dim=-1,
        )
        gamma_carbon = idealized[:, :, 5, :3]
        angles = angle_features(gamma_carbon - beta_carbon, alpha_carbon - beta_carbon)
        reference = self.ref_angles[sequence_tokens][..., 2, :]
        torsions[:, :, 9, :] = torch.stack(
            (
                torch.sum(angles * reference, dim=-1),
                angles[..., 0] * reference[..., 1] - angles[..., 1] * reference[..., 0],
            ),
            dim=-1,
        )
        mask0 = torch.isnan(torsions[..., 0]).nonzero()
        mask1 = torch.isnan(torsions[..., 1]).nonzero()
        torsions[mask0[:, 0], mask0[:, 1], mask0[:, 2], 0] = 1.0
        torsions[mask1[:, 0], mask1[:, 1], mask1[:, 2], 1] = 0.0
        alternate_torsions = torsions.clone()
        alternate_torsions[self.torsion_can_flip[sequence_tokens, :].to(torch.bool)] *= -1
        planar_mask = torch.zeros(
            (batch_size, num_tokens, dofs),
            dtype=torch.bool,
            device=coordinates.device,
        )
        planar_mask[:, :, 5] = sequence_tokens == TOKEN_INDEX["Y"]
        return torsions, alternate_torsions, torsion_mask, planar_mask


class RfDiffusionAATorsionBlock(nn.Module):
    r"""One residual feed-forward unit in the side-chain torsion head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = F.relu(hidden)
        return hidden + self.feed_forward(hidden)


class RfDiffusionAATorsionHead(nn.Module):
    r"""Predict backbone and side-chain torsion angles from MSA and state features."""

    def __init__(
        self,
        msa_size: int = 256,
        state_size: int = 32,
        hidden_size: int = 128,
        *,
        profile: ChemistryProfile = ChemistryProfile.ALL_ATOM_CIF_TRP,
    ) -> None:
        super().__init__()
        self._profile = profile
        self.msa_norm = LayerNorm(msa_size)
        self.msa_projection = nn.Linear(msa_size, hidden_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, hidden_size)
        self.blocks = nn.ModuleList(RfDiffusionAATorsionBlock(hidden_size) for _ in range(2))
        self.output_projection = nn.Linear(hidden_size, 2 * get_chem_data(profile).NTOTALDOFS)

    def forward(self, query_msa: Tensor, state: Tensor) -> Tensor:
        batch_size, num_tokens = query_msa.shape[:2]
        hidden = self.msa_projection(self.msa_norm(query_msa)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            hidden = block(hidden)
        output = self.output_projection(F.relu(hidden))
        return output.view(batch_size, num_tokens, get_chem_data(self._profile).NTOTALDOFS, 2)


class RfDiffusionAASidechainPredictor(RfDiffusionAATorsionHead):
    r"""RFdiffusion All-Atom torsion predictor using the exact upstream residual activations."""

    def forward(self, query_msa: Tensor, state: Tensor) -> Tensor:
        return _sidechain_torsion_forward(self, query_msa, state)


class RfDiffusionAADistanceHead(nn.Module):
    r"""Predict distogram, omega, theta, and phi logits from pair features."""

    def __init__(self, pair_size: int, *, num_distogram_bins: int = 61) -> None:
        super().__init__()
        self.num_distogram_bins = num_distogram_bins
        self.symmetric_projection = nn.Linear(pair_size, num_distogram_bins + 37)
        self.asymmetric_projection = nn.Linear(pair_size, 37 + 19)

    def forward(self, pair: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        asymmetric_logits = self.asymmetric_projection(pair)
        theta_logits = asymmetric_logits[..., :37].movedim(-1, -3)
        phi_logits = asymmetric_logits[..., 37:].movedim(-1, -3)
        symmetric_logits = self.symmetric_projection(pair)
        symmetric_logits = symmetric_logits + symmetric_logits.transpose(-2, -3)
        distogram_logits = symmetric_logits[..., : self.num_distogram_bins].movedim(-1, -3)
        omega_logits = symmetric_logits[..., self.num_distogram_bins :].movedim(-1, -3)
        return distogram_logits, omega_logits, theta_logits, phi_logits


class RfDiffusionAAMaskedTokenHead(nn.Module):
    r"""Predict residue-token classes from MSA features."""

    def __init__(self, msa_size: int, *, num_classes: int | None = None) -> None:
        super().__init__()
        self.projection = nn.Linear(msa_size, len(TOKENS) if num_classes is None else num_classes)

    def forward(self, msa: Tensor) -> Tensor:
        batch_size, num_rows, num_tokens = msa.shape[:3]
        logits = self.projection(msa).permute(0, 3, 1, 2).reshape(batch_size, -1, num_rows * num_tokens)
        return logits


class RfDiffusionAASequenceHead(RfDiffusionAAMaskedTokenHead):
    r"""Predict canonical 72-class token logits in token-first order with untrained classes masked."""

    trained_classes: Tensor

    def __init__(self, msa_size: int, dropout: float = 0.0) -> None:
        super().__init__(msa_size, num_classes=len(TOKENS))
        trained = torch.zeros(len(TOKENS), dtype=torch.bool, device="cpu")
        trained[
            [
                TOKEN_INDEX[token]
                for token in (
                    *STANDARD_AMINO_ACID_TOKENS,
                    *STANDARD_RNA_TOKENS,
                    *STANDARD_DNA_TOKENS,
                    "X",
                    "RNA_X",
                    "DNA_X",
                )
            ]
        ] = True
        self.register_buffer("trained_classes", trained, persistent=False)

    def forward(self, features: Tensor) -> Tensor:
        if isinstance(features, NestedTensor):
            token_reference = features[:, 0]
            values = features.values()
            if values.ndim < 3:
                fail("value_invalid", RequestRef("features", str(tuple(features.shape))))
            projected_values = self.projection(values[:, 0, :])
            logits = token_reference.packed_with_static_tail(projected_values)  # type: ignore
            return self._mask(logits, True)
        if features.ndim == 4:
            token_features = features[:, 0]
        elif features.ndim == 3:
            token_features = features
        else:
            fail("value_invalid", RequestRef("features", str(tuple(features.shape))))
        return self._mask(self.projection(token_features), False)

    def _mask(self, logits: Tensor, nested: bool) -> Tensor:
        trained = self.trained_classes.to(logits.device)
        mask = ~trained
        if nested:
            values = logits.values().masked_fill(mask[None, :], float("-inf"))
            return logits.packed_with_static_tail(values)  # type: ignore
        return logits.masked_fill(mask[None, None, :], float("-inf"))


class RfDiffusionAALddtHead(nn.Module):
    r"""Predict per-token lDDT bins from the single state."""

    def __init__(self, state_size: int, hidden_size: int | None = None, num_bins: int = 50) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        if hidden_size is None:
            self.projection = nn.Linear(state_size, num_bins)
        else:
            self.input_norm = LayerNorm(state_size)
            self.input_projection = nn.Linear(state_size, hidden_size)
            self.hidden_projection = nn.Linear(hidden_size, hidden_size)
            self.projection = nn.Linear(hidden_size, num_bins)

    def forward(self, state: Tensor) -> Tensor:
        if self.hidden_size is not None:
            state = F.relu(self.hidden_projection(F.relu(self.input_projection(self.input_norm(state)))))
        return self.projection(state).movedim(-1, -2)


class RfDiffusionAAPaeHead(nn.Module):
    r"""Predict aligned or distance error bins from pair features."""

    def __init__(self, input_size: int, num_bins: int = 64) -> None:
        super().__init__()
        self.projection = nn.Linear(input_size, num_bins)

    def forward(self, pair: Tensor, state: Tensor | None = None) -> Tensor:
        if state is not None:
            num_tokens = pair.shape[1]
            left = state.unsqueeze(2).expand(-1, -1, num_tokens, -1)
            right = state.unsqueeze(1).expand(-1, num_tokens, -1, -1)
            pair = torch.cat((pair, left, right), dim=-1)
        return self.projection(pair).movedim(-1, -3)


class RfDiffusionAAPaeBinderBaseHead(nn.Module):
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


class RfDiffusionAAPaeBinderHead(RfDiffusionAAPaeBinderBaseHead):
    r"""Predict binder probability from inter-chain PAE logits."""


class EuclideanDiffuser:
    r"""Translation diffusion on C-alpha coordinates."""

    def __init__(
        self,
        num_timesteps: int,
        beta_initial: float,
        beta_final: float,
        schedule_type: str = "linear",
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        self.beta_schedule, self.alpha_schedule, self.alpha_bar_schedule = get_beta_schedule(
            self.num_timesteps, beta_initial, beta_final, schedule_type
        )

    def diffuse_translations(
        self, coordinates: Tensor, diffusion_mask: Tensor | None = None, variance_scale: float = 1, generator=None
    ) -> tuple[Tensor, Tensor]:
        return self.apply_kernel_recursive(coordinates, diffusion_mask, variance_scale, generator=generator)

    def apply_kernel(
        self,
        coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor | None = None,
        variance_scale: float = 1,
        generator=None,
    ) -> tuple[Tensor, Tensor]:
        timestep_index = t - 1
        assert len(coordinates.shape) == 3
        beta = self.beta_schedule[timestep_index].to(device=coordinates.device, dtype=coordinates.dtype)
        _, delta = ddpm_forward_step(coordinates[:, 1, :], beta, variance_scale=variance_scale, generator=generator)
        if diffusion_mask is not None:
            mask = torch.as_tensor(diffusion_mask, device=coordinates.device).bool()
            delta = torch.where(mask[:, None], torch.zeros_like(delta), delta)
        updated_coordinates = coordinates + delta[:, None, :]
        return updated_coordinates, delta

    def apply_kernel_recursive(
        self, coordinates: Tensor, diffusion_mask: Tensor | None = None, variance_scale: float = 1, generator=None
    ) -> tuple[Tensor, Tensor]:
        coordinate_steps = []
        translation_steps = []
        current_coordinates = coordinates.clone()
        for t in range(1, self.num_timesteps + 1):
            current_coordinates, translation = self.apply_kernel(
                current_coordinates,
                t,
                variance_scale=variance_scale,
                diffusion_mask=diffusion_mask,
                generator=generator,
            )
            coordinate_steps.append(current_coordinates)
            translation_steps.append(translation)
        return torch.stack(coordinate_steps).transpose(0, 1), torch.stack(translation_steps).transpose(0, 1)


class Igso3:
    r"""Isotropic Gaussian diffusion on SO(3) backed by the shared lookup table.

    Frame updates use the common dtype of the input and the lookup table and return the input dtype.
    """

    def __init__(
        self,
        *,
        num_timesteps: int,
        min_rotation_sigma: float,
        max_rotation_sigma: float,
        min_rotation_beta: float,
        max_rotation_beta: float,
        schedule: str = "linear",
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        self.schedule = schedule
        self.min_rotation_sigma = float(min_rotation_sigma)
        self.max_rotation_sigma = float(max_rotation_sigma)
        self.min_rotation_beta = float(min_rotation_beta)
        self.max_rotation_beta = float(max_rotation_beta)
        if self.schedule == "linear":
            self.max_rotation_sigma = float(self.sigma(torch.tensor(1.0, device="cpu")))
        from ...reference.igso3 import load_igso3_table

        table = load_igso3_table()
        self.discrete_sigma = table["discrete_sigma"]
        self.cdf = table["cdf"]
        self.score_norm_table = table["score_norm"]
        self.exp_score_norms = table["exp_score_norms"]
        self.discrete_omega = table["discrete_omega"]
        self.step_size = 1.0 / self.num_timesteps

    def sigma_index(self, sigma: Tensor | float) -> int:
        sigma_t = torch.as_tensor(sigma, dtype=self.discrete_sigma.dtype).reshape(-1)[0]
        index = int(torch.searchsorted(self.discrete_sigma, sigma_t).item()) - 1
        return max(0, min(index, self.discrete_sigma.numel() - 1))

    def timestep_to_index(self, t: int) -> int:
        continuous_t = torch.tensor(float(t) / self.num_timesteps, dtype=self.discrete_sigma.dtype)
        return self.sigma_index(self.sigma(continuous_t))

    def sigma(self, t: Tensor | float) -> Tensor:
        r"""Rotation diffusion standard deviation at normalized time ``t``."""
        if not torch.is_tensor(t):
            t = torch.tensor(t)
        if bool(torch.any(t < 0)) or bool(torch.any(t > 1)):
            raise ValueError(f"Invalid t={t}")
        if self.schedule == "exponential":
            log_sigma = t * math.log10(self.max_rotation_sigma) + (1 - t) * math.log10(self.min_rotation_sigma)
            return 10**log_sigma
        if self.schedule == "linear":
            return (
                self.min_rotation_sigma
                + t * self.min_rotation_beta
                + 0.5 * (t**2) * (self.max_rotation_beta - self.min_rotation_beta)
            )
        raise ValueError(f"Unrecognize schedule {self.schedule}")

    def diffusion_coefficient(self, t: float | Tensor) -> Tensor:
        r"""Diffusion coefficient ``g(t) = sqrt(d sigma(t)^2 / dt)``."""
        t_tensor = (
            torch.tensor(t, dtype=self.discrete_sigma.dtype)
            if isinstance(t, (int, float))
            else (t if t.is_floating_point() else t.to(dtype=self.discrete_sigma.dtype))
        )
        sigma = self.sigma(t_tensor)
        if self.schedule == "exponential":
            derivative = math.log(10.0) * (math.log10(self.max_rotation_sigma) - math.log10(self.min_rotation_sigma))
            return torch.sqrt(torch.clamp(2.0 * sigma * sigma * derivative, min=0.0))
        slope = self.min_rotation_beta + t_tensor * (self.max_rotation_beta - self.min_rotation_beta)
        return torch.sqrt(torch.clamp(2.0 * sigma * slope, min=0.0))

    def sample(self, timesteps: Iterable[int], num_samples: int = 1, generator=None) -> Tensor:
        r"""Sample rotation angles from IGSO(3) at one-indexed timesteps."""
        timestep_list = [int(t) for t in timesteps]
        assert all(t != 0 for t in timestep_list), "assumes one-indexed, not zero indexed"
        all_samples = []
        random_device = self.cdf.device if generator is None else generator.device
        for t in timestep_list:
            sigma_index = self.timestep_to_index(t)
            uniform = torch.rand(num_samples, generator=generator, dtype=self.cdf.dtype, device=random_device)
            angles = self._inverse_cdf(self.cdf[sigma_index], uniform)
            all_samples.append(angles)
        return torch.stack(all_samples, dim=0)

    def sample_vec(self, timesteps: Iterable[int], num_samples: int = 1, generator=None) -> Tensor:
        timestep_list = [int(t) for t in timesteps]
        random_device = self.cdf.device if generator is None else generator.device
        axes = torch.randn(
            (len(timestep_list), num_samples, 3), generator=generator, dtype=self.cdf.dtype, device=random_device
        )
        axes = F.normalize(axes, dim=-1, eps=1e-12)
        return axes * self.sample(timestep_list, num_samples=num_samples, generator=generator)[..., None]

    def score_norm(self, t: int, omega: Tensor | float) -> Tensor:
        sigma_index = self.timestep_to_index(t)
        row = self.score_norm_table[sigma_index]
        if isinstance(omega, Tensor):
            row = row.to(device=omega.device)
            omega_t = omega.to(dtype=row.dtype)
        else:
            omega_t = torch.as_tensor(omega, dtype=row.dtype)
        return self._interp_table(row, omega_t)

    def score_vec(self, timesteps: Iterable[int], vec: Tensor) -> Tensor:
        r"""Return scores for rotation vectors of shape ``(timesteps, ..., 3)``."""
        omega = torch.linalg.vector_norm(vec, dim=-1)
        score_norm = torch.stack([self.score_norm(int(t), omega[i]) for i, t in enumerate(timesteps)])
        return score_norm[..., None] * vec / omega[..., None].clamp_min(1e-12)

    def exp_score_norm(self, timesteps: Iterable[int]) -> Tensor:
        indices = [self.timestep_to_index(int(t)) for t in timesteps]
        return self.exp_score_norms[torch.tensor(indices, dtype=torch.long)]

    def diffuse_frames(
        self,
        coordinates: Tensor,
        timesteps: Sequence[int] | None = None,
        diffusion_mask: Tensor | None = None,
        generator=None,
    ) -> tuple[Tensor, Tensor]:
        r"""Forward-diffuse backbone frames over all timesteps ``1..num_timesteps``."""
        if not torch.is_tensor(coordinates):
            coordinates = torch.as_tensor(coordinates)
        device = coordinates.device
        output_dtype = coordinates.dtype
        coordinates = coordinates.to(torch.promote_types(output_dtype, self.cdf.dtype))
        all_timesteps = range(1, self.num_timesteps + 1)
        num_residues = len(coordinates)
        n_coordinates = coordinates[None, :, 0, :]
        ca_coordinates = coordinates[None, :, 1, :]
        c_coordinates = coordinates[None, :, 2, :]
        reference_rotations, ca_coordinates = rigid_from_3_points(n_coordinates, ca_coordinates, c_coordinates)
        reference_rotations = reference_rotations[0]
        ca_coordinates = ca_coordinates[0]
        rotation_vectors = self.sample_vec(all_timesteps, num_samples=num_residues, generator=generator).to(coordinates)
        if diffusion_mask is not None:
            mask = torch.as_tensor(diffusion_mask, device=device, dtype=torch.bool)
            rotation_vectors = rotation_vectors.masked_fill(mask[None, :, None], 0)
        sampled_rotations = axis_angle_to_matrix(rotation_vectors)
        perturbed_rotations = torch.einsum("tnij,njk->tnik", sampled_rotations, reference_rotations)
        centered = coordinates[:, :3, :] - ca_coordinates[:, None, :]
        perturbed_coordinates = (
            torch.einsum("tnij,naj->tnai", sampled_rotations, centered) + ca_coordinates[None, :, None, :]
        )
        if timesteps is not None:
            timestep_indices = [int(timestep) - 1 for timestep in timesteps]
            perturbed_coordinates = perturbed_coordinates[timestep_indices]
            perturbed_rotations = perturbed_rotations[timestep_indices]
        return (
            perturbed_coordinates.transpose(0, 1).to(output_dtype),
            perturbed_rotations.transpose(0, 1).to(output_dtype),
        )

    def reverse_sample(
        self,
        r_t: Tensor,
        r_0: Tensor,
        t: int,
        noise_level: float = 0.5,
        mask: Tensor | bool | None = None,
        generator=None,
    ) -> Tensor:
        r"""Update rotations from ``t`` to ``t-1``, preserving each rotation whose mask is true."""
        device = r_t.device if torch.is_tensor(r_t) else (r_0.device if torch.is_tensor(r_0) else torch.device("cpu"))
        output_dtype = (
            r_t.dtype if torch.is_tensor(r_t) else (r_0.dtype if torch.is_tensor(r_0) else torch.get_default_dtype())
        )
        dtype = torch.promote_types(output_dtype, self.score_norm_table.dtype)
        r_t = torch.as_tensor(r_t, dtype=dtype, device=device)
        r_0 = torch.as_tensor(r_0, dtype=dtype, device=device)
        return self._reverse_rotation(r_t, r_0, t, noise_level, mask, generator).to(output_dtype)

    def _reverse_rotation(
        self,
        r_t: Tensor,
        r_0: Tensor,
        t: int,
        noise_level: float,
        mask: Tensor | bool | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Apply the rotation update in the caller's working precision."""
        device, dtype = r_t.device, r_t.dtype
        r_0t = torch.einsum("...ij,...kj->...ik", r_t, r_0)
        r_0t_rotvec = matrix_to_axis_angle(r_0t)
        omega = torch.linalg.vector_norm(r_0t_rotvec, dim=-1)
        score_norm = self.score_norm(int(t), omega).to(dtype=dtype)
        safe_omega = omega.clamp_min(1e-12)
        score_approx = torch.where(
            (omega > 1e-12)[..., None],
            r_0t_rotvec * (score_norm / safe_omega)[..., None],
            torch.zeros_like(r_0t_rotvec),
        )
        continuous_t = float(t) / self.num_timesteps
        rotation_diffusion_coefficient = self.diffusion_coefficient(continuous_t).to(device=device, dtype=dtype)
        z = draw_normal(r_0t_rotvec.shape, device=device, dtype=dtype, generator=generator)
        z = z * float(noise_level)
        perturb_rotvec = (
            rotation_diffusion_coefficient**2
        ) * self.step_size * score_approx + rotation_diffusion_coefficient * math.sqrt(self.step_size) * z
        if mask is not None:
            mask_values = torch.as_tensor(mask, device=device)
            perturb_rotvec = perturb_rotvec * (1 - mask_values.long())[..., None]
        perturb = axis_angle_to_matrix(perturb_rotvec)
        return torch.einsum("...ij,...jk->...ik", perturb, r_t)

    def _interp_table(self, row: Tensor, values: Tensor) -> Tensor:
        values = values.to(dtype=row.dtype, device=row.device)
        table_x = self.discrete_omega.to(device=row.device, dtype=row.dtype)
        x_clamped = values.clamp(table_x[0], table_x[-1])
        right = torch.searchsorted(table_x.contiguous(), x_clamped.contiguous()).clamp(1, table_x.numel() - 1)
        left = right - 1
        denom = (table_x[right] - table_x[left]).clamp_min(1e-12)
        weight = (x_clamped - table_x[left]) / denom
        return row[left] * (1.0 - weight) + row[right] * weight

    def _inverse_cdf(self, row: Tensor, uniform: Tensor) -> Tensor:
        # Reproduce np.interp(uniform, cdf_row, discrete_omega).
        cdf = row.to(device=uniform.device, dtype=uniform.dtype)
        omega = self.discrete_omega.to(device=uniform.device, dtype=uniform.dtype)
        right = torch.searchsorted(cdf.contiguous(), uniform.contiguous(), right=True).clamp(1, cdf.numel() - 1)
        left = right - 1
        denom = (cdf[right] - cdf[left]).clamp_min(1e-12)
        weight = ((uniform - cdf[left]) / denom).clamp(0.0, 1.0)
        out = omega[left] + weight * (omega[right] - omega[left])
        out = torch.where(uniform <= cdf[0], omega[0], out)
        out = torch.where(uniform >= cdf[-1], omega[-1], out)
        return out


class Slerp:
    r"""Spherical linear interpolation baseline on backbone frames."""

    def __init__(self, num_timesteps: int) -> None:
        self.num_timesteps = int(num_timesteps)

    def diffuse_frames(
        self,
        coordinates: Tensor,
        timesteps: Sequence[int] | None = None,
        diffusion_mask: Tensor | None = None,
        generator=None,
    ) -> tuple[Tensor, Tensor]:
        interpolated_coordinates, interpolated_frames = self.slerp(coordinates, diffusion_mask, generator=generator)
        if timesteps is not None:
            timestep_indices = [int(t) - 1 for t in timesteps]
            interpolated_coordinates = interpolated_coordinates[:, timestep_indices]
            interpolated_frames = interpolated_frames[:, timestep_indices]
        return interpolated_coordinates, interpolated_frames

    def slerp(self, coordinates: Tensor, diffusion_mask: Tensor | None = None, generator=None) -> tuple[Tensor, Tensor]:
        if not torch.is_tensor(coordinates):
            coordinates = torch.as_tensor(coordinates)
        device = coordinates.device
        dtype = coordinates.dtype
        num_residues = len(coordinates)
        alpha = torch.arange(self.num_timesteps, device=device, dtype=dtype) / self.num_timesteps
        random_rotations = uniform_random_rotation(num_residues, device=device, dtype=dtype, generator=generator)
        n_coordinates = coordinates[None, :, 0, :]
        ca_coordinates = coordinates[None, :, 1, :]
        c_coordinates = coordinates[None, :, 2, :]
        batched_rotations, batched_ca_coordinates = rigid_from_3_points(n_coordinates, ca_coordinates, c_coordinates)
        reference_rotations = batched_rotations[0]
        ca_coordinates = batched_ca_coordinates[0]
        rotation_frames: list[Tensor] = []
        for i in range(num_residues):
            reference_rotation = reference_rotations[i]
            random_rotation = random_rotations[i]
            if not bool(torch.isnan(reference_rotation).any()):
                if diffusion_mask is None or not bool(torch.as_tensor(diffusion_mask)[i]):
                    target_rotation = random_rotation
                else:
                    target_rotation = reference_rotation
            else:
                target_rotation = torch.eye(3, dtype=dtype, device=device)
            delta = target_rotation @ reference_rotation.transpose(-1, -2)
            rotvec = matrix_to_axis_angle(delta)
            frames = axis_angle_to_matrix(rotvec[None, :] * alpha[:, None]) @ reference_rotation[None]
            inverse_rotation = torch.linalg.inv(reference_rotation)
            rotation_update = frames @ inverse_rotation
            rotation_frames.append(rotation_update)
        rotation_updates = torch.stack(rotation_frames, dim=0)  # [num_residues, num_timesteps, 3, 3]
        interpolated_frames = torch.einsum("lrij,ljk->lrik", rotation_updates, reference_rotations)
        centered = coordinates[:, :3, :] - ca_coordinates[:, None, :]
        interpolated_coordinates = (
            torch.einsum("lrij,laj->lrai", rotation_updates, centered) + ca_coordinates[:, None, None, :]
        )
        return interpolated_coordinates, interpolated_frames


class RfDiffusionAAPoseDiffuser:
    r"""Wrapper combining translation and rotation diffusion for full poses."""

    def __init__(
        self,
        num_timesteps: int,
        beta_initial: float,
        beta_final: float,
        min_rotation_sigma: float,
        max_rotation_sigma: float,
        min_rotation_beta: float,
        max_rotation_beta: float,
        translation_schedule_type: str,
        rotation_schedule_type: str,
        so3_type: str,
        coordinate_scale: float,
        truncation_level: int = 2000,
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        self.coordinate_scale = coordinate_scale
        if so3_type == "slerp":
            self.so3_diffuser: Slerp | Igso3 = Slerp(self.num_timesteps)
        elif so3_type == "igso3":
            self.so3_diffuser = Igso3(
                num_timesteps=self.num_timesteps,
                min_rotation_sigma=min_rotation_sigma,
                max_rotation_sigma=max_rotation_sigma,
                schedule=rotation_schedule_type,
                min_rotation_beta=min_rotation_beta,
                max_rotation_beta=max_rotation_beta,
            )
        else:
            raise NotImplementedError(f"Unsupported SO(3) diffusion process: {so3_type!r}")
        self.eucl_diffuser = EuclideanDiffuser(
            self.num_timesteps,
            beta_initial,
            beta_final,
            schedule_type=translation_schedule_type,
        )

    def diffuse_pose(
        self,
        coordinates: Tensor,
        include_motif_sidechains: bool = True,
        diffusion_mask: Tensor | None = None,
        timesteps: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Forward-diffuse a full-atom pose over translations and backbone frames."""
        if not torch.is_tensor(coordinates):
            coordinates = torch.as_tensor(coordinates)
        token_reference: Tensor
        nested_reference: NestedTensor | None
        nested = isinstance(coordinates, NestedTensor)
        if nested:
            assert isinstance(coordinates, NestedTensor)
            token_reference = coordinates
            nested_reference = coordinates
            unbatched = False
        elif coordinates.ndim == 3:
            token_reference = coordinates[:, 1, 0]
            nested_reference = None
            unbatched = True
        elif coordinates.ndim == 4:
            token_reference = coordinates[:, :, 0, 0]
            nested_reference = None
            unbatched = False
        else:
            fail("value_invalid", RequestRef("coordinates", str(tuple(coordinates.shape))))
        coordinates_values = _flatten_token_field(coordinates, token_reference)
        if diffusion_mask is None:
            mask_values = torch.zeros(coordinates_values.shape[0], dtype=torch.bool, device=coordinates.device)
        else:
            mask_values = _flatten_bool_field(diffusion_mask, token_reference, device=coordinates.device)
        fa_values, true_values = self._diffuse_pose_packed(
            coordinates_values,
            token_reference,
            mask_values,
            include_motif_sidechains=include_motif_sidechains,
            timesteps=timesteps,
            generator=generator,
        )
        if unbatched:
            return fa_values, true_values
        if nested:
            assert nested_reference is not None
            fa_stack = nested_reference.packed_with_static_tail(fa_values.transpose(0, 1))
            fa_stack = fa_stack.permute(0, 2, 1, 3, 4)
            coordinates_true = _restore_token_field(true_values, nested_reference, token_reference)
            return fa_stack, coordinates_true
        batch = int(token_reference.shape[0])
        max_length = int(token_reference.shape[1])
        steps = fa_values.shape[0]
        fa_stack = fa_values.reshape(  # type: ignore
            steps,
            batch,
            max_length,
            *fa_values.shape[2:],
        ).permute(1, 0, 2, 3, 4)
        coordinates_true = true_values.reshape(batch, max_length, *true_values.shape[1:])
        return fa_stack, coordinates_true

    def _diffuse_pose_packed(
        self,
        coordinates: Tensor,
        token_reference: Tensor,
        diffusion_mask: Tensor,
        *,
        include_motif_sidechains: bool = True,
        timesteps: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Forward-diffuse packed token coordinates with item-local recentering."""
        device = coordinates.device
        reference_device = token_reference.device
        if isinstance(token_reference, NestedTensor):
            token_offsets = token_reference.packed_offsets(device=reference_device, dtype=torch.long)
            lengths = token_offsets[1:] - token_offsets[:-1]
            token_batch = token_reference.packed_batch_indices(device=reference_device)
            batch = int(lengths.shape[0])
            total = int(token_offsets[-1].item()) if batch else 0
        elif token_reference.ndim == 1:
            batch = 1
            length = int(token_reference.shape[0])
            total = length
            lengths = torch.full((batch,), length, dtype=torch.long, device=reference_device)
            token_batch = torch.zeros(length, dtype=torch.long, device=reference_device)
        else:
            batch = int(token_reference.shape[0])
            length = int(token_reference.shape[1])
            total = batch * length
            lengths = torch.full((batch,), length, dtype=torch.long, device=reference_device)
            token_batch = torch.arange(batch, device=reference_device, dtype=torch.long).repeat_interleave(length)
        finite_ca = torch.isfinite(coordinates[:, 1, :]).all(dim=-1)
        if not bool(finite_ca.all()):
            fail("value_invalid", RequestRef("coordinates", "non-finite C-alpha coordinates"))
        mask_float = diffusion_mask.to(dtype=coordinates.dtype)
        ca = coordinates[:, 1, :]
        all_sums = torch.zeros((batch, 3), dtype=coordinates.dtype, device=device).index_add_(0, token_batch, ca)
        all_counts = lengths.to(dtype=coordinates.dtype).clamp_min(1).unsqueeze(-1)
        motif_counts = torch.zeros(batch, dtype=coordinates.dtype, device=device).index_add_(0, token_batch, mask_float)
        motif_sums = torch.zeros((batch, 3), dtype=coordinates.dtype, device=device).index_add_(
            0, token_batch, ca * mask_float.unsqueeze(-1)
        )
        all_mean = all_sums / all_counts
        motif_mean = motif_sums / motif_counts.clamp_min(1).unsqueeze(-1)
        center = torch.where((motif_counts > 0).unsqueeze(-1), motif_mean, all_mean)
        coordinates = coordinates - center[token_batch].unsqueeze(1)
        coordinates_true = coordinates.clone()
        scaled = coordinates * self.coordinate_scale

        diffused_T, deltas = self.eucl_diffuser.diffuse_translations(
            scaled[:, :3, :].clone(),
            diffusion_mask=diffusion_mask,
            generator=generator,
        )
        diffused_T = diffused_T / self.coordinate_scale
        deltas = deltas / self.coordinate_scale
        diffused_frame_crds, _diffused_frames = self.so3_diffuser.diffuse_frames(
            scaled[:, :3, :].clone(),
            diffusion_mask=diffusion_mask,
            timesteps=None,
            generator=generator,
        )
        diffused_frame_crds = diffused_frame_crds / self.coordinate_scale
        cum_delta = deltas.cumsum(dim=1)
        diffused_BB = (diffused_frame_crds + cum_delta[:, :, None, :]).transpose(0, 1)
        t_steps = diffused_BB.shape[0]
        diffused_fa = torch.zeros(
            (t_steps, total, NTOTAL, 3),
            dtype=coordinates.dtype,
            device=device,
        )
        diffused_fa[:, :, :3, :] = diffused_BB.to(dtype=diffused_fa.dtype)
        if include_motif_sidechains:
            diffused_fa[:, diffusion_mask, :14, :] = coordinates_true[None, diffusion_mask, :14, :]
        if timesteps is None:
            fa_stack = diffused_fa
        else:
            timestep_indices = [int(t) - 1 for t in timesteps]
            fa_stack = diffused_fa[timestep_indices]
        return fa_stack, coordinates_true


class RfDiffusionAASequenceDecodeSchedule:
    r"""Distance-based autoregressive residue identity decoding schedule."""

    def __init__(
        self,
        L: int,
        visible: Tensor,
        amino_acid_decode_steps: int = 40,
        mode: str = "distance_based",
        generator: torch.Generator | None = None,
    ) -> None:
        if mode != "distance_based":
            raise ValueError(f"Unsupported residue decode mode: {mode!r}")
        self.mode = mode
        self.length = int(L)
        self.amino_acid_decode_steps = int(amino_acid_decode_steps)
        self.visible_reference = visible
        device = visible.device
        if isinstance(visible, NestedTensor):
            token_offsets = visible.packed_offsets(device=device, dtype=torch.long)
            lengths = token_offsets[1:] - token_offsets[:-1]
            batch = int(lengths.shape[0])
            total = int(token_offsets[-1].item()) if batch else 0
            token_batch = visible.packed_batch_indices(device=device)
            unbatched = False
        elif visible.ndim == 1:
            batch = 1
            total = int(visible.shape[0])
            token_batch = torch.zeros(total, dtype=torch.long, device=device)
            unbatched = True
        else:
            batch = int(visible.shape[0])
            length = int(visible.shape[1])
            total = batch * length
            token_batch = torch.arange(batch, device=device, dtype=torch.long).repeat_interleave(length)
            unbatched = False
        self.visible = _flatten_token_field(visible, visible).bool().clone()
        self.decode_steps = torch.full((total,), 999, dtype=torch.long, device=device)
        steps = self.amino_acid_decode_steps
        if steps > 0:
            hidden_counts = torch.zeros(batch, dtype=torch.long, device=device).index_add_(
                0,
                token_batch,
                (~self.visible).to(dtype=torch.long),
            )
            base = hidden_counts // steps
            extra = hidden_counts % steps
            chunk_index = torch.arange(steps, dtype=torch.long, device=device)[None, :]
            split_lengths = base[:, None] + (chunk_index < extra[:, None]).to(dtype=torch.long)
            random_device = None if generator is None else generator.device
            keys = torch.rand((batch, steps), generator=generator, device=random_device).to(device=device)
            permutation = torch.argsort(keys, dim=1)
            self._decode_counts = torch.gather(split_lengths, 1, permutation)
        else:
            self._decode_counts = torch.zeros((batch, 0), dtype=torch.long, device=device)
        self.ndecode_per_step = self._decode_counts[0].tolist() if unbatched else self._decode_counts

    @property
    def decode_timeline(self) -> Tensor:
        r"""Return the decoding step assigned to each token position."""
        return _restore_token_field(self.decode_steps, self.visible_reference, self.visible_reference)

    def get_decode_positions(
        self, step_index: int, predicted_coordinates: Tensor, generator: torch.Generator | None = None
    ) -> Any:
        r"""Return token positions revealed at one decoding step for the stored layout."""
        ca_flat = self._ca_flat_from_predicted_coordinates(predicted_coordinates)
        positions = self._decode_positions_flat(step_index, ca_flat, generator=generator)
        if not isinstance(self.visible_reference, NestedTensor) and self.visible_reference.ndim == 1:
            return [int(token) for token in positions.tolist()]
        return positions

    def get_next_index(self, decoded_indices: Sequence[int], distance_map: Tensor) -> Tensor:
        length = distance_map.shape[0]
        available = torch.arange(length)[~self.visible[:length]]
        rows = distance_map[decoded_indices]
        mean_distances = rows[:, available].mean(dim=0)
        best_index = torch.argmax(mean_distances)
        return available[int(best_index.item())]

    def _ca_flat_from_predicted_coordinates(self, predicted_coordinates: Tensor) -> Tensor:
        r"""Extract packed C-alpha coordinates from a prediction tensor."""
        token_reference = self.visible_reference
        if isinstance(token_reference, NestedTensor):
            values = (
                predicted_coordinates.values()
                if isinstance(predicted_coordinates, NestedTensor)
                else predicted_coordinates
            )
        else:
            values = _flatten_token_field(predicted_coordinates, token_reference)
        return values[:, 1, :]

    def _decode_positions_flat(
        self,
        step_index: int,
        ca_flat: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        r"""Select flat token positions revealed by one batched decoding step."""
        steps = self._decode_counts.shape[1]
        if step_index >= steps:
            raise IndexError(f"decode step {step_index} exceeds schedule length {steps}")
        token_reference = self.visible_reference
        device = token_reference.device
        if isinstance(token_reference, NestedTensor):
            token_offsets = token_reference.packed_offsets(device=device, dtype=torch.long)
            lengths = token_offsets[1:] - token_offsets[:-1]
            batch = int(lengths.shape[0])
            token_batch = token_reference.packed_batch_indices(device=device)
        elif token_reference.ndim == 1:
            batch = 1
            token_batch = torch.zeros(int(token_reference.shape[0]), dtype=torch.long, device=device)
        else:
            batch = int(token_reference.shape[0])
            length = int(token_reference.shape[1])
            token_batch = torch.arange(batch, device=device, dtype=torch.long).repeat_interleave(length)
        counts = self._decode_counts[:, step_index]
        max_count = int(counts.max().item()) if batch else 0
        if max_count <= 0:
            return torch.empty(0, dtype=torch.long, device=device)
        decoded_flat = torch.full((batch, max_count), -1, dtype=torch.long, device=device)
        random_device = None if generator is None else generator.device
        for position_index in range(max_count):
            active = counts > position_index
            if not bool(active.any()):
                break
            available_tokens = torch.nonzero(~self.visible, as_tuple=False).squeeze(-1)
            if available_tokens.numel() == 0:
                break
            available_batch = token_batch[available_tokens]
            selected = torch.full((batch,), -1, dtype=torch.long, device=device)
            if position_index == 0:
                random_values = torch.rand(
                    available_tokens.numel(),
                    generator=generator,
                    device=random_device,
                    dtype=ca_flat.dtype,
                ).to(device=device)
                candidate_mask = active[available_batch]
                candidate_tokens = available_tokens[candidate_mask]
                candidate_batch = available_batch[candidate_mask]
                candidate_values = random_values[candidate_mask]
                if candidate_tokens.numel() == 0:
                    continue
                max_values = torch.full(
                    (batch,),
                    -float("inf"),
                    dtype=candidate_values.dtype,
                    device=device,
                ).scatter_reduce_(0, candidate_batch, candidate_values, reduce="amax", include_self=True)
                best_mask = candidate_values == max_values[candidate_batch]
                best_tokens = candidate_tokens[best_mask]
                best_batch = candidate_batch[best_mask]
                selected.scatter_(0, best_batch, best_tokens)
            else:
                candidate_mask = active[available_batch]
                candidate_tokens = available_tokens[candidate_mask]
                candidate_batch = available_batch[candidate_mask]
                if candidate_tokens.numel() == 0:
                    continue
                previous_tokens = decoded_flat[candidate_batch, :position_index].clamp_min(0)
                previous_ca = ca_flat[previous_tokens]
                candidate_ca = ca_flat[candidate_tokens]
                mean_distances = torch.linalg.norm(candidate_ca[:, None, :] - previous_ca, dim=-1).mean(dim=1)
                max_distances = torch.full(
                    (batch,),
                    -float("inf"),
                    dtype=mean_distances.dtype,
                    device=device,
                ).scatter_reduce_(0, candidate_batch, mean_distances, reduce="amax", include_self=True)
                best_mask = mean_distances == max_distances[candidate_batch]
                best_tokens = candidate_tokens[best_mask]
                best_batch = candidate_batch[best_mask]
                selected.scatter_(0, best_batch, best_tokens)
            valid = selected >= 0
            if not bool(valid.any()):
                continue
            selected_tokens = selected[valid]
            selected_batches = torch.arange(batch, dtype=torch.long, device=device)[valid]
            self.visible[selected_tokens] = True
            self.decode_steps[selected_tokens] = step_index + 1
            decoded_flat[selected_batches, position_index] = selected_tokens
        position_mask = torch.arange(max_count, dtype=torch.long, device=device)[None, :] < counts[:, None]
        return decoded_flat[position_mask]


class RfDiffusionAAReverseDiffusionSampler:
    r"""Reverse-diffusion sampler producing the next pose from predicted x0."""

    def __init__(
        self,
        num_timesteps: int,
        L: int,
        diffuser: RfDiffusionAAPoseDiffuser,
        visible: Tensor,
        beta_initial: float = 0.001,
        beta_final: float = 0.1,
        translation_schedule_type: str = "cosine",
        so3_type: str = "slerp",
        translation_noise_scale: float = 1.0,
        rotation_noise_scale: float = 0.5,
        coordinate_scale: float = 1 / 15,
        amino_acid_decode_steps: int = 100,
        generator: torch.Generator | None = None,
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        self.diffuser = diffuser
        self.beta_initial = beta_initial
        self.beta_final = beta_final
        self.translation_schedule_type = translation_schedule_type
        self.so3_type = so3_type
        self.coordinate_scale = coordinate_scale
        self.translation_noise_scale = translation_noise_scale
        self.rotation_noise_scale = rotation_noise_scale
        self.amino_acid_decode_steps = amino_acid_decode_steps
        self.generator = generator
        self.schedule, self.alpha_schedule, self.alpha_bar_schedule = get_beta_schedule(
            self.num_timesteps, self.beta_initial, self.beta_final, self.translation_schedule_type
        )
        self.decode_scheduler = RfDiffusionAASequenceDecodeSchedule(
            L, visible, amino_acid_decode_steps, mode="distance_based", generator=generator
        )
        self.length = int(L)

    def align_to_noisy_motif(self, predicted: Tensor, noisy: Tensor, diffusion_mask: Tensor) -> Tensor:
        r"""Rigidly align ``predicted`` onto the ``noisy`` motif using Kabsch superposition."""
        token_reference = self.decode_scheduler.visible_reference
        predicted_flat = _flatten_token_field(predicted, token_reference)
        noisy_flat = _flatten_token_field(noisy, token_reference)
        mask_flat = _flatten_bool_field(diffusion_mask, token_reference, device=predicted.device)
        aligned = self._align_to_noisy_motif_flat(predicted_flat, noisy_flat, mask_flat, token_reference)
        return self._wrap_like_layout(aligned, predicted, token_reference)

    @property
    def decode_timeline(self) -> Tensor:
        r"""Return the decoding step assigned to each token position."""
        return self.decode_scheduler.decode_timeline

    def get_next_pose(
        self,
        noisy_coordinates: Tensor,
        predicted_coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor,
        sequence_state: Tensor,
        predicted_sequence_probs: Tensor,
        fix_motif: bool = True,
        align_motif: bool = True,
        include_motif_sidechains: bool = True,
    ):
        r"""Produce the next pose, sequence, and aligned x0 prediction."""
        token_reference = self.decode_scheduler.visible_reference
        noisy_coordinates_flat = _flatten_token_field(noisy_coordinates, token_reference)
        predicted_coordinates_flat = _flatten_token_field(predicted_coordinates, token_reference)
        mask_flat = _flatten_bool_field(diffusion_mask, token_reference, device=noisy_coordinates.device)
        sequence_flat = _flatten_token_field(sequence_state, token_reference)
        predicted_flat = _flatten_token_field(predicted_sequence_probs, token_reference)
        next_coordinates, next_sequence, aligned = self._get_next_pose_flat(
            noisy_coordinates_flat,
            predicted_coordinates_flat,
            t,
            mask_flat,
            sequence_flat,
            predicted_flat,
            fix_motif=fix_motif,
            align_motif=align_motif,
            include_motif_sidechains=include_motif_sidechains,
        )
        return (
            self._wrap_like_layout(next_coordinates, noisy_coordinates, token_reference),
            self._wrap_like_layout(next_sequence, noisy_coordinates, token_reference),
            self._wrap_like_layout(aligned, noisy_coordinates, token_reference),
        )

    def reveal_residues(
        self, sequence_state: Tensor, predicted_sequence: Tensor, predicted_coordinates: Tensor, t: int
    ) -> Tensor:
        token_reference = self.decode_scheduler.visible_reference
        sequence_flat = _flatten_token_field(sequence_state, token_reference)
        predicted_flat = _flatten_token_field(predicted_sequence, token_reference)
        next_sequence = sequence_flat.clone()
        if t <= self.amino_acid_decode_steps:
            ca_flat = self.decode_scheduler._ca_flat_from_predicted_coordinates(predicted_coordinates)
            positions = self.decode_scheduler._decode_positions_flat(t - 1, ca_flat, generator=self.generator)
            if positions.numel():
                next_sequence[positions] = predicted_flat[positions]
        return self._wrap_like_layout(next_sequence, sequence_state, token_reference)

    def _align_to_noisy_motif_flat(
        self,
        predicted: Tensor,
        noisy: Tensor,
        diffusion_mask: Tensor,
        token_reference: Tensor,
    ) -> Tensor:
        r"""Rigidly align packed ``predicted`` coordinates onto the noisy motif."""
        if noisy.shape[1] != predicted.shape[1]:
            fail(
                "value_invalid",
                RequestRef("noisy", str(tuple(noisy.shape))),
                predicted=tuple(predicted.shape),
            )
        device = predicted.device
        dtype = predicted.dtype
        atom_mask = ~torch.isnan(predicted)
        mask = diffusion_mask.bool()
        motif_tokens = mask.nonzero(as_tuple=False).squeeze(-1)
        if motif_tokens.numel() == 0:
            return predicted
        if isinstance(token_reference, NestedTensor):
            token_batch = token_reference.packed_batch_indices(device=token_reference.device)
            batch = int(token_reference.packed_offsets().shape[0] - 1)
        elif token_reference.ndim == 1:
            batch = 1
            token_batch = torch.zeros(int(token_reference.shape[0]), dtype=torch.long, device=token_reference.device)
        else:
            batch = int(token_reference.shape[0])
            length = int(token_reference.shape[1])
            token_batch = torch.arange(batch, device=token_reference.device, dtype=torch.long).repeat_interleave(length)
        motif_batch = token_batch[motif_tokens]
        motif_counts = torch.zeros(batch, dtype=torch.long, device=device).index_add_(
            0, motif_batch, torch.ones_like(motif_batch)
        )
        atom_counts = (motif_counts * 3).to(dtype=dtype).clamp_min(1.0)
        motif_pred = predicted[motif_tokens, :3, :]
        motif_noisy = noisy[motif_tokens, :3, :]
        pred_sums = torch.zeros((batch, 3), dtype=dtype, device=device).index_add_(
            0, motif_batch, motif_pred.sum(dim=1)
        )
        noisy_sums = torch.zeros((batch, 3), dtype=dtype, device=device).index_add_(
            0, motif_batch, motif_noisy.sum(dim=1)
        )
        pred_means = pred_sums / atom_counts.unsqueeze(-1)
        noisy_means = noisy_sums / atom_counts.unsqueeze(-1)
        pred_centered = motif_pred - pred_means[motif_batch].unsqueeze(1)
        noisy_centered = motif_noisy - noisy_means[motif_batch].unsqueeze(1)
        with torch.autocast(device_type=device.type, enabled=False):
            cross_per_token = torch.einsum("mai,maj->mij", noisy_centered, pred_centered)
            cross = torch.zeros((batch, 3, 3), dtype=dtype, device=device).index_add_(0, motif_batch, cross_per_token)
            left, _singular, right = _linalg_svd(cross)
            correction = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(batch, 3, 3).clone()
            correction[:, -1, -1] = torch.sign(_linalg_det(right.transpose(-1, -2) @ left.transpose(-1, -2)))
            rotation = right.transpose(-1, -2) @ correction @ left.transpose(-1, -2)
            has_motif = motif_counts > 0
            identity = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(batch, 3, 3)
            rotation = torch.where(has_motif.unsqueeze(-1).unsqueeze(-1), rotation, identity)
            pred_means = torch.where(has_motif.unsqueeze(-1), pred_means, torch.zeros_like(pred_means))
            noisy_means = torch.where(has_motif.unsqueeze(-1), noisy_means, torch.zeros_like(noisy_means))
            predicted_zero = torch.where(atom_mask, predicted, torch.zeros_like(predicted))
            centered = predicted_zero - pred_means[token_batch].unsqueeze(1)
            rotated = torch.einsum("taj,tjk->tak", centered, rotation[token_batch])
            rotated = rotated + noisy_means[token_batch].unsqueeze(1)
            return torch.where(atom_mask, rotated, torch.full_like(rotated, float("nan"))).to(dtype=dtype)

    def _get_next_ca_flat(
        self,
        noisy_coordinates: Tensor,
        predicted_coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor,
    ) -> Tensor:
        r"""Sample the next packed C-alpha translation delta and convert to angstroms."""
        scaled_noisy_coordinates = noisy_coordinates * self.coordinate_scale
        mu, sigma = get_mu_xt_x0(
            scaled_noisy_coordinates,
            predicted_coordinates * self.coordinate_scale,
            t,
            self.schedule,
            self.alpha_bar_schedule,
        )
        std = torch.sqrt(sigma * self.translation_noise_scale)
        sampled = mu + draw_normal(mu.shape, dtype=mu.dtype, device=mu.device, generator=self.generator) * std
        delta = sampled - scaled_noisy_coordinates[:, 1, :]
        delta = torch.where(diffusion_mask.bool()[:, None], torch.zeros_like(delta), delta)
        return delta / self.coordinate_scale

    def _get_next_pose_flat(
        self,
        noisy_coordinates: Tensor,
        predicted_coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor,
        sequence_state: Tensor,
        predicted_sequence_probs: Tensor,
        *,
        fix_motif: bool = True,
        align_motif: bool = True,
        include_motif_sidechains: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Produce packed next coordinates, sequence state, and aligned prediction."""
        token_reference = self.decode_scheduler.visible_reference
        predicted_sequence_probs = predicted_sequence_probs.to(sequence_state.device)
        mask = diffusion_mask.to(device=noisy_coordinates.device, dtype=torch.bool)
        if align_motif and bool(mask.any()):
            predicted_coordinates = self._align_to_noisy_motif_flat(
                predicted_coordinates, noisy_coordinates, mask, token_reference
            )
        predicted_coordinates = predicted_coordinates.to(noisy_coordinates.device)
        if not fix_motif:
            mask = torch.zeros_like(mask)
        ca_deltas = self._get_next_ca_flat(noisy_coordinates, predicted_coordinates, t, mask)
        frames_next = self._next_frames_flat(noisy_coordinates, predicted_coordinates, t, mask)
        frames_next = (
            frames_next.to(device=noisy_coordinates.device, dtype=noisy_coordinates.dtype) + ca_deltas[:, None, :]
        )
        fullatom_next = torch.full_like(noisy_coordinates, float("nan"))
        fullatom_next[:, :3, :] = frames_next
        if self.amino_acid_decode_steps > 0:
            sequence_token_ids = torch.argmax(sequence_state, dim=-1)
            predicted_token_ids = torch.argmax(predicted_sequence_probs, dim=-1)
            next_sequence_tokens = sequence_token_ids.clone()
            if t <= self.amino_acid_decode_steps:
                positions = self.decode_scheduler._decode_positions_flat(
                    t - 1, predicted_coordinates[:, 1, :], generator=self.generator
                )
                if positions.numel():
                    next_sequence_tokens[positions] = predicted_token_ids[positions]
            next_sequence = F.one_hot(next_sequence_tokens.long(), num_classes=RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES).to(
                dtype=sequence_state.dtype
            )
        else:
            next_sequence = sequence_state
        if include_motif_sidechains:
            fullatom_next[mask] = noisy_coordinates[mask]
        return fullatom_next[:, :14, :], next_sequence, predicted_coordinates

    def _next_frames(
        self, noisy_coordinates: Tensor, predicted_coordinates: Tensor, t: int, diffusion_mask: Tensor
    ) -> Tensor:
        r"""Update frames for a layout-compatible input."""
        token_reference = self.decode_scheduler.visible_reference
        result = self._next_frames_flat(
            _flatten_token_field(noisy_coordinates, token_reference),
            _flatten_token_field(predicted_coordinates, token_reference),
            t,
            _flatten_bool_field(diffusion_mask, token_reference, device=noisy_coordinates.device),
        )
        return self._wrap_like_layout(result, noisy_coordinates, token_reference)

    def _next_frames_flat(
        self,
        noisy_coordinates: Tensor,
        predicted_coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor,
    ) -> Tensor:
        r"""Update packed backbone frames by one reverse diffusion step."""
        noisy_coordinates = torch.as_tensor(noisy_coordinates)
        predicted_coordinates = torch.as_tensor(predicted_coordinates).to(
            device=noisy_coordinates.device, dtype=noisy_coordinates.dtype
        )
        with torch.autocast(device_type=noisy_coordinates.device.type, enabled=False):
            n_0, ca_0, c_0 = predicted_coordinates[:, 0], predicted_coordinates[:, 1], predicted_coordinates[:, 2]
            n_t, ca_t, c_t = noisy_coordinates[:, 0], noisy_coordinates[:, 1], noisy_coordinates[:, 2]
            rotation_0, _ = rigid_from_3_points(n_0.unsqueeze(0), ca_0.unsqueeze(0), c_0.unsqueeze(0))
            rotation_t, ca_t = rigid_from_3_points(n_t.unsqueeze(0), ca_t.unsqueeze(0), c_t.unsqueeze(0))
            rotation_0 = rotation_0.squeeze(0)
            rotation_t = rotation_t.squeeze(0)
            ca_t = ca_t.squeeze(0)
            mask = diffusion_mask.bool()
            if self.so3_type == "igso3":
                so3 = self.diffuser.so3_diffuser
                assert isinstance(so3, Igso3)
                rotation = so3._reverse_rotation(
                    rotation_t, rotation_0, t, self.rotation_noise_scale, mask, self.generator
                )
                interpolated_rotation = rotation @ rotation_t.transpose(-1, -2)
            elif self.so3_type == "slerp":
                delta = rotation_0 @ rotation_t.transpose(-1, -2)
                rotvec = matrix_to_axis_angle(delta)
                interpolated_rotation = axis_angle_to_matrix(rotvec / float(t))
                eye = torch.eye(3, device=noisy_coordinates.device, dtype=noisy_coordinates.dtype)
                interpolated_rotation = torch.where(mask[:, None, None], eye[None], interpolated_rotation)
            else:
                raise ValueError(f"so3 diffusion type {self.so3_type} not implemented")
            centered = noisy_coordinates[:, :3, :] - ca_t[:, None, :]
            next_crds = torch.einsum("...ij,...aj->...ai", interpolated_rotation, centered) + ca_t[:, None, :]
            return next_crds

    @staticmethod
    def _wrap_like_layout(values: Tensor, reference: Tensor, token_reference: Tensor) -> Tensor:
        r"""Restore a flat token field to the layout of a reference tensor."""
        if isinstance(token_reference, NestedTensor):
            assert isinstance(reference, NestedTensor)
            return reference.packed_with_static_tail(values)
        if token_reference.ndim == 1:
            return values.reshape(int(token_reference.shape[0]), *values.shape[1:])
        batch = int(token_reference.shape[0])
        max_length = int(token_reference.shape[1])
        return values.reshape(batch, max_length, *values.shape[1:])


def _cdist(x: Tensor, y: Tensor) -> Tensor:
    r"""Compute pairwise distances, promoting CPU half/bfloat16 inputs for unsupported kernels."""
    dtype = x.dtype
    if x.device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
        return torch.cdist(x.to(dtype=torch.float32), y.to(dtype=torch.float32)).to(dtype=dtype)
    return torch.cdist(x, y)


def _linalg_det(matrix: Tensor) -> Tensor:
    r"""Compute determinants in a supported linear-algebra dtype and restore the input dtype."""
    dtype = matrix.dtype
    work = matrix.to(dtype=torch.promote_types(dtype, torch.float32))
    return torch.linalg.det(work).to(dtype=dtype)


def _linalg_svd(matrix: Tensor, *, driver: str | None = None) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute SVD in a supported linear-algebra dtype and restore the input dtype."""
    dtype = matrix.dtype
    work = matrix.to(dtype=torch.promote_types(dtype, torch.float32))
    if driver is None:
        u, singular, vh = torch.linalg.svd(work)
    else:
        u, singular, vh = torch.linalg.svd(work, driver=driver)
    return u.to(dtype=dtype), singular.to(dtype=dtype), vh.to(dtype=dtype)


def _uniform_radial_basis(distances: Tensor) -> Tensor:
    r"""Expand radial basis features while preserving nested pair layout metadata."""
    if isinstance(distances, NestedTensor):
        return distances.packed_with_static_tail(uniform_radial_basis(distances.values()))
    return uniform_radial_basis(distances)


def _embedding(module: nn.Embedding, indices: Tensor) -> Tensor:
    r"""Apply an embedding table to dense or nested integer indices."""
    if isinstance(indices, NestedTensor):
        return indices.packed_with_static_tail(module(indices.values()))
    return module(indices)


def _one_hot(indices: Tensor, num_classes: int, *, dtype: torch.dtype | None = None) -> Tensor:
    r"""One-hot encode dense or nested indices while preserving ragged topology."""
    if isinstance(indices, NestedTensor):
        values = F.one_hot(indices.values().long(), num_classes=num_classes)
        if dtype is not None:
            values = values.to(dtype=dtype)
        return indices.packed_with_static_tail(values)
    values = F.one_hot(indices.long(), num_classes=num_classes)
    return values if dtype is None else values.to(dtype=dtype)


def _combined_token_indices(token_ids: Tensor, element_ids: Tensor | None) -> Tensor:
    r"""Map canonical sequence tokens and element indices onto one embedding table axis."""
    if element_ids is None:
        return token_ids
    if isinstance(token_ids, NestedTensor) or isinstance(element_ids, NestedTensor):
        reference = token_ids if isinstance(token_ids, NestedTensor) else element_ids
        token_values = token_ids.values() if isinstance(token_ids, NestedTensor) else token_ids
        element_values = element_ids.values() if isinstance(element_ids, NestedTensor) else element_ids
        return reference.packed_with_static_tail(_combined_token_indices(token_values, element_values))  # type: ignore
    element_mask = (element_ids >= 0) & (element_ids < RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT)
    elements = element_ids.clamp(0, RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT - 1) + RFDIFFUSIONAA_ELEMENT_TOKEN_OFFSET
    return torch.where(element_mask, elements, token_ids)


def _embed_token_table(module: nn.Embedding, token_ids: Tensor, element_ids: Tensor | None) -> Tensor:
    r"""Apply a token embedding table using canonical sequence plus element token indices."""
    return _embedding(module, _combined_token_indices(token_ids, element_ids))


def _element_one_hot(element_ids: Tensor | None, *, dtype: torch.dtype) -> Tensor | None:
    r"""Return the element one-hot companion feature, or ``None`` without element ids."""
    if element_ids is None:
        return None
    if isinstance(element_ids, NestedTensor):
        values = element_ids.values().long()
        valid = (values >= 0) & (values < RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT)
        encoded = F.one_hot(
            values.clamp(0, RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT - 1), num_classes=RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT
        ).to(dtype)
        encoded = encoded * valid.to(dtype)[..., None]
        return element_ids.packed_with_static_tail(encoded)
    values = element_ids.long()
    valid = (values >= 0) & (values < RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT)
    return (
        F.one_hot(
            values.clamp(0, RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT - 1), num_classes=RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT
        ).to(dtype)
        * valid.to(dtype)[..., None]
    )


def _zero_linear(linear: nn.Linear) -> None:
    r"""Zero a linear projection's weight and bias."""
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        _zero_bias(linear)


def _zero_bias(linear: nn.Linear) -> None:
    r"""Zero the bias of a linear layer in place."""
    nn.init.zeros_(linear.bias)


def _initialize_head_parameters(head: nn.Module) -> None:
    r"""Initialize prediction-head projections from their architecture contract."""
    if hasattr(head, "symmetric_projection"):
        _zero_linear(head.symmetric_projection)  # type: ignore
    if hasattr(head, "asymmetric_projection"):
        _zero_linear(head.asymmetric_projection)  # type: ignore
    if hasattr(head, "hidden_size") and head.hidden_size is not None:
        nn.init.kaiming_normal_(head.input_projection.weight, nonlinearity="relu")  # type: ignore
        _zero_linear(head.input_projection)  # type: ignore
        nn.init.kaiming_normal_(head.hidden_projection.weight, nonlinearity="relu")  # type: ignore
        _zero_linear(head.hidden_projection)  # type: ignore
    for attribute in ("projection", "output_projection"):
        projection = getattr(head, attribute, None)
        if isinstance(projection, nn.Linear):
            _zero_linear(projection)


def _initialize_sidechain_head(head: nn.Module) -> None:
    r"""Initialize the side-chain torsion predictor projections and residual blocks."""
    lecun_normal_(head.msa_projection.weight)  # type: ignore
    lecun_normal_(head.state_projection.weight)  # type: ignore
    lecun_normal_(head.output_projection.weight)  # type: ignore
    _zero_linear(head.msa_projection)  # type: ignore
    _zero_linear(head.state_projection)  # type: ignore
    _zero_linear(head.output_projection)  # type: ignore
    for block in head.blocks:  # type: ignore
        nn.init.kaiming_normal_(block.feed_forward.input_projection.weight, nonlinearity="relu")
        _zero_linear(block.feed_forward.input_projection)
        _zero_linear(block.feed_forward.output_projection)


def _decode_bin_logits(
    logits: Tensor | NestedTensor,
    bins: Tensor | None,
    *,
    keep_bin_axis: bool,
) -> Tensor | NestedTensor:
    r"""Decode bin logits once over dense or packed nested values while preserving layout metadata."""
    if isinstance(logits, NestedTensor):
        probabilities = logits.values().softmax(dim=-1)
        values = probabilities if keep_bin_axis else (probabilities * bins).sum(dim=-1)  # type: ignore
        decoded = logits[:, 0].packed_with_static_tail(values)  # type: ignore
        return decoded.movedim(-1, 1) if keep_bin_axis else decoded
    probabilities = logits.movedim(1, -1).softmax(dim=-1)
    if keep_bin_axis:
        return probabilities.movedim(-1, 1)
    return (probabilities * bins).sum(dim=-1)  # type: ignore


def _get_torsions_tokens(
    converter: RfDiffusionAACoordinateConverter,
    coordinate_values: Tensor,
    sequence: Tensor,
    token_reference: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Compute per-token all-atom torsions and masks for packed token coordinates."""
    device = coordinate_values.device
    reference_device = token_reference.device
    if isinstance(token_reference, NestedTensor):
        token_offsets = token_reference.packed_offsets(device=reference_device, dtype=torch.long)
        token_lengths = token_offsets[1:] - token_offsets[:-1]
        token_batch = token_reference.packed_batch_indices(device=reference_device)
        total = int(token_offsets[-1].item()) if int(token_lengths.shape[0]) else 0
    elif token_reference.ndim == 1:
        total = int(token_reference.shape[0])
        token_offsets = torch.tensor([0, total], dtype=torch.long, device=reference_device)
        token_lengths = torch.full((1,), total, dtype=torch.long, device=reference_device)
        token_batch = torch.zeros(total, dtype=torch.long, device=reference_device)
    else:
        batch = int(token_reference.shape[0])
        length = int(token_reference.shape[1])
        total = batch * length
        token_offsets = torch.arange(batch + 1, device=reference_device, dtype=torch.long) * length
        token_lengths = torch.full((batch,), length, dtype=torch.long, device=reference_device)
        token_batch = torch.arange(batch, device=reference_device, dtype=torch.long).repeat_interleave(length)
    ideal_coordinates = idealize_reference_frame(
        sequence.unsqueeze(0), coordinate_values.unsqueeze(0), canonical_tokens=True
    )[0]
    indices = converter.torsion_indices[sequence]
    mask = converter.torsion_indices[sequence, :, -1] > 0
    token_bases = token_offsets[token_batch]
    local_positions = torch.arange(total, dtype=torch.long, device=device) - token_bases
    token_length = token_lengths[token_batch]
    neighbor_local = local_positions[:, None, None] - (indices < 0).to(dtype=torch.long)
    neighbor_local = torch.remainder(neighbor_local, token_length[:, None, None])
    neighbor_tokens = token_bases[:, None, None] + neighbor_local
    atom_indices = indices.abs().to(dtype=torch.long)
    by_torsion = ideal_coordinates[neighbor_tokens, atom_indices]
    torsions = torch.zeros(
        (coordinate_values.shape[0], get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).NTOTALDOFS, 2),
        dtype=coordinate_values.dtype,
        device=device,
    )
    torsions[:, :7, :] = dihedral_features(
        by_torsion[:, :7, 0, :],
        by_torsion[:, :7, 1, :],
        by_torsion[:, :7, 2, :],
        by_torsion[:, :7, 3, :],
    )
    torsions[:, 2, :] = -torsions[:, 2, :]
    torsions[:, 10:, :] = dihedral_features(
        by_torsion[:, 10:, 0, :],
        by_torsion[:, 10:, 1, :],
        by_torsion[:, 10:, 2, :],
        by_torsion[:, 10:, 3, :],
    )
    nc = 0.5 * (ideal_coordinates[:, 0, :3] + ideal_coordinates[:, 2, :3])
    ca = ideal_coordinates[:, 1, :3]
    cb = ideal_coordinates[:, 4, :3]
    angle = angle_features(cb - ca, nc - ca)
    reference = converter.ref_angles[sequence][..., 0, :]
    torsions[:, 7, :] = torch.stack(
        (
            torch.sum(angle * reference, dim=-1),
            angle[..., 0] * reference[..., 1] - angle[..., 1] * reference[..., 0],
        ),
        dim=-1,
    )
    ncca = nc - ca
    ncp = ideal_coordinates[:, 2, :3] - ideal_coordinates[:, 0, :3]
    ncp = ncp - (torch.sum(ncp * ncca, dim=-1, keepdim=True) / torch.sum(ncca * ncca, dim=-1, keepdim=True) * ncca)
    angle = angle_features(cb - ca, ncp)
    reference = converter.ref_angles[sequence][..., 1, :]
    torsions[:, 8, :] = torch.stack(
        (
            torch.sum(angle * reference, dim=-1),
            angle[..., 0] * reference[..., 1] - angle[..., 1] * reference[..., 0],
        ),
        dim=-1,
    )
    cg = ideal_coordinates[:, 5, :3]
    angle = angle_features(cg - cb, ca - cb)
    reference = converter.ref_angles[sequence][..., 2, :]
    torsions[:, 9, :] = torch.stack(
        (
            torch.sum(angle * reference, dim=-1),
            angle[..., 0] * reference[..., 1] - angle[..., 1] * reference[..., 0],
        ),
        dim=-1,
    )
    nan_sin = torch.isnan(torsions[..., 0])
    nan_cos = torch.isnan(torsions[..., 1])
    torsions[..., 0] = torch.where(nan_sin, torch.ones_like(torsions[..., 0]), torsions[..., 0])
    torsions[..., 1] = torch.where(nan_cos, torch.zeros_like(torsions[..., 1]), torsions[..., 1])
    return torsions, mask


def _compute_all_atom(
    converter: RfDiffusionAACoordinateConverter,
    sequence: Tensor,
    coordinates: Tensor,
    torsions: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Compute torsional frames and all-atom coordinates for dense or nested token fields."""
    if not any(isinstance(value, NestedTensor) for value in (sequence, coordinates, torsions)):
        return converter.compute_all_atom(sequence, coordinates, torsions)
    device = coordinates.device
    reference = sequence if isinstance(sequence, NestedTensor) else coordinates
    token_offsets = reference.packed_offsets(device=device, dtype=torch.long)  # type: ignore
    total = int(token_offsets[-1])
    sequence_values = sequence.values() if isinstance(sequence, NestedTensor) else sequence.reshape(1, -1)[0]
    raw_coordinates = (
        coordinates.values()
        if isinstance(coordinates, NestedTensor)
        else coordinates.reshape(total, *coordinates.shape[-2:])
    )
    torsion_values = (
        torsions.values() if isinstance(torsions, NestedTensor) else torsions.reshape(total, *torsions.shape[-2:])
    )
    frames, atoms = converter.compute_all_atom(
        sequence_values.unsqueeze(0),
        raw_coordinates.unsqueeze(0),
        torsion_values.unsqueeze(0),
    )
    atoms = atoms[0]
    if isinstance(coordinates, NestedTensor):
        atoms = coordinates.packed_with_static_tail(atoms.reshape(total, *atoms.shape[-2:]))
    else:
        atoms = atoms.reshape(coordinates.shape[0], coordinates.shape[1], *atoms.shape[-2:])
    return frames, atoms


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


def _lennard_jones_gradient_tokens(
    unmasked_token_ids: Tensor,
    coordinates: Tensor,
    torsions: Tensor,
    converter: RfDiffusionAACoordinateConverter,
    bond_features: Tensor,
    bond_distances: Tensor,
    all_atom_mask: Tensor,
    lennard_jones_parameters: Tensor,
    lennard_jones_correction_parameters: Tensor,
    num_bonds: Tensor,
    lj_lin: float,
    chemistry_rows: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""
    Differentiate item-local Lennard-Jones energies for dense or nested token batches.

    Pair energies are summed within each batch example and divided by that example's heavy-atom count
    before gradients are taken, so a dense or ragged batch yields the same per-item gradients as
    independent single-item calls and is invariant to batch composition.
    """
    nested = isinstance(coordinates, NestedTensor)
    device = coordinates.device
    dtype = coordinates.dtype
    if nested:
        token_offsets = coordinates.packed_offsets(device=device, dtype=torch.long)  # type: ignore
        token_values = unmasked_token_ids.values().to(device=device, dtype=torch.long)
        chemistry_values = (
            chemistry_rows.values().to(device=device, dtype=torch.long)
            if isinstance(chemistry_rows, NestedTensor)
            else (
                chemistry_rows.to(device=device, dtype=torch.long).reshape(-1)
                if chemistry_rows is not None
                else token_values
            )
        )
        raw_coordinates = coordinates.values().detach().clone().requires_grad_(True)
        torsion_values = torsions.values().detach().clone().requires_grad_(True)
        bond_values = bond_features.values().reshape(-1).to(device=device, dtype=torch.long)
        distance_values = bond_distances.values().reshape(-1).to(device=device, dtype=dtype)
    else:
        batch, length = coordinates.shape[:2]
        token_offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * length
        token_values = unmasked_token_ids.reshape(-1).to(device=device, dtype=torch.long)
        chemistry_values = (
            chemistry_rows.reshape(-1).to(device=device, dtype=torch.long)
            if chemistry_rows is not None
            else token_values
        )
        raw_coordinates = coordinates.detach().clone().reshape(-1, *coordinates.shape[-2:]).requires_grad_(True)
        torsion_values = torsions.detach().clone().reshape(-1, *torsions.shape[-2:]).requires_grad_(True)
        bond_values = bond_features.reshape(-1).to(device=device, dtype=torch.long)
        distance_values = bond_distances.reshape(-1).to(device=device, dtype=dtype)
    batch = token_offsets.shape[0] - 1
    lengths = token_offsets[1:] - token_offsets[:-1]
    max_length = int(lengths.max().item()) if batch > 0 else 0
    if batch == 0 or max_length == 0:
        return torch.zeros_like(coordinates), torch.zeros_like(torsions)

    _, atoms = converter.compute_all_atom(
        token_values.unsqueeze(0),
        raw_coordinates.unsqueeze(0),
        torsion_values.unsqueeze(0),
    )
    all_atom_coordinates = atoms[0]
    pair_i_local, pair_j_local = torch.triu_indices(max_length, max_length, 0, device=device)
    valid_pairs = pair_j_local.unsqueeze(0) < lengths.unsqueeze(1)
    pair_example, candidate = valid_pairs.nonzero(as_tuple=True)
    local_i = pair_i_local[candidate]
    local_j = pair_j_local[candidate]
    token_bases = token_offsets[pair_example]
    global_i = token_bases + local_i
    global_j = token_bases + local_j
    pair_offsets = torch.cat((torch.zeros(1, dtype=torch.long, device=device), torch.cumsum(lengths * lengths, dim=0)))
    flat_pair = pair_offsets[pair_example] + local_i * lengths[pair_example] + local_j
    bond_pair = bond_values[flat_pair]
    distance_pair = distance_values[flat_pair]

    source_chemistry_pair = chemistry_values[global_i]
    destination_chemistry_pair = chemistry_values[global_j]
    atom_mask = all_atom_mask.bool()
    selected = atom_mask[source_chemistry_pair][:, :, None] & atom_mask[destination_chemistry_pair][:, None, :]
    pair_row, ai, aj = selected.nonzero(as_tuple=True)
    if pair_row.numel() == 0:
        return torch.zeros_like(coordinates), torch.zeros_like(torsions)

    source_chemistry = source_chemistry_pair[pair_row]
    destination_chemistry = destination_chemistry_pair[pair_row]
    ca_i = all_atom_coordinates[global_i[pair_row], 1]
    ca_j = all_atom_coordinates[global_j[pair_row], 1]
    mask = torch.linalg.norm(ca_i - ca_j, dim=-1) < 24
    intrares = local_i[pair_row] == local_j[pair_row]
    mask = mask & ~(intrares & (ai < aj))
    mask = mask & (~intrares | (num_bonds[source_chemistry, ai, aj] >= 4))
    peptide = local_i[pair_row] + 1 == local_j[pair_row]
    peptide_ok = (num_bonds[source_chemistry, ai, 2] + num_bonds[destination_chemistry, 0, aj] + 1) >= 4
    mask = mask & (~peptide | peptide_ok)
    atom_pairs = (ai == 1) & (aj == 1)
    distance_ok = torch.nan_to_num(distance_pair, posinf=4.0) >= 4
    mask = mask & (~atom_pairs | distance_ok[pair_row])
    backbone_pairs = (ai < 5) & (aj < 5)
    bond_ok = bond_pair != 6
    mask = mask & (~backbone_pairs | bond_ok[pair_row])
    pair_row = pair_row[mask]
    ai = ai[mask]
    aj = aj[mask]
    if pair_row.numel() == 0:
        return torch.zeros_like(coordinates), torch.zeros_like(torsions)

    global_i_selected = global_i[pair_row]
    global_j_selected = global_j[pair_row]
    source_chemistry = chemistry_values[global_i_selected]
    destination_chemistry = chemistry_values[global_j_selected]
    deltas = all_atom_coordinates[global_i_selected, ai] - all_atom_coordinates[global_j_selected, aj]

    lennard_jones_correction_rows = lennard_jones_correction_parameters
    lennard_jones = lennard_jones_parameters
    use_hb_dis = (
        (
            lennard_jones_correction_rows[source_chemistry, ai, 0]
            * lennard_jones_correction_rows[destination_chemistry, aj, 1]
            + lennard_jones_correction_rows[source_chemistry, ai, 1]
            * lennard_jones_correction_rows[destination_chemistry, aj, 0]
        )
        .nonzero(as_tuple=False)
        .squeeze(-1)
    )
    use_ohdon_dis = (
        (
            lennard_jones_correction_rows[source_chemistry, ai, 0]
            * lennard_jones_correction_rows[source_chemistry, ai, 1]
            * lennard_jones_correction_rows[destination_chemistry, aj, 0]
            + lennard_jones_correction_rows[source_chemistry, ai, 0]
            * lennard_jones_correction_rows[destination_chemistry, aj, 0]
            * lennard_jones_correction_rows[destination_chemistry, aj, 1]
        )
        .nonzero(as_tuple=False)
        .squeeze(-1)
    )
    use_hb_hdis = (
        (
            lennard_jones_correction_rows[source_chemistry, ai, 2]
            * lennard_jones_correction_rows[destination_chemistry, aj, 1]
            + lennard_jones_correction_rows[source_chemistry, ai, 1]
            * lennard_jones_correction_rows[destination_chemistry, aj, 2]
        )
        .nonzero(as_tuple=False)
        .squeeze(-1)
    )
    potential_disulf = (
        (
            lennard_jones_correction_rows[source_chemistry, ai, 3]
            * lennard_jones_correction_rows[destination_chemistry, aj, 3]
        )
        .nonzero(as_tuple=False)
        .squeeze(-1)
    )
    lennard_jones_sigma = (lennard_jones[source_chemistry, ai, 0] + lennard_jones[destination_chemistry, aj, 0]).clone()
    lennard_jones_sigma[use_hb_dis] = 3.0
    lennard_jones_sigma[use_ohdon_dis] = 2.6
    lennard_jones_sigma[use_hb_hdis] = 1.75
    lennard_jones_epsilon = torch.sqrt(
        lennard_jones[source_chemistry, ai, 1] * lennard_jones[destination_chemistry, aj, 1] + 1e-8
    ).clone()
    lennard_jones_epsilon[potential_disulf] = 0.0

    distances = torch.sqrt(torch.sum(torch.square(deltas), dim=-1) + 1e-8)
    linear_part = distances < lj_lin * lennard_jones_sigma
    effective = torch.where(linear_part, lj_lin * lennard_jones_sigma, distances)
    distance_ratio = lennard_jones_sigma / effective
    distance_ratio_squared = distance_ratio * distance_ratio
    distance_ratio_sixth = distance_ratio_squared * distance_ratio_squared * distance_ratio_squared
    distance_ratio_twelfth = distance_ratio_sixth * distance_ratio_sixth
    pair_energy = lennard_jones_epsilon * (distance_ratio_twelfth - 2 * distance_ratio_sixth)
    correction = (
        lennard_jones_epsilon
        * (-12 * distance_ratio_twelfth / effective + 12 * distance_ratio_sixth / effective)
        * (distances - effective)
    )
    pair_energy = pair_energy + torch.where(linear_part, correction, torch.zeros_like(pair_energy))

    token_example = torch.repeat_interleave(torch.arange(batch, device=device), lengths)
    row_example = token_example[global_i_selected]
    atom_counts = (
        torch.zeros(batch, dtype=dtype, device=device)
        .index_add_(0, token_example, atom_mask[chemistry_values].sum(dim=-1).to(dtype=dtype))
        .clamp_min(1.0)
    )
    energy_by_example = torch.zeros(batch, dtype=dtype, device=device).index_add_(0, row_example, pair_energy)
    energy = (energy_by_example / atom_counts).sum()
    coordinate_gradients, gradient_alpha = torch.autograd.grad(energy, (raw_coordinates, torsion_values))
    if nested:
        return coordinates.packed_like(coordinate_gradients), torsions.packed_like(gradient_alpha)  # type: ignore
    return coordinate_gradients.reshape_as(coordinates), gradient_alpha.reshape_as(torsions)


def _pair_gate(module: nn.Module, state: Tensor, pair: Tensor) -> Tensor:
    r"""Compute state outer-product gates in dense or packed pair layout."""
    state_norm = module.state_norm(state)  # type: ignore
    left = module.left_projection(state_norm)  # type: ignore
    right = module.right_projection(state_norm)  # type: ignore
    if isinstance(pair, NestedTensor):
        device = state.device
        if isinstance(state, NestedTensor):
            row, col = _token_pair_indices(state, pair)
        else:
            if state.ndim == 1:
                batch = 1
                length = int(state.shape[0])
            else:
                batch = int(state.shape[0])
                length = int(state.shape[1])
            pair_batch = torch.arange(batch, device=device, dtype=torch.long).repeat_interleave(length * length)
            local = torch.arange(batch * length * length, device=device, dtype=torch.long) - pair_batch * (
                length * length
            )
            row = pair_batch * length + local // length
            col = pair_batch * length + local % length
        left_values = left.values() if isinstance(left, NestedTensor) else _flatten_token_field(left, state)
        right_values = right.values() if isinstance(right, NestedTensor) else _flatten_token_field(right, state)
        gate_values = (left_values[row][..., :, None] * right_values[col][..., None, :]).flatten(-2)
        return pair.packed_with_static_tail(torch.sigmoid(module.gate_projection(gate_values)))  # type: ignore
    B, L = pair.shape[:2]
    gate = torch.einsum("bli,bmj->blmij", left, right).reshape(B, L, L, -1)
    return torch.sigmoid(module.gate_projection(gate))  # type: ignore


def _initial_coordinates_packed(
    coordinates: Tensor,
    token_reference: Tensor,
    generated_mask: Tensor,
) -> Tensor:
    r"""Initialize generated residues with ideal backbone frames anchored at the nearest motif residue."""
    device = coordinates.device
    dtype = coordinates.dtype
    total, num_atoms = int(coordinates.shape[0]), int(coordinates.shape[1])
    if total == 0:
        return coordinates
    init_frame = torch.nan_to_num(
        get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).INIT_CRDS[:num_atoms].to(device=device, dtype=dtype),
        nan=0.0,
    )
    init = init_frame.unsqueeze(0).expand(total, num_atoms, 3)
    observed = ~generated_mask.to(device=device, dtype=torch.bool).reshape(-1)
    if not bool(observed.any()):
        return init.clone()
    if isinstance(token_reference, NestedTensor):
        offsets = token_reference.packed_offsets(device=device, dtype=torch.long)
        batch_indices = token_reference.packed_batch_indices(device=device, dtype=torch.long)
        num_items = int(offsets.shape[0]) - 1
    elif token_reference.ndim == 1:
        offsets = torch.tensor([0, total], device=device, dtype=torch.long)
        batch_indices = torch.zeros(total, device=device, dtype=torch.long)
        num_items = 1
    else:
        num_items = int(token_reference.shape[0])
        length = int(token_reference.shape[1])
        offsets = torch.arange(num_items + 1, device=device, dtype=torch.long) * length
        batch_indices = torch.arange(num_items, device=device, dtype=torch.long).repeat_interleave(length)
    observed_f = observed.to(dtype=dtype)
    counts = coordinates.new_zeros((num_items,))
    counts.index_add_(0, batch_indices, observed_f)
    ca = torch.where(observed[:, None], coordinates[:, 1, :], torch.zeros_like(coordinates[:, 1, :]))
    center_sum = coordinates.new_zeros((num_items, 3))
    center_sum.index_add_(0, batch_indices, ca * observed_f[:, None])
    center = center_sum / counts.clamp_min(1)[:, None]
    center = torch.where((counts > 0)[:, None], center, torch.zeros_like(center))
    centered = coordinates - center.index_select(0, batch_indices)[:, None, :]
    item_start = offsets.index_select(0, batch_indices)
    item_end = offsets.index_select(0, batch_indices + 1)
    positions = torch.arange(total, device=device) - item_start
    global_index = torch.arange(total, device=device)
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
    nearest = torch.where(prev_valid | next_valid, nearest, item_start).clamp(0, total - 1)
    offset = centered.index_select(0, nearest)[:, 1, :]
    has_observed = (counts > 0).index_select(0, batch_indices)
    offset = torch.where(has_observed[:, None], offset, torch.zeros_like(offset))
    placed = init + offset[:, None, :]
    return torch.where(observed[:, None, None], centered, placed)


def _flatten_token_field(value: Tensor, reference: Tensor) -> Tensor:
    r"""Return packed token-major values matching a dense, unbatched, or nested reference."""
    if isinstance(value, NestedTensor):
        return value.values()
    if isinstance(reference, NestedTensor):
        total = reference.values().shape[0]
        return value.reshape(total, *value.shape[2:])
    if reference.ndim == 1:
        return value.reshape(int(reference.shape[0]), *value.shape[1:])
    total = int(reference.shape[0]) * int(reference.shape[1])
    return value.reshape(total, *value.shape[2:])


def _restore_token_field(values: Tensor, reference: Tensor | None, token_reference: Tensor) -> Tensor:
    r"""Restore packed token values to the layout of a dense, unbatched, or nested reference."""
    if isinstance(token_reference, NestedTensor):
        if reference is None:
            raise TypeError("a nested reference field is required to wrap packed values")
        assert isinstance(reference, NestedTensor)
        return reference.packed_with_static_tail(values)
    if token_reference.ndim == 1:
        return values.reshape(int(token_reference.shape[0]), *values.shape[1:])
    batch = int(token_reference.shape[0])
    max_length = int(token_reference.shape[1])
    return values.reshape(batch, max_length, *values.shape[1:])


def _flatten_bool_field(value: Tensor, token_reference: Tensor, *, device: torch.device) -> Tensor:
    r"""Flatten a dense, unbatched, or nested boolean token mask to packed token order."""
    if isinstance(value, NestedTensor):
        return value.values().to(device=device, dtype=torch.bool).reshape(-1)
    return _flatten_token_field(value.to(device=device), token_reference).bool().reshape(-1)


def _chemistry_rows_from_tokens(
    unmasked_token_ids: Tensor,
    element_ids: Tensor | None,
) -> Tensor:
    r"""Resolve full chemistry-table rows from canonical tokens and companion element identities."""
    device = unmasked_token_ids.device
    element_start = element_chemistry_row_start()
    nested = isinstance(unmasked_token_ids, NestedTensor)
    if nested:
        tokens = unmasked_token_ids.values().long()
        rows = chemistry_row_ids(tokens, ChemistryProfile.ALL_ATOM_CIF_TRP)
        if element_ids is not None:
            elements = (
                element_ids.values().long()
                if isinstance(element_ids, NestedTensor)
                else element_ids.to(device=device, dtype=torch.long).reshape(-1)
            )
            valid = (elements >= 0) & (elements < RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT)
            rows = torch.where(
                valid,
                elements.clamp(0, RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT - 1) + element_start,
                rows,
            )
        return unmasked_token_ids.packed_like(rows)  # type: ignore
    tokens = unmasked_token_ids.long()
    rows = chemistry_row_ids(tokens, ChemistryProfile.ALL_ATOM_CIF_TRP)
    if element_ids is not None:
        elements = element_ids.to(device=device, dtype=torch.long)
        if elements.ndim == tokens.ndim - 1 and tokens.ndim >= 2:
            elements = elements.unsqueeze(0)
        valid = (elements >= 0) & (elements < RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT)
        rows = torch.where(
            valid,
            elements.clamp(0, RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT - 1) + element_start,
            rows,
        )
    return rows


def _expand_to_reference(value: Tensor, reference: Tensor) -> Tensor:
    r"""Broadcast a token/state tensor to a pair reference while preserving nested layout."""
    if isinstance(reference, NestedTensor):
        return value + torch.zeros_like(reference[..., :1], dtype=value.dtype)
    return value.expand(*reference.shape[:-1], value.shape[-1])


def _restore_motif_coordinates(updated: Tensor, reference: Tensor, motif_mask: Tensor) -> Tensor:
    r"""Restore fixed motif coordinates after a symmetry transform."""
    mask = motif_mask.to(dtype=torch.bool)
    if isinstance(updated, NestedTensor):
        mask_values = mask.values() if isinstance(mask, NestedTensor) else mask.reshape(-1)
        reference_values = (
            reference.values() if isinstance(reference, NestedTensor) else reference.reshape_as(updated.values())
        )
        values = torch.where(mask_values[..., None, None], reference_values, updated.values())
        return updated.packed_like(values)
    if isinstance(mask, NestedTensor):
        mask = mask.values()
    return torch.where(mask.bool()[..., None, None], reference, updated)


def _protein_token_mask(token_ids: Tensor, small_molecule_mask: Tensor | None = None) -> Tensor:
    r"""Return per-token protein flags matching upstream ``is_protein(seq)`` semantics."""
    if isinstance(token_ids, NestedTensor):
        values = token_ids.values().to(dtype=torch.long)
        protein = is_protein_token(values) | (values == TOKEN_INDEX["<mask>"]) | (values == TOKEN_INDEX["<unk>"])
        if small_molecule_mask is not None:
            small_molecule_values = (
                small_molecule_mask.values()
                if isinstance(small_molecule_mask, NestedTensor)
                else small_molecule_mask.reshape(-1)
            )
            protein = protein & ~small_molecule_values.to(device=values.device, dtype=torch.bool)
        return token_ids.packed_like(protein)
    values = token_ids.to(dtype=torch.long)
    protein = is_protein_token(values) | (values == TOKEN_INDEX["<mask>"]) | (values == TOKEN_INDEX["<unk>"])
    if small_molecule_mask is not None:
        protein = protein & ~small_molecule_mask.to(device=values.device, dtype=torch.bool)
    return protein


def _protein_rank_mapping(
    token_batch: Tensor,
    batch: int,
    protein_mask: Tensor,
    repeat_length: int,
    main_repeat_block: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Return packed protein token indices, local protein ranks, batches, and mutation flags."""
    device = protein_mask.device
    mask = protein_mask.bool().reshape(-1)
    protein_counts = torch.zeros(batch, dtype=torch.long, device=device).index_add_(
        0, token_batch, mask.to(dtype=torch.long)
    )
    if bool((protein_counts % repeat_length != 0).any()):
        fail(
            "value_invalid",
            RequestRef("repeat_length", str(repeat_length)),
            reason="protein repeat token count is not divisible by repeat_length",
        )
    protein_tokens = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    protein_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.long, device=device),
            torch.cumsum(protein_counts, dim=0),
        )
    )
    global_rank = torch.cumsum(mask.to(dtype=torch.long), dim=0) - 1
    protein_local = global_rank - protein_offsets[token_batch]
    del main_repeat_block
    return protein_tokens, protein_local, protein_offsets, protein_counts


def _copy_main_repeat_protein_1d(
    single: Tensor,
    is_protein: Tensor | None,
    repeat_length: int,
    main_repeat_block: int,
) -> Tensor:
    r"""Copy the main protein repeat block over protein 1D tokens only."""
    if is_protein is None:
        return copy_main_repeat_1d(single, repeat_length, main_repeat_block)
    token_reference = is_protein
    protein_mask = _flatten_token_field(is_protein, is_protein)
    device = token_reference.device
    if isinstance(token_reference, NestedTensor):
        token_offsets = token_reference.packed_offsets(device=device, dtype=torch.long)
        token_lengths = token_offsets[1:] - token_offsets[:-1]
        token_batch = token_reference.packed_batch_indices(device=device)
        batch = int(token_lengths.shape[0])
        total = int(token_offsets[-1].item()) if batch else 0
        max_length = int(token_lengths.max().item()) if batch else 0
        unbatched = False
    elif token_reference.ndim == 1:
        unbatched = True
        batch = 1
        total = int(token_reference.shape[0])
        max_length = total
        token_offsets = torch.tensor([0, total], dtype=torch.long, device=device)
        token_lengths = torch.full((1,), total, dtype=torch.long, device=device)
        token_batch = torch.zeros(total, dtype=torch.long, device=device)
    else:
        unbatched = False
        batch = int(token_reference.shape[0])
        max_length = int(token_reference.shape[1])
        total = batch * max_length
        token_offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * max_length
        token_lengths = torch.full((batch,), max_length, dtype=torch.long, device=device)
        token_batch = torch.arange(batch, device=device, dtype=torch.long).repeat_interleave(max_length)
    protein_tokens, protein_local, protein_offsets, _ = _protein_rank_mapping(
        token_batch, batch, protein_mask, repeat_length, main_repeat_block
    )
    source_local = main_repeat_block * repeat_length + protein_local[protein_tokens] % repeat_length
    source_tokens = protein_tokens[protein_offsets[token_batch[protein_tokens]] + source_local]
    if isinstance(single, NestedTensor):
        values = single.values()
        updated = values.clone()
        updated[protein_tokens] = values[source_tokens]
        return single.packed_like(updated)
    if unbatched:
        values = single.reshape(total, *single.shape[1:])
        updated = values.clone()
        updated[protein_tokens] = values[source_tokens]
        return updated.reshape_as(single)
    if single.ndim >= 4:
        template_axis = single.shape[1]
        tail = single.shape[3:]
        values_token_order = single.permute(0, 2, 1, *range(3, single.ndim)).reshape(total, template_axis, *tail)
        updated = values_token_order.clone()
        updated[protein_tokens] = values_token_order[source_tokens]
        return updated.reshape(batch, max_length, template_axis, *tail).permute(0, 2, 1, *range(3, single.ndim))
    values_token_order = single.reshape(total, *single.shape[2:])
    updated = values_token_order.clone()
    updated[protein_tokens] = values_token_order[source_tokens]
    return updated.reshape_as(single)


def _copy_main_repeat_protein_2d(
    pair: Tensor,
    is_protein: Tensor | None,
    repeat_length: int,
    main_repeat_block: int,
) -> Tensor:
    r"""Copy the main protein repeat block over protein pair blocks only."""
    if is_protein is None:
        return copy_main_repeat_2d(pair, repeat_length, main_repeat_block)
    token_reference = is_protein
    protein_mask = _flatten_token_field(is_protein, is_protein)
    device = token_reference.device
    if isinstance(token_reference, NestedTensor):
        token_offsets = token_reference.packed_offsets(device=device, dtype=torch.long)
        token_lengths = token_offsets[1:] - token_offsets[:-1]
        token_batch = token_reference.packed_batch_indices(device=device)
        batch = int(token_lengths.shape[0])
        total = int(token_offsets[-1].item()) if batch else 0
        max_length = int(token_lengths.max().item()) if batch else 0
        unbatched = False
    elif token_reference.ndim == 1:
        unbatched = True
        batch = 1
        total = int(token_reference.shape[0])
        max_length = total
        token_offsets = torch.tensor([0, total], dtype=torch.long, device=device)
        token_lengths = torch.full((1,), total, dtype=torch.long, device=device)
        token_batch = torch.zeros(total, dtype=torch.long, device=device)
    else:
        unbatched = False
        batch = int(token_reference.shape[0])
        max_length = int(token_reference.shape[1])
        total = batch * max_length
        token_offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * max_length
        token_lengths = torch.full((batch,), max_length, dtype=torch.long, device=device)
        token_batch = torch.arange(batch, device=device, dtype=torch.long).repeat_interleave(max_length)
    protein_tokens, protein_local, protein_offsets, _ = _protein_rank_mapping(
        token_batch, batch, protein_mask, repeat_length, main_repeat_block
    )
    if isinstance(token_reference, NestedTensor) and isinstance(pair, NestedTensor):
        row, col = _token_pair_indices(token_reference, pair)
        pair_offsets = pair.packed_offsets(device=device, dtype=torch.long)
        pair_batch = pair.packed_batch_indices(device=device)
    else:
        pair_offsets = torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=device),
                torch.cumsum(token_lengths * token_lengths, dim=0),
            )
        )
        total_pairs = int(pair_offsets[-1].item())
        pair_batch = torch.repeat_interleave(
            torch.arange(batch, device=device, dtype=torch.long),
            token_lengths * token_lengths,
        )
        local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets[pair_batch]
        length_per_pair = token_lengths[pair_batch]
        row = token_offsets[pair_batch] + local // length_per_pair
        col = token_offsets[pair_batch] + local % length_per_pair
    both_protein = protein_mask[row] & protein_mask[col]
    same_block = (protein_local[row] // repeat_length) == (protein_local[col] // repeat_length)
    valid = both_protein & same_block
    if not bool(valid.any()):
        return pair
    source_row_local = main_repeat_block * repeat_length + protein_local[row[valid]] % repeat_length
    source_col_local = main_repeat_block * repeat_length + protein_local[col[valid]] % repeat_length
    batches = pair_batch[valid]
    source_row = protein_tokens[protein_offsets[batches] + source_row_local]
    source_col = protein_tokens[protein_offsets[batches] + source_col_local]
    source_pair = (
        pair_offsets[batches]
        + (source_row - token_offsets[batches]) * token_lengths[batches]
        + (source_col - token_offsets[batches])
    )
    destination_pair = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if isinstance(pair, NestedTensor):
        values = pair.values()
        updated = values.clone()
        updated[destination_pair] = values[source_pair]
        return pair.packed_like(updated)
    if unbatched:
        values = pair.reshape(total, total, *pair.shape[2:])
        values_pair = values.reshape(total * total, *pair.shape[2:])
        updated = values_pair.clone()
        updated[destination_pair] = values_pair[source_pair]
        return updated.reshape_as(pair)
    if pair.ndim == 3:
        values_pair = pair.reshape(batch * max_length * max_length)
        updated = values_pair.clone()
        updated[destination_pair] = values_pair[source_pair]
        return updated.reshape_as(pair)
    if pair.ndim == 4:
        values_pair = pair.reshape(batch * max_length * max_length, pair.shape[-1])
        updated = values_pair.clone()
        updated[destination_pair] = values_pair[source_pair]
        return updated.reshape_as(pair)
    # Template pairs carry a leading template axis: (B, T, L, L, C).
    template_axis = pair.shape[1]
    values_pair = pair.permute(0, 2, 3, 1, 4).reshape(batch * max_length * max_length, template_axis, -1)
    updated = values_pair.clone()
    updated[destination_pair] = values_pair[source_pair]
    return updated.reshape(batch, max_length, max_length, template_axis, -1).permute(0, 3, 1, 2, 4)


def _replace_small_molecule_frames(
    frames: Tensor,
    token_reference: Tensor,
    small_molecule_mask: Tensor,
    atom_frames: Tensor,
) -> Tensor:
    r"""Replace small-molecule token frame atoms using item-local atom-frame selections."""
    mask = small_molecule_mask.bool()
    device = frames.device
    reference_device = token_reference.device
    if isinstance(token_reference, NestedTensor):
        token_offsets = token_reference.packed_offsets(device=reference_device, dtype=torch.long)
        lengths = token_offsets[1:] - token_offsets[:-1]
        batch = int(lengths.shape[0])
        token_batch = token_reference.packed_batch_indices(device=reference_device)
    elif token_reference.ndim == 1:
        batch = 1
        length = int(token_reference.shape[0])
        token_batch = torch.zeros(length, dtype=torch.long, device=reference_device)
    else:
        batch = int(token_reference.shape[0])
        length = int(token_reference.shape[1])
        token_batch = torch.arange(batch, device=reference_device, dtype=torch.long).repeat_interleave(length)
    atom_indices = mask.nonzero(as_tuple=False).squeeze(-1)
    atom_batch = token_batch[atom_indices]
    total_atoms = atom_indices.shape[0]
    counts = torch.zeros(batch, dtype=torch.long, device=device).index_add_(0, atom_batch, torch.ones_like(atom_batch))
    atom_offsets = torch.cat((torch.zeros(1, dtype=torch.long, device=device), counts.cumsum(0)))
    local_atoms = torch.arange(total_atoms, dtype=torch.long, device=device) - atom_offsets[atom_batch]
    atom_coordinates = frames[atom_indices]
    natoms = atom_coordinates.shape[1]
    if isinstance(atom_frames, NestedTensor):
        frame_values = atom_frames.values().to(device=device, dtype=torch.long)
        frame_offsets = atom_frames.packed_offsets(device=device, dtype=torch.long)
    else:
        frame_shape = atom_frames.shape[1]
        frame_values = atom_frames.to(device=device, dtype=torch.long).reshape(-1, *atom_frames.shape[-2:])
        frame_offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * frame_shape
    frame_rows = frame_offsets[atom_batch] + local_atoms
    selected_frames = frame_values[frame_rows]
    relative_token = selected_frames[..., 0]
    frame_slot = selected_frames[..., 1]
    source_atoms = atom_offsets[atom_batch].unsqueeze(-1) + local_atoms.unsqueeze(-1) + relative_token
    source_rows = (source_atoms * natoms + frame_slot).reshape(-1)
    selected = atom_coordinates.reshape(total_atoms * natoms, 3)[source_rows].reshape(total_atoms, natoms, 3)
    result_values = frames.clone()
    result_values[atom_indices] = selected
    return result_values


def _template_pair_features_typed(coordinates: Tensor, pair_mask: Tensor) -> Tensor:
    r"""Compute template pair features while restoring caller dtype for unsupported CPU kernels."""
    dtype = coordinates.dtype
    if coordinates.device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
        return template_pair_features(coordinates.to(dtype=torch.float32), pair_mask, use_cbeta=True).to(dtype=dtype)
    return template_pair_features(coordinates, pair_mask, use_cbeta=True)


def _template_pair_features_tokens(
    frame_values: Tensor,
    token_reference: Tensor,
    pair_reference: Tensor | None,
    small_molecule_mask: Tensor,
    atom_frames: Tensor,
) -> Tensor:
    r"""Compute packed template-pair features within each batch example."""
    if isinstance(token_reference, NestedTensor):
        token_offsets = token_reference.packed_offsets(device=token_reference.device, dtype=torch.long)
        lengths = token_offsets[1:] - token_offsets[:-1]
        batch = int(lengths.shape[0])
        total = int(token_offsets[-1].item()) if batch else 0
    elif token_reference.ndim == 1:
        batch = 1
        total = int(token_reference.shape[0])
    else:
        batch = int(token_reference.shape[0])
        total = batch * int(token_reference.shape[1])
    frames = _replace_small_molecule_frames(
        frame_values[:, :3, :],
        token_reference,
        small_molecule_mask,
        atom_frames,
    )
    mask = torch.ones(
        (1, 1, total, total),
        dtype=torch.bool,
        device=token_reference.device,
    )
    pair_matrix = _template_pair_features_typed(frames.reshape(1, 1, total, 3, 3), mask)
    if isinstance(token_reference, NestedTensor):
        assert isinstance(pair_reference, NestedTensor)
        row, col = _token_pair_indices(token_reference, pair_reference)
    else:
        device = token_reference.device
        if token_reference.ndim == 1:
            length = int(token_reference.shape[0])
        else:
            length = int(token_reference.shape[1])
        pair_batch = torch.arange(batch, device=device, dtype=torch.long).repeat_interleave(length * length)
        local = torch.arange(batch * length * length, device=device, dtype=torch.long) - pair_batch * (length * length)
        row = pair_batch * length + local // length
        col = pair_batch * length + local % length
    return pair_matrix[0, 0, row, col, :]


def _quaternion_matrices(quaternions: Tensor) -> Tensor:
    r"""Convert quaternions to rotation matrices over dense or nested leading axes."""
    w = quaternions[..., 0]
    x = quaternions[..., 1]
    y = quaternions[..., 2]
    z = quaternions[..., 3]
    entries = (
        w * w + x * x - y * y - z * z,
        2 * x * y - 2 * w * z,
        2 * x * z + 2 * w * y,
        2 * x * y + 2 * w * z,
        w * w - x * x + y * y - z * z,
        2 * y * z - 2 * w * x,
        2 * x * z - 2 * w * y,
        2 * y * z + 2 * w * x,
        w * w - x * x - y * y + z * z,
    )
    return torch.stack(entries, dim=-1).unflatten(-1, (3, 3))


def _sidechain_torsion_forward(module: RfDiffusionAATorsionHead, sequence: Tensor, state: Tensor) -> Tensor:
    r"""Apply the exact upstream torsion predictor residual over dense or nested token axes."""
    hidden = module.msa_projection(module.msa_norm(sequence)) + module.state_projection(module.state_norm(state))
    for block in module.blocks:
        hidden = block(hidden)
    hidden = module.output_projection(F.relu(hidden))
    dofs = get_chem_data(module._profile).NTOTALDOFS
    return hidden.reshape(*hidden.shape[:-1], dofs, 2)


def _binder_head_forward(module: RfDiffusionAAPaeBinderHead, pae: Tensor, same_chain: Tensor) -> Tensor:
    r"""Predict binder probability for dense or nested pair logits."""
    if not isinstance(pae, NestedTensor):
        return module(pae, same_chain)
    pair_batch = pae.packed_batch_indices(device=pae.device)
    if isinstance(same_chain, NestedTensor):
        same_values = same_chain.values()
    else:
        same_values = same_chain.reshape(-1)
    not_same = ~same_values.bool()
    batch = pae.shape[0]
    logits = pae.values()
    counts = torch.zeros(batch, dtype=torch.long, device=pae.device).index_add_(
        0, pair_batch, not_same.to(dtype=torch.long)
    )
    sums = logits.new_zeros((batch, logits.shape[-1])).index_add_(
        0, pair_batch, logits.masked_fill(~not_same[:, None], 0)
    )
    pooled = torch.where(
        (counts > 0).unsqueeze(-1),
        sums / counts.clamp_min(1).to(dtype=logits.dtype).unsqueeze(-1),
        torch.zeros_like(sums),
    )
    return torch.sigmoid(module.output_projection(pooled))


def _attention_forward(module: Attention, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    r"""Apply an attention module over arbitrary leading axes for dense and nested tensors."""
    if not any(isinstance(tensor, NestedTensor) for tensor in (query, key, value)):
        return module(query, key, value)
    heads = module.num_attention_heads
    dim = module.head_size
    q = module.query_projection(query).reshape(*query.shape[:-1], heads, dim) * module.scaling
    k = module.key_projection(key).reshape(*key.shape[:-1], heads, dim)
    v = module.value_projection(value).reshape(*value.shape[:-1], heads, dim)
    attn = torch.einsum("...qhd,...khd->...hqk", q, k)
    attn = F.softmax(attn, dim=-1)
    out = torch.einsum("...hqk,...khd->...qhd", attn, v).reshape(*query.shape[:-1], heads * dim)
    return module.output_projection(out)


def _apply_nested_pair_symmetry(
    pair: NestedTensor,
    token_reference: Tensor,
    repeat_length: int,
    neighbor_count: int,
    method: str,
) -> NestedTensor:
    r"""Apply block-wise repeat symmetrization to packed nested pair features."""
    if method not in {"mean", "max"}:
        fail("value_invalid", RequestRef("symmetry_method", str(method)), allowed=("mean", "max"))
    values = pair.values()
    has_template_axis = values.ndim == 3
    if not has_template_axis:
        values = values.unsqueeze(1)
    device = token_reference.device
    if isinstance(token_reference, NestedTensor):
        token_offsets = token_reference.packed_offsets(device=device, dtype=torch.long)
        lengths = token_offsets[1:] - token_offsets[:-1]
        batch = int(lengths.shape[0])
        pair_offsets = pair.packed_offsets(device=device, dtype=torch.long)
        pair_batch = pair.packed_batch_indices(device=device)
        total_pairs = pair.values().shape[0]
        local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets[pair_batch]
        length_per_pair = lengths[pair_batch]
        row_local = local // length_per_pair
        col_local = local % length_per_pair
    elif token_reference.ndim == 1:
        batch = 1
        length = int(token_reference.shape[0])
        lengths = torch.full((batch,), length, dtype=torch.long, device=device)
        pair_offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * (length * length)
        pair_batch = torch.zeros(length * length, dtype=torch.long, device=device)
        local = torch.arange(length * length, device=device, dtype=torch.long)
        row_local = local // length
        col_local = local % length
    else:
        batch = int(token_reference.shape[0])
        length = int(token_reference.shape[1])
        lengths = torch.full((batch,), length, dtype=torch.long, device=device)
        pair_offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * (length * length)
        pair_batch = torch.arange(batch, device=device, dtype=torch.long).repeat_interleave(length * length)
        local = torch.arange(batch * length * length, device=device, dtype=torch.long) - pair_batch * (length * length)
        row_local = local // length
        col_local = local % length
    if bool((lengths % repeat_length != 0).any()):
        fail("value_invalid", RequestRef("repeat_length", str(repeat_length)))
    row_block = row_local // repeat_length
    col_block = col_local // repeat_length
    delta = col_block - row_block
    category = torch.full((row_local.shape[0],), -1, dtype=torch.long, device=device)
    active = torch.zeros_like(delta, dtype=torch.bool)
    for candidate in range(2 * neighbor_count + 1):
        offset = int(((candidate + 1) // 2) * (1 if candidate % 2 == 0 else -1))
        matches = delta == -offset
        active |= matches
        category = torch.where(matches, torch.full_like(category, candidate), category)
    selected = torch.nonzero(active, as_tuple=False).squeeze(-1)
    if selected.numel() == 0:
        result_values = values[:, 0, :] if not has_template_axis else values
        return pair.packed_like(result_values)
    category_count = 2 * neighbor_count + 1
    offset_size = repeat_length * repeat_length
    block_offset = (row_local[selected] % repeat_length) * repeat_length + (col_local[selected] % repeat_length)
    keys = (pair_batch[selected] * category_count + category[selected]) * offset_size + block_offset
    selected_values = values[selected]
    factor = batch * category_count * offset_size
    counts = torch.zeros(factor, dtype=selected_values.dtype, device=device).index_add_(
        0, keys, torch.ones_like(keys, dtype=selected_values.dtype)
    )
    expand = keys[:, None, None].expand_as(selected_values)
    if method == "mean":
        result = selected_values.new_zeros((factor, selected_values.shape[1], selected_values.shape[2]))
        result.index_add_(0, keys, selected_values)
        averages = result / counts.clamp_min(1.0)[:, None, None]
    else:
        maxima = torch.full(
            (factor, selected_values.shape[1], selected_values.shape[2]),
            float("-inf"),
            dtype=selected_values.dtype,
            device=device,
        )
        maxima.scatter_reduce_(0, expand, selected_values, reduce="amax", include_self=True)
        averages = maxima
    updated = values.clone()
    updated[selected] = averages[keys]
    if not has_template_axis:
        updated = updated[:, 0, :]
    return pair.packed_like(updated)


def _init_RfDiffusionAATrunk(module: RfDiffusionAATrunk) -> None:
    r"""Initialize every encoder block and the refinement module."""
    for block in module.extra_blocks:
        _initialize_parameters(block)  # type: ignore
    for block in module.main_blocks:
        _initialize_parameters(block)  # type: ignore
    if module.num_refinement_blocks > 0:
        _initialize_parameters(module.refiner)


def _init_RfDiffusionAAMsaUpdate(module: RfDiffusionAAMsaUpdate) -> None:
    lecun_normal_(module.radial_projection.weight)
    lecun_normal_(module.state_projection.weight)
    _zero_bias(module.radial_projection)
    _zero_bias(module.state_projection)


def _init_RfDiffusionAATrunkBlock(module: RfDiffusionAATrunkBlock) -> None:
    r"""Initialize the MSA, pair, and structure update modules."""
    _initialize_parameters(module.msa_update)
    _initialize_parameters(module.msa_to_pair)
    _initialize_parameters(module.pair_update)
    _initialize_parameters(module.structure_update)


def _init_RfDiffusionAAMsaEmbeddings(module: RfDiffusionAAMsaEmbeddings) -> None:
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.element_projection.weight)
    lecun_normal_(module.query_embedding.weight)
    lecun_normal_(module.pair_left_embedding.weight)
    lecun_normal_(module.pair_right_embedding.weight)
    lecun_normal_(module.state_embedding.weight)
    _zero_bias(module.msa_projection)


def _init_RfDiffusionAAExtraMsaEmbeddings(module: RfDiffusionAAExtraMsaEmbeddings) -> None:
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.element_projection.weight)
    _zero_bias(module.msa_projection)


def _init_RfDiffusionAABondEmbeddings(module: RfDiffusionAABondEmbeddings) -> None:
    lecun_normal_(module.projection.weight)
    _zero_bias(module.projection)


def _init_RfDiffusionAATemplateEmbedder(module: RfDiffusionAATemplateEmbedder) -> None:
    lecun_normal_(module.template_projection.weight)
    lecun_normal_(module.element_left_projection.weight)
    lecun_normal_(module.element_right_projection.weight)
    _zero_bias(module.template_projection)
    _initialize_parameters(module.template_pair_stack)
    nn.init.kaiming_normal_(module.single_input_projection.weight, nonlinearity="relu")
    lecun_normal_(module.single_element_projection.weight)
    _zero_bias(module.single_input_projection)
    lecun_normal_(module.single_output_projection.weight)
    _zero_bias(module.single_output_projection)


def _init_RfDiffusionAATemplatePairStack(module: RfDiffusionAATemplatePairStack) -> None:
    lecun_normal_(module.single_projection.weight)
    lecun_normal_(module.element_projection.weight)
    _zero_bias(module.single_projection)
    for block in module.blocks:
        _initialize_parameters(block)  # type: ignore


def _init_RfDiffusionAAMsaPairRecycling(module: RfDiffusionAAMsaPairRecycling) -> None:
    lecun_normal_(module.distance_projection.weight)
    _zero_bias(module.distance_projection)


def _init_RfDiffusionAAAllTrackRecycling(module: RfDiffusionAAAllTrackRecycling) -> None:
    lecun_normal_(module.distance_projection.weight)
    _zero_bias(module.distance_projection)
    lecun_normal_(module.torsion_projection.weight)
    _zero_bias(module.torsion_projection)


def _init_RfDiffusionAAPairUpdate(module: RfDiffusionAAPairUpdate) -> None:
    lecun_normal_(module.radial_projection.weight)
    _zero_bias(module.radial_projection)
    lecun_normal_(module.left_projection.weight)
    _zero_bias(module.left_projection)
    lecun_normal_(module.right_projection.weight)
    _zero_bias(module.right_projection)
    nn.init.zeros_(module.gate_projection.weight)
    nn.init.ones_(module.gate_projection.bias)


def _init_RfDiffusionAAOuterProductUpdate(module: RfDiffusionAAOuterProductUpdate) -> None:
    lecun_normal_(module.left_projection.weight)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    nn.init.zeros_(module.right_projection.bias)
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RfDiffusionAAStructureUpdate(module: RfDiffusionAAStructureUpdate) -> None:
    lecun_normal_(module.node_projection.weight)
    lecun_normal_(module.edge_projection.weight)
    _zero_bias(module.node_projection)
    _zero_bias(module.edge_projection)


_recycling_modules: dict[str, type[nn.Module]] = {
    "msa_pair": RfDiffusionAAMsaPairRecycling,
    "all": RfDiffusionAAAllTrackRecycling,
}


_PARAMETER_INITIALIZERS: dict[type[nn.Module], Callable[[Any], None]] = {
    RfDiffusionAATrunk: _init_RfDiffusionAATrunk,
    RfDiffusionAAMsaUpdate: _init_RfDiffusionAAMsaUpdate,
    RfDiffusionAATrunkBlock: _init_RfDiffusionAATrunkBlock,
    RfDiffusionAAMsaEmbeddings: _init_RfDiffusionAAMsaEmbeddings,
    RfDiffusionAAExtraMsaEmbeddings: _init_RfDiffusionAAExtraMsaEmbeddings,
    RfDiffusionAABondEmbeddings: _init_RfDiffusionAABondEmbeddings,
    RfDiffusionAATemplateEmbedder: _init_RfDiffusionAATemplateEmbedder,
    RfDiffusionAATemplatePairStack: _init_RfDiffusionAATemplatePairStack,
    RfDiffusionAAMsaPairRecycling: _init_RfDiffusionAAMsaPairRecycling,
    RfDiffusionAAAllTrackRecycling: _init_RfDiffusionAAAllTrackRecycling,
    RfDiffusionAAPairUpdate: _init_RfDiffusionAAPairUpdate,
    RfDiffusionAAOuterProductUpdate: _init_RfDiffusionAAOuterProductUpdate,
    RfDiffusionAAStructureUpdate: _init_RfDiffusionAAStructureUpdate,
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


def _flat_values(tensor: Tensor) -> Tensor:
    return (tensor.values() if isinstance(tensor, NestedTensor) else tensor).reshape(-1)


def _as_pairs(reference: Tensor, values: Tensor) -> Tensor:
    if isinstance(reference, NestedTensor):
        return reference.packed_like(values.reshape_as(reference.values()))
    return values.reshape_as(reference)


def _token_pair_indices(tokens: Tensor, pair: Tensor) -> tuple[Tensor, Tensor]:
    r"""Return global row and column token indices in pair storage order."""
    device = tokens.device
    column_major = isinstance(pair, NestedTensor) and pair.packed_dim_order[0] > pair.packed_dim_order[1]
    if isinstance(tokens, NestedTensor) and tokens.ragged_dims:
        offsets = tokens.packed_offsets(device=device, dtype=torch.long)
        lengths = offsets.diff()
        if isinstance(pair, NestedTensor) and len(pair.ragged_dims) == 2:
            batch = pair.packed_batch_indices(device=device)
            pair_offsets = pair.packed_offsets(device=device, dtype=torch.long)
        else:
            counts = lengths.square()
            batch = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), counts)
            pair_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        local = torch.arange(batch.numel(), device=device) - pair_offsets[batch]
        base, width = offsets[batch], lengths[batch]
        row, column = base + local // width, base + local % width
    else:
        if tokens.ndim == 1:
            batch_size, length = 1, tokens.shape[0]
        elif isinstance(tokens, NestedTensor):
            batch_size, length = tokens.values().shape[:2]
        else:
            batch_size, length = tokens.shape[:2]
        indices = torch.arange(batch_size * length, device=device).reshape(batch_size, length)
        rows, columns = torch.broadcast_tensors(indices.unsqueeze(2), indices.unsqueeze(1))
        row, column = rows.reshape(-1), columns.reshape(-1)
    return (column, row) if column_major else (row, column)


def _nearest_links(
    residue: Tensor,
    atom: Tensor,
    bonds: Tensor,
    distance: Tensor,
    row: Tensor,
    col: Tensor,
    limits: tuple[int, int] | None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Resolve residue and atom endpoints once per token, breaking ties by edge order."""
    separation = residue[col] - residue[row]
    if limits is not None:
        separation.clamp_(*limits)
    source_atom = atom[row]
    size = residue.numel()
    missing = torch.full_like(residue, size)
    link = (bonds == 6) & source_atom
    partner = missing.scatter_reduce(0, row, col.masked_fill(~link, size), reduce="amin")
    anchor = missing.scatter_reduce(0, col, row.masked_fill(~link, size), reduce="amin")
    candidate = torch.where(source_atom, col.masked_fill(partner[col] == size, size), anchor[col])
    metric = torch.where(source_atom, distance, separation.abs())
    limit = torch.iinfo(torch.long).max
    metric.masked_fill_(candidate == size, limit)
    best = torch.full_like(residue, limit).scatter_reduce(0, row, metric, reduce="amin")
    nearest = missing.scatter_reduce(0, row, candidate.masked_fill(metric != best[row], size), reduce="amin")
    linked = nearest != size
    tokens = torch.arange(size, device=residue.device)
    nearest = torch.where(linked, nearest, tokens)
    residue_ref = torch.where(atom & linked, partner[nearest], tokens)
    return linked, residue[residue_ref], torch.where(atom, 0, nearest - tokens)


def _relative_position_distances(
    residue_index: Tensor,
    bond_type_features: Tensor,
    bond_distance_matrix: Tensor,
    small_molecule_mask: Tensor,
    *,
    min_residue_position: int = -32,
    max_residue_position: int = 32,
    max_atom_position: int = 8,
    clamp_link_distance: bool = True,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Return sequence and bond distances for residue, atom and mixed token pairs."""
    if dtype is None:
        dtype = bond_distance_matrix.dtype
    if (
        isinstance(bond_type_features, NestedTensor)
        and isinstance(bond_distance_matrix, NestedTensor)
        and bond_distance_matrix.packed_dim_order != bond_type_features.packed_dim_order
    ):
        bond_distance_matrix = bond_distance_matrix.transpose(-1, -2).contiguous().transpose(-1, -2)
        if bond_distance_matrix.packed_dim_order != bond_type_features.packed_dim_order:
            bond_distance_matrix = bond_distance_matrix.contiguous()
    residue = _flat_values(residue_index).long()
    atom = _flat_values(small_molecule_mask).bool()
    bonds = _flat_values(bond_type_features)
    distance = torch.nan_to_num(
        _flat_values(bond_distance_matrix.expand_as(bond_type_features)), posinf=float(max_atom_position)
    ).long()
    row, col = _token_pair_indices(residue_index, bond_type_features)
    limits = (min_residue_position, max_residue_position) if clamp_link_distance else None
    linked, seq, shift = _nearest_links(residue, atom, bonds, distance, row, col, limits)
    source_atom, target_atom = atom[row], atom[col]
    mixed = source_atom ^ target_atom
    unlinked = mixed & ~linked[row]
    seq_distance = (seq[col] - seq[row]).clamp_(min_residue_position, max_residue_position)
    seq_distance.masked_fill_(unlinked, max_residue_position)
    seq_distance.masked_fill_(source_atom & target_atom, max_residue_position + 1)
    seq_distance = seq_distance.to(dtype)

    if isinstance(residue_index, NestedTensor) and residue_index.ragged_dims:
        lengths = residue_index.element_sizes(device=residue.device)[:, 0]
        width = lengths[residue_index.packed_batch_indices(device=residue.device)[row]]
    elif isinstance(residue_index, NestedTensor):
        width = residue_index.values().shape[-1]
    else:
        width = residue_index.shape[-1]
    if isinstance(bond_type_features, NestedTensor) and bond_type_features.packed_dim_order == (1, 0):
        row, col = col, row
    mapped = torch.arange(distance.numel(), device=residue.device) + shift[row] * width + shift[col]
    atom_distance = (distance[mapped] + mixed).masked_fill_(unlinked, max_atom_position)
    atom_distance.masked_fill_(~source_atom & ~target_atom, max_atom_position + 1)
    return _as_pairs(bond_type_features, seq_distance), _as_pairs(bond_type_features, atom_distance.to(dtype))


def _sequence_separation(
    residue_index: Tensor,
    bond_type_features: Tensor,
    bond_distance_matrix: Tensor,
    small_molecule_mask: Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> Tensor:
    r"""Return signed sequence adjacency, atom adjacency, or a direct mixed-link indicator."""
    if dtype is None:
        dtype = bond_distance_matrix.dtype
    row, col = _token_pair_indices(residue_index, bond_type_features)
    residue = _flat_values(residue_index).long()
    atom = _flat_values(small_molecule_mask).bool()
    delta = residue[col] - residue[row]
    distance = torch.nan_to_num(_flat_values(bond_distance_matrix.expand_as(bond_type_features)), posinf=8.0).long()
    separation = torch.where(atom[row], distance.masked_fill(distance > 1, 0), delta.masked_fill(delta.abs() > 1, 0))
    separation = torch.where(atom[row] ^ atom[col], _flat_values(bond_type_features) == 6, separation)
    return _as_pairs(bond_type_features, separation.to(dtype)).unsqueeze(-1)


@torch.inference_mode(False)
def _chiral_constraint_gradient(backbone_coordinates: Tensor, chiral_constraints: Tensor) -> Tensor:
    r"""Return detached gradients of per-example mean squared angular errors."""
    nested = isinstance(backbone_coordinates, NestedTensor)
    coordinates = backbone_coordinates.values() if nested else backbone_coordinates
    values = coordinates.reshape(-1, *coordinates.shape[-2:])
    device = values.device
    if nested and backbone_coordinates.ragged_dims:
        offsets = backbone_coordinates.packed_offsets(device=device)[:-1]
    elif not nested and coordinates.ndim == 3:
        offsets = torch.zeros(1, device=device, dtype=torch.long)
    else:
        offsets = torch.arange(coordinates.shape[0], device=device) * coordinates.shape[1]
    batch = offsets.shape[0]
    if isinstance(chiral_constraints, NestedTensor) and chiral_constraints.ragged_dims:
        rows = chiral_constraints.values().detach()
        row_batch = chiral_constraints.packed_batch_indices(device=device)
    else:
        constraints = (
            chiral_constraints.values() if isinstance(chiral_constraints, NestedTensor) else chiral_constraints
        )
        rows = constraints.detach().reshape(-1, 5)
        if constraints.ndim == 3 and constraints.shape[0] == batch:
            row_batch = torch.arange(batch, device=device).repeat_interleave(constraints.shape[1])
        else:
            row_batch = torch.zeros(rows.shape[0], device=device, dtype=torch.long)
    idx = rows[:, :4].long()
    valid_row = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 2] != idx[:, 3])
    indices = offsets[row_batch, None] + idx
    counts = torch.zeros(batch, dtype=torch.long, device=device).index_add(0, row_batch, valid_row.long())

    def loss(coords: Tensor) -> Tensor:
        points = coords[:, 1][indices]
        angles = stabilized_dihedral_angle(points[:, 0], points[:, 1], points[:, 2], points[:, 3], eps=1e-6)
        squared = torch.square(angles - rows[:, 4].to(dtype=angles.dtype)) * valid_row.to(dtype=angles.dtype)
        sums = squared.new_zeros(batch).index_add(0, row_batch, squared)
        return (sums / counts.clamp_min(1).to(squared.dtype)).sum()

    with torch.autocast(device_type=device.type, enabled=False):
        gradient = torch.func.grad(loss)(values.detach().clone()).reshape_as(coordinates)
    return backbone_coordinates.packed_like(gradient) if nested else gradient


def _striped_pair_update(
    operation: Callable[[Tensor, Tensor], Tensor], pair: Tensor, radial: Tensor, crop: int
) -> Tensor:
    r"""Add the mean update from all overlapping pairs of half-width stripes."""
    half = crop // 2
    crop = 2 * half
    length = pair.shape[-2]
    if not 0 < crop <= length:
        return pair + operation(pair, radial)

    packed = isinstance(pair, NestedTensor)
    if packed and pair.packed_dim_order[0] > pair.packed_dim_order[1]:
        pair = pair.contiguous()
    if isinstance(radial, NestedTensor) and radial.packed_dim_order[0] > radial.packed_dim_order[1]:
        radial = radial.contiguous()
    nested = packed and len(pair.ragged_dims) == 2
    values = pair.values() if packed else pair
    features = radial.values() if isinstance(radial, NestedTensor) else radial
    if nested:
        lengths = pair.element_sizes(device=pair.device, dtype=torch.long)[:, -2]
        offsets = pair.packed_offsets(device=pair.device, dtype=torch.long)
    else:
        values, features = values.flatten(0, -2), features.flatten(0, -2)
        batch = values.shape[0] // (length * length)
        lengths = torch.full((batch,), length, device=pair.device, dtype=torch.long)
        offsets = torch.arange(batch, device=pair.device) * (length * length)

    def gather(source: Tensor, cells: Tensor) -> Tensor:
        block = source[cells]
        return block.movedim(-2, 1).flatten(0, 1) if source.ndim == 3 else block

    total = torch.zeros_like(values)
    counts = values.new_zeros(values.shape[0], dtype=torch.int32)

    def accumulate(cells: Tensor, update: Tensor) -> None:
        total.index_add_(0, cells, update.to(values.dtype))
        counts.index_add_(0, cells, torch.ones_like(cells, dtype=counts.dtype))

    if nested:
        sample = pair.packed_batch_indices()
        local = torch.arange(sample.numel(), device=pair.device) - offsets[sample]
        widths = lengths[sample]
        first_cells = ((local // widths < crop) & (local % widths < crop)).nonzero(as_tuple=True)[0]
        first_pair = pair[..., :crop, :crop, :]
        first_radial = radial[..., :crop, :crop, :]
        if values.ndim == 3 and isinstance(first_pair, NestedTensor):
            t_dim = values.shape[1]
            p_flat = first_pair.values().movedim(-2, 0).flatten(0, 1)
            r_flat = (
                first_radial.values().movedim(-2, 0).flatten(0, 1)
                if isinstance(first_radial, NestedTensor)
                else first_radial.flatten(0, 1)
            )
            c_lens = lengths.clamp_max(crop).repeat(t_dim)
            c_list = c_lens.tolist()
            sq_list = [c * c for c in c_list]
            p_nested = NestedTensor(
                [part.reshape(c, c, -1) for part, c in zip(p_flat.split(sq_list, dim=0), c_list, strict=True)],
                ragged_dims=(0, 1),
            )
            r_nested = NestedTensor(
                [part.reshape(c, c, -1) for part, c in zip(r_flat.split(sq_list, dim=0), c_list, strict=True)],
                ragged_dims=(0, 1),
            )
            first_out = operation(p_nested, r_nested)
            out_v = first_out.values() if isinstance(first_out, NestedTensor) else first_out.flatten(0, 2)
            accumulate(first_cells, out_v.unflatten(0, (t_dim, first_cells.numel())).movedim(0, -2))
        else:
            first = operation(first_pair, first_radial)
            accumulate(first_cells, first.values() if isinstance(first, NestedTensor) else first.flatten(0, 2))

    stripe = torch.arange(half, device=pair.device)
    boxes = (length + half - 1) // half
    for left in range(boxes - 1):
        for right in range(left + 1, boxes):
            if nested and right == 1:
                continue
            active = (lengths > right * half).nonzero(as_tuple=True)[0] if nested else slice(None)
            width = lengths[active]
            shift = ((right + 1) * half - width).clamp_min(0)[:, None]
            a = stripe + left * half
            b = stripe + right * half - shift
            indices = torch.cat((a - shift if left + 1 == right else a.expand_as(b), b), dim=-1)
            cells = offsets[active, None, None] + indices[:, :, None] * width[:, None, None] + indices[:, None, :]
            block = operation(gather(values, cells), gather(features, cells))
            if values.ndim == 3:
                block = block.unflatten(0, (width.numel(), values.shape[1])).movedim(1, -2)
            accumulate(cells.flatten(), block.flatten(0, 2))

    update = total / counts.reshape(-1, *([1] * (values.ndim - 1)))
    if packed:
        return pair + pair.packed_like(update.reshape_as(pair.values()))
    return pair + update.reshape_as(pair)


def _striped_pair_transition(transition: Callable[[Tensor], Tensor], pair: Tensor, crop: int) -> Tensor:
    r"""Apply the pointwise residual in bounded blocks when the pair update is cropped."""
    length = pair.shape[-2]
    if not 0 < 2 * (crop // 2) <= length:
        return pair + transition(pair)
    if isinstance(pair, NestedTensor):
        updates = torch.cat([transition(block) for block in pair.values().split(16384)], dim=0)
        return pair + pair.packed_like(updates)
    rows = max(16384 // length, 1)
    return pair + torch.cat([transition(block) for block in pair.split(rows, dim=-3)], dim=-3)


@tensorclass
class RfDiffusionAAInput:
    r"""
    Numerical input features for RFdiffusion All-Atom.

    The leading axis is the batch axis unless noted. Atom features use the
    36-slot RFAA all-atom representation; ligand tokens use slot ``1`` as their
    coordinate frame. The processor prepares dense ``B=1`` features. Dense
    batches carry equal-shaped leading ``B`` axes; variable-length batches use
    batch-first ``NestedTensor`` fields over the token axis, as produced by
    :func:`ofoldx.models.training.collate`. Nested elements use the unbatched
    shapes obtained by removing the processor's leading batch axis.

    Attributes:
        clustered_msa: Clustered MSA features with shape ``(B, 1, L, clustered_msa_channels)``.
        extra_msa: Extra MSA features with shape ``(B, 1, L, extra_msa_channels)``.
        token_ids: Visible query indices with shape ``(B, L)`` in canonical 72-class token order.
        unmasked_token_ids: Original query indices with shape ``(B, L)`` before sequence masking.
        element_ids: Optional per-token element index with shape ``(B, L)`` into the 47 canonical
            element/ATM classes (``47`` marks non-element residue tokens).
        chemistry_rows: Optional per-token index with shape ``(B, L)`` into the 80-row all-atom
            chemistry tables. Hidden residues use the mask row and ligand atoms keep their element-specific rows.
        coordinates: Initial all-atom coordinates with shape ``(B, L, 36, 3)``.
        torsions: Side-chain torsion pairs with shape ``(B, L, 20, 2)``.
        residue_indices: Per-token chain sequence indices with shape ``(B, L)``.
        bond_features: Pair token bond classes with shape ``(B, L, L)``.
        bond_distances: Pairwise topological bond distances with shape ``(B, L, L)``.
        chiral_constraints: Chiral centre definitions with shape ``(B, C_chiral, 5)``.
        atom_frames: Ligand atom frame triples with shape ``(B, A, 3, 2)``.
        template_single_features: Template single features with shape ``(B, T, L, total_template_single_channels)``.
        template_pair_features: Template pair features with shape ``(B, T, L, L, template_pair_channels)``.
        template_coordinates: Template C-alpha coordinates with shape ``(B, T, L, 3)``.
        template_torsions: Template torsion angles with shape ``(B, T, L, template_torsion_channels)``.
        template_mask: Template pair mask with shape ``(B, T, L, L)``.
        same_chain_matrix: Same-chain pair indicator with shape ``(B, L, L)``.
        generated_mask: Optional per-token structure/identity generation mask with shape ``(B, L)`` or ``(L,)``.
            ``True`` marks generated positions; ``False`` marks fixed motif and ligand positions.
            The processor masks sequence identities at generated positions before ``forward``.
        small_molecule_mask: Optional small-molecule token mask with shape ``(B, L)`` or ``(L,)``.
        terminus_types: Optional terminus markers with shape ``(B, L)`` (``1`` N, ``2`` C).
        motif_mask: Optional fixed-structure mask passed to the structure track.
        previous_msa: Optional recycled MSA features with shape ``(B, L, msa_size)``.
        previous_pair: Optional recycled pair features with shape ``(B, L, L, pair_size)``.
        previous_state: Optional recycled state features with shape ``(B, L, state_size)``.
        recycle_mask: Optional recycle coordinate mask with shape ``(B, L, L)``.
        symmetry_ids: Optional symmetry identifiers.
        symmetry_subunits: Optional symmetry subunit map.
        symmetry_rotations: Optional symmetry rotation matrices.
        symmetry_metadata: Optional symmetry metadata.
    """

    clustered_msa: Tensor = field(metadata={"ragged_dims": (1,)})
    extra_msa: Tensor = field(metadata={"ragged_dims": (1,)})
    token_ids: Tensor = field(metadata={"ragged_dims": (0,)})
    unmasked_token_ids: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    torsions: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_indices: Tensor = field(metadata={"ragged_dims": (0,)})
    bond_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    bond_distances: Tensor = field(metadata={"ragged_dims": (0, 1)})
    chiral_constraints: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_frames: Tensor = field(metadata={"ragged_dims": (0,)})
    template_single_features: Tensor = field(metadata={"ragged_dims": (1,)})
    template_pair_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    template_coordinates: Tensor = field(metadata={"ragged_dims": (1,)})
    template_torsions: Tensor = field(metadata={"ragged_dims": (1,)})
    template_mask: Tensor = field(metadata={"ragged_dims": (1, 2)})
    same_chain_matrix: Tensor = field(metadata={"ragged_dims": (0, 1)})
    element_ids: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    chemistry_rows: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    generated_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    small_molecule_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    terminus_types: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    motif_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    previous_msa: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    previous_pair: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    previous_state: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    recycle_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    symmetry_ids: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    symmetry_subunits: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    symmetry_rotations: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    symmetry_metadata: Any = None


class RfDiffusionAAOutput(TensorCollection):
    r"""
    Predictions and confidence logits from one RFdiffusion All-Atom pass.

    Attributes:
        coordinates: Final all-atom coordinates with shape ``(B, L, 36, 3)`` in angstroms.
        backbone_frames: Stacked backbone-frame updates with shape ``(B, blocks, L, 3, 3)``.
        torsions: Stacked torsion angle updates with shape ``(B, blocks, L, 20, 2)``.
        distogram_logits: Token-pair distance logits with shape ``(B, 61, L, L)``.
        omega_logits: Planar-orientation logits with shape ``(B, 37, L, L)``.
        theta_logits: Dihedral-orientation logits with shape ``(B, 37, L, L)``.
        phi_logits: Dihedral-orientation logits with shape ``(B, 19, L, L)``.
        sequence_logits: Masked canonical token logits with shape ``(B, L, 72)``.
        pae_logits: Predicted aligned error logits with shape ``(B, 64, L, L)``.
        pde_logits: Predicted distance error logits with shape ``(B, 64, L, L)``.
        binder_probability: Binder probability with shape ``(B, 1)``.
        plddt_logits: Per-token lDDT-bin logits with shape ``(B, 50, L)``.
        msa: Final seed MSA representation with shape ``(B, L, msa_size)``.
        pair: Final pair representation with shape ``(B, L, L, pair_size)``.
        state: Final single-state representation with shape ``(B, L, state_size)``.
        quaternions: Optional frame quaternion updates.

    Dense batched inputs return stacked tensors with leading ``B``; ragged ``NestedTensor``
    inputs return batch-first ``NestedTensor`` fields preserving the ragged token axis and adding
    the corresponding leading block or channel axes to each field.
    """

    coordinates: Tensor
    backbone_frames: Tensor
    torsions: Tensor
    distogram_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor
    sequence_logits: Tensor
    pae_logits: Tensor
    pde_logits: Tensor
    binder_probability: Tensor
    plddt_logits: Tensor
    msa: Tensor
    pair: Tensor
    state: Tensor
    quaternions: OptionalTensor

    @property
    def backbone_coordinates(self) -> Tensor:
        r"""Predicted final backbone coordinates mapped from the last per-block frame."""
        return self.backbone_frames[:, -1]

    @property
    def distogram_probabilities(self) -> Tensor | NestedTensor:
        r"""Return distance-bin probabilities on shape ``(B, num_distance_bins, L, L)``."""
        return _decode_bin_logits(self.distogram_logits, None, keep_bin_axis=True)

    @property
    def logits(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Return distance and orientation logits in canonical distance-first order."""
        return self.distogram_logits, self.omega_logits, self.theta_logits, self.phi_logits

    @property
    def pae(self) -> Tensor | NestedTensor:
        r"""Decode expected aligned error in angstroms using adaptive bin centers."""
        logits = self.pae_logits
        num_pae_bins = int(logits.shape[1])
        step = 0.5
        bins = torch.linspace(
            step * 0.5,
            step * num_pae_bins - step * 0.5,
            num_pae_bins,
            device=logits.device,
            dtype=logits.dtype,
        )
        return _decode_bin_logits(logits, bins, keep_bin_axis=False)

    @property
    def pde(self) -> Tensor | NestedTensor:
        r"""Decode expected distance error in angstroms using adaptive bin centers."""
        logits = self.pde_logits
        num_pde_bins = int(logits.shape[1])
        step = 0.3
        bins = torch.linspace(
            step * 0.5,
            step * num_pde_bins - step * 0.5,
            num_pde_bins,
            device=logits.device,
            dtype=logits.dtype,
        )
        return _decode_bin_logits(logits, bins, keep_bin_axis=False)

    @property
    def plddt(self) -> Tensor | NestedTensor:
        r"""Decode expected per-token pLDDT in ``[0, 1]`` from the confidence logits."""
        logits = self.plddt_logits
        num_plddt_bins = int(logits.shape[1])
        bins = torch.linspace(1.0 / num_plddt_bins, 1.0, num_plddt_bins, device=logits.device, dtype=logits.dtype)
        return _decode_bin_logits(logits, bins, keep_bin_axis=False)


class RfDiffusionAATrajectory(TensorCollection):
    r"""
    One RFdiffusion All-Atom reverse-sampling trajectory.

    Attributes:
        timesteps: Ascending-final diffusion timesteps with shape ``(S,)`` for unbatched outputs,
            ``(B, S)`` for batched dense and ragged nested outputs (index ``S - 1`` is the final
            denoised step).
        plddt_fraction: Per-step, per-token lDDT fractions with shape ``(S, L)``.
        predicted_clean_coordinates: Predicted-clean ``pX0`` atom14 coordinates with
            shape ``(S, L, 14, 3)`` in angstroms.
        next_step_coordinates: Next-step ``Xt-1`` atom14 coordinates with shape
            ``(S, L, 14, 3)`` in angstroms.
    """

    timesteps: Tensor
    plddt_fraction: Tensor
    predicted_clean_coordinates: Tensor
    next_step_coordinates: Tensor


class RfDiffusionAASamplingOutput(TensorCollection):
    r"""
    Predictions from one RFdiffusion All-Atom sampling call.

    Attributes:
        coordinates: Final atom14 coordinates with shape ``(L, 14, 3)`` in angstroms.
        sequence: Decoded canonical sequence one-hot features with shape ``(L, 72)``.
        sequence_indices: Decoded canonical sequence token indices with shape ``(L,)`` in the
            72-class canonical vocabulary (``0..71``).
        plddt_fraction: Per-token lDDT fractions with shape ``(L,)`` on the 0--1 scale, evaluated with
            ``linspace(1/n, 1, n)`` bin centers.
        trajectory: Optional reverse-sampling trajectory retained when requested.

    Dense batch-one sampling outputs use unbatched shapes above. Dense batches prepend ``B``
    to every field; ragged batches return batch-first ``NestedTensor`` fields matching the
    input token layout (including nested trajectory fields), with timesteps as a dense
    ``(B, S)`` tensor and per-step trajectory fields using ``(B, S, L, ...)`` logical axes.
    """

    coordinates: Tensor
    sequence: Tensor
    sequence_indices: Tensor
    plddt_fraction: Tensor
    trajectory: RfDiffusionAATrajectory | None = None


@tensorclass
class RfDiffusionAAStructureTarget:
    r"""
    Clean all-atom coordinate and token truth for RFdiffusion All-Atom training.

    Upstream ``RosettaCommons/RFdiffusion`` did not release training scripts for
    RFdiffusionAA; this target supports the paper-based objective from Krishna et al. (2024).

    Attributes:
        coordinates: Target slot coordinates with shape ``(B, L, 36, 3)`` in angstroms.
        coordinate_mask: Resolved slot-atom mask with shape ``(B, L, 36)``.
        token_mask: Valid token mask with shape ``(B, L)``.
        token_ids: Unmasked canonical token class indices with shape ``(B, L)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_ids: Tensor = field(metadata={"ragged_dims": (0,)})
