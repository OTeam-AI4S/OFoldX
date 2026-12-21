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
from collections.abc import Callable, Sequence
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
    STANDARD_AMINO_ACID_TOKEN_IDS,
    STANDARD_AMINO_ACID_TOKENS,
    STANDARD_DNA_TOKEN_IDS,
    STANDARD_DNA_TOKENS,
    STANDARD_RNA_TOKEN_IDS,
    STANDARD_RNA_TOKENS,
    TOKEN_INDEX,
    TOKENS,
)
from ...errors import RequestRef, fail
from ...functions.atom.coordinates import reference_frame_coordinates, torsion_mask
from ...functions.chemistry import angle_features, dihedral_features, is_nucleic_token, is_protein_token
from ...functions.diffusion.allatom import axis_angle_to_matrix, get_beta_schedule, matrix_to_axis_angle
from ...functions.geometry import backbone_frame, dihedral_angle, make_axis_rotation, make_rotation_x, make_rotation_z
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
from ..tensors import TensorCollection
from .config import (
    RFDIFFUSIONAA_ELEMENT_TOKEN_COUNT,
    RFDIFFUSIONAA_ELEMENT_TOKEN_OFFSET,
    RFDIFFUSIONAA_EMBEDDING_TOKEN_CLASSES,
    RFDIFFUSIONAA_SEQUENCE_TOKEN_CLASSES,
    RfDiffusionAAConfig,
    RfDiffusionAASe3Config,
)
from .diffusion import EuclideanDiffuser, Igso3, Slerp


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
        *,
        num_recycles: int | None = None,
        pair_crop: int = -1,
        graph_top_k: int = 0,
    ) -> RfDiffusionAAOutput:
        r"""
        Predict all-atom coordinates, representations, and auxiliary logits.

        Args:
            input: Prepared RFdiffusion All-Atom input features. Dense batches carry a leading batch
                axis; batch-first ``NestedTensor`` inputs carry variable token lengths.
            num_recycles: Number of recycle passes, including the final pass.
                ``None`` uses the configured inference default.
            pair_crop: Optional pair-to-pair crop width.
            graph_top_k: Optional top-k graph crop width.

        Returns:
            Predicted all-atom coordinates, frame and torsion trajectories, and auxiliary logits,
            with the same dense or ragged nested batch layout as the input.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive or input layouts are inconsistent.
        """
        num_recycles = self.config.inference.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))

        batch_size = input.unmasked_token_ids.shape[0]
        dtype = input.clustered_msa.dtype
        element_ids = input.element_ids
        chemistry_rows = cast(Tensor, input.chemistry_rows)
        input_coordinates = input.coordinates
        small_molecule_mask = cast(Tensor, input.small_molecule_mask)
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
                is_prot=is_protein,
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
            quaternions=quaternions if self.get_quaternion else None,
            batch_size=[int(batch_size)],
        )

    @torch.inference_mode()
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
        generator: torch.Generator | None,
        translation_noise_scale: float | None = None,
        rotation_noise_scale: float | None = None,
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
            generator=generator,
            translation_noise_scale=float(inference.translation_noise_scale),
            rotation_noise_scale=float(inference.rotation_noise_scale),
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
            template_pair_features = _pack_nested_values(input.template_pair_features, pair_values.unsqueeze(1))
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
        unmasked_values = (
            _flatten_token_field(input.unmasked_token_ids, token_reference)
            .to(device=device, dtype=torch.long)
            .reshape(-1)
        )
        unmasked_token_fields = _restore_token_field(unmasked_values, input.unmasked_token_ids, token_reference)
        if input.chemistry_rows is not None:
            chemistry_values = (
                _flatten_token_field(input.chemistry_rows, token_reference)
                .to(device=device, dtype=torch.long)
                .reshape(-1)
            )
            chemistry_reference = input.chemistry_rows
        else:
            derived_rows = _chemistry_rows_from_tokens(input.unmasked_token_ids, input.element_ids)
            chemistry_values = (
                _flatten_token_field(derived_rows, token_reference).to(device=device, dtype=torch.long).reshape(-1)
            )
            chemistry_reference = input.unmasked_token_ids
        chemistry_field = _restore_token_field(chemistry_values, chemistry_reference, token_reference)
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
        element_field = (
            _restore_token_field(element_values, input.element_ids, token_reference)
            if element_values is not None
            else None
        )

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
            return _pack_nested_values(reference, values.unsqueeze(1))
        if token_reference.ndim == 1:
            batch, max_length = 1, int(token_reference.shape[0])
        else:
            batch, max_length = int(token_reference.shape[0]), int(token_reference.shape[1])
        return values.reshape(batch, max_length, *values.shape[1:]).unsqueeze(1)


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

    def compute_all_atom(self, sequence: Tensor, coordinates: Tensor, alphas: Tensor) -> tuple[Tensor, Tensor]:
        r"""Compute torsional frames and all-atom coordinates for each token."""
        batch_size, num_tokens = coordinates.shape[:2]
        is_nucleic = is_nucleic_token(sequence)
        rotations, translations = _rigid_from_three_points(
            coordinates[..., 0, :], coordinates[..., 1, :], coordinates[..., 2, :], is_nucleic
        )
        backbone_frames = torch.eye(4, device=rotations.device, dtype=rotations.dtype).repeat(
            batch_size, num_tokens, 1, 1
        )
        backbone_frames[:, :, :3, :3] = rotations
        backbone_frames[:, :, :3, 3] = translations

        def rotate_frame(prefix: Tensor, index: int) -> Tensor:
            alpha = index + 3 if index >= 9 else index
            return torch.einsum(
                "brij,brjk,brkl->bril",
                prefix,
                self.base_transforms[sequence, index, :],
                make_rotation_x(alphas[:, :, alpha, :]),
            )

        omega_frame = rotate_frame(backbone_frames, 0)
        phi_frame = rotate_frame(backbone_frames, 1)
        psi_frame = rotate_frame(backbone_frames, 2)
        base_coordinates = self.base_coordinates[sequence]
        nc_reference = 0.5 * (base_coordinates[:, :, 2, :3] + base_coordinates[:, :, 0, :3])
        ca_reference = base_coordinates[:, :, 1, :3]
        cb_reference = base_coordinates[:, :, 4, :3]
        cb_axis1 = torch.cross(cb_reference - ca_reference, nc_reference - ca_reference, dim=-1)
        cb_axis1 = cb_axis1 / (torch.linalg.norm(cb_axis1, dim=-1, keepdim=True) + 1e-8)
        nc_vector = base_coordinates[:, :, 2, :3] - base_coordinates[:, :, 0, :3]
        nc_perp = nc_vector - (
            torch.sum(nc_vector * nc_reference, dim=-1, keepdim=True)
            / torch.sum(nc_reference * nc_reference, dim=-1, keepdim=True)
            * nc_reference
        )
        cb_axis2 = torch.cross(cb_reference - ca_reference, nc_perp, dim=-1)
        cb_axis2 = cb_axis2 / (torch.linalg.norm(cb_axis2, dim=-1, keepdim=True) + 1e-8)
        cb_rotation1 = make_axis_rotation(alphas[:, :, 7, :], cb_axis1)
        cb_rotation2 = make_axis_rotation(alphas[:, :, 8, :], cb_axis2)
        beta_frame = torch.einsum("brij,brjk,brkl->bril", backbone_frames, cb_rotation1, cb_rotation2)
        chi1_frame = torch.einsum(
            "brij,brjk,brkl,brlm->brim",
            beta_frame,
            self.base_transforms[sequence, 3, :],
            make_rotation_x(alphas[:, :, 3, :]),
            make_rotation_z(alphas[:, :, 9, :]),
        )
        chi2_frame = rotate_frame(chi1_frame, 4)
        chi3_frame = rotate_frame(chi2_frame, 5)
        chi4_frame = rotate_frame(chi3_frame, 6)
        if not get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).params.use_phospate_frames_for_NA:
            rtf14 = rotate_frame(backbone_frames, 14)
            rtf15 = rotate_frame(backbone_frames, 15)
            rtf16 = rotate_frame(backbone_frames, 16)
            rtf13 = rotate_frame(rtf14, 13)
            rtf12 = rotate_frame(rtf13, 12)
            rtf11 = rotate_frame(rtf12, 11)
            rtf10 = rotate_frame(rtf11, 10)
            rtf9 = rotate_frame(rtf10, 9)
        else:
            rtf9 = rotate_frame(backbone_frames, 9)
            rtf10 = rotate_frame(rtf9, 10)
            rtf11 = rotate_frame(rtf10, 11)
            rtf12 = rotate_frame(rtf11, 12)
            rtf13 = rotate_frame(rtf11, 13)
            rtf14 = rotate_frame(rtf13, 14)
            rtf15 = rotate_frame(rtf14, 15)
            rtf16 = rotate_frame(rtf14, 16)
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
                rtf9,
                rtf10,
                rtf11,
                rtf12,
                rtf13,
                rtf14,
                rtf15,
                rtf16,
            ),
            dim=2,
        )
        atom_coordinates = torch.einsum(
            "brtij,brtj->brti",
            frames.gather(2, self.base_indices[sequence][..., None, None].repeat(1, 1, 1, 4, 4)),
            base_coordinates,
        )
        return frames, atom_coordinates[..., :3]

    def get_tor_mask(self, sequence: Tensor, mask_in: Tensor | None = None) -> Tensor:
        r"""Return the defined-torsion mask for each token."""
        return torsion_mask(self.torsion_indices[sequence], mask_in)

    def get_torsions(
        self, coordinates: Tensor, sequence: Tensor, mask_in: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Compute torsion angles, alternate angles, masks, and planar flags."""
        batch_size, num_tokens = coordinates.shape[:2]
        torsion_mask = self.get_tor_mask(sequence, mask_in)
        idealized = _idealize_reference_frame(sequence, coordinates, canonical_tokens=True)
        torsion_indices = self.torsion_indices[sequence]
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
        reference = self.ref_angles[sequence][..., 0, :]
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
        reference = self.ref_angles[sequence][..., 1, :]
        torsions[:, :, 8, :] = torch.stack(
            (
                torch.sum(angles * reference, dim=-1),
                angles[..., 0] * reference[..., 1] - angles[..., 1] * reference[..., 0],
            ),
            dim=-1,
        )
        gamma_carbon = idealized[:, :, 5, :3]
        angles = angle_features(gamma_carbon - beta_carbon, alpha_carbon - beta_carbon)
        reference = self.ref_angles[sequence][..., 2, :]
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
        alternate_torsions[self.torsion_can_flip[sequence, :].to(torch.bool)] *= -1
        planar_mask = torch.zeros(
            (batch_size, num_tokens, dofs),
            dtype=torch.bool,
            device=coordinates.device,
        )
        planar_mask[:, :, 5] = sequence == TOKEN_INDEX["Y"]
        return torsions, alternate_torsions, torsion_mask, planar_mask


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
                extra_l1 = self._chiral_features(coordinates, chiral_constraints).detach()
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
                extra_l1 = self._chiral_features(coordinates, chiral_constraints).detach()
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
                extra_l1.append(self._chiral_features(coordinates, chiral_constraints).detach())  # type: ignore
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

    def _chiral_features(self, backbone_coordinates: Tensor, chiral_atom_index: Tensor) -> Tensor:
        r"""Compute chirality gradients, including inside inference mode or ``torch.no_grad``."""
        if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
            with torch.inference_mode(False), torch.enable_grad():
                gradients = _chiral_gradient_tokens(
                    backbone_coordinates.detach().clone(),
                    chiral_atom_index.detach().clone(),
                )
                return gradients.detach().clone()
        return _chiral_gradient_tokens(backbone_coordinates.detach(), chiral_atom_index).detach()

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
            out = _pack_nested_values(residue_bin_indices, residue_embedding + atom_embedding)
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
            return _pack_nested_values(msa, values + query_values.unsqueeze(1))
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
            row, col, _, _ = _packed_pair_indices(sequence, position)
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
            return _pack_nested_values(msa, values + query_values.unsqueeze(1))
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
        is_prot: Tensor | None = None,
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
                is_prot,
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
            single_features = _pack_nested_values(single_features, self.single_output_projection(F.relu(hidden)))
        else:
            hidden = self.single_input_projection(single_features)
            if element_one_hot is not None:
                element = element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
                hidden = hidden + self.single_element_projection(element).unsqueeze(1)
            single_features = self.single_output_projection(F.relu(hidden))
        if self.copy_main_repeat_template:
            single_features = _copy_main_repeat_protein_1d(
                single_features,
                is_prot,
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
            row, col, _, _ = _packed_pair_indices(template_single_features, template_pair_features)
            single_values = template_single_features.values()
            pair_values = template_pair_features.values()
            left = single_values[row]
            right = single_values[col]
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
            return _pack_nested_values(template_pair_features, values)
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
                row, col, _, _ = _packed_pair_indices(template_coordinates, pair_reference)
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
            return _pack_nested_values(pair_reference, features)
        B, T, L = template_coordinates.shape[:3]
        template_coordinates = template_coordinates.reshape(B * T, L, 3).contiguous()
        template_mask = template_mask.reshape(B * T, L, L)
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
            state = _pack_nested_values(template_single_features, state)
            for block in self.blocks:
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    templates = self._gradient_checkpointing_func(
                        block.__call__, templates, radial_features, state, pair_crop
                    )
                else:
                    templates = block(templates, radial_features, state, pair_crop)
            return templates.packed_like(self.output_norm(templates.values()))  # type: ignore
        B, T, L = templates.shape[:3]
        templates = templates.reshape(B * T, L, L, -1)
        single_features = template_single_features.reshape(B * T, L, -1)
        state = self.single_projection(single_features)
        if element_one_hot is not None:
            element = element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
            element = element.unsqueeze(1).expand(B, T, L, -1).reshape(B * T, L, -1)
            state = state + self.element_projection(element)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                templates = self._gradient_checkpointing_func(
                    block.__call__, templates, radial_features, state, pair_crop
                )
            else:
                templates = block(templates, radial_features, state, pair_crop)
        return self.output_norm(templates).reshape(B, T, L, L, -1)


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


_recycling_modules: dict[str, type[nn.Module]] = {
    "msa_pair": RfDiffusionAAMsaPairRecycling,
    "all": RfDiffusionAAAllTrackRecycling,
}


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
            radial_features = _pack_nested_values(radial_features, gate.values() * radial_features.values())
        else:
            radial_features = gate * radial_features
        token_reference: Tensor | None = state if isinstance(pair, NestedTensor) else None
        if isinstance(pair, NestedTensor):
            assert isinstance(radial_features, NestedTensor)
            if isinstance(state, NestedTensor):
                token_offsets = state.packed_offsets(device=state.device, dtype=torch.long)
                token_lengths = token_offsets[1:] - token_offsets[:-1]
                batch = int(token_lengths.shape[0])
            elif state.ndim == 1:
                batch = 1
                token_lengths = torch.full((1,), int(state.shape[0]), dtype=torch.long, device=state.device)
            else:
                batch = int(state.shape[0])
                token_lengths = torch.full((batch,), int(state.shape[1]), dtype=torch.long, device=state.device)
            pair_offsets = torch.cat(
                (
                    torch.zeros(1, dtype=torch.long, device=state.device),
                    torch.cumsum(token_lengths * token_lengths, dim=0),
                )
            )
            crop = 2 * (crop // 2)
            if crop > 0 and bool((token_lengths >= crop).any()):
                pair_values = pair.values()
                radial_values = radial_features.values()
                has_template_axis = pair_values.ndim == 3
                if not has_template_axis:
                    pair_values = pair_values.unsqueeze(1)
                    radial_values = radial_values.unsqueeze(1)
                template_count, channel = int(pair_values.shape[1]), int(pair_values.shape[2])
                radial_channel = int(radial_values.shape[2])
                out_values = pair_values.new_empty(pair_values.shape)
                pair_counts = token_lengths.square()
                for index in range(batch):
                    length = int(token_lengths[index].item())
                    start = int(pair_offsets[index].item())
                    end = start + int(pair_counts[index].item())
                    pair_item = pair_values[start:end].permute(1, 0, 2).reshape(template_count, length, length, channel)
                    radial_item = (
                        radial_values[start:end]
                        .permute(1, 0, 2)
                        .reshape(template_count, length, length, radial_channel)
                    )
                    updated = self._dense_update(pair_item, radial_item, crop if length >= crop else -1)
                    out_values[start:end] = updated.reshape(template_count, end - start, channel).permute(1, 0, 2)
                if not has_template_axis:
                    out_values = out_values.squeeze(1)
                pair = _pack_nested_values(pair, out_values)
            else:
                pair = pair + self.row_dropout(self.triangle_multiplication_outgoing(pair))
                pair = pair + self.row_dropout(self.triangle_multiplication_incoming(pair))
                pair = pair + self.row_dropout(self.row_attention(pair, radial_features))
                pair = pair + self.column_dropout(self.column_attention(pair, radial_features))
                pair = pair + self.transition(pair)
        else:
            pair = self._dense_update(pair, radial_features, crop)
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

    def _dense_update(self, pair: Tensor, radial_features: Tensor, crop: int) -> Tensor:
        r"""Apply pair updates to a dense tensor, optionally with striped sub-block cropping."""
        crop = 2 * (crop // 2)
        if crop > 0 and crop <= pair.shape[1]:
            pair = self._subblock(
                lambda x, y: self.row_dropout(self.triangle_multiplication_outgoing(x)),
                pair,
                radial_features,
                crop,
            )
            pair = self._subblock(
                lambda x, y: self.row_dropout(self.triangle_multiplication_incoming(x)),
                pair,
                radial_features,
                crop,
            )
            pair = self._subblock(
                lambda x, y: self.row_dropout(self.row_attention(x, y)),
                pair,
                radial_features,
                crop,
            )
            pair = self._subblock(
                lambda x, y: self.column_dropout(self.column_attention(x, y)),
                pair,
                radial_features,
                crop,
            )
            L = pair.shape[1]
            stride = max(16384 // L, 1)
            for index in range((L - 1) // stride + 1):
                start, end = index * stride, min((index + 1) * stride, L)
                pair[:, start:end] = pair[:, start:end] + self.transition(pair[:, start:end])
            return pair
        pair = pair + self.row_dropout(self.triangle_multiplication_outgoing(pair))
        pair = pair + self.row_dropout(self.triangle_multiplication_incoming(pair))
        pair = pair + self.row_dropout(self.row_attention(pair, radial_features))
        pair = pair + self.column_dropout(self.column_attention(pair, radial_features))
        pair = pair + self.transition(pair)
        return pair

    @staticmethod
    def _subblock(operation, pair: Tensor, radial_features: Tensor, crop: int) -> Tensor:
        r"""Apply a pair operation on overlapping striped diagonal sub-blocks."""
        N, L = pair.shape[:2]
        num_boxes = (L - 1) // (crop // 2) + 1
        indices = torch.triu_indices(num_boxes, num_boxes, 1, device=pair.device)
        num_crops = indices.shape[1]
        pair_new = torch.zeros((N, L * L, pair.shape[-1]), device=pair.device, dtype=pair.dtype)
        counts = torch.zeros((N, L * L), device=pair.device, dtype=torch.int)
        for index in range(num_crops):
            offset_c = torch.clamp((1 + indices[1, index : (index + 1)]) * (crop // 2) - L, min=0)
            offset_n = torch.zeros_like(offset_c)
            mask = (offset_c > 0) * ((indices[0, index] + 1) == indices[1, index])
            offset_n[mask] = offset_c[mask]
            pair_index = torch.zeros((1, crop), dtype=torch.long, device=pair.device)
            pair_index[:, : (crop // 2)] = (
                torch.arange(crop // 2, dtype=torch.long, device=pair.device)
                + indices[0, index : (index + 1), None] * (crop // 2)
                - offset_n[:, None]
            )
            pair_index[:, (crop // 2) :] = (
                torch.arange(crop // 2, dtype=torch.long, device=pair.device)
                + indices[1, index : (index + 1), None] * (crop // 2)
                - offset_c[:, None]
            )
            first, second = pair_index[:, :, None], pair_index[:, None, :]
            pair_crop = pair[:, first, second, :].reshape(-1, crop, crop, pair.shape[-1])
            radial_crop = radial_features[:, first, second, :].reshape(-1, crop, crop, radial_features.shape[-1])
            pair_crop = operation(pair_crop, radial_crop).to(pair.dtype)
            flat_index = (first * L + second).flatten()
            pair_new.index_add_(1, flat_index, pair_crop.reshape(N, flat_index.shape[0], pair.shape[-1]))
            counts.index_add_(1, flat_index, torch.ones((N, flat_index.shape[0]), device=pair.device, dtype=torch.int))
        return pair + (pair_new / counts[..., None]).reshape(N, L, L, -1)


class RfDiffusionAAOuterProductUpdate(nn.Module):
    r"""Update pair features from outer products of MSA representations."""

    def __init__(self, msa_size: int = 256, pair_size: int = 128, hidden_size: int = 16) -> None:
        super().__init__()
        self.input_norm = LayerNorm(msa_size)
        self.left_projection = nn.Linear(msa_size, hidden_size)
        self.right_projection = nn.Linear(msa_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size * hidden_size, pair_size)

    def forward(self, msa: Tensor, pair: Tensor) -> Tensor:
        if isinstance(msa, NestedTensor):
            assert isinstance(pair, NestedTensor)
            msa = self.input_norm(msa)
            left = self.left_projection(msa).values()
            right = self.right_projection(msa).values() / float(msa.shape[1])
            row, col, _, _ = _packed_pair_indices(msa, pair)  # type: ignore
            out = torch.einsum("pni,pnj->pij", left[row], right[col]).reshape(row.shape[0], -1)
            out = pair.packed_like(self.output_projection(out))
            return pair + out
        B, N, L = msa.shape[:3]
        msa = self.input_norm(msa)
        left = self.left_projection(msa)
        right = self.right_projection(msa) / float(N)
        out = torch.einsum("bsli,bsmj->blmij", left, right).reshape(B, L, L, -1)
        return pair + self.output_projection(out)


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

    @torch.amp.autocast("cuda", enabled=False)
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
        sequence = msa[:, 0]
        nested = isinstance(sequence, NestedTensor)
        if nested:
            total_tokens = int(sequence.values().shape[0])
        else:
            B, _, L = msa.shape[:3]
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

        graph, edge_feats = (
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
            shift = self.se3_transformer(graph, node_values, l1_values, edge_feats)
            state = state.packed_with_static_tail(shift["0"].squeeze(-1))  # type: ignore
            offset_values = shift["1"].reshape(total_tokens, 2, 3)
            motif_values = (
                motif_mask.values().bool() if isinstance(motif_mask, NestedTensor) else motif_mask.bool().reshape(-1)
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
            eye = torch.eye(3, device=rotations_values.device, dtype=rotations_values.dtype).expand(total_tokens, 3, 3)
            rotations_values = torch.where(rotation_mask_values[:, None, None], eye, rotations_values)
            coordinate_values = backbone_coordinates.values()
            vectors = coordinate_values - coordinate_values[:, 1:2, :]
            rotated_values = torch.einsum("tij,taj->tai", rotations_values, vectors)
            new_coordinate_values = rotated_values + coordinate_values[:, 1:2, :] + translation[:, None, :]
            backbone_coordinates = backbone_coordinates.packed_with_static_tail(new_coordinate_values)  # type: ignore
            quaternions = sequence.packed_with_static_tail(quaternion)  # type: ignore
        else:
            l1_features = l1_features.reshape(B * L, -1, 3)
            if extra_l1 is not None:
                l1_features = torch.cat((l1_features, extra_l1.reshape(B * L, -1, 3)), dim=1)
            if extra_l0 is not None:
                node = torch.cat((node, extra_l0), dim=2)
            shift = self.se3_transformer(graph, node.reshape(B * L, -1, 1), l1_features, edge_feats)
            state = shift["0"].reshape(B, L, -1)
            offset = shift["1"].reshape(B, L, 2, 3)
            offset = offset.masked_fill(motif_mask.bool()[..., None, None], 0)
            translation = offset[:, :, 0, :] / 10
            rotation_parameters = offset[:, :, 1, :] / 100.0
            norm = torch.sqrt(1 + torch.sum(rotation_parameters * rotation_parameters, dim=-1, keepdim=True))
            quaternions = torch.cat((torch.ones_like(rotation_parameters[..., :1]), rotation_parameters), dim=-1) / norm
            relative_coordinates = backbone_coordinates - backbone_coordinates[:, :, 1:2, :]
            rotations = _quaternion_matrices(quaternions)
            eye = torch.eye(3, device=rotations.device, dtype=rotations.dtype).expand(B, L, 3, 3)
            rotations = torch.where(rotation_mask.reshape(B, L, 1, 1), eye, rotations)
            rotated = torch.einsum("blij,blaj->blai", rotations, relative_coordinates)
            backbone_coordinates = rotated + backbone_coordinates[:, :, 1:2, :] + translation[:, :, None, :]

        torsions = _sidechain_torsion_forward(self.torsion_head, sequence, state)
        return backbone_coordinates, state, torsions, quaternions


class RfDiffusionAATorsionBlock(nn.Module):
    r"""One residual feed-forward unit in the side-chain torsion head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.feed_forward(F.relu(hidden))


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

    def forward(self, seq: Tensor, state: Tensor) -> Tensor:
        return _sidechain_torsion_forward(self, seq, state)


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
        generator=None,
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
        generator=None,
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
        generator=None,
    ) -> None:
        if mode != "distance_based":
            raise ValueError(f"Unsupported residue decode mode: {mode!r}")
        self.mode = mode
        self.length = int(L)
        self.amino_acid_decode_steps = int(amino_acid_decode_steps)
        self.visible_reference = visible
        nested = isinstance(visible, NestedTensor)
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

    def get_decode_positions(self, step_index: int, predicted_coordinates: Tensor, generator=None) -> Any:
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
        generator=None,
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
        generator=None,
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
        timestep_index = t - 1
        eps = 1e-6
        device = noisy_coordinates.device
        beta = self.schedule.to(device=device, dtype=noisy_coordinates.dtype)
        alpha_bar = self.alpha_bar_schedule.to(device=device, dtype=noisy_coordinates.dtype)
        sigma = ((1 - alpha_bar[timestep_index - 1]) / (1 - alpha_bar[timestep_index])) * beta[timestep_index]
        scaled_noisy_coordinates = noisy_coordinates * self.coordinate_scale
        scaled_predicted_coordinates = predicted_coordinates * self.coordinate_scale
        noisy_ca = scaled_noisy_coordinates[:, 1, :]
        predicted_ca = scaled_predicted_coordinates[:, 1, :]
        a = (
            (torch.sqrt(alpha_bar[timestep_index - 1] + eps) * beta[timestep_index]) / (1 - alpha_bar[timestep_index])
        ) * predicted_ca
        b = (
            (torch.sqrt(1 - beta[timestep_index] + eps) * (1 - alpha_bar[timestep_index - 1]))
            / (1 - alpha_bar[timestep_index])
        ) * noisy_ca
        mu = a + b
        std = torch.sqrt(sigma * self.translation_noise_scale)
        if self.generator is not None and self.generator.device != mu.device:
            noise = torch.randn(
                mu.shape,
                dtype=mu.dtype,
                device=self.generator.device,
                generator=self.generator,
            )
            sampled_crds = mu + std.expand_as(mu) * noise.to(device=mu.device)
        else:
            sampled_crds = torch.normal(mu, std.expand_as(mu), generator=self.generator)
        delta = sampled_crds - noisy_ca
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
        n_0, ca_0, c_0 = predicted_coordinates[:, 0], predicted_coordinates[:, 1], predicted_coordinates[:, 2]
        n_t, ca_t, c_t = noisy_coordinates[:, 0], noisy_coordinates[:, 1], noisy_coordinates[:, 2]
        rotation_0, _ = _rigid_from_three_points(n_0.unsqueeze(0), ca_0.unsqueeze(0), c_0.unsqueeze(0))
        rotation_t, ca_t = _rigid_from_three_points(n_t.unsqueeze(0), ca_t.unsqueeze(0), c_t.unsqueeze(0))
        rotation_0 = rotation_0.squeeze(0)
        rotation_t = rotation_t.squeeze(0)
        ca_t = ca_t.squeeze(0)
        mask = diffusion_mask.bool()
        if self.so3_type == "igso3":
            interpolated_rotation = self._next_igso3_rotations(rotation_t, rotation_0, t, mask)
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

    def _next_igso3_rotations(
        self,
        rotation_t: Tensor,
        rotation_0: Tensor,
        t: int,
        mask: Tensor,
    ) -> Tensor:
        r"""Vectorised IGSO(3) reverse transition rotations across packed tokens."""
        so3 = self.diffuser.so3_diffuser
        assert isinstance(so3, Igso3)
        r_0t = torch.einsum("...ij,...kj->...ik", rotation_t, rotation_0)
        rotvec = matrix_to_axis_angle(r_0t)
        omega = torch.linalg.vector_norm(rotvec, dim=-1)
        score_norm = so3.score_norm(int(t), omega).to(device=rotation_t.device, dtype=rotation_t.dtype)
        safe_omega = omega.clamp_min(1e-12)
        score_approx = torch.where(
            (omega > 1e-12)[..., None],
            rotvec * (score_norm / safe_omega)[..., None],
            torch.zeros_like(rotvec),
        )
        continuous_t = float(t) / so3.num_timesteps
        rotation_diffusion_coefficient = so3.diffusion_coefficient(continuous_t).to(
            device=rotation_t.device, dtype=rotation_t.dtype
        )
        random_device = rotation_t.device if self.generator is None else self.generator.device
        z = torch.randn(
            rotvec.shape,
            generator=self.generator,
            dtype=rotation_t.dtype,
            device=random_device,
        ).to(device=rotation_t.device)
        z = z * float(self.rotation_noise_scale)
        perturb_rotvec = (
            rotation_diffusion_coefficient**2
        ) * so3.step_size * score_approx + rotation_diffusion_coefficient * math.sqrt(so3.step_size) * z
        if mask is not None:
            perturb_rotvec = perturb_rotvec * (1 - mask.to(dtype=rotation_t.dtype)).unsqueeze(-1)
        perturb = axis_angle_to_matrix(perturb_rotvec)
        r_t_next = torch.einsum("...ij,...jk->...ik", perturb, rotation_t)
        return r_t_next @ rotation_t.transpose(-1, -2)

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


def _pack_nested_values(reference: NestedTensor, values: Tensor) -> NestedTensor:
    r"""Wrap packed values with an existing nested field, preserving ragged topology."""
    if values.shape[1:] == reference.values().shape[1:]:
        return reference.packed_like(values)
    try:
        return reference.packed_with_static_tail(values)
    except ValueError:
        sizes = reference.element_sizes().clone()
        static_dims = [dim for dim in range(sizes.shape[1]) if dim not in reference.ragged_dims]
        tail = values.shape[1:]
        if len(static_dims) != len(tail):
            raise
        for dim, size in zip(static_dims, tail, strict=True):
            sizes[:, dim] = size
        return type(reference).from_packed(
            values,
            reference.packed_offsets(),
            sizes,
            permutation=reference.packed_dim_order,
            ragged_dims=reference.ragged_dims,
            element_shapes=tuple(tuple(int(x) for x in row) for row in sizes),
            validate=False,
        )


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


def _rigid_from_three_points(
    nitrogen: Tensor,
    alpha_carbon: Tensor,
    carbon: Tensor,
    is_nucleic: Tensor | None = None,
    eps: float = 1e-4,
) -> tuple[Tensor, Tensor]:
    r"""Compute residue rigid frames from backbone N/CA/C atoms."""
    target_cosine = nitrogen.new_full(nitrogen.shape[:-1], -0.3616)
    if is_nucleic is not None:
        target_cosine[is_nucleic] = chemistry_profile.COSTGT_NA
    return backbone_frame(nitrogen, alpha_carbon, carbon, target_cosine, eps)


def _idealize_reference_frame(sequence: Tensor, coordinates: Tensor, *, canonical_tokens: bool = False) -> Tensor:
    r"""Place backbone reference atoms on idealized residue frames."""
    if canonical_tokens:
        nucleic_mask = is_nucleic_token(sequence)
    else:
        nucleic_mask = (sequence >= chemistry_profile.NPROTAAS) & (sequence <= chemistry_profile.NPROTAAS + 10)
    rotation, translation = _rigid_from_three_points(
        coordinates[..., 0, :], coordinates[..., 1, :], coordinates[..., 2, :], nucleic_mask
    )
    return reference_frame_coordinates(
        coordinates,
        rotation,
        translation,
        nucleic_mask,
        nitrogen=chemistry_profile.N_IDEAL,
        carbon=chemistry_profile.C_IDEAL,
        oxygen1=chemistry_profile.OP1_IDEAL,
        oxygen2=chemistry_profile.OP2_IDEAL,
    )


def _sequence_separation(
    residue_indices: Tensor,
    bond_features: Tensor,
    bond_distances: Tensor,
    small_molecule_mask: Tensor,
) -> Tensor:
    r"""Sequence-separation and bond indicator for dense or nested protein/small-molecule inputs."""
    residue_distances, atom_distances = _relative_position_distances(
        residue_indices,
        bond_features,
        bond_distances,
        small_molecule_mask,
        min_residue_position=-32,
        max_residue_position=32,
        max_atom_position=8,
    )
    token_reference = residue_indices
    device = token_reference.device
    if isinstance(token_reference, NestedTensor):
        token_offsets = token_reference.packed_offsets(device=device, dtype=torch.long)
        token_lengths = token_offsets[1:] - token_offsets[:-1]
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
    else:
        unbatched = False
        batch = int(token_reference.shape[0])
        max_length = int(token_reference.shape[1])
        total = batch * max_length
        token_offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * max_length
        token_lengths = torch.full((batch,), max_length, dtype=torch.long, device=device)
    pair_reference = (
        bond_features
        if isinstance(bond_features, NestedTensor)
        else (bond_distances if isinstance(bond_distances, NestedTensor) else None)
    )
    if isinstance(token_reference, NestedTensor) and pair_reference is not None:
        row, col, _, _ = _packed_pair_indices(token_reference, pair_reference)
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
    small_molecule_values = _flatten_token_field(small_molecule_mask, token_reference).bool()
    small_molecule_mask_values = small_molecule_values[row] & small_molecule_values[col]
    protein_mask = (~small_molecule_values[row]) & (~small_molecule_values[col])
    interaction_mask = small_molecule_values[row] ^ small_molecule_values[col]
    if isinstance(residue_distances, NestedTensor):
        residue_values = residue_distances.values().reshape(-1)
        atom_values = atom_distances.values().reshape(-1)
    else:
        residue_values = residue_distances.reshape(-1)
        atom_values = atom_distances.reshape(-1)
    if isinstance(bond_features, NestedTensor):
        bond_values = bond_features.values().reshape(-1)
    else:
        bond_values = bond_features.reshape(-1)
    residue_values = torch.where(
        (residue_values > 1) | (residue_values < -1), torch.zeros_like(residue_values), residue_values
    )
    atom_values = torch.where(atom_values > 1, torch.zeros_like(atom_values), atom_values)
    sequence_separation = (
        small_molecule_mask_values.to(dtype=residue_values.dtype) * atom_values
        + protein_mask.to(dtype=residue_values.dtype) * residue_values
        + interaction_mask.to(dtype=residue_values.dtype) * (bond_values == 6).to(dtype=residue_values.dtype)
    )
    if isinstance(residue_distances, NestedTensor):
        return residue_distances.unsqueeze(-1).packed_like(sequence_separation.unsqueeze(-1))
    if unbatched:
        return sequence_separation.reshape(total, total, 1)
    return sequence_separation.reshape(batch, max_length, max_length, 1)


def _pair_index_between(
    token_a: Tensor,
    token_b: Tensor,
    token_batch: Tensor,
    token_offsets: Tensor,
    token_lengths: Tensor,
    pair_offsets: Tensor,
) -> Tensor:
    r"""Return flat pair-entry indices for same-example token pairs."""
    batch = token_batch[token_a]
    a_local = token_a - token_offsets[batch]
    b_local = token_b - token_offsets[batch]
    return pair_offsets[batch] + a_local * token_lengths[batch] + b_local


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
    ideal_coordinates = _idealize_reference_frame(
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


def _chiral_gradient_tokens(coordinates: Tensor, chiral_constraints: Tensor) -> Tensor:
    r"""
    Differentiate the item-local chirality penalty for dense or nested token batches.

    Each example averages its squared chiral dihedral error over that example's constraints before
    gradients are taken, making gradients batch-composition independent for both dense and ragged inputs.
    """
    nested = isinstance(coordinates, NestedTensor)
    if nested:
        raw_coordinates = coordinates.values().detach().clone().requires_grad_(True)
        batch = int(coordinates.packed_offsets().shape[0]) - 1  # type: ignore
        token_offsets = coordinates.packed_offsets(device=coordinates.device, dtype=torch.long)  # type: ignore
        if isinstance(chiral_constraints, NestedTensor):
            rows = chiral_constraints.values().detach()
            row_batch = chiral_constraints.packed_batch_indices(device=coordinates.device)
        else:
            rows = chiral_constraints.detach()
            row_batch = torch.arange(batch, device=coordinates.device).repeat_interleave(rows.shape[1])
            rows = rows.reshape(-1, rows.shape[-1])
        if rows.shape[0] == 0:
            return torch.zeros_like(coordinates)
        coordinate_values = raw_coordinates
    else:
        if chiral_constraints.shape[1] == 0:
            return torch.zeros_like(coordinates)
        batch, length = coordinates.shape[:2]
        coordinate_values = coordinates.detach().clone().requires_grad_(True)
        rows = chiral_constraints.detach()
        row_batch = torch.arange(batch, device=coordinates.device)[:, None].expand(batch, rows.shape[1]).reshape(-1)
        rows = rows.reshape(-1, rows.shape[-1])
        row_batch = row_batch.reshape(-1)
    row_count = rows.shape[0]
    local_tokens = rows[:, :4].to(dtype=torch.long)
    if nested:
        global_tokens = token_offsets[row_batch].unsqueeze(-1) + local_tokens
        ca = coordinate_values[:, 1, :]
    else:
        global_tokens = row_batch.to(dtype=torch.long).unsqueeze(-1) * length + local_tokens
        ca = coordinate_values.reshape(batch * length, 3, 3)[:, 1, :]
    points = ca[global_tokens]
    angles = dihedral_angle(points[:, 0], points[:, 1], points[:, 2], points[:, 3])
    squared = torch.square(angles - rows[:, 4].to(dtype=angles.dtype))
    counts = torch.zeros(batch, dtype=torch.long, device=coordinates.device).index_add_(
        0,
        row_batch.to(dtype=torch.long),
        torch.ones(row_count, dtype=torch.long, device=coordinates.device),
    )
    sums = torch.zeros(batch, dtype=squared.dtype, device=coordinates.device).index_add_(
        0, row_batch.to(dtype=torch.long), squared
    )
    losses = torch.where(counts > 0, sums / counts.clamp_min(1).to(dtype=sums.dtype), torch.zeros_like(sums))
    gradient = torch.autograd.grad(losses.sum(), coordinate_values)[0]
    if nested:
        return coordinates.packed_like(gradient)  # type: ignore
    return gradient


def _pair_gate(module: nn.Module, state: Tensor, pair: Tensor) -> Tensor:
    r"""Compute state outer-product gates in dense or packed pair layout."""
    state_norm = module.state_norm(state)  # type: ignore
    left = module.left_projection(state_norm)  # type: ignore
    right = module.right_projection(state_norm)  # type: ignore
    if isinstance(pair, NestedTensor):
        device = state.device
        if isinstance(state, NestedTensor):
            row, col, _, _ = _packed_pair_indices(state, pair)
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
        return _pack_nested_values(pair, torch.sigmoid(module.gate_projection(gate_values)))  # type: ignore
    B, L = pair.shape[:2]
    gate = torch.einsum("bli,bmj->blmij", left, right).reshape(B, L, L, -1)
    return torch.sigmoid(module.gate_projection(gate))  # type: ignore


def _flatten_token_field(value: Tensor, reference: Tensor) -> Tensor:
    r"""Return packed token-major values matching a dense, unbatched, or nested reference."""
    if isinstance(value, NestedTensor):
        return value.values()
    if isinstance(reference, NestedTensor):
        total = int(reference.packed_offsets()[-1].item())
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
        return _pack_nested_values(reference, values)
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
        return _pack_nested_values(unmasked_token_ids, rows)  # type: ignore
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
        row, col, _, _ = _packed_pair_indices(token_reference, pair)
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
    if not bool(mask.any()):
        return frames.clone()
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
        return template_pair_features(coordinates.to(dtype=torch.float32), pair_mask).to(dtype=dtype)
    return template_pair_features(coordinates, pair_mask)


def _template_pair_features_tokens(
    frame_values: Tensor,
    token_reference: Tensor,
    pair_reference: Tensor | None,
    small_molecule_mask: Tensor,
    atom_frames: Tensor,
) -> Tensor:
    r"""Compute packed template-pair features within each batch example."""
    nested = isinstance(token_reference, NestedTensor)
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
        row, col, _, _ = _packed_pair_indices(token_reference, pair_reference)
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


def _packed_pair_indices(
    token_reference: NestedTensor, pair_reference: NestedTensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Return packed pair entry global row/column and local row/column indices."""
    device = token_reference.device
    token_offsets = token_reference.packed_offsets(device=device, dtype=torch.long)
    lengths = token_offsets[1:] - token_offsets[:-1]
    pair_offsets = pair_reference.packed_offsets(device=device, dtype=torch.long)
    pair_batch = pair_reference.packed_batch_indices(device=device)
    total_pairs = pair_reference.values().shape[0]
    local = torch.arange(total_pairs, device=device) - pair_offsets[pair_batch]
    length_per_pair = lengths[pair_batch]
    row_local = local // length_per_pair
    col_local = local % length_per_pair
    row = token_offsets[pair_batch] + row_local
    col = token_offsets[pair_batch] + col_local
    return row, col, row_local, col_local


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
        hidden = hidden + block.feed_forward(F.relu(hidden))  # type: ignore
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
    batch = int(pair_batch.max().item()) + 1 if pair_batch.numel() else 0
    logits = pae.values()
    counts = torch.zeros(batch, dtype=torch.long, device=pae.device).index_add_(
        0, pair_batch, not_same.to(dtype=torch.long)
    )
    selected = pair_batch[not_same]
    sums = torch.zeros((batch, logits.shape[-1]), dtype=logits.dtype, device=pae.device).index_add_(
        0, selected, logits[not_same]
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


def _relative_position_distances(
    residue_indices: Tensor,
    bond_features: Tensor,
    bond_distances: Tensor,
    small_molecule_mask: Tensor,
    *,
    min_residue_position: int,
    max_residue_position: int,
    max_atom_position: int,
) -> tuple[Tensor, Tensor]:
    r"""Compute residue-index and small-molecule bond-distance pair matrices for dense or nested inputs."""
    token_reference = residue_indices
    nested = isinstance(token_reference, NestedTensor)
    device = token_reference.device
    distance_dtype = bond_distances.dtype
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
    pair_reference = (
        bond_features
        if isinstance(bond_features, NestedTensor)
        else (bond_distances if isinstance(bond_distances, NestedTensor) else None)
    )
    if isinstance(token_reference, NestedTensor) and isinstance(pair_reference, NestedTensor):
        row, col, _, _ = _packed_pair_indices(token_reference, pair_reference)
        pair_offsets = pair_reference.packed_offsets(device=device, dtype=torch.long)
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
    residue = _flatten_token_field(residue_indices, token_reference).to(dtype=torch.long)
    small_molecule_values = _flatten_token_field(small_molecule_mask, token_reference).bool()
    if isinstance(bond_features, NestedTensor):
        bond_values = bond_features.values().reshape(-1).to(dtype=torch.long)
        distance_values = bond_distances.values().reshape(-1)
    else:
        bond_values = bond_features.reshape(-1).to(dtype=torch.long)
        distance_values = bond_distances.reshape(-1)
    residue_distances_protein = torch.clamp(residue[col] - residue[row], min_residue_position, max_residue_position).to(
        dtype=distance_dtype
    )
    residue_distances_small_molecule = torch.full_like(residue_distances_protein, max_residue_position + 1)
    atom_distances_small_molecule = (
        torch.nan_to_num(distance_values, posinf=max_atom_position).long().to(dtype=distance_dtype)
    )
    atom_distances_protein = torch.full_like(atom_distances_small_molecule, max_atom_position + 1)
    row_small_molecule_mask = small_molecule_values[row]
    column_small_molecule_mask = small_molecule_values[col]
    protein_pair_mask = (~row_small_molecule_mask) & (~column_small_molecule_mask)
    small_molecule_pair_mask = row_small_molecule_mask & column_small_molecule_mask
    interaction_pair_mask = row_small_molecule_mask ^ column_small_molecule_mask
    residue_distances_interaction = torch.full_like(residue_distances_protein, max_residue_position)
    atom_distances_interaction = torch.full_like(atom_distances_small_molecule, max_atom_position)

    bond_entries = (bond_values == 6) & row_small_molecule_mask
    if bool(bond_entries.any()):
        small_molecule_tokens = torch.nonzero(small_molecule_values, as_tuple=False).squeeze(-1)
        small_molecule_batch = token_batch[small_molecule_tokens]
        small_molecule_local_indices = small_molecule_tokens - token_offsets[small_molecule_batch]
        partner_small_molecule_tokens = row[bond_entries]
        partner_protein_tokens = col[bond_entries]
        bond_batch = token_batch[partner_small_molecule_tokens]
        partner_small_molecule_local_indices = partner_small_molecule_tokens - token_offsets[bond_batch]
        pair_index = (
            pair_offsets[small_molecule_batch][:, None]
            + small_molecule_local_indices[:, None] * token_lengths[small_molecule_batch][:, None]
            + partner_small_molecule_local_indices[None, :]
        )
        same_small_molecule_bond = small_molecule_batch[:, None] == bond_batch[None, :]
        safe_pair_index = torch.where(same_small_molecule_bond, pair_index, torch.zeros_like(pair_index))
        distances = torch.where(
            same_small_molecule_bond,
            atom_distances_small_molecule[safe_pair_index],
            torch.full(pair_index.shape, float("inf"), dtype=distance_dtype, device=device),
        )
        best_bond = torch.argmin(distances, dim=1)
        closest_protein_for_small_molecule = partner_protein_tokens[best_bond]
        bond_counts = torch.zeros(batch, dtype=torch.long, device=device).index_add_(
            0, bond_batch, torch.ones_like(bond_batch)
        )
        has_bond_batch = bond_counts > 0
        closest_protein_by_token = torch.zeros(total, dtype=torch.long, device=device)
        closest_protein_by_token[small_molecule_tokens] = closest_protein_for_small_molecule

        protein_tokens = torch.nonzero(~small_molecule_values, as_tuple=False).squeeze(-1)
        protein_batch = token_batch[protein_tokens]
        bond_protein_residue = residue[partner_protein_tokens]
        residue_difference = torch.clamp(
            bond_protein_residue[None, :] - residue[protein_tokens][:, None],
            min_residue_position,
            max_residue_position,
        )
        same_protein_bond = protein_batch[:, None] == bond_batch[None, :]
        abs_difference = torch.where(
            same_protein_bond,
            residue_difference.abs().to(dtype=distance_dtype),
            torch.full(residue_difference.shape, float("inf"), dtype=distance_dtype, device=device),
        )
        best_protein_bond = torch.argmin(abs_difference, dim=1)
        closest_atom_protein = partner_small_molecule_tokens[best_protein_bond]
        closest_atom_by_token = torch.zeros(total, dtype=torch.long, device=device)
        closest_atom_by_token[protein_tokens] = closest_atom_protein
        protein_valid_by_token = torch.zeros(total, dtype=torch.bool, device=device)
        protein_valid_by_token[protein_tokens] = has_bond_batch[protein_batch]
        small_molecule_valid_by_token = torch.zeros(total, dtype=torch.bool, device=device)
        small_molecule_valid_by_token[small_molecule_tokens] = has_bond_batch[small_molecule_batch]

        row_interaction_mask = interaction_pair_mask & row_small_molecule_mask
        if bool(row_interaction_mask.any()):
            token_indices = torch.nonzero(row_interaction_mask, as_tuple=False).squeeze(-1)
            small_molecule_token = row[token_indices]
            protein_token = col[token_indices]
            valid = small_molecule_valid_by_token[small_molecule_token]
            closest_protein = closest_protein_by_token[small_molecule_token]
            residue_distances_interaction[token_indices] = torch.where(
                valid,
                torch.clamp(
                    residue[protein_token] - residue[closest_protein], min_residue_position, max_residue_position
                ).to(dtype=distance_dtype),
                residue_distances_interaction[token_indices],
            )
            atom_valid = protein_valid_by_token[protein_token]
            closest_atom = closest_atom_by_token[protein_token]
            safe_small_molecule = torch.where(atom_valid, small_molecule_token, torch.zeros_like(small_molecule_token))
            safe_atom = torch.where(atom_valid, closest_atom, torch.zeros_like(closest_atom))
            pair = _pair_index_between(
                safe_small_molecule, safe_atom, token_batch, token_offsets, token_lengths, pair_offsets
            )
            atom_values = torch.where(
                atom_valid,
                atom_distances_small_molecule[pair] + 1,
                atom_distances_interaction[token_indices],
            )
            atom_distances_interaction[token_indices] = atom_values
        column_interaction_mask = interaction_pair_mask & column_small_molecule_mask
        if bool(column_interaction_mask.any()):
            token_indices = torch.nonzero(column_interaction_mask, as_tuple=False).squeeze(-1)
            protein_token = row[token_indices]
            small_molecule_token = col[token_indices]
            valid = small_molecule_valid_by_token[small_molecule_token]
            closest_protein = closest_protein_by_token[small_molecule_token]
            residue_distances_interaction[token_indices] = torch.where(
                valid,
                torch.clamp(
                    residue[closest_protein] - residue[protein_token], min_residue_position, max_residue_position
                ).to(dtype=distance_dtype),
                residue_distances_interaction[token_indices],
            )
            atom_valid = protein_valid_by_token[protein_token]
            closest_atom = closest_atom_by_token[protein_token]
            safe_atom = torch.where(atom_valid, closest_atom, torch.zeros_like(closest_atom))
            safe_small_molecule = torch.where(atom_valid, small_molecule_token, torch.zeros_like(small_molecule_token))
            pair = _pair_index_between(
                safe_atom, safe_small_molecule, token_batch, token_offsets, token_lengths, pair_offsets
            )
            atom_values = torch.where(
                atom_valid,
                atom_distances_small_molecule[pair] + 1,
                atom_distances_interaction[token_indices],
            )
            atom_distances_interaction[token_indices] = atom_values

    residue_distances = torch.where(
        protein_pair_mask,
        residue_distances_protein,
        torch.where(small_molecule_pair_mask, residue_distances_small_molecule, residue_distances_interaction),
    )
    atom_distances = torch.where(
        protein_pair_mask,
        atom_distances_protein,
        torch.where(small_molecule_pair_mask, atom_distances_small_molecule, atom_distances_interaction),
    )
    if isinstance(bond_features, NestedTensor):
        return _pack_nested_values(bond_features, residue_distances), _pack_nested_values(bond_features, atom_distances)
    shape = (total, total) if unbatched else (batch, max_length, max_length)
    return residue_distances.reshape(shape), atom_distances.reshape(shape)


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
        return _pack_nested_values(pair, result_values)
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
    return _pack_nested_values(pair, updated)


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
        token_ids: Query token indices with shape ``(B, L)`` in canonical 72-class token order.
        unmasked_token_ids: Query token indices with shape ``(B, L)`` in canonical 72-class token order.
        element_ids: Optional per-token element index with shape ``(B, L)`` into the 47 canonical
            element/ATM classes (``47`` marks non-element residue tokens).
        chemistry_rows: Optional per-token index with shape ``(B, L)`` into the 80-row all-atom
            chemistry tables, resolving element-specific rows for ligand atom tokens.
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
        Generated positions are sequence-masked in the processor (``is_seq_masked=is_diffused``) so a direct
        ``forward`` call does not leak generated identities.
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
    quaternions: Tensor | None = None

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
