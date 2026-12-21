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

r"""PyTorch RoseTTAFold All-Atom model."""

from __future__ import annotations

import operator
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import field
from typing import Any, cast

import torch
import torch.nn as nn
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor
from torch.nn import functional as F

from ...chemistry.payload import ChemistryProfile
from ...chemistry.profile import (
    NTOTALDOFS,
    canonical_chemistry_rows,
    chemistry_row_ids,
    element_chemistry_row_start,
    element_class_count,
    get_chem_data,
    lennard_jones_correction_parameters,
    lennard_jones_parameters,
    num_bond_types,
)
from ...data.tokenization import (
    STANDARD_AMINO_ACID_TOKENS,
    STANDARD_DNA_TOKENS,
    STANDARD_RNA_TOKENS,
    TOKEN_INDEX,
    TOKENS,
)
from ...errors import RequestRef, fail
from ...functions.atom.allatom import idealize_reference_frame, rigid_from_3_points
from ...functions.atom.coordinates import atom_frame_coordinates, atom_frame_index, torsion_mask
from ...functions.chemistry import angle_features, dihedral_features, is_atom_token, is_nucleic_token
from ...functions.geometry import (
    dihedral_angle,
    make_axis_rotation,
    make_rotation_x,
    make_rotation_z,
    pairwise_distance,
)
from ...functions.neighbors import make_full_graph, make_topk_graph
from ...functions.radial import gaussian_radial_basis, uniform_radial_basis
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
    RosettaFoldAAConfig,
    RosettaFoldAASe3Config,
)


class RosettaFoldAAModel(Model):
    r"""
    Predict all-atom biomolecular complex structures with RoseTTAFold All-Atom.

    Training ``forward`` accepts [`RosettaFoldAAInput`][] and [`RosettaFoldAAStructureTarget`][].
    It returns [`RosettaFoldAAOutput`][].
    Sampling returns [`RosettaFoldAAOutput`][].
    [`RosettaFoldAAPipeline`][ofoldx.models.rosettafoldaa.RosettaFoldAAPipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Inputs use the 72 canonical residue token classes, 36 atom slots per residue
        token, and a separate per-token ``element_index`` carrying the 47 upstream
        element/ATM identities for non-polymer atom tokens. Ragged batches use
        ``danling.tensors.NestedTensor`` fields over token, MSA, template, and pair
        axes with dense per-target ``binder_probability`` shaped ``(B, 1)``.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rosettafoldaa import RosettaFoldAAConfig, RosettaFoldAAModel
        >>> with torch.device("meta"):
        ...     model = RosettaFoldAAModel(RosettaFoldAAConfig())
        >>> model.training
        True
    """

    config_class = RosettaFoldAAConfig
    config: RosettaFoldAAConfig

    def __init__(self, config: RosettaFoldAAConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        se3_kwargs = config.se3.to_kwargs()
        refiner_se3_kwargs = config.refiner_se3.to_kwargs()
        state_size = config.se3.output_scalar_size

        self.input_embeddings = RosettaFoldAAInputEmbeddings(
            msa_size=config.msa_size,
            extra_msa_size=config.extra_msa_size,
            pair_size=config.pair_size,
            state_size=state_size,
            bond_types=num_bond_types(),
            use_same_chain=config.use_same_chain,
            enable_same_chain=config.enable_same_chain,
        )
        recycling_class = _RECYCLING_TYPES[config.recycling_type]
        self.recycling = recycling_class(
            msa_size=config.msa_size,
            pair_size=config.pair_size,
            state_size=state_size,
        )
        self.template_embedding = RosettaFoldAATemplateEmbedding(
            template_1d_channels=config.template_1d_channels,
            template_2d_channels=config.template_2d_channels,
            template_torsion_channels=config.template_torsion_channels,
            pair_size=config.pair_size,
            template_size=config.template_size,
            state_size=state_size,
            num_blocks=config.template_num_blocks,
            num_attention_heads=config.num_template_attention_heads,
            head_size=config.template_hidden_size,
            dropout=config.template_dropout,
            symmetrize_repeats=config.symmetrize_repeats,
            repeat_length=config.repeat_length,
            symmetry_subsample_k=config.symmetry_subsample_k,
            symmetry_method=config.symmetry_method,
            main_repeat_block=config.main_repeat_block,
            copy_main_repeat_template=config.copy_main_repeat_template,
            additional_template_1d_channels=config.additional_template_1d_channels,
        )
        self.trunk = RosettaFoldAATrunk(
            num_extra_blocks=config.num_extra_blocks,
            num_main_blocks=config.num_main_blocks,
            num_refinement_blocks=config.num_refinement_blocks,
            msa_size=config.msa_size,
            extra_msa_size=config.extra_msa_size,
            pair_size=config.pair_size,
            hidden_size=config.hidden_size,
            num_msa_attention_heads=config.num_msa_attention_heads,
            num_pair_attention_heads=config.num_pair_attention_heads,
            se3=se3_kwargs,
            refiner_se3=refiner_se3_kwargs,
            dropout=config.dropout,
            all_atom_mask=get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).allatom_mask,
            lennard_jones_parameters=lennard_jones_parameters(),
            lennard_jones_correction_parameters=lennard_jones_correction_parameters(),
            num_bonds=cast(Any, get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)).num_bonds,
            lennard_jones_linear=config.lennard_jones_linear,
            use_lennard_jones_gradients=config.use_lennard_jones_gradients,
            use_chiral_gradients=config.use_chiral_gradients,
            symmetrize_repeats=config.symmetrize_repeats,
            repeat_length=config.repeat_length,
            symmetry_subsample_k=config.symmetry_subsample_k,
            symmetry_method=config.symmetry_method,
            main_repeat_block=config.main_repeat_block,
            use_same_chain=config.use_same_chain,
            enable_same_chain=config.enable_same_chain,
            refinement_top_k=config.refinement_top_k,
            fit=config.fit,
            translation_scale=config.translation_scale,
            backend=self.backend,
        )
        self.masked_token_head = RosettaFoldAAMaskedTokenHead(config.msa_size)
        self.distogram_head = RosettaFoldAADistogramHead(
            config.pair_size,
            num_distance_bins=config.num_distance_bins,
            num_omega_bins=config.num_omega_bins,
            num_theta_bins=config.num_theta_bins,
            num_phi_bins=config.num_phi_bins,
        )
        self.lddt_head = RosettaFoldAALddtHead(state_size, num_plddt_bins=config.num_plddt_bins)
        self.pae_head = RosettaFoldAAPaeHead(config.pair_size, num_pae_bins=config.num_pae_bins)
        self.pde_head = RosettaFoldAAPaeHead(config.pair_size, num_pae_bins=config.num_pde_bins)
        self.binder_head = RosettaFoldAAPaeBinderHead(num_pae_bins=config.num_pae_bins)
        self.use_atom_frames = config.use_atom_frames
        self.enable_same_chain = config.enable_same_chain
        self.get_quaternion = config.get_quaternion
        self.freeze_track_motif = config.freeze_track_motif
        self.recycling_type = config.recycling_type
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize all RoseTTAFold All-Atom embeddings, projections, and prediction heads."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        _initialize_parameters(self.input_embeddings)
        _initialize_parameters(self.recycling)
        _initialize_parameters(self.template_embedding)
        _initialize_parameters(self.trunk)
        _initialize_parameters(self.masked_token_head)
        _initialize_parameters(self.distogram_head)
        _initialize_parameters(self.lddt_head)
        _initialize_parameters(self.pae_head)
        _initialize_parameters(self.pde_head)
        _initialize_parameters(self.binder_head)

    def forward(
        self,
        input: RosettaFoldAAInput,
        target: RosettaFoldAAStructureTarget | None = None,
        *,
        num_recycles: int | None = None,
        use_checkpoint: bool | None = None,
        return_raw: bool = False,
        generator: torch.Generator | None = None,
    ) -> RosettaFoldAAOutput | tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""
        Predict coordinates, representations, and auxiliary logits.

        Args:
            input: Prepared RoseTTAFold All-Atom input features. Ragged batches use
                ``NestedTensor`` fields over the batch axis.
            target: Optional coordinate truth accepted for the shared training interface.
            num_recycles: Number of recycle passes, including the final pass.
                ``None`` uses the configured default.
            use_checkpoint: Whether to enable activation checkpointing inside repeated
                blocks during the final pass. ``None`` selects the current training mode.
            return_raw: Return the last-cycle raw tensors
                ``(msa, pair, state, coordinates, torsion_predictions)`` instead of decoded
                outputs.
            generator: Unused deterministic generator argument retained for the shared
                pipeline interface.

        Returns:
            Predicted output tensor collection, or the raw tuple when ``return_raw`` is true.
        """
        del target, generator
        if not isinstance(input, RosettaFoldAAInput):
            fail("value_invalid", RequestRef("input", type(input).__name__), expected="RosettaFoldAAInput")
        num_recycles = self.config.num_recycles if num_recycles is None else operator.index(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        if use_checkpoint is None:
            use_checkpoint = self.training
        if not isinstance(input.clustered_msa_features, Tensor):
            fail("value_invalid", RequestRef("clustered_msa_features", type(input.clustered_msa_features).__name__))
        normalized = input
        if normalized.unmasked_token_index.ndim < 2:
            fail(
                "value_invalid",
                RequestRef("unmasked_token_index", str(tuple(normalized.unmasked_token_index.shape))),
                expected="at least (B, L) tokens",
            )
        previous_checkpointing = [
            getattr(module, "gradient_checkpointing", False)
            for module in self.modules()
            if hasattr(module, "gradient_checkpointing")
        ]
        if use_checkpoint:
            self.gradient_checkpointing_enable()
        elif any(previous_checkpointing):
            self.gradient_checkpointing_disable()
        try:
            initial_coordinates = normalized.initial_coordinates
            previous_msa_features = normalized.previous_msa_features
            previous_pair_features = normalized.previous_pair_features
            previous_state_features = normalized.previous_state_features
            torsion_features = normalized.initial_torsions
            recycle_coordinate_mask = normalized.recycle_coordinate_mask
            raw_output: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None
            coordinates_out: RosettaFoldAAOutput | None = None
            for cycle in range(num_recycles):
                no_grad_cycle = cycle < num_recycles - 1
                with ExitStack() as stack:
                    if no_grad_cycle or torch.is_inference_mode_enabled():
                        stack.enter_context(torch.no_grad())
                    result = self._run_cycle(
                        clustered_msa_features=self._feature_cycle(normalized.clustered_msa_features, cycle),
                        extra_msa_features=self._feature_cycle(normalized.extra_msa_features, cycle),
                        token_index=self._token_cycle(normalized.token_index, cycle),
                        unmasked_token_index=normalized.unmasked_token_index,
                        element_index=normalized.element_index,
                        small_molecule_mask=normalized.small_molecule_mask,
                        initial_coordinates=initial_coordinates,
                        initial_torsions=torsion_features,
                        residue_index=normalized.residue_index,
                        same_chain_indicator=normalized.same_chain_indicator,
                        bond_type_features=normalized.bond_type_features,
                        bond_distance_matrix=normalized.bond_distance_matrix,
                        chiral_constraints=normalized.chiral_constraints,
                        atom_frame_indices=normalized.atom_frame_indices,
                        template_1d_features=normalized.template_1d_features,
                        template_2d_features=normalized.template_2d_features,
                        template_torsion_features=normalized.template_torsion_features,
                        template_coordinates=normalized.template_coordinates,
                        template_pair_mask=normalized.template_pair_mask,
                        previous_msa_features=previous_msa_features,
                        previous_pair_features=previous_pair_features,
                        previous_state_features=previous_state_features,
                        recycle_coordinate_mask=recycle_coordinate_mask,
                        motif_mask=normalized.motif_mask,
                        symmetry_ids=normalized.symmetry_ids,
                        symmetry_subunit_map=normalized.symmetry_subunit_map,
                        symmetry_rotations=normalized.symmetry_rotations,
                        symmetry_metadata=normalized.symmetry_metadata,
                        return_raw=return_raw,
                    )
                if return_raw:
                    raw = cast(tuple[Tensor, Tensor, Tensor, Tensor, Tensor], result)
                    raw_output = raw
                    previous_msa_features = raw[0]
                    previous_pair_features = raw[1]
                    previous_state_features = raw[2]
                    initial_coordinates = raw[3]
                    torsion_features = raw[4]
                    recycle_coordinate_mask = None
                    continue
                output = cast(RosettaFoldAAOutput, result)
                coordinates_out = output
                if cycle < num_recycles - 1:
                    previous_msa_features = output.msa
                    previous_pair_features = output.pair
                    previous_state_features = output.state
                    initial_coordinates = output.coordinates
                    torsion_features = output.torsion_updates[:, -1]
                    recycle_coordinate_mask = None
            if return_raw:
                if raw_output is None:
                    raise RuntimeError("RoseTTAFold All-Atom raw forward did not execute")
                return raw_output
            if coordinates_out is None:
                raise RuntimeError("RoseTTAFold All-Atom forward did not execute")
            return coordinates_out
        finally:
            modules = [module for module in self.modules() if hasattr(module, "gradient_checkpointing")]
            if len(modules) == len(previous_checkpointing):
                for module, flag in zip(modules, previous_checkpointing, strict=True):
                    setattr(module, "gradient_checkpointing", flag)  # noqa: B010

    @torch.inference_mode()
    def sample(
        self,
        input: RosettaFoldAAInput,
        *,
        num_recycles: int | None = None,
    ) -> RosettaFoldAAOutput:
        r"""
        Predict a structure in evaluation mode.

        Args:
            input: Prepared input features.
            num_recycles: Number of recycle passes. ``None`` uses the configured default.

        Returns:
            Predicted output tensor collection.
        """
        was_training = self.training
        self.eval()
        try:
            output = self.forward(input, num_recycles=num_recycles)
            assert isinstance(output, RosettaFoldAAOutput)
            return output
        finally:
            self.train(was_training)

    def _feature_cycle(self, value: Tensor, cycle: int) -> Tensor:
        r"""Select one cycling slice when a cycle axis is present; error if out of range."""
        if value.ndim == 5:
            if cycle >= value.shape[1]:
                fail("value_invalid", RequestRef("num_recycles", str(cycle + 1)), maximum=int(value.shape[1]))
            return value[:, cycle]
        return value

    def _token_cycle(self, value: Tensor, cycle: int) -> Tensor:
        r"""Select one query-sequence cycle slice when a cycle axis is present."""
        if value.ndim == 3:
            if cycle >= value.shape[1]:
                fail("value_invalid", RequestRef("num_recycles", str(cycle + 1)), maximum=int(value.shape[1]))
            return value[:, cycle]
        return value

    def _run_cycle(
        self,
        *,
        clustered_msa_features: Tensor,
        extra_msa_features: Tensor,
        token_index: Tensor,
        unmasked_token_index: Tensor,
        element_index: Tensor | None,
        small_molecule_mask: Tensor | None,
        initial_coordinates: Tensor,
        initial_torsions: Tensor,
        residue_index: Tensor,
        same_chain_indicator: Tensor,
        bond_type_features: Tensor,
        bond_distance_matrix: Tensor,
        chiral_constraints: Tensor,
        atom_frame_indices: Tensor,
        template_1d_features: Tensor,
        template_2d_features: Tensor,
        template_torsion_features: Tensor,
        template_coordinates: Tensor,
        template_pair_mask: Tensor,
        previous_msa_features: Tensor | None,
        previous_pair_features: Tensor | None,
        previous_state_features: Tensor | None,
        recycle_coordinate_mask: Tensor | None,
        motif_mask: Tensor | None,
        symmetry_ids: Tensor | None,
        symmetry_subunit_map: Tensor | None,
        symmetry_rotations: Tensor | None,
        symmetry_metadata: Any,
        return_raw: bool,
    ) -> RosettaFoldAAOutput | tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Run one complete recycling pass on dense or ragged batched tensors."""
        dtype = self.input_embeddings.latent_msa_projection.weight.dtype
        batch = _batch_size(clustered_msa_features)
        clustered_msa_features, extra_msa_features, pair, state = self.input_embeddings(
            clustered_msa_features,
            extra_msa_features,
            token_index,
            residue_index,
            bond_type_features,
            bond_distance_matrix,
            element_index=element_index,
            same_chain_indicator=same_chain_indicator,
            small_molecule_mask=small_molecule_mask,
        )
        clustered_msa_features = clustered_msa_features.to(dtype)
        pair = pair.to(dtype)
        state = state.to(dtype)
        extra_msa_features = extra_msa_features.to(dtype)
        if previous_msa_features is None:
            previous_msa_features = torch.zeros_like(clustered_msa_features[:, 0])
        if previous_pair_features is None:
            previous_pair_features = torch.zeros_like(pair)
        previous_msa_features = previous_msa_features.to(dtype)
        previous_pair_features = previous_pair_features.to(dtype)
        if previous_state_features is None or self.recycling_type == "msa_pair":
            previous_state_features = torch.zeros_like(state)
        previous_state_features = previous_state_features.to(dtype)

        msa_recycle, pair_recycle, state_recycle = self.recycling(
            previous_msa_features,
            previous_pair_features,
            initial_coordinates,
            previous_state_features,
            initial_torsions,
            recycle_coordinate_mask,
        )
        clustered_msa_features = clustered_msa_features.clone()
        if isinstance(clustered_msa_features, NestedTensor):
            clustered_msa_features[:, 0] = clustered_msa_features[:, 0] + msa_recycle
        else:
            clustered_msa_features[:, 0] = clustered_msa_features[:, 0] + msa_recycle.reshape(
                *clustered_msa_features[:, 0].shape
            )
        pair = pair + pair_recycle.to(dtype)
        state = state + state_recycle.to(dtype)

        pair, state = self.template_embedding(
            template_1d_features,
            template_2d_features,
            template_torsion_features,
            template_coordinates,
            template_pair_mask,
            pair,
            state,
        )

        if motif_mask is None or not self.freeze_track_motif:
            motif = torch.zeros_like(unmasked_token_index, dtype=torch.bool)
        else:
            motif = motif_mask.bool()
            if not isinstance(motif, NestedTensor) and isinstance(unmasked_token_index, NestedTensor):
                motif = (
                    unmasked_token_index.packed_with_static_tail(
                        motif.reshape(-1)[: unmasked_token_index.values().shape[0]]
                    )
                    if motif.numel() >= unmasked_token_index.values().shape[0]
                    else (unmasked_token_index * 0).bool()
                )
        chemistry_rows = _chemistry_tokens(unmasked_token_index, element_index, small_molecule_mask)
        (
            msa,
            pair,
            backbone_updates,
            torsion_updates,
            all_atom_coordinates,
            state,
            _symmetry_subunit_map,
            frame_quaternions,
        ) = self.trunk(
            unmasked_token_index,
            clustered_msa_features,
            extra_msa_features,
            pair,
            initial_coordinates[:, :, :3],
            state,
            residue_index,
            symmetry_ids,
            symmetry_subunit_map,
            symmetry_rotations,
            symmetry_metadata,
            bond_type_features,
            bond_distance_matrix,
            same_chain_indicator,
            chiral_constraints,
            motif,
            atom_frame_indices,
            chemistry_rows,
            use_atom_frames=self.use_atom_frames,
            small_molecule_mask=small_molecule_mask,
        )

        if return_raw:
            return (
                msa[:, 0],
                pair,
                state,
                all_atom_coordinates,
                torsion_updates[:, -1],
            )

        masked_token_logits = self.masked_token_head(msa)
        distogram_logits, omega_logits, theta_logits, phi_logits = self.distogram_head(pair)
        plddt_logits = self.lddt_head(state)
        pae_logits = self.pae_head(pair)
        pde_logits = self.pde_head(pair + pair.permute(0, 2, 1, 3))
        same_chain = same_chain_indicator
        if same_chain is None:
            if isinstance(pair, NestedTensor):
                same_chain = torch.ones_like(pair[..., 0], dtype=torch.long)
            else:
                same_chain = torch.ones((batch, pair.shape[1], pair.shape[1]), dtype=torch.long, device=pair.device)
        binder_probability = self.binder_head(pae_logits, same_chain)
        values: dict[str, Any] = {
            "coordinates": all_atom_coordinates,
            "frame_updates": backbone_updates,
            "torsion_updates": torsion_updates,
            "distogram_logits": distogram_logits,
            "omega_logits": omega_logits,
            "theta_logits": theta_logits,
            "phi_logits": phi_logits,
            "masked_token_logits": masked_token_logits,
            "pae_logits": pae_logits,
            "pde_logits": pde_logits,
            "binder_probability": binder_probability,
            "plddt_logits": plddt_logits,
            "msa": msa[:, 0],
            "pair": pair,
            "state": state,
        }
        if self.get_quaternion:
            values["frame_quaternions"] = frame_quaternions
        return RosettaFoldAAOutput(  # type: ignore[call-arg]
            **values,
            batch_size=[batch],
        )


class RosettaFoldAATrunk(nn.Module):
    r"""Iterative MSA, pair, and structure track followed by all-atom SE(3) refinement."""

    _gradient_checkpointing_func: Callable[..., Any]
    all_atom_mask: Tensor | None
    lennard_jones_parameters: Tensor | None
    lennard_jones_correction_parameters: Tensor | None
    num_bonds: Tensor | None

    def __init__(
        self,
        *,
        num_extra_blocks: int = 4,
        num_main_blocks: int = 32,
        num_refinement_blocks: int = 4,
        msa_size: int = 256,
        extra_msa_size: int = 64,
        pair_size: int = 192,
        hidden_size: int = 32,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 6,
        se3: dict[str, int] | None = None,
        refiner_se3: dict[str, int] | None = None,
        dropout: float = 0.0,
        all_atom_mask: Tensor | None = None,
        lennard_jones_parameters: Tensor | None = None,
        lennard_jones_correction_parameters: Tensor | None = None,
        num_bonds: Tensor | None = None,
        lennard_jones_linear: float = 0.75,
        use_same_chain: bool = False,
        enable_same_chain: bool = False,
        use_chiral_gradients: bool = True,
        use_lennard_jones_gradients: bool = True,
        refinement_top_k: int = 64,
        symmetrize_repeats: bool | None = None,
        repeat_length: int | None = None,
        symmetry_subsample_k: int | None = None,
        symmetry_method: str | None = None,
        main_repeat_block: int | None = None,
        fit: bool = False,
        translation_scale: float = 1.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        se3 = RosettaFoldAASe3Config().to_kwargs() if se3 is None else se3
        refiner_se3 = RosettaFoldAASe3Config(num_blocks=2).to_kwargs() if refiner_se3 is None else refiner_se3
        self.num_extra_blocks = num_extra_blocks
        self.num_main_blocks = num_main_blocks
        self.num_refinement_blocks = num_refinement_blocks
        self.lennard_jones_linear = lennard_jones_linear
        self.use_chiral_gradients = use_chiral_gradients
        self.use_lennard_jones_gradients = use_lennard_jones_gradients
        self.enable_same_chain = enable_same_chain
        self.fit = fit
        self.translation_scale = translation_scale
        self.refinement_top_k = refinement_top_k
        self.backend = backend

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

        self.extra_blocks = nn.ModuleList(
            RosettaFoldAABlock(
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
                backend=backend,
            )
            for _ in range(num_extra_blocks)
        )
        self.main_blocks = nn.ModuleList(
            RosettaFoldAABlock(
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
                backend=backend,
            )
            for _ in range(num_main_blocks)
        )
        if num_refinement_blocks > 0:
            extra_l0_features = 0
            extra_l1_features = 0
            if self.use_chiral_gradients:
                extra_l1_features += 3
            if self.use_lennard_jones_gradients:
                extra_l0_features += 2 * NTOTALDOFS
                extra_l1_features += 3
            self.refiner = RosettaFoldAAStructureUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                state_size=se3["output_scalar_size"],
                se3=refiner_se3,
                dropout=dropout,
                extra_l0_features=extra_l0_features,
                extra_l1_features=extra_l1_features,
                backend=backend,
            )
        self.coordinate_converter = RosettaFoldAACoordinateConverter()
        self.gradient_checkpointing = False

    def forward(
        self,
        token_index: Tensor,
        msa: Tensor,
        extra_msa_features: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        symmetry_ids: Tensor | None,
        symmetry_subunit_map: Tensor | None,
        symmetry_rotations: Tensor | None,
        symmetry_metadata: Any,
        bond_type_features: Tensor,
        bond_distance_matrix: Tensor,
        same_chain_indicator: Tensor | None,
        chiral_constraints: Tensor,
        motif_mask: Tensor,
        atom_frame_indices: Tensor | None = None,
        chemistry_rows: Tensor | None = None,
        *,
        use_atom_frames: bool = True,
        small_molecule_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor]:
        if not self.enable_same_chain:
            same_chain_indicator = None
        nested = isinstance(token_index, NestedTensor)
        if nested:
            batch = len(token_index)
            total_tokens = int(token_index.values().shape[0])
            asymmetric_unit_length = (
                total_tokens // symmetry_subunit_map.shape[-1] if symmetry_subunit_map is not None else total_tokens
            )
        else:
            batch, length = token_index.shape[:2]
            total_tokens = batch * length
            asymmetric_unit_length = (
                length // symmetry_subunit_map.shape[-1] if symmetry_subunit_map is not None else length
            )
        if small_molecule_mask is None:
            small_molecule_mask = _token_atom_mask(token_index)
        rotation_mask = small_molecule_mask
        canonical_tokens = _canonical_atom_sequence(token_index, small_molecule_mask)
        if chemistry_rows is None:
            atom_chemistry_row = int(get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).aa2num["ATM"])
            if isinstance(token_index, NestedTensor):
                rows = chemistry_row_ids(token_index.values().to(dtype=torch.long), ChemistryProfile.ALL_ATOM_CIF_TRP)
                mapped = torch.where(
                    _small_molecule_mask_values(token_index, small_molecule_mask),
                    torch.full_like(rows, atom_chemistry_row),
                    rows,
                )
                chemistry_rows = token_index.packed_like(mapped)
            else:
                rows = chemistry_row_ids(token_index.to(dtype=torch.long), ChemistryProfile.ALL_ATOM_CIF_TRP)
                chemistry_rows = torch.where(
                    small_molecule_mask.bool(),
                    torch.full_like(rows, atom_chemistry_row),
                    rows,
                )
        backbone_steps = []
        torsion_steps = []
        quaternion_steps = []
        torsion_angles = (
            backbone_coordinates.new_zeros((*backbone_coordinates.shape[:-2], NTOTALDOFS, 2))
            if not nested
            else cast(NestedTensor, backbone_coordinates).packed_with_static_tail(
                torch.zeros(
                    (total_tokens, NTOTALDOFS, 2), dtype=backbone_coordinates.dtype, device=backbone_coordinates.device
                )
            )
        )
        for block in self.extra_blocks:
            extra_l0 = None
            extra_l1 = None
            if self.use_chiral_gradients:
                chiral_coordinates = _chiral_gradient(backbone_coordinates.detach(), chiral_constraints)
                chiral_values = (
                    chiral_coordinates.values() if isinstance(chiral_coordinates, NestedTensor) else chiral_coordinates
                )
                extra_l1 = chiral_values.reshape(-1, 3, 3).detach()
            (
                extra_msa_features,
                pair,
                backbone_coordinates,
                state,
                torsion_angles,
                symmetry_subunit_map,
                frame_quaternions,
            ) = block(
                extra_msa_features,
                pair,
                backbone_coordinates,
                state,
                residue_index,
                token_index,
                symmetry_ids,
                symmetry_subunit_map,
                symmetry_rotations,
                symmetry_metadata,
                bond_type_features,
                same_chain_indicator,
                rotation_mask=rotation_mask,
                small_molecule_mask=small_molecule_mask,
                atom_frame_indices=atom_frame_indices,
                extra_l0=extra_l0,
                extra_l1=extra_l1,
                motif_mask=motif_mask,
                bond_distance_matrix=bond_distance_matrix,
                use_atom_frames=use_atom_frames,
            )
            backbone_steps.append(backbone_coordinates)
            torsion_steps.append(torsion_angles)
            quaternion_steps.append(frame_quaternions)

        for block in self.main_blocks:
            extra_l0 = None
            extra_l1 = None
            if self.use_chiral_gradients:
                chiral_coordinates = _chiral_gradient(backbone_coordinates.detach(), chiral_constraints)
                chiral_values = (
                    chiral_coordinates.values() if isinstance(chiral_coordinates, NestedTensor) else chiral_coordinates
                )
                extra_l1 = chiral_values.reshape(-1, 3, 3).detach()
            msa, pair, backbone_coordinates, state, torsion_angles, symmetry_subunit_map, frame_quaternions = block(
                msa,
                pair,
                backbone_coordinates,
                state,
                residue_index,
                token_index,
                symmetry_ids,
                symmetry_subunit_map,
                symmetry_rotations,
                symmetry_metadata,
                bond_type_features,
                same_chain_indicator,
                rotation_mask=rotation_mask,
                small_molecule_mask=small_molecule_mask,
                atom_frame_indices=atom_frame_indices,
                extra_l0=extra_l0,
                extra_l1=extra_l1,
                motif_mask=motif_mask,
                bond_distance_matrix=bond_distance_matrix,
                use_atom_frames=use_atom_frames,
            )
            backbone_steps.append(backbone_coordinates)
            torsion_steps.append(torsion_angles)
            quaternion_steps.append(frame_quaternions)

        backprop = torch.arange(self.num_refinement_blocks)
        for iteration in range(self.num_refinement_blocks):
            with ExitStack() as stack:
                if (backprop != iteration).all():
                    stack.enter_context(torch.no_grad())
                extra_l0 = None
                extra_l1_list: list[Tensor] = []
                if self.use_lennard_jones_gradients:
                    if (
                        self.all_atom_mask is None
                        or self.lennard_jones_parameters is None
                        or self.lennard_jones_correction_parameters is None
                        or self.num_bonds is None
                    ):
                        raise RuntimeError("RoseTTAFold All-Atom Lennard-Jones tables are not initialized")
                    lennard_jones_coordinates, lj_alpha = _lennard_jones_gradient(
                        canonical_tokens,
                        chemistry_rows,
                        backbone_coordinates.detach(),
                        torsion_angles.detach(),
                        self.coordinate_converter,
                        bond_type_features,
                        bond_distance_matrix,
                        self.all_atom_mask,
                        self.lennard_jones_parameters,
                        self.lennard_jones_correction_parameters,
                        self.num_bonds,
                        lj_lin=self.lennard_jones_linear,
                    )
                    extra_l0 = lj_alpha.reshape(total_tokens, 2 * NTOTALDOFS).detach()
                    extra_l1_list.append(lennard_jones_coordinates.reshape(total_tokens, 3, 3).detach())
                if self.use_chiral_gradients:
                    chiral_coordinates = _chiral_gradient(backbone_coordinates.detach(), chiral_constraints)
                    chiral_values = (
                        chiral_coordinates.values()
                        if isinstance(chiral_coordinates, NestedTensor)
                        else chiral_coordinates
                    )
                    extra_l1_list.append(chiral_values.reshape(-1, 3, 3).detach())
                extra_l1_tensor = torch.cat(extra_l1_list, dim=1) if extra_l1_list else None
                refiner_args = (
                    msa,
                    pair,
                    backbone_coordinates.detach(),
                    state,
                    residue_index,
                    rotation_mask,
                    bond_type_features,
                    bond_distance_matrix,
                    atom_frame_indices,
                    motif_mask,
                    extra_l0,
                    extra_l1_tensor,
                    use_atom_frames,
                    self.refinement_top_k,
                )
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    backbone_coordinates, state, torsion_angles, frame_quaternions = self._gradient_checkpointing_func(
                        self.refiner.__call__, *refiner_args
                    )
                else:
                    backbone_coordinates, state, torsion_angles, frame_quaternions = self.refiner(*refiner_args)
                if (
                    symmetry_subunit_map is not None
                    and symmetry_subunit_map.shape[-1] > 1
                    and symmetry_rotations is not None
                ):
                    backbone_coordinates = apply_coordinate_symmetry(
                        backbone_coordinates,
                        asymmetric_unit_length,
                        symmetry_subunit_map,
                        symmetry_rotations,
                        self.fit,
                        self.translation_scale,
                    )
                backbone_steps.append(backbone_coordinates)
                torsion_steps.append(torsion_angles)
                quaternion_steps.append(frame_quaternions)

        all_atom_coordinates = _all_atom_coordinates(
            self.coordinate_converter,
            canonical_tokens,
            backbone_coordinates,
            torsion_angles,
        )
        if nested:
            backbone_updates = torch.stack(backbone_steps, dim=1)
            torsion_angle_updates = torch.stack(torsion_steps, dim=1)
            frame_quaternions = torch.stack(quaternion_steps, dim=1)
        else:
            backbone_updates = torch.stack(backbone_steps, dim=0).permute(1, 0, 2, 3, 4)
            torsion_angle_updates = torch.stack(torsion_steps, dim=0).permute(1, 0, 2, 3, 4)
            frame_quaternions = torch.stack(quaternion_steps, dim=1)
        return (
            msa,
            pair,
            backbone_updates,
            torsion_angle_updates,
            all_atom_coordinates,
            state,
            symmetry_subunit_map,
            frame_quaternions,
        )


class RosettaFoldAAInputEmbeddings(nn.Module):
    r"""Embed clustered MSA, extra MSA, query sequence, pair geometry, bond types, and state."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        extra_msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 32,
        bond_types: int = 0,
        min_position: int = -32,
        max_position: int = 32,
        max_atom_position: int = 8,
        use_same_chain: bool = False,
        enable_same_chain: bool = False,
    ) -> None:
        super().__init__()
        if bond_types == 0:
            bond_types = num_bond_types()
        self.bond_types = bond_types
        self.latent_msa_projection = nn.Linear(2 * len(TOKENS) + 4, msa_size)
        self.latent_msa_element_projection = nn.Linear(2 * element_class_count(), msa_size, bias=False)
        self.latent_msa_query_embedding = nn.Embedding(len(TOKENS), msa_size)
        self.latent_msa_query_element_embedding = nn.Embedding(element_class_count(), msa_size)
        self.pair_left_embedding = nn.Embedding(len(TOKENS), pair_size)
        self.pair_left_element_embedding = nn.Embedding(element_class_count(), pair_size)
        self.pair_right_embedding = nn.Embedding(len(TOKENS), pair_size)
        self.pair_right_element_embedding = nn.Embedding(element_class_count(), pair_size)
        self.relative_position_embedding = RosettaFoldAARelativePositionEmbedding(
            pair_size,
            min_position=min_position,
            max_position=max_position,
            max_atom_position=max_atom_position,
            use_same_chain=use_same_chain,
            enable_same_chain=enable_same_chain,
        )
        self.bond_projection = nn.Linear(bond_types, pair_size)
        self.state_embedding = nn.Embedding(len(TOKENS), state_size)
        self.state_element_embedding = nn.Embedding(element_class_count(), state_size)
        self.extra_msa_projection = nn.Linear(len(TOKENS) + 3, extra_msa_size)
        self.extra_msa_element_projection = nn.Linear(element_class_count(), extra_msa_size, bias=False)
        self.extra_msa_query_embedding = nn.Embedding(len(TOKENS), extra_msa_size)
        self.extra_msa_query_element_embedding = nn.Embedding(element_class_count(), extra_msa_size)
        self.enable_same_chain = enable_same_chain

    def reset_latent_parameters(self) -> None:
        r"""Initialize latent MSA, sequence, pair, and state embeddings."""
        lecun_normal_(self.latent_msa_projection.weight)
        lecun_normal_(self.latent_msa_element_projection.weight)
        lecun_normal_(self.latent_msa_query_embedding.weight)
        lecun_normal_(self.latent_msa_query_element_embedding.weight)
        lecun_normal_(self.pair_left_embedding.weight)
        lecun_normal_(self.pair_left_element_embedding.weight)
        lecun_normal_(self.pair_right_embedding.weight)
        lecun_normal_(self.pair_right_element_embedding.weight)
        lecun_normal_(self.state_embedding.weight)
        lecun_normal_(self.state_element_embedding.weight)
        nn.init.zeros_(self.latent_msa_projection.bias)

    def reset_extra_msa_parameters(self) -> None:
        r"""Initialize the extra MSA projection and query embedding."""
        lecun_normal_(self.extra_msa_projection.weight)
        lecun_normal_(self.extra_msa_element_projection.weight)
        lecun_normal_(self.extra_msa_query_embedding.weight)
        lecun_normal_(self.extra_msa_query_element_embedding.weight)
        nn.init.zeros_(self.extra_msa_projection.bias)

    def reset_bond_parameters(self) -> None:
        r"""Initialize the bond-type pair projection."""
        lecun_normal_(self.bond_projection.weight)
        nn.init.zeros_(self.bond_projection.bias)

    def _lookup(
        self,
        token_table: nn.Embedding,
        element_table: nn.Embedding,
        token_index: Tensor,
        element_index: Tensor | None,
        small_molecule_mask: Tensor | None = None,
    ) -> Tensor:
        atom_mask = _small_molecule_mask_values(token_index, small_molecule_mask)
        if isinstance(token_index, NestedTensor):
            tokens = token_index.values().to(dtype=torch.long)
            if element_index is None:
                elements = torch.full_like(tokens, element_class_count() - 1)
            else:
                elements = (
                    element_index.values().to(dtype=torch.long)
                    if isinstance(element_index, NestedTensor)
                    else element_index.to(device=tokens.device, dtype=torch.long)
                )
            values = torch.where(
                atom_mask[:, None],
                element_table(elements.clamp(0, element_class_count() - 1)),
                token_table(tokens.clamp(0, len(TOKENS) - 1)),
            )
            return token_index.packed_with_static_tail(values)
        tokens = token_index.to(dtype=torch.long)
        if element_index is None:
            elements = torch.full_like(tokens, element_class_count() - 1)
        else:
            elements = element_index.to(device=tokens.device, dtype=torch.long)
        return torch.where(
            atom_mask.unsqueeze(-1),
            element_table(elements.clamp(0, element_class_count() - 1)),
            token_table(tokens.clamp(0, len(TOKENS) - 1)),
        )

    def _zero_other_columns(self, features: Tensor, offsets: tuple[int, ...]) -> Tensor:
        other = TOKEN_INDEX["OTHER"]
        columns = [offset + other for offset in offsets]
        if isinstance(features, NestedTensor):
            values = features.values().clone()
            for column in columns:
                if column < values.shape[-1]:
                    values[..., column] = 0
            return features.packed_like(values)
        values = features.clone()
        for column in columns:
            if column < values.shape[-1]:
                values[..., column] = 0
        return values

    def _embed_latent_msa(
        self,
        msa: Tensor,
        token_index: Tensor,
        element_index: Tensor | None,
        small_molecule_mask: Tensor | None = None,
    ) -> Tensor:
        features = self._zero_other_columns(msa, (0, len(TOKENS)))
        projected = self.latent_msa_projection(features)
        other = TOKEN_INDEX["OTHER"]
        if token_index is not None:
            element_onehot = F.one_hot(
                (
                    element_index.values().to(dtype=torch.long)
                    if isinstance(element_index, NestedTensor)
                    else (
                        torch.full_like(token_index.values(), element_class_count() - 1)
                        if isinstance(token_index, NestedTensor)
                        else (
                            element_index.to(device=token_index.device, dtype=torch.long)
                            if element_index is not None
                            else torch.full_like(token_index, element_class_count() - 1)
                        )
                    )
                ).clamp(0, element_class_count() - 1),
                num_classes=element_class_count(),
            ).to(dtype=msa.dtype)
            if isinstance(element_onehot, Tensor) and isinstance(msa, NestedTensor):
                token_ref = token_index if isinstance(token_index, NestedTensor) else None
                if token_ref is not None:
                    element_onehot = token_ref.packed_with_static_tail(element_onehot)
            other_onehot = msa[..., other : other + 1]
            expanded = element_onehot.unsqueeze(1) + torch.zeros_like(other_onehot, dtype=msa.dtype)
            element_onehot_rows = other_onehot * expanded
            profile_other = msa[..., len(TOKENS) + other : len(TOKENS) + other + 1]
            element_profile = profile_other * expanded
            element_input = torch.cat((element_onehot_rows, element_profile), dim=-1)
            projected = projected + self.latent_msa_element_projection(element_input)
        query = self._lookup(
            self.latent_msa_query_embedding,
            self.latent_msa_query_element_embedding,
            token_index,
            element_index,
            small_molecule_mask,
        )
        return projected + query.unsqueeze(1)

    def _embed_pair(
        self,
        masked_token_index: Tensor,
        residue_index: Tensor,
        bond_type_features: Tensor,
        bond_distance_matrix: Tensor,
        element_index: Tensor | None = None,
        same_chain_indicator: Tensor | None = None,
        small_molecule_mask: Tensor | None = None,
    ) -> Tensor:
        left = self._lookup(
            self.pair_left_embedding,
            self.pair_left_element_embedding,
            masked_token_index,
            element_index,
            small_molecule_mask,
        )[:, None]
        right = self._lookup(
            self.pair_right_embedding,
            self.pair_right_element_embedding,
            masked_token_index,
            element_index,
            small_molecule_mask,
        )[:, :, None]
        pair = left + right
        return pair + self.relative_position_embedding(
            masked_token_index,
            residue_index,
            bond_type_features,
            bond_distance_matrix,
            same_chain_indicator=same_chain_indicator,
            small_molecule_mask=small_molecule_mask,
        )

    def _embed_extra_msa(
        self,
        msa: Tensor,
        token_index: Tensor,
        element_index: Tensor | None,
        small_molecule_mask: Tensor | None = None,
    ) -> Tensor:
        features = self._zero_other_columns(msa, (0,))
        projected = self.extra_msa_projection(features)
        other = TOKEN_INDEX["OTHER"]
        element_value = (
            element_index.values().to(dtype=torch.long)
            if isinstance(element_index, NestedTensor)
            else (
                element_index.to(device=token_index.device, dtype=torch.long)
                if element_index is not None
                else torch.full_like(token_index, element_class_count() - 1)
            )
        )
        element_onehot = F.one_hot(
            element_value.clamp(0, element_class_count() - 1), num_classes=element_class_count()
        ).to(dtype=msa.dtype)
        if isinstance(msa, NestedTensor):
            token_ref = cast(NestedTensor, token_index)
            element_onehot = token_ref.packed_with_static_tail(element_onehot)
        other_onehot = msa[..., other : other + 1]
        expanded = element_onehot.unsqueeze(1) + torch.zeros_like(other_onehot, dtype=msa.dtype)
        projected = projected + self.extra_msa_element_projection(other_onehot * expanded)
        query = self._lookup(
            self.extra_msa_query_embedding,
            self.extra_msa_query_element_embedding,
            token_index,
            element_index,
            small_molecule_mask,
        )
        return projected + query.unsqueeze(1)

    def _embed_bond(self, bond_type_features: Tensor) -> Tensor:
        dtype = self.bond_projection.weight.dtype
        if isinstance(bond_type_features, NestedTensor):
            onehot = F.one_hot(bond_type_features.values().to(dtype=torch.long), num_classes=self.bond_types).to(
                dtype=dtype
            )
            projected = self.bond_projection(onehot)
            return bond_type_features.packed_with_static_tail(projected)
        onehot = F.one_hot(bond_type_features.long(), num_classes=self.bond_types).to(dtype=dtype)
        return self.bond_projection(onehot)

    def forward(
        self,
        clustered_msa_features: Tensor,
        extra_msa_features: Tensor,
        token_index: Tensor,
        residue_index: Tensor,
        bond_type_features: Tensor,
        bond_distance_matrix: Tensor,
        element_index: Tensor | None = None,
        same_chain_indicator: Tensor | None = None,
        small_molecule_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Return embedded latent MSA, extra MSA, pair, and state tracks."""
        if not self.enable_same_chain:
            same_chain_indicator = None
        latent_msa = self._embed_latent_msa(clustered_msa_features, token_index, element_index, small_molecule_mask)
        extra_msa = self._embed_extra_msa(extra_msa_features, token_index, element_index, small_molecule_mask)
        pair = self._embed_pair(
            token_index,
            residue_index,
            bond_type_features,
            bond_distance_matrix,
            element_index=element_index,
            same_chain_indicator=same_chain_indicator,
            small_molecule_mask=small_molecule_mask,
        )
        pair = pair + self._embed_bond(bond_type_features)
        state = self._lookup(
            self.state_embedding,
            self.state_element_embedding,
            token_index,
            element_index,
            small_molecule_mask,
        )
        return latent_msa, extra_msa, pair, state


class RosettaFoldAARelativePositionEmbedding(nn.Module):
    r"""Add relative sequence and atom-bond positional encodings to pair features."""

    def __init__(
        self,
        pair_size: int,
        *,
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
        self.use_same_chain = use_same_chain
        if use_same_chain:
            self.chain_embedding = nn.Embedding(2, pair_size)
        self.enable_same_chain = enable_same_chain

    def forward(
        self,
        masked_token_index: Tensor,
        residue_index: Tensor,
        bond_type_features: Tensor,
        bond_distance_matrix: Tensor,
        same_chain_indicator: Tensor | None = None,
        small_molecule_mask: Tensor | None = None,
    ) -> Tensor:
        if small_molecule_mask is None:
            small_molecule_mask = _token_atom_mask(masked_token_index)
        residue_distances, atom_distances = _relative_position_distances(
            residue_index,
            bond_type_features,
            bond_distance_matrix,
            small_molecule_mask,
            min_residue_position=self.min_position,
            max_residue_position=self.max_position,
            max_atom_position=self.max_atom_position,
            dtype=self.residue_embedding.weight.dtype,
        )
        residue_bins_grid = torch.arange(self.min_position, self.max_position + 1, device=masked_token_index.device)
        atom_bins_grid = torch.arange(0, self.max_atom_position + 1, device=masked_token_index.device)
        if isinstance(residue_distances, NestedTensor):
            pair_ref = cast(NestedTensor, bond_type_features)
            residue_encoded = pair_ref.packed_with_static_tail(
                self.residue_embedding(torch.bucketize(residue_distances.values(), residue_bins_grid).long())
            )
            atom_encoded = pair_ref.packed_with_static_tail(
                self.atom_embedding(torch.bucketize(atom_distances.values(), atom_bins_grid).long())
            )
            out = residue_encoded + atom_encoded
            if self.use_same_chain and same_chain_indicator is not None:
                same = (
                    same_chain_indicator.values().long()
                    if isinstance(same_chain_indicator, NestedTensor)
                    else same_chain_indicator.long()
                )
                chain = pair_ref.packed_with_static_tail(self.chain_embedding(same))
                out = out + (chain if self.enable_same_chain else chain * 0)
            return out
        residue_bins = torch.bucketize(residue_distances, residue_bins_grid).long()
        atom_bins = torch.bucketize(atom_distances, atom_bins_grid).long()
        out = self.residue_embedding(residue_bins) + self.atom_embedding(atom_bins)
        if self.use_same_chain and same_chain_indicator is not None:
            chain = self.chain_embedding(same_chain_indicator.long())
            out = out + (chain if self.enable_same_chain else chain * 0)
        return out


class RosettaFoldAARecycling(nn.Module):
    r"""Recycle the MSA and pair tracks from the previous cycle."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 32,
        radial_size: int = 64,
    ) -> None:
        super().__init__()
        del state_size
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.distance_projection = nn.Linear(radial_size, pair_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        torsion_features: Tensor,
        recycle_coordinate_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Return normalized MSA and pair features updated from the previous coordinates."""
        del torsion_features
        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair)
        cas = backbone_coordinates[:, :, 1]
        if isinstance(cas, NestedTensor):
            ca_distances = _uniform_radial_basis(pairwise_distance(cas))
        else:
            batch, length = cas.shape[:2]
            ca_distances = _uniform_radial_basis(pairwise_distance(cas)).reshape(batch, length, length, -1)
        if recycle_coordinate_mask is not None:
            ca_distances = recycle_coordinate_mask[..., None].to(dtype=ca_distances.dtype) * ca_distances
        pair = pair + self.distance_projection(ca_distances)
        return msa, pair, state


class RosettaFoldAAAllTrackRecycling(nn.Module):
    r"""Recycle MSA, pair, state, and side-chain torsion features."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 32,
        radial_size: int = 64,
    ) -> None:
        super().__init__()
        torsion_channels = 2 * NTOTALDOFS
        self.state_norm = LayerNorm(state_size)
        self.distance_projection = nn.Linear(radial_size + state_size * 2, pair_size)
        self.pair_norm = LayerNorm(pair_size)
        self.torsion_projection = nn.Linear(torsion_channels, msa_size)
        self.msa_norm = LayerNorm(msa_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        torsion_features: Tensor,
        recycle_coordinate_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        r"""Return recycled MSA, pair, and state features."""
        state = self.state_norm(state)
        ca_or_p = backbone_coordinates[:, :, 1].contiguous()
        distance = _uniform_radial_basis(pairwise_distance(ca_or_p))
        if recycle_coordinate_mask is not None:
            distance = recycle_coordinate_mask[..., None].to(dtype=distance.dtype) * distance
        left = _expand_to_reference(state.unsqueeze(2), distance)
        right = _expand_to_reference(state.unsqueeze(1), distance)
        distance = torch.cat((distance, left, right), dim=-1)
        distance = self.distance_projection(distance)
        pair = distance + self.pair_norm(pair)
        torsion_channels = 2 * NTOTALDOFS
        if isinstance(torsion_features, NestedTensor):
            flat_torsions = torsion_features.flatten(-2)
            torsion = self.torsion_projection(flat_torsions)
        else:
            batch = torsion_features.shape[0]
            torsion = self.torsion_projection(torsion_features.reshape(batch, -1, torsion_channels))
        msa = torsion + self.msa_norm(msa)
        return msa, pair, state


class RosettaFoldAATemplateEmbedding(nn.Module):
    r"""Embed and mix template pair, single, and torsion features into query features."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        template_1d_channels: int = 0,
        template_2d_channels: int = 68,
        template_torsion_channels: int = 0,
        pair_size: int = 128,
        state_size: int = 32,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        head_size: int = 16,
        dropout: float = 0.25,
        symmetrize_repeats: bool = False,
        repeat_length: int | None = None,
        symmetry_subsample_k: int | None = 1,
        symmetry_method: str = "mean",
        main_repeat_block: int | None = None,
        copy_main_repeat_template: bool = False,
        additional_template_1d_channels: int = 0,
    ) -> None:
        if template_1d_channels == 0:
            template_1d_channels = len(TOKENS) + 1
        if template_torsion_channels == 0:
            template_torsion_channels = 3 * NTOTALDOFS
        if copy_main_repeat_template:
            if not symmetrize_repeats:
                fail("value_invalid", RequestRef("copy_main_repeat_template", str(copy_main_repeat_template)))
            if main_repeat_block is None or main_repeat_block < 0:
                fail("value_invalid", RequestRef("main_repeat_block", str(main_repeat_block)), minimum=0)
            if repeat_length is None or repeat_length < 1:
                fail("value_invalid", RequestRef("repeat_length", str(repeat_length)), minimum=1)
        self.main_repeat_block = main_repeat_block
        self.symmetrize_repeats = symmetrize_repeats
        self.copy_main_repeat_template = copy_main_repeat_template
        self.repeat_length = repeat_length
        template_1d_channels += additional_template_1d_channels
        super().__init__()
        self.gradient_checkpointing = False
        self.template_pair_projection = nn.Linear(template_1d_channels * 2 + template_2d_channels, template_size)
        self.template_pair_stack = RosettaFoldAATemplatePairStack(
            num_blocks=num_blocks,
            template_size=template_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
            template_1d_channels=template_1d_channels,
            state_size=state_size,
            dropout=dropout,
            symmetrize_repeats=symmetrize_repeats,
            repeat_length=repeat_length,
            symmetry_subsample_k=symmetry_subsample_k,
            symmetry_method=symmetry_method,
        )
        self.template_1d_projection = nn.Linear(template_1d_channels + template_torsion_channels, template_size)
        self.single_projection = nn.Linear(template_size, template_size)
        self.state_attention = RosettaFoldAAAttention(
            state_size, template_size, num_attention_heads, head_size, state_size
        )
        self.pair_attention = RosettaFoldAAAttention(
            pair_size, template_size, num_attention_heads, head_size, pair_size
        )

    def _template_pair_features(self, template_1d_features: Tensor, template_2d_features: Tensor) -> Tensor:
        pair_zero = torch.zeros_like(template_2d_features[..., :1])
        left = template_1d_features.unsqueeze(3) + pair_zero
        right = template_1d_features.unsqueeze(2) + pair_zero
        template = torch.cat((template_2d_features, left, right), dim=-1)
        return self.template_pair_projection(template)

    def _template_radial_basis(self, template_coordinates: Tensor, template_pair_mask: Tensor) -> Tensor:
        return _uniform_radial_basis(pairwise_distance(template_coordinates)) * template_pair_mask[..., None]

    def forward(
        self,
        template_1d_features: Tensor,
        template_2d_features: Tensor,
        template_torsion_features: Tensor,
        template_coordinates: Tensor,
        template_pair_mask: Tensor,
        pair: Tensor,
        state: Tensor,
    ) -> tuple[Tensor, Tensor]:
        nested = isinstance(template_1d_features, NestedTensor)
        template = self._template_pair_features(template_1d_features, template_2d_features)
        template_radial_basis = self._template_radial_basis(template_coordinates, template_pair_mask)
        template = self.template_pair_stack(template, template_radial_basis, template_1d_features)
        if self.copy_main_repeat_template:
            template = copy_main_repeat_2d(template, cast(int, self.repeat_length), cast(int, self.main_repeat_block))
        template_1d = self.single_projection(
            F.relu(self.template_1d_projection(torch.cat((template_1d_features, template_torsion_features), dim=-1)))
        )
        if self.copy_main_repeat_template:
            template_1d = copy_main_repeat_1d(
                template_1d, cast(int, self.repeat_length), cast(int, self.main_repeat_block)
            )
        if nested:
            state_query = state.unsqueeze(2)
            template_keys = template_1d.permute(0, 2, 1, 3)
            active = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            if active:
                out = self._gradient_checkpointing_func(
                    self.state_attention.__call__, state_query, template_keys, template_keys
                ).squeeze(2)
            else:
                out = self.state_attention(state_query, template_keys, template_keys).squeeze(2)
            state = state + out
            pair_query = pair.unsqueeze(3)
            template_values = template.permute(0, 2, 3, 1, 4)
            if active:
                out = self._gradient_checkpointing_func(
                    self.pair_attention.__call__, pair_query, template_values, template_values
                ).squeeze(3)
            else:
                out = self.pair_attention(pair_query, template_values, template_values).squeeze(3)
            pair = pair + out
            return pair, state
        batch, templates, length = template_1d_features.shape[:3]
        state = state.reshape(batch * length, 1, -1)
        template_1d = template_1d.permute(0, 2, 1, 3).reshape(batch * length, templates, -1)
        active = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if active:
            out = self._gradient_checkpointing_func(
                self.state_attention.__call__, state, template_1d, template_1d
            ).reshape(batch, length, -1)
        else:
            out = self.state_attention(state, template_1d, template_1d).reshape(batch, length, -1)
        state = state.reshape(batch, length, -1) + out
        pair = pair.reshape(batch * length * length, 1, -1)
        template_values = template.permute(0, 2, 3, 1, 4).reshape(batch * length * length, templates, -1)
        if active:
            out = self._gradient_checkpointing_func(
                self.pair_attention.__call__, pair, template_values, template_values
            ).reshape(batch, length, length, -1)
        else:
            out = self.pair_attention(pair, template_values, template_values).reshape(batch, length, length, -1)
        pair = pair.reshape(batch, length, length, -1) + out
        return pair, state


class RosettaFoldAATemplatePairStack(nn.Module):
    r"""Stack of template pair-update blocks with a final layer norm."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        head_size: int = 32,
        template_1d_channels: int = len(TOKENS) + 1,
        state_size: int = 32,
        dropout: float = 0.25,
        symmetrize_repeats: bool = False,
        repeat_length: int | None = None,
        symmetry_subsample_k: int | None = 1,
        symmetry_method: str | None = None,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.num_blocks = num_blocks
        self.single_projection = nn.Linear(template_1d_channels, state_size)
        self.blocks = nn.ModuleList(
            RosettaFoldAAPairUpdate(
                pair_size=template_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
                state_size=state_size,
                dropout=dropout,
                symmetrize_repeats=symmetrize_repeats,
                repeat_length=repeat_length,
                symmetry_subsample_k=symmetry_subsample_k,
                symmetry_method="mean" if symmetry_method is None else symmetry_method,
            )
            for _ in range(num_blocks)
        )
        self.output_norm = LayerNorm(template_size)

    def forward(
        self,
        templates: Tensor,
        radial_features: Tensor,
        template_1d_features: Tensor,
    ) -> Tensor:
        nested = isinstance(templates, NestedTensor)
        if nested:
            batch, templates_count = templates.shape[:2]
            flat_templates = templates.flatten(0, 1)
            flat_radial_basis = radial_features.flatten(0, 1)
            flat_single = template_1d_features.flatten(0, 1)
        else:
            batch, templates_count, length = templates.shape[:3]
            flat_templates = templates.reshape(batch * templates_count, length, length, -1)
            flat_radial_basis = radial_features.reshape(batch * templates_count, length, length, -1)
            flat_single = template_1d_features.reshape(batch * templates_count, length, -1)
        state = self.single_projection(flat_single)
        active = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if active:
                flat_templates = self._gradient_checkpointing_func(
                    block.__call__, flat_templates, flat_radial_basis, state, -1
                )
            else:
                flat_templates = block(flat_templates, flat_radial_basis, state, -1)
        out = self.output_norm(flat_templates)
        if nested:
            return out.unflatten(0, (batch, templates_count))
        return out.reshape(batch, templates_count, flat_templates.shape[1], flat_templates.shape[2], -1)


class RosettaFoldAABlock(nn.Module):
    r"""One combined MSA, pair, and structure update block."""

    _gradient_checkpointing_func: Callable[..., Any]

    def __init__(
        self,
        *,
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
        se3: dict[str, int] | None = None,
        extra_l0_features: int = 0,
        extra_l1_features: int = 0,
        use_same_chain: bool = False,
        enable_same_chain: bool = False,
        symmetrize_repeats: bool | None = None,
        repeat_length: int | None = None,
        symmetry_subsample_k: int | None = None,
        symmetry_method: str | None = None,
        fit: bool = False,
        translation_scale: float = 1.0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if se3 is None:
            se3 = RosettaFoldAASe3Config().to_kwargs()
        if msa_hidden_size is None:
            msa_hidden_size = hidden_size
        self.fit = fit
        self.translation_scale = translation_scale
        self.relative_position_embedding = RosettaFoldAARelativePositionEmbedding(
            radial_size,
            min_position=min_position,
            max_position=max_position,
            max_atom_position=max_atom_position,
            use_same_chain=use_same_chain,
            enable_same_chain=enable_same_chain,
        )
        self.msa_update = RosettaFoldAAMsaUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            radial_size=radial_size,
            num_attention_heads=num_msa_attention_heads,
            state_size=se3["output_scalar_size"],
            use_global_attention=use_global_attention,
            head_size=msa_hidden_size,
            dropout=dropout,
        )
        self.msa_to_pair = RosettaFoldAAMsaToPair(
            msa_size=msa_size,
            pair_size=pair_size,
            hidden_size=hidden_size // 2,
        )
        self.pair_update = RosettaFoldAAPairUpdate(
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
        self.structure_update = RosettaFoldAAStructureUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            radial_size=radial_size,
            state_size=se3["output_scalar_size"],
            se3=se3,
            dropout=dropout,
            extra_l0_features=extra_l0_features,
            extra_l1_features=extra_l1_features,
            backend=backend,
        )
        self.gradient_checkpointing = False

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        token_index: Tensor,
        symmetry_ids: Tensor | None,
        symmetry_subunit_map: Tensor | None,
        symmetry_rotations: Tensor | None,
        symmetry_metadata: Any,
        bond_type_features: Tensor,
        same_chain_indicator: Tensor | None,
        *,
        top_k: int = 0,
        rotation_mask: Tensor | None = None,
        small_molecule_mask: Tensor | None = None,
        atom_frame_indices: Tensor | None = None,
        extra_l0: Tensor | None = None,
        extra_l1: Tensor | None = None,
        use_atom_frames: bool = True,
        motif_mask: Tensor,
        bond_distance_matrix: Tensor,
        crop: int = -1,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor]:
        cas = backbone_coordinates[:, :, 1].contiguous()
        relative_position_mask = small_molecule_mask if small_molecule_mask is not None else rotation_mask
        radial_features = _uniform_radial_basis(pairwise_distance(cas)) + self.relative_position_embedding(
            token_index,
            residue_index,
            bond_type_features,
            bond_distance_matrix,
            same_chain_indicator,
            small_molecule_mask=relative_position_mask,
        )
        active = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if active:
            msa = self._gradient_checkpointing_func(self.msa_update.__call__, msa, pair, radial_features, state)
            pair = self._gradient_checkpointing_func(self.msa_to_pair.__call__, msa, pair)
            pair = self._gradient_checkpointing_func(self.pair_update.__call__, pair, radial_features, state, crop)
            backbone_coordinates, state, torsion_angles, frame_quaternions = self._gradient_checkpointing_func(
                self.structure_update.__call__,
                msa,
                pair,
                backbone_coordinates.detach(),
                state,
                residue_index,
                rotation_mask,
                bond_type_features,
                bond_distance_matrix,
                atom_frame_indices,
                motif_mask,
                extra_l0,
                extra_l1,
                use_atom_frames,
                top_k,
            )
        else:
            msa = self.msa_update(msa, pair, radial_features, state)
            pair = self.msa_to_pair(msa, pair)
            pair = self.pair_update(pair, radial_features, state, crop)
            backbone_coordinates, state, torsion_angles, frame_quaternions = self.structure_update(
                msa,
                pair,
                backbone_coordinates.detach(),
                state,
                residue_index,
                rotation_mask,
                bond_type_features,
                bond_distance_matrix,
                atom_frame_indices,
                motif_mask,
                extra_l0,
                extra_l1,
                use_atom_frames,
                top_k=top_k,
            )
        if (
            symmetry_subunit_map is not None
            and symmetry_subunit_map.shape[-1] > 1
            and symmetry_ids is not None
            and symmetry_rotations is not None
        ):
            backbone_coordinates, pair, symmetry_subunit_map = update_coordinate_symmetry_subunits(
                backbone_coordinates,
                pair,
                symmetry_ids,
                symmetry_subunit_map,
                symmetry_rotations,
                symmetry_metadata,
                self.fit,
                self.translation_scale,
            )
        return msa, pair, backbone_coordinates, state, torsion_angles, symmetry_subunit_map, frame_quaternions


class RosettaFoldAAMsaUpdate(nn.Module):
    r"""Update the MSA track with row/column attention biased by pair and state features."""

    def __init__(
        self,
        *,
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
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
        )
        self.column_attention: nn.Module
        if use_global_attention:
            self.column_attention = RosettaFoldAAGlobalColumnAttention(msa_size, num_attention_heads, head_size)
        else:
            self.column_attention = AxialMsaColumnAttention(msa_size, num_attention_heads, head_size)
        self.transition = AxialTransition(msa_size, 4, dropout=dropout)

    def forward(self, msa: Tensor, pair: Tensor, radial_features: Tensor, state: Tensor) -> Tensor:
        pair = self.pair_norm(pair)
        pair = pair + self.radial_projection(radial_features)
        state = self.state_projection(self.state_norm(state))
        if isinstance(msa, NestedTensor):
            msa = msa.to(dtype=state.dtype)
            msa = msa.clone()
            msa[:, 0] = msa[:, 0] + state
        else:
            batch, _, length = msa.shape[:3]
            state = state.reshape(batch, 1, length, -1)
            msa = msa.type_as(state)
            msa = msa.index_add(1, torch.tensor([0], device=state.device), state)
        msa = msa + self.row_dropout(self.row_attention(msa, pair))
        msa = msa + self.column_attention(msa)
        msa = msa + self.transition(msa)
        return msa


class RosettaFoldAAMsaToPair(nn.Module):
    r"""Update pair features from outer products of MSA representations."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        hidden_size: int = 16,
    ) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.left_projection = nn.Linear(msa_size, hidden_size)
        self.right_projection = nn.Linear(msa_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size * hidden_size, pair_size)

    def forward(self, msa: Tensor, pair: Tensor) -> Tensor:
        msa = self.msa_norm(msa)
        left = self.left_projection(msa)
        right = self.right_projection(msa)
        if isinstance(msa, NestedTensor):
            depths = msa.element_sizes(device=msa.device, dtype=right.dtype)[:, 0].clamp_min(1.0)
            batch_index = msa.packed_batch_indices(device=msa.device)
            scaled = right.values() / depths[batch_index].reshape((-1,) + (1,) * (right.values().ndim - 1))
            right = right.packed_with_static_tail(scaled)
        else:
            right = right / float(msa.shape[1])
        out = torch.einsum("bsli,bsmj->blmij", left, right).flatten(-2)
        return pair + self.output_projection(out)


class RosettaFoldAAPairUpdate(nn.Module):
    r"""Update pair features with state gating, triangle updates, and axial attention."""

    def __init__(
        self,
        *,
        pair_size: int = 128,
        num_attention_heads: int = 4,
        head_size: int = 32,
        state_hidden_size: int = 16,
        radial_size: int = 64,
        state_size: int = 32,
        dropout: float = 0.15,
        symmetrize_repeats: bool | None = False,
        repeat_length: int | None = None,
        symmetry_subsample_k: int | None = 1,
        symmetry_method: str | None = "max",
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if symmetrize_repeats:
            if repeat_length is None or repeat_length < 1:
                fail("value_invalid", RequestRef("repeat_length", str(repeat_length)), minimum=1)
            if symmetry_subsample_k is None or symmetry_subsample_k < 0:
                fail("value_invalid", RequestRef("symmetry_subsample_k", str(symmetry_subsample_k)), minimum=0)
        self.symmetrize_repeats = symmetrize_repeats
        self.repeat_length = repeat_length
        self.symmetry_subsample_k = symmetry_subsample_k
        self.symmetry_method = symmetry_method
        self.state_norm = LayerNorm(state_size, backend=backend)
        self.left_projection = nn.Linear(state_size, state_hidden_size)
        self.right_projection = nn.Linear(state_size, state_hidden_size)
        self.gate_projection = nn.Linear(state_hidden_size * state_hidden_size, pair_size)
        self.radial_projection = nn.Linear(radial_size, pair_size)
        self.triangle_multiplication_outgoing = LengthNormalizedTriangleMultiplication(
            pair_size, hidden_size=head_size, direction="outgoing", backend=backend
        )
        self.triangle_multiplication_incoming = LengthNormalizedTriangleMultiplication(
            pair_size, hidden_size=head_size, direction="incoming", backend=backend
        )
        self.row_dropout = AxialDropout(broadcast_dim=1, probability=dropout)
        self.column_dropout = AxialDropout(broadcast_dim=2, probability=dropout)
        self.row_attention = BiasedAxialAttention(
            pair_size, pair_size, num_attention_heads, head_size, is_row=True, backend=backend
        )
        self.column_attention = BiasedAxialAttention(
            pair_size, pair_size, num_attention_heads, head_size, is_row=False, backend=backend
        )
        self.transition = AxialTransition(pair_size, 2)

    def _apply_subblocks(
        self,
        operation: Callable[[Tensor, Tensor], Tensor],
        pair: Tensor,
        radial_features: Tensor,
        crop: int,
    ) -> Tensor:
        r"""Apply a pair operation on overlapping striped diagonal sub-blocks."""
        if isinstance(pair, NestedTensor):
            return operation(pair, radial_features)
        batch, length = pair.shape[:2]
        num_boxes = (length - 1) // (crop // 2) + 1
        indices = torch.triu_indices(num_boxes, num_boxes, 1, device=pair.device)
        num_crops = indices.shape[1]
        pair_new = torch.zeros((batch, length * length, pair.shape[-1]), device=pair.device, dtype=pair.dtype)
        count_new = torch.zeros((batch, length * length), device=pair.device, dtype=torch.int)
        for index in range(num_crops):
            offset_column = torch.clamp((1 + indices[1, index : (index + 1)]) * (crop // 2) - length, min=0)
            offset_new = torch.zeros_like(offset_column)
            mask = (offset_column > 0) * ((indices[0, index] + 1) == indices[1, index])
            offset_new[mask] = offset_column[mask]
            pair_index = torch.zeros((1, crop), dtype=torch.long, device=pair.device)
            pair_index[:, : (crop // 2)] = (
                torch.arange(crop // 2, dtype=torch.long, device=pair.device)
                + indices[0, index : (index + 1), None] * (crop // 2)
                - offset_new[:, None]
            )
            pair_index[:, (crop // 2) :] = (
                torch.arange(crop // 2, dtype=torch.long, device=pair.device)
                + indices[1, index : (index + 1), None] * (crop // 2)
                - offset_column[:, None]
            )
            row_index, column_index = pair_index[:, :, None], pair_index[:, None, :]
            pair_crop = pair[:, row_index, column_index, :].reshape(-1, crop, crop, pair.shape[-1])
            radial_crop = radial_features[:, row_index, column_index, :].reshape(
                -1, crop, crop, radial_features.shape[-1]
            )
            pair_crop = operation(pair_crop, radial_crop).to(pair.dtype)
            flat_indices = (row_index * length + column_index).flatten()
            pair_new.index_add_(1, flat_indices, pair_crop.reshape(batch, flat_indices.shape[0], pair.shape[-1]))
            count_new.index_add_(
                1, flat_indices, torch.ones((batch, flat_indices.shape[0]), device=pair.device, dtype=torch.int)
            )
        return pair + (pair_new / count_new[..., None]).reshape(batch, length, length, -1)

    def forward(self, pair: Tensor, radial_features: Tensor, state: Tensor, crop: int = -1) -> Tensor:
        radial_features = self.radial_projection(radial_features)
        state = self.state_norm(state)
        left = self.left_projection(state)
        right = self.right_projection(state)
        gate = torch.einsum("bli,bmj->blmij", left, right).flatten(-2)
        gate = torch.sigmoid(self.gate_projection(gate))
        radial_features = gate * radial_features
        length = pair.shape[-3]
        crop = 2 * (crop // 2)
        if not isinstance(pair, NestedTensor) and 0 < crop <= length:
            pair = self._apply_subblocks(
                lambda x, _: self.row_dropout(self.triangle_multiplication_outgoing(x)),
                pair,
                radial_features,
                crop,
            )
            pair = self._apply_subblocks(
                lambda x, _: self.row_dropout(self.triangle_multiplication_incoming(x)),
                pair,
                radial_features,
                crop,
            )
            pair = self._apply_subblocks(
                lambda x, y: self.row_dropout(self.row_attention(x, y)), pair, radial_features, crop
            )
            pair = self._apply_subblocks(
                lambda x, y: self.column_dropout(self.column_attention(x, y)), pair, radial_features, crop
            )
            residue_stride = max(16384 // length, 1)
            for index in range((length - 1) // residue_stride + 1):
                start, end = index * residue_stride, min((index + 1) * residue_stride, length)
                pair[:, start:end] = pair[:, start:end] + self.transition(pair[:, start:end])
        else:
            pair = pair + self.row_dropout(self.triangle_multiplication_outgoing(pair))
            pair = pair + self.row_dropout(self.triangle_multiplication_incoming(pair))
            pair = pair + self.row_dropout(self.row_attention(pair, radial_features))
            pair = pair + self.column_dropout(self.column_attention(pair, radial_features))
            pair = pair + self.transition(pair)
        if self.symmetrize_repeats:
            pair = apply_pair_symmetry(
                pair,
                method=self.symmetry_method or "mean",
                repeat_length=cast(int, self.repeat_length),
                neighbor_count=cast(int, self.symmetry_subsample_k),
            )
        return pair


class RosettaFoldAAStructureUpdate(nn.Module):
    r"""Update backbone frames and side-chain torsions with an SE(3) transformer."""

    def __init__(
        self,
        *,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 16,
        radial_size: int = 64,
        se3: dict[str, int] | None = None,
        extra_l0_features: int = 0,
        extra_l1_features: int = 0,
        dropout: float = 0.1,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if se3 is None:
            se3 = RosettaFoldAASe3Config().to_kwargs()
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.state_norm = LayerNorm(state_size)
        self.node_projection = nn.Linear(msa_size + state_size, se3["input_scalar_size"])
        self.node_transition = AxialTransition(se3["input_scalar_size"], 2, dropout=dropout)
        self.node_norm = LayerNorm(se3["input_scalar_size"])
        self.edge_projection = nn.Linear(pair_size + radial_size + 1, se3["edge_size"])
        self.edge_transition = AxialTransition(se3["edge_size"], 2, dropout=dropout)
        self.edge_norm = LayerNorm(se3["edge_size"])
        se3_arguments: dict[str, Any] = dict(se3)
        se3_arguments["input_scalar_size"] += extra_l0_features
        se3_arguments["input_vector_size"] += extra_l1_features
        self.se3_transformer = Se3Transformer(**se3_arguments, backend=backend)
        self.torsion_head = RosettaFoldAASidechainHead(
            msa_size=msa_size,
            state_size=se3["output_scalar_size"],
            dropout=dropout,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        rotation_mask: Tensor,
        bond_type_features: Tensor,
        bond_distance_matrix: Tensor,
        atom_frame_indices: Tensor,
        motif_mask: Tensor,
        extra_l0: Tensor | None = None,
        extra_l1: Tensor | None = None,
        use_atom_frames: bool = True,
        top_k: int = 128,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Update frames and torsions with autocast disabled for rigid-frame math."""
        with torch.autocast(device_type=msa.device.type, enabled=False):
            return self._forward_impl(
                msa,
                pair,
                backbone_coordinates,
                state,
                residue_index,
                rotation_mask,
                bond_type_features,
                bond_distance_matrix,
                atom_frame_indices,
                motif_mask,
                extra_l0,
                extra_l1,
                use_atom_frames,
                top_k,
            )

    def _forward_impl(
        self,
        msa: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        rotation_mask: Tensor,
        bond_type_features: Tensor,
        bond_distance_matrix: Tensor,
        atom_frame_indices: Tensor,
        motif_mask: Tensor,
        extra_l0: Tensor | None = None,
        extra_l1: Tensor | None = None,
        use_atom_frames: bool = True,
        top_k: int = 128,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        nested = isinstance(msa, NestedTensor)
        if not nested:
            batch, _, length = msa.shape[:3]
            query_msa = self.msa_norm(msa[:, 0])
            pair = self.pair_norm(pair)
            state = self.state_norm(state)
            node = torch.cat((query_msa, state), dim=-1)
            node = self.node_projection(node)
            node = node + self.node_transition(node)
            node = self.node_norm(node)
            neighbor = _sequence_separation_protein_small_molecule(
                residue_index, bond_type_features, bond_distance_matrix, rotation_mask, dtype=pair.dtype
            )
            cas = backbone_coordinates[:, :, 1].contiguous()
            radial_features = _uniform_radial_basis(pairwise_distance(cas))
            edge = torch.cat((pair, radial_features, neighbor), dim=-1)
            edge = self.edge_projection(edge)
            edge = edge + self.edge_transition(edge)
            edge = self.edge_norm(edge)
            graph, edge_feats = (
                _make_topk_graph(backbone_coordinates[:, :, 1, :], edge, residue_index, top_k=top_k)
                if top_k > 0
                else make_full_graph(backbone_coordinates[:, :, 1, :], edge, residue_index)
            )
            l1_features = _l1_features(
                backbone_coordinates, rotation_mask, atom_frame_indices, use_atom_frames=use_atom_frames
            )
            if extra_l1 is not None:
                l1_features = torch.cat((l1_features, extra_l1), dim=1)
            node_flat = node.reshape(batch * length, -1)
            if extra_l0 is not None:
                node_flat = torch.cat((node_flat, extra_l0), dim=-1)
            shift = self.se3_transformer(graph, node_flat.unsqueeze(-1), l1_features, edge_feats)
            state = shift["0"].reshape(batch, length, -1)
            offset = shift["1"].reshape(batch, length, 2, 3)
            motif_mask = motif_mask if motif_mask.ndim == 2 else motif_mask.reshape(1, length).expand(batch, length)
            offset = offset.masked_fill(motif_mask[:, :, None, None], 0.0)
            translation = offset[:, :, 0, :] / 10.0
            rotation = offset[:, :, 1, :] / 100.0
            q_norm = torch.sqrt(1 + torch.sum(rotation * rotation, dim=-1))
            q_a, q_b, q_c, q_d = (
                1 / q_norm,
                rotation[:, :, 0] / q_norm,
                rotation[:, :, 1] / q_norm,
                rotation[:, :, 2] / q_norm,
            )
            vectors = backbone_coordinates - backbone_coordinates[:, :, 1:2, :]
            rotation_matrix = torch.zeros(
                (batch, length, 3, 3), device=backbone_coordinates.device, dtype=backbone_coordinates.dtype
            )
            rotation_matrix[:, :, 0, 0] = q_a * q_a + q_b * q_b - q_c * q_c - q_d * q_d
            rotation_matrix[:, :, 0, 1] = 2 * q_b * q_c - 2 * q_a * q_d
            rotation_matrix[:, :, 0, 2] = 2 * q_b * q_d + 2 * q_a * q_c
            rotation_matrix[:, :, 1, 0] = 2 * q_b * q_c + 2 * q_a * q_d
            rotation_matrix[:, :, 1, 1] = q_a * q_a - q_b * q_b + q_c * q_c - q_d * q_d
            rotation_matrix[:, :, 1, 2] = 2 * q_c * q_d - 2 * q_a * q_b
            rotation_matrix[:, :, 2, 0] = 2 * q_b * q_d - 2 * q_a * q_c
            rotation_matrix[:, :, 2, 1] = 2 * q_c * q_d + 2 * q_a * q_b
            rotation_matrix[:, :, 2, 2] = q_a * q_a - q_b * q_b - q_c * q_c + q_d * q_d
            eye = torch.eye(3, device=rotation_matrix.device, dtype=rotation_matrix.dtype).expand(batch, length, 3, 3)
            rotation_matrix = torch.where(rotation_mask.reshape(batch, length, 1, 1), eye, rotation_matrix)
            backbone_coordinates = (
                torch.einsum("blij,blaj->blai", rotation_matrix, vectors)
                + backbone_coordinates[:, :, 1:2, :]
                + translation[:, :, None, :]
            )
            torsion_angles = self.torsion_head(msa[:, 0], state)
            return backbone_coordinates, state, torsion_angles, torch.stack([q_a, q_b, q_c, q_d], dim=2)

        query_msa = self.msa_norm(msa[:, 0])
        pair = self.pair_norm(pair)
        state = self.state_norm(state)
        node = torch.cat((query_msa, state), dim=-1)
        node = self.node_projection(node)
        node = node + self.node_transition(node)
        node = self.node_norm(node)
        neighbor = _sequence_separation_protein_small_molecule(
            residue_index, bond_type_features, bond_distance_matrix, rotation_mask, dtype=pair.dtype
        )
        cas = backbone_coordinates[:, :, 1].contiguous()
        radial_features = _uniform_radial_basis(pairwise_distance(cas))
        edge = torch.cat((pair, radial_features, neighbor), dim=-1)
        edge = self.edge_projection(edge)
        edge = edge + self.edge_transition(edge)
        edge = self.edge_norm(edge)
        graph, edge_feats = (
            _make_topk_graph(backbone_coordinates[:, :, 1, :], edge, residue_index, top_k=top_k)
            if top_k > 0
            else make_full_graph(backbone_coordinates[:, :, 1, :], edge, residue_index)
        )
        l1_features = _l1_features(
            backbone_coordinates, rotation_mask, atom_frame_indices, use_atom_frames=use_atom_frames
        )
        if extra_l1 is not None:
            l1_features = torch.cat((l1_features, extra_l1), dim=1)
        node_flat = node.values()
        if extra_l0 is not None:
            node_flat = torch.cat((node_flat, extra_l0), dim=-1)
        shift = self.se3_transformer(graph, node_flat.unsqueeze(-1), l1_features, edge_feats)
        total_tokens = backbone_coordinates.values().shape[0]
        nested_state = cast(NestedTensor, state)
        state = nested_state.packed_with_static_tail(shift["0"].reshape(total_tokens, -1))
        backbone_values = backbone_coordinates.values()
        offset_values = shift["1"].reshape(total_tokens, 2, 3)
        motif_values = motif_mask.values().bool() if isinstance(motif_mask, NestedTensor) else motif_mask.bool()
        offset_values = offset_values.masked_fill(motif_values[:, None, None], 0.0)
        translation = offset_values[:, 0, :] / 10.0
        rotation = offset_values[:, 1, :] / 100.0
        q_norm = torch.sqrt(1 + torch.sum(rotation * rotation, dim=-1))
        q_a, q_b, q_c, q_d = (
            1 / q_norm,
            rotation[:, 0] / q_norm,
            rotation[:, 1] / q_norm,
            rotation[:, 2] / q_norm,
        )
        rotation_matrix = torch.zeros((total_tokens, 3, 3), device=backbone_values.device, dtype=backbone_values.dtype)
        rotation_matrix[:, 0, 0] = q_a * q_a + q_b * q_b - q_c * q_c - q_d * q_d
        rotation_matrix[:, 0, 1] = 2 * q_b * q_c - 2 * q_a * q_d
        rotation_matrix[:, 0, 2] = 2 * q_b * q_d + 2 * q_a * q_c
        rotation_matrix[:, 1, 0] = 2 * q_b * q_c + 2 * q_a * q_d
        rotation_matrix[:, 1, 1] = q_a * q_a - q_b * q_b + q_c * q_c - q_d * q_d
        rotation_matrix[:, 1, 2] = 2 * q_c * q_d - 2 * q_a * q_b
        rotation_matrix[:, 2, 0] = 2 * q_b * q_d - 2 * q_a * q_c
        rotation_matrix[:, 2, 1] = 2 * q_c * q_d + 2 * q_a * q_b
        rotation_matrix[:, 2, 2] = q_a * q_a - q_b * q_b - q_c * q_c + q_d * q_d
        rotation_values = rotation_mask.values().bool()
        eye = torch.eye(3, device=rotation_matrix.device, dtype=rotation_matrix.dtype).expand(total_tokens, 3, 3)
        rotation_matrix = torch.where(rotation_values[:, None, None], eye, rotation_matrix)
        vectors = backbone_values - backbone_values[:, 1:2, :]
        new_values = (
            torch.einsum("tij,taj->tai", rotation_matrix, vectors)
            + backbone_values[:, 1:2, :]
            + translation[:, None, :]
        )
        nested_backbone = cast(NestedTensor, backbone_coordinates)
        backbone_coordinates = nested_backbone.packed_with_static_tail(new_values)
        torsion_angles = self.torsion_head(msa[:, 0], state)
        quaternions = nested_backbone.packed_with_static_tail(torch.stack((q_a, q_b, q_c, q_d), dim=-1))
        return backbone_coordinates, state, torsion_angles, quaternions


class RosettaFoldAAGlobalColumnAttention(AxialMsaColumnGlobalAttention):
    r"""Global MSA column attention with a packed nested fallback."""

    def forward(self, msa: Tensor, chunk_size: int = -1) -> Tensor:
        r"""Return global column attention with per-item softmax over ragged MSA rows."""
        if not isinstance(msa, NestedTensor):
            return super().forward(msa, chunk_size)
        del chunk_size
        values = msa.values()
        device = values.device
        sizes = msa.element_sizes(device=device, dtype=torch.long)
        num_rows, token_length = sizes[:, 0], sizes[:, 1]
        batch_count = int(num_rows.numel())
        cell_counts = num_rows * token_length
        cell_offsets = torch.cat((torch.zeros(1, device=device, dtype=torch.long), cell_counts.cumsum(0)[:-1]))
        token_offsets = torch.cat((torch.zeros(1, device=device, dtype=torch.long), token_length.cumsum(0)[:-1]))
        total_tokens = int(token_length.sum().item())
        total_cells = int(cell_counts.sum().item())
        batch_index = msa.packed_batch_indices(device=device).to(dtype=torch.long)
        if batch_index.numel() != total_cells:
            batch_index = torch.repeat_interleave(torch.arange(batch_count, device=device), cell_counts)
        local_cell = torch.arange(total_cells, device=device) - cell_offsets[batch_index]
        local_token = torch.remainder(local_cell, token_length[batch_index].clamp_min(1))
        token_index = token_offsets[batch_index] + local_token
        normalized = self.msa_norm(msa)
        query = self.query_projection(normalized)  # (..., h * dim)
        key = self.key_projection(normalized)  # (..., dim)
        value = self.value_projection(normalized)  # (..., dim)
        gate = torch.sigmoid(self.gate_projection(normalized))
        q_sum = torch.zeros((total_tokens, self.num_attention_heads * self.head_size), device=device, dtype=query.dtype)
        q_sum = q_sum.index_add(0, token_index, query.values())
        token_counts = torch.zeros((total_tokens,), device=device, dtype=query.dtype)
        token_counts = token_counts.index_add(
            0, token_index, torch.ones((total_cells,), device=device, dtype=query.dtype)
        ).clamp_min(1.0)
        q_mean = q_sum / token_counts.unsqueeze(1)
        q_mean = q_mean.reshape(total_tokens, self.num_attention_heads, self.head_size) * self.scaling
        key_values = key.values()
        value_values = value.values()
        q_cell = q_mean[token_index]
        attn = torch.einsum("chd,cd->ch", q_cell, key_values)
        token_index_heads = token_index[:, None].expand(-1, self.num_attention_heads)
        neg_inf = torch.full((total_tokens, self.num_attention_heads), float("-inf"), device=device, dtype=attn.dtype)
        maximum = neg_inf.scatter_reduce(0, token_index_heads, attn, reduce="amax", include_self=True)
        weights = torch.exp(attn - maximum[token_index])
        denominator = torch.zeros((total_tokens, self.num_attention_heads), device=device, dtype=attn.dtype)
        denominator = denominator.scatter_add_(0, token_index_heads, weights)
        weights = weights / denominator[token_index].clamp_min(1e-30)
        weighted = weights.unsqueeze(-1) * value_values[:, None, :]
        per_token = torch.zeros(
            (total_tokens, self.num_attention_heads, self.head_size), device=device, dtype=weighted.dtype
        )
        per_token = per_token.scatter_add_(
            0, token_index[:, None, None].expand(-1, self.num_attention_heads, self.head_size), weighted
        )
        repeated = per_token.reshape(total_tokens, self.num_attention_heads * self.head_size)[token_index]
        result = self.output_projection(gate.values() * repeated)
        return msa.packed_with_static_tail(result)


class RosettaFoldAAAttention(Attention):
    r"""Shared attention with a native ellipsis fallback for ragged nested batches."""

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        chunk_size: int = -1,
    ) -> Tensor:
        del chunk_size
        if not isinstance(query, NestedTensor):
            return super().forward(query, key, value)
        query_projected = (
            self.query_projection(query).unflatten(-1, (self.num_attention_heads, self.head_size)) * self.scaling
        )
        key_projected = self.key_projection(key).unflatten(-1, (self.num_attention_heads, self.head_size))
        value_projected = self.value_projection(value).unflatten(-1, (self.num_attention_heads, self.head_size))
        attention = torch.softmax(
            torch.einsum("...qhd,...khd->...hqk", query_projected, key_projected),
            dim=-1,
        )
        out = torch.einsum("...hqk,...khd->...qhd", attention, value_projected).flatten(-2)
        return self.output_projection(out)


class RosettaFoldAACoordinateConverter(nn.Module):
    r"""Convert backbone frames and torsion angles into all-atom coordinate frames."""

    torsion_indices: Tensor
    torsion_can_flip: Tensor
    ref_angles: Tensor
    base_indices: Tensor
    RTs_in_base_frame: Tensor
    xyzs_in_base_frame: Tensor

    def __init__(self) -> None:
        super().__init__()
        profile = ChemistryProfile.ALL_ATOM_CIF_TRP
        chemistry = get_chem_data(profile)
        rows = torch.tensor(canonical_chemistry_rows(profile), dtype=torch.long, device="cpu")
        self._profile = profile
        self.register_buffer("torsion_indices", chemistry.torsion_indices[rows].clone(), persistent=False)
        self.register_buffer(
            "torsion_can_flip", chemistry.torsion_can_flip[rows].to(torch.int32).clone(), persistent=False
        )
        self.register_buffer("ref_angles", chemistry.reference_angles[rows].clone(), persistent=False)
        self.register_buffer("base_indices", chemistry.base_indices[rows].clone(), persistent=False)
        self.register_buffer("RTs_in_base_frame", chemistry.RTs_by_torsion[rows].clone(), persistent=False)
        self.register_buffer("xyzs_in_base_frame", chemistry.xyzs_in_base_frame[rows].clone(), persistent=False)

    def compute_all_atom(self, seq: Tensor, xyz: Tensor, alphas: Tensor) -> tuple[Tensor, Tensor]:
        r"""Compute torsional frames and all-atom coordinates for each residue/token."""
        batch_size, num_tokens = xyz.shape[:2]
        is_nucleic = is_nucleic_token(seq)
        rotations, translations = rigid_from_3_points(xyz[..., 0, :], xyz[..., 1, :], xyz[..., 2, :], is_nucleic)
        frame_0 = torch.eye(4, device=rotations.device, dtype=rotations.dtype).repeat(batch_size, num_tokens, 1, 1)
        frame_0[:, :, :3, :3] = rotations
        frame_0[:, :, :3, 3] = translations

        def rt(prefix: Tensor, index: int) -> Tensor:
            alpha = index + 3 if index >= 9 else index
            return torch.einsum(
                "brij,brjk,brkl->bril",
                prefix,
                self.RTs_in_base_frame[seq, index, :],
                make_rotation_x(alphas[:, :, alpha, :]),
            )

        frame_1 = rt(frame_0, 0)
        frame_2 = rt(frame_0, 1)
        frame_3 = rt(frame_0, 2)

        basexyzs = self.xyzs_in_base_frame[seq]
        backbone_nc_midpoint = 0.5 * (basexyzs[:, :, 2, :3] + basexyzs[:, :, 0, :3])
        ca_position = basexyzs[:, :, 1, :3]
        cb_position = basexyzs[:, :, 4, :3]
        cb_rotation_axis_1 = torch.cross(cb_position - ca_position, backbone_nc_midpoint - ca_position, dim=-1)
        cb_rotation_axis_1 = cb_rotation_axis_1 / (torch.linalg.norm(cb_rotation_axis_1, dim=-1, keepdim=True) + 1e-8)
        nc_vector = basexyzs[:, :, 2, :3] - basexyzs[:, :, 0, :3]
        nc_perp_vector = nc_vector - (
            torch.sum(nc_vector * backbone_nc_midpoint, dim=-1, keepdim=True)
            / torch.sum(backbone_nc_midpoint * backbone_nc_midpoint, dim=-1, keepdim=True)
            * backbone_nc_midpoint
        )
        cb_rotation_axis_2 = torch.cross(cb_position - ca_position, nc_perp_vector, dim=-1)
        cb_rotation_axis_2 = cb_rotation_axis_2 / (torch.linalg.norm(cb_rotation_axis_2, dim=-1, keepdim=True) + 1e-8)
        cb_rotation_1 = make_axis_rotation(alphas[:, :, 7, :], cb_rotation_axis_1)
        cb_rotation_2 = make_axis_rotation(alphas[:, :, 8, :], cb_rotation_axis_2)
        frame_8 = torch.einsum("brij,brjk,brkl->bril", frame_0, cb_rotation_1, cb_rotation_2)

        frame_4 = torch.einsum(
            "brij,brjk,brkl,brlm->brim",
            frame_8,
            self.RTs_in_base_frame[seq, 3, :],
            make_rotation_x(alphas[:, :, 3, :]),
            make_rotation_z(alphas[:, :, 9, :]),
        )
        frame_5 = rt(frame_4, 4)
        frame_6 = rt(frame_5, 5)
        frame_7 = rt(frame_6, 6)

        if not get_chem_data(self._profile).params.use_phospate_frames_for_NA:
            frame_14 = rt(frame_0, 14)
            frame_15 = rt(frame_0, 15)
            frame_16 = rt(frame_0, 16)
            frame_13 = rt(frame_14, 13)
            frame_12 = rt(frame_13, 12)
            frame_11 = rt(frame_12, 11)
            frame_10 = rt(frame_11, 10)
            frame_9 = rt(frame_10, 9)
        else:
            frame_9 = rt(frame_0, 9)
            frame_10 = rt(frame_9, 10)
            frame_11 = rt(frame_10, 11)
            frame_12 = rt(frame_11, 12)
            frame_13 = rt(frame_11, 13)
            frame_14 = rt(frame_13, 14)
            frame_15 = rt(frame_14, 15)
            frame_16 = rt(frame_14, 16)

        frames = torch.stack(
            (
                frame_0,
                frame_1,
                frame_2,
                frame_3,
                frame_4,
                frame_5,
                frame_6,
                frame_7,
                frame_8,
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
        indices = self.base_indices[seq][..., None, None].repeat(1, 1, 1, 4, 4)
        xyzs = torch.einsum("brtij,brtj->brti", frames.gather(2, indices), basexyzs)
        return frames, xyzs[..., :3]

    def get_tor_mask(self, seq: Tensor, mask_in: Tensor | None = None) -> Tensor:
        return torsion_mask(self.torsion_indices[seq], mask_in)

    def get_torsions(
        self, xyz_in: Tensor, seq: Tensor, mask_in: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch_size, num_tokens = xyz_in.shape[:2]
        torsion_mask = self.get_tor_mask(seq, mask_in)
        coordinate_values = idealize_reference_frame(seq, xyz_in, canonical_tokens=True)
        ts = self.torsion_indices[seq]
        batch_indices = torch.arange(batch_size, device=xyz_in.device)[:, None, None, None]
        xs = torch.arange(num_tokens, device=xyz_in.device)[None, :, None, None] - (ts < 0) * 1
        ys = torch.abs(ts)
        xyzs_bytor = coordinate_values[batch_indices, xs, ys, :]
        torsions = torch.zeros(
            (batch_size, num_tokens, get_chem_data(self._profile).NTOTALDOFS, 2),
            device=xyz_in.device,
            dtype=coordinate_values.dtype,
        )
        torsions[..., :7, :] = dihedral_features(
            xyzs_bytor[..., :7, 0, :],
            xyzs_bytor[..., :7, 1, :],
            xyzs_bytor[..., :7, 2, :],
            xyzs_bytor[..., :7, 3, :],
        )
        torsions[:, :, 2, :] = -1 * torsions[:, :, 2, :]
        torsions[..., 10:, :] = dihedral_features(
            xyzs_bytor[..., 10:, 0, :],
            xyzs_bytor[..., 10:, 1, :],
            xyzs_bytor[..., 10:, 2, :],
            xyzs_bytor[..., 10:, 3, :],
        )
        NC = 0.5 * (coordinate_values[:, :, 0, :3] + coordinate_values[:, :, 2, :3])
        CA = coordinate_values[:, :, 1, :3]
        CB = coordinate_values[:, :, 4, :3]
        t = angle_features(CB - CA, NC - CA)
        t0 = self.ref_angles[seq][..., 0, :]
        torsions[:, :, 7, :] = torch.stack(
            (torch.sum(t * t0, dim=-1), t[..., 0] * t0[..., 1] - t[..., 1] * t0[..., 0]), dim=-1
        )
        NCCA = NC - CA
        nc_vector = coordinate_values[:, :, 2, :3] - coordinate_values[:, :, 0, :3]
        nc_perp_vector = nc_vector - (
            torch.sum(nc_vector * NCCA, dim=-1, keepdim=True) / torch.sum(NCCA * NCCA, dim=-1, keepdim=True) * NCCA
        )
        t = angle_features(CB - CA, nc_perp_vector)
        t0 = self.ref_angles[seq][..., 1, :]
        torsions[:, :, 8, :] = torch.stack(
            (torch.sum(t * t0, dim=-1), t[..., 0] * t0[..., 1] - t[..., 1] * t0[..., 0]), dim=-1
        )
        CG = coordinate_values[:, :, 5, :3]
        t = angle_features(CG - CB, CA - CB)
        t0 = self.ref_angles[seq][..., 2, :]
        torsions[:, :, 9, :] = torch.stack(
            (torch.sum(t * t0, dim=-1), t[..., 0] * t0[..., 1] - t[..., 1] * t0[..., 0]), dim=-1
        )
        mask0 = torch.isnan(torsions[..., 0]).nonzero()
        mask1 = torch.isnan(torsions[..., 1]).nonzero()
        torsions[mask0[:, 0], mask0[:, 1], mask0[:, 2], 0] = 1.0
        torsions[mask1[:, 0], mask1[:, 1], mask1[:, 2], 1] = 0.0
        torsions_alt = torsions.clone()
        torsions_alt[self.torsion_can_flip[seq, :].to(torch.bool)] *= -1
        torsion_planar = torch.zeros(
            (batch_size, num_tokens, get_chem_data(self._profile).NTOTALDOFS),
            dtype=torch.bool,
            device=xyz_in.device,
        )
        torsion_planar[:, :, 5] = seq == TOKEN_INDEX["Y"]
        return torsions, torsions_alt, torsion_mask, torsion_planar


class RosettaFoldAADistogramHead(nn.Module):
    r"""Predict distogram, omega, theta, and phi logits from pair features."""

    def __init__(
        self,
        pair_size: int,
        *,
        num_distance_bins: int = 61,
        num_omega_bins: int = 37,
        num_theta_bins: int = 37,
        num_phi_bins: int = 19,
    ) -> None:
        super().__init__()
        self.num_distance_bins = num_distance_bins
        self.num_omega_bins = num_omega_bins
        self.num_theta_bins = num_theta_bins
        self.num_phi_bins = num_phi_bins
        self.asymmetric_projection = nn.Linear(pair_size, self.num_theta_bins + self.num_phi_bins)
        self.symmetric_projection = nn.Linear(pair_size, self.num_distance_bins + self.num_omega_bins)
        _initialize_parameters(self)

    def forward(self, pair: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        asymmetric_logits = self.asymmetric_projection(pair)
        theta_logits = asymmetric_logits[..., : self.num_theta_bins].permute(0, 3, 1, 2)
        phi_logits = asymmetric_logits[..., self.num_theta_bins :].permute(0, 3, 1, 2)
        symmetric_logits = self.symmetric_projection(pair)
        symmetric_logits = symmetric_logits + symmetric_logits.permute(0, 2, 1, 3)
        distogram_logits = symmetric_logits[..., : self.num_distance_bins].permute(0, 3, 1, 2)
        omega_logits = symmetric_logits[..., self.num_distance_bins :].permute(0, 3, 1, 2)
        return distogram_logits, omega_logits, theta_logits, phi_logits


class RosettaFoldAAMaskedTokenHead(nn.Module):
    r"""Predict masked residue-token classes from MSA features."""

    trained_classes: Tensor

    def __init__(self, msa_size: int, num_classes: int = len(TOKENS)) -> None:
        super().__init__()
        self.projection = nn.Linear(msa_size, num_classes)
        trained = torch.zeros(len(TOKENS), dtype=torch.bool, device="cpu")
        for tokens in (STANDARD_AMINO_ACID_TOKENS, STANDARD_RNA_TOKENS, STANDARD_DNA_TOKENS):
            trained[[TOKEN_INDEX[token] for token in tokens]] = True
        trained[[TOKEN_INDEX[token] for token in ("X", "RNA_X", "DNA_X")]] = True
        self.register_buffer("trained_classes", trained, persistent=False)
        _initialize_parameters(self)

    def forward(self, msa: Tensor) -> Tensor:
        r"""Return masked-token logits in canonical token order."""
        if isinstance(msa, NestedTensor):
            projected = self.projection(msa)
            values = projected.values()
            values = values.masked_fill(~self.trained_classes.to(device=values.device)[None, :], float("-inf"))
            projected = msa.packed_with_static_tail(values)
            return projected.permute(0, 3, 1, 2).flatten(-2)
        batch_size, num_rows, num_tokens = msa.shape[:3]
        logits = self.projection(msa).permute(0, 3, 1, 2).reshape(batch_size, -1, num_rows * num_tokens)
        return logits.masked_fill(~self.trained_classes.to(logits.device)[None, :, None], float("-inf"))


class RosettaFoldAALddtHead(nn.Module):
    r"""Predict per-token pLDDT bin logits from the single state."""

    def __init__(self, state_size: int, hidden_size: int | None = None, num_plddt_bins: int = 50) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        if hidden_size is None:
            self.projection = nn.Linear(state_size, num_plddt_bins)
        else:
            self.input_norm = LayerNorm(state_size)
            self.input_projection = nn.Linear(state_size, hidden_size)
            self.hidden_projection = nn.Linear(hidden_size, hidden_size)
            self.projection = nn.Linear(hidden_size, num_plddt_bins)
        _initialize_parameters(self)

    def forward(self, state: Tensor) -> Tensor:
        r"""Return pLDDT bin logits with shape ``(B, num_plddt_bins, L)``."""
        if self.hidden_size is not None:
            state = F.relu(self.hidden_projection(F.relu(self.input_projection(self.input_norm(state)))))
        return self.projection(state).permute(0, 2, 1)


class RosettaFoldAAPaeHead(nn.Module):
    r"""Predict token-pair aligned-error bins from pair features."""

    def __init__(self, pair_size: int, *, num_pae_bins: int = 64) -> None:
        super().__init__()
        self.projection = nn.Linear(pair_size, num_pae_bins)
        _initialize_parameters(self)

    def forward(self, pair: Tensor, state: Tensor | None = None) -> Tensor:
        r"""Return aligned-error bin logits with shape ``(B, num_pae_bins, L, L)``."""
        if state is not None and isinstance(pair, NestedTensor):
            zero = torch.zeros_like(pair[..., :1])
            pair = torch.cat((pair, state.unsqueeze(2) + zero, state.unsqueeze(1) + zero), dim=-1)
        elif state is not None:
            num_tokens = pair.shape[1]
            left = state.unsqueeze(2).expand(-1, -1, num_tokens, -1)
            right = state.unsqueeze(1).expand(-1, num_tokens, -1, -1)
            pair = torch.cat((pair, left, right), dim=-1)
        return self.projection(pair).permute(0, 3, 1, 2)


class RosettaFoldAAPaeBinderHead(nn.Module):
    r"""Predict binder probability from inter-chain aligned-error logits."""

    def __init__(self, *, num_pae_bins: int = 64) -> None:
        super().__init__()
        self.output_projection = nn.Linear(num_pae_bins, 1)
        _initialize_parameters(self)

    def forward(self, pae_logits: Tensor, same_chain_indicator: Tensor) -> Tensor:
        if isinstance(pae_logits, NestedTensor):
            batch = len(pae_logits)
            logits = pae_logits.permute(0, 2, 3, 1).values()
            mask = (
                same_chain_indicator.values()
                if isinstance(same_chain_indicator, NestedTensor)
                else same_chain_indicator
            )
            mask_bool = ~mask.bool()
            pair_batch = (
                same_chain_indicator.packed_batch_indices(device=logits.device)
                if isinstance(same_chain_indicator, NestedTensor)
                else torch.arange(mask.shape[0], device=logits.device)
            )
            mask_values = mask_bool.reshape(-1).to(device=logits.device)
            if pair_batch.numel() != mask_values.numel():
                pair_batch = pae_logits.packed_batch_indices(device=logits.device)
            counts = torch.zeros((batch,), device=logits.device, dtype=logits.dtype).index_add_(
                0, pair_batch, mask_values.to(dtype=logits.dtype)
            )
            sums = torch.zeros((batch, logits.shape[-1]), device=logits.device, dtype=logits.dtype).index_add_(
                0, pair_batch, logits * mask_values[:, None]
            )
            pooled = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], torch.zeros_like(sums))
            return torch.sigmoid(self.output_projection(pooled))
        batch_size = pae_logits.shape[0]
        logits = pae_logits.permute(0, 2, 3, 1)
        mask = torch.as_tensor(same_chain_indicator, device=pae_logits.device)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        mask = (~mask.bool())[..., None] & torch.ones_like(logits, dtype=torch.bool)
        counts = mask.any(dim=-1).sum(dim=(1, 2))
        sums = (logits * mask).sum(dim=(1, 2))
        pooled = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], torch.zeros_like(sums))
        return torch.sigmoid(self.output_projection(pooled))


class RosettaFoldAASidechainBlock(nn.Module):
    r"""One residual ReLU feed-forward unit in the side-chain torsion head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = F.relu(hidden)
        return hidden + self.feed_forward(hidden)


class RosettaFoldAASidechainHead(nn.Module):
    r"""Shared side-chain torsion predictor with a native nested layout fallback."""

    def __init__(
        self,
        msa_size: int = 256,
        state_size: int = 32,
        hidden_size: int = 128,
        dropout: float = 0.15,
        *,
        profile: ChemistryProfile = ChemistryProfile.ALL_ATOM_NON_CIF_TRP,
    ) -> None:
        del dropout
        super().__init__()
        self._profile = profile
        self.msa_norm = LayerNorm(msa_size)
        self.msa_projection = nn.Linear(msa_size, hidden_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, hidden_size)
        self.blocks = nn.ModuleList(RosettaFoldAASidechainBlock(hidden_size) for _ in range(2))
        self.output_projection = nn.Linear(hidden_size, 2 * get_chem_data(profile).NTOTALDOFS)
        _initialize_parameters(self)

    def forward(self, seq: Tensor, state: Tensor) -> Tensor:
        hidden = self.msa_projection(self.msa_norm(seq)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            hidden = cast(RosettaFoldAASidechainBlock, block)(hidden)
        output = self.output_projection(F.relu(hidden))
        return output.unflatten(-1, (get_chem_data(self._profile).NTOTALDOFS, 2))


_RECYCLING_TYPES: dict[str, type[RosettaFoldAARecycling | RosettaFoldAAAllTrackRecycling]] = {
    "msa_pair": RosettaFoldAARecycling,
    "all": RosettaFoldAAAllTrackRecycling,
}


def _make_topk_graph(
    coordinates: Tensor,
    pair: Tensor,
    residue_index: Tensor,
    **kwargs: Any,
) -> tuple[Any, Tensor]:
    r"""Build a dense or packed top-k graph with low-precision distance kernels promoted only at the call."""
    if isinstance(coordinates, NestedTensor) or coordinates.dtype not in (torch.float16, torch.bfloat16):
        return make_topk_graph(coordinates, pair, residue_index, **kwargs)
    promoted = coordinates.to(dtype=torch.promote_types(coordinates.dtype, torch.float32))
    graph, edge_features = make_topk_graph(promoted, pair, residue_index, **kwargs)
    flat = coordinates.detach().reshape(-1, coordinates.shape[-1])
    relative = flat[graph.dst] - flat[graph.src]
    return graph._replace(rel_pos=relative), edge_features


def _uniform_radial_basis(
    distances: Tensor,
    min_distance: float = 0.0,
    num_basis: int = 64,
    width: float = 0.5,
) -> Tensor:
    r"""Expand distances on dense or ragged layouts with shared radial-basis math."""
    if isinstance(distances, NestedTensor):
        max_distance = min_distance + (num_basis - 1) * width
        centers = torch.linspace(
            min_distance,
            max_distance,
            num_basis,
            device=distances.device,
            dtype=distances.dtype,
        )
        return gaussian_radial_basis(distances, centers, width)
    return uniform_radial_basis(distances, min_distance, num_basis, width)


def _batch_size(value: Tensor) -> int:
    r"""Return the logical leading batch size of a dense or nested tensor."""
    return len(value) if isinstance(value, NestedTensor) else int(value.shape[0])


def _token_lengths(reference: Tensor) -> Tensor:
    r"""Return per-item token lengths from a token- or pair-shaped dense or nested tensor."""
    if isinstance(reference, NestedTensor):
        axis = reference.ragged_dims[0] if reference.ragged_dims else 0
        return reference.element_sizes(device=reference.device, dtype=torch.long)[:, axis]
    return torch.full(
        (reference.shape[0],),
        int(reference.shape[1]),
        device=reference.device,
        dtype=torch.long,
    )


def _pair_values(value: Tensor) -> Tensor:
    r"""Return packed pair-cell-major values for a dense or nested pair tensor."""
    if isinstance(value, NestedTensor):
        return value.values()
    return value.reshape(-1, *value.shape[3:])


def _flatten_tokens(values: Tensor) -> Tensor:
    r"""Flatten batch and token axes to packed storage for graph or geometry operations."""
    if isinstance(values, NestedTensor):
        return values.values()
    return values.flatten(0, 1)


def _restore_tokens(reference: Tensor, values: Tensor, *tail_shape: int) -> Tensor:
    r"""Restore a packed token-leading output to the dense or nested layout of ``reference``."""
    if isinstance(reference, NestedTensor):
        return reference.packed_with_static_tail(values.reshape(values.shape[0], *tail_shape))
    batch, length = reference.shape[:2]
    return values.reshape(batch, length, *tail_shape)


def _expand_to_reference(value: Tensor, reference: Tensor) -> Tensor:
    r"""Broadcast a token/state tensor to a pair reference while preserving nested layout."""
    if isinstance(reference, NestedTensor):
        return value + torch.zeros_like(reference[..., :1], dtype=value.dtype)
    return value.expand(*reference.shape[:-1], value.shape[-1])


def _decode_bin_logits(
    logits: Tensor | NestedTensor,
    bins: Tensor | None,
    *,
    keep_bin_axis: bool,
) -> Tensor | NestedTensor:
    r"""Decode bin logits once over dense or packed nested values while preserving layout metadata."""
    if isinstance(logits, NestedTensor):
        nested_logits = cast(NestedTensor, logits)
        probabilities = nested_logits.values().softmax(dim=-1)
        if keep_bin_axis:
            values = probabilities
        else:
            if bins is None:
                raise ValueError("bins are required to decode expected values")
            values = (probabilities * bins).sum(dim=-1)
        decoded = cast(NestedTensor, nested_logits[:, 0]).packed_with_static_tail(values)
        return decoded.movedim(-1, 1) if keep_bin_axis else decoded
    probabilities = logits.movedim(1, -1).softmax(dim=-1)
    if keep_bin_axis:
        return probabilities.movedim(-1, 1)
    if bins is None:
        raise ValueError("bins are required to decode expected values")
    return (probabilities * bins).sum(dim=-1)


def _relative_position_distances(
    residue_index: Tensor,
    bond_type_features: Tensor,
    bond_distance_matrix: Tensor,
    small_molecule_mask: Tensor,
    *,
    min_residue_position: int,
    max_residue_position: int,
    max_atom_position: int,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Compute residue-index and small-molecule bond-distance pair matrices for dense or nested inputs."""
    if isinstance(bond_type_features, NestedTensor):
        return _nested_relative_position_distances(
            residue_index,
            bond_type_features,
            bond_distance_matrix,
            small_molecule_mask,
            min_residue_position=min_residue_position,
            max_residue_position=max_residue_position,
            max_atom_position=max_atom_position,
            dtype=dtype,
        )
    device = bond_type_features.device
    small_molecule_mask_values = small_molecule_mask.bool()
    batch, length = small_molecule_mask_values.shape
    protein_mask = ~small_molecule_mask_values
    small_molecule_pair_mask = small_molecule_mask_values[:, :, None] & small_molecule_mask_values[:, None, :]
    protein_pair_mask = protein_mask[:, :, None] & protein_mask[:, None, :]
    interaction_pair_mask = small_molecule_mask_values[:, :, None] ^ small_molecule_mask_values[:, None, :]
    residue_distances_protein = torch.clamp(
        residue_index[:, None, :] - residue_index[:, :, None], min_residue_position, max_residue_position
    )
    residue_distances_small_molecule = torch.full(
        (batch, length, length), max_residue_position + 1, device=device, dtype=dtype
    )
    atom_distances_small_molecule = torch.nan_to_num(bond_distance_matrix, posinf=float(max_atom_position)).long()
    atom_distances_protein = torch.full((batch, length, length), max_atom_position + 1, device=device, dtype=dtype)
    residue_distances_interaction = torch.full(
        (batch, length, length), max_residue_position, device=device, dtype=dtype
    )
    atom_distances_interaction = torch.full((batch, length, length), max_atom_position, device=device, dtype=dtype)

    edge_mask = (bond_type_features == 6) & small_molecule_mask_values[:, :, None]
    edge_b, edge_i, edge_j = torch.nonzero(edge_mask, as_tuple=True)
    edge_count = (
        torch.bincount(edge_b, minlength=batch)
        if edge_b.numel()
        else torch.zeros(batch, device=device, dtype=torch.long)
    )
    if bool((edge_count > 0).any()):
        max_edges = int(edge_count.max().item())
        edge_offsets = torch.cat((torch.zeros(1, device=device, dtype=torch.long), edge_count.cumsum(0)[:-1]))
        local_edges = torch.arange(edge_b.numel(), device=device) - edge_offsets[edge_b]
        pad_src = torch.zeros((batch, max_edges), device=device, dtype=torch.long)
        pad_dst = torch.zeros((batch, max_edges), device=device, dtype=torch.long)
        pad_valid = torch.zeros((batch, max_edges), device=device, dtype=torch.bool)
        pad_src[edge_b, local_edges] = edge_i
        pad_dst[edge_b, local_edges] = edge_j
        pad_valid[edge_b, local_edges] = True
        edge_available = (edge_count > 0)[:, None] & pad_valid
        int_max = torch.iinfo(torch.long).max
        if bool(small_molecule_mask_values.any()):
            small_molecule_batch, small_molecule_token = torch.nonzero(small_molecule_mask_values, as_tuple=True)
            small_molecule_counts = torch.bincount(small_molecule_batch, minlength=batch)
            max_small_molecules = int(small_molecule_counts.max().item())
            if max_small_molecules > 0:
                small_molecule_offsets = torch.cat(
                    (torch.zeros(1, device=device, dtype=torch.long), small_molecule_counts.cumsum(0)[:-1])
                )
                small_molecule_local_indices = (
                    torch.arange(small_molecule_batch.numel(), device=device)
                    - small_molecule_offsets[small_molecule_batch]
                )
                padded_small_molecule_tokens = torch.zeros(
                    (batch, max_small_molecules), device=device, dtype=torch.long
                )
                padded_small_molecule_valid = torch.zeros((batch, max_small_molecules), device=device, dtype=torch.bool)
                padded_small_molecule_tokens[small_molecule_batch, small_molecule_local_indices] = small_molecule_token
                padded_small_molecule_valid[small_molecule_batch, small_molecule_local_indices] = True
                small_molecule_rows = atom_distances_small_molecule.gather(
                    1, padded_small_molecule_tokens[:, :, None].expand(batch, max_small_molecules, length)
                )
                vals = small_molecule_rows.gather(2, pad_src[:, None, :].expand(batch, max_small_molecules, max_edges))
                usable = padded_small_molecule_valid[:, :, None] & edge_available[:, None, :]
                vals = torch.where(usable, vals, torch.full_like(vals, int_max))
                arg = vals.argmin(dim=-1)
                closest_protein = pad_dst.gather(1, arg)
                use_small_molecule = usable.any(dim=-1) & padded_small_molecule_valid
                closest_dense, assigned = _scatter_padded_to_dense(
                    closest_protein,
                    use_small_molecule,
                    padded_small_molecule_tokens,
                    length=length,
                    fill_value=0,
                    dtype=torch.long,
                )
                rows = residue_distances_protein.gather(1, closest_dense[:, :, None].expand(batch, length, length))
                residue_distances_interaction = torch.where(
                    assigned[:, :, None], rows.to(dtype=dtype), residue_distances_interaction
                )
                cols = residue_distances_protein.gather(2, closest_dense[:, None, :].expand(batch, length, length))
                residue_distances_interaction = torch.where(
                    assigned[:, None, :], cols.to(dtype=dtype), residue_distances_interaction
                )
        if bool(protein_mask.any()):
            protein_batch, protein_token = torch.nonzero(protein_mask, as_tuple=True)
            protein_counts = torch.bincount(protein_batch, minlength=batch)
            max_proteins = int(protein_counts.max().item())
            if max_proteins > 0:
                protein_offsets = torch.cat(
                    (torch.zeros(1, device=device, dtype=torch.long), protein_counts.cumsum(0)[:-1])
                )
                protein_local_indices = (
                    torch.arange(protein_batch.numel(), device=device) - protein_offsets[protein_batch]
                )
                padded_protein_tokens = torch.zeros((batch, max_proteins), device=device, dtype=torch.long)
                padded_protein_valid = torch.zeros((batch, max_proteins), device=device, dtype=torch.bool)
                padded_protein_tokens[protein_batch, protein_local_indices] = protein_token
                padded_protein_valid[protein_batch, protein_local_indices] = True
                protein_rows = residue_distances_protein.gather(
                    1, padded_protein_tokens[:, :, None].expand(batch, max_proteins, length)
                )
                vals = protein_rows.gather(2, pad_dst[:, None, :].expand(batch, max_proteins, max_edges)).abs()
                usable = padded_protein_valid[:, :, None] & edge_available[:, None, :]
                vals = torch.where(usable, vals, torch.full_like(vals, int_max))
                arg = vals.argmin(dim=-1)
                closest_atom = pad_src.gather(1, arg)
                use_protein = usable.any(dim=-1) & padded_protein_valid
                closest_dense, assigned = _scatter_padded_to_dense(
                    closest_atom,
                    use_protein,
                    padded_protein_tokens,
                    length=length,
                    fill_value=0,
                    dtype=torch.long,
                )
                rows = (
                    atom_distances_small_molecule.gather(1, closest_dense[:, :, None].expand(batch, length, length)) + 1
                )
                atom_distances_interaction = torch.where(
                    assigned[:, :, None], rows.to(dtype=dtype), atom_distances_interaction
                )
                cols = (
                    atom_distances_small_molecule.gather(2, closest_dense[:, None, :].expand(batch, length, length)) + 1
                )
                atom_distances_interaction = torch.where(
                    assigned[:, None, :], cols.to(dtype=dtype), atom_distances_interaction
                )

    residue_distances = (
        residue_distances_protein.to(dtype=dtype) * protein_pair_mask
        + residue_distances_interaction * interaction_pair_mask
        + residue_distances_small_molecule * small_molecule_pair_mask
    )
    atom_distances = (
        atom_distances_protein * protein_pair_mask
        + atom_distances_interaction * interaction_pair_mask
        + atom_distances_small_molecule.to(dtype=dtype) * small_molecule_pair_mask
    )
    return residue_distances, atom_distances


def _nested_relative_position_distances(
    residue_index: Tensor,
    bond_type_features: Tensor,
    bond_distance_matrix: Tensor,
    small_molecule_mask: Tensor,
    *,
    min_residue_position: int,
    max_residue_position: int,
    max_atom_position: int,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Packed native relative-position distance matrices for ragged token batches."""
    device = bond_type_features.device
    token_ref = cast(NestedTensor, residue_index)
    pair_ref = cast(NestedTensor, bond_type_features)
    token_offsets = token_ref.packed_offsets(device=device).to(dtype=torch.long)
    token_batch = token_ref.packed_batch_indices(device=device)
    total_tokens = int(token_offsets[-1].item())
    local_token = torch.arange(total_tokens, device=device) - token_offsets[:-1][token_batch]
    total_pairs = int(pair_ref.values().shape[0])
    lengths = token_offsets.diff()
    pair_counts = lengths.square()
    pair_offsets = torch.cumsum(pair_counts, 0) - pair_counts
    batch = (
        torch.repeat_interleave(
            torch.arange(lengths.numel(), device=device),
            pair_counts,
            output_size=total_pairs,
        )
        if total_pairs
        else torch.empty(0, dtype=torch.long, device=device)
    )
    local_pair = torch.arange(total_pairs, device=device) - pair_offsets[batch]
    pair_lengths = lengths[batch].clamp_min(1)
    local_i = torch.div(local_pair, pair_lengths, rounding_mode="floor")
    local_j = local_pair % pair_lengths
    node_offsets = token_offsets[:-1][batch]
    src = node_offsets + local_i
    dst = node_offsets + local_j
    residue_values = residue_index.values().to(device=device)
    bond_values = bond_type_features.values().to(device=device)
    distance_values = bond_distance_matrix.values().to(device=device)
    small_molecule_mask_values = small_molecule_mask.values().to(device=device).bool()
    small_molecule_source = small_molecule_mask_values[src]
    small_molecule_destination = small_molecule_mask_values[dst]
    protein_pair_mask = ~small_molecule_source & ~small_molecule_destination
    small_molecule_pair_mask = small_molecule_source & small_molecule_destination

    protein_residue_distances = torch.clamp(
        residue_values[dst] - residue_values[src], min_residue_position, max_residue_position
    )
    small_molecule_atom_distances = torch.nan_to_num(distance_values, posinf=float(max_atom_position)).long()
    residue_interaction_distances = torch.full((total_pairs,), max_residue_position, device=device, dtype=dtype)
    interaction_atom_distances = torch.full((total_pairs,), max_atom_position, device=device, dtype=dtype)

    def pair_index(a: Tensor, b: Tensor, batch_of: Tensor) -> Tensor:
        return (pair_offsets[batch_of] + local_token[a] * lengths[batch_of] + local_token[b]).clamp(
            0, max(total_pairs - 1, 0)
        )

    edge_pairs = torch.nonzero((bond_values == 6) & small_molecule_source, as_tuple=False).flatten()
    if edge_pairs.numel() and total_tokens:
        e_src = src[edge_pairs]
        e_dst = dst[edge_pairs]
        e_batch = batch[edge_pairs]
        small_molecule_tokens = torch.nonzero(small_molecule_mask_values, as_tuple=True)[0]
        p_link = torch.full((total_tokens,), -1, dtype=torch.long, device=device)
        if small_molecule_tokens.numel():
            small_molecule_batch = token_batch[small_molecule_tokens]
            same = small_molecule_batch[:, None] == e_batch[None, :]
            index = pair_index(
                small_molecule_tokens[:, None].expand(-1, e_src.numel()),
                e_src[None, :].expand(small_molecule_tokens.numel(), -1),
                small_molecule_batch[:, None].expand(-1, e_src.numel()),
            )
            vals = torch.where(same, small_molecule_atom_distances[index], torch.iinfo(torch.long).max)
            has = same.any(dim=1)
            if bool(has.any()):
                chosen = vals.argmin(dim=1)
                p_link[small_molecule_tokens[has]] = e_dst[chosen[has]]
        protein_tokens = torch.nonzero(~small_molecule_mask_values, as_tuple=True)[0]
        a_link = torch.full((total_tokens,), -1, dtype=torch.long, device=device)
        if protein_tokens.numel():
            protein_batch = token_batch[protein_tokens]
            same = protein_batch[:, None] == e_batch[None, :]
            sep = torch.clamp(
                residue_values[e_dst][None, :] - residue_values[protein_tokens][:, None],
                min_residue_position,
                max_residue_position,
            ).abs()
            vals = torch.where(same, sep, torch.full_like(sep, torch.iinfo(torch.long).max))
            has = same.any(dim=1)
            if bool(has.any()):
                chosen = vals.argmin(dim=1)
                a_link[protein_tokens[has]] = e_src[chosen[has]]

        row_small_molecule_mask = small_molecule_source & ~small_molecule_destination
        if bool(row_small_molecule_mask.any()):
            rows = torch.nonzero(row_small_molecule_mask, as_tuple=True)[0]
            p_ref = p_link[src[rows]]
            a_ref = a_link[dst[rows]]
            valid_r = (p_ref >= 0) & (a_ref >= 0)
            if bool(valid_r.any()):
                rr = rows[valid_r]
                residue_interaction_distances[rr] = torch.clamp(
                    residue_values[dst[rr]] - residue_values[p_ref[valid_r]], min_residue_position, max_residue_position
                ).to(dtype=dtype)
                interaction_atom_distances[rr] = (
                    small_molecule_atom_distances[pair_index(src[rr], a_ref[valid_r], batch[rr])].to(dtype=dtype) + 1.0
                )
        column_small_molecule_mask = ~small_molecule_source & small_molecule_destination
        if bool(column_small_molecule_mask.any()):
            cols = torch.nonzero(column_small_molecule_mask, as_tuple=True)[0]
            p_ref = p_link[dst[cols]]
            a_ref = a_link[src[cols]]
            valid_c = (p_ref >= 0) & (a_ref >= 0)
            if bool(valid_c.any()):
                cc = cols[valid_c]
                residue_interaction_distances[cc] = torch.clamp(
                    residue_values[p_ref[valid_c]] - residue_values[src[cc]], min_residue_position, max_residue_position
                ).to(dtype=dtype)
                interaction_atom_distances[cc] = (
                    small_molecule_atom_distances[pair_index(a_ref[valid_c], dst[cc], batch[cc])].to(dtype=dtype) + 1.0
                )

    residue_output = torch.where(
        protein_pair_mask,
        protein_residue_distances.to(dtype=dtype),
        torch.where(
            small_molecule_pair_mask,
            torch.full_like(protein_residue_distances, max_residue_position + 1, dtype=dtype),
            residue_interaction_distances,
        ),
    )
    atom_output = torch.where(
        protein_pair_mask,
        torch.full_like(interaction_atom_distances, max_atom_position + 1),
        torch.where(
            small_molecule_pair_mask, small_molecule_atom_distances.to(dtype=dtype), interaction_atom_distances
        ),
    )
    return pair_ref.packed_with_static_tail(residue_output), pair_ref.packed_with_static_tail(atom_output)


def _scatter_padded_to_dense(
    padded: Tensor,
    valid: Tensor,
    token_indices: Tensor,
    *,
    length: int,
    fill_value: Any,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Scatter padded per-batch row values into dense token-indexed arrays."""
    batch = padded.shape[0]
    batch_indices = torch.arange(batch, device=padded.device)[:, None].expand_as(token_indices)
    flat_indices = batch_indices[valid] * length + token_indices[valid]
    result = torch.full((batch * length,), fill_value, device=padded.device, dtype=dtype)
    result.scatter_(0, flat_indices, padded[valid].to(dtype=dtype))
    assigned = torch.zeros(batch * length, device=padded.device, dtype=torch.bool)
    assigned.scatter_(0, flat_indices, True)
    return result.view(batch, length), assigned.view(batch, length)


def _sequence_separation_protein_small_molecule(
    residue_index: Tensor,
    bond_type_features: Tensor,
    bond_distance_matrix: Tensor,
    small_molecule_mask: Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> Tensor:
    r"""Sequence-separation and bond indicator for dense or nested protein/small-molecule batches."""
    nested = isinstance(bond_type_features, NestedTensor)
    if dtype is None:
        dtype = bond_distance_matrix.dtype
    residue_distances, atom_distances = _relative_position_distances(
        residue_index,
        bond_type_features,
        bond_distance_matrix,
        small_molecule_mask,
        min_residue_position=-32,
        max_residue_position=32,
        max_atom_position=8,
        dtype=dtype,
    )
    if nested:
        pair_ref = bond_type_features
        device = pair_ref.device
        small_molecule_mask_values = small_molecule_mask.values().bool()
        token_offsets = cast(NestedTensor, residue_index).packed_offsets(device=device).to(dtype=torch.long)
        total_pairs = int(pair_ref.values().shape[0])
        lengths = token_offsets.diff()
        pair_counts = lengths.square()
        pair_offsets = torch.cumsum(pair_counts, 0) - pair_counts
        pair_batch = (
            torch.repeat_interleave(
                torch.arange(lengths.numel(), device=device),
                pair_counts,
                output_size=total_pairs,
            )
            if total_pairs
            else torch.empty(0, dtype=torch.long, device=device)
        )
        local_pair = torch.arange(total_pairs, device=device) - pair_offsets[pair_batch]
        pair_lengths = lengths[pair_batch].clamp_min(1)
        local_i = torch.div(local_pair, pair_lengths, rounding_mode="floor")
        local_j = local_pair % pair_lengths
        node_offsets = token_offsets[:-1][pair_batch]
        source_index = node_offsets + local_i
        destination_index = node_offsets + local_j
        small_molecule_source = small_molecule_mask_values[source_index]
        small_molecule_destination = small_molecule_mask_values[destination_index]
        bond_values = pair_ref.values()
        bond6 = (bond_values == 6).to(dtype=dtype)
        residue_values = residue_distances.values()
        atom_vals = atom_distances.values()
        residue_values = torch.where(
            (residue_values > 1) | (residue_values < -1), torch.zeros_like(residue_values), residue_values
        )
        atom_vals = torch.where(atom_vals > 1, torch.zeros_like(atom_vals), atom_vals)
        sequence_separation = torch.where(
            small_molecule_source & small_molecule_destination,
            atom_vals,
            torch.where(~small_molecule_source & ~small_molecule_destination, residue_values, bond6),
        )
        return cast(NestedTensor, pair_ref).packed_with_static_tail(sequence_separation.unsqueeze(-1))
    small_molecule_mask_values = small_molecule_mask.bool()
    small_molecule_pair_mask = small_molecule_mask_values[:, :, None] & small_molecule_mask_values[:, None, :]
    protein_pair_mask = (~small_molecule_mask_values[:, :, None]) & (~small_molecule_mask_values[:, None, :])
    interaction_pair_mask = small_molecule_mask_values[:, :, None] ^ small_molecule_mask_values[:, None, :]
    residue_distances = torch.where(
        (residue_distances > 1) | (residue_distances < -1), torch.zeros_like(residue_distances), residue_distances
    )
    atom_distances = torch.where(atom_distances > 1, torch.zeros_like(atom_distances), atom_distances)
    sequence_separation = (
        small_molecule_pair_mask.to(dtype=dtype) * atom_distances
        + protein_pair_mask.to(dtype=dtype) * residue_distances
        + interaction_pair_mask.to(dtype=dtype) * (bond_type_features == 6).to(dtype=dtype)
    )
    return sequence_separation.unsqueeze(-1)


def _coordinate_frame_from_rotation_mask(
    backbone_coordinates: Tensor,
    rotation_mask: Tensor,
    atom_frame_indices: Tensor,
) -> Tensor:
    r"""Return frame coordinates as packed token values for dense or nested backbones."""
    if isinstance(backbone_coordinates, NestedTensor):
        values = backbone_coordinates.values().clone()
        mask = rotation_mask.values().bool()
        if bool(mask.any()):
            atom_crds = values[mask]
            atom_count = atom_crds.shape[0]
            natoms = atom_crds.shape[1]
            frames = atom_frame_indices.values() if isinstance(atom_frame_indices, NestedTensor) else atom_frame_indices
            frames = frames.reshape(-1, 3, 2).to(dtype=torch.long)
            if frames.shape[0] != atom_count:
                frames = (
                    frames[:atom_count]
                    if frames.shape[0] > atom_count
                    else frames.repeat(atom_count, 1, 1)[:atom_count]
                )
            reindex = atom_frame_index(frames, natoms)
            selected = atom_crds.reshape(atom_count * natoms, 3)[reindex.reshape(-1)]
            values[mask, :3, :] = selected.reshape(atom_count, 3, 3)
        return values
    coordinate_values = atom_frame_coordinates(backbone_coordinates, rotation_mask, atom_frame_indices)
    return coordinate_values.reshape(-1, *coordinate_values.shape[-2:])


def _l1_features(
    backbone_coordinates: Tensor,
    rotation_mask: Tensor,
    atom_frame_indices: Tensor,
    *,
    use_atom_frames: bool,
) -> Tensor:
    r"""Return packed local vector features for the SE(3) node inputs."""
    if isinstance(backbone_coordinates, NestedTensor):
        values = (
            _coordinate_frame_from_rotation_mask(backbone_coordinates, rotation_mask, atom_frame_indices)
            if use_atom_frames
            else backbone_coordinates.values()
        )
        return values - values[:, 1:2, :]
    if use_atom_frames:
        frame = atom_frame_coordinates(backbone_coordinates, rotation_mask, atom_frame_indices)
    else:
        frame = backbone_coordinates
    vectors = frame - frame[:, :, 1:2, :]
    return vectors.reshape(-1, vectors.shape[-2], 3)


def _token_atom_mask(reference: Tensor) -> Tensor:
    r"""Return the default atom-token mask for a dense or nested canonical token tensor."""
    if isinstance(reference, NestedTensor):
        return reference.packed_like(is_atom_token(reference.values().to(dtype=torch.long)))
    return is_atom_token(reference.to(dtype=torch.long))


def _small_molecule_mask_values(token_index: Tensor, small_molecule_mask: Tensor | None) -> Tensor:
    r"""Return packed token-major values of the explicit or default atom-token mask."""
    if small_molecule_mask is None:
        mask = _token_atom_mask(token_index)
        return mask.values().to(device=token_index.device, dtype=torch.bool) if isinstance(mask, NestedTensor) else mask
    if isinstance(token_index, NestedTensor):
        if isinstance(small_molecule_mask, NestedTensor):
            return small_molecule_mask.values().to(device=token_index.device, dtype=torch.bool)
        return small_molecule_mask.to(device=token_index.device, dtype=torch.bool).reshape(-1)
    if isinstance(small_molecule_mask, NestedTensor):
        return small_molecule_mask.values().to(device=token_index.device, dtype=torch.bool)
    return small_molecule_mask.to(device=token_index.device, dtype=torch.bool)


def _canonical_atom_sequence(token_index: Tensor, small_molecule_mask: Tensor | None) -> Tensor:
    r"""Return canonical tokens with every explicit atom token mapped to the ``OTHER`` class."""
    atom_mask = _small_molecule_mask_values(token_index, small_molecule_mask)
    if isinstance(token_index, NestedTensor):
        tokens = token_index.values().to(dtype=torch.long)
        mapped = torch.where(atom_mask, torch.full_like(tokens, TOKEN_INDEX["OTHER"]), tokens)
        return token_index.packed_like(mapped)
    tokens = token_index.to(dtype=torch.long)
    return torch.where(atom_mask, torch.full_like(tokens, TOKEN_INDEX["OTHER"]), tokens)


def _chemistry_tokens(
    token_index: Tensor,
    element_index: Tensor | None,
    small_molecule_mask: Tensor | None = None,
) -> Tensor:
    r"""Map canonical tokens plus per-atom element identities onto upstream 80-row chemistry indices."""
    atom_mask = _small_molecule_mask_values(token_index, small_molecule_mask)
    if isinstance(token_index, NestedTensor):
        tokens = token_index.values().to(dtype=torch.long)
        if element_index is None:
            elements = torch.full_like(tokens, element_class_count() - 1)
        else:
            elements = (
                element_index.values().to(dtype=torch.long)
                if isinstance(element_index, NestedTensor)
                else element_index.to(device=tokens.device, dtype=torch.long)
            )
        rows = chemistry_row_ids(tokens, ChemistryProfile.ALL_ATOM_CIF_TRP)
        atom_rows = torch.full_like(rows, element_chemistry_row_start()) + elements.clamp(0, element_class_count() - 1)
        mapped = torch.where(atom_mask, atom_rows, rows)
        nested_tokens = cast(NestedTensor, token_index)
        return (
            nested_tokens.packed_with_static_tail(mapped)
            if nested_tokens.values().ndim == 1
            else nested_tokens.packed_like(mapped)
        )
    tokens = token_index.to(dtype=torch.long)
    if element_index is None:
        elements = torch.full_like(tokens, element_class_count() - 1)
    else:
        elements = element_index.to(device=tokens.device, dtype=torch.long)
    rows = chemistry_row_ids(tokens, ChemistryProfile.ALL_ATOM_CIF_TRP)
    atom_rows = torch.full_like(rows, element_chemistry_row_start()) + elements.clamp(0, element_class_count() - 1)
    return torch.where(atom_mask, atom_rows, rows)


def _all_atom_coordinates(
    converter: RosettaFoldAACoordinateConverter,
    token_index: Tensor,
    backbone_coordinates: Tensor,
    torsion_angles: Tensor,
) -> Tensor:
    r"""Convert backbone frames and torsions to all-atom slots for dense or nested tokens."""
    if isinstance(token_index, NestedTensor):
        tokens = token_index.values().to(dtype=torch.long).unsqueeze(0)
        frames = backbone_coordinates.values().unsqueeze(0)
        angles = torsion_angles.values().unsqueeze(0)
        _, atoms = converter.compute_all_atom(tokens, frames, angles)
        return token_index.packed_with_static_tail(atoms[0])
    _, atoms = converter.compute_all_atom(token_index, backbone_coordinates, torsion_angles)
    return atoms


@torch.enable_grad()
def _chiral_gradient(backbone_coordinates: Tensor, chiral_constraints: Tensor) -> Tensor:
    r"""Compute per-example detached chirality gradients, including under ``torch.inference_mode``."""
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False):
            return _chiral_gradient(backbone_coordinates.clone(), chiral_constraints.clone())
    nested = isinstance(backbone_coordinates, NestedTensor)
    if nested:
        nested_backbone = cast(NestedTensor, backbone_coordinates)
        values = nested_backbone.values()
        token_offsets = nested_backbone.packed_offsets(device=values.device).to(dtype=torch.long)
        batch = int(token_offsets.numel()) - 1
        if isinstance(chiral_constraints, NestedTensor):
            nested_constraints = cast(NestedTensor, chiral_constraints)
            rows = nested_constraints.values().detach()
            row_batch = nested_constraints.packed_batch_indices(device=values.device).to(dtype=torch.long)
        else:
            constraints = chiral_constraints.detach()
            if constraints.ndim == 3:
                rows = constraints.reshape(-1, constraints.shape[-1])
                if constraints.shape[0] == batch:
                    row_batch = torch.arange(batch, device=values.device).repeat_interleave(constraints.shape[1])
                else:
                    row_batch = torch.zeros(rows.shape[0], device=values.device, dtype=torch.long)
            else:
                rows = constraints
                row_batch = torch.zeros(rows.shape[0], device=values.device, dtype=torch.long)
        if rows.shape[0] == 0:
            return nested_backbone.packed_like(torch.zeros_like(values))
        coordinate_values = values.detach().clone().requires_grad_(True)
    else:
        if chiral_constraints.numel() == 0 or chiral_constraints.shape[1] == 0:
            return torch.zeros_like(backbone_coordinates)
        batch, length = backbone_coordinates.shape[:2]
        coordinate_values = backbone_coordinates.detach().clone().requires_grad_(True)
        rows = chiral_constraints.detach()
        row_batch = (
            torch.arange(batch, device=backbone_coordinates.device)[:, None].expand(batch, rows.shape[1]).reshape(-1)
        )
        rows = rows.reshape(-1, rows.shape[-1])
    row_count = rows.shape[0]
    if row_count == 0:
        if nested:
            return cast(NestedTensor, backbone_coordinates).packed_like(torch.zeros_like(values))
        return torch.zeros_like(backbone_coordinates)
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
    counts = torch.zeros(batch, dtype=torch.long, device=coordinate_values.device).index_add_(
        0,
        row_batch.to(dtype=torch.long),
        torch.ones(row_count, dtype=torch.long, device=coordinate_values.device),
    )
    sums = torch.zeros(batch, dtype=squared.dtype, device=coordinate_values.device).index_add_(
        0, row_batch.to(dtype=torch.long), squared
    )
    losses = torch.where(counts > 0, sums / counts.clamp_min(1).to(dtype=sums.dtype), torch.zeros_like(sums))
    gradient = torch.autograd.grad(losses.sum(), coordinate_values)[0]
    if nested:
        return cast(NestedTensor, backbone_coordinates).packed_like(gradient)
    return gradient


@torch.enable_grad()
def _lennard_jones_gradient(
    canonical_sequence: Tensor,
    chemistry_seq: Tensor,
    coordinate_values: Tensor,
    alpha: Tensor,
    converter: RosettaFoldAACoordinateConverter,
    bond_feats: Tensor,
    distance_matrix: Tensor,
    allowed_atom_mask: Tensor,
    lennard_jones_parameter_rows: Tensor,
    lennard_jones_correction_rows: Tensor,
    num_bonds: Tensor,
    lj_lin: float = 0.75,
    lj_hb_dis: float = 3.0,
    lj_OHdon_dis: float = 2.6,
    lj_hbond_hdis: float = 1.75,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    r"""Compute detached all-atom geometry gradient features including under ``torch.inference_mode``."""
    if torch.is_inference_mode_enabled():
        with torch.inference_mode(False):
            return _lennard_jones_gradient(
                canonical_sequence.clone(),
                chemistry_seq.clone(),
                coordinate_values.clone(),
                alpha.clone(),
                converter,
                bond_feats.clone(),
                distance_matrix.clone(),
                allowed_atom_mask.clone(),
                lennard_jones_parameter_rows.clone(),
                lennard_jones_correction_rows.clone(),
                num_bonds.clone(),
                lj_lin=lj_lin,
                lj_hb_dis=lj_hb_dis,
                lj_OHdon_dis=lj_OHdon_dis,
                lj_hbond_hdis=lj_hbond_hdis,
                eps=eps,
            )
    nested = isinstance(canonical_sequence, NestedTensor)
    device = coordinate_values.device
    if nested:
        token_lengths = _token_lengths(canonical_sequence)
        total_tokens = int(canonical_sequence.values().shape[0])
        canonical_values = canonical_sequence.values().to(dtype=torch.long)
        chemistry_values = chemistry_seq.values().to(dtype=torch.long)
        raw_coordinates = coordinate_values.values()
        alpha_values = alpha.values()
        bond_values_all = bond_feats.values()
        distance_values_all = distance_matrix.values()
    else:
        batch, length = canonical_sequence.shape[:2]
        token_lengths = torch.full((batch,), length, device=device, dtype=torch.long)
        total_tokens = batch * length
        canonical_values = canonical_sequence.reshape(total_tokens).to(dtype=torch.long)
        chemistry_values = chemistry_seq.reshape(total_tokens).to(dtype=torch.long)
        raw_coordinates = coordinate_values.reshape(total_tokens, *coordinate_values.shape[2:])
        alpha_values = alpha.reshape(total_tokens, *alpha.shape[2:])
        bond_values_all = bond_feats.reshape(batch * length * length)
        distance_values_all = distance_matrix.reshape(batch * length * length)
    num_batches = int(token_lengths.numel())
    if num_batches == 0 or total_tokens == 0:
        coordinate_gradients = torch.zeros_like(coordinate_values)
        torsion_gradients = torch.zeros_like(alpha)
        return coordinate_gradients, torsion_gradients
    token_offsets = torch.cumsum(token_lengths, dim=0) - token_lengths
    token_batch = torch.repeat_interleave(
        torch.arange(num_batches, device=device, dtype=torch.long), token_lengths, output_size=total_tokens
    )
    pair_counts = token_lengths.square()
    pair_offsets = torch.cumsum(pair_counts, dim=0) - pair_counts
    total_pairs = int(pair_counts.sum().item())
    pair_batch = torch.repeat_interleave(
        torch.arange(num_batches, device=device, dtype=torch.long), pair_counts, output_size=total_pairs
    )
    pair_local = torch.arange(total_pairs, device=device, dtype=torch.long) - pair_offsets[pair_batch]
    pair_lengths = token_lengths[pair_batch].clamp_min(1)
    local_i = torch.div(pair_local, pair_lengths, rounding_mode="floor")
    local_j = pair_local % pair_lengths
    keep = local_i <= local_j
    token_pair_src = token_offsets[pair_batch[keep]] + local_i[keep]
    token_pair_dst = token_offsets[pair_batch[keep]] + local_j[keep]
    token_pair_batch = pair_batch[keep]
    token_pair_local_i = local_i[keep]
    token_pair_local_j = local_j[keep]
    token_pair_bond = bond_values_all[keep]
    token_pair_distances = distance_values_all[keep]

    coordinate_tensor = raw_coordinates.detach().clone().requires_grad_(True)
    torsion_angle_tensor = alpha_values.detach().clone().requires_grad_(True)
    _, all_atom_coordinates = converter.compute_all_atom(
        canonical_values.unsqueeze(0), coordinate_tensor.unsqueeze(0), torsion_angle_tensor.unsqueeze(0)
    )
    with torch.no_grad():
        all_atom_positions = all_atom_coordinates[0].detach()
        work_dtype = all_atom_positions.dtype
        allowed_atom_mask_bool = allowed_atom_mask.bool()
        atom_counts = allowed_atom_mask_bool[chemistry_values].sum(dim=1).to(device=device, dtype=work_dtype)
        atom_counts_per_batch = (
            torch.zeros((num_batches,), device=device, dtype=work_dtype)
            .index_add_(0, token_batch, atom_counts)
            .clamp_min(1.0)
        )
        lennard_jones_coordinate_gradient = torch.zeros_like(all_atom_positions)
        total_token_pairs = int(token_pair_src.numel())
        chunk_size = 16384 if not total_token_pairs else min(max(total_token_pairs, 1), 65536)
        for start in range(0, total_token_pairs, chunk_size):
            stop = min(start + chunk_size, total_token_pairs)
            src_chunk = token_pair_src[start:stop]
            dst_chunk = token_pair_dst[start:stop]
            batch_chunk = token_pair_batch[start:stop]
            local_i_chunk = token_pair_local_i[start:stop]
            local_j_chunk = token_pair_local_j[start:stop]
            source_chemistry = chemistry_values[src_chunk]
            destination_chemistry = chemistry_values[dst_chunk]
            mask_atoms = (
                allowed_atom_mask_bool[source_chemistry][:, :, None]
                & allowed_atom_mask_bool[destination_chemistry][:, None, :]
            )
            pair_index, ai, aj = torch.nonzero(mask_atoms, as_tuple=True)
            if not pair_index.numel():
                continue
            src_tokens = src_chunk[pair_index]
            dst_tokens = dst_chunk[pair_index]
            batches = batch_chunk[pair_index]
            selected_source_chemistry = source_chemistry[pair_index]
            selected_destination_chemistry = destination_chemistry[pair_index]
            deltas = all_atom_positions[src_tokens, ai] - all_atom_positions[dst_tokens, aj]
            mask = torch.ones_like(pair_index, dtype=torch.bool, device=device)
            ca_distances = torch.linalg.norm(
                all_atom_positions[src_tokens, 1] - all_atom_positions[dst_tokens, 1], dim=-1
            )
            mask &= ca_distances < 24
            intrares = src_tokens == dst_tokens
            mask &= ~(intrares & (ai < aj))
            mask = torch.where(intrares, mask & (num_bonds[selected_source_chemistry, ai, aj] >= 4), mask)
            pepbondres = local_j_chunk[pair_index] == local_i_chunk[pair_index] + 1
            pep_bond = (
                num_bonds[selected_source_chemistry, ai, 2] + num_bonds[selected_destination_chemistry, 0, aj] + 1
            ) >= 4
            mask = torch.where(pepbondres, mask & pep_bond, mask)
            atommask = (ai == 1) & (aj == 1)
            distance_matrix_n = torch.nan_to_num(
                token_pair_distances[start:stop][pair_index].to(dtype=work_dtype), posinf=4.0
            )
            mask = torch.where(atommask, mask & (distance_matrix_n >= 4), mask)
            bbatommask = (ai < 5) & (aj < 5)
            bond_residue = token_pair_bond[start:stop][pair_index] != 6
            mask = torch.where(bbatommask, mask & bond_residue, mask)
            if not bool(mask.any()):
                continue
            src_tokens = src_tokens[mask]
            dst_tokens = dst_tokens[mask]
            batches = batches[mask]
            selected_source_chemistry = selected_source_chemistry[mask]
            selected_destination_chemistry = selected_destination_chemistry[mask]
            ai = ai[mask]
            aj = aj[mask]
            deltas = deltas[mask]
            lennard_jones_sigma = (
                lennard_jones_parameter_rows[selected_source_chemistry, ai, 0]
                + lennard_jones_parameter_rows[selected_destination_chemistry, aj, 0]
            )
            use_hb = (
                lennard_jones_correction_rows[selected_source_chemistry, ai, 0]
                * lennard_jones_correction_rows[selected_destination_chemistry, aj, 1]
                + lennard_jones_correction_rows[selected_source_chemistry, ai, 1]
                * lennard_jones_correction_rows[selected_destination_chemistry, aj, 0]
            ) != 0
            lennard_jones_sigma = torch.where(
                use_hb, torch.full_like(lennard_jones_sigma, lj_hb_dis), lennard_jones_sigma
            )
            use_oh = (
                lennard_jones_correction_rows[selected_source_chemistry, ai, 0]
                * lennard_jones_correction_rows[selected_source_chemistry, ai, 1]
                * lennard_jones_correction_rows[selected_destination_chemistry, aj, 0]
                + lennard_jones_correction_rows[selected_source_chemistry, ai, 0]
                * lennard_jones_correction_rows[selected_destination_chemistry, aj, 0]
                * lennard_jones_correction_rows[selected_destination_chemistry, aj, 1]
            ) != 0
            lennard_jones_sigma = torch.where(
                use_oh, torch.full_like(lennard_jones_sigma, lj_OHdon_dis), lennard_jones_sigma
            )
            use_hb_hd = (
                lennard_jones_correction_rows[selected_source_chemistry, ai, 2]
                * lennard_jones_correction_rows[selected_destination_chemistry, aj, 1]
                + lennard_jones_correction_rows[selected_source_chemistry, ai, 1]
                * lennard_jones_correction_rows[selected_destination_chemistry, aj, 2]
            ) != 0
            lennard_jones_sigma = torch.where(
                use_hb_hd, torch.full_like(lennard_jones_sigma, lj_hbond_hdis), lennard_jones_sigma
            )
            lennard_jones_epsilon = torch.sqrt(
                lennard_jones_parameter_rows[selected_source_chemistry, ai, 1]
                * lennard_jones_parameter_rows[selected_destination_chemistry, aj, 1]
                + eps
            )
            disulf = (
                lennard_jones_correction_rows[selected_source_chemistry, ai, 3]
                * lennard_jones_correction_rows[selected_destination_chemistry, aj, 3]
            ) != 0
            lennard_jones_epsilon = torch.where(disulf, torch.zeros_like(lennard_jones_epsilon), lennard_jones_epsilon)
            distances = torch.sqrt(torch.sum(torch.square(deltas), dim=-1) + eps)
            linear_part = distances < lj_lin * lennard_jones_sigma
            effective_distance = torch.where(linear_part, lj_lin * lennard_jones_sigma, distances)
            distance_ratio = lennard_jones_sigma / effective_distance
            distance_ratio_squared = distance_ratio * distance_ratio
            distance_ratio_sixth = distance_ratio_squared * distance_ratio_squared * distance_ratio_squared
            distance_ratio_twelfth = distance_ratio_sixth * distance_ratio_sixth
            lennard_jones_radial_factor = (
                lennard_jones_epsilon
                * (-12 * distance_ratio_twelfth / effective_distance + 12 * distance_ratio_sixth / effective_distance)
                / distances
            )
            weight = 1.0 / atom_counts_per_batch[batches]
            contribution = (lennard_jones_radial_factor * weight)[:, None] * deltas
            flat = lennard_jones_coordinate_gradient.view(-1, 3)
            index_i = src_tokens * all_atom_positions.shape[1] + ai
            index_j = dst_tokens * all_atom_positions.shape[1] + aj
            flat.index_add_(0, index_i, contribution)
            flat.index_add_(0, index_j, -contribution)
    surrogate = (all_atom_coordinates[0] * lennard_jones_coordinate_gradient).sum()
    coordinate_gradients, torsion_gradients = torch.autograd.grad(surrogate, (coordinate_tensor, torsion_angle_tensor))
    if nested:
        return coordinate_gradients, torsion_gradients
    return coordinate_gradients.reshape(coordinate_values.shape), torsion_gradients.reshape(alpha.shape)


def _init_RosettaFoldAATrunk(module: RosettaFoldAATrunk) -> None:
    r"""Initialize every extra, main, and refinement block."""
    for block in (*module.extra_blocks, *module.main_blocks):
        _initialize_parameters(block)
    if module.num_refinement_blocks > 0:
        _initialize_parameters(module.refiner)


def _init_RosettaFoldAAInputEmbeddings(module: RosettaFoldAAInputEmbeddings) -> None:
    r"""Initialize all input embedding tables and projections."""
    module.reset_latent_parameters()
    module.reset_extra_msa_parameters()
    module.reset_bond_parameters()


def _init_RosettaFoldAARecycling(module: RosettaFoldAARecycling) -> None:
    lecun_normal_(module.distance_projection.weight)
    nn.init.zeros_(module.distance_projection.bias)


def _init_RosettaFoldAAAllTrackRecycling(module: RosettaFoldAAAllTrackRecycling) -> None:
    lecun_normal_(module.distance_projection.weight)
    nn.init.zeros_(module.distance_projection.bias)
    lecun_normal_(module.torsion_projection.weight)
    nn.init.zeros_(module.torsion_projection.bias)


def _init_RosettaFoldAATemplateEmbedding(module: RosettaFoldAATemplateEmbedding) -> None:
    lecun_normal_(module.template_pair_projection.weight)
    nn.init.zeros_(module.template_pair_projection.bias)
    nn.init.kaiming_normal_(module.template_1d_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.template_1d_projection.bias)
    lecun_normal_(module.single_projection.weight)
    nn.init.zeros_(module.single_projection.bias)
    _initialize_parameters(module.template_pair_stack)


def _init_RosettaFoldAATemplatePairStack(module: RosettaFoldAATemplatePairStack) -> None:
    lecun_normal_(module.single_projection.weight)
    nn.init.zeros_(module.single_projection.bias)
    for block in module.blocks:
        _initialize_parameters(cast(RosettaFoldAAPairUpdate, block))


def _init_RosettaFoldAABlock(module: RosettaFoldAABlock) -> None:
    r"""Initialize the MSA, pair, and structure sub-blocks."""
    _initialize_parameters(module.msa_update)
    _initialize_parameters(module.msa_to_pair)
    _initialize_parameters(module.pair_update)
    _initialize_parameters(module.structure_update)


def _init_RosettaFoldAAMsaUpdate(module: RosettaFoldAAMsaUpdate) -> None:
    lecun_normal_(module.radial_projection.weight)
    lecun_normal_(module.state_projection.weight)
    nn.init.zeros_(module.radial_projection.bias)
    nn.init.zeros_(module.state_projection.bias)


def _init_RosettaFoldAAMsaToPair(module: RosettaFoldAAMsaToPair) -> None:
    lecun_normal_(module.left_projection.weight)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    nn.init.zeros_(module.right_projection.bias)
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RosettaFoldAAPairUpdate(module: RosettaFoldAAPairUpdate) -> None:
    lecun_normal_(module.radial_projection.weight)
    nn.init.zeros_(module.radial_projection.bias)
    lecun_normal_(module.left_projection.weight)
    nn.init.zeros_(module.left_projection.bias)
    lecun_normal_(module.right_projection.weight)
    nn.init.zeros_(module.right_projection.bias)
    nn.init.zeros_(module.gate_projection.weight)
    nn.init.ones_(module.gate_projection.bias)


def _init_RosettaFoldAAStructureUpdate(module: RosettaFoldAAStructureUpdate) -> None:
    lecun_normal_(module.node_projection.weight)
    lecun_normal_(module.edge_projection.weight)
    nn.init.zeros_(module.node_projection.bias)
    nn.init.zeros_(module.edge_projection.bias)
    _initialize_parameters(module.torsion_head)


def _init_RosettaFoldAADistogramHead(module: RosettaFoldAADistogramHead) -> None:
    nn.init.zeros_(module.symmetric_projection.weight)
    nn.init.zeros_(module.asymmetric_projection.weight)
    nn.init.zeros_(module.symmetric_projection.bias)
    nn.init.zeros_(module.asymmetric_projection.bias)


def _init_RosettaFoldAAMaskedTokenHead(module: RosettaFoldAAMaskedTokenHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RosettaFoldAALddtHead(module: RosettaFoldAALddtHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)
    if module.hidden_size is not None:
        nn.init.kaiming_normal_(module.input_projection.weight, nonlinearity="relu")
        nn.init.zeros_(module.input_projection.bias)
        nn.init.kaiming_normal_(module.hidden_projection.weight, nonlinearity="relu")
        nn.init.zeros_(module.hidden_projection.bias)


def _init_RosettaFoldAAPaeHead(module: RosettaFoldAAPaeHead) -> None:
    nn.init.zeros_(module.projection.weight)
    nn.init.zeros_(module.projection.bias)


def _init_RosettaFoldAAPaeBinderHead(module: RosettaFoldAAPaeBinderHead) -> None:
    nn.init.zeros_(module.output_projection.weight)
    nn.init.zeros_(module.output_projection.bias)


def _init_RosettaFoldAASidechainBlock(module: RosettaFoldAASidechainBlock) -> None:
    nn.init.kaiming_normal_(module.feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(module.feed_forward.input_projection.bias)
    nn.init.zeros_(module.feed_forward.output_projection.weight)
    nn.init.zeros_(module.feed_forward.output_projection.bias)


def _init_RosettaFoldAASidechainHead(module: RosettaFoldAASidechainHead) -> None:
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.state_projection.weight)
    lecun_normal_(module.output_projection.weight)
    nn.init.zeros_(module.msa_projection.bias)
    nn.init.zeros_(module.state_projection.bias)
    nn.init.zeros_(module.output_projection.bias)
    for block in module.blocks:
        _initialize_parameters(cast(RosettaFoldAASidechainBlock, block))


_PARAMETER_INITIALIZERS: dict[type[nn.Module], Callable[[Any], None]] = {
    RosettaFoldAATrunk: _init_RosettaFoldAATrunk,
    RosettaFoldAAInputEmbeddings: _init_RosettaFoldAAInputEmbeddings,
    RosettaFoldAARecycling: _init_RosettaFoldAARecycling,
    RosettaFoldAAAllTrackRecycling: _init_RosettaFoldAAAllTrackRecycling,
    RosettaFoldAATemplateEmbedding: _init_RosettaFoldAATemplateEmbedding,
    RosettaFoldAATemplatePairStack: _init_RosettaFoldAATemplatePairStack,
    RosettaFoldAABlock: _init_RosettaFoldAABlock,
    RosettaFoldAAMsaUpdate: _init_RosettaFoldAAMsaUpdate,
    RosettaFoldAAMsaToPair: _init_RosettaFoldAAMsaToPair,
    RosettaFoldAAPairUpdate: _init_RosettaFoldAAPairUpdate,
    RosettaFoldAAStructureUpdate: _init_RosettaFoldAAStructureUpdate,
    RosettaFoldAADistogramHead: _init_RosettaFoldAADistogramHead,
    RosettaFoldAAMaskedTokenHead: _init_RosettaFoldAAMaskedTokenHead,
    RosettaFoldAALddtHead: _init_RosettaFoldAALddtHead,
    RosettaFoldAAPaeHead: _init_RosettaFoldAAPaeHead,
    RosettaFoldAAPaeBinderHead: _init_RosettaFoldAAPaeBinderHead,
    RosettaFoldAASidechainBlock: _init_RosettaFoldAASidechainBlock,
    RosettaFoldAASidechainHead: _init_RosettaFoldAASidechainHead,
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
class RosettaFoldAAStructureTarget:
    r"""
    Canonical slot-layout all-atom coordinate truth for RoseTTAFold All-Atom training.

    Attributes:
        coordinates: Target slot coordinates with shape ``(B, L, 36, 3)`` in angstroms.
        coordinate_mask: Resolved slot-atom mask with shape ``(B, L, 36)``.
        token_mask: Valid token mask with shape ``(B, L)``.
        resolution: Experimental resolution in angstroms with shape ``(B,)``.
        resolution_mask: Whether each resolution is stated with shape ``(B,)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    resolution: Tensor = field(metadata={"ragged_dims": ()})
    resolution_mask: Tensor = field(metadata={"ragged_dims": ()})


@tensorclass
class RosettaFoldAAInput:
    r"""
    Input features for RoseTTAFold All-Atom.

    The leading axis is the batch axis. Cycle-dependent MSA tensors may carry a
    second cycle axis; when absent the single MSA is reused for every recycle.
    All tensors in one input share the same device. Dense inputs carry a leading
    batch axis shared by all fields; equal-shaped prepared targets concatenate into
    one dense batch. Ragged batches use ``danling.tensors.NestedTensor`` fields
    over token, MSA, template, pair, atom-frame, ligand-constraint, and symmetry axes.

    Attributes:
        clustered_msa_features: Clustered MSA features with shape ``(B[, C], N, L, 148)``.
        extra_msa_features: Extra MSA features with shape ``(B[, C], N_extra, L, 75)``.
        token_index: Masked query token indices with shape ``(B[, C], L)`` in canonical token order.
        unmasked_token_index: Query token indices with shape ``(B, L)`` in canonical token order.
        element_index: Per-token element/ATM index with shape ``(B, L)`` into the 47 upstream element rows.
        small_molecule_mask: Per-token atom-token mask with shape ``(B, L)``, including non-standard
            polymer atoms and non-polymer small molecules.
        initial_coordinates: Initial all-atom slot coordinates with shape ``(B, L, 36, 3)``.
        initial_torsions: Initial side-chain torsion features with shape ``(B, L, 20, 2)``.
        residue_index: Per-token chain residue indices with shape ``(B, L)``.
        bond_type_features: Pair token bond classes with shape ``(B, L, L)``.
        bond_distance_matrix: Pairwise topological bond distances with shape ``(B, L, L)``.
        chiral_constraints: Chiral centre definitions with shape ``(B, C_chiral, 5)``.
        atom_frame_indices: Ligand atom frame triples with shape ``(B, A, 3, 2)``.
        template_1d_features: Template one-dimensional features with shape ``(B, T, L, 73)``.
        template_2d_features: Template pair features with shape ``(B, T, L, L, 68)``.
        template_coordinates: Template center-atom coordinates with shape ``(B, T, L, 3)``.
        template_torsion_features: Template torsion features with shape ``(B, T, L, 60)``.
        template_pair_mask: Template pair mask with shape ``(B, T, L, L)``.
        same_chain_indicator: Same-chain pair indicator with shape ``(B, L, L)``.
        previous_msa_features: Optional recycled MSA features with shape ``(B, L, msa_size)``.
        previous_pair_features: Optional recycled pair features with shape ``(B, L, L, pair_size)``.
        previous_state_features: Optional recycled state features with shape ``(B, L, state_size)``.
        recycle_coordinate_mask: Optional recycle coordinate mask with shape ``(B, L, L)``.
        motif_mask: Optional motif mask with shape ``(B, L)``.
        symmetry_ids: Optional symmetry operation category matrix with shape ``(O, O)``.
        symmetry_subunit_map: Optional symmetry subunit selection.
        symmetry_rotations: Optional symmetry rotation matrices with shape ``(O, 3, 3)``.
        symmetry_metadata: Optional symmetry metadata.
    """

    clustered_msa_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    extra_msa_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    token_index: Tensor = field(metadata={"ragged_dims": (1,)})
    unmasked_token_index: Tensor = field(metadata={"ragged_dims": (0,)})
    initial_coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    initial_torsions: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_index: Tensor = field(metadata={"ragged_dims": (0,)})
    bond_type_features: Tensor = field(metadata={"ragged_dims": (0, 1)})
    bond_distance_matrix: Tensor = field(metadata={"ragged_dims": (0, 1)})
    chiral_constraints: Tensor = field(metadata={"ragged_dims": (0,)})
    atom_frame_indices: Tensor = field(metadata={"ragged_dims": (0,)})
    template_1d_features: Tensor = field(metadata={"ragged_dims": (1,)})
    template_2d_features: Tensor = field(metadata={"ragged_dims": (1, 2)})
    template_coordinates: Tensor = field(metadata={"ragged_dims": (1,)})
    template_torsion_features: Tensor = field(metadata={"ragged_dims": (1,)})
    template_pair_mask: Tensor = field(metadata={"ragged_dims": (1, 2)})
    same_chain_indicator: Tensor = field(metadata={"ragged_dims": (0, 1)})
    element_index: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    small_molecule_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    previous_msa_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    previous_pair_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    previous_state_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    recycle_coordinate_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0, 1)})
    motif_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    symmetry_ids: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    symmetry_subunit_map: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    symmetry_rotations: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    symmetry_metadata: Any = field(default=None, metadata={"ragged_dims": ()})


class RosettaFoldAAOutput(TensorCollection):
    r"""
    Predictions and confidence readouts from one RoseTTAFold All-Atom pass.

    Attributes:
        coordinates: Final all-atom coordinates with shape ``(B, L, 36, 3)`` in angstroms.
        frame_updates: Stacked backbone-frame updates with shape ``(B, S, L, 3, 3)``.
        torsion_updates: Stacked torsion-angle updates with shape ``(B, S, L, 20, 2)``.
        distogram_logits: Token-pair distance logits with shape ``(B, num_distance_bins, L, L)``.
        omega_logits: Planar-orientation logits with shape ``(B, num_omega_bins, L, L)``.
        theta_logits: Dihedral-orientation logits with shape ``(B, num_theta_bins, L, L)``.
        phi_logits: Dihedral-orientation logits with shape ``(B, num_phi_bins, L, L)``.
        masked_token_logits: Masked canonical token logits with shape
            ``(B, len(TOKENS), N * L)``.
        pae_logits: Predicted aligned error logits with shape ``(B, num_pae_bins, L, L)``.
        pde_logits: Predicted distance error logits with shape ``(B, num_pde_bins, L, L)``.
        binder_probability: Binder probability with shape ``(B, 1)``.
        plddt_logits: Per-token pLDDT-bin logits with shape ``(B, num_plddt_bins, L)``.
        msa: Final seed MSA representation with shape ``(B, L, msa_size)``.
        pair: Final pair representation with shape ``(B, L, L, pair_size)``.
        state: Final single-state representation with shape ``(B, L, state_size)``.
        frame_quaternions: Optional frame quaternion updates.

    Notes:
        Nested inputs return nested token, pair, MSA, template, and atom fields; the
        per-target ``binder_probability`` stays dense ``(B, 1)``. pLDDT, PAE, PDE, and
        distogram properties decode over dense or nested values preserving layout.
    """

    coordinates: Tensor
    frame_updates: Tensor
    torsion_updates: Tensor
    distogram_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor
    masked_token_logits: Tensor
    pae_logits: Tensor
    pde_logits: Tensor
    binder_probability: Tensor
    plddt_logits: Tensor
    msa: Tensor
    pair: Tensor
    state: Tensor
    frame_quaternions: Tensor | None = None

    @property
    def logits(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""Return distance and orientation logits in canonical order."""
        return self.distogram_logits, self.omega_logits, self.theta_logits, self.phi_logits

    @property
    def plddt(self) -> Tensor | NestedTensor:
        r"""Decode expected per-token pLDDT in ``[0, 1]`` from the confidence logits."""
        logits = self.plddt_logits
        num_plddt_bins = int(logits.shape[1])
        bins = torch.linspace(1.0 / num_plddt_bins, 1.0, num_plddt_bins, device=logits.device, dtype=logits.dtype)
        return _decode_bin_logits(logits, bins, keep_bin_axis=False)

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
    def distogram_probabilities(self) -> Tensor | NestedTensor:
        r"""Return distance-bin probabilities on shape ``(B, num_distance_bins, L, L)``."""
        return _decode_bin_logits(self.distogram_logits, None, keep_bin_axis=True)
