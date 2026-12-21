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

r"""PyTorch RFdiffusion2 model."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import field
from functools import cache, partial
from typing import Any, NamedTuple, cast

import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from tensordict import tensorclass
from torch import Tensor, nn

from ...chemistry import profile as chemistry_profile
from ...chemistry.payload import ChemistryProfile, load_chemistry_state
from ...chemistry.profile import (
    chemistry_row_ids,
    element_chemistry_row_start,
    element_class_count,
    get_chem_data,
    lennard_jones_correction_parameters,
    lennard_jones_parameters,
)
from ...data import residue_constants
from ...data.tokenization import (
    STANDARD_AMINO_ACID_TOKENS,
    STANDARD_DNA_TOKENS,
    STANDARD_RNA_TOKENS,
    TOKEN_INDEX,
    TOKENS,
)
from ...errors import RequestRef, fail
from ...functions.atom.coordinates import atom_frame_index, reference_frame_coordinates
from ...functions.chemistry import (
    angle_features,
    dihedral_features,
    is_dna_token,
    is_nucleic_token,
    is_protein_token,
    is_rna_token,
)
from ...functions.diffusion.igso3 import so3_exp_map, so3_log_map
from ...functions.diffusion.sampling import draw_normal_like
from ...functions.geometry import (
    apply_rigid_transform,
    backbone_frame,
    dihedral_angle,
    frames_to_atom14_positions,
    make_axis_rotation,
    make_rotation_x,
    make_rotation_z,
    quaternion_to_rotation,
    torsion_angles_to_frames,
)
from ...functions.neighbors import make_full_graph, make_topk_graph
from ...functions.radial import uniform_radial_basis
from ...metrics import plddt_from_logits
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
    RfDiffusion2ConditionsConfig,
    RfDiffusion2Config,
    RfDiffusion2ExtraFeatureParamsConfig,
    RfDiffusion2Se3Config,
)


class RfDiffusion2Model(Model):
    r"""
    Design all-atom biomolecular structures and sequences with RFdiffusion2.

    Training ``forward`` accepts [`RfDiffusion2Input`][] and returns [`RfDiffusion2Output`][].
    Sampling returns [`RfDiffusion2SamplingOutput`][].
    [`RfDiffusion2Pipeline`][ofoldx.models.rfdiffusion2.RfDiffusion2Pipeline] prepares inputs and
    decodes sampling tensors into public design results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        The model operates on canonical OFoldX token classes and all-atom token slots. Dense
        inputs carry a leading batch axis; ragged inputs use batch-first ``NestedTensor`` fields
        over token axes (pair fields over both token axes). Sampling integrates the reverse
        flow-matching equation around the fixed motif given by ``motif_mask``.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rfdiffusion2 import RfDiffusion2Config, RfDiffusion2Model
        >>> with torch.device("meta"):
        ...     model = RfDiffusion2Model(RfDiffusion2Config())
        >>> model.training
        True
    """

    config_class = RfDiffusion2Config
    config: RfDiffusion2Config

    def __init__(self, config: RfDiffusion2Config | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        model_config = config.model
        preprocess = config.preprocess
        se3 = _se3_parameters(model_config.se3)
        refiner_se3 = _se3_parameters(model_config.refiner_se3)
        chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
        chemistry_state = load_chemistry_state(ChemistryProfile.ALL_ATOM_CIF_TRP)
        self.state_size = se3["output_scalar_size"]
        self.use_atom_frames = model_config.use_atom_frames
        self.get_quaternion = model_config.get_quaternion
        self.freeze_track_motif = model_config.freeze_track_motif
        self.recycling_type = model_config.recycling_type
        self.template_single_channels = preprocess.single_feature_channels
        self.template_pair_channels = preprocess.template_pair_channels
        self.template_count = model_config.template_count
        self.translation_noise_scale = model_config.translation_noise_scale
        self.coordinate_converter = RfDiffusion2CoordinateConverter()

        self.msa_embeddings = RfDiffusion2MsaEmbeddings(
            msa_size=model_config.msa_size,
            pair_size=model_config.pair_size,
            state_size=self.state_size,
            use_same_chain=model_config.use_same_chain,
            enable_same_chain=model_config.enable_same_chain,
        )
        self.extra_msa_embeddings = RfDiffusion2ExtraMsaEmbeddings(
            msa_size=model_config.extra_msa_size,
            input_size=len(TOKENS) + 3,
        )
        self.bond_embeddings = RfDiffusion2BondEmbeddings(pair_size=model_config.pair_size)
        self.recycling = _recycling_modules[model_config.recycling_type](
            msa_size=model_config.msa_size,
            pair_size=model_config.pair_size,
            state_size=self.state_size,
        )
        self.template_embeddings = RfDiffusion2TemplateEmbedder(
            template_single_channels=self.template_single_channels,
            template_pair_channels=self.template_pair_channels,
            pair_size=model_config.pair_size,
            state_size=self.state_size,
            template_size=model_config.template_size,
            num_blocks=model_config.num_template_blocks,
            num_attention_heads=model_config.num_template_attention_heads,
            head_size=model_config.template_hidden_size,
            dropout=model_config.template_dropout,
        )
        self.trunk = RfDiffusion2Trunk(
            num_extra_blocks=model_config.num_extra_blocks,
            num_main_blocks=model_config.num_main_blocks,
            num_refinement_blocks=model_config.num_refinement_blocks,
            msa_size=model_config.msa_size,
            extra_msa_size=model_config.extra_msa_size,
            pair_size=model_config.pair_size,
            hidden_size=model_config.hidden_size,
            extra_msa_hidden_size=model_config.extra_msa_hidden_size,
            num_msa_attention_heads=model_config.num_msa_attention_heads,
            num_pair_attention_heads=model_config.num_pair_attention_heads,
            se3=se3,
            refiner_se3=refiner_se3,
            dropout=model_config.dropout,
            all_atom_mask=chemistry.allatom_mask,
            lennard_jones_parameters=lennard_jones_parameters(ChemistryProfile.ALL_ATOM_CIF_TRP),
            lennard_jones_correction_parameters=lennard_jones_correction_parameters(ChemistryProfile.ALL_ATOM_CIF_TRP),
            num_bonds=chemistry_state["num_bonds"],
            lennard_jones_linear=model_config.lennard_jones_linear,
            use_chiral_gradients=model_config.use_chiral_gradients,
            use_lennard_jones_gradients=model_config.use_lennard_jones_gradients,
            use_same_chain=model_config.use_same_chain,
            enable_same_chain=model_config.enable_same_chain,
            refinement_top_k=model_config.refinement_top_k,
            coordinate_converter=self.coordinate_converter,
        )
        self.distogram_head = RfDiffusion2DistanceHead(model_config.pair_size)
        self.sequence_head = RfDiffusion2SequenceHead(model_config.msa_size, dropout=model_config.dropout)
        self.plddt_head = RfDiffusion2LddtHead(self.state_size)
        self.pae_head = RfDiffusion2PaeHead(model_config.pair_size)
        self.pde_head = RfDiffusion2PaeHead(model_config.pair_size)
        self.binder_head = RfDiffusion2PaeBinderHead()

        diffuser = config.diffuser
        self.sampling_translation_schedule = _FlowSchedule(
            diffuser.translation_schedule.sampling_schedule,
            diffuser.translation_schedule.rate,
        )
        self.sampling_rotation_schedule = _FlowSchedule(
            diffuser.rotation_schedule.sampling_schedule,
            diffuser.rotation_schedule.rate,
        )
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize custom embedding, track, recycling, and prediction-head weights."""
        _initialize_parameters(self.msa_embeddings)
        _initialize_parameters(self.extra_msa_embeddings)
        _initialize_parameters(self.bond_embeddings)
        for block in self.template_embeddings.template_pair_stack.blocks:
            _initialize_parameters(block)  # type: ignore
        _initialize_parameters(self.template_embeddings.template_pair_stack)
        _initialize_parameters(self.template_embeddings)
        _initialize_parameters(self.recycling)  # type: ignore
        for block in (*self.trunk.extra_blocks, *self.trunk.main_blocks):
            _initialize_parameters(block.msa_update)
            _initialize_parameters(block.msa_to_pair)
            _initialize_parameters(block.pair_update)
            _initialize_parameters(block.structure_update)
        if self.trunk.num_refinement_blocks > 0:
            _initialize_parameters(self.trunk.refiner)
        _initialize_head_parameters(self.distogram_head)
        _initialize_head_parameters(self.sequence_head)
        _initialize_head_parameters(self.plddt_head)
        _initialize_head_parameters(self.pae_head)
        _initialize_head_parameters(self.pde_head)
        _initialize_head_parameters(self.binder_head)
        for module in self.trunk.modules():
            if isinstance(module, RfDiffusion2TorsionHead):
                _initialize_sidechain_head(module)

    def forward(
        self,
        input: RfDiffusion2Input,
        *,
        time: Tensor | None = None,
        num_recycles: int | None = None,
        pair_crop: int = -1,
        graph_top_k: int = 0,
    ) -> RfDiffusion2Output:
        r"""
        Run one differentiable RFdiffusion2 prediction pass.

        Dense inputs carry a leading batch axis ``B``. Ragged inputs store token-axis fields as
        batch-first ``NestedTensor`` values; ragged outputs retain the same batch order.

        Args:
            input: Prepared RFdiffusion2 input features, either dense batched or ragged nested.
            time: Optional normalized flow time with shape ``(B,)`` or a scalar overriding
                ``input.timestep``.
            num_recycles: Number of trunk cycles.

        Returns:
            Predicted clean coordinates, auxiliary logits, and flow-matching scores.

        Raises:
            InvalidRequestError: If ``num_recycles`` is not positive.
        """
        if num_recycles is None:
            num_recycles = self.config.inference.num_recycles
        num_recycles = int(num_recycles)
        if num_recycles < 1:
            fail("value_invalid", RequestRef("num_recycles", str(num_recycles)), minimum=1)
        features = self._prepro(input, time)
        trunk = self._run_trunk(features, pair_crop=pair_crop, graph_top_k=graph_top_k)
        for _cycle in range(1, num_recycles):
            trunk = self._run_trunk(
                features,
                previous_latent_msa=trunk.msa[:, 0],
                previous_pair=trunk.pair,
                previous_state=trunk.state,
                pair_crop=pair_crop,
                graph_top_k=graph_top_k,
            )
        return self._score_output(trunk, input, time=features.flow_time)

    @torch.inference_mode()
    def sample(
        self,
        input: RfDiffusion2Input,
        *,
        num_sampling_steps: int | None = None,
        self_conditioning: bool | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfDiffusion2SamplingOutput:
        r"""
        Sample structures and sequences with upstream reverse flow matching.

        Dense batches and ragged ``NestedTensor`` batches run as full batches. All stochastic draws
        use one generator stream in packed token order, independent of dense versus nested storage
        layout. ``self_conditioning=None`` resolves to the configured default (false for the released
        checkpoint); an explicit ``True`` always enables template-1 self-conditioning.

        Args:
            input: Prepared candidate input, either dense batched or ragged nested.
            num_sampling_steps: Number of reverse integration steps.
            self_conditioning: Whether previous predictions update template 1 on subsequent steps.
            return_trajectory: Whether to record every step's prediction and update.
            generator: Optional random generator shared across the batch.

        Returns:
            Sampled coordinates, decoded sequence tokens, confidence fractions, and optional trajectory.
        """
        steps = (
            self.config.diffuser.sampler.num_sampling_steps if num_sampling_steps is None else int(num_sampling_steps)
        )
        if steps < 1:
            fail("value_invalid", RequestRef("num_sampling_steps", str(steps)), minimum=1)
        if self_conditioning is None:
            use_self_conditioning = bool(self.config.inference.structure_self_conditioning)
        else:
            use_self_conditioning = bool(self_conditioning)
        dtype = self.msa_embeddings.msa_projection.weight.dtype
        was_training = self.training
        self.eval()
        try:
            chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
            token_reference = input.chain_index
            nested = isinstance(token_reference, NestedTensor)
            batch = int(token_reference.shape[0])
            device = input.residue_type_features.device
            token_batch = (
                cast(NestedTensor, token_reference).packed_batch_indices(
                    device=token_reference.device, dtype=torch.long
                )
                if nested
                else torch.arange(batch, device=token_reference.device, dtype=torch.long).repeat_interleave(
                    int(token_reference.shape[1])
                )
            )
            flat_orig = _flatten_token(input.coordinates).to(device=device, dtype=dtype)
            flat_mask = _flatten_token(input.coordinate_mask).to(device=device, dtype=torch.bool)
            flat_motif = _flatten_token(input.motif_mask).to(device=device, dtype=torch.bool)
            flat_is_diffused = ~flat_motif
            canonical_ids, _, _, _ = _resolve_canonical_tokens(input)
            small_molecule_mask = _resolve_element_mask(input, canonical_ids)
            flat_is_atom = _flatten_token(small_molecule_mask).bool()
            dense_length = int(input.coordinates.shape[1])

            def wrap_coordinates(flat: Tensor) -> Tensor:
                if nested:
                    return input.coordinates.packed_with_static_tail(flat)  # type: ignore
                return flat.reshape(batch, dense_length, flat.shape[-2], flat.shape[-1])

            def wrap_tokens(flat: Tensor) -> Tensor:
                if nested:
                    return token_reference.packed_with_static_tail(flat)  # type: ignore
                return flat.reshape(batch, dense_length, *flat.shape[1:])

            current_flat = self._initial_state(
                input,
                batch=batch,
                token_batch=token_batch,
                flat_orig=flat_orig,
                flat_is_atom=flat_is_atom,
                flat_is_diffused=flat_is_diffused,
                generator=generator,
            )
            previous_backbone: Tensor | None = None
            last_output: RfDiffusion2Output | None = None
            last_pred_flat: Tensor | None = None
            trajectory_times: list[Tensor] = []
            trajectory_clean: list[Tensor] = []
            trajectory_next: list[Tensor] = []
            trajectory_confidence: list[Tensor] = []
            for step in range(steps):
                progress = float(step) / float(steps)
                time = torch.full((batch,), 1.0 - progress, dtype=dtype, device=device)
                step_input = input.clone(recurse=False)  # type: ignore
                step_input.coordinates = wrap_coordinates(current_flat)
                step_input.timestep = time
                if use_self_conditioning and previous_backbone is not None:
                    step_input.self_condition = wrap_tokens(previous_backbone)
                else:
                    step_input.self_condition = None
                output = self.forward(step_input, num_recycles=1)
                last_output = output
                last_pred_flat = _flatten_token(output.coordinates).to(device=device, dtype=dtype)
                out_steps = int(output.rigid_rotations.shape[1])  # type: ignore
                predicted_rotation = _flatten_step_field(output.rigid_rotations, out_steps)[:, -1]  # type: ignore
                predicted_translation = _flatten_step_field(output.rigid_translations, out_steps)[:, -1]  # type: ignore
                current_rotation, current_translation = _rigid_frames_from_atom14(current_flat)
                rotation_displacement = so3_log_map(current_rotation.transpose(-1, -2) @ predicted_rotation)
                translation_displacement = predicted_translation - current_translation
                translation_dt = self.sampling_translation_schedule.get_dt(time, steps).to(device=device, dtype=dtype)
                rotation_dt = self.sampling_rotation_schedule.get_dt(time, steps).to(device=device, dtype=dtype)
                new_translation = current_translation + translation_displacement * translation_dt[token_batch][:, None]
                new_rotation = current_rotation @ so3_exp_map(rotation_displacement * rotation_dt[token_batch][:, None])
                next_flat = _atom14_from_rigid(new_rotation, new_translation, generator=generator)
                fixed = ~flat_is_diffused
                if bool(fixed.any()):
                    heavy = int(chemistry.NHEAVY)
                    next_flat[fixed, :heavy] = current_flat[fixed, :heavy]
                if return_trajectory:
                    trajectory_times.append(time)
                    trajectory_clean.append(output.coordinates)
                    trajectory_next.append(wrap_coordinates(next_flat))
                    trajectory_confidence.append(_plddt_fraction(output.lddt_logits))
                previous_backbone = _flatten_step_field(output.backbone_frames, out_steps)[:, -1]
                current_flat = next_flat
            if last_output is None or last_pred_flat is None:
                raise RuntimeError("RFdiffusion2 sampling requires at least one step")
            final_flat = last_pred_flat.clone()
            restore = flat_mask & (~flat_is_diffused)[:, None]
            if bool(restore.any()):
                final_flat[restore] = flat_orig[restore]
            plddt_fraction = _plddt_fraction(last_output.plddt_logits)
            sequence_logits = last_output.sequence_logits
            if nested:
                raw_indices = sequence_logits.values().argmax(dim=-1)
                sequence_indices = wrap_tokens(raw_indices)
            else:
                sequence_indices = sequence_logits.argmax(dim=-1)
            sequence_onehot = _one_hot(sequence_indices, len(TOKENS), dtype=dtype)
            trajectory = None
            if return_trajectory:

                def stack_step(values: list[Tensor]) -> Tensor:
                    return torch.stack(list(reversed(values)), dim=1)

                trajectory = RfDiffusion2Trajectory(
                    timesteps=stack_step(trajectory_times),
                    plddt_fraction=stack_step(trajectory_confidence),
                    predicted_clean_coordinates=stack_step(trajectory_clean),
                    next_step_coordinates=stack_step(trajectory_next),
                    batch_size=[batch],
                )
            return RfDiffusion2SamplingOutput(
                coordinates=wrap_coordinates(final_flat),
                sequence=sequence_onehot,
                plddt_fraction=plddt_fraction,
                trajectory=trajectory,
                sequence_indices=sequence_indices,
                backbone_coordinates=wrap_coordinates(final_flat[:, :3, :]),
                batch_size=[batch],
            )
        finally:
            self.train(was_training)

    @property
    def num_atom_slots(self) -> int:
        r"""Number of all-atom slots processed by the chemical tables."""
        return int(get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).NTOTAL)

    def _initial_state(
        self,
        input: RfDiffusion2Input,
        *,
        batch: int,
        token_batch: Tensor,
        flat_orig: Tensor,
        flat_is_atom: Tensor,
        flat_is_diffused: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        r"""Draw the upstream flow-matching marginal state with OT-aligned translation noise and IGSO(3) rotations."""
        device = flat_orig.device
        dtype = flat_orig.dtype
        total = int(flat_orig.shape[0])
        # Translation noise: centered Gaussian in Angstrom (10x nm units) aligned per item to target CA cloud.
        noise = _draw_randn((total, 3), generator=generator, device=device, dtype=dtype)
        if bool(self.config.diffuser.center_noise_sample):
            counts = torch.bincount(token_batch, minlength=batch).to(dtype=dtype).clamp_min(1.0)
            mean = (
                torch.zeros((batch, 3), dtype=dtype, device=device).index_add_(0, token_batch, noise) / counts[:, None]
            )
            noise = noise - mean[token_batch]
        noise = noise * float(self.translation_noise_scale)
        # Rotation noise: draw IGSO(3) sigma=1.5 axes and uniforms before fake-frame legs.
        noise_rotation = _igso3_sample_rotations(total, generator=generator, device=device, dtype=dtype)
        legged = _add_fake_frame_legs(flat_orig, flat_is_atom, generator=generator)
        target_rotation, target_translation = _rigid_frames_from_atom14(legged)
        valid_frames = torch.isfinite(target_rotation).all(dim=(-1, -2)) & (_linalg_det(target_rotation).abs() > 0.5)
        if not bool(valid_frames.all()):
            eye = torch.eye(3, device=device, dtype=dtype).expand_as(target_rotation).clone()
            target_rotation = torch.where(valid_frames[:, None, None], target_rotation, eye)
            target_translation = torch.where(
                valid_frames[:, None], target_translation, torch.zeros_like(target_translation)
            )
        aligned_noise = _align_translation_noise_per_item(noise, target_translation, token_batch, batch)
        rotations = target_rotation @ noise_rotation
        uncond = _atom14_from_rigid(rotations, aligned_noise, generator=generator)
        # Conditional restoration: motif tokens receive idealized original atom14 coordinates.
        ideal_motif = _idealize_peptide_frames(flat_orig, flat_is_atom, generator=generator)
        fixed = ~flat_is_diffused
        if bool(fixed.any()):
            uncond[fixed] = ideal_motif[fixed]
        return uncond

    def _prepro(self, input: RfDiffusion2Input, time: Tensor | None = None) -> _TrunkFeatures:
        r"""Build canonical-vocabulary MSA, template, geometry, and torsion features for dense or nested inputs."""
        chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
        device = input.residue_type_features.device
        dtype = self.msa_embeddings.msa_projection.weight.dtype
        canonical_ids, masked_ids, element_ids, visible = _resolve_canonical_tokens(input)
        nested = isinstance(masked_ids, NestedTensor)
        token_reference = input.residue_type_features
        batch_size = int(token_reference.shape[0])
        flat_ids = _flatten_token(masked_ids).long()
        total_tokens = int(flat_ids.shape[0])
        flat_canonical = _flatten_token(canonical_ids).long()
        flat_visible = _flatten_token(visible).bool()
        flat_element = (
            _flatten_token(element_ids).long()
            if element_ids is not None
            else torch.full_like(flat_ids, element_class_count())
        )
        token_batch = (
            cast(NestedTensor, token_reference).packed_batch_indices(device=token_reference.device, dtype=torch.long)
            if nested
            else torch.arange(batch_size, device=token_reference.device, dtype=torch.long).repeat_interleave(
                int(token_reference.shape[1])
            )
        )
        if input.chemistry_rows is not None:
            flat_rows = _flatten_token(input.chemistry_rows.to(device=device, dtype=torch.long)).long()
        else:
            flat_rows = chemistry_row_ids(flat_canonical, ChemistryProfile.ALL_ATOM_CIF_TRP)
            if element_ids is not None:
                has_element = (
                    (flat_element >= 0)
                    & (flat_element < element_class_count())
                    & (flat_canonical == TOKEN_INDEX["OTHER"])
                )
                element_row_start = element_chemistry_row_start()
                flat_rows = torch.where(has_element, flat_element + element_row_start, flat_rows)
        flat_has_element = (flat_element >= 0) & (flat_element < element_class_count())

        coordinates = input.coordinates.to(device=device, dtype=dtype)
        coordinate_mask = input.coordinate_mask.to(device=device, dtype=torch.bool)
        motif = input.motif_mask.to(device=device, dtype=torch.bool)
        flat_coordinates = coordinates.values() if nested else coordinates.reshape(total_tokens, *coordinates.shape[2:])
        flat_mask = (
            coordinate_mask.values() if nested else coordinate_mask.reshape(total_tokens, *coordinate_mask.shape[2:])
        )
        flat_motif = _flatten_token(motif).bool()
        flat_chain = _flatten_token(input.chain_index.to(device=device, dtype=torch.long)).long()
        flat_residue = _flatten_token(input.residue_index.to(device=device, dtype=torch.long)).long()
        residue_flat = flat_residue
        row_token, col_token = _pair_token_indices(token_reference)
        chain_pair_flat = (flat_chain[row_token] == flat_chain[col_token]).long()
        small_molecule_mask = _resolve_element_mask(input, canonical_ids)
        flat_is_atom = _flatten_token(small_molecule_mask).bool()
        masked_token_ids = torch.full_like(flat_canonical, TOKEN_INDEX["OTHER"])
        masked_token_ids = torch.where(
            is_protein_token(flat_canonical), torch.full_like(masked_token_ids, TOKEN_INDEX["<mask>"]), masked_token_ids
        )
        masked_token_ids = torch.where(
            is_dna_token(flat_canonical),
            torch.full_like(masked_token_ids, TOKEN_INDEX["DNA_X"]),
            masked_token_ids,
        )
        masked_token_ids = torch.where(
            is_rna_token(flat_canonical),
            torch.full_like(masked_token_ids, TOKEN_INDEX["RNA_X"]),
            masked_token_ids,
        )
        masked_rows = chemistry_row_ids(masked_token_ids, ChemistryProfile.ALL_ATOM_CIF_TRP)
        flat_chemistry_rows = torch.where(flat_visible | flat_is_atom, flat_rows, masked_rows)
        chemistry_rows = _wrap_token_like(canonical_ids, flat_chemistry_rows)

        if time is None:
            if input.timestep is None:
                time = torch.zeros((batch_size,), dtype=dtype, device=device)
            else:
                time = input.timestep.to(device=device, dtype=dtype)
        else:
            time = time.to(device=device, dtype=dtype)
        if time.ndim == 0:
            time = time.reshape(1)
        if time.numel() == 1 and batch_size > 1:
            time = time.expand(batch_size)
        time = time.reshape(-1)
        token_time_flat = time[token_batch].to(device=device, dtype=dtype)

        is_diffused_flat = ~flat_motif
        work_flat = flat_coordinates.clone()
        is_nucl_flat = ((flat_canonical >= TOKEN_INDEX["RNA_A"]) & (flat_canonical <= TOKEN_INDEX["RNA_X"])) | (
            (flat_canonical >= TOKEN_INDEX["DNA_A"]) & (flat_canonical <= TOKEN_INDEX["DNA_X"])
        )
        polymer = ~flat_is_atom
        backbone_slots = len(("N", "CA", "C"))
        protein_slots = int(residue_constants.AMINO_ACID_ATOM14_MASK.shape[1])
        heavy_slots = int(chemistry.NHEAVY)
        diffused_protein = is_diffused_flat & polymer
        if bool(diffused_protein.any()):
            work_flat[diffused_protein, backbone_slots:, :] = float("nan")
        motif_protein = (~is_diffused_flat) & polymer & ~is_nucl_flat
        if bool(motif_protein.any()):
            work_flat[motif_protein, protein_slots:, :] = 0.0
            missing = ~flat_mask[motif_protein, backbone_slots:protein_slots]
            vals = work_flat[motif_protein, backbone_slots:protein_slots, :]
            vals = torch.where(missing[..., None], torch.full_like(vals, float("nan")), vals)
            work_flat[motif_protein, backbone_slots:protein_slots, :] = vals
        motif_na = (~is_diffused_flat) & is_nucl_flat
        if bool(motif_na.any()):
            work_flat[motif_na, heavy_slots:, :] = 0.0
            missing = ~flat_mask[motif_na, backbone_slots:heavy_slots]
            vals = work_flat[motif_na, backbone_slots:heavy_slots, :]
            vals = torch.where(missing[..., None], torch.full_like(vals, float("nan")), vals)
            work_flat[motif_na, backbone_slots:heavy_slots, :] = vals
        if bool(flat_is_atom.any()):
            diff_lig = flat_is_atom & is_diffused_flat
            if bool(diff_lig.any()):
                work_flat[diff_lig, backbone_slots:protein_slots, :] = float("nan")
            model_lig = flat_is_atom & ~is_diffused_flat
            if bool(model_lig.any()):
                missing = ~flat_mask[model_lig, 1]
                vals = work_flat[model_lig, 1, :]
                work_flat[model_lig, 1, :] = torch.where(missing[:, None], torch.full_like(vals, float("nan")), vals)
            work_flat[flat_is_atom, protein_slots:, :] = 0.0
        working_coordinates = _wrap_token_like(canonical_ids, work_flat)
        atom_tokens = _wrap_token_like(canonical_ids, flat_is_atom)

        token_onehot = _one_hot(masked_ids, len(TOKENS), dtype=dtype)
        if bool(flat_has_element.any()):
            element_positions = _wrap_token_like(canonical_ids, flat_has_element)
            token_onehot = token_onehot * (~element_positions).to(dtype=dtype)[..., None]
        nterm, cterm = _terminus_flags(input, small_molecule_mask, batch_size, device)
        nterm = nterm.to(device=device, dtype=dtype)
        cterm = cterm.to(device=device, dtype=dtype)
        zero_2 = _wrap_token_like(canonical_ids, torch.zeros((total_tokens, 2), dtype=dtype, device=device))
        latent_flat = torch.cat(
            (token_onehot, token_onehot, zero_2, nterm[..., None], cterm[..., None]),
            dim=-1,
        )
        zero_1 = _wrap_token_like(canonical_ids, torch.zeros((total_tokens, 1), dtype=dtype, device=device))
        full_flat = torch.cat((token_onehot, zero_1, nterm[..., None], cterm[..., None]), dim=-1)
        if nested:
            latent_msa = torch.stack((latent_flat,), dim=1)
            full_msa = torch.stack((full_flat,), dim=1)
        else:
            latent_msa = latent_flat.unsqueeze(1)
            full_msa = full_flat.unsqueeze(1)

        extra_channels = self.template_single_channels - (len(TOKENS) + 1)
        if input.extra_token_features is not None:
            extra = input.extra_token_features.to(device=device, dtype=dtype)
            if int(extra.shape[-1]) != extra_channels:
                fail(
                    "value_invalid",
                    RequestRef("extra_token_features", str(tuple(extra.shape))),
                    expected=extra_channels,
                )
        elif extra_channels:
            extra = _extra_single_features(
                canonical_ids,
                small_molecule_mask,
                time,
                self.config.preprocess.extra_features,
                self.config.inference.conditions,
            )
        else:
            extra = _wrap_token_like(canonical_ids, torch.zeros((total_tokens, 0), dtype=dtype, device=device))

        template_time = _wrap_token_like(canonical_ids, token_time_flat)
        confidence = torch.where(
            _wrap_token_like(canonical_ids, ~is_diffused_flat),
            torch.ones_like(template_time),
            1.0 - template_time,
        )
        template_ids_flat = torch.where(
            flat_ids == TOKEN_INDEX["<mask>"], torch.full_like(flat_ids, TOKEN_INDEX["X"]), flat_ids
        )
        template_ids = _wrap_token_like(canonical_ids, template_ids_flat)
        template_onehot = _one_hot(template_ids, len(TOKENS), dtype=dtype)
        if bool(flat_has_element.any()):
            element_mask = _wrap_token_like(canonical_ids, flat_has_element)
            template_onehot = template_onehot * (~element_mask).to(dtype=dtype)[..., None]
        template_single0 = torch.cat((template_onehot, confidence[..., None], extra), dim=-1)
        negative_confidence = _wrap_token_like(
            canonical_ids, torch.full((total_tokens,), -1.0, dtype=dtype, device=device)
        )
        template_single1 = torch.cat((template_onehot, negative_confidence[..., None], extra), dim=-1)

        pair_reference = input.token_bond_types.to(device=device, dtype=torch.long)
        frame_atom_index = input.frame_atom_index.to(device=device, dtype=torch.long)
        pair0, mask0 = _coordinates_to_template_2d(
            working_coordinates,
            pair_reference,
            atom_tokens,
            frame_atom_index,
            use_cb=self.config.preprocess.use_cbeta_pair_distance,
        )
        flat_center0 = work_flat[:, 1, :]
        if input.self_condition is not None:
            self_cond = input.self_condition.to(device=device, dtype=dtype)
            sc_flat = (
                self_cond.values()
                if isinstance(self_cond, NestedTensor)
                else self_cond.reshape(total_tokens, *self_cond.shape[2:])
            )
            if sc_flat.shape[-1] != 3 or sc_flat.shape[-2] not in (backbone_slots, chemistry_profile.NTOTAL):
                fail("value_invalid", RequestRef("self_condition", str(tuple(self_cond.shape))))
            sc_backbone = sc_flat[..., :backbone_slots, :]
            full_sc = flat_coordinates.new_zeros((total_tokens, chemistry_profile.NTOTAL, 3))
            full_sc[:, :backbone_slots, :] = sc_backbone
            self_coordinates = _wrap_token_like(canonical_ids, full_sc)
            pair1, mask1 = _coordinates_to_template_2d(
                self_coordinates,
                pair_reference,
                atom_tokens,
                frame_atom_index,
                use_cb=self.config.preprocess.use_cbeta_pair_distance,
            )
            flat_center1 = sc_backbone[:, 1, :]
        else:
            pair1 = pair0 * 0
            mask1 = mask0
            flat_center1 = torch.zeros_like(flat_center0)
        center0 = _wrap_token_like(canonical_ids, flat_center0)
        center1 = _wrap_token_like(canonical_ids, flat_center1)

        backbone = _wrap_token_like(canonical_ids, work_flat[:, :3, :])
        torsions, _alternate, torsion_mask, _planar = _get_torsions_tokens(
            self.coordinate_converter, working_coordinates, template_ids
        )
        if nested:
            tvals = torsions.values()
            mvals = torsion_mask.values().to(dtype=dtype)
            alpha_flat = torch.cat((tvals, mvals[..., None]), dim=-1).reshape(total_tokens, -1)
            alpha_field = _wrap_token_like(canonical_ids, alpha_flat)
        else:
            alpha_field = torch.cat((torsions, torsion_mask.to(dtype=dtype)[..., None]), dim=-1).reshape(
                batch_size, -1, 3 * chemistry.NTOTALDOFS
            )
        torsion_features = torsions

        templates = self.template_count
        if nested:
            flat_token_reference = input.residue_type_features.repeat_interleave(templates, dim=0)
            flat_pair_reference = pair_reference.repeat_interleave(templates, dim=0)
            single_features = _flatten_template_fields(
                [template_single0, template_single1], flat_token_reference, templates  # type: ignore
            )
            pair_features = _flatten_template_fields([pair0, pair1], flat_pair_reference, templates, pair=True)  # type: ignore
            template_pair_mask = _flatten_template_fields([mask0, mask1], flat_pair_reference, templates, pair=True)  # type: ignore
            template_center_coordinates = _flatten_template_fields([center0, center1], flat_token_reference, templates)  # type: ignore
            template_torsion_features = _flatten_template_fields(
                [alpha_field, alpha_field], flat_token_reference, templates  # type: ignore
            )
        else:
            single_features = torch.stack((template_single0, template_single1), dim=1)
            pair_features = torch.stack((pair0, pair1), dim=1)
            template_pair_mask = torch.stack((mask0, mask1), dim=1)
            template_center_coordinates = torch.stack((center0, center1), dim=1)
            template_torsion_features = torch.stack((alpha_field, alpha_field), dim=1)

        token_bond_types = input.token_bond_types.to(device=device, dtype=torch.long)
        topological_bond_distances = input.topological_bond_distances.to(device=device, dtype=dtype)
        chain_pair_mask = _wrap_pair_like(token_bond_types, chain_pair_flat)
        residue_field = _wrap_token_like(canonical_ids, residue_flat)
        motif_field = _wrap_token_like(canonical_ids, flat_motif)
        return _TrunkFeatures(
            latent_msa=latent_msa,
            full_msa=full_msa,
            masked_token_ids=masked_ids,
            unmasked_token_ids=masked_ids,
            chemistry_rows=chemistry_rows,
            backbone_coordinates=backbone,
            torsion_features=torsion_features,
            residue_index=residue_field,
            token_bond_types=token_bond_types,
            topological_bond_distances=topological_bond_distances,
            chiral_atom_index=input.chiral_atom_index.to(device=device),
            frame_atom_index=frame_atom_index,
            single_features=single_features,
            pair_features=pair_features,
            template_center_coordinates=template_center_coordinates,
            template_torsion_features=template_torsion_features,
            template_pair_mask=template_pair_mask,
            chain_pair_mask=chain_pair_mask,
            motif_mask=motif_field,
            flow_time=time,
            element_ids=element_ids,
            small_molecule_mask=small_molecule_mask,
        )

    def _run_trunk(
        self,
        features: _TrunkFeatures,
        *,
        previous_latent_msa: Tensor | None = None,
        previous_pair: Tensor | None = None,
        previous_state: Tensor | None = None,
        pair_crop: int = -1,
        graph_top_k: int = 0,
    ) -> RfDiffusion2TrunkOutput:
        r"""Run one pass of the three-track trunk and auxiliary heads."""
        latent_msa = features.latent_msa
        full_msa = features.full_msa
        masked_token_ids = features.masked_token_ids
        backbone_coordinates = features.backbone_coordinates
        dtype = latent_msa.dtype
        device = latent_msa.device

        latent_msa, pair, state = self.msa_embeddings(
            latent_msa,
            masked_token_ids,
            features.residue_index,
            features.token_bond_types,
            features.topological_bond_distances,
            chain_pair_mask=features.chain_pair_mask,
            element_ids=features.element_ids,
            small_molecule_mask=features.small_molecule_mask,
        )
        full_msa = self.extra_msa_embeddings(
            full_msa, masked_token_ids, features.residue_index, element_ids=features.element_ids
        )
        pair = pair + self.bond_embeddings(features.token_bond_types)
        latent_msa = latent_msa.to(dtype)
        pair = pair.to(dtype)
        state = state.to(dtype)
        full_msa = full_msa.to(dtype)

        if previous_latent_msa is None:
            previous_latent_msa = torch.zeros_like(latent_msa[:, 0])
        if previous_pair is None:
            previous_pair = torch.zeros_like(pair)
        if previous_state is None or self.recycling_type == "msa_pair":
            previous_state = torch.zeros_like(state)
        zero_torsions = features.torsion_features * 0
        msa_recycle, pair_recycle, state_recycle = self.recycling(
            previous_latent_msa, previous_pair, backbone_coordinates, previous_state, zero_torsions, None
        )
        latent_msa = torch.cat(
            ((latent_msa[:, 0] + msa_recycle).unsqueeze(1), latent_msa[:, 1:]),
            dim=1,
        )
        pair = pair + pair_recycle
        state = state + state_recycle

        pair, state = self.template_embeddings(
            features.single_features,
            features.pair_features,
            features.template_torsion_features,
            features.template_center_coordinates,
            features.template_pair_mask,
            pair,
            state,
            pair_crop=pair_crop,
            element_ids=features.element_ids,
        )
        motif = (
            features.motif_mask
            if self.freeze_track_motif
            else torch.zeros_like(features.motif_mask, dtype=torch.bool, device=device)
        )
        (
            msa_output,
            pair_output,
            backbone_trajectory,
            torsion_trajectory,
            all_atom_coordinates,
            state,
            quaternion_updates,
        ) = self.trunk(
            features.unmasked_token_ids,
            latent_msa,
            full_msa,
            pair,
            backbone_coordinates,
            state,
            features.residue_index,
            features.token_bond_types,
            features.topological_bond_distances,
            features.chain_pair_mask,
            features.chiral_atom_index,
            motif,
            features.frame_atom_index,
            use_atom_frames=self.use_atom_frames,
            pair_crop=pair_crop,
            top_k=graph_top_k,
            small_molecule_mask=features.small_molecule_mask,
            chemistry_rows=features.chemistry_rows,
        )
        logits = self.distogram_head(pair_output)
        sequence_logits = self.sequence_head(msa_output)
        lddt_logits = self.plddt_head(state)
        aligned_error_logits = self.pae_head(pair_output)
        distance_error_logits = self.pde_head(pair_output + pair_output.permute(0, 2, 1, 3))
        binder_probability = self.binder_head(aligned_error_logits, features.chain_pair_mask)
        # Trajectories are already batch-first from the trunk.
        return RfDiffusion2TrunkOutput(
            logits=logits,
            sequence_logits=sequence_logits,
            aligned_error_logits=aligned_error_logits,
            distance_error_logits=distance_error_logits,
            binder_probability=binder_probability,
            backbone_trajectory=backbone_trajectory,
            torsion_trajectory=torsion_trajectory,
            all_atom_coordinates=all_atom_coordinates,
            lddt_logits=lddt_logits,
            msa=msa_output,
            pair=pair_output,
            state=state,
            quaternion_updates=quaternion_updates,
        )

    def _score_output(
        self,
        trunk: RfDiffusion2TrunkOutput,
        input: RfDiffusion2Input,
        *,
        time: Tensor,
    ) -> RfDiffusion2Output:
        r"""Pack trunk predictions, per-block flow scores, and reconstructed clean coordinates."""
        B = int(input.residue_type_features.shape[0])
        token_reference = input.chain_index
        nested = isinstance(token_reference, NestedTensor)
        (
            current_rotation,
            current_translation,
            rotations_flat,
            translations_flat,
            steps,
        ) = self._trunk_from_rigids(trunk, input)
        translation_scores_flat = translations_flat - current_translation[:, None, :]
        rotation_scores = []
        for index in range(steps):
            relative = current_rotation.transpose(-1, -2) @ rotations_flat[:, index]
            rotation_scores.append(so3_log_map(relative))
        rotation_scores_flat = torch.stack(rotation_scores, dim=1)
        backbone_reference = trunk.backbone_trajectory
        step_reference = (
            backbone_reference[..., 0, :] if nested and trunk.quaternion_updates is None else trunk.quaternion_updates
        )

        def wrap_step(flat: Tensor, reference: Tensor | None) -> Tensor:
            if nested:
                assert isinstance(reference, NestedTensor)
                return reference.packed_with_static_tail(flat)
            batch, length = int(token_reference.shape[0]), int(token_reference.shape[1])
            tail = flat.shape[2:]
            return flat.reshape(batch, length, steps, *tail).permute(0, 2, 1, *range(3, 3 + len(tail)))

        return RfDiffusion2Output(
            coordinates=trunk.all_atom_coordinates,
            backbone_frames=trunk.backbone_trajectory,
            torsions=trunk.torsion_trajectory,
            distogram_logits=trunk.logits[0],
            omega_logits=trunk.logits[1],
            theta_logits=trunk.logits[2],
            phi_logits=trunk.logits[3],
            sequence_logits=trunk.sequence_logits,
            pae_logits=trunk.aligned_error_logits,
            pde_logits=trunk.distance_error_logits,
            binder_probability=trunk.binder_probability,
            plddt_logits=trunk.lddt_logits,
            msa=trunk.msa[:, 0],
            pair=trunk.pair,
            state=trunk.state,
            quaternions=trunk.quaternion_updates if self.get_quaternion else None,
            rotation_scores=wrap_step(rotation_scores_flat, step_reference),
            translation_scores=wrap_step(translation_scores_flat, step_reference),
            rigid_rotations=wrap_step(rotations_flat, backbone_reference),
            rigid_translations=wrap_step(translations_flat, step_reference),
            timesteps=time,
            batch_size=[B],
        )

    def _trunk_from_rigids(
        self, trunk: RfDiffusion2TrunkOutput, input: RfDiffusion2Input
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
        r"""Compose quaternion updates onto the input rigid frames and per-block CA translations."""
        token_reference = input.chain_index
        nested = isinstance(token_reference, NestedTensor)
        flat_coordinates = (
            input.coordinates.values() if nested else input.coordinates.reshape(-1, *input.coordinates.shape[2:])
        )
        current_rotation, current_translation = _rigid_frames_from_atom14(flat_coordinates)
        steps = int(trunk.backbone_trajectory.shape[1])
        backbone_flat = _flatten_step_field(trunk.backbone_trajectory, steps)
        translations_flat = backbone_flat[..., 1, :]
        if trunk.quaternion_updates is None:
            rotations = []
            for index in range(steps):
                frame_rotation, _ = _rigid_frames_from_atom14(backbone_flat[:, index])
                rotations.append(frame_rotation)
            rotations_flat = torch.stack(rotations, dim=1)
        else:
            quaternions = _flatten_step_field(trunk.quaternion_updates, steps)
            rotations = []
            current = current_rotation
            for index in range(steps):
                update = quaternion_to_rotation(quaternions[:, index])
                current = update @ current
                rotations.append(current)
                current = current.detach()
            rotations_flat = torch.stack(rotations, dim=1)
        return current_rotation, current_translation, rotations_flat, translations_flat, steps


class RfDiffusion2CoordinateConverter(nn.Module):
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
        chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
        if not chemistry.params.use_phospate_frames_for_NA:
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


class RfDiffusion2Trunk(nn.Module):
    r"""Iterative MSA, pair, and structure track followed by all-atom SE(3) refinement."""

    _gradient_checkpointing_func: Callable[..., Any] | None = None

    def __init__(
        self,
        num_extra_blocks: int = 4,
        num_main_blocks: int = 32,
        num_refinement_blocks: int = 4,
        msa_size: int = 256,
        extra_msa_size: int = 64,
        pair_size: int = 192,
        hidden_size: int = 32,
        extra_msa_hidden_size: int = 8,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 6,
        se3: dict[str, int] | None = None,
        refiner_se3: dict[str, int] | None = None,
        dropout: float = 0.15,
        all_atom_mask: Tensor | None = None,
        lennard_jones_parameters: Tensor | None = None,
        lennard_jones_correction_parameters: Tensor | None = None,
        num_bonds: Tensor | None = None,
        lennard_jones_linear: float = 0.75,
        use_same_chain: bool = True,
        enable_same_chain: bool = True,
        use_chiral_gradients: bool = True,
        use_lennard_jones_gradients: bool = True,
        refinement_top_k: int = 128,
        detach_coordinates: bool = True,
        coordinate_converter: RfDiffusion2CoordinateConverter | None = None,
    ) -> None:
        super().__init__()
        if se3 is None:
            se3 = _se3_parameters(RfDiffusion2Se3Config())
        if refiner_se3 is None:
            refiner_se3 = _se3_parameters(RfDiffusion2Se3Config({"num_blocks": 2}))
        self.num_extra_blocks = num_extra_blocks
        self.num_main_blocks = num_main_blocks
        self.num_refinement_blocks = num_refinement_blocks
        self.lennard_jones_linear = lennard_jones_linear
        self.use_chiral_gradients = use_chiral_gradients
        self.use_lennard_jones_gradients = use_lennard_jones_gradients
        self.enable_same_chain = enable_same_chain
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

        self.extra_blocks = nn.ModuleList(
            [
                RfDiffusion2TrunkBlock(
                    msa_size=extra_msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    msa_hidden_size=extra_msa_hidden_size,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    use_global_attention=True,
                    se3=se3,
                    extra_l1_features=3 if use_chiral_gradients else 0,
                    use_same_chain=use_same_chain,
                    enable_same_chain=enable_same_chain,
                    detach_coordinates=detach_coordinates,
                )
                for _ in range(num_extra_blocks)
            ]
        )
        self.main_blocks = nn.ModuleList(
            [
                RfDiffusion2TrunkBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    use_global_attention=False,
                    se3=se3,
                    extra_l1_features=3 if use_chiral_gradients else 0,
                    use_same_chain=use_same_chain,
                    enable_same_chain=enable_same_chain,
                    detach_coordinates=detach_coordinates,
                )
                for _ in range(num_main_blocks)
            ]
        )
        if num_refinement_blocks > 0:
            extra_scalar_channels = 0
            extra_vector_channels = 0
            if use_chiral_gradients:
                extra_vector_channels += 3
            if use_lennard_jones_gradients:
                extra_scalar_channels += 2 * get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).NTOTALDOFS
                extra_vector_channels += 3
            self.refiner = RfDiffusion2StructureUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                state_size=se3["output_scalar_size"],
                se3=refiner_se3,
                dropout=dropout,
                extra_l0_features=extra_scalar_channels,
                extra_l1_features=extra_vector_channels,
            )
        self.coordinate_converter = (
            coordinate_converter if coordinate_converter is not None else RfDiffusion2CoordinateConverter()
        )
        self.refinement_top_k = refinement_top_k

    def forward(
        self,
        unmasked_token_ids: Tensor,
        latent_msa: Tensor,
        full_msa: Tensor,
        pair_features: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        token_bond_types: Tensor,
        topological_bond_distances: Tensor,
        chain_pair_mask: Tensor | None,
        chiral_atom_index: Tensor,
        motif_mask: Tensor,
        frame_atom_index: Tensor | None = None,
        *,
        use_atom_frames: bool = True,
        pair_crop: int = -1,
        top_k: int = 0,
        small_molecule_mask: Tensor | None = None,
        chemistry_rows: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Run extra-MSA, main, and refinement structure blocks."""
        if not self.enable_same_chain:
            chain_pair_mask = None
        tokens = unmasked_token_ids.to(device=latent_msa.device, dtype=torch.long)
        position_chemistry_rows = tokens.to(device=tokens.device, dtype=torch.long)
        if small_molecule_mask is None:
            rotation_mask = _wrap_token_like(tokens, _flatten_token(tokens).long() == TOKEN_INDEX["OTHER"])
        else:
            rotation_mask = small_molecule_mask.to(device=tokens.device, dtype=torch.bool)
        backbone_trajectory_stack: list[Tensor] = []
        torsion_trajectory_stack: list[Tensor] = []
        quaternion_stack: list[Tensor] = []
        alpha: Tensor | None = None
        for block in self.extra_blocks:
            extra_l0 = None
            extra_l1 = None
            if self.use_chiral_gradients:
                extra_l1 = self._chiral_features(backbone_coordinates, chiral_atom_index)
            full_msa, pair_features, backbone_coordinates, state, alpha, quaternion = self._call_block(
                block,
                full_msa,
                pair_features,
                backbone_coordinates,
                state,
                position_chemistry_rows,
                residue_index,
                token_bond_types,
                chain_pair_mask,
                motif_mask,
                topological_bond_distances,
                top_k=top_k,
                rotation_mask=rotation_mask,
                frame_atom_index=frame_atom_index,
                extra_l0=extra_l0,
                extra_l1=extra_l1,
                use_atom_frames=use_atom_frames,
                crop=pair_crop,
            )
            backbone_trajectory_stack.append(backbone_coordinates)
            torsion_trajectory_stack.append(alpha)
            quaternion_stack.append(quaternion)

        for block in self.main_blocks:
            extra_l0 = None
            extra_l1 = None
            if self.use_chiral_gradients:
                extra_l1 = self._chiral_features(backbone_coordinates, chiral_atom_index)
            latent_msa, pair_features, backbone_coordinates, state, alpha, quaternion = self._call_block(
                block,
                latent_msa,
                pair_features,
                backbone_coordinates,
                state,
                position_chemistry_rows,
                residue_index,
                token_bond_types,
                chain_pair_mask,
                motif_mask,
                topological_bond_distances,
                top_k=top_k,
                rotation_mask=rotation_mask,
                frame_atom_index=frame_atom_index,
                extra_l0=extra_l0,
                extra_l1=extra_l1,
                use_atom_frames=use_atom_frames,
                crop=pair_crop,
            )
            backbone_trajectory_stack.append(backbone_coordinates)
            torsion_trajectory_stack.append(alpha)
            quaternion_stack.append(quaternion)

        _, all_atom_coordinates = _compute_all_atom(self.coordinate_converter, tokens, backbone_coordinates, alpha)  # type: ignore

        for _ in range(self.num_refinement_blocks):
            extra_l0 = None
            extra_l1_list: list[Tensor] = []
            if self.use_lennard_jones_gradients:
                lennard_jones_coordinate_gradients, lennard_jones_torsion_gradients = self._lennard_jones_features(
                    tokens,
                    backbone_coordinates,
                    alpha,  # type: ignore
                    token_bond_types,
                    topological_bond_distances,
                    chemistry_rows=chemistry_rows,
                )
                if isinstance(lennard_jones_torsion_gradients, NestedTensor):
                    alpha_values = lennard_jones_torsion_gradients.values()
                    extra_l0 = lennard_jones_torsion_gradients.packed_with_static_tail(
                        alpha_values.reshape(alpha_values.shape[0], -1)
                    )
                else:
                    extra_l0 = lennard_jones_torsion_gradients.reshape(*lennard_jones_torsion_gradients.shape[:2], -1)  # type: ignore
                extra_l1_list.append(lennard_jones_coordinate_gradients)
            if self.use_chiral_gradients:
                extra_l1_list.append(self._chiral_features(backbone_coordinates, chiral_atom_index))
            if extra_l1_list:
                if isinstance(backbone_coordinates, NestedTensor):
                    flat_extra = torch.cat(
                        [item.values() if isinstance(item, NestedTensor) else item for item in extra_l1_list], dim=-2
                    )
                    extra_l1 = _wrap_token_like(backbone_coordinates, flat_extra)
                else:
                    extra_l1 = torch.cat(extra_l1_list, dim=-2)
            else:
                extra_l1 = None
            backbone_coordinates, state, alpha, quaternion = self._call_block(
                self.refiner,
                latent_msa,
                pair_features,
                backbone_coordinates.detach(),
                state,
                residue_index,
                rotation_mask,
                token_bond_types,
                topological_bond_distances,
                frame_atom_index,
                motif_mask,
                extra_l0,
                extra_l1,
                use_atom_frames=use_atom_frames,
                top_k=self.refinement_top_k,
            )
            backbone_trajectory_stack.append(backbone_coordinates)
            torsion_trajectory_stack.append(alpha)
            quaternion_stack.append(quaternion)

        _, all_atom_coordinates = _compute_all_atom(self.coordinate_converter, tokens, backbone_coordinates, alpha)  # type: ignore
        backbone_trajectory = torch.stack(backbone_trajectory_stack, dim=1)
        torsion_trajectory = torch.stack(torsion_trajectory_stack, dim=1)
        quaternion_updates = torch.stack(quaternion_stack, dim=1)
        return (
            latent_msa,
            pair_features,
            backbone_trajectory,
            torsion_trajectory,
            all_atom_coordinates,
            state,
            quaternion_updates,
        )

    def _call_block(self, block: nn.Module, *args: Any, **kwargs: Any) -> Any:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            if self._gradient_checkpointing_func is None:
                raise RuntimeError("gradient checkpointing function is not configured")
            return self._gradient_checkpointing_func(partial(block.__call__, **kwargs), *args)
        return block(*args, **kwargs)

    def _chiral_features(self, backbone_coordinates: Tensor, chiral_atom_index: Tensor) -> Tensor:
        r"""Compute chirality gradient vector features, including inside inference mode."""
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False), torch.enable_grad():
                result = _chiral_gradient_tokens(
                    backbone_coordinates.detach().clone(), chiral_atom_index.detach().clone()
                )
                return result.detach().clone()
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
        r"""Compute per-item normalized Lennard-Jones scalar and vector gradient features for both layouts."""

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
                chemistry_rows.detach().clone() if chemistry_rows is not None else None,
            )

        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False), torch.enable_grad():
                coordinate_gradients, torsion_gradients = compute()
                return coordinate_gradients.detach().clone(), torsion_gradients.detach().clone()
        coordinate_gradients, torsion_gradients = compute()
        return coordinate_gradients.detach(), torsion_gradients.detach()


class RfDiffusion2MsaUpdate(nn.Module):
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
        state = self.state_norm(state)
        state = self.state_projection(state)
        if isinstance(msa, NestedTensor):
            values = msa.values().clone()
            if msa.dtype != state.dtype:
                values = values.to(dtype=state.dtype)
            values[:, 0, :] = values[:, 0, :] + state.values()
            msa = msa.packed_with_static_tail(values)
        else:
            msa = msa.type_as(state)
            B, _, L = msa.shape[:3]
            state = state.reshape(B, 1, L, -1)
            msa = msa.index_add(1, torch.tensor([0], device=state.device), state)
        msa = msa + self.row_dropout(self.row_attention(msa, pair))
        msa = msa + self.column_attention(msa)
        msa = msa + self.transition(msa)
        return msa


class RfDiffusion2TrunkBlock(nn.Module):
    r"""One combined MSA, pair, and structure update block."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 192,
        radial_size: int = 64,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 6,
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
        use_same_chain: bool = True,
        enable_same_chain: bool = True,
        detach_coordinates: bool = True,
    ) -> None:
        super().__init__()
        if se3 is None:
            se3 = _se3_parameters(RfDiffusion2Se3Config())
        if msa_hidden_size is None:
            msa_hidden_size = hidden_size
        self.detach_coordinates = detach_coordinates
        state_size = se3["output_scalar_size"]
        self.relative_position_embedding = RfDiffusion2RelativePositionEmbedding(
            radial_size,
            min_position=min_position,
            max_position=max_position,
            max_atom_position=max_atom_position,
            use_same_chain=use_same_chain,
            enable_same_chain=enable_same_chain,
        )
        self.msa_update = RfDiffusion2MsaUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            state_size=state_size,
            radial_size=radial_size,
            head_size=msa_hidden_size,
            dropout=dropout,
            use_global_attention=use_global_attention,
        )
        self.msa_to_pair = RfDiffusion2OuterProductUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            hidden_size=hidden_size // 2,
        )
        self.pair_update = RfDiffusion2PairUpdate(
            pair_size=pair_size,
            num_attention_heads=num_pair_attention_heads,
            head_size=hidden_size,
            radial_size=radial_size,
            state_size=state_size,
            dropout=dropout,
        )
        self.structure_update = RfDiffusion2StructureUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
            radial_size=radial_size,
            se3=se3,
            extra_l0_features=extra_l0_features,
            extra_l1_features=extra_l1_features,
            dropout=dropout,
        )

    def forward(
        self,
        msa: Tensor,
        pair_features: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        chemistry_rows: Tensor,
        residue_index: Tensor,
        token_bond_types: Tensor,
        chain_pair_mask: Tensor | None,
        motif_mask: Tensor,
        topological_bond_distances: Tensor,
        *,
        top_k: int = 128,
        rotation_mask: Tensor | None = None,
        frame_atom_index: Tensor | None = None,
        extra_l0: Tensor | None = None,
        extra_l1: Tensor | None = None,
        use_atom_frames: bool = True,
        crop: int = -1,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Update MSA, pair, and structure representations once."""
        ca = backbone_coordinates[:, :, 1].contiguous()
        radial_features = _uniform_radial_basis(_cdist(ca, ca)) + self.relative_position_embedding(
            chemistry_rows,
            residue_index,
            token_bond_types,
            topological_bond_distances,
            chain_pair_mask,
            small_molecule_mask=rotation_mask,
        )
        if self.detach_coordinates:
            backbone_coordinates = backbone_coordinates.detach()
        msa = self.msa_update(msa, pair_features, radial_features, state)
        pair_features = self.msa_to_pair(msa, pair_features)
        pair_features = self.pair_update(pair_features, radial_features, state, crop)
        backbone_coordinates, state, alpha, quaternion = self.structure_update(
            msa,
            pair_features,
            backbone_coordinates.detach(),
            state,
            residue_index,
            rotation_mask,
            token_bond_types,
            topological_bond_distances,
            frame_atom_index,
            motif_mask,
            extra_l0,
            extra_l1,
            use_atom_frames,
            top_k=top_k,
        )
        return msa, pair_features, backbone_coordinates, state, alpha, quaternion


class RfDiffusion2RelativePositionEmbedding(nn.Module):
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
        self.use_same_chain = use_same_chain
        if use_same_chain:
            self.chain_embedding = nn.Embedding(2, pair_size)
        self.enable_same_chain = enable_same_chain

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
            flat_sequence = _flatten_token(sequence).long()
            small_molecule_mask = _wrap_token_like(sequence, flat_sequence == TOKEN_INDEX["OTHER"])
        residue_distance, atom_distance = _residue_atom_distances(
            residue_index,
            token_bond_types,
            topological_bond_distances,
            small_molecule_mask.bool(),
            min_residue_position=self.min_position,
            max_residue_position=self.max_position,
            max_atom_position=self.max_atom_position,
        )
        residue_bins = torch.arange(self.min_position, self.max_position + 1, device=sequence.device)
        residue_bin_index = torch.bucketize(residue_distance, residue_bins).long()
        residue_features = _embedding(self.residue_embedding, residue_bin_index)
        atom_bins = torch.arange(0, self.max_atom_position + 1, device=sequence.device)
        atom_index = torch.bucketize(atom_distance, atom_bins).long()
        atom_features = _embedding(self.atom_embedding, atom_index)
        output = residue_features + atom_features
        if self.enable_same_chain:
            if chain_pair_mask is None:
                raise ValueError("enable_same_chain requires chain_pair_mask")
            output = output + _embedding(self.chain_embedding, chain_pair_mask.long())
        return output


class RfDiffusion2MsaEmbeddings(nn.Module):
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
        self.element_projection = nn.Linear(element_class_count(), msa_size, bias=False)
        self.query_embedding = nn.Embedding(len(TOKENS) + element_class_count(), msa_size)
        self.pair_left_embedding = nn.Embedding(len(TOKENS) + element_class_count(), pair_size)
        self.pair_right_embedding = nn.Embedding(len(TOKENS) + element_class_count(), pair_size)
        self.relative_position_embedding = RfDiffusion2RelativePositionEmbedding(
            pair_size,
            min_position=min_position,
            max_position=max_position,
            max_atom_position=max_atom_position,
            use_same_chain=use_same_chain,
            enable_same_chain=enable_same_chain,
        )
        self.state_embedding = nn.Embedding(len(TOKENS) + element_class_count(), state_size)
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
        if isinstance(position, NestedTensor) or isinstance(left, NestedTensor) or isinstance(right, NestedTensor):
            row, col = _pair_token_indices(sequence)
            left_values = left.values() if isinstance(left, NestedTensor) else left
            right_values = right.values() if isinstance(right, NestedTensor) else right
            position_values = position.values() if isinstance(position, NestedTensor) else position
            reference = position if isinstance(position, NestedTensor) else sequence
            return _pack_nested_values(reference, position_values + right_values[row] + left_values[col])  # type: ignore
        return left[:, None] + right[:, :, None] + position

    def _embed_state(self, sequence: Tensor, element_ids: Tensor | None = None) -> Tensor:
        return _embed_token_table(self.state_embedding, sequence, element_ids)


class RfDiffusion2ExtraMsaEmbeddings(nn.Module):
    r"""Embed the extra MSA track."""

    def __init__(self, msa_size: int = 256, input_size: int = len(TOKENS) + 3) -> None:
        super().__init__()
        self.msa_projection = nn.Linear(input_size, msa_size)
        self.element_projection = nn.Linear(element_class_count(), msa_size, bias=False)
        self.query_embedding = nn.Embedding(len(TOKENS) + element_class_count(), msa_size)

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


class RfDiffusion2BondEmbeddings(nn.Module):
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


class RfDiffusion2TemplateEmbedder(nn.Module):
    r"""Embed and mix template pair, single, and torsion features into query features."""

    def __init__(
        self,
        template_single_channels: int = 0,
        template_pair_channels: int = 68,
        torsion_channels: int = 0,
        pair_size: int = 128,
        state_size: int = 32,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        head_size: int = 16,
        dropout: float = 0.25,
    ) -> None:
        if template_single_channels == 0:
            template_single_channels = len(TOKENS) + 1 + 34
        if template_pair_channels == 0:
            template_pair_channels = 68
        if torsion_channels == 0:
            torsion_channels = 3 * get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).NTOTALDOFS
        super().__init__()
        self.pair_projection = nn.Linear(template_single_channels * 2 + template_pair_channels, template_size)
        self.element_left_projection = nn.Linear(element_class_count(), template_size, bias=False)
        self.element_right_projection = nn.Linear(element_class_count(), template_size, bias=False)
        self.template_pair_stack = RfDiffusion2TemplatePairStack(
            num_blocks=num_blocks,
            template_size=template_size,
            num_attention_heads=num_attention_heads,
            head_size=head_size,
            template_single_channels=template_single_channels,
            state_size=state_size,
            dropout=dropout,
        )
        self.pair_attention = Attention(pair_size, template_size, num_attention_heads, head_size, pair_size)
        self.single_input_projection = nn.Linear(template_single_channels + torsion_channels, template_size)
        self.single_element_projection = nn.Linear(element_class_count(), template_size, bias=False)
        self.single_output_projection = nn.Linear(template_size, template_size)
        self.torsion_attention = Attention(state_size, template_size, num_attention_heads, head_size, state_size)

    def forward(
        self,
        single_features: Tensor,
        pair_features: Tensor,
        template_torsion_features: Tensor,
        template_center_coordinates: Tensor,
        template_pair_mask: Tensor,
        pair: Tensor,
        state: Tensor,
        pair_crop: int = -1,
        element_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        templates = 2
        if isinstance(single_features, NestedTensor):
            templates = max(1, int(single_features.shape[0] // max(int(state.shape[0]), 1)))
        elif single_features.ndim >= 4:
            templates = int(single_features.shape[1])
        element = self._template_element_features(element_ids, single_features, templates)
        template = self._embed_template_pair(single_features, pair_features, element)
        radial_features = self._template_radial_features(template_center_coordinates, template_pair_mask)
        template = self.template_pair_stack(
            template,
            radial_features,
            single_features,
            pair_crop=pair_crop,
            element_one_hot=element,
        )
        single = torch.cat((single_features, template_torsion_features), dim=-1)
        if isinstance(single, NestedTensor):
            hidden = self.single_input_projection(single.values())
            if element is not None:
                element_values = element.values() if isinstance(element, NestedTensor) else element
                hidden = (
                    hidden + self.single_element_projection(element_values).unsqueeze(1)
                    if hidden.ndim > 2
                    else hidden + self.single_element_projection(element_values)
                )
            single = single.packed_with_static_tail(self.single_output_projection(F.relu(hidden)))
        else:
            hidden = self.single_input_projection(single)
            if element is not None:
                if hidden.ndim == 4 and element.ndim == 3:
                    element = element.unsqueeze(1).expand(-1, hidden.shape[1], -1, -1)
                hidden = hidden + self.single_element_projection(element)
            single = self.single_output_projection(F.relu(hidden))
        if isinstance(single, NestedTensor):
            templates = int(single.shape[0] // state.shape[0])
            out = _template_axis_attention(self.torsion_attention, state, single, templates)
            state = state + out
            out_pair = _template_axis_pair_attention(self.pair_attention, pair, template, state, templates)
            pair = pair + out_pair
            return pair, state
        B, T, L = single.shape[:3]
        state = state.reshape(B * L, 1, -1)
        single = single.permute(0, 2, 1, 3).reshape(B * L, T, -1)
        out = self.torsion_attention(state, single, single).reshape(B, L, -1)
        state = state.reshape(B, L, -1) + out
        pair = pair.reshape(B * L * L, 1, -1)
        template = template.permute(0, 2, 3, 1, 4).reshape(B * L * L, T, -1)
        out = self.pair_attention(pair, template, template).reshape(B, L, L, -1)
        pair = pair.reshape(B, L, L, -1) + out
        return pair, state

    def _embed_template_pair(
        self, single_features: Tensor, pair_features: Tensor, element: Tensor | None = None
    ) -> Tensor:
        if isinstance(single_features, NestedTensor):
            flat_single = _flatten_token(single_features)
            row_token, col_token = _pair_token_indices(single_features)
            flat_pair = pair_features.values() if isinstance(pair_features, NestedTensor) else pair_features
            left = flat_single[row_token]
            right = flat_single[col_token]
            out = self.pair_projection(torch.cat((flat_pair, left, right), dim=-1))
            if element is not None:
                flat_element = element.values() if isinstance(element, NestedTensor) else element
                out = (
                    out
                    + self.element_left_projection(flat_element[row_token])
                    + self.element_right_projection(flat_element[col_token])
                )
            if isinstance(pair_features, NestedTensor):
                return pair_features.packed_with_static_tail(out)
            return out
        length = single_features.shape[2]
        left = single_features.unsqueeze(3).expand(-1, -1, -1, length, -1)
        right = single_features.unsqueeze(2).expand(-1, -1, length, -1, -1)
        out = self.pair_projection(torch.cat((pair_features, left, right), -1))
        if element is not None:
            if element.ndim == 3:
                element = element.unsqueeze(1).expand(-1, single_features.shape[1], -1, -1)
            out = (
                out
                + self.element_left_projection(element).unsqueeze(3)
                + self.element_right_projection(element).unsqueeze(2)
            )
        return out

    @staticmethod
    def _template_element_features(
        element_ids: Tensor | None,
        reference: Tensor,
        templates: int,
    ) -> Tensor | None:
        if element_ids is None:
            return None
        element = _element_one_hot(element_ids, dtype=reference.dtype)
        if element is None:
            return None
        if isinstance(reference, NestedTensor):
            if isinstance(element, NestedTensor):
                if int(element.shape[0]) == int(reference.shape[0]) * templates:
                    return element
                if templates > 1 and int(element.shape[0]) * templates == int(reference.shape[0]):
                    return element.repeat_interleave(templates, dim=0)
            return element
        return element

    @staticmethod
    def _template_radial_features(template_center_coordinates: Tensor, template_pair_mask: Tensor) -> Tensor:
        if isinstance(template_center_coordinates, NestedTensor):
            flat_center = _flatten_token(template_center_coordinates)
            row_token, col_token = _pair_token_indices(template_center_coordinates)
            distance = torch.linalg.vector_norm(flat_center[row_token] - flat_center[col_token], dim=-1)
            radial = _uniform_radial_basis(distance)
            mask_flat = (
                template_pair_mask.values() if isinstance(template_pair_mask, NestedTensor) else template_pair_mask
            )
            radial = radial * mask_flat[..., None].to(dtype=radial.dtype)
            if isinstance(template_pair_mask, NestedTensor):
                return template_pair_mask.packed_with_static_tail(radial)
            return radial
        B, T, L = template_center_coordinates.shape[:3]
        template_center_coordinates = template_center_coordinates.reshape(B * T, L, 3).contiguous()
        template_pair_mask = template_pair_mask.reshape(B * T, L, L)
        return (
            _uniform_radial_basis(_cdist(template_center_coordinates, template_center_coordinates))
            * template_pair_mask[..., None]
        )


class RfDiffusion2TemplatePairStack(nn.Module):
    r"""Stack of template pair-update blocks with a final layer norm."""

    def __init__(
        self,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        head_size: int = 32,
        template_single_channels: int = 0,
        state_size: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if template_single_channels == 0:
            template_single_channels = len(TOKENS) + 1 + 34
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func: Callable[..., Any] | None = None
        self.single_projection = nn.Linear(template_single_channels, state_size)
        self.element_projection = nn.Linear(element_class_count(), state_size, bias=False)
        self.blocks = nn.ModuleList(
            [
                RfDiffusion2PairUpdate(
                    pair_size=template_size,
                    num_attention_heads=num_attention_heads,
                    head_size=head_size,
                    state_size=state_size,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )
        self.output_norm = LayerNorm(template_size)

    def forward(
        self,
        template: Tensor,
        radial_features: Tensor,
        single: Tensor,
        pair_crop: int = -1,
        element_one_hot: Tensor | None = None,
    ) -> Tensor:
        use_checkpoint = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if isinstance(template, NestedTensor):
            single_values = single.values()
            state_values = self.single_projection(single_values)
            if element_one_hot is not None:
                element_values = (
                    element_one_hot.values() if isinstance(element_one_hot, NestedTensor) else element_one_hot
                )
                if state_values.ndim > element_values.ndim:
                    state_values = state_values + self.element_projection(element_values).unsqueeze(1)
                else:
                    state_values = state_values + self.element_projection(element_values)
            state = _pack_nested_values(single, state_values)  # type: ignore
            for block in self.blocks:
                if use_checkpoint:
                    if self._gradient_checkpointing_func is None:
                        raise RuntimeError("gradient checkpointing function is not configured")
                    template = self._gradient_checkpointing_func(
                        block.__call__, template, radial_features, state, pair_crop
                    )
                else:
                    template = block(template, radial_features, state, pair_crop)
            return _pack_nested_values(template, self.output_norm(template.values()))  # type: ignore
        B, T, L = template.shape[:3]
        template = template.reshape(B * T, L, L, -1)
        single = single.reshape(B * T, L, -1)
        state = self.single_projection(single)
        if element_one_hot is not None:
            element = element_one_hot
            if element.ndim == 3:
                element = element.unsqueeze(1).expand(-1, T, -1, -1)
            element = element.reshape(B * T, L, -1)
            state = state + self.element_projection(element)
        for block in self.blocks:
            if use_checkpoint:
                if self._gradient_checkpointing_func is None:
                    raise RuntimeError("gradient checkpointing function is not configured")
                template = self._gradient_checkpointing_func(
                    block.__call__, template, radial_features, state, pair_crop
                )
            else:
                template = block(template, radial_features, state, pair_crop)
        return self.output_norm(template).reshape(B, T, L, L, -1)


class RfDiffusion2MsaPairRecycling(nn.Module):
    r"""Recycle the MSA and pair tracks from the previous cycle."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 32,
        radial_size: int = 64,
    ) -> None:
        super().__init__()
        self.distance_projection = nn.Linear(radial_size, pair_size)
        self.pair_norm = LayerNorm(pair_size)
        self.msa_norm = LayerNorm(msa_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        _torsion_features: Tensor,
        mask_recycle: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair)
        ca = backbone_coordinates[:, :, 1]
        distance_ca = _uniform_radial_basis(_cdist(ca, ca))
        if not isinstance(distance_ca, NestedTensor):
            distance_ca = distance_ca.reshape(*distance_ca.shape[:3], -1)
        if mask_recycle is not None:
            distance_ca = mask_recycle[..., None].to(dtype=distance_ca.dtype) * distance_ca
        pair = pair + self.distance_projection(distance_ca)
        return msa, pair, state


class RfDiffusion2AllTrackRecycling(nn.Module):
    r"""Recycle MSA, pair, state, and side-chain torsion features."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 32,
        radial_size: int = 64,
    ) -> None:
        super().__init__()
        chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
        self.distance_projection = nn.Linear(radial_size + state_size * 2, pair_size)
        self.pair_norm = LayerNorm(pair_size)
        self.torsion_projection = nn.Linear(2 * chemistry.NTOTALDOFS, msa_size)
        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        backbone_coordinates: Tensor,
        state: Tensor,
        torsion_features: Tensor,
        mask_recycle: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        state = self.state_norm(state)
        ca = backbone_coordinates[:, :, 1].contiguous()
        distance = _uniform_radial_basis(_cdist(ca, ca))
        if mask_recycle is not None:
            distance = mask_recycle[..., None].to(dtype=distance.dtype) * distance
        if isinstance(pair, NestedTensor):
            left = _broadcast_token_to_pair(state, distance, first_axis=True)
            right = _broadcast_token_to_pair(state, distance, first_axis=False)
        else:
            L = pair.shape[2]
            left = state.unsqueeze(2).expand(-1, -1, L, -1)
            right = state.unsqueeze(1).expand(-1, L, -1, -1)
        distance = torch.cat((distance, left, right), dim=-1)
        distance = self.distance_projection(distance)
        pair = distance + self.pair_norm(pair)
        if isinstance(torsion_features, NestedTensor):
            flattened_torsion = torsion_features.flatten(-2)
        else:
            flattened_torsion = torsion_features.reshape(
                torsion_features.shape[0], -1, 2 * get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP).NTOTALDOFS
            )
        torsion_features = self.torsion_projection(flattened_torsion)
        msa = torsion_features + self.msa_norm(msa)
        return msa, pair, state


_recycling_modules: dict[str, type[nn.Module]] = {
    "msa_pair": RfDiffusion2MsaPairRecycling,
    "all": RfDiffusion2AllTrackRecycling,
}


class RfDiffusion2PairUpdate(nn.Module):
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
    ) -> None:
        super().__init__()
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
        if isinstance(pair, NestedTensor):
            crop = 2 * (crop // 2)
            if crop > 0:
                lengths = pair.element_sizes()[:, -2].to(torch.long)
                if bool((lengths >= crop).any()):
                    device = pair.device
                    pair_values = pair.values()
                    radial_values = radial_features.values()
                    has_template_axis = pair_values.ndim == 3
                    if not has_template_axis:
                        pair_values = pair_values.unsqueeze(1)
                        radial_values = radial_values.unsqueeze(1)
                    template_count, channel = int(pair_values.shape[1]), int(pair_values.shape[2])
                    radial_channel = int(radial_values.shape[2])
                    pair_counts = lengths.square().to(device=device)
                    pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)))
                    out_values = pair_values.new_empty(pair_values.shape)
                    for index in range(int(lengths.shape[0])):
                        length = int(lengths[index].item())
                        start = int(pair_offsets[index].item())
                        end = int(pair_offsets[index + 1].item())
                        pair_item = (
                            pair_values[start:end].permute(1, 0, 2).reshape(template_count, length, length, channel)
                        )
                        radial_item = (
                            radial_values[start:end]
                            .permute(1, 0, 2)
                            .reshape(template_count, length, length, radial_channel)
                        )
                        item_crop = crop if length >= crop else -1
                        updated = self._dense_update(pair_item, radial_item, item_crop)
                        out_values[start:end] = updated.reshape(template_count, end - start, channel).permute(1, 0, 2)
                    if not has_template_axis:
                        out_values = out_values.squeeze(1)
                    return _pack_nested_values(pair, out_values)
            pair = pair + self.row_dropout(self.triangle_multiplication_outgoing(pair))
            pair = pair + self.row_dropout(self.triangle_multiplication_incoming(pair))
            pair = pair + self.row_dropout(self.row_attention(pair, radial_features))
            pair = pair + self.column_dropout(self.column_attention(pair, radial_features))
            pair = pair + self.transition(pair)
            return pair
        return self._dense_update(pair, radial_features, crop)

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


class RfDiffusion2OuterProductUpdate(nn.Module):
    r"""Update pair features from outer products of MSA representations."""

    def __init__(
        self,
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
        depth = int(msa.shape[1])
        if isinstance(msa, NestedTensor):
            lengths = msa.element_sizes(device=msa.device, dtype=torch.long)[:, 1]
            batch_size = int(lengths.shape[0])
            offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
            pair_counts = lengths.square()
            pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)))
            pair_batch = torch.repeat_interleave(
                torch.arange(batch_size, device=msa.device, dtype=torch.long), pair_counts
            )
            pair_local = (
                torch.arange(int(pair_offsets[-1]), device=msa.device, dtype=torch.long) - pair_offsets[pair_batch]
            )
            pair_lengths = lengths[pair_batch].clamp_min(1)
            base = offsets[pair_batch]
            row_token = base + pair_local // pair_lengths
            col_token = base + pair_local % pair_lengths
            normalized = self.msa_norm(msa.values())
            left = self.left_projection(normalized)
            right = self.right_projection(normalized) / float(depth)
            product = (left[row_token][..., :, None] * right[col_token][..., None, :]).sum(dim=1).flatten(-2)
            projected = self.output_projection(product)
            return pair + pair.packed_with_static_tail(projected)  # type: ignore
        msa = self.msa_norm(msa)
        left = self.left_projection(msa)
        right = self.right_projection(msa) / float(depth)
        output = torch.einsum("bsli,bsmj->blmij", left, right).flatten(-2)
        return pair + self.output_projection(output)


class RfDiffusion2StructureUpdate(nn.Module):
    r"""Update backbone frames and side-chain torsions with an SE(3) transformer."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 16,
        radial_size: int = 64,
        se3: dict[str, int] | None = None,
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
        self.se3_transformer = Se3Transformer(**se3_args)  # type: ignore
        self.torsion_head = RfDiffusion2SidechainPredictor(
            msa_size,
            se3["output_scalar_size"],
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
        sequence = self.msa_norm(msa[:, 0])
        pair = self.pair_norm(pair)
        state = self.state_norm(state)

        node = torch.cat((sequence, state), dim=-1)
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

        nested = isinstance(backbone_coordinates, NestedTensor)
        if use_atom_frames:
            rotation_any = bool(rotation_mask.values().any()) if nested else bool(rotation_mask.any())
            frame_empty = frame_atom_index is None or (
                int(frame_atom_index.values().shape[0]) == 0
                if isinstance(frame_atom_index, NestedTensor)
                else int(frame_atom_index.shape[1]) == 0
            )
            if rotation_any and frame_empty:
                fail(
                    "value_invalid",
                    RequestRef("frame_atom_index", "empty"),
                    reason="atom tokens require ligand frame definitions",
                )
            frame_coordinate_values = _coordinate_frame_from_rotation_mask(
                backbone_coordinates, rotation_mask, frame_atom_index
            )
        else:
            frame_coordinate_values = backbone_coordinates
        l1_features = frame_coordinate_values - frame_coordinate_values[..., 1, :].unsqueeze(-2)

        if nested:
            if extra_l0 is not None:
                node = torch.cat((node, extra_l0), dim=-1)
            flat_node = node.values()
            l1_flat = l1_features.values()
            if extra_l1 is not None:
                l1_flat = torch.cat((l1_flat, extra_l1.values()), dim=1)
            shift = self.se3_transformer(graph, flat_node.unsqueeze(-1), l1_flat, edge_feats)
            total_tokens = int(flat_node.shape[0])
            state = state.packed_with_static_tail(shift["0"].reshape(total_tokens, -1))  # type: ignore
            offset = state.packed_with_static_tail(shift["1"].reshape(total_tokens, 2, 3))  # type: ignore
            offset_values = offset.values().masked_fill(motif_mask.values().bool()[:, None, None], 0)
            offset = offset.packed_with_static_tail(offset_values)
            translation = offset[..., 0, :] / 10
            rotation = offset[..., 1, :] / 100.0
            norm = torch.sqrt(1 + torch.sum(rotation * rotation, dim=-1))
            quaternion = torch.stack(
                (1 / norm, rotation[..., 0] / norm, rotation[..., 1] / norm, rotation[..., 2] / norm), dim=-1
            )
            rotation_matrix = _quaternion_to_rotation(quaternion)
            rotation_values = rotation_matrix.values()
            eye = torch.eye(3, device=rotation_values.device, dtype=rotation_values.dtype).expand_as(rotation_values)
            rotation_values = torch.where(rotation_mask.values().bool()[:, None, None], eye, rotation_values)
            rotation_matrix = rotation_matrix.packed_with_static_tail(rotation_values)  # type: ignore
            vectors = backbone_coordinates - backbone_coordinates[..., 1, :].unsqueeze(-2)
            backbone_coordinates = _apply_rigid_transform(
                vectors,
                rotation_matrix,
                backbone_coordinates[..., 1, :] + translation,
            )
        else:
            B, _, L = msa.shape[:3]
            l1_features = l1_features.reshape(B * L, -1, 3)
            if extra_l1 is not None:
                l1_features = torch.cat((l1_features, extra_l1.reshape(B * L, -1, 3)), dim=1)
            if extra_l0 is not None:
                node = torch.cat((node, extra_l0), dim=2)
            shift = self.se3_transformer(graph, node.reshape(B * L, -1, 1), l1_features, edge_feats)
            state = shift["0"].reshape(B, L, -1)
            offset = shift["1"].reshape(B, L, 2, 3)
            offset = offset.masked_fill(motif_mask.to(torch.bool)[..., None, None], 0)
            translation = offset[..., 0, :] / 10
            rotation = offset[..., 1, :] / 100.0
            norm = torch.sqrt(1 + torch.sum(rotation * rotation, dim=-1))
            quaternion = torch.stack(
                (1 / norm, rotation[..., 0] / norm, rotation[..., 1] / norm, rotation[..., 2] / norm), dim=-1
            )
            rotation_matrix = _quaternion_to_rotation(quaternion)
            vectors = backbone_coordinates - backbone_coordinates[..., 1, :].unsqueeze(-2)
            eye = torch.eye(3, device=rotation_matrix.device, dtype=rotation_matrix.dtype).expand_as(rotation_matrix)
            rotation_matrix = torch.where(rotation_mask.reshape(B, L, 1, 1), eye, rotation_matrix)
            backbone_coordinates = _apply_rigid_transform(
                vectors,
                rotation_matrix,
                backbone_coordinates[..., 1, :] + translation,
            )
        alpha = self.torsion_head(msa[:, 0], state)
        return backbone_coordinates, state, alpha, quaternion


class RfDiffusion2TorsionBlock(nn.Module):
    r"""One residual feed-forward unit in the side-chain torsion head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.feed_forward(F.relu(hidden))


class RfDiffusion2TorsionHead(nn.Module):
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
        self.blocks = nn.ModuleList(RfDiffusion2TorsionBlock(hidden_size) for _ in range(2))
        self.output_projection = nn.Linear(hidden_size, 2 * get_chem_data(profile).NTOTALDOFS)

    def forward(self, query_msa: Tensor, state: Tensor) -> Tensor:
        batch_size, num_tokens = query_msa.shape[:2]
        hidden = self.msa_projection(self.msa_norm(query_msa)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            hidden = block(hidden)
        output = self.output_projection(F.relu(hidden))
        return output.view(batch_size, num_tokens, get_chem_data(self._profile).NTOTALDOFS, 2)


class RfDiffusion2SidechainPredictor(RfDiffusion2TorsionHead):
    r"""Side-chain torsion predictor with upstream residual ReLU placement for dense or nested tokens."""

    def forward(self, seq: Tensor, state: Tensor) -> Tensor:
        dofs = get_chem_data(self._profile).NTOTALDOFS
        if isinstance(seq, NestedTensor):
            sequence_values = seq.values()
            state_values = state.values()
            hidden = self.msa_projection(self.msa_norm(sequence_values)) + self.state_projection(
                self.state_norm(state_values)
            )
            for block in self.blocks:
                hidden = hidden + block.feed_forward(F.relu(hidden))  # type: ignore
            out = self.output_projection(F.relu(hidden))
            return seq.packed_with_static_tail(out.reshape(out.shape[0], dofs, 2))
        hidden = self.msa_projection(self.msa_norm(seq)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            hidden = hidden + block.feed_forward(F.relu(hidden))  # type: ignore
        out = self.output_projection(F.relu(hidden))
        return out.reshape(*out.shape[:-1], dofs, 2)


class RfDiffusion2DistanceHead(nn.Module):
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


class RfDiffusion2MaskedTokenHead(nn.Module):
    r"""Predict residue-token classes from MSA features."""

    def __init__(self, msa_size: int, *, num_classes: int | None = None) -> None:
        super().__init__()
        self.projection = nn.Linear(msa_size, len(TOKENS) if num_classes is None else num_classes)

    def forward(self, msa: Tensor) -> Tensor:
        batch_size, num_rows, num_tokens = msa.shape[:3]
        logits = self.projection(msa).permute(0, 3, 1, 2).reshape(batch_size, -1, num_rows * num_tokens)
        return logits


class RfDiffusion2SequenceHead(RfDiffusion2MaskedTokenHead):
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


class RfDiffusion2LddtHead(nn.Module):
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


class RfDiffusion2PaeHead(nn.Module):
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


class RfDiffusion2PaeBinderBaseHead(nn.Module):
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


class RfDiffusion2PaeBinderHead(RfDiffusion2PaeBinderBaseHead):
    r"""Binder probability head supporting dense and nested pair features."""

    def forward(self, pae: Tensor, same_chain: Tensor) -> Tensor:
        if not isinstance(pae, NestedTensor):
            return super().forward(pae, same_chain)
        lengths = same_chain.element_sizes()[:, 0].to(torch.long)  # type: ignore
        batch_size = int(lengths.shape[0])
        device = pae.device
        pair_counts = lengths.square()
        pair_batch = torch.repeat_interleave(torch.arange(batch_size, device=device), pair_counts.to(device))
        logits = pae.permute(0, 2, 3, 1).values()
        inter_chain_mask = (~same_chain.bool()).values()
        weights = inter_chain_mask.to(logits.dtype)
        counts = torch.zeros(batch_size, dtype=logits.dtype, device=device)
        counts.index_add_(0, pair_batch, weights)
        sums = torch.zeros((batch_size, logits.shape[-1]), dtype=logits.dtype, device=device)
        sums.index_add_(0, pair_batch, logits * weights[:, None])
        pooled = torch.where(
            counts[:, None] > 0,
            sums / counts.clamp_min(1.0)[:, None],
            torch.zeros_like(sums),
        )
        return torch.sigmoid(self.output_projection(pooled))


class _FlowSchedule:
    r"""One reverse flow-matching Euler step schedule."""

    def __init__(self, kind: str = "linear", rate: float = 10.0) -> None:
        self.kind = kind
        self.rate = float(rate)

    def get_dt(self, time: Tensor, num_steps: int) -> Tensor:
        r"""Return the reverse interpolation fraction toward clean data for one Euler step."""
        if num_steps < 1:
            fail("value_invalid", RequestRef("num_steps", str(num_steps)), minimum=1)
        time = torch.as_tensor(time)
        step_fraction = self.get_scale(time) / float(num_steps)
        return step_fraction.clamp(min=0.0)

    def get_scale(self, time: Tensor) -> Tensor:
        r"""Return the schedule's local step scale at normalized time ``time`` in ``[0, 1]``."""
        time = torch.as_tensor(time)
        epsilon = 1e-6
        if self.kind == "linear":
            return 1.0 / time.clamp_min(epsilon)
        if self.kind == "exp":
            return torch.full_like(time, self.rate)
        if self.kind == "normed_exp":
            remaining = (1.0 - time).clamp(min=0.0, max=1.0)
            denominator = (torch.exp(-self.rate * remaining) - math.exp(-self.rate)).clamp_min(epsilon)
            return self.rate * torch.exp(-self.rate * remaining) / denominator
        fail("value_invalid", RequestRef("sampling_schedule", str(self.kind)))
        raise AssertionError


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
    element_mask = (element_ids >= 0) & (element_ids < element_class_count())
    elements = element_ids.clamp(0, element_class_count() - 1) + len(TOKENS)
    return torch.where(element_mask, elements, token_ids)


def _embed_token_table(module: nn.Embedding, token_ids: Tensor, element_ids: Tensor | None) -> Tensor:
    r"""Apply a token embedding table using canonical sequence plus element token indices."""
    return _embedding(module, _combined_token_indices(token_ids, element_ids))


def _element_one_hot(element_ids: Tensor | None, *, dtype: torch.dtype) -> Tensor | None:
    r"""Return the 47-channel element one-hot companion feature, or ``None`` without element ids."""
    if element_ids is None:
        return None
    if isinstance(element_ids, NestedTensor):
        values = element_ids.values().long()
        valid = (values >= 0) & (values < element_class_count())
        encoded = F.one_hot(values.clamp(0, element_class_count() - 1), num_classes=element_class_count()).to(dtype)
        encoded = encoded * valid.to(dtype)[..., None]
        return element_ids.packed_with_static_tail(encoded)
    values = element_ids.long()
    valid = (values >= 0) & (values < element_class_count())
    return (
        F.one_hot(values.clamp(0, element_class_count() - 1), num_classes=element_class_count()).to(dtype)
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


def _plddt_fraction(logits: Tensor) -> Tensor:
    r"""Decode confidence logits ``(B, 50, L)`` to expected pLDDT fractions in ``[0, 1]``."""
    if isinstance(logits, NestedTensor):
        token_first = logits.transpose(-1, -2)
        return token_first.packed_with_static_tail(plddt_from_logits(token_first.values()) / 100.0)
    return plddt_from_logits(logits.movedim(1, -1)) / 100.0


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


def _bucket_one_hot(values: Tensor, low: float, high: float, bins: int) -> Tensor:
    r"""Upstream one-hot bucketing where the first and last bins absorb the tails."""
    step = (high - low) / bins
    edges = torch.linspace(low + step, high - step, bins - 1, dtype=values.dtype, device=values.device)
    index = torch.bucketize(values, edges).long()
    return F.one_hot(index, num_classes=bins).to(dtype=values.dtype)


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


def _apply_rigid_transform(points: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    if not any(isinstance(value, NestedTensor) for value in (points, rotation, translation)):
        return apply_rigid_transform(points, rotation, translation)
    reference = next(value for value in (points, rotation, translation) if isinstance(value, NestedTensor))
    if not isinstance(points, NestedTensor):
        result = apply_rigid_transform(points, rotation.values(), translation.values())
        return reference.packed_with_static_tail(result)
    result = apply_rigid_transform(points.values(), rotation.values(), translation.values())
    return reference.packed_with_static_tail(result)


def _sequence_separation(
    index: Tensor,
    bond_feats: Tensor,
    distance_matrix: Tensor,
    small_molecule_mask_values: Tensor,
) -> Tensor:
    r"""Sequence-separation and bond indicator for dense or nested token/pair fields."""
    residue_distance, atom_distance = _residue_atom_distances(
        index, bond_feats, distance_matrix, small_molecule_mask_values
    )
    small_molecule = small_molecule_mask_values.bool()
    small_molecule_row_mask = small_molecule.unsqueeze(-1)
    small_molecule_column_mask = small_molecule.unsqueeze(-2)
    small_molecule_pair_mask = small_molecule_row_mask & small_molecule_column_mask
    protein_pair_mask = ~small_molecule_row_mask & ~small_molecule_column_mask
    interaction_pair_mask = small_molecule_row_mask ^ small_molecule_column_mask
    zero = torch.zeros_like(residue_distance)
    residue_distance = torch.where((residue_distance > 1) | (residue_distance < -1), zero, residue_distance)
    atom_distance = torch.where(atom_distance > 1, torch.zeros_like(atom_distance), atom_distance)
    sequence_separation = (
        small_molecule_pair_mask.to(residue_distance.dtype) * atom_distance
        + protein_pair_mask.to(residue_distance.dtype) * residue_distance
        + interaction_pair_mask.to(residue_distance.dtype) * (bond_feats == 6).to(residue_distance.dtype)
    )
    return sequence_separation.unsqueeze(-1)


def _resolve_canonical_tokens(input: RfDiffusion2Input) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
    r"""Return unmasked and masked canonical token ids, element ids, and sequence visibility."""
    canonical_ids = input.residue_type_features.argmax(dim=-1).long()
    visible = input.sequence_visible_mask.to(device=canonical_ids.device, dtype=torch.bool)
    masked_ids = torch.where(visible, canonical_ids, torch.full_like(canonical_ids, TOKEN_INDEX["<mask>"]))
    element_ids = (
        input.element_ids.to(device=canonical_ids.device, dtype=torch.long) if input.element_ids is not None else None
    )
    return canonical_ids, masked_ids, element_ids, visible


def _resolve_element_mask(input: RfDiffusion2Input, token_ids: Tensor) -> Tensor:
    r"""Return the per-token atom/small-molecule mask in the dense or nested token layout."""
    if input.small_molecule_mask is not None:
        return input.small_molecule_mask.to(device=token_ids.device, dtype=torch.bool)
    if input.element_ids is not None:
        element_ids = input.element_ids.to(device=token_ids.device, dtype=torch.long)
        flat_elements = _flatten_token(element_ids)
        mask = (flat_elements >= 0) & (flat_elements < element_class_count())
        return _wrap_token_like(token_ids, mask)
    flat_tokens = _flatten_token(token_ids).long()
    return _wrap_token_like(token_ids, flat_tokens == TOKEN_INDEX["OTHER"])


def _terminus_flags(
    input: RfDiffusion2Input, small_molecule_mask: Tensor, batch_size: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    r"""Return per-token N- and C-terminus indicator fields for dense or nested token batches."""
    if input.terminus_types is not None:
        types = input.terminus_types.to(device=device, dtype=torch.long)
    else:
        chain = input.chain_index.to(device=device, dtype=torch.long)
        flat_chain = _flatten_token(chain).long()
        flat_is_atom = _flatten_token(small_molecule_mask).bool()
        token_batch = (
            chain.packed_batch_indices(device=chain.device, dtype=torch.long)
            if isinstance(chain, NestedTensor)
            else torch.arange(int(chain.shape[0]), device=chain.device, dtype=torch.long).repeat_interleave(
                int(chain.shape[1])
            )
        )
        types_flat = torch.zeros(flat_chain.shape[0], dtype=torch.long, device=device)
        # Group by (batch, chain) and mark first/last polymer token; upstream overwrites N with C for length one.
        polymer = ~flat_is_atom
        if bool(polymer.any()):
            keys = token_batch * (int(flat_chain.max().item()) + 1 if flat_chain.numel() else 1) + flat_chain
            key_values, inverse = torch.unique(keys[polymer], return_inverse=True)
            poly_rows = torch.nonzero(polymer, as_tuple=True)[0]
            order = torch.argsort(inverse, stable=True)
            sorted_inverse = inverse[order]
            sorted_rows = poly_rows[order]
            counts = torch.bincount(sorted_inverse, minlength=key_values.shape[0])
            starts = torch.cat((counts.new_zeros(1), counts.cumsum(0)))[:-1]
            first_rows = sorted_rows[starts]
            last_rows = sorted_rows[starts + counts - 1]
            types_flat[first_rows] = 1
            types_flat[last_rows] = 2
        types = _wrap_token_like(chain, types_flat)
    dtype = input.residue_type_features.dtype
    nterm = (types == 1).to(dtype=dtype)
    cterm = (types == 2).to(dtype=dtype)
    return nterm, cterm


def _pair_token_indices(reference: Tensor) -> tuple[Tensor, Tensor]:
    r"""Return packed pair row/column token indices for dense or nested token fields."""
    offsets, lengths, batch = _token_offsets_for_layout(reference)
    device = offsets.device
    pair_counts = lengths.square()
    pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)))
    pair_batch = torch.repeat_interleave(torch.arange(batch, device=device, dtype=torch.long), pair_counts)
    pair_local = torch.arange(int(pair_offsets[-1]), device=device, dtype=torch.long) - pair_offsets[pair_batch]
    pair_lengths = lengths[pair_batch].clamp_min(1)
    base = offsets[pair_batch]
    return base + pair_local // pair_lengths, base + pair_local % pair_lengths


def _flatten_token(value: Tensor) -> Tensor:
    r"""Return packed token storage for dense or nested token features."""
    if isinstance(value, NestedTensor):
        return value.values()
    return value.reshape(-1, *value.shape[2:])


def _flatten_pair(value: Tensor) -> Tensor:
    r"""Return packed pair storage for dense or nested pair features."""
    if isinstance(value, NestedTensor):
        return value.values()
    return value.reshape(-1, *value.shape[3:])


def _wrap_token_like(reference: Tensor, flat: Tensor) -> Tensor:
    r"""Repackage packed token values with a dense or nested token feature's layout."""
    if isinstance(reference, NestedTensor):
        return reference.packed_with_static_tail(flat)
    batch, length = reference.shape[:2]
    return flat.reshape(batch, length, *flat.shape[1:])


def _broadcast_token_to_pair(token: Tensor, pair_reference: Tensor, *, first_axis: bool) -> Tensor:
    r"""Broadcast per-token channels to a pair layout along the first or second token axis."""
    if not isinstance(token, NestedTensor) and not isinstance(pair_reference, NestedTensor):
        return token.unsqueeze(2) if first_axis else token.unsqueeze(1)
    if not isinstance(token, NestedTensor) or not isinstance(pair_reference, NestedTensor):
        raise TypeError("dense and nested token/pair features cannot be mixed")
    row_token, col_token = _pair_token_indices(token)
    indices = row_token if first_axis else col_token
    flat = token.values()[indices]
    return pair_reference.packed_with_static_tail(flat)


def _wrap_pair_like(reference: Tensor, flat: Tensor) -> Tensor:
    r"""Repackage packed pair values with a dense or nested pair feature's layout."""
    if isinstance(reference, NestedTensor):
        return reference.packed_with_static_tail(flat)
    batch, length = reference.shape[:2]
    return flat.reshape(batch, length, length, *flat.shape[1:])


def _residue_atom_distances(
    index: Tensor,
    bond_feats: Tensor,
    distance_matrix: Tensor,
    small_molecule_mask_values: Tensor,
    *,
    min_residue_position: int = -32,
    max_residue_position: int = 32,
    max_atom_position: int = 8,
) -> tuple[Tensor, Tensor]:
    r"""Compute upstream residue and small-molecule pair distance features for dense or nested batches."""
    device = index.device
    flat_index = _flatten_token(index).long()
    flat_bond = _flatten_pair(bond_feats).long()
    flat_distance = _flatten_pair(distance_matrix)
    flat_small_molecule_mask = _flatten_token(small_molecule_mask_values).bool()
    offsets, lengths, batch_size = _token_offsets_for_layout(index)
    token_batch = (
        index.packed_batch_indices(device=device, dtype=torch.long)
        if isinstance(index, NestedTensor)
        else torch.arange(batch_size, device=device, dtype=torch.long).repeat_interleave(int(index.shape[1]))
    )
    pair_counts = lengths.square()
    pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)))
    pair_batch = torch.repeat_interleave(torch.arange(batch_size, device=device, dtype=torch.long), pair_counts)
    pair_local = torch.arange(int(pair_offsets[-1]), device=device, dtype=torch.long) - pair_offsets[pair_batch]
    pair_lengths = lengths[pair_batch].clamp_min(1)
    base = offsets[pair_batch]
    row_token = base + pair_local // pair_lengths
    col_token = base + pair_local % pair_lengths
    sequence_separation = flat_index[col_token] - flat_index[row_token]

    def pair_index_between(token_a: Tensor, token_b: Tensor) -> Tensor:
        pair_batch_ids = token_batch[token_a]
        a_local = token_a - offsets[pair_batch_ids]
        b_local = token_b - offsets[pair_batch_ids]
        return pair_offsets[pair_batch_ids] + a_local * lengths[pair_batch_ids] + b_local

    residue_distances_protein = torch.clamp(sequence_separation, min_residue_position, max_residue_position).to(
        dtype=flat_distance.dtype
    )
    residue_distances_small_molecule = torch.full_like(residue_distances_protein, max_residue_position + 1)
    atom_distances_small_molecule = (
        torch.nan_to_num(flat_distance, posinf=float(max_atom_position)).long().to(dtype=flat_distance.dtype)
    )
    atom_distances_protein = torch.full_like(atom_distances_small_molecule, max_atom_position + 1)
    row_small_molecule_mask = flat_small_molecule_mask[row_token]
    column_small_molecule_mask = flat_small_molecule_mask[col_token]
    protein_pair_mask = (~row_small_molecule_mask) & (~column_small_molecule_mask)
    small_molecule_pair_mask = row_small_molecule_mask & column_small_molecule_mask
    interaction_pair_mask = row_small_molecule_mask ^ column_small_molecule_mask
    residue_distances_interaction = torch.full_like(residue_distances_protein, max_residue_position)
    atom_distances_interaction = torch.full_like(atom_distances_small_molecule, max_atom_position)

    bond_entries = (flat_bond == 6) & row_small_molecule_mask
    if bool(bond_entries.any()):
        small_molecule_tokens = torch.nonzero(flat_small_molecule_mask, as_tuple=True)[0]
        small_molecule_batch = token_batch[small_molecule_tokens]
        small_molecule_local_indices = small_molecule_tokens - offsets[small_molecule_batch]
        partner_small_molecule_tokens = row_token[bond_entries]
        partner_protein_tokens = col_token[bond_entries]
        bond_batch = token_batch[partner_small_molecule_tokens]
        partner_small_molecule_local_indices = partner_small_molecule_tokens - offsets[bond_batch]
        pair_index = (
            pair_offsets[small_molecule_batch][:, None]
            + small_molecule_local_indices[:, None] * lengths[small_molecule_batch][:, None]
            + partner_small_molecule_local_indices[None, :]
        )
        same_small_molecule_bond = small_molecule_batch[:, None] == bond_batch[None, :]
        safe_pair_index = torch.where(same_small_molecule_bond, pair_index, torch.zeros_like(pair_index))
        distances = torch.where(
            same_small_molecule_bond,
            atom_distances_small_molecule[safe_pair_index],
            torch.full(pair_index.shape, float("inf"), dtype=flat_distance.dtype, device=device),
        )
        bond_counts = torch.zeros(batch_size, dtype=torch.long, device=device).index_add_(
            0, bond_batch, torch.ones_like(bond_batch)
        )
        has_bond_batch = bond_counts > 0
        best_bond = torch.argmin(distances, dim=1)
        closest_protein_by_token = torch.zeros(int(flat_small_molecule_mask.shape[0]), dtype=torch.long, device=device)
        closest_protein_by_token[small_molecule_tokens] = partner_protein_tokens[best_bond]
        small_molecule_valid = torch.zeros(int(flat_small_molecule_mask.shape[0]), dtype=torch.bool, device=device)
        small_molecule_valid[small_molecule_tokens] = has_bond_batch[small_molecule_batch]

        protein_tokens = torch.nonzero(~flat_small_molecule_mask, as_tuple=True)[0]
        protein_batch = token_batch[protein_tokens]
        bond_protein_residue = flat_index[partner_protein_tokens]
        residue_difference = torch.clamp(
            bond_protein_residue[None, :] - flat_index[protein_tokens][:, None],
            min_residue_position,
            max_residue_position,
        )
        same_protein_bond = protein_batch[:, None] == bond_batch[None, :]
        abs_difference = torch.where(
            same_protein_bond,
            (flat_index[protein_tokens][:, None] - bond_protein_residue[None, :]).abs().to(dtype=flat_distance.dtype),
            torch.full(residue_difference.shape, float("inf"), dtype=flat_distance.dtype, device=device),
        )
        # Preserve upstream selection semantics for each protein token and its bonded atom token.
        best_protein_bond = torch.argmin(abs_difference, dim=1)
        closest_atom_protein = partner_small_molecule_tokens[best_protein_bond]
        closest_atom_by_token = torch.zeros(int(flat_small_molecule_mask.shape[0]), dtype=torch.long, device=device)
        closest_atom_by_token[protein_tokens] = closest_atom_protein
        protein_valid = torch.zeros(int(flat_small_molecule_mask.shape[0]), dtype=torch.bool, device=device)
        protein_valid[protein_tokens] = has_bond_batch[protein_batch]

        row_interaction_mask = interaction_pair_mask & row_small_molecule_mask
        if bool(row_interaction_mask.any()):
            pair_rows = torch.nonzero(row_interaction_mask, as_tuple=True)[0]
            small_molecule_token = row_token[pair_rows]
            protein_token = col_token[pair_rows]
            valid = small_molecule_valid[small_molecule_token]
            closest_protein = closest_protein_by_token[small_molecule_token]
            residue_distances_interaction[pair_rows] = torch.where(
                valid,
                torch.clamp(
                    flat_index[protein_token] - flat_index[closest_protein], min_residue_position, max_residue_position
                ).to(dtype=flat_distance.dtype),
                residue_distances_interaction[pair_rows],
            )
            atom_valid = protein_valid[protein_token]
            closest_atom = closest_atom_by_token[protein_token]
            safe_small_molecule = torch.where(atom_valid, small_molecule_token, torch.zeros_like(small_molecule_token))
            safe_atom = torch.where(atom_valid, closest_atom, torch.zeros_like(closest_atom))
            pair = pair_index_between(safe_small_molecule, safe_atom)
            atom_distances_interaction[pair_rows] = torch.where(
                atom_valid,
                atom_distances_small_molecule[pair] + 1,
                atom_distances_interaction[pair_rows],
            )
        column_interaction_mask = interaction_pair_mask & column_small_molecule_mask
        if bool(column_interaction_mask.any()):
            pair_rows = torch.nonzero(column_interaction_mask, as_tuple=True)[0]
            protein_token = row_token[pair_rows]
            small_molecule_token = col_token[pair_rows]
            valid = small_molecule_valid[small_molecule_token]
            closest_protein = closest_protein_by_token[small_molecule_token]
            residue_distances_interaction[pair_rows] = torch.where(
                valid,
                torch.clamp(
                    flat_index[closest_protein] - flat_index[protein_token], min_residue_position, max_residue_position
                ).to(dtype=flat_distance.dtype),
                residue_distances_interaction[pair_rows],
            )
            atom_valid = protein_valid[protein_token]
            closest_atom = closest_atom_by_token[protein_token]
            safe_atom = torch.where(atom_valid, closest_atom, torch.zeros_like(closest_atom))
            safe_small_molecule = torch.where(atom_valid, small_molecule_token, torch.zeros_like(small_molecule_token))
            pair = pair_index_between(safe_atom, safe_small_molecule)
            atom_distances_interaction[pair_rows] = torch.where(
                atom_valid,
                atom_distances_small_molecule[pair] + 1,
                atom_distances_interaction[pair_rows],
            )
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
    return _wrap_pair_like(bond_feats, residue_distances), _wrap_pair_like(bond_feats, atom_distances)


def _generate_cbeta(N: Tensor, Ca: Tensor, C: Tensor) -> Tensor:
    r"""Recreate virtual C-beta coordinates from N, CA, and C (upstream Rosetta constants)."""
    b = Ca - N
    c = C - Ca
    a = torch.cross(b, c, dim=-1)
    return -0.57910144 * a + 0.5689693 * b - 0.5441217 * c + Ca


def _dihedral_angle_eps(a: Tensor, b: Tensor, c: Tensor, d: Tensor, eps: float = 1e-4) -> Tensor:
    b0 = a - b
    b1 = c - b
    b2 = d - c
    b1n = b1 / (torch.norm(b1, dim=-1, keepdim=True) + eps)
    v = b0 - torch.sum(b0 * b1n, dim=-1, keepdim=True) * b1n
    w = b2 - torch.sum(b2 * b1n, dim=-1, keepdim=True) * b1n
    x = torch.sum(v * w, dim=-1)
    y = torch.sum(torch.cross(b1n, v, dim=-1) * w, dim=-1)
    return torch.atan2(y + eps, x + eps)


def _plane_angle_eps(a: Tensor, b: Tensor, c: Tensor, eps: float = 1e-4) -> Tensor:
    v = a - b
    w = c - b
    vn = v / (torch.norm(v, dim=-1, keepdim=True) + eps)
    wn = w / (torch.norm(w, dim=-1, keepdim=True) + eps)
    return torch.acos(torch.clamp(torch.sum(vn * wn, dim=-1), -0.999, 0.999))


def _replace_atom_token_frames(
    coordinate_values: Tensor, atom_tokens: Tensor, frame_atom_index: Tensor | None
) -> Tensor:
    r"""Substitute frame atoms into slots 0..2 of atom tokens for template pair and structure l1 features."""
    if frame_atom_index is None:
        return coordinate_values
    nested = isinstance(coordinate_values, NestedTensor)
    batch_size = int(atom_tokens.shape[0])
    device = atom_tokens.device
    flat_coordinates = (
        coordinate_values.values().clone()
        if nested
        else coordinate_values.reshape(-1, *coordinate_values.shape[2:]).clone()
    )
    flat_atoms = _flatten_token(atom_tokens).bool()
    atom_positions = torch.nonzero(flat_atoms, as_tuple=True)[0]
    if atom_positions.numel() == 0:
        return coordinate_values
    if isinstance(frame_atom_index, NestedTensor):
        frames = frame_atom_index.values()
        if frames.shape[0] != atom_positions.numel():
            fail(
                "value_invalid",
                RequestRef("frame_atom_index", str(tuple(frames.shape))),
                reason="nested frame rows do not match atom tokens",
            )
    else:
        if frame_atom_index.shape[0] == 1:
            frames = frame_atom_index[0]
        elif (
            frame_atom_index.shape[1] * frame_atom_index.shape[0] == atom_positions.numel()
            or frame_atom_index.shape[1] == atom_positions.numel()
        ):
            frames = frame_atom_index.reshape(-1, *frame_atom_index.shape[-2:])
        else:
            fail(
                "value_invalid",
                RequestRef("frame_atom_index", str(tuple(frame_atom_index.shape))),
                reason="dense frame rows do not match atom tokens",
            )
    frames = frames.to(device=device, dtype=torch.long)
    if frames.shape[0] != atom_positions.numel():
        fail(
            "value_invalid",
            RequestRef("frame_atom_index", str(tuple(frames.shape))),
            reason="frame rows do not match atom tokens",
        )
    if isinstance(atom_tokens, NestedTensor):
        token_batch = atom_tokens.packed_batch_indices(device=device, dtype=torch.long)
        offsets = atom_tokens.packed_offsets(device=device, dtype=torch.long)
    else:
        length = int(atom_tokens.shape[1])
        token_batch = torch.arange(batch_size, device=device, dtype=torch.long).repeat_interleave(length)
        offsets = torch.arange(batch_size + 1, device=device, dtype=torch.long) * length
    atom_batch = token_batch[atom_positions]
    atom_counts = torch.bincount(atom_batch, minlength=batch_size)
    atom_starts = torch.cat((atom_counts.new_zeros(1), atom_counts.cumsum(0)))[:-1]
    atom_rank = torch.arange(atom_positions.numel(), device=device) - atom_starts[atom_batch]
    local_atom_tokens = atom_positions - offsets[atom_batch]
    target_rank = atom_rank[:, None] + frames[..., 0]
    in_range = (target_rank >= 0) & (target_rank < atom_counts[atom_batch][:, None])
    safe_rank = atom_starts[atom_batch][:, None] + torch.where(in_range, target_rank, torch.zeros_like(target_rank))
    target_local = local_atom_tokens[safe_rank]
    target_global = offsets[atom_batch][:, None] + target_local
    slot = frames[..., 1].clamp(0, 35)
    selected = flat_coordinates[target_global, slot]
    valid = in_range[..., None]
    selected = torch.where(valid, selected, flat_coordinates[atom_positions[:, None], frames[..., 1].clamp(0, 35)])
    flat_coordinates[atom_positions[:, None], torch.arange(3, device=device)[None, :], :] = selected
    if nested:
        return coordinate_values.packed_with_static_tail(flat_coordinates)  # type: ignore
    return flat_coordinates.reshape_as(coordinate_values)


def _coordinates_to_template_2d(
    coordinate_values: Tensor,
    pair_reference: Tensor,
    atom_tokens: Tensor,
    frame_atom_index: Tensor | None = None,
    *,
    use_cb: bool = False,
) -> tuple[Tensor, Tensor]:
    r"""Convert dense or nested backbone/frame coordinates into the 68-channel upstream template pair."""
    if frame_atom_index is not None:
        coordinate_values = _replace_atom_token_frames(coordinate_values, atom_tokens, frame_atom_index)
    nested = isinstance(coordinate_values, NestedTensor)
    flat = coordinate_values.values() if nested else coordinate_values.reshape(-1, *coordinate_values.shape[2:])
    row_token, col_token = _pair_token_indices(atom_tokens)
    N, Ca, C = flat[:, 0, :], flat[:, 1, :], flat[:, 2, :]
    Cb = _generate_cbeta(N, Ca, C)
    if use_cb:
        start = Cb
    else:
        start = Ca
    distance = torch.linalg.vector_norm(start[row_token] - start[col_token], dim=-1)
    distance = torch.where(torch.isnan(distance), torch.full_like(distance, 999.9), distance)
    diagonal = (row_token == col_token).to(distance.dtype)
    d0 = distance + 999.9 * diagonal
    valid = d0 < 20.0
    Ca_i, Cb_i, N_i = Ca[row_token], Cb[row_token], N[row_token]
    Ca_j, Cb_j = Ca[col_token], Cb[col_token]
    zero = torch.zeros_like(d0)
    dih1 = torch.where(valid, _dihedral_angle_eps(Ca_i, Cb_i, Cb_j, Ca_j), zero)
    dih2 = torch.where(valid, _dihedral_angle_eps(N_i, Ca_i, Cb_i, Cb_j), zero)
    ang1 = torch.where(valid, _plane_angle_eps(Ca_i, Cb_i, Cb_j), zero)
    final_distance = torch.where(d0 >= 20.0, torch.full_like(d0, 999.9), d0)
    c6d = torch.nan_to_num(torch.stack((final_distance, dih1, dih2, ang1), dim=-1), nan=0.0)
    dstep1 = (4.0 - 1.0) / 30.0
    dstep2 = (20.0 - 4.0) / 30.0
    bin_edges = torch.cat(
        (
            torch.linspace(1.0 + dstep1, 4.0, 30, dtype=d0.dtype, device=d0.device),
            torch.linspace(4.0 + dstep2, 20.0, 30, dtype=d0.dtype, device=d0.device),
        )
    )
    bins = torch.bucketize(c6d[:, 0].contiguous(), bin_edges).long()
    distance_onehot = F.one_hot(bins, num_classes=61).to(dtype=c6d.dtype)
    orientation = torch.cat((torch.sin(c6d[:, 1:]), torch.cos(c6d[:, 1:])), dim=-1)
    mask = torch.ones_like(d0)
    pair_flat = torch.cat((distance_onehot, orientation, mask[:, None]), dim=-1)
    if isinstance(pair_reference, NestedTensor):
        pair = pair_reference.packed_with_static_tail(pair_flat)
        pair_mask = pair_reference.packed_with_static_tail(torch.ones_like(pair_flat[:, 0], dtype=torch.bool))
    else:
        batch, length = pair_reference.shape[:2]
        pair = pair_flat.reshape(batch, length, length, 68)  # type: ignore
        pair_mask = torch.ones((batch, length, length), dtype=torch.bool, device=pair.device)  # type: ignore
    return pair, pair_mask


def _get_torsions_tokens(
    converter: RfDiffusion2CoordinateConverter, coordinate_values: Tensor, tokens: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Compute canonical all-atom torsions, alternate torsions, masks, and planarity for dense or nested tokens."""
    nested = isinstance(tokens, NestedTensor)
    flat_tokens = _flatten_token(tokens).long()
    flat_coordinates = (
        coordinate_values.values() if nested else coordinate_values.reshape(-1, *coordinate_values.shape[2:])
    )
    offsets, lengths, batch = _token_offsets_for_layout(tokens)
    if nested:
        nested_tokens = cast(NestedTensor, tokens)
        token_batch = nested_tokens.packed_batch_indices(device=tokens.device, dtype=torch.long)
        token_local = nested_tokens.packed_local_indices(device=tokens.device, dtype=torch.long)
    else:
        length = int(tokens.shape[1])
        token_batch = torch.arange(batch, device=tokens.device, dtype=torch.long).repeat_interleave(length)
        token_local = torch.arange(length, device=tokens.device, dtype=torch.long).repeat(batch)
    total = int(flat_tokens.shape[0])
    chemistry = get_chem_data(ChemistryProfile.ALL_ATOM_CIF_TRP)
    ideal_coordinates = _idealize_reference_frame(
        flat_tokens.unsqueeze(0), flat_coordinates.unsqueeze(0), canonical_tokens=True
    )[0]
    torsion_indices = converter.torsion_indices[flat_tokens]
    torsion_mask = torsion_indices[..., -1] > 0
    local = token_local[:, None, None] - (torsion_indices < 0).to(dtype=torch.long)
    local = torch.remainder(local, lengths[token_batch][:, None, None])
    global_index = offsets[token_batch][:, None, None] + local
    atoms = torsion_indices.abs().to(dtype=torch.long)
    by = ideal_coordinates[global_index, atoms]
    torsions = torch.zeros(
        (total, chemistry.NTOTALDOFS, 2), dtype=flat_coordinates.dtype, device=flat_coordinates.device
    )
    torsions[:, :7, :] = dihedral_features(by[:, :7, 0, :], by[:, :7, 1, :], by[:, :7, 2, :], by[:, :7, 3, :])
    torsions[:, 2, :] = -torsions[:, 2, :]
    torsions[:, 10:, :] = dihedral_features(by[:, 10:, 0, :], by[:, 10:, 1, :], by[:, 10:, 2, :], by[:, 10:, 3, :])
    nc = 0.5 * (ideal_coordinates[:, 0, :3] + ideal_coordinates[:, 2, :3])
    ca = ideal_coordinates[:, 1, :3]
    cb = ideal_coordinates[:, 4, :3]
    angle = angle_features(cb - ca, nc - ca)
    reference = converter.ref_angles[flat_tokens][..., 0, :]
    torsions[:, 7, :] = torch.stack(
        (torch.sum(angle * reference, dim=-1), angle[..., 0] * reference[..., 1] - angle[..., 1] * reference[..., 0]),
        dim=-1,
    )
    ncca = nc - ca
    ncp = ideal_coordinates[:, 2, :3] - ideal_coordinates[:, 0, :3]
    ncpp = ncp - (torch.sum(ncp * ncca, dim=-1, keepdim=True) / torch.sum(ncca * ncca, dim=-1, keepdim=True) * ncca)
    angle = angle_features(cb - ca, ncpp)
    reference = converter.ref_angles[flat_tokens][..., 1, :]
    torsions[:, 8, :] = torch.stack(
        (torch.sum(angle * reference, dim=-1), angle[..., 0] * reference[..., 1] - angle[..., 1] * reference[..., 0]),
        dim=-1,
    )
    cg = ideal_coordinates[:, 5, :3]
    angle = angle_features(cg - cb, ca - cb)
    reference = converter.ref_angles[flat_tokens][..., 2, :]
    torsions[:, 9, :] = torch.stack(
        (torch.sum(angle * reference, dim=-1), angle[..., 0] * reference[..., 1] - angle[..., 1] * reference[..., 0]),
        dim=-1,
    )
    alpha_mask = torsion_mask
    nan0 = torch.isnan(torsions[..., 0])
    nan1 = torch.isnan(torsions[..., 1])
    torsions[..., 0] = torch.where(nan0, torch.ones_like(torsions[..., 0]), torsions[..., 0])
    torsions[..., 1] = torch.where(nan1, torch.zeros_like(torsions[..., 1]), torsions[..., 1])
    torsions_alt = torsions.clone()
    flip = converter.torsion_can_flip[flat_tokens].to(torch.bool)
    torsions_alt = torch.where(flip[..., None], -torsions_alt, torsions_alt)
    planar = torch.zeros((total, chemistry.NTOTALDOFS), dtype=torch.bool, device=flat_coordinates.device)
    planar[:, 5] = flat_tokens == TOKEN_INDEX["Y"]
    if nested:
        return (
            tokens.packed_with_static_tail(torsions),  # type: ignore
            tokens.packed_with_static_tail(torsions_alt),  # type: ignore
            tokens.packed_with_static_tail(alpha_mask),  # type: ignore
            tokens.packed_with_static_tail(planar),  # type: ignore
        )
    length = flat_tokens.shape[0] // max(batch, 1)
    return (
        torsions.reshape(batch, length, *torsions.shape[1:]),
        torsions_alt.reshape(batch, length, *torsions_alt.shape[1:]),
        alpha_mask.reshape(batch, length, *alpha_mask.shape[1:]),
        planar.reshape(batch, length, *planar.shape[1:]),
    )


def _compute_all_atom(
    converter: RfDiffusion2CoordinateConverter, seq: Tensor, coordinate_values: Tensor, torsion_angles: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Compute torsional frames and all-atom coordinates using the shared canonical converter."""
    ids = _flatten_token(seq).long()
    total = int(ids.shape[0])
    raw_coordinates = (
        coordinate_values.values()
        if isinstance(coordinate_values, NestedTensor)
        else coordinate_values.reshape(total, *coordinate_values.shape[-2:])
    )
    alpha_values = (
        torsion_angles.values()
        if isinstance(torsion_angles, NestedTensor)
        else torsion_angles.reshape(total, *torsion_angles.shape[-2:])
    )
    frames, atoms = converter.compute_all_atom(
        ids.unsqueeze(0),
        raw_coordinates.unsqueeze(0),
        alpha_values.unsqueeze(0),
    )
    if isinstance(coordinate_values, NestedTensor):
        wrapped_atoms = coordinate_values.packed_with_static_tail(atoms[0])
    else:
        wrapped_atoms = atoms[0].reshape(coordinate_values.shape[0], coordinate_values.shape[1], *atoms[0].shape[1:])  # type: ignore
    return frames, wrapped_atoms


def _flatten_template_fields(
    fields: list[Tensor],
    flat_reference: NestedTensor,
    templates: int,
    *,
    pair: bool = False,
) -> Tensor:
    r"""Stack per-template dense/nested fields in flattened ``(item, template)`` batch order."""
    if templates == 1:
        return fields[0]
    if not isinstance(flat_reference, NestedTensor):
        return torch.stack(fields, dim=1)
    device = flat_reference.device
    flat_lengths = flat_reference.element_sizes()[:, 0].to(torch.long)
    batch_size = int(flat_lengths.shape[0]) // templates
    if pair:
        flat_counts = flat_lengths.square()
        flat_pair_offsets = torch.cat((flat_counts.new_zeros(1), flat_counts.cumsum(0)))
        flat_batch = torch.repeat_interleave(torch.arange(batch_size * templates), flat_counts)
        flat_local = torch.arange(int(flat_pair_offsets[-1])) - flat_pair_offsets[flat_batch]
        src_lengths = fields[0].element_sizes()[:, 0].to(torch.long)  # type: ignore
        src_counts = src_lengths.square()
        src_offsets = torch.cat((src_counts.new_zeros(1), src_counts.cumsum(0)))
        src_index = src_offsets[flat_batch // templates] + flat_local
        template_index = flat_batch % templates
    else:
        flat_batch = flat_reference.packed_batch_indices().to(torch.long)
        flat_local = flat_reference.packed_local_indices().to(torch.long)
        src_lengths = fields[0].element_sizes()[:, 0].to(torch.long)  # type: ignore
        src_offsets = torch.cat((src_lengths.new_zeros(1), src_lengths.cumsum(0)))
        src_index = src_offsets[flat_batch // templates] + flat_local
        template_index = flat_batch % templates
    stacked = torch.stack([field.values() for field in fields], dim=0)
    gathered = stacked[template_index.to(device), src_index.to(device)]
    return flat_reference.packed_with_static_tail(gathered)


def _template_axis_attention(module: nn.Module, query: Tensor, template: Tensor, templates: int) -> Tensor:
    r"""Apply a dense attention kernel across the template axis of packed nested token features."""
    if not isinstance(query, NestedTensor):
        raise TypeError("template-axis attention helper expects nested token features")
    _, lengths, _ = _token_offsets_for_layout(query)
    token_batch = query.packed_batch_indices(device=query.device, dtype=torch.long)
    token_local = query.packed_local_indices(device=query.device, dtype=torch.long)
    flat_lengths = lengths.repeat_interleave(templates)
    flat_offsets = torch.cat((flat_lengths.new_zeros(1), flat_lengths.cumsum(0)))
    template_ids = torch.arange(templates, device=query.device)
    source = flat_offsets[token_batch[:, None] * templates + template_ids[None, :]] + token_local[:, None]
    keys = template.values()[source]
    values = query.values().unsqueeze(1)
    output = module(values, keys, keys).squeeze(1)
    return query.packed_with_static_tail(output)


def _template_axis_pair_attention(
    module: nn.Module,
    query_pair: Tensor,
    template_pair: Tensor,
    token_reference: Tensor,
    templates: int,
) -> Tensor:
    r"""Apply a dense attention kernel across templates for packed nested pair features."""
    if not isinstance(query_pair, NestedTensor):
        raise TypeError("template-axis pair attention helper expects nested pair features")
    _, lengths, batch_size = _token_offsets_for_layout(token_reference)
    device = query_pair.device
    pair_counts = lengths.square()
    pair_offsets = torch.cat((pair_counts.new_zeros(1), pair_counts.cumsum(0)))
    pair_batch = torch.repeat_interleave(torch.arange(batch_size, device=device), pair_counts)
    pair_local = torch.arange(int(pair_offsets[-1]), device=device) - pair_offsets[pair_batch]
    flat_lengths = lengths.repeat_interleave(templates)
    flat_counts = flat_lengths.square()
    flat_offsets = torch.cat((flat_counts.new_zeros(1), flat_counts.cumsum(0)))
    template_ids = torch.arange(templates, device=device)
    source = flat_offsets[pair_batch[:, None] * templates + template_ids[None, :]] + pair_local[:, None]
    keys = template_pair.values()[source]
    values = query_pair.values().unsqueeze(1)
    output = module(values, keys, keys).squeeze(1)
    return query_pair.packed_with_static_tail(output)


def _coordinate_frame_from_rotation_mask(
    coordinate_values: Tensor, rotation_mask: Tensor, frame_atom_index: Tensor
) -> Tensor:
    r"""Replace frame atoms on atom tokens for dense or nested backbone coordinates."""
    nested = isinstance(coordinate_values, NestedTensor)
    values = coordinate_values.values().clone() if nested else coordinate_values.clone()
    mask = rotation_mask.values().bool() if isinstance(rotation_mask, NestedTensor) else rotation_mask.bool()
    if not bool(mask.any()):
        return coordinate_values
    atom_crds = values[mask]
    atom_length = int(atom_crds.shape[0])
    natoms = int(atom_crds.shape[1])
    frames = (
        frame_atom_index.values()
        if isinstance(frame_atom_index, NestedTensor)
        else frame_atom_index.reshape(-1, *frame_atom_index.shape[-2:])
    )
    frames = frames.to(device=values.device, dtype=torch.long)
    if frames.shape[0] != atom_length:
        frames = (
            frames[:atom_length] if frames.shape[0] > atom_length else frames.repeat(atom_length, 1, 1)[:atom_length]
        )
    reindex = atom_frame_index(frames, natoms)
    selected = atom_crds.reshape(atom_length * natoms, 3)[reindex.reshape(-1)]
    values[mask, :3, :] = selected.reshape(atom_length, 3, 3)
    return coordinate_values.packed_with_static_tail(values) if nested else values.reshape_as(coordinate_values)  # type: ignore


def _quaternion_to_rotation(quaternion: Tensor) -> Tensor:
    if not isinstance(quaternion, NestedTensor):
        return quaternion_to_rotation(quaternion)
    return quaternion.packed_with_static_tail(quaternion_to_rotation(quaternion.values()))


def _sample_like(reference: Tensor, generator: torch.Generator | None, *, scale: float = 1.0) -> Tensor:
    r"""Draw a standard normal tensor with the dense or nested reference layout."""
    if isinstance(reference, NestedTensor):
        values = reference.values()
        drawn = draw_normal_like(values, generator) * scale
        return reference.packed_with_static_tail(drawn)
    return draw_normal_like(reference, generator) * scale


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


def _draw_randn(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator | None,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    r"""Draw a normal tensor on the generator's device and transfer to the target device."""
    if generator is not None and generator.device != device:
        return torch.randn(shape, generator=generator, device=generator.device, dtype=dtype).to(device)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def _draw_rand(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator | None,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    r"""Draw a uniform tensor on the generator's device and transfer to the target device."""
    if generator is not None and generator.device != device:
        return torch.rand(shape, generator=generator, device=generator.device, dtype=dtype).to(device)
    return torch.rand(shape, generator=generator, device=device, dtype=dtype)


@cache
def _igso3_cdf_float64(sigma: float = 1.5, num_omega: int = 1000, l_max: int = 1000) -> tuple[Tensor, Tensor]:
    r"""Build the upstream flow-matching IGSO(3) angle CDF lookup for one fixed sigma."""
    omega = torch.linspace(0.0, 1.0, num_omega + 1, dtype=torch.float64).pow(3) * math.pi
    degree = torch.arange(l_max + 1, dtype=torch.float64)
    l_fac_1 = 2.0 * degree + 1.0
    l_fac_2 = -degree * (degree + 1.0)
    numerator = torch.sin((degree[None, :] + 0.5) * omega[:, None])
    exponential = l_fac_1[None, :] * torch.exp(l_fac_2[None, :] * (sigma * sigma) / 2.0)
    pdf = (exponential * numerator).sum(dim=1)
    denominator = torch.sin(0.5 * omega) + 1e-7
    limit = (exponential * l_fac_1[None, :]).sum(dim=1)
    pdf = torch.where(omega <= 1e-7, limit, pdf / denominator)
    pdf = torch.where(torch.isnan(pdf) | torch.isinf(pdf), torch.zeros_like(pdf), pdf)
    density = pdf * (1.0 - torch.cos(omega)) / math.pi
    delta = torch.diff(omega)
    cumulative = torch.cumsum((density[:-1] + density[1:]) * delta / 2.0, dim=0)
    cumulative = cumulative / cumulative[-1].clamp_min(1e-12)
    return omega[1:], cumulative


def _igso3_sample_rotations(
    count: int,
    *,
    generator: torch.Generator | None,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    r"""Sample rotation matrices from IGSO(3) with fixed sigma=1.5 and upstream inverse-CDF interpolation."""
    omega_grid, cdf = _igso3_cdf_float64()
    draw_device = generator.device if generator is not None else device
    vectors = torch.randn((count, 3), generator=generator, device=draw_device, dtype=dtype)
    vectors = vectors / torch.norm(vectors, dim=-1, keepdim=True)
    uniform = torch.rand((count,), generator=generator, device=draw_device, dtype=dtype)
    cdf_dev = cdf.to(draw_device)
    omega_dev = omega_grid.to(draw_device)
    stop = torch.searchsorted(cdf_dev, uniform, right=False).clamp_max(cdf_dev.numel() - 1)
    start = (stop - 1).clamp_min(0)
    cdf_start = cdf_dev[start]
    cdf_stop = cdf_dev[stop]
    delta = (cdf_stop - cdf_start).clamp_min(1e-7)
    weight = ((uniform - cdf_start) / delta).clamp(0.0, 1.0)
    angle = torch.lerp(omega_dev[start], omega_dev[stop], weight)
    rotation_vectors = (vectors * angle[:, None]).to(device=device, dtype=dtype)
    return so3_exp_map(rotation_vectors)


def _rigid_frames_from_atom14(atom14: Tensor) -> tuple[Tensor, Tensor]:
    r"""Construct upstream C-CA-N flipped backbone frames from a token coordinate tensor."""
    p_neg_x_axis = atom14[..., 2, :]
    origin = atom14[..., 1, :]
    p_xy_plane = atom14[..., 0, :]
    eps = 1e-8
    e0 = origin - p_neg_x_axis
    e0 = e0 / torch.sqrt(torch.sum(e0 * e0, dim=-1, keepdim=True) + eps)
    e1 = p_xy_plane - origin
    e1 = e1 - (e0 * e1).sum(dim=-1, keepdim=True) * e0
    e1 = e1 / torch.sqrt(torch.sum(e1 * e1, dim=-1, keepdim=True) + eps)
    e2 = torch.cross(e0, e1, dim=-1)
    rotation = torch.stack((e0, e1, e2), dim=-1)
    flip = torch.diag(torch.tensor((-1.0, 1.0, -1.0), device=atom14.device, dtype=atom14.dtype))
    rotation = rotation @ flip
    return rotation, origin


@cache
def _ala_atom14_tables(device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Return ALA rigid-group frames, atom14 group indices, positions, and mask for atom14_from_rigid."""
    frames = torch.tensor(residue_constants.AMINO_ACID_RIGID_GROUP_DEFAULT_FRAME[0], device=device, dtype=dtype)
    group = torch.tensor(residue_constants.AMINO_ACID_ATOM14_TO_RIGID_GROUP[0], device=device, dtype=torch.long)
    positions = torch.tensor(residue_constants.AMINO_ACID_ATOM14_RIGID_GROUP_POSITIONS[0], device=device, dtype=dtype)
    mask = torch.tensor(residue_constants.AMINO_ACID_ATOM14_MASK[0], device=device, dtype=torch.bool)
    return frames, group, mask, positions


def _atom14_from_rigid(rotation: Tensor, translation: Tensor, *, generator: torch.Generator | None = None) -> Tensor:
    r"""Place idealized ALA atom14 positions on rigid frames with upstream random backbone torsions."""
    frames, group, mask, positions = _ala_atom14_tables(rotation.device, rotation.dtype)
    lead = rotation.shape[:-2]
    draw_device = generator.device if generator is not None else rotation.device
    psi = torch.rand((*lead, 2), generator=generator, device=draw_device, dtype=rotation.dtype)
    if draw_device != rotation.device:
        psi = psi.to(device=rotation.device)
    torsion_sin_cos = psi.unsqueeze(-2).expand(*lead, 7, 2)
    frame_rotation, frame_translation = torsion_angles_to_frames(
        rotation,
        translation,
        torsion_sin_cos,
        default_frames=frames.expand(*lead, *frames.shape),
    )
    group_index = group.expand(*lead, group.numel())
    atom_positions = positions.expand(*lead, *positions.shape)
    atom_mask = mask.expand(*lead, mask.numel())
    atom14 = frames_to_atom14_positions(
        frame_rotation,
        frame_translation,
        atom14_to_rigid_group=group_index,
        atom14_rigid_group_positions=atom_positions,
        atom14_mask=atom_mask,
    )
    full = rotation.new_zeros((*lead, chemistry_profile.NTOTAL, 3))
    ala_atoms = int(mask.sum())
    full[..., :ala_atoms, :] = atom14[..., :ala_atoms, :]
    return full


def _add_fake_frame_legs(
    coordinates: Tensor,
    is_atom: Tensor,
    *,
    generator: torch.Generator | None,
) -> Tensor:
    r"""Add random fake N/C frame legs to atom tokens as upstream inference diffusion does."""
    coordinate_values = coordinates.clone()
    atom_mask = is_atom.bool()
    if not bool(atom_mask.any()):
        return coordinate_values
    atom_coordinates = coordinate_values[atom_mask, 1]
    coordinate_values[atom_mask, :3] = atom_coordinates[:, None, :]
    noise0 = _draw_randn(
        (int(atom_mask.sum().item()), 3),
        generator=generator,
        device=coordinate_values.device,
        dtype=coordinate_values.dtype,
    )
    noise2 = _draw_randn(
        (int(atom_mask.sum().item()), 3),
        generator=generator,
        device=coordinate_values.device,
        dtype=coordinate_values.dtype,
    )
    coordinate_values[atom_mask, 0] = coordinate_values[atom_mask, 0] + noise0
    coordinate_values[atom_mask, 2] = coordinate_values[atom_mask, 2] + noise2
    return coordinate_values


def _idealize_peptide_frames(
    coordinates: Tensor,
    is_atom: Tensor,
    *,
    generator: torch.Generator | None,
) -> Tensor:
    r"""Replace coordinates with idealized ALA atom14 frames from fake-legged backbone rigid frames."""
    legged = _add_fake_frame_legs(coordinates, is_atom, generator=generator)
    rotation, translation = _rigid_frames_from_atom14(legged)
    return _atom14_from_rigid(rotation, translation, generator=generator)


def _align_translation_noise_per_item(
    noise: Tensor,
    target: Tensor,
    token_batch: Tensor,
    batch_size: int,
) -> Tensor:
    r"""Center and Kabsch-align translation noise to each item's target CA cloud as upstream optimal-transport alignment."""
    device = noise.device
    dtype = noise.dtype
    counts = torch.bincount(token_batch, minlength=batch_size).to(dtype=dtype).clamp_min(1.0)
    noise_mean = (
        torch.zeros((batch_size, 3), dtype=dtype, device=device).index_add_(0, token_batch, noise) / counts[:, None]
    )
    target_mean = (
        torch.zeros((batch_size, 3), dtype=dtype, device=device).index_add_(0, token_batch, target) / counts[:, None]
    )
    noise_c = noise - noise_mean[token_batch]
    target_c = target - target_mean[token_batch]
    # Upstream align_structures builds target^T @ noise (P^T/Q swapped in their broadcasting)
    # and rotates the row vectors as noise @ R; centers are used only to fit R.
    cov = torch.zeros((batch_size, 3, 3), dtype=dtype, device=device).index_add_(
        0, token_batch, target_c[:, :, None] * noise_c[:, None, :]
    )
    u, _, vt = _linalg_svd(cov)
    u_t = u.transpose(-1, -2)
    v = vt.transpose(-1, -2)
    sign = torch.sign(_linalg_det(v @ u_t))
    u_t[:, 2, :] = u_t[:, 2, :] * sign[:, None]
    rotation = v @ u_t
    return torch.einsum("nk,nkj->nj", noise_c, rotation[token_batch])


def _flatten_step_field(field: Tensor, steps: int) -> Tensor:
    r"""Return token-major ``(total_tokens, steps, ...)`` values for a trajectory-like field."""
    if isinstance(field, NestedTensor):
        # Nested trajectory fields pack ragged tokens on values axis 0 and step axis 1.
        return field.values()
    if field.ndim >= 3 and field.shape[1] == steps:
        batch = int(field.shape[0])
        length = field.shape[2]
        tail = field.shape[3:]
        return field.permute(0, 2, 1, *range(3, field.ndim)).reshape(batch * length, steps, *tail)
    fail("value_invalid", RequestRef("trajectory", str(tuple(field.shape))))


def _wrap_step_field(
    flat: Tensor,
    *,
    token_reference: Tensor,
    step_reference: Tensor | None,
    steps: int,
) -> Tensor:
    r"""Wrap token-major ``(total_tokens, steps, ...)`` values into dense or nested step-token layout."""
    if isinstance(token_reference, NestedTensor):
        if step_reference is None:
            fail("value_invalid", RequestRef("step_reference", "None"))
        return step_reference.packed_with_static_tail(flat)  # type: ignore
    batch, length = int(token_reference.shape[0]), int(token_reference.shape[1])
    tail = flat.shape[2:]
    return flat.reshape(batch, length, steps, *tail).permute(0, 2, 1, *range(3, 3 + len(tail)))


def _extra_single_features(
    token_ids: Tensor,
    small_molecule_mask: Tensor,
    timestep: Tensor,
    config: RfDiffusion2ExtraFeatureParamsConfig,
    conditions: RfDiffusion2ConditionsConfig,
) -> Tensor:
    r"""Compute extra single-token ROG, ligand SASA, and sinusoidal timestep channels."""
    nested = isinstance(token_ids, NestedTensor)
    device = token_ids.device
    dtype = timestep.dtype
    batch_size = int(token_ids.shape[0])
    flat_ids = _flatten_token(token_ids).long()
    token_batch = (
        cast(NestedTensor, token_ids).packed_batch_indices(device=device, dtype=torch.long)
        if nested
        else torch.arange(batch_size, device=device, dtype=torch.long).repeat_interleave(int(token_ids.shape[1]))
    )
    is_small_molecule = _flatten_token(small_molecule_mask).bool()
    total = int(flat_ids.shape[0])
    is_protein = (flat_ids >= TOKEN_INDEX["A"]) & (flat_ids <= TOKEN_INDEX["O"]) & ~is_small_molecule

    rog_channels = config.radius_of_gyration_bins + 1
    if conditions.radius_of_gyration.active:
        rog = torch.zeros(total, dtype=dtype, device=device)
        rog[is_protein] = float(conditions.radius_of_gyration.rog)
        rog_bins = _bucket_one_hot(
            rog,
            config.radius_of_gyration_low,
            config.radius_of_gyration_high,
            config.radius_of_gyration_bins,
        )
        rog_bins = rog_bins * is_protein.to(dtype=dtype)[:, None]
        rog_features = torch.cat(((~is_protein).to(dtype=dtype)[:, None], rog_bins), dim=-1)
    else:
        rog_features = torch.zeros((total, rog_channels), dtype=dtype, device=device)

    sasa_channels = config.relative_sasa_bins + 1
    if conditions.relative_sasa.active:
        relative_sasa = torch.full((total,), float(conditions.relative_sasa.rasa), dtype=dtype, device=device)
        sasa_bins = _bucket_one_hot(
            relative_sasa,
            config.relative_sasa_low,
            config.relative_sasa_high,
            config.relative_sasa_bins,
        )
        sasa_bins = sasa_bins * is_small_molecule.to(dtype=dtype)[:, None]
        sasa_features = torch.cat(((~is_small_molecule).to(dtype=dtype)[:, None], sasa_bins), dim=-1)
    else:
        sasa_features = torch.zeros((total, sasa_channels), dtype=dtype, device=device)

    # Sinusoidal time embedding scaled by max_positions.
    time = timestep.to(device=device, dtype=dtype).reshape(-1)
    if time.numel() == 1 and batch_size > 1:
        time = time.expand(batch_size)
    token_time = time[token_batch]
    embedding_dim = config.timestep_embedding_dim
    half_dim = embedding_dim // 2
    if half_dim > 1:
        log_denom = math.log(config.timestep_max_positions) / float(half_dim - 1)
        freqs = torch.exp(-log_denom * torch.arange(half_dim, device=device, dtype=dtype))
    else:
        freqs = torch.ones(half_dim, device=device, dtype=dtype)
    angles = (token_time * float(config.timestep_max_positions))[:, None] * freqs[None, :]
    sinusoidal = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
    features = torch.cat((rog_features, sasa_features, sinusoidal), dim=-1)
    if nested:
        return token_ids.packed_with_static_tail(features)  # type: ignore
    length = total // max(batch_size, 1)
    return features.reshape(batch_size, length, features.shape[-1])


def _token_offsets_for_layout(reference: Tensor) -> tuple[Tensor, Tensor, int]:
    r"""Return packed token offsets, lengths, and batch size for dense or nested token fields."""
    device = reference.device
    if isinstance(reference, NestedTensor):
        offsets = reference.packed_offsets(device=device, dtype=torch.long)
        lengths = offsets[1:] - offsets[:-1]
        return offsets, lengths, int(lengths.shape[0])
    batch, length = int(reference.shape[0]), int(reference.shape[1])
    offsets = torch.arange(batch + 1, device=device, dtype=torch.long) * length
    lengths = torch.full((batch,), length, dtype=torch.long, device=device)
    return offsets, lengths, batch


def _lennard_jones_gradient_tokens(
    tokens: Tensor,
    coordinates: Tensor,
    torsions: Tensor,
    converter: RfDiffusion2CoordinateConverter,
    bond_features: Tensor,
    bond_distances: Tensor,
    all_atom_mask: Tensor,
    lennard_jones_parameters: Tensor,
    lennard_jones_correction_parameters: Tensor,
    num_bonds: Tensor,
    lj_lin: float,
    chemistry_rows: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Differentiate item-local Lennard-Jones energies for dense or nested token batches."""
    nested = isinstance(coordinates, NestedTensor)
    device = coordinates.device
    dtype = coordinates.dtype
    offsets, lengths, batch = _token_offsets_for_layout(coordinates)
    token_values = tokens.values().long() if isinstance(tokens, NestedTensor) else tokens.reshape(-1).long()
    if chemistry_rows is None:
        chemistry_values = chemistry_row_ids(token_values, ChemistryProfile.ALL_ATOM_CIF_TRP)
    elif isinstance(chemistry_rows, NestedTensor):
        chemistry_values = chemistry_rows.values().to(device=device, dtype=torch.long).reshape(-1)
    elif nested:
        chemistry_values = chemistry_rows.to(device=device, dtype=torch.long).reshape(-1)
    else:
        chemistry_values = chemistry_rows.to(device=device, dtype=torch.long).reshape(-1)
    raw_coordinates = (
        coordinates.values().detach().clone().requires_grad_(True)
        if nested
        else coordinates.detach().clone().reshape(-1, *coordinates.shape[-2:]).requires_grad_(True)
    )
    torsion_values = (
        torsions.values().detach().clone().requires_grad_(True)
        if isinstance(torsions, NestedTensor)
        else torsions.detach().clone().reshape(-1, *torsions.shape[-2:]).requires_grad_(True)
    )
    bond_values = (
        bond_features.values().reshape(-1).long()
        if isinstance(bond_features, NestedTensor)
        else bond_features.reshape(-1).long()
    )
    distance_values = (
        bond_distances.values().reshape(-1).to(device=device, dtype=dtype)
        if isinstance(bond_distances, NestedTensor)
        else bond_distances.reshape(-1).to(device=device, dtype=dtype)
    )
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
    global_i = offsets[pair_example] + local_i
    global_j = offsets[pair_example] + local_j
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
    distance_ratio_sixth = (distance_ratio * distance_ratio).pow(3)
    distance_ratio_twelfth = distance_ratio_sixth * distance_ratio_sixth
    pair_energy = lennard_jones_epsilon * (distance_ratio_twelfth - 2.0 * distance_ratio_sixth)
    correction = (
        lennard_jones_epsilon
        * (-12.0 * distance_ratio_twelfth / effective + 12.0 * distance_ratio_sixth / effective)
        * (distances - effective)
    )
    pair_energy = pair_energy + torch.where(linear_part, correction, torch.zeros_like(pair_energy))
    token_example = torch.repeat_interleave(torch.arange(batch, device=device), lengths)  # type: ignore
    row_example = token_example[global_i_selected]
    atom_counts = (
        torch.zeros(batch, dtype=dtype, device=device)  # type: ignore
        .index_add_(0, token_example, atom_mask[chemistry_values].sum(dim=-1).to(dtype=dtype))
        .clamp_min(1.0)
    )
    energy_by_example = torch.zeros(batch, dtype=dtype, device=device).index_add_(0, row_example, pair_energy)  # type: ignore
    energy = (energy_by_example / atom_counts).sum()
    coordinate_gradients, gradient_alpha = torch.autograd.grad(energy, (raw_coordinates, torsion_values))
    if nested:
        return coordinates.packed_like(coordinate_gradients), torsions.packed_like(gradient_alpha)  # type: ignore
    return coordinate_gradients.reshape_as(coordinates), gradient_alpha.reshape_as(torsions)


def _chiral_gradient_tokens(coordinates: Tensor, chiral_constraints: Tensor) -> Tensor:
    r"""Differentiate item-local chirality penalties for dense or nested token batches."""
    nested = isinstance(coordinates, NestedTensor)
    offsets, lengths, batch = _token_offsets_for_layout(coordinates)
    device = coordinates.device
    if nested:
        coordinate_values = coordinates.values().detach().clone().requires_grad_(True)
        if isinstance(chiral_constraints, NestedTensor):
            rows = chiral_constraints.values().detach()
            row_batch = chiral_constraints.packed_batch_indices(device=device, dtype=torch.long)
        else:
            rows = chiral_constraints.detach()
            row_batch = torch.arange(batch, device=device).repeat_interleave(rows.shape[1])  # type: ignore
            rows = rows.reshape(-1, rows.shape[-1])
        if rows.shape[0] == 0:
            return torch.zeros_like(coordinates)
        global_tokens = offsets[row_batch].unsqueeze(-1) + rows[:, :4].to(dtype=torch.long)
        ca = coordinate_values[:, 1, :]
    else:
        if chiral_constraints.shape[1] == 0:
            return torch.zeros_like(coordinates)
        batch_size, length = int(coordinates.shape[0]), int(coordinates.shape[1])
        coordinate_values = coordinates.detach().clone().requires_grad_(True)
        rows = chiral_constraints.detach()
        row_batch = torch.arange(batch_size, device=device)[:, None].expand(batch_size, rows.shape[1]).reshape(-1)
        rows = rows.reshape(-1, rows.shape[-1])
        global_tokens = row_batch.to(dtype=torch.long).unsqueeze(-1) * length + rows[:, :4].to(dtype=torch.long)
        ca = coordinate_values.reshape(batch_size * length, *coordinate_values.shape[-2:])[:, 1, :]
    points = ca[global_tokens]
    angles = dihedral_angle(points[:, 0], points[:, 1], points[:, 2], points[:, 3])
    squared = torch.square(angles - rows[:, 4].to(dtype=angles.dtype))
    counts = torch.zeros(batch, dtype=torch.long, device=device).index_add_(  # type: ignore
        0, row_batch, torch.ones(row_batch.shape[0], dtype=torch.long, device=device)
    )
    sums = torch.zeros(batch, dtype=squared.dtype, device=device).index_add_(0, row_batch, squared)  # type: ignore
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
        left_flat = _flatten_token(left)
        right_flat = _flatten_token(right)
        row_token, col_token = _pair_token_indices(state)
        gate_flat = (left_flat[row_token][..., :, None] * right_flat[col_token][..., None, :]).flatten(-2)
        return _pack_nested_values(pair, torch.sigmoid(module.gate_projection(gate_flat)))  # type: ignore
    B, L = pair.shape[:2]
    gate = torch.einsum("bli,bmj->blmij", left, right).reshape(B, L, L, -1)
    return torch.sigmoid(module.gate_projection(gate))  # type: ignore


class _TrunkFeatures(NamedTuple):
    r"""Intermediate tensors prepared for the three-track trunk."""

    latent_msa: Tensor
    full_msa: Tensor
    masked_token_ids: Tensor
    unmasked_token_ids: Tensor
    chemistry_rows: Tensor
    backbone_coordinates: Tensor
    torsion_features: Tensor
    residue_index: Tensor
    token_bond_types: Tensor
    topological_bond_distances: Tensor
    chiral_atom_index: Tensor
    frame_atom_index: Tensor
    single_features: Tensor
    pair_features: Tensor
    template_center_coordinates: Tensor
    template_torsion_features: Tensor
    template_pair_mask: Tensor
    chain_pair_mask: Tensor
    motif_mask: Tensor
    flow_time: Tensor
    element_ids: Tensor | None
    small_molecule_mask: Tensor


class RfDiffusion2TrunkOutput(NamedTuple):
    r"""Representations and per-block trajectories from the RFdiffusion2 trunk."""

    logits: tuple[Tensor, Tensor, Tensor, Tensor]
    sequence_logits: Tensor
    aligned_error_logits: Tensor
    distance_error_logits: Tensor
    binder_probability: Tensor
    backbone_trajectory: Tensor
    torsion_trajectory: Tensor
    all_atom_coordinates: Tensor
    lddt_logits: Tensor
    msa: Tensor
    pair: Tensor
    state: Tensor
    quaternion_updates: Tensor | None


def _init_RfDiffusion2MsaUpdate(module: RfDiffusion2MsaUpdate) -> None:
    lecun_normal_(module.radial_projection.weight)
    lecun_normal_(module.state_projection.weight)
    _zero_bias(module.radial_projection)
    _zero_bias(module.state_projection)


def _init_RfDiffusion2MsaEmbeddings(module: RfDiffusion2MsaEmbeddings) -> None:
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.element_projection.weight)
    lecun_normal_(module.query_embedding.weight)
    lecun_normal_(module.pair_left_embedding.weight)
    lecun_normal_(module.pair_right_embedding.weight)
    lecun_normal_(module.state_embedding.weight)
    _zero_bias(module.msa_projection)


def _init_RfDiffusion2ExtraMsaEmbeddings(module: RfDiffusion2ExtraMsaEmbeddings) -> None:
    lecun_normal_(module.msa_projection.weight)
    lecun_normal_(module.element_projection.weight)
    _zero_bias(module.msa_projection)


def _init_RfDiffusion2BondEmbeddings(module: RfDiffusion2BondEmbeddings) -> None:
    lecun_normal_(module.projection.weight)
    _zero_bias(module.projection)


def _init_RfDiffusion2TemplateEmbedder(module: RfDiffusion2TemplateEmbedder) -> None:
    lecun_normal_(module.pair_projection.weight)
    _zero_bias(module.pair_projection)
    lecun_normal_(module.element_left_projection.weight)
    lecun_normal_(module.element_right_projection.weight)
    nn.init.kaiming_normal_(module.single_input_projection.weight, nonlinearity="relu")
    _zero_bias(module.single_input_projection)
    lecun_normal_(module.single_element_projection.weight)
    lecun_normal_(module.single_output_projection.weight)
    _zero_bias(module.single_output_projection)


def _init_RfDiffusion2TemplatePairStack(module: RfDiffusion2TemplatePairStack) -> None:
    lecun_normal_(module.single_projection.weight)
    lecun_normal_(module.element_projection.weight)
    _zero_bias(module.single_projection)


def _init_RfDiffusion2MsaPairRecycling(module: RfDiffusion2MsaPairRecycling) -> None:
    lecun_normal_(module.distance_projection.weight)
    _zero_bias(module.distance_projection)


def _init_RfDiffusion2AllTrackRecycling(module: RfDiffusion2AllTrackRecycling) -> None:
    lecun_normal_(module.distance_projection.weight)
    _zero_bias(module.distance_projection)
    lecun_normal_(module.torsion_projection.weight)
    _zero_bias(module.torsion_projection)


def _init_RfDiffusion2PairUpdate(module: RfDiffusion2PairUpdate) -> None:
    lecun_normal_(module.radial_projection.weight)
    _zero_bias(module.radial_projection)
    lecun_normal_(module.left_projection.weight)
    _zero_bias(module.left_projection)
    lecun_normal_(module.right_projection.weight)
    _zero_bias(module.right_projection)
    nn.init.zeros_(module.gate_projection.weight)
    nn.init.ones_(module.gate_projection.bias)


def _init_RfDiffusion2OuterProductUpdate(module: RfDiffusion2OuterProductUpdate) -> None:
    lecun_normal_(module.left_projection.weight)
    lecun_normal_(module.right_projection.weight)
    _zero_bias(module.left_projection)
    _zero_bias(module.right_projection)
    nn.init.zeros_(module.output_projection.weight)
    _zero_bias(module.output_projection)


def _init_RfDiffusion2StructureUpdate(module: RfDiffusion2StructureUpdate) -> None:
    lecun_normal_(module.node_projection.weight)
    lecun_normal_(module.edge_projection.weight)
    _zero_bias(module.node_projection)
    _zero_bias(module.edge_projection)


_PARAMETER_INITIALIZERS: dict[type[nn.Module], Callable[[Any], None]] = {
    RfDiffusion2MsaUpdate: _init_RfDiffusion2MsaUpdate,
    RfDiffusion2MsaEmbeddings: _init_RfDiffusion2MsaEmbeddings,
    RfDiffusion2ExtraMsaEmbeddings: _init_RfDiffusion2ExtraMsaEmbeddings,
    RfDiffusion2BondEmbeddings: _init_RfDiffusion2BondEmbeddings,
    RfDiffusion2TemplateEmbedder: _init_RfDiffusion2TemplateEmbedder,
    RfDiffusion2TemplatePairStack: _init_RfDiffusion2TemplatePairStack,
    RfDiffusion2MsaPairRecycling: _init_RfDiffusion2MsaPairRecycling,
    RfDiffusion2AllTrackRecycling: _init_RfDiffusion2AllTrackRecycling,
    RfDiffusion2PairUpdate: _init_RfDiffusion2PairUpdate,
    RfDiffusion2OuterProductUpdate: _init_RfDiffusion2OuterProductUpdate,
    RfDiffusion2StructureUpdate: _init_RfDiffusion2StructureUpdate,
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
class RfDiffusion2Input:
    r"""
    Input tensors for RFdiffusion2 all-atom flow matching.

    Prepared processor inputs are single-item dense tensors with a leading batch axis ``B=1``.
    Dense batches concatenate examples along ``B``. Ragged batches collate per-item tensors into
    batch-first ``NestedTensor`` fields: token-axis fields use ``ragged_dims=(0,)``, pair fields
    use ``(0, 1)``, and frame/chiral lists use ``(0,)``; ``timestep`` remains dense ``(B,)``.
    Indexing one ragged example yields the dense single-item shapes without the leading batch axis.

    Attributes:
        coordinates: Current all-atom coordinates with shape ``(B, L, 36, 3)`` in angstroms.
        coordinate_mask: Available atom coordinates with shape ``(B, L, 36)``.
        residue_type_features: One-hot canonical token features with shape ``(B, L, len(TOKENS))``.
        sequence_visible_mask: Per-token sequence visibility mask with shape ``(B, L)``; hidden positions
            are represented by the canonical mask token in the model while their underlying token
            identity is retained for geometry features.
        residue_index: Per-chain residue indices with shape ``(B, L)``.
        chain_index: Per-token chain identifiers with shape ``(B, L)``.
        token_bond_types: Discrete bond classes with shape ``(B, L, L)``.
        topological_bond_distances: Pairwise topological bond distances with shape ``(B, L, L)``.
        motif_mask: Fixed motif rows with shape ``(B, L)``.
        frame_atom_index: Ligand frame definitions with shape ``(B, A, 3, 2)``.
        chiral_atom_index: Chiral centre definitions with shape ``(B, C, 5)``.
        chemistry_rows: Optional all-atom chemistry-table row indices with shape ``(B, L)``.
        element_ids: Optional per-token element/ATM class indices (``47`` marks non-elements) with shape ``(B, L)``.
        small_molecule_mask: Optional non-polymer atom token mask with shape ``(B, L)``.
        terminus_types: Optional per-token terminus markers with shape ``(B, L)`` (``1`` N, ``2`` C).
        timestep: Current flow time with shape ``(B,)`` in ``[0, 1]``.
        extra_token_features: Optional per-token extra features with shape ``(B, L, C_extra)``.
        self_condition: Optional previous predicted coordinates with shape ``(B, L, 36, 3)``.
    """

    coordinates: Tensor = field(metadata={"ragged_dims": (0,)})
    coordinate_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_type_features: Tensor = field(metadata={"ragged_dims": (0,)})
    sequence_visible_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_index: Tensor = field(metadata={"ragged_dims": (0,)})
    chain_index: Tensor = field(metadata={"ragged_dims": (0,)})
    token_bond_types: Tensor = field(metadata={"ragged_dims": (0, 1)})
    topological_bond_distances: Tensor = field(metadata={"ragged_dims": (0, 1)})
    motif_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    frame_atom_index: Tensor = field(metadata={"ragged_dims": (0,)})
    chiral_atom_index: Tensor = field(metadata={"ragged_dims": (0,)})
    chemistry_rows: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    element_ids: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    small_molecule_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    terminus_types: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    timestep: Tensor | None = field(default=None, metadata={"ragged_dims": ()})
    extra_token_features: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    self_condition: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})


class RfDiffusion2Output(TensorCollection):
    r"""
    Predictions and flow-matching scores from one RFdiffusion2 pass.

    Dense outputs prepend ``B`` to every per-item shape. For ragged inputs, token-axis and pair-axis
    fields are batch-first ``NestedTensor`` values whose indexed examples match dense single-item
    shapes without the leading batch axis; ``binder_probability`` and ``timesteps`` remain dense
    batch-first ``(B, 1)`` and ``(B,)`` tensors.

    Attributes:
        coordinates: Predicted clean all-atom coordinates with shape ``(B, L, 36, 3)`` in angstroms.
        backbone_frames: Per-block predicted backbone coordinates with shape ``(B, S, L, 3, 3)``.
        torsions: Per-block predicted torsion angles with shape ``(B, S, L, 20, 2)``.
        distogram_logits: Pair distance logits with shape ``(B, 61, L, L)``.
        omega_logits: Planar-orientation logits with shape ``(B, 37, L, L)``.
        theta_logits: Dihedral-orientation logits with shape ``(B, 37, L, L)``.
        phi_logits: Dihedral-orientation logits with shape ``(B, 19, L, L)``.
        sequence_logits: Masked canonical token logits with shape ``(B, L, 72)``.
        pae_logits: Predicted aligned error logits with shape ``(B, 64, L, L)``.
        pde_logits: Predicted distance error logits with shape ``(B, 64, L, L)``.
        binder_probability: Binder probability with shape ``(B, 1)``.
        plddt_logits: Per-token lDDT-bin logits with shape ``(B, 50, L)``.
        msa: Final seed MSA representation with shape ``(B, L, C_msa)``.
        pair: Final pair representation with shape ``(B, L, L, C_pair)``.
        state: Final single-state representation with shape ``(B, L, C_state)``.
        quaternions: Optional per-block frame quaternion updates with shape ``(B, S, L, 4)``.
        rotation_scores: Per-block SO(3) vector-field scores with shape ``(B, S, L, 3)``.
        translation_scores: Per-block translation velocity fields with shape ``(B, S, L, 3)``.
        rigid_rotations: Per-block accumulated rigid rotations with shape ``(B, S, L, 3, 3)``.
        rigid_translations: Per-block predicted CA translations with shape ``(B, S, L, 3)``.
        timesteps: Normalized flow times of the prediction with shape ``(B,)``.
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
    rotation_scores: Tensor | None = None
    translation_scores: Tensor | None = None
    rigid_rotations: Tensor | None = None
    rigid_translations: Tensor | None = None
    timesteps: Tensor | None = None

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


class RfDiffusion2Trajectory(TensorCollection):
    r"""
    One RFdiffusion2 reverse-sampling trajectory.

    Trajectories are batch-first and final-first for both dense and ragged batches. Dense fields
    have shape ``(B, S, ...)``; ragged fields are ``NestedTensor`` values with logical shape
    ``(B, S, L, ...)`` over the ragged token axis ``L``. Timesteps are ordered from the final
    denoised step to the initial noisy step.

    Attributes:
        timesteps: Flow times of the sampled steps with shape ``(B, S)``.
        plddt_fraction: Per-step confidence fractions in ``[0, 1]`` with shape ``(B, S, L)``
            (nested over ragged ``L`` for ragged inputs).
        predicted_clean_coordinates: Predicted clean coordinates with shape ``(B, S, L, 36, 3)``
            (nested over ragged ``L`` for ragged inputs).
        next_step_coordinates: Updated coordinates with the same layout as ``predicted_clean_coordinates``.
    """

    timesteps: Tensor
    plddt_fraction: Tensor
    predicted_clean_coordinates: Tensor
    next_step_coordinates: Tensor


class RfDiffusion2SamplingOutput(TensorCollection):
    r"""
    Predictions from one RFdiffusion2 sampling call.

    Attributes:
        coordinates: Final predicted clean all-atom coordinates with shape ``(B, L, 36, 3)`` or the
            matching ragged nested tensor.
        sequence: Decoded canonical sequence one-hot features with shape ``(B, L, 72)`` or the
            matching ragged nested tensor.
        sequence_indices: Decoded canonical sequence token indices with shape ``(B, L)`` or the
            matching ragged nested tensor.
        plddt_fraction: Per-token confidence fractions in ``[0, 1]`` with shape ``(B, L)`` or the
            matching ragged nested tensor.
        backbone_coordinates: Final backbone coordinates with shape ``(B, L, 3, 3)`` or the matching
            ragged nested tensor.
        trajectory: Optional reverse-sampling trajectory retained when requested, dense or ragged
            following the input.

    Dense outputs carry a leading batch axis ``B``. Ragged outputs return batch-first ``NestedTensor``
    values over the token axis for every per-token field with the same batch order as the input;
    indexing one example yields ``(L_i, ...)`` shapes matching dense single-item outputs.
    """

    coordinates: Tensor
    sequence: Tensor
    sequence_indices: Tensor
    plddt_fraction: Tensor
    backbone_coordinates: Tensor
    trajectory: RfDiffusion2Trajectory | None = None
