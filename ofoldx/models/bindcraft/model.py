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

r"""PyTorch BindCraft model."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from tensordict import tensorclass
from torch import Tensor, nn

from ...data.tokenization import STANDARD_AMINO_ACID_TOKEN_IDS, TOKENS
from ...errors import RequestRef, fail
from ...modules.attention import PairBiasedSelfAttention
from ...modules.feedforward import FeedForward
from ...modules.normalization import LayerNorm
from ...modules.pairformer import PairformerBlock
from ...modules.transition import FeedForwardTransition
from ..base import Model
from ..tensors import TensorCollection
from .config import BindCraftAdvancedConfig, BindCraftConfig

_PAE_SCALE = 31.0
_HELIX_CUTOFF = 6.0
_TERMINI_THRESHOLD = 7.0
_CONTACT_TEMPERATURE = 1.0
_SEQUENCE_SEPARATION = 9


class BindCraftModel(Model):
    r"""
    Design and score protein binders with BindCraft.

    ``forward`` accepts [`BindCraftInput`][] and returns [`BindCraftOutput`][].
    [`BindCraftPipeline`][ofoldx.models.bindcraft.BindCraftPipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture and BindCraft settings. Defaults to a new
            [`BindCraftConfig`][ofoldx.models.bindcraft.config.BindCraftConfig].

    Notes:
        Inputs and outputs use the canonical 72-class token vocabulary in
        ``ofoldx.data.tokenization.TOKENS``. For valid tokens, sequence logits outside the
        standard amino acids are masked to ``-inf``, preserving BindCraft's standard amino-acid
        design support.

    Examples:
        >>> import torch
        >>> from ofoldx.models.bindcraft import BindCraftConfig, BindCraftModel
        >>> with torch.device("meta"):
        ...     model = BindCraftModel(BindCraftConfig())
        >>> model.training
        True
    """

    config_class = BindCraftConfig
    config: BindCraftConfig
    trained_classes: Tensor
    _gradient_checkpointing_func: Callable[..., object]

    def __init__(self, config: BindCraftConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        self.gradient_checkpointing = False
        self.input_embeddings = BindCraftInputEmbeddings(config)
        self.trunk_blocks = nn.ModuleList(
            BindCraftTrunkBlock(
                single_size=config.single_size,
                pair_size=config.pair_size,
                num_attention_heads=config.num_attention_heads,
                dropout=config.dropout,
            )
            for _ in range(config.num_trunk_blocks)
        )
        self.pairformer_blocks = nn.ModuleList(
            PairformerBlock(
                single_size=config.single_size,
                pair_size=config.pair_size,
                triangle_multiplication_hidden_size=max(2, config.pair_size // 8),
                triangle_attention_head_size=max(1, config.pair_size // config.num_attention_heads),
                num_triangle_attention_heads=config.num_attention_heads,
                num_pair_attention_heads=config.num_attention_heads,
                expansion=2,
                dropout=config.dropout,
            )
            for _ in range(config.num_pairformer_blocks)
        )
        self.recycle_single = nn.Linear(config.single_size, config.single_size)
        self.recycle_pair = nn.Linear(config.pair_size, config.pair_size)
        self.sequence_head = BindCraftResidualHead(config.single_size, len(TOKENS))
        trained = torch.zeros(len(TOKENS), dtype=torch.bool)
        trained[list(STANDARD_AMINO_ACID_TOKEN_IDS)] = True
        self.register_buffer("trained_classes", trained, persistent=False)
        self.coordinate_head = BindCraftResidualHead(config.single_size, config.num_backbone_atoms * 3)
        self.plddt_head = nn.Linear(config.single_size, 1)
        self.ptm_head = BindCraftResidualHead(config.single_size, 1)
        self.interface_ptm_head = BindCraftResidualHead(config.pair_size + 2 * config.single_size, 1)
        self.pae_head = nn.Linear(config.pair_size, 1)
        self.distogram_head = nn.Linear(config.pair_size, config.num_distogram_bins)
        self.contact_head = nn.Linear(config.pair_size, 1)
        self.interface_head = nn.Linear(config.single_size, 1)
        self.helix_head = nn.Linear(config.single_size, 1)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize linear and normalization parameters with the BindCraft convention."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    if module.weight is not None:
                        nn.init.ones_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            for head in (self.plddt_head, self.interface_head, self.helix_head):
                if head.bias is not None:
                    nn.init.zeros_(head.bias)

    def encode(self, input: BindCraftInput) -> tuple[Tensor, Tensor]:
        r"""
        Embed the input and run every trunk and pairformer block.

        Args:
            input: Prepared BindCraft input tensors.

        Returns:
            The final single representation with shape ``(B, N, single_size)`` and pair
            representation with shape ``(B, N, N, pair_size)``.
        """
        token_mask = input.residue_mask.bool()
        pair_mask = token_mask[:, :, None] & token_mask[:, None, :]
        single, pair = self.input_embeddings(input)
        for block in self.trunk_blocks:
            single, pair = self._run_block(block, single, pair, token_mask)
        for block in self.pairformer_blocks:
            single, pair = self._run_block(block, single, pair, pair_mask)
            single = single * token_mask[..., None]
            pair = pair * pair_mask[..., None]
        return single, pair

    def _run_block(self, block: nn.Module, *args: Tensor) -> tuple[Tensor, Tensor]:
        r"""Run one residual block with optional activation checkpointing during training."""
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            out = self._gradient_checkpointing_func(block.__call__, *args)
            return cast(tuple[Tensor, Tensor], out)
        return cast(tuple[Tensor, Tensor], block(*args))

    def forward(
        self,
        input: BindCraftInput,
        *,
        num_recycles: int | None = None,
    ) -> BindCraftOutput:
        r"""
        Predict sequence, refined backbone coordinates, and BindCraft confidence and geometry outputs.

        Args:
            input: Prepared BindCraft input tensors.
            num_recycles: Extra recycling passes through the trunk and pairformer stack.
                ``None`` uses ``config.num_recycles``.

        Returns:
            A [`BindCraftOutput`][ofoldx.models.bindcraft.model.BindCraftOutput] carrying per-token
            and pairwise predictions.
        """
        dtype = self.input_embeddings.residue_projection.weight.dtype
        token_mask = input.residue_mask.bool()
        single, pair = self.input_embeddings(input)
        recycles = self.config.num_recycles if num_recycles is None else int(num_recycles)
        if recycles < 0:
            fail("value_invalid", RequestRef("num_recycles", str(recycles)), minimum=0)
        pair_mask = token_mask[:, :, None] & token_mask[:, None, :]
        for cycle in range(recycles + 1):
            for block in self.trunk_blocks:
                single, pair = self._run_block(block, single, pair, token_mask)
            for block in self.pairformer_blocks:
                single, pair = self._run_block(block, single, pair, pair_mask)
                single = single * token_mask[..., None]
                pair = pair * pair_mask[..., None]
            if cycle < recycles:
                single = single + torch.tanh(self.recycle_single(single))
                pair = pair + torch.tanh(self.recycle_pair(pair))
                single = single * token_mask[..., None]
                pair = pair * pair_mask[..., None]

        sequence_logits = self.sequence_head(single)
        # Preserve BindCraft's standard amino-acid design support on the canonical token axis.
        sequence_logits = sequence_logits.masked_fill(~self.trained_classes, -torch.inf)
        sequence_logits = torch.where(token_mask[..., None], sequence_logits, torch.zeros_like(sequence_logits))
        sequence_probabilities = torch.softmax(sequence_logits, dim=-1) * token_mask[..., None]

        design_mask = input.design_features[..., 0].clamp(0.0, 1.0) * token_mask.to(dtype)
        design_bool = design_mask > 0.5
        target_bool = token_mask & ~design_bool
        backbone_mask = input.backbone_mask.bool() & token_mask[..., None]
        delta = (
            torch.tanh(self.coordinate_head(single)).reshape(*single.shape[:-1], self.config.num_backbone_atoms, 3)
            * self.config.coordinate_scale
        )
        backbone_coordinates = input.backbone_coordinates + (
            delta * design_mask[..., None, None] * backbone_mask[..., None]
        )
        backbone_coordinates = backbone_coordinates * backbone_mask[..., None]

        plddt = torch.sigmoid(self.plddt_head(single).squeeze(-1)) * token_mask.to(dtype)

        pooled_single = _masked_token_mean(single, token_mask)
        ptm = torch.sigmoid(self.ptm_head(pooled_single).squeeze(-1))
        design_single = _masked_token_mean(single, design_bool)
        target_single = _masked_token_mean(single, target_bool)
        interface_mask = (design_bool[:, :, None] & target_bool[:, None, :]) | (
            target_bool[:, :, None] & design_bool[:, None, :]
        )
        interface_pair = _masked_pair_mean(pair, interface_mask)
        interface_features = torch.cat((interface_pair, design_single, target_single), dim=-1)
        interface_ptm = torch.sigmoid(self.interface_ptm_head(interface_features).squeeze(-1))

        pae = torch.sigmoid(self.pae_head(pair).squeeze(-1)) * _PAE_SCALE
        pae = pae * pair_mask.to(dtype)
        distogram_logits = self.distogram_head(pair) * pair_mask[..., None].to(dtype)
        contact_logits = self.contact_head(pair).squeeze(-1)
        contact_logits = contact_logits.masked_fill(~pair_mask, -20.0)
        interface_logits = self.interface_head(single).squeeze(-1) * token_mask.to(dtype)
        helix_logits = self.helix_head(single).squeeze(-1) * token_mask.to(dtype)

        ca = backbone_coordinates[..., 1, :]
        ca_valid = token_mask & input.backbone_mask[:, :, 1]
        binder_ca_mask = design_bool & ca_valid
        radius_of_gyration = _radius_of_gyration(ca, binder_ca_mask)
        termini_distance = _termini_distance(ca, binder_ca_mask)

        return BindCraftOutput(
            single=single,
            pair=pair,
            sequence_logits=sequence_logits,
            sequence_probabilities=sequence_probabilities,
            backbone_coordinates=backbone_coordinates,
            distogram_logits=distogram_logits,
            plddt=plddt,
            ptm=ptm,
            interface_ptm=interface_ptm,
            pae=pae,
            contact_logits=contact_logits,
            interface_logits=interface_logits,
            helix_logits=helix_logits,
            radius_of_gyration=radius_of_gyration,
            termini_distance=termini_distance,
            batch_size=[single.shape[0]],
        )

    def objective(
        self,
        input: BindCraftInput,
        output: BindCraftOutput,
        *,
        helicity_weight: float | None = None,
        weights: Mapping[str, float] | None = None,
        advanced: BindCraftAdvancedConfig | None = None,
    ) -> BindCraftObjective:
        r"""
        Compute the differentiable BindCraft hallucination objective.

        The objective rewards high binder pLDDT, low internal and interface predicted aligned
        error, intramolecular and intermolecular contact formation at the configured cutoffs and
        multiplicities, interface pTM, compact radius of gyration, and optional short termini
        spacing, while the helicity weight controls offset-3 distogram contacts.

        Args:
            input: Input passed to the model.
            output: Model predictions for ``input``.
            helicity_weight: Optional override for ``config.advanced.weights_helicity``.
            weights: Optional mapping overriding configured advanced loss weights by name.
            advanced: Optional advanced configuration overriding ``config.advanced`` for this call.

        Returns:
            A [`BindCraftObjective`][ofoldx.models.bindcraft.model.BindCraftObjective] with each raw
            per-batch term and the weighted scalar ``loss``.
        """
        if advanced is None:
            advanced = self.config.advanced
        token_mask = input.residue_mask.bool()
        design_bool = token_mask & (input.design_features[..., 0] > 0.5)
        target_bool = token_mask & ~design_bool
        valid_ca = token_mask & input.backbone_mask.bool()[:, :, 1]
        binder = design_bool & valid_ca
        target = target_bool & valid_ca
        has_binder = (binder.sum(dim=-1) > 0).to(output.plddt.dtype)

        plddt_mean = _masked_token_mean(output.plddt, binder)
        plddt_loss = (1.0 - plddt_mean) * has_binder
        pae = output.pae / _PAE_SCALE
        intra_binder = binder[:, :, None] & binder[:, None, :]
        intra_target = target[:, :, None] & target[:, None, :]
        pae_intra = _masked_pair_mean(pae, intra_binder | intra_target)
        inter_mask = (binder[:, :, None] & target[:, None, :]) | (target[:, :, None] & binder[:, None, :])
        pae_inter = _masked_pair_mean(pae, inter_mask)

        ca = output.backbone_coordinates[..., 1, :]
        distances = torch.linalg.vector_norm(ca[:, :, None, :] - ca[:, None, :, :], dim=-1)
        sequence_separation = (input.residue_index[:, :, None] - input.residue_index[:, None, :]).abs()
        intra_pair_mask = binder[:, :, None] & binder[:, None, :] & (sequence_separation >= _SEQUENCE_SEPARATION)
        intra_probability = torch.sigmoid((advanced.intra_contact_distance - distances) / _CONTACT_TEMPERATURE)
        intra_count = (intra_probability * intra_pair_mask.to(intra_probability.dtype)).sum(dim=-1)
        intra_target_count = float(max(1, advanced.intra_contact_number))
        intra_deficiency = torch.relu(intra_target_count - intra_count) * binder.to(intra_probability.dtype)
        binder_count = binder.sum(dim=-1).clamp(min=1).to(intra_probability.dtype)
        contact_intra = (intra_deficiency.sum(dim=-1) / binder_count) / intra_target_count

        inter_pair_mask = binder[:, :, None] & target[:, None, :]
        inter_probability = torch.sigmoid((advanced.inter_contact_distance - distances) / _CONTACT_TEMPERATURE)
        inter_count = (inter_probability * inter_pair_mask.to(inter_probability.dtype)).sum(dim=-1)
        inter_target_count = float(max(1, advanced.inter_contact_number))
        inter_deficiency = torch.relu(inter_target_count - inter_count) * binder.to(inter_probability.dtype)
        contact_inter = (inter_deficiency.sum(dim=-1) / binder_count) / inter_target_count

        distogram_probabilities = torch.softmax(output.distogram_logits, dim=-1)
        bin_centres = torch.linspace(
            self.config.min_distance,
            self.config.max_distance,
            self.config.num_distogram_bins,
            dtype=distogram_probabilities.dtype,
            device=distogram_probabilities.device,
        )
        below_helix = (bin_centres <= _HELIX_CUTOFF).to(distogram_probabilities.dtype)
        helix_contact = (distogram_probabilities * below_helix).sum(dim=-1)
        offset_mask = (
            ((input.residue_index[:, :, None] - input.residue_index[:, None, :]) == 3)
            & binder[:, :, None]
            & binder[:, None, :]
        )
        helicity = _masked_pair_mean(helix_contact, offset_mask)

        interface_ptm = output.interface_ptm
        rg_threshold = 2.38 * binder.sum(dim=-1).clamp(min=1).to(output.plddt.dtype) ** 0.365
        rg = F.elu(output.radius_of_gyration - rg_threshold) * has_binder
        termini = torch.relu(F.elu(output.termini_distance - _TERMINI_THRESHOLD)) * has_binder

        configured = {
            "plddt": float(advanced.weights_plddt),
            "pae_intra": float(advanced.weights_pae_intra),
            "pae_inter": float(advanced.weights_pae_inter),
            "contact_intra": float(advanced.weights_con_intra),
            "contact_inter": float(advanced.weights_con_inter),
            "helicity": float(advanced.weights_helicity),
            "interface_ptm": float(advanced.weights_iptm if advanced.use_i_ptm_loss else 0.0),
            "radius_of_gyration": float(advanced.weights_rg if advanced.use_rg_loss else 0.0),
            "termini": float(advanced.weights_termini_loss if advanced.use_termini_distance_loss else 0.0),
        }
        if weights is not None:
            configured.update({name: float(value) for name, value in weights.items()})
        if helicity_weight is not None:
            configured["helicity"] = float(helicity_weight)
        total = (
            configured["plddt"] * plddt_loss
            + configured["pae_intra"] * pae_intra
            + configured["pae_inter"] * pae_inter
            + configured["contact_intra"] * contact_intra
            + configured["contact_inter"] * contact_inter
            + configured["helicity"] * helicity
            + configured["interface_ptm"] * (1.0 - interface_ptm)
            + configured["radius_of_gyration"] * rg
            + configured["termini"] * termini
        )
        return BindCraftObjective(
            loss=total.mean(),
            plddt_loss=plddt_loss,
            pae_intra=pae_intra,
            pae_inter=pae_inter,
            contact_intra=contact_intra,
            contact_inter=contact_inter,
            helicity=helicity,
            interface_ptm=interface_ptm,
            radius_of_gyration=output.radius_of_gyration,
            rg=rg,
            termini=termini,
        )


class BindCraftResidualHead(nn.Module):
    r"""A two-layer residual MLP head over token representations."""

    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        self.norm = LayerNorm(input_size)
        self.linear_in = nn.Linear(input_size, input_size)
        self.linear_out = nn.Linear(input_size, output_size)

    def forward(self, values: Tensor) -> Tensor:
        return self.linear_out(F.gelu(self.linear_in(self.norm(values))))


class BindCraftInputEmbeddings(nn.Module):
    r"""Embed residue classes, sequence distributions, conditions, and pairwise geometry."""

    def __init__(self, config: BindCraftConfig) -> None:
        super().__init__()
        self.config = config
        self.residue_projection = nn.Linear(len(TOKENS), config.single_size)
        self.sequence_projection = nn.Linear(len(TOKENS), config.single_size)
        self.design_projection = nn.Linear(1, config.single_size)
        self.hotspot_projection = nn.Linear(1, config.single_size)
        self.single_norm = LayerNorm(config.single_size)
        self.relative_position_embedding = nn.Embedding(2 * config.max_relative_residue + 1, config.pair_size)
        self.same_chain_embedding = nn.Embedding(2, config.pair_size)
        self.distance_embedding = nn.Embedding(config.num_distogram_bins + 1, config.pair_size)
        self.single_pair_projection = nn.Linear(config.single_size, config.pair_size)
        self.pair_norm = LayerNorm(config.pair_size)
        self.pair_transition = FeedForward(
            config.pair_size,
            config.pair_size * 2,
            config.pair_size,
            dropout=config.dropout,
            activation="gelu",
        )

    def forward(self, input: BindCraftInput) -> tuple[Tensor, Tensor]:
        token_mask = input.residue_mask.bool()
        single = (
            self.residue_projection(input.residue_type_features)
            + self.sequence_projection(input.sequence_features)
            + self.design_projection(input.design_features)
            + self.hotspot_projection(input.hotspot_features)
            + _sinusoidal_positions(
                input.residue_index,
                self.config.single_size,
                token_mask,
                dtype=self.residue_projection.weight.dtype,
            )
        )
        single = self.single_norm(single) * token_mask[..., None]

        max_relative = self.config.max_relative_residue
        relative = (input.residue_index[:, :, None] - input.residue_index[:, None, :]).clamp(
            -max_relative, max_relative
        )
        relative_ids = relative + max_relative
        same_chain = (input.chain_index[:, :, None] == input.chain_index[:, None, :]).long()
        ca = input.backbone_coordinates[:, :, 1, :]
        ca_valid = token_mask & input.backbone_mask.bool()[:, :, 1]
        pair_mask = token_mask[:, :, None] & token_mask[:, None, :]
        ca_pair_valid = ca_valid[:, :, None] & ca_valid[:, None, :] & pair_mask
        differences = ca[:, :, None, :] - ca[:, None, :, :]
        distances = torch.sqrt(torch.sum(differences * differences, dim=-1) + 1e-8)
        bin_width = (self.config.max_distance - self.config.min_distance) / self.config.num_distogram_bins
        distance_ids = torch.floor((distances - self.config.min_distance) / bin_width).long()
        distance_ids = distance_ids.clamp(0, self.config.num_distogram_bins - 1)
        distance_ids = torch.where(
            ca_pair_valid, distance_ids, torch.full_like(distance_ids, self.config.num_distogram_bins)
        )
        pair = (
            self.relative_position_embedding(relative_ids)
            + self.same_chain_embedding(same_chain)
            + self.distance_embedding(distance_ids)
        )
        pair = pair + self.single_pair_projection(single)[:, :, None, :]
        pair = pair + self.single_pair_projection(single)[:, None, :, :]
        pair = self.pair_norm(pair + self.pair_transition(pair)) * pair_mask[..., None]
        return single, pair


class BindCraftTrunkBlock(nn.Module):
    r"""A pair-biased token attention block with token and pair transitions."""

    def __init__(
        self,
        *,
        single_size: int,
        pair_size: int,
        num_attention_heads: int,
        dropout: float,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.token_attention = PairBiasedSelfAttention(
            hidden_size=single_size,
            pair_size=pair_size,
            num_attention_heads=num_attention_heads,
            backend=backend,
        )
        self.token_transition = FeedForwardTransition(
            single_size,
            expansion=2,
            dropout=dropout,
            activation="gelu",
            backend=backend,
        )
        self.single_i_projection = nn.Linear(single_size, pair_size)
        self.single_j_projection = nn.Linear(single_size, pair_size)
        self.pair_transition = FeedForwardTransition(
            pair_size,
            expansion=2,
            dropout=dropout,
            activation="gelu",
            backend=backend,
        )

    def forward(self, single: Tensor, pair: Tensor, token_mask: Tensor) -> tuple[Tensor, Tensor]:
        pair_mask = token_mask[:, :, None] & token_mask[:, None, :]
        single = (single + self.token_attention(single, pair, pair_mask=pair_mask)) * token_mask[..., None]
        single = (single + self.token_transition(single)) * token_mask[..., None]
        pair = pair + self.single_i_projection(single)[:, :, None, :]
        pair = pair + self.single_j_projection(single)[:, None, :, :]
        pair = pair + self.pair_transition(pair)
        pair = pair * pair_mask[..., None]
        return single, pair


def _sinusoidal_positions(residue_index: Tensor, size: int, mask: Tensor, *, dtype: torch.dtype) -> Tensor:
    positions = residue_index.to(dtype)
    half = size // 2
    frequencies = torch.exp(
        torch.arange(half, device=positions.device, dtype=dtype) * (-math.log(10000.0) / max(1, half - 1))
    )
    angles = positions[..., None] * frequencies
    encoded = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
    if size % 2:
        encoded = F.pad(encoded, (0, 1))
    return encoded * mask[..., None].to(dtype)


def _masked_token_mean(values: Tensor, mask: Tensor) -> Tensor:
    mask = mask.bool()
    dtype = values.dtype
    if values.ndim == mask.ndim:
        count = mask.sum(dim=-1).clamp(min=1).to(dtype)
        return (values * mask.to(dtype)).sum(dim=-1) / count
    count = mask.sum(dim=-1, keepdim=True).clamp(min=1).to(dtype)
    return (values * mask[..., None].to(dtype)).sum(dim=-2) / count


def _masked_pair_mean(values: Tensor, mask: Tensor) -> Tensor:
    mask = mask.bool()
    dtype = values.dtype
    weight = mask.to(dtype)
    count = mask.sum(dim=(-2, -1)).clamp(min=1).to(dtype)
    if values.ndim == mask.ndim:
        return (values * weight).sum(dim=(-2, -1)) / count
    return (values * weight[..., None]).sum(dim=(-3, -2)) / count[..., None]


def _radius_of_gyration(coordinates: Tensor, mask: Tensor) -> Tensor:
    dtype = coordinates.dtype
    mask = mask.bool()
    count = mask.sum(dim=-1).clamp(min=1).to(dtype)
    centre = (coordinates * mask[..., None].to(dtype)).sum(dim=-2) / count[..., None]
    squared = torch.sum((coordinates - centre[..., None, :]) ** 2, dim=-1)
    mean_squared = (squared * mask.to(dtype)).sum(dim=-1) / count
    return torch.sqrt(mean_squared + 1e-8) * (mask.sum(dim=-1) > 0).to(dtype)


def _termini_distance(coordinates: Tensor, mask: Tensor) -> Tensor:
    dtype = coordinates.dtype
    mask = mask.bool()
    has = mask.any(dim=-1)
    first = mask.to(torch.int64).argmax(dim=-1)
    last = mask.shape[-1] - 1 - mask.flip(-1).to(torch.int64).argmax(dim=-1)
    batch = torch.arange(coordinates.shape[0], device=coordinates.device)
    first_position = coordinates[batch, first]
    last_position = coordinates[batch, last]
    distance = torch.linalg.vector_norm(last_position - first_position, dim=-1)
    return distance * has.to(dtype)


@tensorclass
class BindCraftInput:
    r"""
    Input tensors for BindCraft.

    ``B`` is batch size, ``N`` token count, and ``A`` backbone atom count (four: N, CA, C, O).

    Attributes:
        residue_index: Chain-local residue indices with shape ``(B, N)``.
        chain_index: Molecular-instance indices with shape ``(B, N)``.
        token_index: Token indices with shape ``(B, N)``.
        residue_type_features: One-hot canonical-class features with shape
            ``(B, N, len(TOKENS))``.
        sequence_features: Current canonical-class sequence one-hot or soft features with shape
            ``(B, N, len(TOKENS))``.
        design_features: Generated-binder indicator with shape ``(B, N, 1)``.
        hotspot_features: Target hotspot label with shape ``(B, N, 1)``.
        backbone_coordinates: Backbone N, CA, C, O coordinates with shape ``(B, N, 4, 3)`` in
            angstroms.
        backbone_mask: Valid backbone atom mask with shape ``(B, N, 4)``.
        residue_mask: Valid-token mask with shape ``(B, N)``.
    """

    residue_index: Tensor
    chain_index: Tensor
    token_index: Tensor
    residue_type_features: Tensor
    sequence_features: Tensor
    design_features: Tensor
    hotspot_features: Tensor
    backbone_coordinates: Tensor
    backbone_mask: Tensor
    residue_mask: Tensor


class BindCraftOutput(TensorCollection):
    r"""
    Predictions from one BindCraft forward call.

    Attributes:
        single: Final token representation with shape ``(B, N, single_size)``.
        pair: Final pair representation with shape ``(B, N, N, pair_size)``.
        sequence_logits: Canonical token logits with shape ``(B, N, len(TOKENS))``; for valid
            tokens, classes outside the standard amino acids have logit ``-inf``.
        sequence_probabilities: Softmax canonical token probabilities with shape
            ``(B, N, len(TOKENS))``.
        backbone_coordinates: Refined backbone coordinates with shape ``(B, N, 4, 3)`` in
            angstroms.
        distogram_logits: Distance-bin logits with shape ``(B, N, N, num_distogram_bins)``.
        plddt: Per-token pLDDT in ``[0, 1]`` with shape ``(B, N)``.
        ptm: Predicted pTM in ``[0, 1]`` with shape ``(B,)``.
        interface_ptm: Predicted interface pTM in ``[0, 1]`` with shape ``(B,)``.
        pae: Predicted aligned error with shape ``(B, N, N)`` in angstroms.
        contact_logits: Pair contact logits with shape ``(B, N, N)``.
        interface_logits: Per-token interface logits with shape ``(B, N)``.
        helix_logits: Per-token helix logits with shape ``(B, N)``.
        radius_of_gyration: Binder CA radius of gyration with shape ``(B,)`` in angstroms.
        termini_distance: Binder N-to-C CA distance with shape ``(B,)`` in angstroms.
    """

    single: Tensor
    pair: Tensor
    sequence_logits: Tensor
    sequence_probabilities: Tensor
    backbone_coordinates: Tensor
    distogram_logits: Tensor
    plddt: Tensor
    ptm: Tensor
    interface_ptm: Tensor
    pae: Tensor
    contact_logits: Tensor
    interface_logits: Tensor
    helix_logits: Tensor
    radius_of_gyration: Tensor
    termini_distance: Tensor


class BindCraftObjective(NamedTuple):
    r"""
    Differentiable BindCraft objective terms.

    Attributes:
        loss: Weighted scalar objective averaged over the batch.
        plddt_loss: Per-batch ``1 - mean_binder_pLDDT`` term.
        pae_intra: Mean normalized intra-target and intra-binder PAE.
        pae_inter: Mean normalized target-binder PAE.
        contact_intra: Normalized intramolecular contact deficiency.
        contact_inter: Normalized intermolecular contact deficiency.
        helicity: Mean offset-3 distogram probability of a contact below 6 angstroms.
        interface_ptm: Predicted interface pTM in ``[0, 1]``.
        radius_of_gyration: Predicted binder CA radius of gyration in angstroms.
        rg: ELU excess-radius-of-gyration loss.
        termini: ELU-relu termini distance loss.
    """

    loss: Tensor
    plddt_loss: Tensor
    pae_intra: Tensor
    pae_inter: Tensor
    contact_intra: Tensor
    contact_inter: Tensor
    helicity: Tensor
    interface_ptm: Tensor
    radius_of_gyration: Tensor
    rg: Tensor
    termini: Tensor
