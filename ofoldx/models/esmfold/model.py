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

r"""PyTorch ESMFold v1 model."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import field
from typing import Any, NamedTuple, cast

import torch
import torch.nn.functional as F
from tensordict import tensorclass
from torch import Tensor, nn

from ...data import residue_constants
from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...functions.attention import projected_attention
from ...functions.geometry import (
    apply_inverse_rigid_transform,
    apply_rigid_transform,
    frames_to_atom14_positions,
    torsion_angles_to_frames,
    unit_quaternion_to_rotation,
    virtual_beta_carbon,
)
from ...metrics.confidence import (
    categorical_mean,
    plddt_from_logits,
    predicted_tm_score,
    tm_weight_from_pae,
)
from ...metrics.confidence.categorical import confidence_accumulation_dtype
from ...modules.attention import (
    GatedMultiheadAttentionProjection,
    MultiheadAttention,
    TriangleAttention,
)
from ...modules.dropout import StructuredDropout
from ...modules.normalization import LayerNorm
from ...modules.pair import TriangleMultiplication
from ..base import Model
from ..tensors import TensorCollection
from .config import EsmFoldConfig, EsmFoldEsm2Config, EsmFoldFoldingTrunkConfig, EsmFoldStructureModuleConfig


class EsmFoldModel(Model):
    r"""
    Predict protein structures from single sequences with ESMFold v1.

    Training ``forward`` accepts [`EsmFoldInput`][] and returns [`EsmFoldOutput`][].
    Sampling returns [`EsmFoldOutput`][] in evaluation mode.
    [`EsmFoldPipeline`][ofoldx.models.esmfold.EsmFoldPipeline] prepares inputs and
    decodes predictions into public results.

    Args:
        config: Model architecture and inference configuration.

    Notes:
        The model consumes the 72 canonical token classes of
        ``ofoldx.data.tokenization.TOKENS``. Multiple protein chains are encoded with a chain linker
        and residue-index offsets by the processor. Output pLDDT values use the upstream
        ``0--100`` scale; predictions are deterministic and do not use stochastic sampling controls.
        The language-model stem is frozen and its representations are detached; earlier recycling
        passes run without gradients and the final pass carries the training graph. With
        ``bypass_lm=True`` the language-model stem is absent from the module tree, parameters,
        and state dictionary.

        Dense inputs are batched tensors with a leading batch axis; masks and padding follow the
        caller's tensor layout. Ragged batches use ``danling.tensors.NestedTensor`` token fields with
        ragged token axis ``(0,)``. Nested inputs execute through the same graph and return nested
        prediction fields on their ragged token and pair axes, while ``ptm`` stays a dense ``(B,)``
        tensor.

    Examples:
        >>> import torch
        >>> from ofoldx.models.esmfold import EsmFoldConfig, EsmFoldModel
        >>> with torch.device("meta"):
        ...     model = EsmFoldModel(EsmFoldConfig())
        >>> model.training
        True
    """

    config_class = EsmFoldConfig
    config: EsmFoldConfig
    atom14_to_atom37_by_token: Tensor
    atom14_exists_by_token: Tensor
    atom37_exists_by_token: Tensor

    def __init__(self, config: EsmFoldConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        config.validate()
        super().__init__(config)
        if not config.bypass_lm:
            self.esm = EsmFoldLanguageModel(config.esm)
            self.esm.requires_grad_(False)
        self.layer_weights = nn.Parameter(torch.zeros(config.esm.num_layers + 1))
        sequence_size = config.trunk.single_size
        pair_size = config.trunk.pair_size
        self.stem_projection = EsmFoldStemProjection(config.esm.hidden_size, sequence_size)
        if config.use_esm_attn_map and not config.bypass_lm:
            self.esm_z_projection = EsmFoldStemProjection(
                config.esm.num_layers * config.esm.num_attention_heads,
                pair_size,
            )
        if config.embed_aa:
            self.amino_acid_embedding = nn.Embedding(
                len(TOKENS),
                sequence_size,
                padding_idx=TOKEN_INDEX["<pad>"],
            )
        self.trunk = EsmFoldTrunk(config.trunk)
        self.single_to_structure_projection = nn.Linear(
            sequence_size,
            config.trunk.structure_module.single_size,
        )
        self.pair_to_structure_projection = nn.Linear(
            pair_size,
            config.trunk.structure_module.pair_size,
        )
        self.structure_module = EsmFoldStructureModule(config.trunk.structure_module)
        self.distogram_head = nn.Linear(pair_size, config.num_distogram_bins)
        self.lm_head = nn.Linear(sequence_size, len(TOKENS))
        self.plddt_head = EsmFoldPlddtHead(
            config.trunk.structure_module.single_size,
            config.plddt_head_hidden_size,
            residue_constants.NUM_ATOM_TYPES,
            config.num_plddt_bins,
        )
        self.ptm_head = nn.Linear(pair_size, config.num_distogram_bins)
        atom14_to_atom37, atom14_exists, atom37_exists = _canonical_atom_tables()
        self.register_buffer("atom14_to_atom37_by_token", atom14_to_atom37, persistent=False)
        self.register_buffer("atom14_exists_by_token", atom14_exists, persistent=False)
        self.register_buffer("atom37_exists_by_token", atom37_exists, persistent=False)
        self.post_init()

    def initialize_parameters(self) -> None:
        r"""Initialize language-model, folding, and output-head parameters."""
        if any(parameter.is_meta for parameter in self.parameters()):
            return
        if not self.config.bypass_lm:
            _initialize_language_model(self.esm)
        with torch.no_grad():
            self.layer_weights.zero_()
        _initialize_default_linear(self.stem_projection.input_projection)
        _initialize_default_linear(self.stem_projection.output_projection)
        if self.config.use_esm_attn_map and not self.config.bypass_lm:
            _initialize_default_linear(self.esm_z_projection.input_projection)
            _initialize_default_linear(self.esm_z_projection.output_projection)
        if self.config.embed_aa:
            _initialize_default_embedding(self.amino_acid_embedding)
        _initialize_trunk(
            self.trunk,
            structure_module=self.structure_module,
            single_to_structure_projection=self.single_to_structure_projection,
            pair_to_structure_projection=self.pair_to_structure_projection,
        )
        _initialize_default_linear(self.distogram_head)
        _initialize_default_linear(self.lm_head)
        _initialize_default_linear(self.plddt_head.input_projection)
        _initialize_default_linear(self.plddt_head.intermediate_projection)
        _initialize_default_linear(self.plddt_head.output_projection)
        _initialize_default_linear(self.ptm_head)

    def forward(
        self,
        input: EsmFoldInput,
        target: Any = None,
        *,
        masking_pattern: Tensor | None = None,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> EsmFoldOutput:
        r"""
        Predict atom14 coordinates, confidence maps, and auxiliary logits.

        Args:
            input: Prepared ESMFold features with a leading batch axis. Fields are dense tensors
                or ``NestedTensor`` fields with ragged token axis ``(0,)``.
            target: Optional coordinate truth accepted for the shared training signature.
            masking_pattern: Optional binary mask with the same token layout as ``input``;
                positions equal to one feed the ESM language-model token ``<mask>`` while the
                trunk, amino-acid embedding, and output token identities retain the original
                residues. ``None`` uses ``input.masking_pattern`` when present.
            num_recycles: Number of recycling iterations. ``None`` uses the configured
                default; an explicit value runs the initial pass plus that many recycles.
            generator: Unused deterministic generator argument retained for the shared pipeline
                sampling interface.

        Returns:
            Raw coordinates, trajectory tensors, confidence logits and values, distogram logits,
            and language-model logits. Nested inputs return nested ragged prediction fields and
            dense ``ptm`` values.

        Raises:
            InvalidRequestError: If ``num_recycles`` is negative or ``masking_pattern`` does not
                match the token layout.
        """
        del target, generator
        if not isinstance(input, EsmFoldInput):
            fail("value_invalid", RequestRef("input", type(input).__name__), expected="EsmFoldInput")
        if num_recycles is not None:
            num_recycles = operator.index(num_recycles)
            if num_recycles < 0:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
        if masking_pattern is None:
            masking_pattern = getattr(input, "masking_pattern", None)
        linker_mask = getattr(input, "linker_mask", None)
        config = self.config
        tokens = input.token_index.to(torch.long)
        device = tokens.device
        token_mask = input.token_mask.to(torch.bool)
        residue_index = input.residue_index
        pad_index = TOKEN_INDEX["<pad>"]
        masked_tokens = tokens.masked_fill(~token_mask, pad_index)
        language_tokens = masked_tokens
        if masking_pattern is not None:
            pattern = masking_pattern.to(device=device).bool()
            if pattern.shape != tokens.shape:
                fail(
                    "value_invalid",
                    RequestRef("masking_pattern", str(tuple(pattern.shape))),
                    expected=tuple(tokens.shape),
                )
            language_tokens = torch.where(
                pattern,
                torch.full_like(language_tokens, TOKEN_INDEX["<mask>"]),
                language_tokens,
            )
        language_states, attention_maps = self._language_model_representations(
            language_tokens,
            return_attentions=config.use_esm_attn_map and not config.bypass_lm,
        )
        language_states = language_states.to(self.layer_weights.dtype)
        if config.esm_ablate_sequence:
            language_states = language_states * 0
        language_states = language_states.detach()
        language_states = (self.layer_weights.softmax(0).unsqueeze(0) @ language_states).squeeze(2)
        single = self.stem_projection(language_states)
        token_zero = torch.zeros_like(single[..., :1])
        pair = token_zero.unsqueeze(2) * token_zero.unsqueeze(1)
        pair = pair * torch.zeros(config.trunk.pair_size, device=device, dtype=single.dtype)
        if config.use_esm_attn_map and attention_maps is not None:
            attention_maps = attention_maps.to(self.layer_weights.dtype).detach()
            if config.esm_ablate_pairwise:
                attention_maps = attention_maps * 0
            pair = self.esm_z_projection(attention_maps)
        if config.embed_aa:
            single = single + self.amino_acid_embedding(masked_tokens)

        sequence, pair, structure = self._run_recycles(
            single,
            pair,
            masked_tokens,
            residue_index,
            token_mask,
            num_recycles=num_recycles,
        )
        distogram_logits = self.distogram_head(pair)
        distogram_logits = (distogram_logits + distogram_logits.transpose(1, 2)) / 2
        lm_logits = self.lm_head(sequence)
        model_dtype = self.layer_weights.dtype
        atom14_exists = _embed_table(
            self.atom14_exists_by_token,
            masked_tokens,
            dtype=model_dtype,
            device=device,
        ) * token_mask.unsqueeze(-1).to(dtype=model_dtype)
        atom37_exists = _embed_table(
            self.atom37_exists_by_token,
            masked_tokens,
            dtype=model_dtype,
            device=device,
        ) * token_mask.unsqueeze(-1).to(dtype=model_dtype)
        if linker_mask is not None:
            linker_mask = linker_mask.to(device=device, dtype=model_dtype)
            if linker_mask.shape != token_mask.shape:
                fail(
                    "value_invalid",
                    RequestRef("linker_mask", str(tuple(linker_mask.shape))),
                    expected=tuple(token_mask.shape),
                )
            atom37_exists = atom37_exists * linker_mask.unsqueeze(-1)
        atom14_to_atom37 = _embed_table(
            self.atom14_to_atom37_by_token,
            masked_tokens,
            dtype=torch.long,
            device=device,
        )
        states = structure.single_representation
        lddt_head = self.plddt_head(states).unflatten(
            -1,
            (residue_constants.NUM_ATOM_TYPES, config.num_plddt_bins),
        )
        plddt_logits = lddt_head.select(1, -1)
        ptm_logits = self.ptm_head(pair)
        pae = _predicted_aligned_error(
            ptm_logits,
            max_bin=config.max_bin,
            no_bins=config.num_distogram_bins,
        )
        ptm = _compute_tm(
            ptm_logits,
            token_mask,
            max_bin=config.max_bin,
            no_bins=config.num_distogram_bins,
        )
        batch_size = tokens.shape[0]
        positions = structure.atom14_positions
        coordinates = positions.select(1, -1)
        return EsmFoldOutput(
            coordinates=coordinates,
            atom14_positions=positions,
            frames=structure.frames,
            sidechain_frames=structure.sidechain_frames,
            sidechain_angles=structure.sidechain_angles,
            sidechain_unnormalized_angles=structure.sidechain_unnormalized_angles,
            single=sequence,
            pair=pair,
            single_representation=states,
            distogram_logits=distogram_logits,
            lm_logits=lm_logits,
            plddt_logits=plddt_logits,
            pae=pae,
            pae_logits=ptm_logits,
            ptm=ptm,
            final_atom14_mask=atom14_exists,
            final_atom_mask=atom37_exists,
            atom14_to_atom37=atom14_to_atom37,
            batch_size=[batch_size],
        )

    @torch.inference_mode()
    def sample(
        self,
        input: EsmFoldInput,
        *,
        masking_pattern: Tensor | None = None,
        num_recycles: int | None = None,
        generator: torch.Generator | None = None,
    ) -> EsmFoldOutput:
        r"""
        Predict a structure in evaluation mode.

        Args:
            input: Prepared ESMFold features.
            masking_pattern: Optional binary mask selecting positions supplied to the
                language-model stem as ``<mask>``.
            num_recycles: Number of recycling iterations. ``None`` uses the configured default.
            generator: Unused deterministic generator argument retained for the shared pipeline
                sampling interface.

        Returns:
            Predicted output tensor collection.
        """
        del generator
        was_training = self.training
        self.eval()
        try:
            return self.forward(input, masking_pattern=masking_pattern, num_recycles=num_recycles)
        finally:
            self.train(was_training)

    def _language_model_representations(
        self,
        language_tokens: Tensor,
        *,
        return_attentions: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        esm_config = self.config.esm
        if self.config.bypass_lm:
            shape = torch.zeros(
                1,
                1,
                esm_config.num_layers + 1,
                esm_config.hidden_size,
                device=language_tokens.device,
                dtype=self.layer_weights.dtype,
            )
            hidden = language_tokens.to(dtype=self.layer_weights.dtype).unsqueeze(-1).unsqueeze(-1) * shape
            return hidden, None
        pad_index = TOKEN_INDEX["<pad>"]
        bos = torch.full_like(language_tokens[:, :1], TOKEN_INDEX["<cls>"])
        eos = torch.full_like(language_tokens[:, :1], pad_index)
        language_tokens = torch.cat((bos, language_tokens, eos), dim=1)
        positions = torch.ones_like(language_tokens, dtype=torch.long).cumsum(dim=1) - 1
        lengths = (language_tokens != pad_index).sum(dim=1, keepdim=True)
        language_tokens = torch.where(
            positions == lengths,
            torch.full_like(language_tokens, TOKEN_INDEX["<eos>"]),
            language_tokens,
        )
        attention_mask = language_tokens != pad_index
        if return_attentions:
            hidden_states, attentions = self.esm(
                language_tokens,
                attention_mask=attention_mask,
                return_attentions=True,
            )
        else:
            hidden_states = self.esm(
                language_tokens,
                attention_mask=attention_mask,
            )
            attentions = None
        hidden = torch.stack(hidden_states, dim=2)[:, 1:-1]
        if attentions is None:
            return hidden, None
        valid = attention_mask.to(dtype=attentions.dtype)
        pair_valid = valid[:, None, None, :, None] * valid[:, None, None, None, :]
        attentions = attentions * pair_valid
        attention_maps = attentions.permute(0, 4, 3, 1, 2).flatten(3, 4)[:, 1:-1, 1:-1]
        return hidden, attention_maps

    def _run_recycles(
        self,
        sequence_features: Tensor,
        pair_features: Tensor,
        residue_types: Tensor,
        residue_index: Tensor,
        mask: Tensor,
        num_recycles: int | None = None,
    ) -> tuple[Tensor, Tensor, EsmFoldStructureModuleOutput]:
        r"""Run recycled folding passes followed by the structure module.

        All recycling passes before the final pass run without gradients; the final pass carries
        the training graph.
        """
        if num_recycles is None:
            num_passes = self.config.trunk.num_passes
        else:
            num_recycles = operator.index(num_recycles)
            if num_recycles < 0:
                fail("value_invalid", RequestRef("num_recycles", str(num_recycles)))
            num_passes = num_recycles + 1
        recycle_single = torch.zeros_like(sequence_features)
        recycle_pair = torch.zeros_like(pair_features)
        recycle_bins = torch.zeros_like(pair_features[..., 0], dtype=torch.int64)
        if num_passes == 1:
            sequence_state, pair_state, structure = self._run_trunk_pass(
                sequence_features,
                pair_features,
                residue_types,
                residue_index,
                mask,
                recycle_single,
                recycle_pair,
                recycle_bins,
            )
        else:
            with torch.no_grad():
                sequence_state, pair_state, structure = self._run_trunk_pass(
                    sequence_features,
                    pair_features,
                    residue_types,
                    residue_index,
                    mask,
                    recycle_single,
                    recycle_pair,
                    recycle_bins,
                )
                recycle_bins = self._recycle_distogram(structure.atom14_positions.select(1, -1)[..., :3, :])
            for pass_index in range(1, num_passes):
                context = nullcontext() if pass_index == num_passes - 1 else torch.no_grad()
                with context:
                    sequence_state, pair_state, structure = self._run_trunk_pass(
                        sequence_features,
                        pair_features,
                        residue_types,
                        residue_index,
                        mask,
                        sequence_state,
                        pair_state,
                        recycle_bins,
                    )
                    if pass_index < num_passes - 1:
                        recycle_bins = self._recycle_distogram(structure.atom14_positions.select(1, -1)[..., :3, :])
        return sequence_state, pair_state, structure

    def _run_trunk_pass(
        self,
        sequence_features: Tensor,
        pair_features: Tensor,
        residue_types: Tensor,
        residue_index: Tensor,
        mask: Tensor,
        recycle_single: Tensor,
        recycle_pair: Tensor,
        recycle_bins: Tensor,
    ) -> tuple[Tensor, Tensor, EsmFoldStructureModuleOutput]:
        device = sequence_features.device
        recycle_single = self.trunk.recycle_sequence_norm(recycle_single.detach()).to(device)
        recycle_pair = self.trunk.recycle_pair_norm(recycle_pair.detach()).to(device)
        recycle_pair = recycle_pair + self.trunk.recycle_distogram_embedding(recycle_bins.detach()).to(device)
        trunk_output = self.trunk(
            sequence_features + recycle_single,
            pair_features + recycle_pair,
            residue_index,
            mask,
        )
        sequence_state, pair_state = trunk_output.single, trunk_output.pair
        structure = self.structure_module(
            single=self.single_to_structure_projection(sequence_state),
            pair=self.pair_to_structure_projection(pair_state),
            residue_types=residue_types,
            mask=mask.to(dtype=sequence_state.dtype),
        )
        return sequence_state, pair_state, structure

    def _recycle_distogram(self, coordinates: Tensor) -> Tensor:
        config = self.config.trunk
        boundaries = (
            torch.linspace(
                config.recycle_min_distance,
                config.recycle_max_distance,
                self.trunk.num_recycle_bins - 1,
                device=coordinates.device,
                dtype=coordinates.dtype,
            )
            ** 2
        )
        nitrogen, alpha_carbon, carbon = (coordinate.squeeze(-2) for coordinate in coordinates.chunk(3, dim=-2))
        beta_carbon = virtual_beta_carbon(nitrogen, alpha_carbon, carbon)
        squared_distances = (
            (beta_carbon[..., None, :, :] - beta_carbon[..., :, None, :]).pow(2).sum(dim=-1, keepdim=True)
        )
        return torch.sum(squared_distances > boundaries, dim=-1)


class EsmFoldStemProjection(nn.Module):
    r"""Project pooled language-model representations to trunk single representations."""

    def __init__(self, input_size: int, output_size: int) -> None:
        super().__init__()
        self.norm = LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, output_size)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(output_size, output_size)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.norm(hidden)
        hidden = self.activation(self.input_projection(hidden))
        return self.output_projection(hidden)


class EsmFoldLanguageModel(nn.Module):
    r"""ESM-2 language-model stem returning every layer's hidden state."""

    def __init__(self, config: EsmFoldEsm2Config) -> None:
        super().__init__()
        self.config = config
        self.embeddings = EsmFoldLanguageModelEmbeddings(config)
        head_size = config.hidden_size // config.num_attention_heads
        self.rotary_embeddings = EsmFoldRotaryEmbedding(head_size, config.rope_theta)
        self.encoder = EsmFoldLanguageModelEncoder(config)

    def forward(
        self,
        token_index: Tensor,
        attention_mask: Tensor | None = None,
        return_attentions: bool = False,
    ) -> tuple[Tensor, ...] | tuple[tuple[Tensor, ...], Tensor]:
        if token_index.shape[1] > self.config.max_position_embeddings:
            fail(
                "value_invalid",
                RequestRef("sequence_length", str(token_index.shape[1])),
                maximum=self.config.max_position_embeddings,
            )
        if attention_mask is not None:
            attention_mask = attention_mask.to(torch.bool)
        hidden = self.embeddings(token_index, attention_mask=attention_mask)
        position_ids = torch.ones_like(token_index, dtype=torch.long).cumsum(dim=-1) - 1
        position_embeddings = self.rotary_embeddings(hidden, position_ids)
        attention_mask = None if attention_mask is None else attention_mask.unsqueeze(-2)
        if return_attentions:
            _, hidden_states, attentions = self.encoder(
                hidden,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                return_attentions=True,
            )
            return hidden_states, attentions
        _, hidden_states = self.encoder(
            hidden,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )
        return hidden_states


class EsmFoldLanguageModelEmbeddings(nn.Module):
    r"""Canonical-vocabulary language-model word embeddings with ESM token dropout."""

    def __init__(self, config: EsmFoldEsm2Config) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(
            len(TOKENS),
            config.hidden_size,
            padding_idx=TOKEN_INDEX["<pad>"],
        )
        self.token_dropout = config.token_dropout
        self.token_dropout_ratio = config.token_dropout_ratio
        self.mask_token_id = TOKEN_INDEX["<mask>"]

    def forward(self, token_index: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        embeddings = self.word_embeddings(token_index)
        if self.token_dropout:
            masked = token_index == self.mask_token_id
            embeddings = embeddings.masked_fill(masked.unsqueeze(-1), 0.0)
            if attention_mask is not None:
                source_lengths = attention_mask.sum(dim=-1)
            else:
                source_lengths = torch.ones_like(token_index, dtype=embeddings.dtype).sum(dim=-1)
            mask_ratio_observed = masked.sum(dim=-1).to(dtype=embeddings.dtype) / source_lengths
            embeddings = (embeddings * (1 - self.token_dropout_ratio) / (1 - mask_ratio_observed)[:, None, None]).to(
                embeddings.dtype
            )
        if attention_mask is not None:
            embeddings = embeddings * attention_mask.unsqueeze(-1)
        return embeddings.to(embeddings.dtype)


class EsmFoldLanguageModelEncoder(nn.Module):
    r"""Stack of language-model encoder layers with the final layer normalization."""

    def __init__(self, config: EsmFoldEsm2Config) -> None:
        super().__init__()
        self.layers = nn.ModuleList(EsmFoldLanguageModelLayer(config) for _ in range(config.num_layers))
        self.final_norm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.gradient_checkpointing = False

    _gradient_checkpointing_func: Callable[..., Any]

    def forward(
        self,
        hidden: Tensor,
        attention_mask: Tensor | None = None,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        return_attentions: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, ...]] | tuple[Tensor, tuple[Tensor, ...], Tensor]:
        hidden_states = [hidden]
        attentions: list[Tensor] = []
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and not return_attentions:
                hidden = self._gradient_checkpointing_func(
                    layer.__call__,
                    hidden,
                    attention_mask,
                    position_embeddings,
                )
            elif return_attentions:
                hidden, weights = layer(
                    hidden,
                    attention_mask=attention_mask,
                    position_embeddings=position_embeddings,
                    return_weights=True,
                )
                attentions.append(weights)
            else:
                hidden = layer(
                    hidden,
                    attention_mask=attention_mask,
                    position_embeddings=position_embeddings,
                )
            hidden_states.append(hidden)
        hidden = self.final_norm(hidden)
        hidden_states[-1] = hidden
        if return_attentions:
            return hidden, tuple(hidden_states), torch.stack(attentions, dim=1)
        return hidden, tuple(hidden_states)


class EsmFoldLanguageModelLayer(nn.Module):
    r"""One language-model Transformer encoder layer."""

    attention: EsmFoldLanguageModelAttention
    intermediate: EsmFoldLanguageModelIntermediate
    output: EsmFoldLanguageModelOutputProjection

    def __init__(self, config: EsmFoldEsm2Config) -> None:
        super().__init__()
        self.attention = EsmFoldLanguageModelAttention(config)
        self.norm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.intermediate = EsmFoldLanguageModelIntermediate(config)
        self.output = EsmFoldLanguageModelOutputProjection(config)

    def forward(
        self,
        hidden: Tensor,
        attention_mask: Tensor | None = None,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if return_weights:
            attention_output, weights = self.attention(
                hidden,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                return_weights=True,
            )
        else:
            attention_output = self.attention(
                hidden,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
            )
        intermediate_output = self.intermediate(self.norm(attention_output))
        output = self.output(intermediate_output, attention_output)
        return (output, weights) if return_weights else output


class EsmFoldLanguageModelAttention(nn.Module):
    r"""Pre-normalized language-model multi-head self-attention."""

    query_projection: nn.Linear
    key_projection: nn.Linear
    value_projection: nn.Linear
    output_projection: nn.Linear

    def __init__(self, config: EsmFoldEsm2Config, *, backend: str = "auto") -> None:
        super().__init__()
        self.backend = backend
        self.num_attention_heads = config.num_attention_heads
        self.head_size = config.hidden_size // config.num_attention_heads
        self.attention_dropout = config.attention_dropout
        self.norm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.query_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.key_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.value_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.output_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.output_dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        normalized = self.norm(hidden_states)
        if attention_mask is not None:
            attention_mask = attention_mask.to(torch.bool)
            if attention_mask.ndim < 2 or attention_mask.shape[-2] != 1:
                attention_mask = attention_mask.unsqueeze(-2)
        heads = (self.num_attention_heads, self.head_size)
        query = self.query_projection(normalized).unflatten(-1, heads).transpose(-2, -3)
        key = self.key_projection(normalized).unflatten(-1, heads).transpose(-2, -3)
        value = self.value_projection(normalized).unflatten(-1, heads).transpose(-2, -3)
        query = query * self.head_size**-0.5
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query, key = _apply_rotary_pos_emb(query, key, cos, sin)
        weights: Tensor | None = None
        if return_weights:
            logits = torch.matmul(query, key.transpose(-1, -2))
            work_dtype = confidence_accumulation_dtype(logits.dtype)
            work_logits = logits.to(dtype=work_dtype)
            if attention_mask is not None:
                key_mask = attention_mask.unsqueeze(-2) if attention_mask.ndim >= 2 else attention_mask
                work_logits = work_logits.masked_fill(~key_mask, float("-inf"))
                fully_masked = work_logits == float("-inf")
                fully_masked = fully_masked.all(dim=-1, keepdim=True)
                work_logits = work_logits.masked_fill(fully_masked, 0.0)
                weights = work_logits.softmax(dim=-1, dtype=work_dtype).masked_fill(fully_masked, 0.0)
            else:
                weights = work_logits.softmax(dim=-1, dtype=work_dtype)
            weights = weights.to(dtype=query.dtype)
        output = cast(
            Tensor,
            projected_attention(
                query,
                key,
                value,
                attention_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                backend=self.backend,
                scale=1.0,
            ),
        )
        output = output.transpose(-2, -3).flatten(-2)
        output = self.output_dropout(self.output_projection(output))
        result = hidden_states + output
        return (result, cast(Tensor, weights)) if return_weights else result


class EsmFoldLanguageModelIntermediate(nn.Module):
    r"""Language-model feed-forward expansion with exact GELU."""

    def __init__(self, config: EsmFoldEsm2Config) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)

    def forward(self, hidden: Tensor) -> Tensor:
        return _gelu(self.dense(hidden))


class EsmFoldLanguageModelOutputProjection(nn.Module):
    r"""Language-model feed-forward contraction with residual connection."""

    def __init__(self, config: EsmFoldEsm2Config) -> None:
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, hidden: Tensor, residual: Tensor) -> Tensor:
        return residual + self.dropout(self.dense(hidden))


class EsmFoldRotaryEmbedding(nn.Module):
    r"""Rotary position embeddings for the language-model stem."""

    inv_freq: Tensor

    def __init__(self, head_size: int, theta: float) -> None:
        super().__init__()
        self.head_size = head_size
        self.theta = float(theta)
        self.register_buffer("inv_freq", self._compute_inv_freq(torch.get_default_dtype()), persistent=False)

    def _compute_inv_freq(self, dtype: torch.dtype) -> Tensor:
        return 1.0 / (self.theta ** (torch.arange(0, self.head_size, 2, dtype=dtype, device="cpu") / self.head_size))

    def forward(self, hidden: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        frequencies = position_ids[..., None].to(dtype=hidden.dtype) * self.inv_freq.to(
            device=hidden.device,
            dtype=hidden.dtype,
        )
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        return embeddings.cos(), embeddings.sin()


class EsmFoldTrunk(nn.Module):
    r"""Recycled ESMFold folding trunk over sequence and pair states."""

    def __init__(self, config: EsmFoldFoldingTrunkConfig) -> None:
        super().__init__()
        self.config = config
        sequence_size = config.single_size
        pair_size = config.pair_size
        self.positional_embedding = EsmFoldRelativePosition(config.num_position_bins, pair_size)
        self.blocks = nn.ModuleList(EsmFoldTrunkBlock(config) for _ in range(config.num_blocks))
        self.num_recycle_bins = config.num_recycle_bins
        self.recycle_sequence_norm = LayerNorm(sequence_size)
        self.recycle_pair_norm = LayerNorm(pair_size)
        self.recycle_distogram_embedding = nn.Embedding(config.num_recycle_bins, pair_size)
        self.chunk_size = config.chunk_size
        self.gradient_checkpointing = False

    _gradient_checkpointing_func: Callable[..., Any]

    def forward(
        self,
        sequence_state: Tensor,
        pair_state: Tensor,
        residue_index: Tensor,
        mask: Tensor,
    ) -> EsmFoldTrunkOutput:
        r"""Run the positional embedding and folding trunk blocks once."""
        pair_state = pair_state + self.positional_embedding(residue_index, mask=mask)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                sequence_state, pair_state = self._gradient_checkpointing_func(
                    block.__call__,
                    sequence_state,
                    pair_state,
                    mask,
                    self.chunk_size,
                )
            else:
                sequence_state, pair_state = block(
                    sequence_state,
                    pair_state,
                    mask=mask,
                    chunk_size=self.chunk_size,
                )
        return EsmFoldTrunkOutput(single=sequence_state, pair=pair_state)


class EsmFoldTrunkBlock(nn.Module):
    r"""One triangular self-attention folding-trunk block."""

    sequence_to_pair: EsmFoldSequenceToPair
    pair_to_sequence: EsmFoldPairToSequence
    sequence_attention: EsmFoldSequenceAttention
    triangle_multiplication_outgoing: TriangleMultiplication
    triangle_multiplication_incoming: TriangleMultiplication
    triangle_attention_starting_node: TriangleAttention
    triangle_attention_ending_node: TriangleAttention
    sequence_transition: EsmFoldResidueTransition
    pair_transition: EsmFoldResidueTransition

    def __init__(self, config: EsmFoldFoldingTrunkConfig) -> None:
        super().__init__()
        self.config = config
        sequence_size = config.single_size
        pair_size = config.pair_size
        num_sequence_attention_heads = sequence_size // config.sequence_attention_head_size
        num_triangle_attention_heads = pair_size // config.triangle_attention_head_size
        self.sequence_norm = LayerNorm(sequence_size)
        self.sequence_to_pair = EsmFoldSequenceToPair(sequence_size, pair_size // 2, pair_size)
        self.pair_to_sequence = EsmFoldPairToSequence(pair_size, num_sequence_attention_heads)
        self.sequence_attention = EsmFoldSequenceAttention(
            sequence_size,
            num_sequence_attention_heads,
            config.sequence_attention_head_size,
        )
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=pair_size,
            direction="outgoing",
            projection_bias=True,
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            pair_size=pair_size,
            hidden_size=pair_size,
            direction="incoming",
            projection_bias=True,
        )
        self.triangle_attention_starting_node = TriangleAttention(
            pair_size=pair_size,
            head_size=config.triangle_attention_head_size,
            num_attention_heads=num_triangle_attention_heads,
            output_bias=True,
            gate_bias=True,
            gate_bias_init=1.0,
        )
        self.triangle_attention_ending_node = TriangleAttention(
            pair_size=pair_size,
            head_size=config.triangle_attention_head_size,
            num_attention_heads=num_triangle_attention_heads,
            output_bias=True,
            gate_bias=True,
            gate_bias_init=1.0,
        )
        self.sequence_transition = EsmFoldResidueTransition(sequence_size, 4 * sequence_size, dropout=config.dropout)
        self.pair_transition = EsmFoldResidueTransition(pair_size, 4 * pair_size, dropout=config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.rowwise_dropout = StructuredDropout(config.dropout * 2, broadcast_dims=2)
        self.columnwise_dropout = StructuredDropout(config.dropout * 2, broadcast_dims=1)

    def forward(
        self,
        sequence_state: Tensor,
        pair_state: Tensor,
        mask: Tensor | None = None,
        chunk_size: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        bias = self.pair_to_sequence(pair_state)
        normalized_sequence = self.sequence_norm(sequence_state)
        sequence_update = self.sequence_attention(normalized_sequence, attention_mask=mask, bias=bias)
        sequence_state = sequence_state + self.dropout(sequence_update)
        sequence_state = self.sequence_transition(sequence_state)
        pair_state = pair_state + self.sequence_to_pair(sequence_state)
        tri_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2) if mask is not None else None
        pair_state = pair_state + self.rowwise_dropout(
            self.triangle_multiplication_outgoing(pair_state, pair_mask=tri_mask)
        )
        pair_state = pair_state + self.columnwise_dropout(
            self.triangle_multiplication_incoming(pair_state, pair_mask=tri_mask)
        )
        pair_state = pair_state + self.rowwise_dropout(
            self.triangle_attention_starting_node(pair_state, pair_mask=tri_mask, chunk_size=chunk_size)
        )
        end_mask = tri_mask
        ending_update = self.triangle_attention_ending_node(
            pair_state.transpose(-2, -3),
            pair_mask=end_mask,
            chunk_size=chunk_size,
        ).transpose(-2, -3)
        pair_state = pair_state + self.columnwise_dropout(ending_update)
        return sequence_state, self.pair_transition(pair_state)


class EsmFoldRelativePosition(nn.Module):
    r"""Binned relative residue-position pair embeddings."""

    def __init__(self, num_position_bins: int, pair_size: int) -> None:
        super().__init__()
        self.num_position_bins = num_position_bins
        self.embedding = nn.Embedding(2 * num_position_bins + 2, pair_size)

    def forward(self, residue_index: Tensor, mask: Tensor | None = None) -> Tensor:
        diff = residue_index[..., None, :] - residue_index[..., :, None]
        diff = diff.clamp(-self.num_position_bins, self.num_position_bins) + self.num_position_bins + 1
        if mask is not None:
            pair_mask = mask[..., None, :] * mask[..., :, None]
            diff = diff.masked_fill(pair_mask == 0, 0)
        return self.embedding(diff)


class EsmFoldSequenceToPair(nn.Module):
    r"""Outer-product and difference projection from sequence to pair states."""

    def __init__(self, single_size: int, hidden_size: int, pair_size: int) -> None:
        super().__init__()
        self.norm = LayerNorm(single_size)
        self.input_projection = nn.Linear(single_size, hidden_size * 2)
        self.output_projection = nn.Linear(2 * hidden_size, pair_size)

    def forward(self, sequence_state: Tensor) -> Tensor:
        projected = self.input_projection(self.norm(sequence_state))
        query, key = projected.chunk(2, dim=-1)
        product = query[..., None, :, :] * key[..., :, None, :]
        difference = query[..., None, :, :] - key[..., :, None, :]
        return self.output_projection(torch.cat([product, difference], dim=-1))


class EsmFoldPairToSequence(nn.Module):
    r"""Project pair states to per-head sequence-attention biases."""

    def __init__(self, pair_size: int, num_attention_heads: int) -> None:
        super().__init__()
        self.norm = LayerNorm(pair_size)
        self.projection = nn.Linear(pair_size, num_attention_heads, bias=False)

    def forward(self, pair_state: Tensor) -> Tensor:
        return self.projection(self.norm(pair_state))


class EsmFoldSequenceAttention(nn.Module):
    r"""Gated sequence self-attention with pair-derived additive bias."""

    def __init__(self, hidden_size: int, num_attention_heads: int, head_size: int) -> None:
        super().__init__()
        self.attention = MultiheadAttention(
            GatedMultiheadAttentionProjection(
                hidden_size,
                num_attention_heads=num_attention_heads,
                head_size=head_size,
                query_bias=False,
                output_bias=True,
                gate_bias=True,
                gate_bias_init=1.0,
            )
        )

    def forward(
        self,
        hidden: Tensor,
        attention_mask: Tensor | None = None,
        bias: Tensor | None = None,
    ) -> Tensor:
        biases = [_permute_final_dims(bias, (2, 0, 1))] if bias is not None else None
        mask = None if attention_mask is None else attention_mask.unsqueeze(-2)
        return self.attention(hidden, biases=biases, attention_mask=mask)


class EsmFoldResidueTransition(nn.Module):
    r"""Residual layer-normed two-projection feed-forward block."""

    def __init__(self, hidden_size: int, intermediate_size: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = LayerNorm(hidden_size)
        self.input_projection = nn.Linear(hidden_size, intermediate_size)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: Tensor) -> Tensor:
        update = self.dropout(self.output_projection(self.activation(self.input_projection(self.norm(hidden)))))
        return hidden + update


class EsmFoldStructureModule(nn.Module):
    r"""Invariant-point-attention structure module with torsion-angle geometry."""

    residue_type_by_token: Tensor
    default_frames: Tensor
    atom14_to_rigid_group: Tensor
    atom14_mask: Tensor
    atom14_rigid_group_positions: Tensor

    def __init__(self, config: EsmFoldStructureModuleConfig) -> None:
        super().__init__()
        self.config = config
        self.sequence_norm = LayerNorm(config.single_size)
        self.pair_norm = LayerNorm(config.pair_size)
        self.input_projection = nn.Linear(config.single_size, config.single_size)
        self.ipa = EsmFoldInvariantPointAttention(config)
        self.ipa_dropout = nn.Dropout(config.dropout)
        self.ipa_norm = LayerNorm(config.single_size)
        self.transition = EsmFoldStructureModuleTransition(config)
        self.backbone_update = nn.Linear(config.single_size, 6)
        self.torsion_angle_resnet = EsmFoldTorsionAngleResnet(config)
        self.gradient_checkpointing = False
        self.register_buffer(
            "residue_type_by_token",
            torch.from_numpy(residue_constants.AMINO_ACID_TYPE_BY_TOKEN.copy()),
            persistent=False,
        )
        self.register_buffer(
            "default_frames",
            torch.from_numpy(residue_constants.AMINO_ACID_RIGID_GROUP_DEFAULT_FRAME.copy()),
            persistent=False,
        )
        self.register_buffer(
            "atom14_to_rigid_group",
            torch.from_numpy(residue_constants.AMINO_ACID_ATOM14_TO_RIGID_GROUP.copy()),
            persistent=False,
        )
        self.register_buffer(
            "atom14_mask",
            torch.from_numpy(residue_constants.AMINO_ACID_ATOM14_MASK.copy()),
            persistent=False,
        )
        self.register_buffer(
            "atom14_rigid_group_positions",
            torch.from_numpy(residue_constants.AMINO_ACID_ATOM14_RIGID_GROUP_POSITIONS.copy()),
            persistent=False,
        )

    _gradient_checkpointing_func: Callable[..., Any]

    def forward(
        self,
        single: Tensor,
        pair: Tensor,
        residue_types: Tensor,
        mask: Tensor | None = None,
    ) -> EsmFoldStructureModuleOutput:
        sequence = self.sequence_norm(single)
        pair = self.pair_norm(pair)
        if mask is None:
            mask = torch.ones_like(sequence[..., 0])
        mask = mask.to(dtype=sequence.dtype)
        sequence_initial = sequence
        sequence = self.input_projection(sequence)
        rigids = EsmFoldRigid.identity(sequence)
        frames_list = []
        sidechain_frames_list = []
        unnormalized_angles_list = []
        angles_list = []
        positions_list = []
        states_list = []
        residue_type_index = residue_types.to(torch.long)
        residue_type_indices = _embed_table(
            self.residue_type_by_token,
            residue_type_index,
            dtype=torch.long,
            device=residue_types.device,
        )
        for _ in range(self.config.num_blocks):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                (
                    sequence,
                    quaternions,
                    translation,
                    frames,
                    sidechain_frames,
                    unnormalized_angles,
                    angles,
                    atom14_positions,
                ) = self._gradient_checkpointing_func(
                    self._structure_block,
                    sequence,
                    pair,
                    rigids.quaternions,
                    rigids.translation,
                    mask,
                    sequence_initial,
                    residue_type_indices,
                )
            else:
                (
                    sequence,
                    quaternions,
                    translation,
                    frames,
                    sidechain_frames,
                    unnormalized_angles,
                    angles,
                    atom14_positions,
                ) = self._structure_block(
                    sequence,
                    pair,
                    rigids.quaternions,
                    rigids.translation,
                    mask,
                    sequence_initial,
                    residue_type_indices,
                )
            frames_list.append(frames)
            sidechain_frames_list.append(sidechain_frames)
            unnormalized_angles_list.append(unnormalized_angles)
            angles_list.append(angles)
            positions_list.append(atom14_positions)
            states_list.append(sequence)
            rigids = EsmFoldRigid(quaternions, translation).stop_rotation_gradient()
        return EsmFoldStructureModuleOutput(
            frames=torch.stack(frames_list, dim=1),
            sidechain_frames=torch.stack(sidechain_frames_list, dim=1),
            sidechain_unnormalized_angles=torch.stack(unnormalized_angles_list, dim=1),
            sidechain_angles=torch.stack(angles_list, dim=1),
            atom14_positions=torch.stack(positions_list, dim=1),
            single_representation=torch.stack(states_list, dim=1),
            single=sequence,
        )

    def _structure_block(
        self,
        sequence: Tensor,
        pair: Tensor,
        quaternions: Tensor,
        translation: Tensor,
        mask: Tensor,
        sequence_initial: Tensor,
        residue_type_indices: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        rigids = EsmFoldRigid(quaternions, translation)
        sequence = sequence + self.ipa(sequence, pair, rigids, mask)
        sequence = self.ipa_dropout(sequence)
        sequence = self.ipa_norm(sequence)
        sequence = self.transition(sequence)
        rigids = rigids.compose_quaternion_update(self.backbone_update(sequence))
        scaled_rigids = rigids.scale_translation(self.config.trans_scale_factor)
        unnormalized_angles, angles = self.torsion_angle_resnet(sequence, sequence_initial)
        default_frames = _embed_table(
            self.default_frames,
            residue_type_indices,
            dtype=angles.dtype,
            device=angles.device,
        )
        frame_rotation, frame_translation = torsion_angles_to_frames(
            scaled_rigids.rotation_matrix(),
            scaled_rigids.translation,
            angles,
            default_frames=default_frames,
        )
        rigid_group_indices = _embed_table(
            self.atom14_to_rigid_group,
            residue_type_indices,
            dtype=torch.long,
            device=angles.device,
        )
        atom14_positions = frames_to_atom14_positions(
            frame_rotation,
            frame_translation,
            atom14_to_rigid_group=rigid_group_indices,
            atom14_rigid_group_positions=_embed_table(
                self.atom14_rigid_group_positions,
                residue_type_indices,
                dtype=angles.dtype,
                device=angles.device,
            ),
            atom14_mask=_embed_table(
                self.atom14_mask,
                residue_type_indices,
                dtype=angles.dtype,
                device=angles.device,
            ),
        )
        return (
            sequence,
            rigids.quaternions,
            rigids.translation,
            scaled_rigids.to_quaternion_translation(),
            _rigid_to_tensor_4x4(frame_rotation, frame_translation),
            unnormalized_angles,
            angles,
            atom14_positions,
        )


class EsmFoldInvariantPointAttention(nn.Module):
    r"""Invariant point attention with scalar and local-frame point terms."""

    def __init__(self, config: EsmFoldStructureModuleConfig) -> None:
        super().__init__()
        self.single_size = config.single_size
        self.pair_size = config.pair_size
        self.ipa_head_size = config.ipa_head_size
        self.num_attention_heads = config.num_attention_heads
        self.num_qk_points = config.num_qk_points
        self.num_v_points = config.num_v_points
        self.inf = config.inf
        self.epsilon = config.epsilon
        hidden_size = config.ipa_head_size * config.num_attention_heads
        self.query_projection = nn.Linear(config.single_size, hidden_size)
        self.key_value_projection = nn.Linear(config.single_size, 2 * hidden_size)
        self.query_point_projection = nn.Linear(
            config.single_size,
            config.num_attention_heads * config.num_qk_points * 3,
        )
        self.key_value_point_projection = nn.Linear(
            config.single_size,
            config.num_attention_heads * (config.num_qk_points + config.num_v_points) * 3,
        )
        self.pair_bias_projection = nn.Linear(config.pair_size, config.num_attention_heads)
        self.head_weights = nn.Parameter(torch.zeros(config.num_attention_heads))
        output_size = config.num_attention_heads * (config.pair_size + config.ipa_head_size + config.num_v_points * 4)
        self.output_projection = nn.Linear(output_size, config.single_size)

    def forward(
        self,
        sequence: Tensor,
        pair: Tensor,
        rigids: EsmFoldRigid,
        mask: Tensor,
    ) -> Tensor:
        query = self.query_projection(sequence)
        key_value = self.key_value_projection(sequence)
        query = query.unflatten(-1, (self.num_attention_heads, self.ipa_head_size))
        key_value = key_value.unflatten(-1, (self.num_attention_heads, 2 * self.ipa_head_size))
        key, value = torch.split(key_value, self.ipa_head_size, dim=-1)
        query_points = self.query_point_projection(sequence)
        query_points = torch.stack(torch.split(query_points, query_points.shape[-1] // 3, dim=-1), dim=-1)
        query_points = rigids.apply(query_points)
        query_points = query_points.unflatten(-2, (self.num_attention_heads, self.num_qk_points))
        key_value_points = self.key_value_point_projection(sequence)
        key_value_points = torch.stack(
            torch.split(key_value_points, key_value_points.shape[-1] // 3, dim=-1),
            dim=-1,
        )
        key_value_points = rigids.apply(key_value_points)
        key_value_points = key_value_points.unflatten(
            -2,
            (self.num_attention_heads, self.num_qk_points + self.num_v_points),
        )
        key_points, value_points = torch.split(
            key_value_points,
            [self.num_qk_points, self.num_v_points],
            dim=-2,
        )
        pair_bias = self.pair_bias_projection(pair)
        attention = torch.matmul(
            _permute_final_dims(query, (1, 0, 2)),
            _permute_final_dims(key, (1, 2, 0)),
        )
        attention = attention * math.sqrt(1.0 / (3 * self.ipa_head_size))
        attention = attention + math.sqrt(1.0 / 3) * _permute_final_dims(pair_bias, (2, 0, 1))
        point_attention = query_points.unsqueeze(2) - key_points.unsqueeze(1)
        point_attention = point_attention.square().sum(dim=-1)
        head_weights = F.softplus(self.head_weights).view(*((1,) * len(point_attention.shape[:-2]) + (-1, 1)))
        head_weights = head_weights * math.sqrt(1.0 / (3 * (self.num_qk_points * 9.0 / 2)))
        point_attention = point_attention * head_weights
        point_attention = torch.sum(point_attention, dim=-1) * (-0.5)
        square_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
        square_mask = self.inf * (square_mask - 1)
        attention = attention + _permute_final_dims(point_attention, (2, 0, 1))
        attention = attention + square_mask.unsqueeze(1)
        attention = F.softmax(attention, dim=-1)
        output = torch.matmul(attention, value.transpose(-2, -3).to(dtype=attention.dtype)).transpose(-2, -3)
        output = _flatten_final_dims(output, 2)
        point_output = torch.einsum("bhqk,bkhpd->bqhpd", attention, value_points)
        point_output = rigids.invert_apply(point_output)
        point_norm = _flatten_final_dims(torch.sqrt(torch.sum(point_output**2, dim=-1) + self.epsilon), 2)
        point_output = point_output.flatten(-3, -2)
        pair_output = torch.einsum("bhqk,bqkd->bqhd", attention, pair.to(dtype=attention.dtype))
        pair_output = _flatten_final_dims(pair_output, 2)
        combined = torch.cat(
            (
                output,
                point_output[..., 0],
                point_output[..., 1],
                point_output[..., 2],
                point_norm,
                pair_output,
            ),
            dim=-1,
        )
        return self.output_projection(combined.to(dtype=pair.dtype))


class EsmFoldStructureModuleTransition(nn.Module):
    r"""Layer-normed residual transition stack."""

    def __init__(self, config: EsmFoldStructureModuleConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            EsmFoldStructureModuleTransitionBlock(config) for _ in range(config.num_transition_blocks)
        )
        self.dropout = nn.Dropout(config.dropout)
        self.norm = LayerNorm(config.single_size)

    def forward(self, hidden: Tensor) -> Tensor:
        for layer in self.blocks:
            hidden = layer(hidden)
        return self.norm(self.dropout(hidden))


class EsmFoldStructureModuleTransitionBlock(nn.Module):
    r"""Three-projection residual transition layer."""

    def __init__(self, config: EsmFoldStructureModuleConfig) -> None:
        super().__init__()
        self.input_projection = nn.Linear(config.single_size, config.single_size)
        self.hidden_projection = nn.Linear(config.single_size, config.single_size)
        self.output_projection = nn.Linear(config.single_size, config.single_size)

    def forward(self, hidden: Tensor) -> Tensor:
        update = F.relu(self.input_projection(hidden))
        update = F.relu(self.hidden_projection(update))
        return hidden + self.output_projection(update)


class EsmFoldTorsionAngleResnet(nn.Module):
    r"""Residual network predicting unnormalized torsion-angle sin/cos pairs."""

    def __init__(self, config: EsmFoldStructureModuleConfig) -> None:
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(config.single_size, config.torsion_angle_hidden_size)
        self.initial_projection = nn.Linear(config.single_size, config.torsion_angle_hidden_size)
        self.blocks = nn.ModuleList(EsmFoldTorsionAngleResnetBlock(config) for _ in range(config.num_resnet_blocks))
        self.output_projection = nn.Linear(config.torsion_angle_hidden_size, config.num_angles * 2)

    def forward(self, hidden: Tensor, initial: Tensor) -> tuple[Tensor, Tensor]:
        initial = self.initial_projection(F.relu(initial))
        hidden = self.input_projection(F.relu(hidden)) + initial
        for layer in self.blocks:
            hidden = layer(hidden)
        hidden = self.output_projection(F.relu(hidden))
        hidden = hidden.unflatten(-1, (self.config.num_angles, 2))
        unnormalized = hidden
        denominator = torch.sqrt(torch.clamp(torch.sum(hidden**2, dim=-1, keepdim=True), min=self.config.epsilon))
        return unnormalized, hidden / denominator


class EsmFoldTorsionAngleResnetBlock(nn.Module):
    r"""Residual feed-forward block for torsion prediction."""

    def __init__(self, config: EsmFoldStructureModuleConfig) -> None:
        super().__init__()
        self.input_projection = nn.Linear(config.torsion_angle_hidden_size, config.torsion_angle_hidden_size)
        self.output_projection = nn.Linear(config.torsion_angle_hidden_size, config.torsion_angle_hidden_size)

    def forward(self, hidden: Tensor) -> Tensor:
        update = F.relu(self.input_projection(F.relu(hidden)))
        return hidden + self.output_projection(update)


class EsmFoldPlddtHead(nn.Module):
    r"""Per-atom pLDDT classification head over structure-module states."""

    def __init__(self, input_size: int, hidden_size: int, num_atoms: int, num_plddt_bins: int) -> None:
        super().__init__()
        self.norm = LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.intermediate_projection = nn.Linear(hidden_size, hidden_size)
        self.output_projection = nn.Linear(hidden_size, num_atoms * num_plddt_bins)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = self.norm(hidden)
        hidden = self.input_projection(hidden)
        hidden = self.intermediate_projection(hidden)
        return self.output_projection(hidden)


class EsmFoldRigid:
    r"""Batched rigid transform with scalar-first quaternion rotations."""

    __slots__ = ("quaternions", "translation")

    def __init__(self, quaternions: Tensor, translation: Tensor) -> None:
        self.quaternions = quaternions
        self.translation = translation

    @classmethod
    def identity(cls, reference: Tensor) -> EsmFoldRigid:
        r"""Return identity rigids with the layout, device, and dtype of ``reference``."""
        zero = torch.zeros_like(reference[..., :1])
        quaternions = torch.cat((torch.ones_like(zero), zero, zero, zero), dim=-1)
        translation = torch.cat((zero, zero, zero), dim=-1)
        return cls(quaternions, translation)

    def rotation_matrix(self) -> Tensor:
        return unit_quaternion_to_rotation(self.quaternions)

    def apply(self, points: Tensor) -> Tensor:
        rotation, translation = _broadcast_rigid(
            self.rotation_matrix(),
            self.translation,
            points.ndim,
        )
        return apply_rigid_transform(points, rotation, translation)

    def invert_apply(self, points: Tensor) -> Tensor:
        rotation, translation = _broadcast_rigid(
            self.rotation_matrix(),
            self.translation,
            points.ndim,
        )
        return apply_inverse_rigid_transform(points, rotation, translation)

    def compose_quaternion_update(self, update: Tensor) -> EsmFoldRigid:
        update = update.to(device=self.quaternions.device, dtype=self.quaternions.dtype)
        quaternion_update, translation_update = update[..., :3], update[..., 3:]
        new_quaternions = self.quaternions + _quaternion_multiply_by_vector(self.quaternions, quaternion_update)
        new_quaternions = new_quaternions / torch.linalg.norm(new_quaternions, dim=-1, keepdim=True)
        rotation = self.rotation_matrix()
        new_translation = self.translation + torch.matmul(rotation, translation_update.unsqueeze(-1)).squeeze(-1)
        return EsmFoldRigid(new_quaternions, new_translation)

    def scale_translation(self, scale: float) -> EsmFoldRigid:
        return EsmFoldRigid(self.quaternions, self.translation * scale)

    def stop_rotation_gradient(self) -> EsmFoldRigid:
        return EsmFoldRigid(self.quaternions.detach(), self.translation)

    def to_quaternion_translation(self) -> Tensor:
        return torch.cat([self.quaternions, self.translation], dim=-1)


def _quaternion_multiply_by_vector(quaternion: Tensor, vector: Tensor) -> Tensor:
    w, x, y, z = quaternion.unbind(dim=-1)
    vx, vy, vz = vector.unbind(dim=-1)
    return torch.stack(
        (
            -x * vx - y * vy - z * vz,
            w * vx + y * vz - z * vy,
            w * vy - x * vz + z * vx,
            w * vz + x * vy - y * vx,
        ),
        dim=-1,
    )


def _broadcast_rigid(rotation: Tensor, translation: Tensor, ndim: int) -> tuple[Tensor, Tensor]:
    for _ in range(ndim - rotation.ndim):
        rotation = rotation.unsqueeze(-3)
        translation = translation.unsqueeze(-2)
    return rotation, translation


def _rigid_to_tensor_4x4(rotation: Tensor, translation: Tensor) -> Tensor:
    top = torch.cat((rotation, translation.unsqueeze(-1)), dim=-1)
    bottom = torch.cat((torch.zeros_like(translation), torch.ones_like(translation[..., :1])), dim=-1).unsqueeze(-2)
    return torch.cat((top, bottom), dim=-2)


def _permute_final_dims(tensor: Tensor, indices: tuple[int, ...]) -> Tensor:
    zero_index = tensor.ndim - len(indices)
    leading = list(range(zero_index))
    return tensor.permute(leading + [zero_index + index for index in indices])


def _flatten_final_dims(tensor: Tensor, count: int) -> Tensor:
    return tensor.flatten(-count)


def _rotate_half(tensor: Tensor) -> Tensor:
    first, second = tensor.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rotary_pos_emb(
    query: Tensor,
    key: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    cos = cos.unsqueeze(1).to(dtype=query.dtype)
    sin = sin.unsqueeze(1).to(dtype=query.dtype)
    query_embed = query * cos + _rotate_half(query) * sin
    key_embed = key * cos + _rotate_half(key) * sin
    return query_embed, key_embed


def _gelu(hidden: Tensor) -> Tensor:
    return hidden * 0.5 * (1.0 + torch.erf(hidden / math.sqrt(2.0)))


def _embed_table(
    table: Tensor,
    indices: Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    r"""Gather rows from a dense token table under dense or nested token indices."""
    target = table.to(device=device, dtype=dtype)
    if target.ndim == 1:
        return F.embedding(indices, target.unsqueeze(-1)).squeeze(-1)
    return F.embedding(indices, target.flatten(1)).unflatten(-1, target.shape[1:])


def _canonical_restype_rows() -> list[str]:
    rows: list[str] = []
    for token_index in range(len(TOKENS)):
        residue_index = int(residue_constants.AMINO_ACID_TYPE_BY_TOKEN[token_index])
        if residue_index < residue_constants.NUM_AMINO_ACID_TYPES:
            letter = residue_constants.AMINO_ACID_ONE_LETTER_CODES[residue_index]
            rows.append(residue_constants.AMINO_ACID_ONE_TO_THREE[letter])
        else:
            rows.append("UNK")
    return rows


def _canonical_atom_tables() -> tuple[Tensor, Tensor, Tensor]:
    residue_names = _canonical_restype_rows()
    atom_types = residue_constants.atom_types
    token_count = len(residue_names)
    atom14_to_atom37 = torch.zeros(token_count, 14, dtype=torch.long, device="cpu")
    atom14_exists = torch.zeros(token_count, 14, dtype=torch.get_default_dtype(), device="cpu")
    atom37_exists = torch.zeros(token_count, len(atom_types), dtype=torch.get_default_dtype(), device="cpu")
    for token_index, residue_name in enumerate(residue_names):
        atom_names = residue_constants.AMINO_ACID_ATOM14_NAMES[residue_name]
        for atom_index, atom_name in enumerate(atom_names):
            if atom_name:
                atom37_index = residue_constants.atom_order[atom_name]
                atom14_to_atom37[token_index, atom_index] = atom37_index
                atom14_exists[token_index, atom_index] = 1.0
                atom37_exists[token_index, atom37_index] = 1.0
    return atom14_to_atom37, atom14_exists, atom37_exists


def _initialize_default_linear(layer: nn.Linear) -> None:
    r"""Reset a layer with PyTorch's default fan-in uniform initialization."""
    if layer.weight.is_meta:
        return
    with torch.no_grad():
        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        if layer.bias is not None:
            fan_in = layer.weight.shape[1] if layer.weight.ndim == 2 else layer.weight.numel()
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(layer.bias, -bound, bound)


def _initialize_default_embedding(embedding: nn.Embedding) -> None:
    r"""Reset an embedding with PyTorch's default normal, zeroing its padding row."""
    if embedding.weight.is_meta:
        return
    with torch.no_grad():
        nn.init.normal_(embedding.weight, mean=0.0, std=1.0)
        if embedding.padding_idx is not None:
            embedding.weight[embedding.padding_idx].zero_()


def _truncated_normal_std() -> float:
    r"""Standard deviation of a standard normal truncated to ``[-2, 2]``."""
    phi2 = math.exp(-2.0) / math.sqrt(2.0 * math.pi)
    mass = math.erf(math.sqrt(2.0))
    return math.sqrt(1.0 - 4.0 * phi2 / mass)


_TRUNCATED_NORMAL_STD = _truncated_normal_std()


def _initialize_truncated_normal(weight: Tensor, *, scale: float) -> None:
    r"""Fill with a zero-mean normal truncated to two standard deviations."""
    if weight.is_meta:
        return
    lower = 0.5 * (1.0 + math.erf(-2.0 / math.sqrt(2.0)))
    upper = 0.5 * (1.0 + math.erf(2.0 / math.sqrt(2.0)))
    with torch.no_grad():
        uniform = torch.empty(weight.shape, device=weight.device, dtype=weight.dtype).uniform_()
        probability = lower + uniform * (upper - lower)
        standard = math.sqrt(2.0) * torch.erfinv(2.0 * probability - 1.0)
        std = math.sqrt(scale) / _TRUNCATED_NORMAL_STD
        weight.copy_((standard * std).to(dtype=weight.dtype))


def _initialize_openfold_linear(layer: nn.Linear, mode: str) -> None:
    if layer.weight.is_meta:
        return
    with torch.no_grad():
        if layer.bias is not None:
            layer.bias.zero_()
        if mode == "default":
            _initialize_truncated_normal(layer.weight, scale=1.0 / max(1, layer.weight.shape[1]))
        elif mode == "relu":
            _initialize_truncated_normal(layer.weight, scale=2.0 / max(1, layer.weight.shape[1]))
        elif mode == "glorot":
            nn.init.xavier_uniform_(layer.weight, gain=1.0)
        elif mode == "gating":
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.ones_(layer.bias)
        elif mode == "normal":
            nn.init.kaiming_normal_(layer.weight, nonlinearity="linear")
        elif mode == "final":
            nn.init.zeros_(layer.weight)
        else:
            raise ValueError(f"unknown linear initialization mode: {mode}")


def _initialize_language_model_attention(module: EsmFoldLanguageModelAttention) -> None:
    r"""Initialize fair-esm attention projections; only the output bias is zeroed."""
    for layer in (
        module.query_projection,
        module.key_projection,
        module.value_projection,
    ):
        _initialize_default_linear(layer)
        if not layer.weight.is_meta:
            with torch.no_grad():
                nn.init.xavier_uniform_(layer.weight, gain=1.0 / math.sqrt(2.0))
    if not module.output_projection.weight.is_meta:
        with torch.no_grad():
            nn.init.xavier_uniform_(module.output_projection.weight, gain=1.0)
            if module.output_projection.bias is not None:
                nn.init.zeros_(module.output_projection.bias)


def _initialize_language_model(model: EsmFoldLanguageModel) -> None:
    _initialize_default_embedding(model.embeddings.word_embeddings)
    for raw_layer in model.encoder.layers:
        layer = cast(EsmFoldLanguageModelLayer, raw_layer)
        _initialize_language_model_attention(layer.attention)
        _initialize_default_linear(layer.intermediate.dense)
        _initialize_default_linear(layer.output.dense)


def _initialize_triangle_multiplication(module: TriangleMultiplication) -> None:
    _initialize_openfold_linear(module.left_projection, "default")
    _initialize_openfold_linear(module.left_gate_projection, "gating")
    _initialize_openfold_linear(module.right_projection, "default")
    _initialize_openfold_linear(module.right_gate_projection, "gating")
    _initialize_openfold_linear(module.output_projection, "final")
    _initialize_openfold_linear(module.gate_projection, "gating")


def _initialize_triangle_attention(module: TriangleAttention) -> None:
    _initialize_openfold_linear(module.bias_projection, "normal")
    projection = cast(GatedMultiheadAttentionProjection, module.attention.projection)
    _initialize_openfold_linear(projection.query_projection, "glorot")
    _initialize_openfold_linear(projection.key_projection, "glorot")
    _initialize_openfold_linear(projection.value_projection, "glorot")
    _initialize_openfold_linear(projection.output_projection, "final")
    _initialize_openfold_linear(projection.gate_projection, "gating")


def _initialize_sequence_attention(module: EsmFoldSequenceAttention) -> None:
    projection = cast(GatedMultiheadAttentionProjection, module.attention.projection)
    _initialize_default_linear(projection.query_projection)
    _initialize_default_linear(projection.key_projection)
    _initialize_default_linear(projection.value_projection)
    _initialize_openfold_linear(projection.output_projection, "final")
    _initialize_openfold_linear(projection.gate_projection, "gating")


def _initialize_sequence_to_pair(module: EsmFoldSequenceToPair) -> None:
    _initialize_default_linear(module.input_projection)
    with torch.no_grad():
        if module.input_projection.bias is not None:
            module.input_projection.bias.zero_()
    _initialize_openfold_linear(module.output_projection, "final")


def _initialize_residue_transition(module: EsmFoldResidueTransition) -> None:
    _initialize_default_linear(module.input_projection)
    _initialize_openfold_linear(module.output_projection, "final")


def _initialize_structure_module(module: EsmFoldStructureModule) -> None:
    _initialize_openfold_linear(module.input_projection, "default")
    _initialize_openfold_linear(module.backbone_update, "final")
    transition_blocks = cast(Sequence[EsmFoldStructureModuleTransitionBlock], module.transition.blocks)
    for layer in transition_blocks:
        _initialize_openfold_linear(layer.input_projection, "relu")
        _initialize_openfold_linear(layer.hidden_projection, "relu")
        _initialize_openfold_linear(layer.output_projection, "final")
    torsion_angle_resnet = module.torsion_angle_resnet
    _initialize_openfold_linear(torsion_angle_resnet.input_projection, "default")
    _initialize_openfold_linear(torsion_angle_resnet.initial_projection, "default")
    _initialize_openfold_linear(torsion_angle_resnet.output_projection, "default")
    resnet_blocks = cast(
        Sequence[EsmFoldTorsionAngleResnetBlock],
        torsion_angle_resnet.blocks,
    )
    for resnet_layer in resnet_blocks:
        _initialize_openfold_linear(resnet_layer.input_projection, "relu")
        _initialize_openfold_linear(resnet_layer.output_projection, "final")
    ipa = module.ipa
    _initialize_openfold_linear(ipa.query_projection, "default")
    _initialize_openfold_linear(ipa.key_value_projection, "default")
    _initialize_openfold_linear(ipa.query_point_projection, "default")
    _initialize_openfold_linear(ipa.key_value_point_projection, "default")
    _initialize_openfold_linear(ipa.pair_bias_projection, "default")
    _initialize_openfold_linear(ipa.output_projection, "final")
    with torch.no_grad():
        ipa.head_weights.fill_(0.541324854612918)


def _initialize_trunk(
    trunk: EsmFoldTrunk,
    *,
    structure_module: EsmFoldStructureModule | None = None,
    single_to_structure_projection: nn.Linear | None = None,
    pair_to_structure_projection: nn.Linear | None = None,
) -> None:
    _initialize_default_embedding(trunk.positional_embedding.embedding)
    _initialize_default_embedding(trunk.recycle_distogram_embedding)
    with torch.no_grad():
        trunk.recycle_distogram_embedding.weight[0].zero_()
    if single_to_structure_projection is not None:
        _initialize_default_linear(single_to_structure_projection)
    if pair_to_structure_projection is not None:
        _initialize_default_linear(pair_to_structure_projection)
    if structure_module is not None:
        _initialize_structure_module(structure_module)
    for raw_block in trunk.blocks:
        block = cast(EsmFoldTrunkBlock, raw_block)
        _initialize_sequence_to_pair(block.sequence_to_pair)
        _initialize_openfold_linear(block.pair_to_sequence.projection, "final")
        _initialize_sequence_attention(block.sequence_attention)
        _initialize_triangle_multiplication(block.triangle_multiplication_outgoing)
        _initialize_triangle_multiplication(block.triangle_multiplication_incoming)
        _initialize_triangle_attention(block.triangle_attention_starting_node)
        _initialize_triangle_attention(block.triangle_attention_ending_node)
        _initialize_residue_transition(block.sequence_transition)
        _initialize_residue_transition(block.pair_transition)


def _esmfold_bin_centers(
    max_bin: float,
    no_bins: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    r"""Return the OpenFold aligned-error bin centers, including its terminal catch-all bin."""
    work_dtype = confidence_accumulation_dtype(dtype)
    boundaries = torch.linspace(0.0, float(max_bin), no_bins - 1, device=device, dtype=work_dtype)
    step = boundaries[1] - boundaries[0]
    centers = boundaries + step / 2
    centers = torch.cat((centers, (centers[-1] + step).unsqueeze(-1)), dim=0)
    return centers.to(dtype=dtype)


def _predicted_aligned_error(
    logits: Tensor,
    *,
    max_bin: float,
    no_bins: int,
) -> Tensor:
    r"""Decode expected aligned error in angstroms from shared PAE logits."""
    return categorical_mean(
        logits,
        start=0.0,
        end=no_bins * float(max_bin) / (no_bins - 2),
    )


def _compute_tm(
    logits: Tensor,
    token_mask: Tensor,
    *,
    max_bin: float,
    no_bins: int,
) -> Tensor:
    r"""Decode predicted-TM scores with canonical confidence reductions."""
    work_dtype = confidence_accumulation_dtype(logits.dtype)
    centers = _esmfold_bin_centers(max_bin, no_bins, device=logits.device, dtype=work_dtype)
    work_logits = logits if logits.dtype == work_dtype else logits.to(dtype=work_dtype)
    lengths = token_mask.to(torch.int64).sum(dim=-1).clamp(min=1)
    tm_terms = tm_weight_from_pae(work_logits, lengths.to(dtype=work_dtype), bin_centers=centers)
    positions = torch.ones_like(token_mask, dtype=torch.long).cumsum(dim=-1) - 1
    valid = positions < lengths.unsqueeze(-1)
    pair_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    scores = predicted_tm_score(
        tm_terms,
        pair_weights=pair_valid.to(dtype=work_dtype),
        backend="auto",
    )
    return scores.to(dtype=logits.dtype)


@tensorclass
class EsmFoldInput:
    r"""
    Numerical input features for ESMFold v1.

    The leading axis is the batch axis. Token positions include chain-linker tokens inserted
    between polymer chains. Dense fields have shape ``(B, L)``; ragged batches store every field as
    a ``NestedTensor`` with element shape ``(L_i,)`` and ragged token axis ``(0,)``.

    Attributes:
        token_index: Canonical token classes of ``ofoldx.data.tokenization.TOKENS`` with shape
            ``(B, L)``, or nested elements ``(L_i,)``; chain-linker tokens carry their canonical
            class.
        token_mask: Valid-token mask with shape ``(B, L)``, or nested elements ``(L_i,)``;
            chain-linker tokens remain valid model positions and carry a separate preparation
            layout entry.
        residue_index: Chain-separated residue indices with shape ``(B, L)``, or nested elements
            ``(L_i,)``.
        masking_pattern: Optional binary mask with the token layout; positions equal to one mask
            the language-model input while retaining the residue identity everywhere else.
        linker_mask: Optional binary mask with the token layout; zero marks inserted linker tokens
            whose atom37 existence is removed from the output, matching ESMFold inference.
    """

    token_index: Tensor = field(metadata={"ragged_dims": (0,)})
    token_mask: Tensor = field(metadata={"ragged_dims": (0,)})
    residue_index: Tensor = field(metadata={"ragged_dims": (0,)})
    masking_pattern: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})
    linker_mask: Tensor | None = field(default=None, metadata={"ragged_dims": (0,)})


class EsmFoldStructureModuleOutput(NamedTuple):
    r"""Structure-module trajectory and final hidden states."""

    frames: Tensor
    sidechain_frames: Tensor
    sidechain_unnormalized_angles: Tensor
    sidechain_angles: Tensor
    atom14_positions: Tensor
    single_representation: Tensor
    single: Tensor


class EsmFoldTrunkOutput(NamedTuple):
    r"""Final recycled trunk sequence and pair representations."""

    single: Tensor
    pair: Tensor


class EsmFoldOutput(TensorCollection):
    r"""
    Predictions, trajectories, and confidence tensors from one ESMFold v1 pass.

    Attributes:
        coordinates: Final per-residue atom14 coordinates with shape ``(B, L, 14, 3)`` in
            angstroms; nested inputs return ``(L_i, 14, 3)`` elements with ragged axis ``(0,)``.
        atom14_positions: Stacked structure-module atom14 positions with shape ``(B, S, L, 14, 3)``;
            the final block is ``coordinates``.
        frames: Stacked scaled backbone frames in scalar-first quaternion-translation layout with
            shape ``(B, S, L, 7)``.
        sidechain_frames: Stacked per-rigid-group homogeneous frames with shape
            ``(B, S, L, 8, 4, 4)``.
        sidechain_unnormalized_angles: Raw torsion-angle pairs with shape ``(B, S, L, 7, 2)``.
        sidechain_angles: Unit-normalized torsion-angle pairs with shape ``(B, S, L, 7, 2)``.
        single: Final trunk single representation with shape ``(B, L, D_single)``.
        pair: Final trunk pair representation with shape ``(B, L, L, D_pair)``.
        single_representation: Stacked structure-module single states with shape
            ``(B, S, L, D_single)``.
        distogram_logits: Symmetrized distance-bin logits with shape ``(B, L, L, K_dist)``.
        lm_logits: Masked language-model logits with shape ``(B, L, N_tokens)`` in canonical
            token-class order.
        plddt_logits: Final-block per-atom pLDDT logits with shape ``(B, L, 37, K_plddt)``.
        pae: Predicted aligned error with shape ``(B, L, L)`` in angstroms.
        pae_logits: Raw predicted-aligned-error and predicted-TM logits with shape
            ``(B, L, L, K_dist)``; ESMFold shares one pairwise head for both readouts.
        ptm: Predicted TM score with shape ``(B,)`` in both dense and nested batches.
        final_atom14_mask: Per-residue atom14 existence mask with shape ``(B, L, 14)``.
        final_atom_mask: Per-residue atom37 existence mask with shape ``(B, L, 37)``.
        atom14_to_atom37: Residue-type-dependent atom14-to-atom37 index map with shape
            ``(B, L, 14)``.

    Notes:
        For ragged ``NestedTensor`` inputs, token- and pair-axis fields are ``NestedTensor``
        values with ragged elements; ``ptm`` stays dense. ``plddt`` is decoded from
        ``plddt_logits`` on the ``0--100`` scale.
    """

    coordinates: Tensor
    atom14_positions: Tensor
    frames: Tensor
    sidechain_frames: Tensor
    sidechain_angles: Tensor
    sidechain_unnormalized_angles: Tensor
    single: Tensor
    pair: Tensor
    single_representation: Tensor
    distogram_logits: Tensor
    lm_logits: Tensor
    plddt_logits: Tensor
    pae: Tensor
    pae_logits: Tensor
    ptm: Tensor
    final_atom14_mask: Tensor
    final_atom_mask: Tensor
    atom14_to_atom37: Tensor

    @property
    def plddt(self) -> Tensor:
        r"""Decode expected per-atom pLDDT on the ``0--100`` scale from ``plddt_logits``."""
        return plddt_from_logits(self.plddt_logits)

    @property
    def distogram_probabilities(self) -> Tensor:
        r"""Return distance-bin probabilities over the final axis."""
        return self.distogram_logits.softmax(dim=-1)
