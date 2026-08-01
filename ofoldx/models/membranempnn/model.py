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

r"""PyTorch MembraneMPNN model."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...data.tokenization import TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...modules.backend import LayerNorm
from ..processing import project_model_categories
from ..proteinmpnn.model import ProteinMpnnInput as MembraneMpnnInput
from ..proteinmpnn.model import ProteinMpnnOutput as MembraneMpnnOutput
from ..proteinmpnn.model import ProteinMpnnSamplingOutput as MembraneMpnnSamplingOutput
from ..proteinmpnn.model import ProteinMpnnSequenceModel
from .config import MembraneMpnnConfig


class MembraneMpnnModel(ProteinMpnnSequenceModel):
    r"""
    Design and score protein sequences with MembraneMPNN.

    Accepts [`MembraneMpnnInput`][ofoldx.models.proteinmpnn.model.ProteinMpnnInput] and returns
    [`MembraneMpnnOutput`][ofoldx.models.proteinmpnn.model.ProteinMpnnOutput].

    Args:
        config: Model architecture and inference configuration.

    Notes:
        Per-residue labels are ``0`` for exposed or other, ``1`` for interface, and ``2`` for buried.
        Global labels are ``0`` for soluble and ``1`` for transmembrane. Both modes use the same three-class model.

    Examples:
        >>> import torch
        >>> from ofoldx.data.tokenization import TOKEN_INDEX
        >>> from ofoldx.models.membranempnn import MembraneMpnnConfig, MembraneMpnnInput, MembraneMpnnModel
        >>> config = MembraneMpnnConfig(
        ...     hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1, num_neighbors=2, label_mode="per_residue"
        ... )
        >>> model = MembraneMpnnModel(config).eval().set_backend("eager")
        >>> rows = torch.arange(2).unsqueeze(0)
        >>> mask = torch.ones_like(rows, dtype=torch.bool)
        >>> backbone = torch.arange(24, dtype=torch.float32).reshape(1, 2, 4, 3)
        >>> input = MembraneMpnnInput(
        ...     backbone_coordinates=backbone, sequence_tokens=torch.tensor([[TOKEN_INDEX["A"], TOKEN_INDEX["G"]]]),
        ...     residue_mask=mask, residue_index=rows, chain_index=torch.zeros_like(rows), design_mask=mask,
        ...     component_index=rows, tied_group_ids=rows, membrane_labels=torch.tensor([[0, 2]]), batch_size=[],
        ... )
        >>> with torch.inference_mode():
        ...     output = model.score(input)
        >>> output.logits.shape
        torch.Size([1, 2, 72])
    """

    config_class = MembraneMpnnConfig
    config: MembraneMpnnConfig

    def __init__(self, config: MembraneMpnnConfig | None = None) -> None:
        super().__init__(config)

    @torch.inference_mode()
    def score(
        self,
        input: MembraneMpnnInput,
        *,
        use_sequence: bool = True,
        num_decoding_orders: int = 1,
        decoding_ranks: Tensor | None = None,
        coordinate_noise: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> MembraneMpnnOutput:
        r"""
        Score the observed sequence over one or more decoding orders.

        Args:
            input: One processed protein target.
            use_sequence: Whether evaluated residues use sequence context.
            num_decoding_orders: Number of decoding orders to evaluate.
            decoding_ranks: Optional ranks with shape ``(num_decoding_orders, num_residues)``.
            coordinate_noise: Standard deviation of Gaussian coordinate noise.
            generator: Random generator used for orders and coordinate noise.

        Returns:
            Vocabulary logits with shape ``(num_decoding_orders, num_residues, vocab_size)``
                and decoding ranks with shape ``(num_decoding_orders, num_residues)``.
        """
        operation = (
            self.autoregressive_probabilities if use_sequence else self.sequence_free_autoregressive_probabilities
        )
        return operation(
            input,
            num_decoding_orders=num_decoding_orders,
            decoding_ranks=decoding_ranks,
            coordinate_noise=coordinate_noise,
            generator=generator,
        )

    @torch.inference_mode()
    def sample(
        self,
        input: MembraneMpnnInput,
        *,
        num_samples: int = 1,
        temperature: float = 0.1,
        decoding_ranks: Tensor | None = None,
        coordinate_noise: float = 0.0,
        global_logit_bias: Tensor | None = None,
        global_omit_token_mask: Tensor | None = None,
        pssm_mixture: float = 0.0,
        pssm_log_odds_threshold: float | None = None,
        generator: torch.Generator | None = None,
    ) -> MembraneMpnnSamplingOutput:
        r"""
        Sample protein sequences under the processed design constraints.

        Args:
            input: One processed protein target.
            num_samples: Number of sequences to sample.
            temperature: Positive sampling temperature.
            decoding_ranks: Optional ranks with shape ``(num_samples, num_residues)``.
            coordinate_noise: Standard deviation of Gaussian coordinate noise.
            global_logit_bias: Optional bias with shape ``(vocab_size,)``.
            global_omit_token_mask: Optional exclusion mask with shape ``(vocab_size,)``.
            pssm_mixture: Weight of the per-residue PSSM probabilities.
            pssm_log_odds_threshold: Optional minimum accepted PSSM log odds.
            generator: Random generator used for orders, noise, and token sampling.

        Returns:
            Sampled token IDs, model log probabilities, sampling probabilities, and decoding ranks,
                each with a leading ``num_samples`` axis.

        Notes:
            The default omission mask excludes the unknown amino-acid token.
        """
        if global_omit_token_mask is None:
            global_omit_token_mask = torch.arange(len(TOKENS), device=input.residue_mask.device) == TOKEN_INDEX["X"]
        return super().sample(
            input,
            num_samples=num_samples,
            temperature=temperature,
            decoding_ranks=decoding_ranks,
            coordinate_noise=coordinate_noise,
            global_logit_bias=global_logit_bias,
            global_omit_token_mask=global_omit_token_mask,
            pssm_mixture=pssm_mixture,
            pssm_log_odds_threshold=pssm_log_odds_threshold,
            generator=generator,
        )

    @torch.inference_mode()
    def design(
        self,
        input: MembraneMpnnInput,
        *,
        num_candidates: int = 1,
        temperature: float = 0.1,
        coordinate_noise: float = 0.0,
        global_logit_bias: Tensor | None = None,
        global_omit_token_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> MembraneMpnnSamplingOutput:
        r"""
        Design protein sequence candidates.

        Args:
            input: One processed protein target.
            num_candidates: Number of sequence candidates to sample.
            temperature: Positive sampling temperature.
            coordinate_noise: Standard deviation of Gaussian coordinate noise.
            global_logit_bias: Optional bias with shape ``(vocab_size,)``.
            global_omit_token_mask: Optional exclusion mask with shape ``(vocab_size,)``.
            generator: Random generator used for orders, noise, and token sampling.

        Returns:
            Sequence samples in generation order.
        """
        return self.sample(
            input,
            num_samples=num_candidates,
            temperature=temperature,
            coordinate_noise=coordinate_noise,
            global_logit_bias=global_logit_bias,
            global_omit_token_mask=global_omit_token_mask,
            generator=generator,
        )

    def _initialize_node_embeddings(self) -> None:
        r"""Initialize embeddings of the membrane labels."""
        hidden_size = self.config.hidden_size
        self.node_embedding = nn.Linear(3, hidden_size, bias=False)
        self.node_norm = LayerNorm(hidden_size)
        self.node_projection = nn.Linear(hidden_size, hidden_size)

    def _initial_node_states(self, input: MembraneMpnnInput, edge_states: Tensor) -> Tensor:
        r"""Embed validated membrane labels as initial node states."""
        if input.membrane_labels is None:
            fail("value_invalid", RequestRef("membrane_labels", "None"))
        mode = self.config.label_mode
        if mode not in ("global", "per_residue"):
            fail("value_invalid", RequestRef("label_mode", str(mode)), reason="mode_required")
        labels = project_model_categories(
            input.membrane_labels,
            input.residue_mask,
            num_classes=2 if mode == "global" else self.node_embedding.in_features,
            feature="membrane labels",
        )
        if mode == "global":
            present = input.residue_mask.bool()
            low = torch.where(present, labels, 2).amin(dim=-1)
            high = torch.where(present, labels, -1).amax(dim=-1)
            uniform = (~present.any(dim=-1) | (low == high)).all()
            if torch.compiler.is_compiling():
                torch._assert_async(uniform, "global membrane labels must be uniform")
            elif not bool(uniform):
                fail("value_invalid", RequestRef("membrane_labels", "global labels must be uniform"))
        labels = F.one_hot(labels, num_classes=self.node_embedding.in_features)
        labels = labels.to(dtype=self.node_embedding.weight.dtype)
        return self.node_projection(self.node_norm(self.node_embedding(labels)))

    @staticmethod
    def _repeat_input(input: MembraneMpnnInput, num_repeats: int) -> MembraneMpnnInput:
        r"""Repeat one single-target input across ``num_repeats`` evaluation rows."""
        repeated = ProteinMpnnSequenceModel._repeat_input(input, num_repeats)
        if repeated.tied_weights is None:
            repeated.tied_weights = torch.ones_like(repeated.residue_mask, dtype=repeated.backbone_coordinates.dtype)
        return repeated
