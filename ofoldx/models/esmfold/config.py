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

r"""Configuration for ESMFold v1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from chanfig import Config

from ...errors import RequestRef, fail


class EsmFoldEsm2Config(Config):
    r"""
    Configure the ESM-2 language-model stem.

    Attributes:
        num_layers: Number of Transformer layers.
        hidden_size: Hidden width of the language model.
        num_attention_heads: Number of self-attention heads per layer.
        intermediate_size: Width of the feed-forward hidden layer.
        token_dropout: Whether to apply ESM-2's masked-token dropout rule.
        layer_norm_eps: Epsilon used by layer normalization.
        hidden_dropout: Dropout probability on hidden states.
        attention_dropout: Dropout probability on attention weights.
        max_position_embeddings: Maximum supported language-model token length, including the
            ``<cls>`` and ``<eos>`` boundaries.
        rope_theta: Rotary-position-embedding frequency base.
        token_dropout_ratio: Training masked-token ratio used to rescale unmasked embeddings.
    """

    num_layers: int = 36
    hidden_size: int = 2560
    num_attention_heads: int = 40
    intermediate_size: int = 10240
    token_dropout: bool = True
    layer_norm_eps: float = 1.0e-5
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    max_position_embeddings: int = 1026
    rope_theta: float = 10000.0
    token_dropout_ratio: float = 0.12

    def validate(self) -> None:
        super().validate()
        if self.num_layers < 1:
            fail(
                "value_invalid",
                RequestRef("esm.num_layers", str(self.num_layers)),
                minimum=1,
            )
        if self.hidden_size < 1:
            fail("value_invalid", RequestRef("esm.hidden_size", str(self.hidden_size)), minimum=1)
        if self.num_attention_heads < 1 or self.hidden_size % self.num_attention_heads != 0:
            fail(
                "value_invalid",
                RequestRef("esm.num_attention_heads", str(self.num_attention_heads)),
                reason="hidden width must be divisible by the attention-head count",
            )
        if self.intermediate_size < 1:
            fail("value_invalid", RequestRef("esm.intermediate_size", str(self.intermediate_size)), minimum=1)
        if self.max_position_embeddings < 1:
            fail(
                "value_invalid",
                RequestRef("esm.max_position_embeddings", str(self.max_position_embeddings)),
                minimum=1,
            )
        if self.rope_theta <= 0:
            fail("value_invalid", RequestRef("esm.rope_theta", str(self.rope_theta)))
        if not 0.0 <= self.token_dropout_ratio < 1.0:
            fail("value_invalid", RequestRef("esm.token_dropout_ratio", str(self.token_dropout_ratio)))
        for name in ("layer_norm_eps", "hidden_dropout", "attention_dropout"):
            value = float(getattr(self, name))
            if name == "layer_norm_eps":
                if value <= 0:
                    fail("value_invalid", RequestRef(f"esm.{name}", str(value)))
            elif not 0.0 <= value < 1.0:
                fail("value_invalid", RequestRef(f"esm.{name}", str(value)))


class EsmFoldStructureModuleConfig(Config):
    r"""
    Configure the invariant-point-attention structure module.

    Attributes:
        single_size: Width of single representations.
        pair_size: Width of pair representations.
        ipa_head_size: Per-head scalar channel width in invariant point attention.
        torsion_angle_hidden_size: Width of the torsion-angle residual network.
        num_attention_heads: Number of invariant-point-attention heads.
        num_qk_points: Number of point-attention query/key points per head.
        num_v_points: Number of point-attention value points per head.
        dropout: Dropout probability in structure-module blocks.
        num_blocks: Number of structure-module iterations.
        num_transition_blocks: Number of transition layers per structure block.
        num_resnet_blocks: Number of torsion-angle residual blocks.
        num_angles: Number of predicted torsion angles per residue.
        trans_scale_factor: Scale applied to predicted backbone translations.
        epsilon: Numerical epsilon for geometric normalization.
        inf: Masking value used in attention.
    """

    single_size: int = 384
    pair_size: int = 128
    ipa_head_size: int = 16
    torsion_angle_hidden_size: int = 128
    num_attention_heads: int = 12
    num_qk_points: int = 4
    num_v_points: int = 8
    dropout: float = 0.1
    num_blocks: int = 8
    num_transition_blocks: int = 1
    num_resnet_blocks: int = 2
    num_angles: int = 7
    trans_scale_factor: float = 10.0
    epsilon: float = 1.0e-8
    inf: float = 1.0e5

    def validate(self) -> None:
        super().validate()
        for name in (
            "single_size",
            "pair_size",
            "ipa_head_size",
            "torsion_angle_hidden_size",
            "num_attention_heads",
            "num_qk_points",
            "num_v_points",
            "num_blocks",
        ):
            if getattr(self, name) < 1:
                fail("value_invalid", RequestRef(f"trunk.structure_module.{name}", str(getattr(self, name))), minimum=1)
        if self.num_transition_blocks < 0 or self.num_resnet_blocks < 1:
            fail("value_invalid", RequestRef("trunk.structure_module", str(dict(self))))
        if self.num_angles != 7:
            fail(
                "value_invalid",
                RequestRef("trunk.structure_module.num_angles", str(self.num_angles)),
                expected=7,
            )
        if self.trans_scale_factor <= 0 or self.epsilon <= 0 or self.inf <= 0:
            fail("value_invalid", RequestRef("trunk.structure_module", str(dict(self))))
        if not 0.0 <= self.dropout < 1.0:
            fail(
                "value_invalid",
                RequestRef("trunk.structure_module.dropout", str(self.dropout)),
            )


class EsmFoldFoldingTrunkConfig(Config):
    r"""
    Configure the ESMFold folding trunk.

    Attributes:
        num_blocks: Number of triangular self-attention trunk blocks.
        single_size: Width of the sequence (single) representation.
        pair_size: Width of the pair representation.
        sequence_attention_head_size: Width of each sequence-attention head.
        triangle_attention_head_size: Width of each triangle-attention head.
        num_position_bins: Number of relative-position embedding bins on each side.
        dropout: Dropout probability inside trunk blocks.
        num_passes: Total number of folding passes used when no explicit recycling count is
            given. An explicit ``num_recycles`` instead runs one initial pass plus that many
            recycles.
        chunk_size: Optional chunk size for axial attention.
        num_recycle_bins: Number of geometric recycle-distogram bins.
        recycle_min_distance: First recycle-distogram bin edge in angstroms.
        recycle_max_distance: Last recycle-distogram bin edge in angstroms.
        structure_module: Structure-module configuration.
    """

    num_blocks: int = 48
    single_size: int = 1024
    pair_size: int = 128
    sequence_attention_head_size: int = 32
    triangle_attention_head_size: int = 32
    num_position_bins: int = 32
    dropout: float = 0.0
    num_passes: int = 4
    chunk_size: int | None = None
    num_recycle_bins: int = 15
    recycle_min_distance: float = 3.375
    recycle_max_distance: float = 21.375
    structure_module: EsmFoldStructureModuleConfig = EsmFoldStructureModuleConfig()

    def validate(self) -> None:
        super().validate()
        self.structure_module.validate()
        if self.num_blocks < 1:
            fail("value_invalid", RequestRef("trunk.num_blocks", str(self.num_blocks)), minimum=1)
        if self.single_size < 1 or self.sequence_attention_head_size < 1:
            fail("value_invalid", RequestRef("trunk.single_size", str(self.single_size)))
        if self.single_size % self.sequence_attention_head_size != 0:
            fail(
                "value_invalid",
                RequestRef("trunk.single_size", str(self.single_size)),
                reason="single_size must be divisible by sequence_attention_head_size",
            )
        if self.pair_size < 1 or self.triangle_attention_head_size < 1:
            fail("value_invalid", RequestRef("trunk.pair_size", str(self.pair_size)))
        if self.pair_size % self.triangle_attention_head_size != 0 or self.pair_size % 2 != 0:
            fail(
                "value_invalid",
                RequestRef("trunk.pair_size", str(self.pair_size)),
                reason="pair_size must be even and divisible by triangle_attention_head_size",
            )
        if self.num_position_bins < 1:
            fail("value_invalid", RequestRef("trunk.num_position_bins", str(self.num_position_bins)), minimum=1)
        if self.num_passes < 1:
            fail("value_invalid", RequestRef("trunk.num_passes", str(self.num_passes)), minimum=1)
        if self.num_recycle_bins < 2:
            fail("value_invalid", RequestRef("trunk.num_recycle_bins", str(self.num_recycle_bins)), minimum=2)
        if self.recycle_max_distance <= self.recycle_min_distance:
            fail(
                "value_invalid",
                RequestRef("trunk.recycle_max_distance", str(self.recycle_max_distance)),
                reason="recycle_max_distance must exceed recycle_min_distance",
            )
        if self.chunk_size is not None and self.chunk_size < 1:
            fail("value_invalid", RequestRef("trunk.chunk_size", str(self.chunk_size)), minimum=1)
        if not 0.0 <= self.dropout < 0.4:
            fail("value_invalid", RequestRef("trunk.dropout", str(self.dropout)))


class EsmFoldConfig(Config):
    r"""
    Configure the [`EsmFoldModel`][ofoldx.models.esmfold.EsmFoldModel] graph.

    Attributes:
        trunk: Folding trunk and structure-module configuration.
        esm: ESM-2 language-model stem configuration.
        plddt_head_hidden_size: Hidden width of the pLDDT head.
        bypass_lm: Whether to skip the language model and use zero representations. A bypassed
            model omits the ESM-2 stem module and its parameters from state and initialization.
        embed_aa: Whether to embed amino-acid identities in the trunk sequence state.
        use_esm_attn_map: Whether language-model attention maps are folded into the initial pair
            representation through ``esm_z_projection``.
        esm_ablate_pairwise: Whether to zero language-model pairwise features.
        esm_ablate_sequence: Whether to zero language-model sequence features.
        num_distogram_bins: Number of distogram, PAE, and TM bins.
        num_plddt_bins: Number of pLDDT bins.
        max_bin: Upper bound of the PAE and TM distance-bin grid in angstroms.

    Examples:
        >>> from ofoldx.models.esmfold import EsmFoldConfig
        >>> config = EsmFoldConfig(num_distogram_bins=32)
        >>> config.num_distogram_bins
        32
    """

    trunk: EsmFoldFoldingTrunkConfig = EsmFoldFoldingTrunkConfig()
    esm: EsmFoldEsm2Config = EsmFoldEsm2Config()
    plddt_head_hidden_size: int = 128
    bypass_lm: bool = False
    embed_aa: bool = True
    use_esm_attn_map: bool = False
    esm_ablate_pairwise: bool = False
    esm_ablate_sequence: bool = False
    num_distogram_bins: int = 64
    num_plddt_bins: int = 50
    max_bin: int = 31

    def validate(self) -> None:
        super().validate()
        self.esm.validate()
        self.trunk.validate()
        if self.bypass_lm and self.use_esm_attn_map:
            fail(
                "value_invalid",
                RequestRef("use_esm_attn_map", "True"),
                reason="language-model attention maps require the language-model stem",
            )
        if self.plddt_head_hidden_size < 1:
            fail("value_invalid", RequestRef("plddt_head_hidden_size", str(self.plddt_head_hidden_size)), minimum=1)
        if self.num_distogram_bins < 3:
            fail("value_invalid", RequestRef("num_distogram_bins", str(self.num_distogram_bins)), minimum=3)
        if self.num_plddt_bins < 2:
            fail("value_invalid", RequestRef("num_plddt_bins", str(self.num_plddt_bins)), minimum=2)
        if self.max_bin <= 0:
            fail("value_invalid", RequestRef("max_bin", str(self.max_bin)))


class EsmFoldProcessorConfig(Config):
    r"""
    Configure ESMFold input processing.

    Attributes:
        chain_linker: Linker inserted between chains when encoding a multi-chain sequence.
        residue_index_offset: Residue-index offset between chains.
        seed: Seed retained for processor reproducibility and provenance; ESMFold v1 consumes no
            reference conformers, so preparation does not embed missing references.
    """

    chain_linker: str = "G" * 25
    residue_index_offset: int = 512
    seed: int = 1016

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        for value in args:
            if isinstance(value, Mapping) and "chain_linker" in value:
                self._validate_chain_linker_type(value["chain_linker"])
        if "chain_linker" in kwargs:
            self._validate_chain_linker_type(kwargs["chain_linker"])
        super().__init__(*args, **kwargs)
        self.validate()

    @staticmethod
    def _validate_chain_linker_type(value: Any) -> None:
        if not isinstance(value, str):
            fail("value_invalid", RequestRef("chain_linker", type(value).__name__), expected="str")

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "chain_linker":
            self._validate_chain_linker_type(value)
        super().__setattr__(name, value)

    def validate(self) -> None:
        super().validate()
        if not isinstance(self.chain_linker, str):
            fail("value_invalid", RequestRef("chain_linker", type(self.chain_linker).__name__), expected="str")
        if self.residue_index_offset < 0:
            fail(
                "value_invalid",
                RequestRef("residue_index_offset", str(self.residue_index_offset)),
                minimum=0,
            )
        if self.seed < 0:
            fail("value_invalid", RequestRef("seed", str(self.seed)))
