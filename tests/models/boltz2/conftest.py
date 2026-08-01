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

r"""Shared Boltz-2 test fixtures."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ofoldx.data.structure import Structure, StructureArrays
from ofoldx.provenance import Basis, Resolution, state
from ofoldx.templates import Template, TemplateAlignment, chain_coordinates


@pytest.fixture
def boltz2_config():
    from ofoldx.models.boltz2 import Boltz2Config

    def make_config():
        return Boltz2Config(
            {
                "single_size": 8,
                "pair_size": 8,
                "atom_hidden_size": 8,
                "atom_pair_hidden_size": 4,
                "fourier_embedding_size": 8,
                "num_distogram_bins": 4,
                "num_recycles": 1,
                "input_embeddings": {"num_atom_encoder_blocks": 1, "num_atom_encoder_attention_heads": 1},
                "trunk": {
                    "num_pairformer_blocks": 1,
                    "num_pair_attention_heads": 1,
                    "num_msa_blocks": 1,
                    "msa_size": 8,
                    "msa_attention_head_size": 4,
                    "num_msa_attention_heads": 1,
                    "msa_outer_product_hidden_size": 4,
                    "msa_triangle_attention_head_size": 4,
                    "num_msa_triangle_attention_heads": 1,
                    "trunk_triangle_attention_head_size": 4,
                    "num_trunk_triangle_attention_heads": 1,
                    "trunk_pair_dropout": 0,
                    "msa_dropout": 0,
                    "msa_pair_dropout": 0,
                },
                "template": {
                    "hidden_size": 8,
                    "num_blocks": 1,
                    "num_distogram_bins": 4,
                    "triangle_attention_head_size": 4,
                    "num_triangle_attention_heads": 1,
                    "dropout": 0,
                },
                "denoiser": {
                    "atom_hidden_size": 8,
                    "atom_pair_hidden_size": 4,
                    "num_query_atoms": 4,
                    "num_key_atoms": 4,
                    "num_atom_encoder_blocks": 1,
                    "num_atom_decoder_blocks": 1,
                    "num_token_encoder_blocks": 1,
                    "num_atom_attention_heads": 1,
                    "num_token_encoder_attention_heads": 1,
                    "num_conditioning_transitions": 2,
                },
                "confidence": {
                    "num_pairformer_blocks": 1,
                    "num_pair_attention_heads": 1,
                    "triangle_attention_head_size": 4,
                    "num_triangle_attention_heads": 1,
                    "num_distogram_bins": 4,
                    "num_plddt_bins": 4,
                    "num_pae_bins": 4,
                    "num_pde_bins": 4,
                    "pair_dropout": 0,
                },
            }
        )

    return make_config


@pytest.fixture
def template() -> Callable[..., Template]:
    r"""``template(structure, "A", (target_instance, ((0, 0), (1, 1))), ...)``: a template of chain ``A`` of
    ``structure`` (author chains named as the instances), aligned to entity ``P``.
    """

    def make(structure: Structure, chain: str, *alignments: tuple[str | None, tuple]) -> Template:
        arrays = structure.build()
        arrays.columns["instance_author_chain"][:] = structure.system.instance_symbol
        arrays.columns["instance_author_chain_state"][:] = state(Resolution.KNOWN, Basis.DECLARED)
        symbols = {**arrays.symbols, "chain": tuple(structure.system.symbols()["instance"])}
        source = Structure.from_arrays(structure.system, StructureArrays(symbols, arrays.columns))
        return Template(
            chain_coordinates(source, [chain]),
            tuple(TemplateAlignment("P", target, chain, pairs) for target, pairs in alignments),
        )

    return make
