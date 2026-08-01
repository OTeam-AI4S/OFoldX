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

from __future__ import annotations

import pytest
import torch
from danling.runners.compile import Compiler
from danling.runners.config import CompileConfig

from ofoldx.modules.pairformer import (
    LineDropoutPairformerBlock,
    PairformerBlock,
    PairformerStack,
    PostNormLineDropoutPairformerBlock,
)


@pytest.fixture
def pairformer_kwargs() -> dict:
    return {
        "single_size": 8,
        "pair_size": 4,
        "triangle_multiplication_hidden_size": 4,
        "triangle_attention_head_size": 2,
        "num_triangle_attention_heads": 2,
        "num_pair_attention_heads": 2,
        "dropout": 0.25,
        "backend": "eager",
    }


class TestPairformerBlock:
    @pytest.mark.parametrize(
        "block_type",
        [PairformerBlock, LineDropoutPairformerBlock, PostNormLineDropoutPairformerBlock],
    )
    def test_variants_shapes_and_gradients(self, block_type: type[PairformerBlock], pairformer_kwargs: dict) -> None:
        single = torch.randn(1, 3, 8, requires_grad=True)
        pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        mask = torch.tensor([[[True, True, False], [True, True, False], [False, False, False]]])

        out_single, out_pair = block_type(**pairformer_kwargs)(single, pair, pair_mask=mask)
        assert out_single.shape == single.shape and out_pair.shape == pair.shape
        grads = torch.autograd.grad(out_single.sum() + out_pair.sum(), (single, pair))
        assert all(torch.isfinite(g).all() for g in grads)


class TestPairformerStack:
    def test_invalid_checkpoint_group(self, pairformer_kwargs: dict) -> None:
        with pytest.raises(ValueError, match="checkpoint_group_size must be positive"):
            PairformerStack(checkpoint_group_size=0, **pairformer_kwargs)

    @pytest.mark.parametrize(("num_blocks", "compiled"), [(0, False), (2, False), (5, False), (5, True)])
    def test_grouped_checkpoint_and_compile(
        self, num_blocks: int, compiled: bool, pairformer_kwargs: dict, enable_checkpointing
    ) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        reference = PairformerStack(num_blocks=num_blocks, **pairformer_kwargs).to(device)
        grouped = PairformerStack(num_blocks=num_blocks, checkpoint_group_size=4, **pairformer_kwargs).to(device)
        grouped.load_state_dict(reference.state_dict(), strict=True)

        if compiled:
            compiler = Compiler(
                CompileConfig({"enabled": True, "backend": "aot_eager", "fullgraph": True, "optimize_ddp": None})
            )
            for module in (reference, grouped):
                for region in module.local_compilation_region_groups():
                    compiler.compile_modules(region)

        single = torch.randn(1, 4, 8, device=device)
        pair = torch.randn(1, 4, 4, 4, device=device)
        pair_mask = torch.ones(1, 4, 4, dtype=torch.bool, device=device)
        pair_mask[..., -1] = False

        results = []
        for module in (reference, grouped):
            enable_checkpointing(module)
            s_in = single.detach().clone().requires_grad_()
            p_in = pair.detach().clone().requires_grad_()
            torch.manual_seed(1016)
            outputs = module(s_in, p_in, pair_mask)
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
            (outputs[0].square().sum() + outputs[1].square().sum()).backward()
            torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
            if cuda_rng is not None:
                torch.testing.assert_close(torch.cuda.get_rng_state(device), cuda_rng, rtol=0, atol=0)
            results.append(
                (
                    (outputs[0].detach(), outputs[1].detach()),
                    s_in.grad,
                    p_in.grad,
                    tuple(p.grad for p in module.parameters()),
                )
            )
        torch.testing.assert_close(results[1], results[0])
