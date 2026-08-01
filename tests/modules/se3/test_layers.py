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
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

from typing import Literal

import pytest
import torch

from ofoldx.data.graph import Graph
from ofoldx.modules.se3 import Fiber, Se3AttentionBlock, Se3FuseLevel, Se3Transformer
from ofoldx.modules.se3.layers import Se3TensorProductConvolution


class TestSe3TensorProductConvolution:
    @pytest.mark.parametrize("num_edges", [0, 4097, 65537], ids=["empty", "single-chunk", "partial-tail"])
    def test_double_precision(self, num_edges: int) -> None:
        module = Se3TensorProductConvolution(1, 1, 1, 1, False, Se3FuseLevel.PARTIAL).double().eval()
        features = torch.randn(num_edges, 1, 1, dtype=torch.float64)
        edges = torch.randn(num_edges, 1, dtype=torch.float64)
        basis = torch.randn(num_edges, 1, 1, 2, dtype=torch.float64)
        with torch.no_grad():
            expected = module(features, edges, None) * basis[..., 0]
            torch.testing.assert_close(module(features, edges, basis), expected)


class TestSe3AttentionBlock:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
    def test_many_incoming_edges(self, device: str, dtype: torch.dtype) -> None:
        fiber = Fiber({0: 1})
        block = Se3AttentionBlock(
            fiber, fiber, num_attention_heads=1, max_degree=0, fuse_level=Se3FuseLevel.NONE, norm=False
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            for parameter in block.parameters():
                parameter.zero_()
            radial = block.key_value_projection.pairwise_convolutions["0,0"].radial_profile
            radial.input_projection.weight[0, 0] = 1
            radial.intermediate_projections[0].weight[0, 0] = 1
            radial.output_projection.weight[0, 0] = 1
            block.output_projection.weights["0"][0, 0] = 1

        num_edges = 4096
        source = torch.arange(num_edges, device=device)
        positions = torch.ones(num_edges, 3, device=device, dtype=dtype)
        graph = Graph(source, torch.full_like(source, num_edges), num_edges + 1, positions)
        nodes = torch.linspace(0, 1, graph.num_nodes, device=device, dtype=dtype).view(-1, 1, 1).requires_grad_()
        edges = nodes.new_ones((num_edges, 1, 1))
        actual = block({"0": nodes}, {"0": edges}, graph, {})["0"][-1]
        expected = nodes[:-1].double().mean(dim=0).to(dtype)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, nodes), torch.autograd.grad(expected, nodes))


class TestSe3Transformer:
    def test_disabled_autocast(self) -> None:
        module = Se3Transformer(
            num_blocks=1, hidden_size=16, input_scalar_size=4, input_vector_size=1, edge_size=4, disable_autocast=True
        )
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        graph = Graph(torch.tensor([0, 1]), torch.tensor([1, 0]), 2, torch.randn(2, 3))
        inputs = [torch.randn(2, 4, 1), torch.randn(2, 1, 3), torch.randn(2, 4, 1)]
        reduced = [value.bfloat16() for value in inputs]
        expected = module(graph, *(value.float() for value in reduced))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = module(graph, *reduced)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("output_projection_type", ["linear", "convolution"])
    @pytest.mark.parametrize("output_vector_size", [0, 2], ids=["scalar-only", "scalar-vector"])
    def test_forward_and_output_fibers(
        self,
        output_projection_type: Literal["linear", "convolution"],
        output_vector_size: int,
    ) -> None:
        module = Se3Transformer(
            num_blocks=1,
            hidden_size=8,
            num_degrees=2,
            num_attention_heads=2,
            channel_reduction_factor=2,
            input_scalar_size=4,
            output_scalar_size=3,
            input_vector_size=2,
            output_vector_size=output_vector_size,
            edge_size=4,
            output_projection_type=output_projection_type,
        )
        graph = Graph(torch.tensor([0, 1]), torch.tensor([1, 0]), 2, torch.randn(2, 3))
        scalars = torch.randn(2, 4, 1, requires_grad=True)
        vectors = torch.randn(2, 2, 3, requires_grad=True)
        edges = torch.randn(2, 4, 1, requires_grad=True)

        output = module(graph, scalars, vectors, edges)
        expected = {"0": (2, 3, 1)}
        if output_vector_size:
            expected["1"] = (2, output_vector_size, 3)
        assert {degree: tensor.shape for degree, tensor in output.items()} == expected
        sum(tensor.sum() for tensor in output.values()).backward()
        assert scalars.grad is not None and torch.isfinite(scalars.grad).all()


class TestSe3Backend:
    def test_backend_propagation(self) -> None:
        module = Se3Transformer(
            num_blocks=1,
            hidden_size=4,
            num_degrees=2,
            num_attention_heads=1,
            channel_reduction_factor=1,
            input_scalar_size=4,
            output_scalar_size=2,
            input_vector_size=2,
            output_vector_size=2,
            edge_size=4,
            output_projection_type="convolution",
            backend="eager",
        )
        assert module.backend == "eager"
        assert module.blocks[0].backend == "eager"
        assert module.blocks[0].output_norm.backend == "eager"
        for norm in module.modules():
            if hasattr(norm, "backend"):
                assert norm.backend == "eager"
