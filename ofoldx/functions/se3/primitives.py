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

r"""Shared SE(3) equivariant representation primitives."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ...data.graph import Graph
from ..equivariant import clebsch_gordan, spherical_harmonics_up_to
from ..reduction import grouped_softmax, indexed_sum


def degree_to_dim(degree: int) -> int:
    r"""Return the feature dimension ``2 * degree + 1`` of an irreducible representation."""
    return 2 * degree + 1


def get_basis(
    relative_positions: Tensor,
    max_degree: int = 4,
    compute_gradients: bool = False,
    use_pad_trick: bool = False,
    amp: bool = False,
    *,
    backend: str = "auto",
) -> dict[str, Tensor]:
    r"""Build pairwise equivariant bases for edge displacement vectors."""
    with torch.autograd.set_grad_enabled(compute_gradients):
        harmonics = spherical_harmonics_up_to(relative_positions, 2 * max_degree, backend=backend)
        blocks = harmonics.split([degree_to_dim(degree) for degree in range(2 * max_degree + 1)], dim=-1)
        basis: dict[str, Tensor] = {}
        for degree_in in range(max_degree + 1):
            for degree_out in range(max_degree + 1):
                key = f"{degree_in},{degree_out}"
                basis_components = []
                for degree in range(abs(degree_in - degree_out), degree_in + degree_out + 1):
                    coefficient = (
                        clebsch_gordan(
                            degree,
                            degree_in,
                            degree_out,
                            device=relative_positions.device,
                            dtype=relative_positions.dtype,
                            backend=backend,
                        )
                        .permute(2, 1, 0)
                        .contiguous()
                    )
                    basis_components.append(torch.einsum("n f, k l f -> n l k", blocks[degree], coefficient))
                basis[key] = torch.stack(basis_components, 2)
                if amp:
                    basis[key] = basis[key].to(dtype=torch.get_autocast_dtype(relative_positions.device.type))
                if use_pad_trick:
                    basis[key] = F.pad(basis[key], (0, 1))
        return basis


def update_basis_with_fused(
    basis: dict[str, Tensor], max_degree: int, use_pad_trick: bool, fully_fused: bool
) -> dict[str, Tensor]:
    r"""Add fused basis views used by partially or fully fused convolutions."""
    num_edges = basis["0,0"].shape[0]
    device = basis["0,0"].device
    dtype = basis["0,0"].dtype
    total_size = sum(degree_to_dim(degree) for degree in range(max_degree + 1))

    for degree_out in range(max_degree + 1):
        num_basis_components = sum(degree_to_dim(min(degree, degree_out)) for degree in range(max_degree + 1))
        fused_basis = torch.zeros(
            num_edges,
            total_size,
            num_basis_components,
            degree_to_dim(degree_out) + int(use_pad_trick),
            device=device,
            dtype=dtype,
        )
        degree_offset, component_offset = 0, 0
        for degree_in in range(max_degree + 1):
            fused_basis[
                :,
                degree_offset : degree_offset + degree_to_dim(degree_in),
                component_offset : component_offset + degree_to_dim(min(degree_out, degree_in)),
                : degree_to_dim(degree_out),
            ] = basis[f"{degree_in},{degree_out}"][:, :, :, : degree_to_dim(degree_out)]
            degree_offset += degree_to_dim(degree_in)
            component_offset += degree_to_dim(min(degree_out, degree_in))
        basis[f"out{degree_out}_fused"] = fused_basis

    for degree_in in range(max_degree + 1):
        num_basis_components = sum(degree_to_dim(min(degree, degree_in)) for degree in range(max_degree + 1))
        fused_basis = torch.zeros(
            num_edges, degree_to_dim(degree_in), num_basis_components, total_size, device=device, dtype=dtype
        )
        degree_offset, component_offset = 0, 0
        for degree_out in range(max_degree + 1):
            fused_basis[
                :,
                :,
                component_offset : component_offset + degree_to_dim(min(degree_out, degree_in)),
                degree_offset : degree_offset + degree_to_dim(degree_out),
            ] = basis[f"{degree_in},{degree_out}"][:, :, :, : degree_to_dim(degree_out)]
            degree_offset += degree_to_dim(degree_out)
            component_offset += degree_to_dim(min(degree_out, degree_in))
        basis[f"in{degree_in}_fused"] = fused_basis

    if fully_fused:
        num_basis_components = sum(
            sum(degree_to_dim(min(degree_in, degree_out)) for degree_in in range(max_degree + 1))
            for degree_out in range(max_degree + 1)
        )
        fused_basis = torch.zeros(num_edges, total_size, num_basis_components, total_size, device=device, dtype=dtype)
        degree_offset, component_offset = 0, 0
        for degree_out in range(max_degree + 1):
            output_basis = basis[f"out{degree_out}_fused"]
            fused_basis[
                :,
                :,
                component_offset : component_offset + output_basis.shape[2],
                degree_offset : degree_offset + degree_to_dim(degree_out),
            ] = output_basis[:, :, :, : degree_to_dim(degree_out)]
            component_offset += output_basis.shape[2]
            degree_offset += degree_to_dim(degree_out)
        basis["fully_fused"] = fused_basis

    del basis["0,0"]
    return basis


def unfuse_features(features: Tensor, degrees: list[int]) -> dict[str, Tensor]:
    r"""Split a fused last dimension into per-degree feature dictionaries."""
    return dict(zip(map(str, degrees), features.split([degree_to_dim(degree) for degree in degrees], dim=-1)))


def split_attention_heads(features: dict[str, Tensor], degrees: list[int], num_attention_heads: int) -> Tensor:
    r"""Concatenate per-degree features in attention-head layout."""
    return torch.cat(
        [features[str(degree)].flatten(-2).unflatten(-1, (num_attention_heads, -1)) for degree in degrees],
        dim=-1,
    )


def populate_edge_features(
    relative_positions: Tensor, edge_features: dict[str, Tensor] | None = None
) -> dict[str, Tensor]:
    r"""Append edge lengths to scalar edge features."""
    features = edge_features.copy() if edge_features else {}
    lengths = relative_positions.norm(dim=-1, keepdim=True).unsqueeze(-1)
    features["0"] = torch.cat((features["0"], lengths), dim=1) if "0" in features else lengths
    return features


def copy_e_sum(graph: Graph, edge_features: Tensor) -> Tensor:
    r"""Sum incoming edge features per node, accumulating FP16 and BF16 inputs in FP32."""
    return _sum_incoming(graph, edge_features).to(edge_features.dtype)


def copy_e_mean(graph: Graph, edge_features: Tensor) -> Tensor:
    r"""Average incoming edge features per node before rounding to the input dtype."""
    output = _sum_incoming(graph, edge_features)
    counts = torch.bincount(graph.dst, minlength=graph.num_nodes).clamp_min(1)
    mean = output / counts.reshape((-1,) + (1,) * (output.ndim - 1))
    return mean.to(edge_features.dtype) if edge_features.is_floating_point() else mean


def edge_softmax(graph: Graph, scores: Tensor) -> Tensor:
    r"""Normalize edge scores over edges sharing the same destination."""
    return grouped_softmax(scores, graph.dst, graph.num_nodes, backend="eager")


def e_dot_v(graph: Graph, key: Tensor, query: Tensor) -> Tensor:
    return (key * query[graph.dst]).sum(-1, keepdim=True)


def _sum_incoming(graph: Graph, edge_features: Tensor) -> Tensor:
    values = edge_features.float() if edge_features.dtype in (torch.float16, torch.bfloat16) else edge_features
    return indexed_sum(values, graph.dst, graph.num_nodes, backend="eager")
