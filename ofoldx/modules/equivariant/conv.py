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

r"""Tensor-product graph convolution layers."""

from __future__ import annotations

import torch
from multimolecule.graph import scatter
from torch import Tensor, nn
from torch.nn import functional as F

from .irreps import Irreps
from .tensor_product import (
    BatchNorm,
    FasterTensorProduct,
    FullyConnectedTensorProduct,
    Linear,
    TensorProduct,
    _edge_weight_network,
    _scatter_tensor_product_groups,
)


class TensorProductConvLayer(nn.Module):
    r"""Equivariant tensor-product graph convolution layer."""

    def __init__(
        self,
        in_irreps,
        sh_irreps,
        out_irreps,
        edge_size: int,
        residual: bool = True,
        batch_norm: bool = True,
        dropout: float = 0.0,
        hidden_size: int | None = None,
        faster: bool = False,
        num_edge_groups: int = 1,
        num_edge_weight_layers: int = 2,
        activation: str = "relu",
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        self.in_irreps = in_irreps
        self.out_irreps = out_irreps
        self.sh_irreps = sh_irreps
        self.residual = residual
        self.num_edge_groups = num_edge_groups
        self.output_size = Irreps(out_irreps).dim
        self.depthwise = depthwise
        self.tp: TensorProduct | FasterTensorProduct
        self.fc: nn.Sequential | nn.ModuleList
        if hidden_size is None:
            hidden_size = edge_size
        if depthwise:
            in_ir = Irreps(in_irreps)
            sh_ir = Irreps(sh_irreps)
            out_ir = Irreps(out_irreps)
            irreps_mid: list[tuple[int, object]] = []
            instructions: list[tuple] = []
            for i, (mul, ir_in) in enumerate(in_ir):
                for j, (_, ir_edge) in enumerate(sh_ir):
                    for ir_out in ir_in * ir_edge:
                        if ir_out in out_ir:
                            k = len(irreps_mid)
                            irreps_mid.append((mul, ir_out))
                            instructions.append((i, j, k, "uvu", True))
            mid = Irreps(irreps_mid)
            mid, p, _ = mid.sort()
            instructions = [(i1, i2, p[i3], mode, train) for i1, i2, i3, mode, train in instructions]
            self.tp = TensorProduct(in_ir, sh_ir, mid, instructions, shared_weights=False, internal_weights=False)
            self.output_projection = Linear(
                irreps_in=mid.simplify(), irreps_out=out_ir, internal_weights=True, shared_weights=True
            )
        elif faster:
            self.tp = FasterTensorProduct(in_irreps, sh_irreps, out_irreps)
        else:
            self.tp = FullyConnectedTensorProduct(in_irreps, sh_irreps, out_irreps, shared_weights=False)
        if num_edge_groups == 1:
            self.fc = _edge_weight_network(
                edge_size, hidden_size, self.tp.weight_numel, num_edge_weight_layers, dropout, activation
            )
        else:
            self.fc = nn.ModuleList(
                [
                    _edge_weight_network(
                        edge_size, hidden_size, self.tp.weight_numel, num_edge_weight_layers, dropout, activation
                    )
                    for _ in range(num_edge_groups)
                ]
            )
        self.batch_norm = BatchNorm(out_irreps) if batch_norm else None

    def forward(
        self,
        node_attr: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor | list[Tensor],
        edge_sh: Tensor,
        out_nodes: int | None = None,
        reduce: str = "mean",
        edge_weight: float | Tensor = 1.0,
    ) -> Tensor:
        num_output_nodes = node_attr.shape[0] if out_nodes is None else out_nodes

        if self.num_edge_groups == 1:
            assert isinstance(edge_attr, Tensor), "single edge-group convolution requires a tensor edge_attr"
            scatter_index, gather_index = edge_index
            path_weights = self.fc(edge_attr).to(node_attr)
            weight = edge_weight.to(node_attr) if isinstance(edge_weight, Tensor) else edge_weight
            projected = self.tp(node_attr[gather_index], edge_sh, path_weights * weight)
            out = scatter(projected, scatter_index, dim=0, dim_size=num_output_nodes, reduce=reduce)
        else:
            assert isinstance(edge_attr, list), "multigroup convolution requires a list of edge groups"
            out = _scatter_tensor_product_groups(
                self.tp, self.fc, node_attr, edge_index, edge_attr, edge_sh, num_output_nodes, reduce, edge_weight
            )
        if self.depthwise:
            out = self.output_projection(out)
        if self.batch_norm is not None:
            # Training mutates the running statistics. Evaluation is a pure conditional on the edge count.
            has_edges = edge_index.shape[1] != 0
            if self.batch_norm.training:
                out = self.batch_norm(out) if has_edges else torch.zeros_like(out)
            else:
                dtype = torch.promote_types(out.dtype, self.batch_norm.running_var.dtype)
                out = torch.cond(has_edges, self.batch_norm, lambda x: torch.zeros_like(x, dtype=dtype), (out,))
        if self.residual:
            padded = F.pad(node_attr, (0, out.shape[-1] - node_attr.shape[-1]))
            out = out + padded
        return out.to(node_attr.dtype)


class ChunkedTensorProductConvLayer(nn.Module):
    r"""Tensor-product graph convolution evaluated in bounded edge chunks."""

    def __init__(
        self,
        in_irreps,
        sh_irreps,
        out_irreps,
        edge_size: int,
        residual: bool = True,
        batch_norm: bool = True,
        dropout: float = 0.0,
        hidden_size: int | None = None,
    ) -> None:
        super().__init__()
        self.in_irreps = in_irreps
        self.out_irreps = out_irreps
        self.sh_irreps = sh_irreps
        self.residual = residual
        if hidden_size is None:
            hidden_size = edge_size
        self.tp = FullyConnectedTensorProduct(in_irreps, sh_irreps, out_irreps, shared_weights=False)
        self.fc = _edge_weight_network(edge_size, hidden_size, self.tp.weight_numel, num_layers=2, dropout=dropout)
        self.batch_norm = BatchNorm(out_irreps) if batch_norm else None

    def forward(
        self,
        node_attr: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        edge_sh: Tensor,
        out_nodes: int | None = None,
        reduce: str = "mean",
        edge_weight: float | Tensor = 1.0,
    ) -> Tensor:
        num_output_nodes = node_attr.shape[0] if out_nodes is None else out_nodes
        num_edges = edge_attr.shape[0]
        if num_edges == 0:
            out = node_attr.new_zeros(num_output_nodes, self.tp.irreps_out.dim)
        else:
            edge_chunk_size = 100_000
            num_chunks = (num_edges + edge_chunk_size - 1) // edge_chunk_size
            out = _scatter_tensor_product_groups(
                self.tp,
                self.fc,
                node_attr,
                edge_index,
                edge_attr.tensor_split(num_chunks),
                edge_sh,
                num_output_nodes,
                reduce,
                edge_weight,
            )
        if self.residual:
            padded = F.pad(node_attr, (0, out.shape[-1] - node_attr.shape[-1]))
            out = out + padded
        if self.batch_norm is not None:
            out = self.batch_norm(out)
        return out.to(node_attr.dtype)
