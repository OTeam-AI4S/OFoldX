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

r"""Shared SE(3) equivariant layer modules."""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from itertools import product
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from ...data.graph import Graph
from ...functions.backend import resolve_config_backend
from ...functions.equivariant import weighted_tensor_product
from ...functions.se3.primitives import (
    copy_e_mean,
    copy_e_sum,
    degree_to_dim,
    e_dot_v,
    edge_softmax,
    get_basis,
    populate_edge_features,
    split_attention_heads,
    unfuse_features,
    update_basis_with_fused,
)
from ..feedforward import FeedForward
from ..init import lecun_normal_
from ..normalization import LayerNorm
from .fiber import Fiber, Se3FuseLevel


class RadialProfile(FeedForward):
    r"""Invariant radial MLP producing convolution weights from edge features."""

    def __init__(
        self,
        num_basis_components: int,
        input_channel_size: int,
        output_channel_size: int,
        edge_size: int = 1,
        hidden_size: int = 32,
        use_layer_norm: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__(
            input_size=edge_size,
            hidden_size=hidden_size,
            output_size=num_basis_components * input_channel_size * output_channel_size,
            num_hidden_layers=2,
            activation="relu",
            norm=partial(LayerNorm, backend=backend) if use_layer_norm else nn.Identity,
            output_bias=False,
        )


class Se3TensorProductConvolution(nn.Module):
    r"""Tensor-field-network convolution for fused or unfused degree blocks."""

    def __init__(
        self,
        num_basis_components: int,
        input_channel_size: int,
        output_channel_size: int,
        edge_size: int,
        use_layer_norm: bool,
        fuse_level: Se3FuseLevel,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.num_basis_components = num_basis_components
        self.output_channel_size = output_channel_size
        self.input_channel_size = input_channel_size
        self.fuse_level = fuse_level
        self.radial_profile = RadialProfile(
            num_basis_components=num_basis_components,
            input_channel_size=input_channel_size,
            output_channel_size=output_channel_size,
            edge_size=edge_size,
            use_layer_norm=use_layer_norm,
            backend=backend,
        )

    def forward(
        self,
        features: Tensor,
        invariant_edge_features: Tensor,
        basis: Tensor | None,
        *,
        edge_capacity: int | None = None,
    ) -> Tensor:
        num_edges = features.shape[0]
        chunk_size = 65536
        upper = num_edges if edge_capacity is None else edge_capacity
        torch._check(num_edges <= upper)
        if self.training or upper <= chunk_size:
            return self._convolve(features, invariant_edge_features, basis)

        for start in range(0, upper, chunk_size):
            edges = slice(start, start + chunk_size)
            chunk = self._convolve(
                features[edges], invariant_edge_features[edges], None if basis is None else basis[edges]
            )
            if start == 0:
                output = chunk.new_empty((num_edges, *chunk.shape[1:]))
            output[edges] = chunk
        return output

    def _convolve(self, features: Tensor, invariant_edge_features: Tensor, basis: Tensor | None) -> Tensor:
        weights = self.radial_profile(invariant_edge_features).reshape(
            features.shape[0], self.output_channel_size, self.input_channel_size * self.num_basis_components
        )
        if basis is None:
            return weights @ features
        basis = basis.reshape(features.shape[0], features.shape[-1], self.num_basis_components, basis.shape[-1])
        output = weighted_tensor_product(features, basis, weights, backend=self.backend)
        # A single degree has odd width. Even widths in unfused outputs include one padding column.
        if self.fuse_level != Se3FuseLevel.FULL and basis.shape[-1] % 2 == 0:
            return output[..., :-1]
        return output


class Se3GraphConvolution(nn.Module):
    r"""SE(3)-equivariant graph convolution mapping one fiber to another."""

    def __init__(
        self,
        fiber_in: Fiber,
        fiber_out: Fiber,
        fiber_edge: Fiber,
        pool: bool = True,
        use_layer_norm: bool = False,
        self_interaction: bool = False,
        sum_over_edge: bool = True,
        max_degree: int = 4,
        fuse_level: Se3FuseLevel = Se3FuseLevel.FULL,
        allow_fused_output: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.pool = pool
        self.fiber_in = fiber_in
        self.fiber_out = fiber_out
        self.self_interaction = self_interaction
        self.sum_over_edge = sum_over_edge
        self.max_degree = max_degree
        self.allow_fused_output = allow_fused_output

        input_sizes = {degree: channels + fiber_edge[degree] * (degree > 0) for degree, channels in fiber_in.items()}
        input_channel_sizes = set(input_sizes.values())
        output_channel_sizes = set(fiber_out.values())
        uniform_input_channels = len(input_channel_sizes) == 1
        uniform_output_channels = len(output_channel_sizes) == 1
        degrees_up_to_max = list(range(max_degree + 1))
        edge_size = fiber_edge[0] + 1

        if (
            fuse_level.value >= Se3FuseLevel.FULL.value
            and uniform_input_channels
            and fiber_in.degrees == degrees_up_to_max
            and uniform_output_channels
            and fiber_out.degrees == degrees_up_to_max
        ):
            self.used_fuse_level = Se3FuseLevel.FULL
            num_basis_components = sum(
                degree_to_dim(min(degree_in, degree_out))
                for degree_in, degree_out in product(degrees_up_to_max, degrees_up_to_max)
            )
            self.fused_convolution = Se3TensorProductConvolution(
                num_basis_components,
                next(iter(input_channel_sizes)),
                next(iter(output_channel_sizes)),
                edge_size=edge_size,
                use_layer_norm=use_layer_norm,
                fuse_level=self.used_fuse_level,
                backend=backend,
            )
        elif (
            fuse_level.value >= Se3FuseLevel.PARTIAL.value
            and uniform_input_channels
            and fiber_in.degrees == degrees_up_to_max
        ):
            self.used_fuse_level = Se3FuseLevel.PARTIAL
            self.output_convolutions = nn.ModuleDict()
            for degree_out, output_channel_size in fiber_out.items():
                num_basis_components = sum(degree_to_dim(min(degree_out, degree)) for degree in fiber_in.degrees)
                self.output_convolutions[str(degree_out)] = Se3TensorProductConvolution(
                    num_basis_components,
                    next(iter(input_channel_sizes)),
                    output_channel_size,
                    edge_size=edge_size,
                    use_layer_norm=use_layer_norm,
                    fuse_level=self.used_fuse_level,
                    backend=backend,
                )
        elif (
            fuse_level.value >= Se3FuseLevel.PARTIAL.value
            and uniform_output_channels
            and fiber_out.degrees == degrees_up_to_max
        ):
            self.used_fuse_level = Se3FuseLevel.PARTIAL
            self.input_convolutions = nn.ModuleDict()
            for degree_in, input_channel_size in input_sizes.items():
                num_basis_components = sum(degree_to_dim(min(degree_in, degree)) for degree in fiber_out.degrees)
                self.input_convolutions[str(degree_in)] = Se3TensorProductConvolution(
                    num_basis_components,
                    input_channel_size,
                    next(iter(output_channel_sizes)),
                    edge_size=edge_size,
                    use_layer_norm=use_layer_norm,
                    fuse_level=Se3FuseLevel.FULL,
                    backend=backend,
                )
        else:
            self.used_fuse_level = Se3FuseLevel.NONE
            self.pairwise_convolutions = nn.ModuleDict()
            for (degree_in, input_channel_size), (degree_out, output_channel_size) in product(
                input_sizes.items(), fiber_out.items()
            ):
                key = f"{degree_in},{degree_out}"
                num_basis_components = degree_to_dim(min(degree_in, degree_out))
                self.pairwise_convolutions[key] = Se3TensorProductConvolution(
                    num_basis_components,
                    input_channel_size,
                    output_channel_size,
                    edge_size=edge_size,
                    use_layer_norm=use_layer_norm,
                    fuse_level=self.used_fuse_level,
                    backend=backend,
                )

        if self_interaction:
            self.self_interaction_weights = nn.ParameterDict()
            for degree_out, output_channel_size in fiber_out.items():
                if fiber_in[degree_out]:
                    self.self_interaction_weights[str(degree_out)] = nn.Parameter(
                        torch.randn(output_channel_size, fiber_in[degree_out]) / np.sqrt(fiber_in[degree_out])
                    )

    def forward(
        self,
        node_features: dict[str, Tensor],
        edge_features: dict[str, Tensor],
        graph: Graph,
        basis: dict[str, Tensor],
    ):
        invariant_edge_features = edge_features["0"].squeeze(-1)
        source, destination = graph.src, graph.dst
        # Filtering a simple graph can hide the edge count from the compiler.
        # Use its proven bound for the loop only. Slices still cover real edges,
        # and graphs with parallel edges keep their actual count.
        edge_capacity = None
        if has_free_unbacked_symbols(source):
            bound = graph.num_nodes * graph.num_nodes
            if statically_known_true(source.shape[0] <= bound):
                edge_capacity = bound
        input_features = []
        for degree_in in self.fiber_in.degrees:
            source_features = node_features[str(degree_in)][source]
            if degree_in > 0 and str(degree_in) in edge_features:
                source_features = torch.cat([source_features, edge_features[str(degree_in)]], dim=1)
            input_features.append(source_features)

        if self.used_fuse_level == Se3FuseLevel.FULL:
            fused_input_features = torch.cat(input_features, dim=-1)
            output = self.fused_convolution(
                fused_input_features, invariant_edge_features, basis["fully_fused"], edge_capacity=edge_capacity
            )
            if self.allow_fused_output and not self.self_interaction and not self.pool:
                return output
            output = unfuse_features(output, self.fiber_out.degrees)
        elif self.used_fuse_level == Se3FuseLevel.PARTIAL and hasattr(self, "output_convolutions"):
            fused_input_features = torch.cat(input_features, dim=-1)
            output = {}
            for degree_out in self.fiber_out.degrees:
                output[str(degree_out)] = self.output_convolutions[str(degree_out)](
                    fused_input_features,
                    invariant_edge_features,
                    basis[f"out{degree_out}_fused"],
                    edge_capacity=edge_capacity,
                )
        elif self.used_fuse_level == Se3FuseLevel.PARTIAL and hasattr(self, "input_convolutions"):
            output = 0
            for degree_in, feature in zip(self.fiber_in.degrees, input_features):
                output = output + self.input_convolutions[str(degree_in)](
                    feature, invariant_edge_features, basis[f"in{degree_in}_fused"], edge_capacity=edge_capacity
                )
            if self.allow_fused_output and not self.self_interaction and not self.pool:
                return output
            output = unfuse_features(output, self.fiber_out.degrees)
        else:
            output = {}
            for degree_out in self.fiber_out.degrees:
                output_feature = 0
                for degree_in, feature in zip(self.fiber_in.degrees, input_features):
                    key = f"{degree_in},{degree_out}"
                    output_feature = output_feature + self.pairwise_convolutions[key](
                        feature, invariant_edge_features, basis.get(key), edge_capacity=edge_capacity
                    )
                output[str(degree_out)] = output_feature

        for degree_out in self.fiber_out.degrees:
            if self.self_interaction and str(degree_out) in self.self_interaction_weights:
                destination_features = node_features[str(degree_out)][destination]
                self_interaction_weight = self.self_interaction_weights[str(degree_out)]
                output[str(degree_out)] = output[str(degree_out)] + self_interaction_weight @ destination_features
            if self.pool:
                reduce_edges = copy_e_sum if self.sum_over_edge else copy_e_mean
                output[str(degree_out)] = reduce_edges(graph, output[str(degree_out)])
        return output


class Se3Linear(nn.Module):
    r"""Per-degree channel-mixing linear SE(3)-equivariant layer."""

    def __init__(self, fiber_in: Fiber, fiber_out: Fiber) -> None:
        super().__init__()
        self.weights = nn.ParameterDict(
            {
                str(degree_out): nn.Parameter(
                    torch.randn(output_channel_size, fiber_in[degree_out]) / np.sqrt(fiber_in[degree_out])
                )
                for degree_out, output_channel_size in fiber_out.items()
            }
        )

    def forward(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        return {degree: weight @ features[degree] for degree, weight in self.weights.items()}


class Se3Norm(nn.Module):
    r"""Norm-based SE(3)-equivariant nonlinearity."""

    NORM_CLAMP = 2**-24

    def __init__(
        self,
        fiber: Fiber,
        nonlinearity: nn.Module | None = None,
        *,
        normalize_before_scale: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.fiber = fiber
        self.normalize_before_scale = normalize_before_scale
        self.nonlinearity = nn.ReLU() if nonlinearity is None else nonlinearity
        if len(set(fiber.channels)) == 1:
            self.group_norm = nn.GroupNorm(num_groups=len(fiber.degrees), num_channels=sum(fiber.channels))
        else:
            self.layer_norms = nn.ModuleDict(
                {str(degree): LayerNorm(channels, backend=backend) for degree, channels in fiber.items()}
            )

    def forward(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        output = {}
        if hasattr(self, "group_norm"):
            norms = [
                features[str(degree)].norm(dim=-1, keepdim=True).clamp(min=self.NORM_CLAMP)
                for degree in self.fiber.degrees
            ]
            fused_norms = torch.cat(norms, dim=-2)
            new_norms = self.nonlinearity(self.group_norm(fused_norms.squeeze(-1))).unsqueeze(-1)
            new_norms = torch.chunk(new_norms, chunks=len(self.fiber.degrees), dim=-2)
            for norm, new_norm, degree in zip(norms, new_norms, self.fiber.degrees):
                output[str(degree)] = features[str(degree)] / norm * new_norm
        else:
            for degree_key, feature in features.items():
                norm = feature.norm(dim=-1, keepdim=True).clamp(min=self.NORM_CLAMP)
                new_norm = self.nonlinearity(self.layer_norms[degree_key](norm.squeeze(-1)).unsqueeze(-1))
                output[degree_key] = (
                    (feature / norm) * new_norm
                    if self.normalize_before_scale
                    else self._scale_degree(feature, norm, new_norm)
                )
        return output

    @staticmethod
    def _scale_degree(feature: Tensor, norm: Tensor, new_norm: Tensor) -> Tensor:
        return new_norm * feature / norm


class Se3AttentionBlock(nn.Module):
    r"""Multi-head SE(3)-equivariant graph attention with its key/value, query, output projections and norm."""

    norm_class = Se3Norm

    def __init__(
        self,
        fiber_in: Fiber,
        fiber_out: Fiber,
        fiber_edge: Fiber | None = None,
        num_attention_heads: int = 4,
        channel_reduction_factors: dict[str, int] | int | None = None,
        use_layer_norm: bool = False,
        max_degree: int = 4,
        fuse_level: Se3FuseLevel = Se3FuseLevel.FULL,
        norm: bool = True,
        *,
        normalize_before_scale: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        if fiber_edge is None:
            fiber_edge = Fiber({})
        self.fiber_in = fiber_in
        if isinstance(channel_reduction_factors, int):
            divisors = {str(degree): channel_reduction_factors for degree in fiber_out}
        elif channel_reduction_factors is None:
            divisors = {str(degree): 1 for degree in fiber_out}
        else:
            divisors = channel_reduction_factors
        value_fiber = Fiber([(degree, channels // divisors[str(degree)]) for degree, channels in fiber_out.items()])
        key_query_fiber = Fiber([(degree, channels) for degree, channels in value_fiber.items() if degree in fiber_in])
        self.num_attention_heads = num_attention_heads
        self.key_fiber = key_query_fiber
        self.value_fiber = value_fiber
        self.key_value_projection = Se3GraphConvolution(
            fiber_in,
            value_fiber + key_query_fiber,
            pool=False,
            fiber_edge=fiber_edge,
            use_layer_norm=use_layer_norm,
            max_degree=max_degree,
            fuse_level=fuse_level,
            allow_fused_output=True,
            backend=backend,
        )
        self.query_projection = Se3Linear(fiber_in, key_query_fiber)
        self.output_projection = Se3Linear(value_fiber + fiber_in, fiber_out)
        if not norm:
            self.output_norm: nn.Module = nn.Identity()
        elif self.norm_class is Se3Norm:
            self.output_norm = Se3Norm(fiber_out, normalize_before_scale=normalize_before_scale, backend=backend)
        else:
            self.output_norm = self.norm_class(fiber_out)

    def forward(
        self,
        node_features: dict[str, Tensor],
        edge_features: dict[str, Tensor],
        graph: Graph,
        basis: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        fused_key_value = self.key_value_projection(node_features, edge_features, graph, basis)
        key, value = self._split_key_value(fused_key_value)
        query = self.query_projection(node_features)
        attention_update = self._edge_attention(value, key, query, graph)
        combined_features = {
            degree: torch.cat([update, node_features[degree]], dim=1) if degree in node_features else update
            for degree, update in attention_update.items()
        }
        return self.output_norm(self.output_projection(combined_features))

    def _split_key_value(
        self, fused: Tensor | dict[str, Tensor]
    ) -> tuple[Tensor, Tensor] | tuple[dict[str, Tensor], dict[str, Tensor]]:
        if isinstance(fused, Tensor):
            value_tensor, key_tensor = torch.chunk(fused, chunks=2, dim=-2)
            return key_tensor, value_tensor
        key: dict[str, Tensor] = {}
        value: dict[str, Tensor] = {}
        for degree, feature in fused.items():
            if int(degree) in self.fiber_in:
                value[degree], key[degree] = torch.chunk(feature, chunks=2, dim=-2)
            else:
                value[degree] = feature
        return key, value

    def _edge_attention(
        self,
        value: dict[str, Tensor] | Tensor,
        key: dict[str, Tensor] | Tensor,
        query: dict[str, Tensor],
        graph: Graph,
    ) -> dict[str, Tensor]:
        if isinstance(key, Tensor):
            head_size = self.key_fiber.num_features // self.num_attention_heads
            key = key.reshape(key.shape[0], self.num_attention_heads, head_size)
            fused_query = torch.cat([query[str(degree)] for degree in self.key_fiber.degrees], dim=-1)
            query_tensor = fused_query.reshape(fused_query.shape[0], self.num_attention_heads, head_size)
        else:
            key = split_attention_heads(key, self.key_fiber.degrees, self.num_attention_heads)
            query_tensor = split_attention_heads(query, self.key_fiber.degrees, self.num_attention_heads)

        edge_logits = e_dot_v(graph, key, query_tensor).squeeze(-1)
        edge_logits = edge_logits / np.sqrt(self.key_fiber.num_features)
        edge_weights = edge_softmax(graph, edge_logits)[..., None, None]

        if isinstance(value, Tensor):
            values = value.unflatten(1, (self.num_attention_heads, value.shape[1] // self.num_attention_heads))
            fused_output = copy_e_sum(graph, edge_weights * values)
            fused_output = fused_output.flatten(1, 2)
            return unfuse_features(fused_output, self.value_fiber.degrees)
        output: dict[str, Tensor] = {}
        for degree, channels in self.value_fiber.items():
            values = value[str(degree)].view(
                -1, self.num_attention_heads, channels // self.num_attention_heads, degree_to_dim(degree)
            )
            result = copy_e_sum(graph, edge_weights * values)
            output[str(degree)] = result.view(-1, channels, degree_to_dim(degree))
        return output


class Se3Transformer(nn.Module):
    r"""General SE(3)-equivariant graph transformer over scalar and vector node features."""

    def __init__(
        self,
        num_blocks: int = 2,
        hidden_size: int = 32,
        num_degrees: int = 3,
        num_attention_heads: int = 4,
        channel_reduction_factor: int = 4,
        input_scalar_size: int = 32,
        output_scalar_size: int = 32,
        input_vector_size: int = 3,
        output_vector_size: int = 2,
        edge_size: int = 32,
        compute_gradients: bool = False,
        *,
        output_projection_type: Literal["linear", "convolution"] = "linear",
        radial_feature: Literal["shifted_arcsinh", "distance"] = "shifted_arcsinh",
        normalize_before_scale: bool = False,
        disable_autocast: bool = False,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        self.input_vector_size = input_vector_size
        self.output_vector_size = output_vector_size
        self.compute_gradients = compute_gradients
        self.output_projection_type = output_projection_type
        self.radial_feature = radial_feature
        self.disable_autocast = disable_autocast
        fiber_edge = Fiber({0: edge_size})
        fiber_in = Fiber.scalar_vector(input_scalar_size, input_vector_size)
        fiber_out = Fiber.scalar_vector(output_scalar_size, output_vector_size)
        fiber_hidden = Fiber.create(num_degrees, hidden_size)

        self.max_degree = max(*fiber_in.degrees, *fiber_hidden.degrees, *fiber_out.degrees)
        blocks: list[nn.Module] = []
        for _ in range(num_blocks):
            blocks.append(
                Se3AttentionBlock(
                    fiber_in=fiber_in,
                    fiber_out=fiber_hidden,
                    fiber_edge=fiber_edge,
                    num_attention_heads=num_attention_heads,
                    channel_reduction_factors=channel_reduction_factor,
                    use_layer_norm=True,
                    max_degree=self.max_degree,
                    fuse_level=Se3FuseLevel.PARTIAL,
                    normalize_before_scale=normalize_before_scale,
                    backend=self.backend,
                )
            )
            fiber_in = fiber_hidden
        self.blocks = nn.ModuleList(blocks)
        self.output_projection: Se3Linear | Se3GraphConvolution
        if output_projection_type == "convolution":
            self.output_projection = Se3GraphConvolution(
                fiber_in=fiber_in,
                fiber_out=fiber_out,
                fiber_edge=fiber_edge,
                self_interaction=True,
                use_layer_norm=True,
                max_degree=self.max_degree,
                backend=self.backend,
            )
        else:
            self.output_projection = Se3Linear(fiber_in=fiber_in, fiber_out=fiber_out)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        r"""Initialize equivariant parameters and zero the final output interaction."""
        for name, parameter in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(parameter)
            elif len(parameter.shape) == 1:
                continue
            elif "radial_profile" not in name:
                if self.output_projection_type == "linear":
                    lecun_normal_(parameter)
            elif name.endswith("radial_profile.output_projection.weight"):
                nn.init.zeros_(parameter)
            else:
                nn.init.kaiming_normal_(parameter, nonlinearity="relu")
        if isinstance(self.output_projection, Se3GraphConvolution):
            for weight in self.output_projection.self_interaction_weights.values():
                nn.init.zeros_(weight)
        else:
            for weight in self.output_projection.weights.values():
                nn.init.zeros_(weight)

    def forward(
        self,
        graph: Graph,
        scalar_features: Tensor,
        vector_features: Tensor | None = None,
        edge_features: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if self.disable_autocast and torch.is_autocast_enabled(scalar_features.device.type):
            dtype = next(self.parameters()).dtype
            scalar_features = scalar_features.to(dtype)
            if vector_features is not None:
                vector_features = vector_features.to(dtype)
            if edge_features is not None:
                edge_features = edge_features.to(dtype)
            graph = Graph(graph.src, graph.dst, graph.num_nodes, graph.rel_pos.to(dtype))
        context = (
            torch.autocast(device_type=scalar_features.device.type, enabled=False)
            if self.disable_autocast
            else nullcontext()
        )
        with context:
            node_features: dict[str, Tensor] = {"0": scalar_features}
            if self.input_vector_size > 0:
                if vector_features is None:
                    raise ValueError("vector_features are required for nonzero input_vector_size")
                node_features["1"] = vector_features
            fully_fused = (
                isinstance(self.output_projection, Se3GraphConvolution)
                and self.output_projection.used_fuse_level == Se3FuseLevel.FULL
            )
            basis = get_basis(
                graph.rel_pos,
                max_degree=self.max_degree,
                compute_gradients=self.compute_gradients,
                use_pad_trick=False,
                amp=torch.is_autocast_enabled(),
                backend=self.backend,
            )
            basis = update_basis_with_fused(basis, self.max_degree, use_pad_trick=False, fully_fused=fully_fused)
            if self.radial_feature == "distance":
                edge_features_by_degree = populate_edge_features(
                    graph.rel_pos, {"0": edge_features} if edge_features is not None else None
                )
            else:
                edge_lengths = graph.rel_pos.norm(dim=-1, keepdim=True)
                edge_distances = torch.maximum(edge_lengths, torch.zeros_like(edge_lengths) + 4.0) - 4.0
                scalar_edges = (torch.arcsinh(edge_distances) / 3.0)[..., None]
                if edge_features is not None:
                    scalar_edges = torch.cat([edge_features, scalar_edges], dim=1)
                edge_features_by_degree = {"0": scalar_edges}
            for block in self.blocks:
                node_features = block(node_features, edge_features_by_degree, graph=graph, basis=basis)
            if isinstance(self.output_projection, Se3GraphConvolution):
                return self.output_projection(node_features, edge_features_by_degree, graph=graph, basis=basis)
            return self.output_projection(node_features)
