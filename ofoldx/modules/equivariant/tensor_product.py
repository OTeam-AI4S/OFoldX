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

r"""Tensor products, equivariant linear layers, batch norm, and convolution helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from multimolecule.graph import scatter
from torch import Tensor, nn

from ...functions.backend import resolve_config_backend
from ...functions.equivariant import (
    clebsch_gordan,
    tensor_product,
)
from .irreps import Instruction, Irrep, Irreps


class TensorProduct(nn.Module):
    r"""Parametrized tensor product matching the ``e3nn.o3.TensorProduct`` API."""

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions: Sequence[tuple],
        *,
        in1_var=None,
        in2_var=None,
        out_var=None,
        irrep_normalization: str | None = None,
        path_normalization: str | None = None,
        internal_weights: bool | None = None,
        shared_weights: bool | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = resolve_config_backend(backend)
        irrep_normalization = "component" if irrep_normalization is None else irrep_normalization
        path_normalization = "element" if path_normalization is None else path_normalization
        if irrep_normalization not in ("component", "norm", "none"):
            raise ValueError(f"unknown irrep_normalization {irrep_normalization!r}")
        if path_normalization not in ("element", "path", "none"):
            raise ValueError(f"unknown path_normalization {path_normalization!r}")
        self.irreps_in1 = Irreps(irreps_in1)
        self.irreps_in2 = Irreps(irreps_in2)
        self.irreps_out = Irreps(irreps_out)
        normalized_instructions: list[tuple] = []
        for item in instructions:
            item = tuple(item)
            if len(item) == 5:
                item = (*item, 1.0)
            normalized_instructions.append(item)
        in1_var = [1.0] * len(self.irreps_in1) if in1_var is None else [float(x) for x in in1_var]
        in2_var = [1.0] * len(self.irreps_in2) if in2_var is None else [float(x) for x in in2_var]
        out_var = [1.0] * len(self.irreps_out) if out_var is None else [float(x) for x in out_var]

        def num_elements(ins) -> int:
            i1, i2, i3, mode = ins[:4]
            if mode == "uvw":
                return self.irreps_in1[i1].mul * self.irreps_in2[i2].mul
            if mode == "uvu":
                return self.irreps_in2[i2].mul
            if mode == "uvv":
                return self.irreps_in1[i1].mul
            if mode == "uuw":
                return self.irreps_in1[i1].mul
            if mode == "uuu":
                return 1
            if mode == "uvuv":
                return 1
            raise ValueError(f"unsupported connection mode {mode!r}")

        raw = []
        for i1, i2, i3, mode, has_weight, path_weight in normalized_instructions:
            mul1, ir1 = self.irreps_in1[i1]
            mul2, ir2 = self.irreps_in2[i2]
            mul3, ir3 = self.irreps_out[i3]
            if ir1.p * ir2.p != ir3.p or not (abs(ir1.degree - ir2.degree) <= ir3.degree <= ir1.degree + ir2.degree):
                raise ValueError(f"invalid tensor product path {ir1} x {ir2} -> {ir3}")
            shape = {
                "uvw": (mul1, mul2, mul3),
                "uvu": (mul1, mul2),
                "uvv": (mul1, mul2),
                "uuw": (mul1, mul3),
                "uuu": (mul1,),
                "uvuv": (mul1, mul2),
            }.get(mode)
            if shape is None:
                raise ValueError(f"unsupported connection mode {mode!r}")
            raw.append((i1, i2, i3, mode, bool(has_weight), float(path_weight), shape))

        coefficients: list[float] = []
        for ins in raw:
            i1, i2, i3, mode, _, path_weight, _ = ins
            ir1 = self.irreps_in1[i1].ir
            ir2 = self.irreps_in2[i2].ir
            ir3 = self.irreps_out[i3].ir
            if irrep_normalization == "component":
                alpha = float(ir3.dim)
            elif irrep_normalization == "norm":
                alpha = float(ir1.dim * ir2.dim)
            else:
                alpha = 1.0
            if path_normalization == "element":
                x = sum(in1_var[other[0]] * in2_var[other[1]] * num_elements(other) for other in raw if other[2] == i3)
            elif path_normalization == "path":
                x = in1_var[i1] * in2_var[i2] * num_elements(ins)
                x *= len([other for other in raw if other[2] == i3])
            else:
                x = 1.0
            if x > 0.0:
                alpha /= x
            alpha *= out_var[i3] * path_weight
            coefficients.append(math.sqrt(alpha))

        self.instructions = [
            Instruction(ins[0], ins[1], ins[2], ins[3], ins[4], coeff, ins[6]) for ins, coeff in zip(raw, coefficients)
        ]

        if shared_weights is False and internal_weights is None:
            internal_weights = False
        if shared_weights is None:
            shared_weights = True
        if internal_weights is None:
            internal_weights = shared_weights and any(ins.has_weight for ins in self.instructions)
        if not shared_weights and internal_weights:
            raise ValueError("internal_weights requires shared_weights")
        self.shared_weights = bool(shared_weights)
        self.internal_weights = bool(internal_weights)
        self.weight_numel = sum(math.prod(ins.path_shape) for ins in self.instructions if ins.has_weight)
        if self.internal_weights and self.weight_numel > 0:
            self.weight = nn.Parameter(torch.randn(self.weight_numel))
        else:
            self.register_buffer("weight", torch.Tensor(), persistent=False)
        output_mask = (
            torch.cat(
                [
                    (
                        torch.ones(mul * ir.dim)
                        if any(
                            ins.i_out == out_index and ins.path_weight != 0.0 and 0 not in ins.path_shape
                            for ins in self.instructions
                        )
                        else torch.zeros(mul * ir.dim)
                    )
                    for out_index, (mul, ir) in enumerate(self.irreps_out)
                ]
            )
            if self.irreps_out.dim > 0
            else torch.ones(0)
        )
        self.register_buffer("output_mask", output_mask, persistent=False)

    def forward(self, x1: Tensor, x2: Tensor, weight: Tensor | None = None) -> Tensor:
        if x1.shape[-1] != self.irreps_in1.dim:
            raise ValueError(f"x1 has last dimension {x1.shape[-1]}, expected {self.irreps_in1.dim}")
        if x2.shape[-1] != self.irreps_in2.dim:
            raise ValueError(f"x2 has last dimension {x2.shape[-1]}, expected {self.irreps_in2.dim}")
        if weight is None:
            if self.weight_numel > 0 and not self.internal_weights:
                raise RuntimeError("weights are required for a tensor product without internal weights")
            weight = self.weight
        leading_shapes = [x1.shape[:-1], x2.shape[:-1]]
        if not self.shared_weights and self.weight_numel > 0:
            leading_shapes.append(weight.shape[:-1])
        output_shape = torch.broadcast_shapes(*leading_shapes)
        if len(self.instructions) == 0:
            return x1.new_zeros(*output_shape, self.irreps_out.dim)

        z = math.prod(output_shape) if output_shape else 1
        x1_flat = x1.expand(*output_shape, -1).reshape(z, self.irreps_in1.dim)
        x2_flat = x2.expand(*output_shape, -1).reshape(z, self.irreps_in2.dim)
        if self.weight_numel > 0:
            if self.shared_weights:
                w_flat = weight.reshape(-1)
            else:
                w_flat = weight.expand(*output_shape, -1).reshape(z, self.weight_numel)
        else:
            w_flat = None

        x1_parts = [
            x1_flat[:, sl].reshape(z, mul_ir.mul, mul_ir.ir.dim)
            for sl, mul_ir in zip(self.irreps_in1.slices(), self.irreps_in1)
        ]
        x2_parts = [
            x2_flat[:, sl].reshape(z, mul_ir.mul, mul_ir.ir.dim)
            for sl, mul_ir in zip(self.irreps_in2.slices(), self.irreps_in2)
        ]
        out_parts: list[list[Tensor]] = [[] for _ in self.irreps_out]
        weight_offset = 0
        for ins in self.instructions:
            if 0 in ins.path_shape:
                continue
            _, ir1 = self.irreps_in1[ins.i_in1]
            _, ir2 = self.irreps_in2[ins.i_in2]
            mul3, ir3 = self.irreps_out[ins.i_out]
            flat_size = math.prod(ins.path_shape)
            if ins.has_weight:
                assert w_flat is not None
                if self.shared_weights:
                    w = w_flat[weight_offset : weight_offset + flat_size].reshape(ins.path_shape)
                else:
                    w = w_flat[:, weight_offset : weight_offset + flat_size].reshape(z, *ins.path_shape)
                weight_offset += flat_size
            else:
                w = None
            coupling = clebsch_gordan(
                ir1.degree, ir2.degree, ir3.degree, dtype=x1.dtype, device=x1.device, backend=self.backend
            )
            result = tensor_product(
                x1_parts[ins.i_in1],
                x2_parts[ins.i_in2],
                coupling,
                connection_mode=ins.connection_mode,
                weights=w,
                normalization="none",
                backend=self.backend,
            )
            result = result.reshape(z, mul3 * ir3.dim) * ins.path_weight
            out_parts[ins.i_out].append(result)
        blocks = []
        for parts, (mul, ir) in zip(out_parts, self.irreps_out):
            if mul == 0:
                continue
            if parts:
                blocks.append(sum(parts[1:], parts[0]))
            else:
                blocks.append(x1.new_zeros(z, mul * ir.dim))
        if not blocks:
            out = x1.new_zeros(z, 0)
        elif len(blocks) == 1:
            out = blocks[0]
        else:
            out = torch.cat(blocks, dim=-1)
        return out.reshape(*output_shape, self.irreps_out.dim)


class FullyConnectedTensorProduct(TensorProduct):
    r"""Fully connected weighted tensor product between two representations."""

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        irrep_normalization: str | None = None,
        path_normalization: str | None = None,
        **kwargs,
    ) -> None:
        irreps_in1 = Irreps(irreps_in1)
        irreps_in2 = Irreps(irreps_in2)
        irreps_out = Irreps(irreps_out)
        instructions = [
            (i1, i2, i3, "uvw", True, 1.0)
            for i1, (_, ir1) in enumerate(irreps_in1)
            for i2, (_, ir2) in enumerate(irreps_in2)
            for i3, (_, ir3) in enumerate(irreps_out)
            if ir3 in ir1 * ir2
        ]
        super().__init__(
            irreps_in1,
            irreps_in2,
            irreps_out,
            instructions,
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
            **kwargs,
        )


class FullTensorProduct(TensorProduct):
    r"""Full tensor product between two irreps sequences."""

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        filter_ir_out=None,
        irrep_normalization: str | None = None,
        **kwargs,
    ) -> None:
        irreps_in1 = Irreps(irreps_in1).simplify()
        irreps_in2 = Irreps(irreps_in2).simplify()
        filtered = None if filter_ir_out is None else [Irrep(ir) for ir in filter_ir_out]
        out: list[tuple[int, Irrep]] = []
        instructions = []
        for i1, (mul1, ir1) in enumerate(irreps_in1):
            for i2, (mul2, ir2) in enumerate(irreps_in2):
                for ir_out in ir1 * ir2:
                    if filtered is not None and ir_out not in filtered:
                        continue
                    i_out = len(out)
                    out.append((mul1 * mul2, ir_out))
                    instructions.append((i1, i2, i_out, "uvuv", False))
        out_irreps = Irreps(out)
        out_irreps, p, _ = out_irreps.sort()
        instructions = [(i1, i2, p[i_out], mode, train) for i1, i2, i_out, mode, train in instructions]
        super().__init__(
            irreps_in1,
            irreps_in2,
            out_irreps,
            instructions,
            irrep_normalization=irrep_normalization,
            **kwargs,
        )


class Linear(nn.Module):
    r"""Equivariant linear layer matching ``e3nn.o3.Linear``."""

    def __init__(
        self,
        irreps_in,
        irreps_out,
        *,
        f_in: int | None = None,
        f_out: int | None = None,
        internal_weights: bool | None = None,
        shared_weights: bool | None = None,
        instructions: Sequence[tuple[int, int]] | None = None,
        biases=False,
        path_normalization: str = "element",
    ) -> None:
        super().__init__()
        if path_normalization not in ("element", "path"):
            raise ValueError(f"unsupported path_normalization {path_normalization!r}")
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        self.f_in = f_in
        self.f_out = f_out
        if instructions is None:
            instructions = [
                (i_in, i_out)
                for i_in, (_, ir_in) in enumerate(self.irreps_in)
                for i_out, (_, ir_out) in enumerate(self.irreps_out)
                if ir_in == ir_out
            ]
        raw = [
            Instruction(
                i_in,
                -1,
                i_out,
                "",
                True,
                1.0,
                (self.irreps_in[i_in].mul, self.irreps_out[i_out].mul),
            )
            for i_in, i_out in instructions
        ]

        def alpha(ins: Instruction) -> float:
            total = sum(
                self.irreps_in[other.i_in1 if path_normalization == "element" else ins.i_in1].mul
                for other in raw
                if other.i_out == ins.i_out
            )
            if f_in is not None:
                total *= f_in
            return 1.0 if total == 0 else float(total)

        processed = [
            Instruction(
                ins.i_in1,
                -1,
                ins.i_out,
                "",
                True,
                alpha(ins) ** -0.5,
                ins.path_shape,
            )
            for ins in raw
        ]
        if biases is None:
            biases = [False] * len(self.irreps_out)
        elif isinstance(biases, bool):
            biases = [biases and ir.is_scalar() for _, ir in self.irreps_out]
        if len(biases) != len(self.irreps_out):
            raise ValueError("biases must have one entry per output irrep")
        for i_out, ((mul, ir), bias) in enumerate(zip(self.irreps_out, biases)):
            if bias:
                processed.append(Instruction(-1, i_out, i_out, "", False, 1.0, (mul * ir.dim,)))
        if shared_weights is False and internal_weights is None:
            internal_weights = False
        if shared_weights is None:
            shared_weights = True
        if internal_weights is None:
            internal_weights = True
        if not shared_weights and internal_weights:
            raise ValueError("internal_weights requires shared_weights")
        self.shared_weights = bool(shared_weights)
        self.internal_weights = bool(internal_weights)
        self.instructions = processed
        self.weight_numel = sum(math.prod(ins.path_shape) for ins in processed if ins.i_in1 != -1)
        self.bias_numel = sum(math.prod(ins.path_shape) for ins in processed if ins.i_in1 == -1)
        if self.internal_weights and self.weight_numel > 0:
            weight_shape: tuple[int, ...]
            if f_in is not None:
                assert f_out is not None
                weight_shape = (f_in, f_out, self.weight_numel)
            else:
                weight_shape = (self.weight_numel,)
            self.weight = nn.Parameter(torch.randn(weight_shape))
        else:
            self.register_buffer("weight", torch.Tensor(), persistent=False)
        if self.internal_weights and self.bias_numel > 0:
            bias_shape: tuple[int, ...] = (f_out, self.bias_numel) if f_out is not None else (self.bias_numel,)
            self.bias = nn.Parameter(torch.zeros(bias_shape))
        else:
            self.register_buffer("bias", torch.Tensor(), persistent=False)
        output_mask = (
            torch.cat(
                [
                    (
                        torch.ones(mul_ir.dim)
                        if any(ins.i_out == i_out and 0 not in ins.path_shape for ins in processed)
                        else torch.zeros(mul_ir.dim)
                    )
                    for i_out, mul_ir in enumerate(self.irreps_out)
                ]
            )
            if self.irreps_out.dim > 0
            else torch.ones(0)
        )
        self.register_buffer("output_mask", output_mask, persistent=False)

    def forward(self, features: Tensor, weight: Tensor | None = None, bias: Tensor | None = None) -> Tensor:
        if features.shape[-1] != self.irreps_in.dim:
            raise ValueError(f"features has last dimension {features.shape[-1]}, expected {self.irreps_in.dim}")
        if weight is None:
            if self.weight_numel > 0 and not self.internal_weights:
                raise RuntimeError("Weights must be provided when internal_weights = False")
            weight = self.weight
        if bias is None:
            if self.bias_numel > 0 and not self.internal_weights:
                raise RuntimeError("Biases must be provided when internal_weights = False")
            bias = self.bias

        f_in, f_out = self.f_in, self.f_out
        if f_in is None:
            input_shape = features.shape[:-1]
            x = features.reshape(-1, self.irreps_in.dim)
            batch = x.shape[0]
            out_shape = input_shape + (self.irreps_out.dim,)
            x_parts = [
                x[:, sl].reshape(batch, mul_ir.mul, mul_ir.ir.dim)
                for sl, mul_ir in zip(self.irreps_in.slices(), self.irreps_in)
            ]
        else:
            input_shape = features.shape[:-2]
            x = features.reshape(-1, f_in, self.irreps_in.dim)
            batch = x.shape[0]
            out_shape = input_shape + (int(f_out or 0), self.irreps_out.dim)
            x_parts = [
                x[:, :, sl].reshape(batch, f_in, mul_ir.mul, mul_ir.ir.dim)
                for sl, mul_ir in zip(self.irreps_in.slices(), self.irreps_in)
            ]

        if self.weight_numel > 0:
            if f_in is None:
                weight = weight.reshape(-1, self.weight_numel)
            else:
                weight = weight.reshape(-1, f_in, int(f_out or 0), self.weight_numel)
        if self.bias_numel > 0:
            if f_out is None:
                bias = bias.reshape(-1, self.bias_numel)
            else:
                bias = bias.reshape(-1, int(f_out), self.bias_numel)

        out_lists: list[list[Tensor]] = [[] for _ in self.irreps_out]
        weight_offset = 0
        bias_offset = 0
        for ins in self.instructions:
            if 0 in ins.path_shape:
                continue
            mul_out, ir_out = self.irreps_out[ins.i_out]
            size = math.prod(ins.path_shape)
            if ins.i_in1 == -1:
                b = bias.narrow(-1, bias_offset, size)
                bias_offset += size
                b = ins.path_weight * b
                if f_in is None:
                    b = b.reshape(1 if self.shared_weights else batch, mul_out * ir_out.dim)
                else:
                    b = b.reshape(1 if self.shared_weights else batch, int(f_out or 0), mul_out * ir_out.dim)
                if self.shared_weights and batch != 1:
                    b = b.expand(batch, *b.shape[1:])
                out_lists[ins.i_out].append(b)
            else:
                w = weight.narrow(-1, weight_offset, size)
                weight_offset += size
                if self.shared_weights:
                    w = w[0]
                if f_in is None:
                    if self.shared_weights:
                        w = w.reshape(ins.path_shape)
                        result = torch.einsum("uw,zui->zwi", w, x_parts[ins.i_in1])
                    else:
                        w = w.reshape(-1, *ins.path_shape)
                        result = torch.einsum("zuw,zui->zwi", w, x_parts[ins.i_in1])
                else:
                    if self.shared_weights:
                        w = w.reshape(f_in, int(f_out or 0), *ins.path_shape)
                        result = torch.einsum("xyuw,zxui->zywi", w, x_parts[ins.i_in1])
                    else:
                        w = w.reshape(-1, f_in, int(f_out or 0), *ins.path_shape)
                        result = torch.einsum("zxyuw,zxui->zywi", w, x_parts[ins.i_in1])
                result = ins.path_weight * result
                out_lists[ins.i_out].append(
                    result.reshape(batch, *(() if f_in is None else (int(f_out or 0),)), mul_out * ir_out.dim)
                )
        blocks = []
        for out_index, (mul, ir) in enumerate(self.irreps_out):
            pieces = out_lists[out_index]
            if pieces:
                blocks.append(sum(pieces[1:], pieces[0]))
            else:
                shape = (batch, *(() if f_in is None else (int(f_out or 0),)), mul * ir.dim)
                blocks.append(features.new_zeros(*shape))
        out = torch.cat(blocks, dim=-1) if blocks else features.new_zeros(*out_shape)
        return out.reshape(out_shape)

    def weight_view_for_instruction(self, instruction: int, weight: Tensor | None = None) -> Tensor:
        weight = self.weight if weight is None else weight
        ins = self.instructions[instruction]
        if not ins.has_weight:
            raise ValueError("bias instructions have no weight")
        offset = sum(math.prod(item.path_shape) for item in self.instructions[:instruction] if item.has_weight)
        return weight.narrow(-1, offset, math.prod(ins.path_shape)).reshape(weight.shape[:-1] + ins.path_shape)

    def weight_views(self, weight: Tensor | None = None, yield_instruction: bool = False):
        weight = self.weight if weight is None else weight
        offset = 0
        for index, ins in enumerate(self.instructions):
            if not ins.has_weight:
                continue
            size = math.prod(ins.path_shape)
            current = weight.narrow(-1, offset, size).reshape(weight.shape[:-1] + ins.path_shape)
            offset += size
            yield (index, ins, current) if yield_instruction else current


class BatchNorm(nn.Module):
    r"""Orthogonal batch normalization matching ``e3nn.nn.BatchNorm``."""

    running_mean: Tensor
    running_var: Tensor

    def __init__(
        self,
        irreps,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        reduce: str = "mean",
        instance: bool = False,
        normalization: str = "component",
    ) -> None:
        super().__init__()
        self.irreps = Irreps(irreps)
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.instance = instance
        self.reduce = reduce
        self.normalization = normalization
        num_scalar = sum(mul for mul, ir in self.irreps if ir.is_scalar())
        num_features = self.irreps.num_irreps
        if instance:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)
        else:
            self.register_buffer("running_mean", torch.zeros(num_scalar))
            self.register_buffer("running_var", torch.ones(num_features))
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_scalar))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        if reduce not in ("mean", "max"):
            raise ValueError("reduce must be 'mean' or 'max'")
        if normalization not in ("norm", "component"):
            raise ValueError("normalization must be 'norm' or 'component'")

    def forward(self, input: Tensor) -> Tensor:
        batch, *size, dim = input.shape
        reshaped = input.reshape(batch, -1, dim)
        new_means: list[Tensor] = []
        new_vars: list[Tensor] = []
        fields: list[Tensor] = []
        ix = irm = irv = iw = ib = 0
        for mul, ir in self.irreps:
            d = ir.dim
            field = reshaped[:, :, ix : ix + mul * d]
            ix += mul * d
            field = field.reshape(batch, -1, mul, d)
            if ir.is_scalar():
                if self.training or self.instance:
                    if self.instance:
                        field_mean = field.mean(1).reshape(batch, mul)
                    else:
                        field_mean = field.mean([0, 1]).reshape(mul)
                        new_means.append(self._roll_avg(self.running_mean[irm : irm + mul], field_mean))
                else:
                    field_mean = self.running_mean[irm : irm + mul]
                irm += mul
                field = field - field_mean.reshape(-1, 1, mul, 1)
            if self.training or self.instance:
                if self.normalization == "norm":
                    field_norm = field.pow(2).sum(3)
                else:
                    field_norm = field.pow(2).mean(3)
                if self.reduce == "mean":
                    field_norm = field_norm.mean(1)
                else:
                    field_norm = field_norm.max(1).values
                if not self.instance:
                    field_norm = field_norm.mean(0)
                    new_vars.append(self._roll_avg(self.running_var[irv : irv + mul], field_norm))
            else:
                field_norm = self.running_var[irv : irv + mul]
            irv += mul
            field_norm = (field_norm + self.eps).pow(-0.5)
            if self.affine:
                weight = self.weight[iw : iw + mul]
                iw += mul
                field_norm = field_norm * weight
            field = field * field_norm.reshape(-1, 1, mul, 1)
            if self.affine and ir.is_scalar():
                bias = self.bias[ib : ib + mul]
                ib += mul
                field = field + bias.reshape(mul, 1)
            fields.append(field.reshape(batch, -1, mul * d))
        output = torch.cat(fields, dim=2).reshape(batch, *size, dim)
        if self.training and not self.instance:
            if len(new_means) > 0:
                torch.cat(new_means, out=self.running_mean)
            if len(new_vars) > 0:
                torch.cat(new_vars, out=self.running_var)
        return output

    def _roll_avg(self, current: Tensor, update: Tensor) -> Tensor:
        return (1 - self.momentum) * current + self.momentum * update.detach()


class FasterTensorProduct(nn.Module):
    r"""Specialized first-order tensor product used when ``sh_lmax == 1``."""

    def __init__(self, in_irreps, sh_irreps, out_irreps) -> None:
        super().__init__()
        assert Irreps(sh_irreps) == Irreps("1x0e+1x1o"), "sh_irreps do not look like 1st order spherical harmonics"
        self.in_irreps = Irreps(in_irreps)
        self.out_irreps = Irreps(out_irreps)
        self.irreps_out = self.out_irreps
        in_muls = {"0e": 0, "1o": 0, "1e": 0, "0o": 0}
        out_muls = {"0e": 0, "1o": 0, "1e": 0, "0o": 0}
        for m, ir in self.in_irreps:
            in_muls[str(ir)] = m
        for m, ir in self.out_irreps:
            out_muls[str(ir)] = m
        self.weight_shapes = {
            "0e": (in_muls["0e"] + in_muls["1o"], out_muls["0e"]),
            "1o": (in_muls["0e"] + in_muls["1o"] + in_muls["1e"], out_muls["1o"]),
            "1e": (in_muls["1o"] + in_muls["1e"] + in_muls["0o"], out_muls["1e"]),
            "0o": (in_muls["1e"] + in_muls["0o"], out_muls["0o"]),
        }
        self.weight_numel = sum(a * b for a, b in self.weight_shapes.values())

    def forward(self, in_: Tensor, sh: Tensor, weight: Tensor) -> Tensor:
        in_dict: dict[str, Tensor] = {}
        out_dict: dict[str, list[Tensor]] = {"0e": [], "1o": [], "1e": [], "0o": []}
        for (_, ir), sl in zip(self.in_irreps, self.in_irreps.slices()):
            value = in_[..., sl]
            if ir[0] == 1:
                value = value.reshape(*value.shape[:-1], -1, 3)
            in_dict[str(ir)] = value
        sh_0e, sh_1o = sh[..., 0], sh[..., 1:]
        if "0e" in in_dict:
            out_dict["0e"].append(in_dict["0e"] * sh_0e.unsqueeze(-1))
            out_dict["1o"].append(in_dict["0e"].unsqueeze(-1) * sh_1o.unsqueeze(-2))
        if "1o" in in_dict:
            out_dict["0e"].append((in_dict["1o"] * sh_1o.unsqueeze(-2)).sum(-1) / math.sqrt(3))
            out_dict["1o"].append(in_dict["1o"] * sh_0e.unsqueeze(-1).unsqueeze(-1))
            out_dict["1e"].append(torch.linalg.cross(in_dict["1o"], sh_1o.unsqueeze(-2), dim=-1) / math.sqrt(2))
        if "1e" in in_dict:
            out_dict["1o"].append(torch.linalg.cross(in_dict["1e"], sh_1o.unsqueeze(-2), dim=-1) / math.sqrt(2))
            out_dict["1e"].append(in_dict["1e"] * sh_0e.unsqueeze(-1).unsqueeze(-1))
            out_dict["0o"].append((in_dict["1e"] * sh_1o.unsqueeze(-2)).sum(-1) / math.sqrt(3))
        if "0o" in in_dict:
            out_dict["1e"].append(in_dict["0o"].unsqueeze(-1) * sh_1o.unsqueeze(-2))
            out_dict["0o"].append(in_dict["0o"] * sh_0e.unsqueeze(-1))
        weight_dict: dict[str, Tensor] = {}
        start = 0
        for key, (in_size, output_size) in self.weight_shapes.items():
            weight_dict[key] = weight[..., start : start + in_size * output_size].reshape(
                list(weight.shape)[:-1] + [in_size, output_size]
            ) / math.sqrt(max(in_size, 1))
            start += in_size * output_size
        if out_dict["0e"]:
            cat0e = torch.cat(out_dict["0e"], dim=-1)
            out_dict["0e"] = [torch.matmul(cat0e.unsqueeze(-2), weight_dict["0e"]).squeeze(-2)]
        if out_dict["1o"]:
            cat1o = torch.cat(out_dict["1o"], dim=-2)
            tmp = (cat1o.unsqueeze(-2) * weight_dict["1o"].unsqueeze(-1)).sum(-3)
            out_dict["1o"] = [tmp.reshape(*tmp.shape[:-2], -1)]
        if out_dict["1e"]:
            cat1e = torch.cat(out_dict["1e"], dim=-2)
            tmp = (cat1e.unsqueeze(-2) * weight_dict["1e"].unsqueeze(-1)).sum(-3)
            out_dict["1e"] = [tmp.reshape(*tmp.shape[:-2], -1)]
        if out_dict["0o"]:
            cat0o = torch.cat(out_dict["0o"], dim=-1)
            out_dict["0o"] = [torch.matmul(cat0o.unsqueeze(-2), weight_dict["0o"]).squeeze(-2)]
        out: list[Tensor] = []
        for _, ir in self.out_irreps:
            out.append(out_dict[str(ir)][0])
        return torch.cat(out, dim=-1) if out else weight.new_zeros(*weight.shape[:-1], 0)


def _edge_weight_network(
    input_size: int,
    hidden_size: int,
    output_size: int,
    num_layers: int,
    dropout: float,
    activation: str = "relu",
) -> nn.Sequential:
    r"""Return a feed-forward edge-weight block with ``num_layers`` affine stages."""
    activation_cls = {"relu": nn.ReLU, "silu": nn.SiLU}[activation]
    assert num_layers >= 2
    sequential: list[nn.Module] = [nn.Linear(input_size, hidden_size), activation_cls(), nn.Dropout(dropout)]
    for _ in range(num_layers - 2):
        sequential += [nn.Linear(hidden_size, hidden_size), activation_cls(), nn.Dropout(dropout)]
    sequential += [nn.Linear(hidden_size, output_size)]
    return nn.Sequential(*sequential)


def _scatter_tensor_product_groups(
    tp: TensorProduct | FasterTensorProduct,
    fc_layer: nn.Module,
    node_attr: Tensor,
    edge_index: Tensor,
    edge_attr_groups: Sequence[Tensor],
    edge_sh: Tensor,
    num_output_nodes: int,
    reduce: str = "mean",
    edge_weight: float | Tensor = 1.0,
) -> Tensor:
    r"""Tensor product followed by grouped scatter reduction, avoiding one large concatenation."""
    assert reduce in {"mean", "sum"}, "Only mean and sum reductions are supported"
    device, dtype = node_attr.device, node_attr.dtype
    scatter_index, gather_index = edge_index
    assert sum(group.shape[0] for group in edge_attr_groups) == edge_index.shape[1], "edge groups must cover edge_index"
    output = torch.zeros((num_output_nodes, tp.irreps_out.dim), device=device, dtype=dtype)
    group_start = 0
    for group_index, group in enumerate(edge_attr_groups):
        group_stop = group_start + group.shape[0]
        group_slice = slice(group_start, group_stop)
        group_scatter_index = scatter_index[group_slice]
        group_gather_index = gather_index[group_slice]
        weight_network = fc_layer[group_index] if isinstance(fc_layer, nn.ModuleList) else fc_layer
        path_weights = weight_network(group)
        if isinstance(edge_weight, Tensor) and edge_weight.ndim > 0:
            path_weights = path_weights * edge_weight[group_slice].to(device=device, dtype=dtype)
        else:
            path_weights = path_weights * edge_weight
        summand = tp(node_attr[group_gather_index], edge_sh[group_slice], path_weights)
        output = output + scatter(summand, group_scatter_index, dim=0, dim_size=num_output_nodes, reduce="sum")
        group_start = group_stop
    if reduce == "mean":
        counts = torch.bincount(scatter_index, minlength=num_output_nodes)
        output = output / counts.clamp_min(1).to(dtype=output.dtype)[:, None]
    return output
