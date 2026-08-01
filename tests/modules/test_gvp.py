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
from danling.tensors import NestedTensor

from ofoldx.modules.gvp import Gvp, GvpDropout, GvpLayerNorm

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
TOLERANCES = {
    torch.float64: {"rtol": 1e-11, "atol": 1e-11},
    torch.float32: {"rtol": 1e-5, "atol": 1e-6},
    torch.float16: {"rtol": 6e-3, "atol": 6e-3},
    torch.bfloat16: {"rtol": 6e-2, "atol": 6e-2},
}


def random_rotation(dtype: torch.dtype) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.to(dtype=dtype)


class TestGvp:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_equivariance_and_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = Gvp((4, 3), (5, 2)).to(dtype=dtype)
        scalar = torch.randn(2, 4, dtype=dtype, requires_grad=True)
        vector = torch.randn(2, 3, 3, dtype=dtype)
        vector[0] = 0
        vector.requires_grad_()
        rotation = random_rotation(dtype)

        scalar_out, vector_out = module((scalar, vector))
        rotated_scalar, rotated_vector = module((scalar, vector @ rotation))
        torch.testing.assert_close(rotated_scalar, scalar_out, **TOLERANCES[dtype])
        torch.testing.assert_close(rotated_vector, vector_out @ rotation, **TOLERANCES[dtype])

        grads = torch.autograd.grad(scalar_out.sum() + vector_out.sum(), (scalar, vector, *module.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)

    def test_scalar_only_modes(self) -> None:
        scalar = torch.randn(2, 4, requires_grad=True)
        vector = torch.randn(2, 3, 3, requires_grad=True)

        pure_scalar = Gvp((4, 0), (5, 0))(scalar)
        assert isinstance(pure_scalar, torch.Tensor) and pure_scalar.shape == (2, 5)

        spawned_scalar, spawned_vector = Gvp((4, 0), (5, 2))(scalar)
        assert spawned_scalar.shape == (2, 5) and torch.count_nonzero(spawned_vector) == 0

        collapsed = Gvp((4, 3), (5, 0))((scalar, vector))
        assert isinstance(collapsed, torch.Tensor) and collapsed.shape == (2, 5)

    def test_nested(self) -> None:
        torch.manual_seed(1016)
        scalars = [torch.randn(2, 4), torch.randn(3, 4)]
        vectors = [torch.randn(2, 3, 3), torch.randn(3, 3, 3)]
        nested_scalar = NestedTensor(scalars)
        nested_vector = NestedTensor(vectors)

        module = Gvp((4, 3), (5, 2))
        scalar_out, vector_out = module((nested_scalar, nested_vector))
        assert isinstance(scalar_out, NestedTensor) and isinstance(vector_out, NestedTensor)
        for index, (scalar, vector) in enumerate(zip(scalars, vectors, strict=True)):
            expected_scalar, expected_vector = module((scalar, vector))
            torch.testing.assert_close(scalar_out[index], expected_scalar)
            torch.testing.assert_close(vector_out[index], expected_vector)

        spawner = Gvp((4, 0), (5, 2))
        spawned_scalar, spawned_vector = spawner(nested_scalar)
        assert isinstance(spawned_scalar, NestedTensor) and isinstance(spawned_vector, NestedTensor)
        assert torch.count_nonzero(spawned_vector.values()) == 0
        for index, scalar in enumerate(scalars):
            expected_scalar, expected_vector = spawner(scalar)
            torch.testing.assert_close(spawned_scalar[index], expected_scalar)
            torch.testing.assert_close(spawned_vector[index], expected_vector)


class TestGvpDropout:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("probability", [0.0, 0.4, 1.0])
    @pytest.mark.parametrize("training", [False, True])
    def test_whole_vector_channel_masking(self, dtype: torch.dtype, probability: float, training: bool) -> None:
        module = GvpDropout(probability).train(training)
        scalar = torch.randn(3, 4, dtype=dtype, requires_grad=True)
        vector = (torch.randn(3, 5, 3, dtype=dtype) + 2.0).requires_grad_()

        torch.manual_seed(1016)
        scalar_out, vector_out = module((scalar, vector))
        if not training or probability == 0.0:
            torch.testing.assert_close(scalar_out, scalar)
            torch.testing.assert_close(vector_out, vector)
        elif probability == 1.0:
            assert torch.count_nonzero(scalar_out) == 0 and torch.count_nonzero(vector_out) == 0
        else:
            factor = vector_out.double() / vector.double()
            torch.testing.assert_close(factor, factor[..., :1].expand_as(factor), **TOLERANCES[dtype])

        grads = torch.autograd.grad(scalar_out.sum() + vector_out.sum(), (scalar, vector))
        assert all(torch.isfinite(g).all() for g in grads)
        assert module.eval()(scalar).shape == (3, 4)

    def test_nested(self) -> None:
        scalar = NestedTensor([torch.randn(2, 4), torch.randn(3, 4)])
        vector = NestedTensor([torch.randn(2, 5, 3) + 2.0, torch.randn(3, 5, 3) + 2.0])

        module = GvpDropout(0.4).train()
        scalar_out, vector_out = module((scalar, vector))
        assert isinstance(scalar_out, NestedTensor) and isinstance(vector_out, NestedTensor)
        factor = vector_out.values().double() / vector.values().double()
        torch.testing.assert_close(factor, factor[..., :1].expand_as(factor))

        eval_scalar, eval_vector = module.eval()((scalar, vector))
        assert isinstance(eval_scalar, NestedTensor) and isinstance(eval_vector, NestedTensor)
        torch.testing.assert_close(eval_scalar.values(), scalar.values())
        torch.testing.assert_close(eval_vector.values(), vector.values())
        assert isinstance(module.eval()(scalar), NestedTensor)


class TestGvpLayerNorm:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_rms_floor_and_equivariance(self, dtype: torch.dtype) -> None:
        module = GvpLayerNorm((4, 3)).to(dtype=dtype)
        scalar = torch.randn(3, 4, dtype=dtype, requires_grad=True)
        vector = torch.tensor(
            [
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [2e-4, 0, 0], [4e-4, 0, 0]],
                [[50, 50, 50], [20, 10, 5], [-30, 40, 10]],
            ],
            dtype=dtype,
            requires_grad=True,
        )
        rotation = random_rotation(dtype)

        scalar_out, vector_out = module((scalar, vector))
        rotated_scalar, rotated_vector = module((scalar, vector @ rotation))
        assert torch.isfinite(scalar_out).all() and torch.isfinite(vector_out).all()
        assert torch.count_nonzero(vector_out[0]) == 0
        torch.testing.assert_close(rotated_scalar, scalar_out, **TOLERANCES[dtype])
        torch.testing.assert_close(rotated_vector, vector_out @ rotation, **TOLERANCES[dtype])

        grads = torch.autograd.grad(scalar_out.sum() + vector_out.sum(), (scalar, vector, *module.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)
        assert GvpLayerNorm((4, 0)).to(dtype=dtype)(scalar).shape == (3, 4)

    def test_backend_and_public_export(self) -> None:
        from ofoldx.modules import Gvp, GvpDropout
        from ofoldx.modules import GvpLayerNorm as PublicGvpLayerNorm

        assert (Gvp, GvpDropout, PublicGvpLayerNorm) == (Gvp, GvpDropout, GvpLayerNorm)
        module = GvpLayerNorm((4, 3), backend="eager")
        assert module.backend == "eager"
        assert module.scalar_norm.backend == "eager"

    def test_nested(self) -> None:
        torch.manual_seed(1016)
        scalars = [torch.randn(2, 4), torch.randn(3, 4)]
        vectors = [torch.randn(2, 3, 3), torch.randn(3, 3, 3)]
        nested_scalar = NestedTensor(scalars)
        nested_vector = NestedTensor(vectors)

        module = GvpLayerNorm((4, 3))
        scalar_out, vector_out = module((nested_scalar, nested_vector))
        assert isinstance(scalar_out, NestedTensor) and isinstance(vector_out, NestedTensor)
        for index, (scalar, vector) in enumerate(zip(scalars, vectors, strict=True)):
            expected_scalar, expected_vector = module((scalar, vector))
            torch.testing.assert_close(scalar_out[index], expected_scalar)
            torch.testing.assert_close(vector_out[index], expected_vector)

        scalar_only = GvpLayerNorm((4, 0))(nested_scalar)
        assert isinstance(scalar_only, NestedTensor)
