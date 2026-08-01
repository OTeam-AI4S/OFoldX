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

import math

import pytest
import torch

from ofoldx.functions.geometry import (
    apply_inverse_rigid_transform,
    apply_rigid_transform,
    coordinate_distogram,
    kabsch_transform,
    modify_conformer_batch,
    modify_conformer_torsion_angles,
    neighbor_atom_distances,
    normalize_vectors,
    pairwise_distance,
    quaternion_to_matrix,
    quaternion_to_rotation,
    rigid_alignment_transform,
    rotate_vectors,
    rotation_from_two_vectors,
    rotation_to_quaternion,
    smoothed_vector_norm,
    uniform_random_rotation,
    unit_quaternion_to_rotation,
    virtual_beta_carbon,
    weighted_rigid_align,
)


class TestNeighborAtomDistances:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_values_and_gradients(self, dtype: torch.dtype) -> None:
        values = torch.randn(2, 5, 3, 3, dtype=dtype)
        indices = (torch.arange(20).reshape(2, 5, 2) * 2 + 1) % 5
        actual_in, ref_in = values.clone().requires_grad_(), values.clone().requires_grad_()
        actual = neighbor_atom_distances(actual_in, indices, eps=1e-6)
        gathered = torch.stack([ref_in[b][idx] for b, idx in enumerate(indices)])
        expected = ((ref_in[:, :, None, :, None, :] - gathered[:, :, :, None, :, :]).square().sum(-1) + 1e-6).sqrt()

        assert actual.shape == (2, 5, 2, 3, 3) and actual.dtype == dtype
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), actual_in)[0],
            torch.autograd.grad(expected.square().sum(), ref_in)[0],
        )


class TestSmoothedVectorNorm:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("eps", [0.0, 1e-6])
    def test_values_and_gradients(self, dtype: torch.dtype, eps: float) -> None:
        vectors = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 2.0]], dtype=dtype, requires_grad=True)
        actual = smoothed_vector_norm(vectors, eps=eps)
        expected = torch.tensor([math.sqrt(eps), math.sqrt(9.0 + eps)], dtype=dtype)

        assert actual.dtype == dtype and torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected)
        grad = torch.autograd.grad(actual.sum(), vectors)[0]
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad[0]) == 0


class TestQuaternion:
    @pytest.mark.parametrize("scale", [300.0, 1e-4], ids=["large", "small"])
    def test_scaled_half_turn(self, scale: float) -> None:
        quaternion = torch.tensor([0.0, scale, 0.0, 0.0], dtype=torch.float16)
        expected = torch.diag(quaternion.new_tensor([1.0, -1.0, -1.0]))
        torch.testing.assert_close(quaternion_to_matrix(quaternion), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_roundtrip_and_gradients(self, dtype: torch.dtype) -> None:
        tol = 1e-12 if dtype == torch.float64 else 2e-5
        quats = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [0.0, -3.0, 2.0, 1.0], [1e-6, 1.0, 2.0, -3.0]],
            dtype=dtype,
            requires_grad=True,
        )
        rots = unit_quaternion_to_rotation(normalize_vectors(quats))
        rec = rotation_to_quaternion(rots)
        reconstructed = quaternion_to_rotation(rec)

        torch.testing.assert_close(reconstructed, rots, rtol=tol, atol=tol)
        torch.testing.assert_close(quaternion_to_rotation(-quats.detach()), rots.detach(), rtol=tol, atol=tol)
        torch.testing.assert_close(
            torch.autograd.grad(reconstructed.square().sum(), quats, retain_graph=True)[0],
            torch.autograd.grad(rots.square().sum(), quats)[0],
            rtol=tol,
            atol=tol,
        )

    def test_uniform_random_rotation(self) -> None:
        r1 = uniform_random_rotation(4, dtype=torch.float64, generator=torch.Generator().manual_seed(1016))
        r2 = uniform_random_rotation(4, dtype=torch.float64, generator=torch.Generator().manual_seed(1016))
        torch.testing.assert_close(r1, r2)
        torch.testing.assert_close(r1 @ r1.mT, torch.eye(3, dtype=torch.float64).expand_as(r1))
        torch.testing.assert_close(torch.linalg.det(r1), torch.ones(4, dtype=torch.float64))


class TestRigidTransform:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_inverse_and_gradients(self, dtype: torch.dtype) -> None:
        points = torch.randn(2, 5, 7, 3, dtype=dtype, requires_grad=True)
        rotation = quaternion_to_rotation(torch.randn(2, 5, 4, dtype=dtype)).requires_grad_()
        translation = torch.randn(2, 5, 3, dtype=dtype, requires_grad=True)

        transformed = apply_rigid_transform(points, rotation, translation)
        expected = points @ rotation.mT + translation.unsqueeze(-2)
        torch.testing.assert_close(transformed, expected)
        torch.testing.assert_close(apply_inverse_rigid_transform(transformed, rotation, translation), points)
        torch.testing.assert_close(rotate_vectors(points, rotation), points @ rotation)
        for got, want in zip(
            torch.autograd.grad(transformed.square().sum(), (points, rotation, translation), retain_graph=True),
            torch.autograd.grad(expected.square().sum(), (points, rotation, translation)),
            strict=True,
        ):
            torch.testing.assert_close(got, want)

    def test_local_frames_and_cbeta(self) -> None:
        frame = rotation_from_two_vectors(torch.tensor([2.0, 0.0, 0.0]), torch.tensor([1.0, 3.0, 0.0]))
        torch.testing.assert_close(frame, torch.eye(3), rtol=1e-5, atol=1e-5)
        cb = virtual_beta_carbon(
            torch.tensor([[0.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 1.0, 0.0]]),
        )
        torch.testing.assert_close(cb, torch.tensor([[1.56802827, -0.54067466, -0.58273431]]), rtol=1e-5, atol=1e-5)


class TestRigidAlignment:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_weighted_and_kabsch_alignment(self, dtype: torch.dtype) -> None:
        source = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
            dtype=dtype,
            requires_grad=True,
        )
        known = source.new_tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        target = (source.detach() @ known.mT + source.new_tensor([2.0, -1.0, 4.0])).requires_grad_()
        weight = source.new_tensor([1.0, 2.0, 3.0, 4.0])

        aligned = weighted_rigid_align(source=source, target=target, weight=weight)
        rotation, src_c, tgt_c = rigid_alignment_transform(source=source, target=target, weight=weight)
        fitted, k_src, k_tgt = kabsch_transform(source=source.detach(), target=target.detach(), weight=weight)

        assert not aligned.requires_grad and not rotation.requires_grad
        torch.testing.assert_close(aligned, target, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close((source - src_c) @ rotation.mT + tgt_c, target, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close((source.detach() - k_src) @ fitted.mT + k_tgt, target.detach(), rtol=1e-4, atol=1e-4)


class TestConformer:
    def test_torsion_and_rigid_updates(self) -> None:
        coordinates = torch.tensor([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=torch.float64)
        angles = coordinates.new_tensor([[math.pi / 2], [-math.pi / 2]])
        rotated = modify_conformer_torsion_angles(
            coordinates.expand(2, -1, -1), torch.tensor([[0], [1]]), torch.tensor([[False, True, True]]), angles
        )
        expected = coordinates.repeat(2, 1, 1)
        expected[:, 2] = coordinates.new_tensor([[0, 1, 0], [0, -1, 0]])
        torch.testing.assert_close(rotated, expected)

        segment = torch.tensor([[[1, 0, 0], [3, 0, 0]]], dtype=torch.float64)
        updated = modify_conformer_batch(
            segment,
            segment.new_tensor([[0, 0, 1]]),
            segment.new_tensor([[0, 0, math.pi / 2]]),
            edge_index=torch.empty(2, 0, dtype=torch.long),
            rotation_mask=torch.empty(0, 2, dtype=torch.bool),
        )
        torch.testing.assert_close(updated, segment.new_tensor([[[2, -1, 1], [2, 1, 1]]]))


class TestPairwiseDistance:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_values_and_gradients(self, dtype: torch.dtype) -> None:
        query = (torch.arange(24, dtype=dtype).reshape(2, 4, 3) / 4).requires_grad_()
        key = (torch.arange(9, dtype=dtype).reshape(1, 3, 3) / 2 + 1).requires_grad_()
        rq, rk = query.detach().clone().requires_grad_(), key.detach().clone().requires_grad_()

        actual = pairwise_distance(query, key)
        expected = torch.linalg.vector_norm(rq.unsqueeze(-2) - rk.unsqueeze(-3), dim=-1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), (query, key)),
            torch.autograd.grad(expected.square().sum(), (rq, rk)),
        )


class TestCoordinateDistogram:
    def test_open_intervals(self) -> None:
        x = torch.tensor([0.0, 2.0, 3.0, 4.0, 20.0, 300.0, torch.nan])
        positions = torch.stack((x, torch.zeros_like(x), torch.zeros_like(x)), -1)
        result = coordinate_distogram(positions, min_distance=2, max_distance=20, num_bins=10)

        distances = (x.double()[:, None] - x.double()[None, :]).abs().unsqueeze(-1)
        edges = torch.tensor([*range(2, 21, 2), 10000])
        expected = (distances > edges[:-1]) & (distances < edges[1:])
        torch.testing.assert_close(result, expected.to(x.dtype))
