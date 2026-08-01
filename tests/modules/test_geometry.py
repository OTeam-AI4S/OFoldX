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
from danling.tensors import NestedTensor

from ofoldx.modules.geometry import (
    apply_inverse_rigid_transform,
    apply_rigid_transform,
    kabsch_transform,
    neighbor_atom_distances,
    normalize_vectors,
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

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestNeighborAtomDistances:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(("nr", "nk"), [(5, 2), (2, 2), (5, 0)])
    def test_dense_order_and_gradients(self, dtype: torch.dtype, nr: int, nk: int) -> None:
        values = torch.randn(nr, 2, 3, 3, dtype=dtype).transpose(0, 1)
        indices = (torch.arange(2 * nr * nk).reshape(2, nr, nk) * 2 + 1) % nr
        actual_in, ref_in = values.clone().requires_grad_(), values.clone().requires_grad_()
        actual = neighbor_atom_distances(actual_in, indices, eps=1e-6)
        gathered = torch.stack([ref_in[b][idx] for b, idx in enumerate(indices)])
        expected = ((ref_in[:, :, None, :, None, :] - gathered[:, :, :, None, :, :]).square().sum(-1) + 1e-6).sqrt()

        assert actual.shape == (2, nr, nk, 3, 3) and actual.dtype == dtype
        torch.testing.assert_close(actual, expected)
        cot = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad((actual * cot).sum(), actual_in)[0],
            torch.autograd.grad((expected * cot).sum(), ref_in)[0],
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_nested_residue_axis(self, dtype: torch.dtype) -> None:
        parts = (torch.randn(3, 4, 3, dtype=dtype), torch.randn(5, 4, 3, dtype=dtype))
        idxs = (torch.tensor([[2, 0], [0, 2], [1, 1]]), torch.tensor([[4, 0], [3, 2], [0, 4], [1, 2], [2, 3]]))
        actual = neighbor_atom_distances(NestedTensor(parts, ragged_dims=(0,)), NestedTensor(idxs, ragged_dims=(0,)))
        expected = torch.cat(
            [neighbor_atom_distances(p[None], i[None]).squeeze(0) for p, i in zip(parts, idxs, strict=True)]
        )
        assert isinstance(actual, NestedTensor) and actual.element_sizes().tolist() == [[3, 2, 4, 4], [5, 2, 4, 4]]
        torch.testing.assert_close(actual.values(), expected)


class TestSmoothedVectorNorm:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("keepdim", [False, True])
    def test_rectangular_nested_norm(self, dtype: torch.dtype, keepdim: bool) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        parts = [torch.eye(3, device=device, dtype=dtype, requires_grad=True) for _ in range(2)]
        vectors = NestedTensor(parts, ragged_dims=(), batch_first=False)
        actual = smoothed_vector_norm(vectors, eps=0, keepdim=keepdim)
        assert actual.ragged_dims == () and not actual.batch_first
        expected = torch.ones((3, 2, 1) if keepdim else (3, 2), device=device, dtype=dtype)
        torch.testing.assert_close(actual.tensor, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.values().sum(), parts), tuple(parts))

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("eps", [0.0, 1e-6])
    @pytest.mark.parametrize("keepdim", [False, True])
    def test_values_and_gradients(self, dtype: torch.dtype, eps: float, keepdim: bool) -> None:
        hi, lo = (100.0, 1e-2) if dtype in (torch.float16, torch.bfloat16) else (1e4, 1e-4)
        vectors = torch.tensor(
            [[0.0, 0.0, 0.0], [lo, -lo / 2, 0.0], [hi, -hi / 2, hi / 4]], dtype=dtype, requires_grad=True
        )
        actual = smoothed_vector_norm(vectors, eps=eps, keepdim=keepdim)
        expected = torch.tensor(
            [math.hypot(*r, math.sqrt(eps)) for r in vectors.detach().double().tolist()], dtype=torch.float64
        )
        if keepdim:
            expected = expected.unsqueeze(-1)
        tol = {torch.float64: 1e-11, torch.float32: 1e-5, torch.float16: 6e-3, torch.bfloat16: 4e-2}[dtype]

        assert actual.dtype == dtype and torch.isfinite(actual).all()
        torch.testing.assert_close(actual.double(), expected, rtol=tol, atol=1e-7)
        upstream = torch.full_like(actual, hi)
        grad = torch.autograd.grad(actual, vectors, upstream)[0]
        norms = expected.reshape(-1, 1)
        direction = vectors.detach().double() / torch.where(norms == 0, 1.0, norms)
        torch.testing.assert_close(grad, (direction * upstream.double().reshape(-1, 1)).to(dtype), rtol=tol, atol=0)
        assert smoothed_vector_norm(torch.empty(2, 0, 3, dtype=dtype), eps=eps).shape == (2, 0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.autocast(device, dtype=torch.bfloat16):
            eager_out = smoothed_vector_norm(vectors.detach().to(device), eps=eps, keepdim=keepdim, backend="eager")
        assert eager_out.dtype == dtype

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        ("layout", "batch_first"),
        [("sampled", True), ("canonical", False), ("transposed", False), ("double", True)],
    )
    def test_nested_layouts_and_compile(self, dtype: torch.dtype, layout: str, batch_first: bool) -> None:
        shapes = {"sampled": (3, 2, 3), "canonical": (2, 2, 3), "transposed": (2, 3, 2), "double": (2, 2, 3)}
        zero_shapes = {k: (v[0], 0, v[2]) if k == "sampled" else (0, v[1], v[2]) for k, v in shapes.items()}
        parts = [torch.randn(s, dtype=dtype, requires_grad=True) for s in (zero_shapes[layout], shapes[layout])]
        ragged = (1,) if layout == "sampled" else (0, 1) if layout == "double" else (0,)
        source = NestedTensor(parts, ragged_dims=ragged, batch_first=batch_first)
        vectors = [p.movedim(1, -1) for p in parts] if layout == "transposed" else parts
        if layout == "transposed":
            source = source.movedim(2, -1)

        result = smoothed_vector_norm(source, eps=0.125)
        expected = [(v.square().sum(-1) + 0.125).sqrt() for v in vectors]
        for got, want in zip(result.unbind(0 if batch_first else 1), expected, strict=True):
            torch.testing.assert_close(got, want)
        for got, want in zip(
            torch.autograd.grad(result.values().sum(), parts),
            torch.autograd.grad(sum(p.sum() for p in expected), parts),
            strict=True,
        ):
            torch.testing.assert_close(got, want)

        dense = torch.randn(2, 3, dtype=dtype, requires_grad=True)
        compiled = torch.compile(smoothed_vector_norm, backend="aot_eager", fullgraph=True, dynamic=True)
        torch.testing.assert_close(compiled(dense, eps=1e-6, backend="eager"), (dense.square().sum(-1) + 1e-6).sqrt())


class TestQuaternion:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_normalization_and_gauge_invariance(self, dtype: torch.dtype) -> None:
        quats = torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, -3, 2, 1], [0.3, -1, 2, -3]], dtype=dtype
        )
        tol = {torch.float64: 2e-14, torch.float32: 2e-6, torch.float16: 8e-3, torch.bfloat16: 4e-2}[dtype]
        unit = normalize_vectors(quats)
        torch.testing.assert_close(
            unit.double().norm(dim=-1), torch.ones(len(quats), dtype=torch.float64), rtol=tol, atol=tol
        )
        rots = quaternion_to_rotation(quats)
        rec = rotation_to_quaternion(rots)

        torch.testing.assert_close(
            rots.double() @ rots.double().mT, torch.eye(3, dtype=torch.float64).expand_as(rots), rtol=tol, atol=tol
        )
        torch.testing.assert_close(quaternion_to_rotation(-quats), rots, rtol=tol, atol=tol)
        torch.testing.assert_close(quaternion_to_rotation(rec), rots, rtol=tol, atol=tol)
        assert (rec[..., 0] >= 0).all() and rec[4, 1] > 0

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_roundtrip_gradients_near_pi(self, dtype: torch.dtype) -> None:
        raw = torch.tensor(
            [
                [1.0, 1.0, 2.0, -3.0],
                [0.5, 1.0, 2.0, -3.0],
                [1e-6, 1.0, 2.0, -3.0],
                [0.0, 1.0, 2.0, -3.0],
                [-1e-6, 1.0, 2.0, -3.0],
            ],
            dtype=dtype,
            requires_grad=True,
        )
        rotations = unit_quaternion_to_rotation(normalize_vectors(raw))
        reconstructed = quaternion_to_rotation(rotation_to_quaternion(rotations))
        cot = torch.randn_like(reconstructed)
        tol = 3e-13 if dtype == torch.float64 else 2e-5
        torch.testing.assert_close(reconstructed, rotations, rtol=tol, atol=tol)
        torch.testing.assert_close(
            torch.autograd.grad((reconstructed * cot).sum(), raw, retain_graph=True)[0],
            torch.autograd.grad((rotations * cot).sum(), raw)[0],
            rtol=tol,
            atol=tol,
        )

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_uniform_random_and_compile(self, dtype: torch.dtype) -> None:
        r1 = uniform_random_rotation(4, dtype=dtype, generator=torch.Generator().manual_seed(1016))
        r2 = uniform_random_rotation(4, dtype=dtype, generator=torch.Generator().manual_seed(1016))
        tol = {torch.float64: 1e-12, torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 4e-2}[dtype]
        torch.testing.assert_close(r1, r2)
        torch.testing.assert_close(
            r1.double() @ r1.double().mT, torch.eye(3, dtype=torch.float64).expand_as(r1), rtol=tol, atol=tol
        )
        torch.testing.assert_close(
            torch.linalg.det(r1.double()), torch.ones(4, dtype=torch.float64), rtol=tol, atol=tol
        )
        fn = lambda x: uniform_random_rotation(torch.numel(x[..., 0, 0]), device=x.device, dtype=x.dtype)  # noqa: E731
        assert torch.compile(fn, backend="eager", dynamic=True, fullgraph=True)(
            torch.ones(2, 4, 5, 3, dtype=dtype)
        ).shape == (8, 3, 3)


class TestRigidTransform:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        ("point_shape", "frame_shape"),
        [((2, 5, 7, 3), (2, 5)), ((2, 5, 4, 7, 3), (2, 5, 1)), ((2, 5, 0, 3), (2, 5))],
    )
    def test_forward_inverse_and_gradients(
        self, dtype: torch.dtype, point_shape: tuple[int, ...], frame_shape: tuple[int, ...]
    ) -> None:
        points = torch.randn(point_shape, dtype=dtype, requires_grad=True)
        rotation = quaternion_to_rotation(torch.randn(*frame_shape, 4, dtype=dtype)).requires_grad_()
        translation = torch.randn(*frame_shape, 3, dtype=dtype, requires_grad=True)

        transformed = apply_rigid_transform(points, rotation, translation)
        expected = points @ rotation.mT + translation.unsqueeze(-2)
        torch.testing.assert_close(transformed, expected)
        torch.testing.assert_close(apply_inverse_rigid_transform(transformed, rotation, translation), points)
        torch.testing.assert_close(rotate_vectors(points, rotation), points @ rotation)
        cot = torch.randn_like(transformed)
        for got, want in zip(
            torch.autograd.grad((transformed * cot).sum(), (points, rotation, translation), retain_graph=True),
            torch.autograd.grad((expected * cot).sum(), (points, rotation, translation)),
            strict=True,
        ):
            torch.testing.assert_close(got, want)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_local_frames_and_cbeta(self, dtype: torch.dtype) -> None:
        v1 = torch.zeros(2, 3, dtype=dtype, requires_grad=True)
        v2 = torch.zeros(2, 3, dtype=dtype, requires_grad=True)
        frame = rotation_from_two_vectors(v1, v2)
        assert torch.count_nonzero(frame) == 0 and all(
            torch.isfinite(g).all() for g in torch.autograd.grad(frame.sum(), (v1, v2))
        )
        tol = {torch.float64: 1e-12, torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        frame_tol = max(tol, 1e-8)
        torch.testing.assert_close(
            rotation_from_two_vectors(
                torch.tensor([2.0, 0.0, 0.0], dtype=dtype), torch.tensor([1.0, 3.0, 0.0], dtype=dtype)
            ),
            torch.eye(3, dtype=dtype),
            rtol=frame_tol,
            atol=frame_tol,
        )
        cb = virtual_beta_carbon(
            torch.tensor([[0.0, 0.0, 0.0]], dtype=dtype),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype),
            torch.tensor([[1.0, 1.0, 0.0]], dtype=dtype),
        )
        torch.testing.assert_close(
            cb, torch.tensor([[1.56802827, -0.54067466, -0.58273431]], dtype=dtype), rtol=tol, atol=tol
        )


class TestRigidAlignment:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_weighted_align_and_detached(self, dtype: torch.dtype) -> None:
        source = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
            dtype=dtype,
            requires_grad=True,
        )
        known = source.new_tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        target = (source.detach() @ known.mT + source.new_tensor([2.0, -1.0, 4.0])).requires_grad_()
        weight = source.new_tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)

        aligned = weighted_rigid_align(source=source, target=target, weight=weight)
        rotation, src_c, tgt_c = rigid_alignment_transform(source=source, target=target, weight=weight)
        assert not aligned.requires_grad and not rotation.requires_grad
        torch.testing.assert_close(aligned, target, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close((source - src_c) @ rotation.mT + tgt_c, target, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        ("dtype", "scale", "tol"),
        [(torch.float32, 1e-3, 2e-5), (torch.float32, 1e3, 2e-5), (torch.float64, 1e6, 1e-11)],
    )
    def test_kabsch_weight_scale_invariance(self, dtype: torch.dtype, scale: float, tol: float) -> None:
        source = torch.tensor([[0, 0, 0], [1, 2, 0], [2, -1, 3], [4, 0, -2], [-1, 5, 1], [3, 2, 4]], dtype=dtype)
        rot = source.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        target = source @ rot.mT + source.new_tensor([7, -4, 2])
        fitted, c1, c2 = kabsch_transform(source=source, target=target, weight=torch.arange(1, 7, dtype=dtype) * scale)
        torch.testing.assert_close(fitted, rot, rtol=tol, atol=tol)
        torch.testing.assert_close((source - c1) @ fitted.mT + c2, target, rtol=tol, atol=tol)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cuda_tf32_precision(self) -> None:
        target = torch.tensor(
            [
                [3.421875, -1.78125, -0.03125],
                [-3.203125, 2.234375, -0.03125],
                [-2.3125, 3.21875, 0.03125],
                [-3.046875, 2.53125, 0.015625],
            ],
            device="cuda",
            dtype=torch.float32,
        )
        source = target[:, [1, 2, 0]].expand(24, -1, -1) + target.new_tensor([64, -128, 32])
        precision, allow_tf32 = torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32
        try:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            rotation, _, _ = rigid_alignment_transform(
                source=source, target=target, weight=target.new_ones(4), backend="eager"
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.set_float32_matmul_precision(precision)
        torch.testing.assert_close(
            rotation, target.new_tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]]).expand(24, -1, -1), rtol=0, atol=3e-6
        )
