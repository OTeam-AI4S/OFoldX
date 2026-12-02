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

r"""Behavior of ofoldx.metrics.lddt.atom."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from ofoldx.metrics import distance_lddt, lddt

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestAtomLddt:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_isometry_invariance(
        self, dtype: torch.dtype, helix_trace: Tensor, rigid_transform: tuple[Tensor, Tensor]
    ) -> None:
        rotation, translation = rigid_transform
        helix_trace = helix_trace.to(dtype)
        transformed = helix_trace @ rotation.to(dtype).T + translation.to(dtype)
        mirrored = helix_trace * torch.tensor([-1.0, 1.0, 1.0], dtype=helix_trace.dtype)
        assert lddt(transformed, helix_trace).item() == pytest.approx(1.0)
        assert lddt(mirrored, helix_trace).item() == pytest.approx(1.0)

    @pytest.mark.parametrize(("dtype", "point"), [(torch.float32, [2, 8.2, 12.4]), (torch.float64, [2, 4.4, 14.2])])
    def test_cutoff_representation(self, dtype: torch.dtype, point: list[float]) -> None:
        coords = torch.tensor([[0, 0, 0], point], dtype=dtype)
        expected = lddt(coords, coords, cutoff=15.0)
        for cutoff in (coords.new_tensor(15.0), coords.new_full((2, 2), 15.0)):
            torch.testing.assert_close(lddt(coords, coords, cutoff=cutoff), expected, equal_nan=True)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_vmap_and_compile(self, dtype: torch.dtype) -> None:
        reference = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=dtype)
        batch = torch.stack((reference, reference + 1.0))
        mapped = torch.vmap(lambda pred: lddt(pred, reference))(batch)
        compiled = torch.compile(lddt, backend="aot_eager", fullgraph=True)(batch, reference)
        assert mapped.dtype == dtype
        assert compiled.dtype == dtype
        torch.testing.assert_close(mapped, torch.ones(2, dtype=dtype))
        torch.testing.assert_close(compiled, torch.ones(2, dtype=dtype))


class TestDistanceLddt:
    @pytest.mark.parametrize(("dtype", "base"), [(torch.float16, 2048), (torch.bfloat16, 256), (torch.float32, 2**24)])
    def test_mixed_distance_precision(self, dtype: torch.dtype, base: int) -> None:
        # Rounding the integer prediction to the reference dtype would erase a unit error.
        reference = torch.tensor([[base]], dtype=dtype)
        predicted = torch.tensor([[base + 1]])
        score = distance_lddt(predicted, reference, torch.ones_like(reference, dtype=torch.bool))
        torch.testing.assert_close(score, torch.tensor(0.5, dtype=dtype))

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_native_threshold_rounding(self, dtype: torch.dtype) -> None:
        half = torch.tensor(0.5, dtype=dtype)
        above = torch.nextafter(half, torch.ones_like(half))
        prediction = torch.tensor([[0.0, 0, 0], [2.5, 0, 0]], dtype=dtype)
        reference = torch.zeros_like(prediction)
        reference[1, 0] = above

        # 2.5 - nextafter(0.5, 1) rounds to 2, so only the strict 4 Å threshold passes.
        selected = torch.ones((1, 1), dtype=torch.bool)
        score = distance_lddt(prediction[1:, :1], reference[1:, :1], selected)
        torch.testing.assert_close(score, torch.tensor(0.25, dtype=dtype))
        torch.testing.assert_close(lddt(prediction, reference), score)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize(
        ("delta", "expected"),
        [
            (0.25, 1.0),
            (0.75, 0.75),
            (1.5, 0.5),
            (3.0, 0.25),
            (5.0, 0.0),
        ],
    )
    def test_thresholds(self, dtype: torch.dtype, delta: float, expected: float) -> None:
        ref = torch.tensor([[0.0, 5.0], [5.0, 0.0]], dtype=dtype)
        pred = torch.tensor([[0.0, 5.0 + delta], [5.0 + delta, 0.0]], dtype=dtype)
        mask = torch.tensor([[False, True], [True, False]])
        assert distance_lddt(pred, ref, mask).item() == pytest.approx(expected)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_empty_mask_nan(self, dtype: torch.dtype) -> None:
        zeros = torch.zeros((2, 2), dtype=dtype)
        assert torch.isnan(distance_lddt(zeros, zeros, torch.zeros((2, 2), dtype=torch.bool)))

    def test_mixed_unsigned_distances(self) -> None:
        a = torch.tensor([[3, 1 << 63, (1 << 64) - 1]], dtype=torch.uint64)
        b = torch.tensor([[3, (1 << 63) - 1, 0]], dtype=torch.int64)
        mask = torch.ones_like(a, dtype=torch.bool)
        expected = torch.tensor([1.0, 0.5, 0.0])
        torch.testing.assert_close(distance_lddt(a, b, mask, dim=0), expected)
        torch.testing.assert_close(distance_lddt(b, a, mask, dim=0), expected)

    @pytest.mark.parametrize(
        ("dtype", "base"),
        [(torch.uint16, 1000), (torch.uint32, 100_000), (torch.uint64, (1 << 63) + 10)],
    )
    def test_unsigned_integer_distances(self, dtype: torch.dtype, base: int) -> None:
        ref = torch.tensor([[0, base], [base, 0]], dtype=dtype)
        pred = torch.tensor([[0, base + 1], [base + 1, 0]], dtype=dtype)
        mask = torch.tensor([[False, True], [True, False]])
        score = distance_lddt(pred, ref, mask)
        assert score.dtype == torch.float32
        assert score.item() == pytest.approx(0.5)
