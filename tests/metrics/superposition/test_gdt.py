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

r"""Behavior of ofoldx.metrics.superposition.gdt."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from ofoldx.metrics import gdt_ts


class TestGdtTs:
    def test_rigid_invariance(self, helix_trace: Tensor, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        transformed = helix_trace @ rotation.T + translation
        assert gdt_ts(transformed, helix_trace).item() == pytest.approx(1.0)

    def test_integer_translation(self) -> None:
        ref = torch.randint(32, (8, 3), generator=torch.Generator().manual_seed(1)) + 10**8
        mask = torch.ones(2, len(ref), dtype=torch.bool)
        mask[1, 0] = False
        torch.testing.assert_close(gdt_ts(ref + 3, ref, atom_mask=mask), torch.ones(2))

    @pytest.mark.parametrize(
        ("offset", "expected"),
        [
            (0.5, 1.0),
            (25.0, 0.8),
        ],
    )
    def test_outlier_displacement(self, offset: float, expected: float) -> None:
        ref = torch.tensor(
            [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0], [4.0, 4.0, 4.0]],
            dtype=torch.float64,
        )
        pred = ref.clone()
        pred[-1, 2] += offset
        assert gdt_ts(pred, ref).item() == pytest.approx(expected)

    def test_missing_prediction_penalized(self, helix_trace: Tensor) -> None:
        partial = helix_trace.clone()
        partial[len(helix_trace) // 2 :] = float("nan")
        assert gdt_ts(partial, helix_trace).item() == pytest.approx(0.5)

    def test_long_chain_batch_invariance(self) -> None:
        steps = torch.arange(80, dtype=torch.float64)
        theta = steps * 0.62
        ref = torch.stack((2.3 * torch.cos(theta), 2.3 * torch.sin(theta), 1.5 * steps), dim=-1)
        generator = torch.Generator().manual_seed(7)
        pred = ref.unsqueeze(0).repeat(4, 1, 1) + 1.8 * torch.randn(
            (4, 80, 3), generator=generator, dtype=torch.float64
        )

        batched = gdt_ts(pred, ref)
        individual = torch.stack([gdt_ts(row, ref) for row in pred])
        assert torch.equal(batched, individual)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_dtype_preservation(self, helix_trace: Tensor, dtype: torch.dtype) -> None:
        coords = helix_trace.to(dtype)
        score = gdt_ts(coords + 2.0, coords)
        assert score.dtype == dtype
        assert score.item() == pytest.approx(1.0)

    @pytest.mark.parametrize("bad_order", [[0, 0, 0, 0], [0, 1, 2, 4], [-1, 1, 2, 3]])
    def test_invalid_orderings_rejected(self, helix_trace: Tensor, bad_order: list[int]) -> None:
        coords = helix_trace[:4]
        with pytest.raises(ValueError, match="Each GDT ordering must contain each atom index once"):
            gdt_ts(coords, coords, orderings=(torch.tensor(bad_order, dtype=torch.long),))
