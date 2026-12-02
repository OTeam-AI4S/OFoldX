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


class TestAtomLddt:
    def test_isometry_invariance(self, helix_trace: Tensor, rigid_transform: tuple[Tensor, Tensor]) -> None:
        rotation, translation = rigid_transform
        transformed = helix_trace @ rotation.T + translation
        mirrored = helix_trace * torch.tensor([-1.0, 1.0, 1.0], dtype=helix_trace.dtype)
        assert lddt(transformed, helix_trace).item() == pytest.approx(1.0)
        assert lddt(mirrored, helix_trace).item() == pytest.approx(1.0)

    def test_vmap_and_compile(self) -> None:
        reference = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        batch = torch.stack((reference, reference + 1.0))
        mapped = torch.vmap(lambda pred: lddt(pred, reference))(batch)
        compiled = torch.compile(lddt, backend="aot_eager", fullgraph=True)(batch, reference)
        torch.testing.assert_close(mapped, torch.ones(2))
        torch.testing.assert_close(compiled, torch.ones(2))


class TestDistanceLddt:
    def test_mixed_distance_precision(self) -> None:
        reference = torch.tensor([[256]], dtype=torch.bfloat16)
        predicted = torch.tensor([[257]])
        score = distance_lddt(predicted, reference, torch.ones_like(reference, dtype=torch.bool))
        torch.testing.assert_close(score, torch.tensor(0.5, dtype=torch.bfloat16))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_rounded_threshold(self, dtype: torch.dtype) -> None:
        half = torch.tensor(0.5, dtype=dtype)
        above = torch.nextafter(half, torch.ones_like(half))
        prediction = torch.tensor([[2.5, 2.5]], dtype=dtype)
        reference = torch.stack((half, above))[None]
        selected = torch.ones_like(reference, dtype=torch.bool)

        score = distance_lddt(prediction, reference, selected, dim=0)

        torch.testing.assert_close(score, torch.tensor([0.25, 0.5], dtype=dtype))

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
    def test_thresholds(self, delta: float, expected: float) -> None:
        ref = torch.tensor([[0.0, 5.0], [5.0, 0.0]])
        pred = torch.tensor([[0.0, 5.0 + delta], [5.0 + delta, 0.0]])
        mask = torch.tensor([[False, True], [True, False]])
        assert distance_lddt(pred, ref, mask).item() == pytest.approx(expected)

    def test_empty_mask_nan(self) -> None:
        zeros = torch.zeros((2, 2))
        assert torch.isnan(distance_lddt(zeros, zeros, torch.zeros((2, 2), dtype=torch.bool)))
