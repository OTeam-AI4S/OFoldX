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

r"""Public score and density lookups on the torus and SO(3)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.models.diffdock.score_norm import (
    so3_quantile,
    so3_sample_vec,
    so3_score_norm,
    torus_grad_series,
    torus_p,
    torus_p_series,
    torus_score,
)


class TestTorus:
    def test_broadcast_lookup(self) -> None:
        # Grid angles and scales make the series an exact reference for the lookup.
        angles = np.pi * np.array([[-0.001], [0.01]])
        scales = np.pi * np.array([0.003, 2.0])
        density = torus_p_series(angles, scales)
        score = -torus_grad_series(angles, scales) / density
        np.testing.assert_allclose(torus_p(angles, scales), density, rtol=1e-12)
        np.testing.assert_allclose(torus_score(angles + 2 * np.pi, scales), score, rtol=1e-12, atol=1e-13)


class TestSo3:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
    def test_batched_score_norm(self, dtype: torch.dtype) -> None:
        scales = torch.tensor([[0.4, 0.8], [0.8, 0.4]], dtype=dtype)
        expected = so3_score_norm(scales.double().flatten()).reshape_as(scales)
        torch.testing.assert_close(so3_score_norm(scales), expected)


class TestRotationSampling:
    def test_seeded_rotation_vector(self) -> None:
        rng = np.random.default_rng(19)
        axis = rng.standard_normal(3)
        expected = axis / np.linalg.norm(axis) * so3_quantile(0.4, rng.random())
        actual = so3_sample_vec(0.4, np.random.default_rng(19))
        np.testing.assert_array_equal(actual, expected)
