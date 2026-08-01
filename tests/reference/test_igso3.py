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

r"""Computed IGSO(3) reference tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from ofoldx.reference.igso3 import calculate_igso3, igso3_angle_density, igso3_log_derivative, load_igso3_table


class TestIgso3:
    def test_precomputed_tables(self) -> None:
        angles = np.array([0.2, 0.8], dtype=np.float64)
        assert np.all(igso3_angle_density(angles, 0.5, num_terms=64) > 0)
        assert np.isfinite(igso3_log_derivative(angles, 0.5, num_terms=64)).all()

        table = calculate_igso3(num_sigma=2, num_omega=8, min_sigma=0.1, max_sigma=1.0, num_terms=64)
        assert set(table) == {"cdf", "score_norm", "exp_score_norms", "discrete_omega", "discrete_sigma"}
        assert table["cdf"].shape == table["score_norm"].shape == (2, 8)
        assert table["exp_score_norms"].shape == table["discrete_sigma"].shape == (2,)
        assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in table.values())

    def test_local_table_precision(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "igso3.safetensors"
        values = {"discrete_sigma": torch.tensor([1.0 + 2**-32], dtype=torch.float64)}
        save_file(values, path)
        monkeypatch.setenv("OFOLDX_IGSO3_ARTIFACT", str(path))
        torch.testing.assert_close(load_igso3_table(), values, rtol=0, atol=0)
