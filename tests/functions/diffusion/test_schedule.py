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

r"""Tensor-valued Karras and beta scale schedules."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.diffusion.schedule import beta_scale_schedule, karras_noise_schedule

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestKarrasAndBetaSchedules:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_karras_reaches_min_endpoint(self, dtype: torch.dtype) -> None:
        schedule = karras_noise_schedule(
            3, max_noise_level=4.0, min_noise_level=0.25, rho=2.0, sigma_data=2.0, dtype=dtype
        )
        assert schedule.shape == (4,) and schedule.dtype == dtype
        assert float(schedule[0]) == pytest.approx(8.0)
        assert float(schedule[-2]) == pytest.approx(0.5)
        assert float(schedule[-1]) == 0.0

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_beta_scale_endpoints(self, dtype: torch.dtype) -> None:
        scales = beta_scale_schedule(4, min_scale=0.2, max_scale=1.0, alpha=2.0, beta=2.0, dtype=dtype)
        assert scales.shape == (4,) and scales.dtype == dtype
        assert float(scales[0]) == pytest.approx(0.2, abs=1e-2)
        assert float(scales[-1]) == pytest.approx(1.0, abs=1e-2)
        assert bool(torch.all(scales[:-1] <= scales[1:]))
