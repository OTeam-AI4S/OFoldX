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

r"""Behaviour of ofoldx.modules.diffusion.schedule: EDM, Karras, and Beta diffusion schedules."""

from __future__ import annotations

import pytest
import torch

from ofoldx.modules.diffusion.schedule import (
    EdmScheduler,
    beta_scale_schedule,
    karras_noise_schedule,
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestEdmScheduler:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_monotonic_schedule_and_endpoints(self, dtype: torch.dtype) -> None:
        scheduler = EdmScheduler(max_noise_level=4.0, min_noise_level=0.25, rho=2.0, sigma_data=2.0)
        schedule = scheduler(num_sampling_steps=4, dtype=dtype)

        assert schedule.shape == (5,) and schedule.dtype == dtype
        assert float(schedule[0]) == pytest.approx(8.0)
        assert float(schedule[-1]) == 0.0
        assert bool(torch.all(schedule[:-2] > schedule[1:-1]))

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"num_sampling_steps": 0}, "num_sampling_steps"),
            ({"max_noise_level": 0.0}, "max_noise_level"),
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs: dict[str, int | float], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            EdmScheduler()(**kwargs, dtype=torch.float32)

    def test_maximum_override_and_compile(self) -> None:
        scheduler = EdmScheduler(max_noise_level=10.0, min_noise_level=0.1, rho=2.0, sigma_data=16.0)
        override = scheduler(num_sampling_steps=1, dtype=torch.float32, max_noise_level=2.0)
        assert override.tolist() == pytest.approx([32.0, 0.0])

        compiled = torch.compile(scheduler, backend="eager", fullgraph=True, dynamic=True)
        for steps, maximum in ((2, 2.0), (3, 3.0)):
            torch.testing.assert_close(
                compiled(steps, dtype=torch.float32, max_noise_level=maximum),
                scheduler(steps, dtype=torch.float32, max_noise_level=maximum),
            )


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
