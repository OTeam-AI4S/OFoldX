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

r"""Log-normal training noise."""

from __future__ import annotations

import pytest
import torch

from ofoldx.functions.diffusion.edm import lognormal_training_noise


class TestLognormalTrainingNoise:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_positive_seeded_draws(self, dtype: torch.dtype) -> None:
        options = {"sigma_data": 1.0, "log_mean": -0.5, "log_std": 0.5, "device": torch.device("cpu"), "dtype": dtype}
        first = lognormal_training_noise(4, **options, generator=torch.Generator().manual_seed(1016))
        second = lognormal_training_noise(4, **options, generator=torch.Generator().manual_seed(1016))
        assert first.shape == (4,) and first.dtype == dtype
        assert bool((first > 0).all()) and torch.isfinite(first).all()
        assert torch.equal(first, second)
