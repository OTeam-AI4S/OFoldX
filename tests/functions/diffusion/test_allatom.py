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

r"""Translation posterior endpoints."""

from __future__ import annotations

import torch

from ofoldx.functions.diffusion.allatom import get_mu_xt_x0


class TestTranslationPosterior:
    def test_first_step(self) -> None:
        predicted = torch.arange(18, dtype=torch.float64).reshape(2, 3, 3)
        beta = torch.tensor([0.1, 0.2], dtype=torch.float64)
        mean, variance = get_mu_xt_x0(torch.zeros_like(predicted), predicted, 1, beta, (1 - beta).cumprod(0))
        torch.testing.assert_close(mean, predicted[:, 1])
        torch.testing.assert_close(variance, beta.new_zeros(()))
