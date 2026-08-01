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

"""Behavior of ofoldx.modules.backend.outer_product_mean."""

import pytest
import torch

from ofoldx.modules.backend import outer_product_mean
from tests.modules import require_oops


@pytest.mark.parametrize(
    ("device", "backend"),
    [
        ("cpu", "eager"),
        pytest.param("cuda", "oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_unavailable_inputs(device, backend):
    if backend == "oops":
        require_oops("outer_product_mean")
    msa = torch.tensor([[[[1.0, 2.0], [torch.nan, torch.inf]]]], device=device, requires_grad=True)
    mask = torch.tensor([[[True, False]]], device=device)
    options = {
        "msa_norm_weight": torch.ones(2, device=device),
        "msa_norm_bias": torch.zeros(2, device=device),
        "left_weight": torch.eye(2, device=device),
        "right_weight": torch.eye(2, device=device),
        "output_weight": torch.tensor([[1.0, 2.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]], device=device),
        "output_bias": torch.zeros(2, device=device),
        "msa_norm_eps": 1e-5,
        "denominator_eps": 0.0,
        "divide_before_projection": True,
        "clamp_denominator": False,
    }
    result = outer_product_mean(msa, mask, backend=backend, **options)
    reference = outer_product_mean(torch.where(mask[..., None], msa, 0.0), mask, backend="eager", **options)
    torch.testing.assert_close(result, reference)
    gradient = torch.autograd.grad(result.square().sum(), msa)[0]
    assert torch.isfinite(gradient).all()
    assert torch.equal(gradient[~mask], torch.zeros_like(gradient[~mask]))
