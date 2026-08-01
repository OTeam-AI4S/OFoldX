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

r"""Behavior of ofoldx.models.protenix.convert."""

from io import BytesIO

import pytest
import torch

from ofoldx.models.protenix.convert import load_esm_reference_state, load_reference_state


@pytest.mark.parametrize("load_state", [load_reference_state, load_esm_reference_state], ids=["protenix", "esm"])
def test_checkpoint_precision(load_state):
    weights = torch.tensor([1 + 2**-30], dtype=torch.float64)
    half = torch.tensor([0.5], dtype=torch.bfloat16)
    stream = BytesIO()
    torch.save({"model": {"weight": weights, "bias": half}}, stream)
    stream.seek(0)

    state = load_state(stream)
    torch.testing.assert_close(state["weight"], weights, rtol=0, atol=0)
    torch.testing.assert_close(state["bias"], half.float(), rtol=0, atol=0)
