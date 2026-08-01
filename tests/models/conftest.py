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

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from ofoldx import AutoModel, AutoProcessor, save_model
from ofoldx.data.structure import CoordinateEvidence, Structure, replace_coordinates
from tests.modules import require_oops


@pytest.fixture(params=["eager", "oops"])
def msa_mask_backend(request):
    if request.param == "oops":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        require_oops("pair_weighted_average")
    return request.param


@pytest.fixture(params=[False, True], ids=["fp32", "bf16"])
def check_msa_pair_mask(request, msa_mask_backend):
    device = "cuda" if msa_mask_backend == "oops" else "cpu"

    def check(layer, mask_logits, first_projection_weight=0.0):
        layer.to(device)
        with torch.no_grad():
            layer.value_projection.weight.copy_(torch.eye(4))
            layer.output_projection.weight.copy_(torch.eye(4))
            layer.gate_projection.weight.zero_()
            layer.pair_projection.weight.copy_(torch.tensor([[first_projection_weight, 1.0, 0.0, 0.0]]))
            layer.pair_norm.bias[0] = 1
        msa = torch.eye(4, device=device)[:3].reshape(1, 1, 3, 4)
        # The first key projects to the requested logit in both FP32 and BF16.
        keys = torch.tensor([[0, 0, 1, -1], [0, 1, -1, 0], [0, -1, 1, 0]], device=device, dtype=torch.float32)
        pair = keys.expand(1, 3, 3, 4).clone().requires_grad_()
        valid = torch.tensor([True, True, False], device=device)
        keep = (valid[:, None] & valid[None, :]).unsqueeze(0)

        with torch.autocast(device, torch.bfloat16, enabled=request.param):
            output = layer(msa, pair, keep)
            normalized = torch.nn.functional.layer_norm(pair, (4,), bias=layer.pair_norm.bias)
            logits = layer.pair_projection(normalized).squeeze(-1)
            weights = mask_logits(logits, keep).float().softmax(-1)
            expected = (0.5 * (weights @ torch.nn.functional.layer_norm(msa[:, 0], (4,)))).unsqueeze(1)

        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(
            torch.autograd.grad(output[..., 0].sum(), pair)[0],
            torch.autograd.grad(expected[..., 0].sum(), pair)[0],
        )

    return check


@pytest.fixture(scope="class", params=[torch.float32, torch.float64])
def floating_dtype(request: pytest.FixtureRequest) -> torch.dtype:
    return request.param


@pytest.fixture
def placed() -> Callable[..., Structure]:
    r"""``placed(system)``: every atom at its reference coordinates shifted 4 Å per component, evidence OBSERVED."""

    def build(system) -> Structure:
        reference, _ = system.reference_coordinates()
        owner = np.repeat(np.arange(len(system.component_symbol)), np.diff(system.component_atom_ptr))
        coordinates = reference + 4.0 * owner[:, None] * np.array([1.0, 0.0, 0.0])
        every = np.ones(len(owner), dtype=bool)
        structure, _ = replace_coordinates(
            Structure.unobserved(system),
            np.arange(len(owner)),
            coordinates,
            scope=every,
            evidence=CoordinateEvidence.OBSERVED,
        )
        return structure

    return build


@pytest.fixture
def native_repository_roundtrip():
    def roundtrip(model, processor, directory):
        save_model(directory, model=model, processor=processor)
        loaded = AutoModel.from_pretrained(directory, device="cpu", dtype=torch.float64, backend="eager")
        loaded_processor = AutoProcessor.from_pretrained(directory, device="cpu", dtype=torch.float64)
        return loaded, loaded_processor

    return roundtrip
