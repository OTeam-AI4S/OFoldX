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
