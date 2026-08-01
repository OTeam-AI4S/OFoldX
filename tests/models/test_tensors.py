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

r"""Behavior of ofoldx.models.tensors."""

from __future__ import annotations

import torch
from torch import Tensor, tensor

from ofoldx.models.tensors import OptionalTensor, TensorCollection, to_tensors


class TestTensorCollection:
    def test_to_tuple(self) -> None:
        class BaseOutput(TensorCollection):
            first: Tensor
            omitted: OptionalTensor

        class Output(BaseOutput):
            optional: OptionalTensor
            explicit_null: OptionalTensor
            last: Tensor

        first, optional, last = tensor(1), tensor(2), tensor(3)
        output = Output(last=last, explicit_null=None, optional=optional, first=first)

        assert output.to_tuple() == (first, optional, last)
        assert output["explicit_null"] is None


class TestToTensors:
    def test_mixed_record_columns(self, peptide) -> None:
        structure = peptide("GLY")
        tensors = to_tensors(structure, ("coordinates", "atomic_number"), device=torch.device("cpu"))
        assert tensors["coordinates"].shape == (len(structure.coordinates), 3)
        assert tensors["atomic_number"].tolist() == structure.system.atomic_number.tolist()
