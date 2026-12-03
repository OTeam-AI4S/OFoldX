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

r"""Behavior of ofoldx.models.opendde1.processor."""

from __future__ import annotations

import pytest

from ofoldx.errors import InvalidRequestError
from ofoldx.models.opendde1 import OpenDDE1Processor


class TestOpenDDE1Processor:
    def test_prepare_and_target(self, peptide):
        structure = peptide("ALA", "GLY")
        prepared, target = OpenDDE1Processor().prepare(structure, target=structure)
        assert prepared.context.scope.rule == "all" and prepared.context.scope.frame == "new"
        assert target.coordinates.shape == (1, len(structure.coordinates), 3)
        assert target.coordinate_mask.any()

    def test_invalid_cropper_refused(self, peptide):
        with pytest.raises(InvalidRequestError):
            OpenDDE1Processor().prepare_input(peptide("ALA", "GLY"), cropper=object())
