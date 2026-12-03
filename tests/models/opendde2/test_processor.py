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

r"""Behavior of ofoldx.models.opendde2.processor."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.data.molecular import AtomSite, ComponentRef
from ofoldx.errors import InvalidRequestError
from ofoldx.models.opendde2 import (
    OpenDDE2PairDistanceConstraint,
    OpenDDE2Processor,
    OpenDDE2ProcessorConfig,
    OpenDDE2SiteDistanceConstraint,
)


class TestOpenDDE2Processor:
    def test_distance_constraints(self, peptide):
        structure = peptide("ALA", "GLY")
        processor = OpenDDE2Processor(OpenDDE2ProcessorConfig(max_constraint_distance=16.0))
        assert processor.prepare_input(structure).features.residue.distance_constraint is None

        first, second = (AtomSite("A", 0, "CA"),), (ComponentRef("A", 1),)
        prepared, target = processor.prepare(
            structure,
            target=structure,
            pair_constraints=(
                OpenDDE2PairDistanceConstraint(first, second, max_distance=8.0, min_distance=4.0),
                OpenDDE2PairDistanceConstraint(second, first, max_distance=6.0),
            ),
            site_constraints=(OpenDDE2SiteDistanceConstraint(second, first, max_distance=10.0),),
        )
        expected = np.zeros((1, 2, 2, 5))
        expected[0, 0, 1, :3] = expected[0, 1, 0, :3] = (1.0, 0.25, 0.375)
        expected[0, 1, 0, 3:] = (1.0, 0.625)
        np.testing.assert_array_equal(prepared.features.residue.distance_constraint, expected)
        assert target.coordinates.shape == (1, len(structure.coordinates), 3)

    def test_invalid_cropper_refused(self, peptide):
        with pytest.raises(InvalidRequestError):
            OpenDDE2Processor().prepare_input(peptide("ALA", "GLY"), cropper=object())
