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

r"""Behavior of ofoldx.models.ofantibody.processor."""

from __future__ import annotations

import numpy as np
import pytest

from ofoldx.data.molecular import ComponentRef
from ofoldx.models.design import PositionSelection
from ofoldx.models.ofantibody import OFAntibodyProcessor, OFAntibodyProcessorConfig


class TestOFAntibodyProcessor:
    @pytest.mark.parametrize("template", ["rigid", "flex"])
    def test_encodes_framework_constraints(self, antibody_complex, library, template):
        cdr = ComponentRef("B", 1)
        processor = OFAntibodyProcessor(OFAntibodyProcessorConfig(template=template, augment_reference_positions=False))
        prepared = processor.prepare_input(
            antibody_complex, design=PositionSelection(components=(cdr,)), library=library
        )
        system = antibody_complex.system
        slots = prepared.context.slots
        framework = system.component_index((ComponentRef("B", 0), ComponentRef("B", 2)))
        rows = np.flatnonzero(np.isin(slots.layout.token_component, framework))
        constraints = prepared.features.constraint_pair_mask[0]
        assert bool(constraints[rows[0], rows[1]]) is (template == "rigid")

        cdr_component = system.component_index((cdr,))[0]
        cdr_atoms = slots.atom[slots.layout.token_component[slots.token] == cdr_component]
        assert set(system.text("atom", system.atom_symbol[cdr_atoms])) == {"N", "CA", "C", "O"}
