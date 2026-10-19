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

import pytest

from ofoldx.chemistry.payload import ChemistryProfile
from ofoldx.chemistry.profile import get_chem_data


class TestChemistryProfile:
    @pytest.mark.parametrize(
        ("profile", "slots"),
        [
            pytest.param(ChemistryProfile.ALL_ATOM_CIF_TRP, ("NE1", "CE2", "CE3"), id="cif"),
            pytest.param(ChemistryProfile.ALL_ATOM_NON_CIF_TRP, ("CE2", "CE3", "NE1"), id="non-cif"),
        ],
    )
    def test_tryptophan_order(self, profile: ChemistryProfile, slots: tuple[str, ...]) -> None:
        chemistry = get_chem_data(profile)
        atoms = chemistry.aa2long[chemistry.aa2num["TRP"]]
        assert tuple(name.strip() for name in atoms[8:11] if name is not None) == slots
