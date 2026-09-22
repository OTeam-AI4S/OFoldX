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

r"""Model selection in ofoldx.io.tables."""

import pytest

from ofoldx.chemistry.definitions import resolve_definitions
from ofoldx.data.molecular import ReferenceSource
from ofoldx.errors import ContradictionError, SourceRef
from ofoldx.io.source import parse_source


class TestModelView:
    @pytest.mark.parametrize(
        ("partner_alt", "expected"), [(".", ReferenceSource.IDEAL), ("B", ReferenceSource.NONE)], ids=["shared", "alt"]
    )
    def test_linked_phosphate(self, linked_phosphate, library, partner_alt, expected):
        source, atoms = linked_phosphate(partner_alt)
        linked = resolve_definitions(["DA"], source.tables(1).definitions, library).by_id["DA"]
        assert linked.reference_source == expected
        assert linked.atom_names == atoms
        ambiguous = resolve_definitions(["DA"], source.tables(2).definitions, library).by_id["DA"]
        assert ambiguous.reference_source == ReferenceSource.NONE
        assert set(ambiguous.atom_names) == set(atoms)

    def test_selected_model(self, mmcif_text):
        # Model 2's zinc names an asym _struct_asym does not declare (1ts6).
        text = mmcif_text.replace("HETATM 6 ZN ZN . ZN B", "HETATM 6 ZN ZN . ZN C")
        source = parse_source(text, format="mmcif")
        assert not source.tables(1).records
        with pytest.raises(ContradictionError, match="asym_undeclared") as error:
            source.tables(2)
        assert error.value.refs == (SourceRef("atom_site", 5, "label_asym_id", source.block, 2),)
