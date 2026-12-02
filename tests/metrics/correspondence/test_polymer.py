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

r"""Behavior of ofoldx.metrics.correspondence.polymer."""

from __future__ import annotations

from ofoldx.data.molecular import AtomSite
from ofoldx.metrics.correspondence import chain_rows, mapped_polymer_sites, polymer_component_pairs


class TestPolymerCorrespondence:
    def test_modified_residue_parent(self, peptide) -> None:
        canonical = peptide("ALA")
        modified = peptide("0NC")
        pairs = polymer_component_pairs(canonical, chain_rows(canonical, "A"), modified, chain_rows(modified, "A"))
        assert pairs is not None and len(pairs[0]) == 1

    def test_mapped_polymer_sites(self, peptide) -> None:
        dimer = peptide("ALA", "GLY", copies=2)
        sites = [AtomSite("A", 0, "CA"), AtomSite("A", 1, "CA")]
        mapped = mapped_polymer_sites(dimer, dimer, sites, {"A": "B"})
        assert mapped == [AtomSite("B", 0, "CA"), AtomSite("B", 1, "CA")]
