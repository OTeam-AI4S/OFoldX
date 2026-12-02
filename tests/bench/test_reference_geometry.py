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

r"""Behavior of ofoldx.bench.reference_geometry."""

import pytest

from ofoldx.bench.reference_geometry import can_score_reference
from ofoldx.chemistry.definitions import load_library
from ofoldx.errors import ContradictionError
from ofoldx.io import parse_source, read_structure


@pytest.mark.parametrize(("previous_x", "extra", "scorable"), [(1.6, "", True), (3.0, "", False), (1.6, "OP2", False)])
def test_reference_scores_observed_phosphodiester_without_overriding_ccd(
    ccd_artifact, previous_x, extra, scorable, atom_site
):
    cif = """data_test
_entity.id 1
_entity.type polymer
_entity_poly.entity_id 1
_entity_poly.type polydeoxyribonucleotide
_entity_poly.nstd_linkage no
_struct_asym.id A
_struct_asym.entity_id 1
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 DC
1 2 DC
"""
    cif += atom_site
    cif += (
        f'ATOM 1 O "O3\'" DC A 1 1 . {previous_x} 0 0 1.0 1 DC A\n'
        "ATOM 2 P P DC A 1 2 . 0 0 0 1.0 2 DC A\n"
        'ATOM 3 O "O5\'" DC A 1 2 . -1.5 0.4 0 1.0 2 DC A\n'
        "ATOM 4 O OP1 DC A 1 2 . 0 1.5 0 1.0 2 DC A\n"
        "ATOM 5 O OP3 DC A 1 2 . 0 0 1.5 1.0 2 DC A\n"
    )
    if extra:
        cif += f"ATOM 6 O {extra} DC A 1 2 . 0 -1.5 0 1.0 2 DC A\n"
    source = parse_source(cif, format="mmcif")
    library = load_library(ccd_artifact)
    reference, report = read_structure(source, library=library, on_conflict="record")
    assert len(report.conflicts().where(code="observed_leaving_atom")) == 1
    assert can_score_reference(reference, report) is scorable
    with pytest.raises(ContradictionError, match="read_conflicts"):
        read_structure(source, library=library)
