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

r"""Behavior of ofoldx.benchmarks.foldbench.ligand."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.benchmarks.foldbench import CandidateIdentityError, FoldBenchTarget, GeometryScope
from ofoldx.benchmarks.foldbench.ligand import prepare_ligand_reference, score_ligand_case
from ofoldx.data.structure import CoordinateEvidence, replace_coordinates
from ofoldx.io import parse_source, read_structure

_RECEPTOR_HEADER = """data_complex
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
_entity_poly.entity_id 1
_entity_poly.type "polypeptide(L)"
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 GLY
1 3 SER
"""


def _gly_complex_cif(*, charge_mode: str = "declared", place_hxt: bool = False) -> str:
    has_column = charge_mode != "absent"
    charge_tag = "_atom_site.pdbx_formal_charge\n" if has_column else ""
    q0 = {"absent": "", "unknown": " ?", "declared": " 0"}[charge_mode]
    qm = {"absent": "", "unknown": " ?", "declared": " -1"}[charge_mode]
    hxt = f"HETATM 9 H HXT . GLY B 2 . 2.1 4.1 2.0{q0}\n" if place_hxt else ""
    return (
        _RECEPTOR_HEADER
        + "loop_\n"
        + "_atom_site.group_PDB\n"
        + "_atom_site.id\n"
        + "_atom_site.type_symbol\n"
        + "_atom_site.label_atom_id\n"
        + "_atom_site.label_alt_id\n"
        + "_atom_site.label_comp_id\n"
        + "_atom_site.label_asym_id\n"
        + "_atom_site.label_entity_id\n"
        + "_atom_site.label_seq_id\n"
        + "_atom_site.Cartn_x\n"
        + "_atom_site.Cartn_y\n"
        + "_atom_site.Cartn_z\n"
        + charge_tag
        + f"ATOM   1 C CA  . ALA A 1 1 0.0 0.0 0.0{q0}\n"
        + f"ATOM   2 C CA  . GLY A 1 2 3.8 0.0 0.0{q0}\n"
        + f"ATOM   3 C CA  . SER A 1 3 1.9 3.2 0.0{q0}\n"
        + f"HETATM 4 N N   . GLY B 2 . 0.8 1.0 2.0{q0}\n"
        + f"HETATM 5 C CA  . GLY B 2 . 2.2 1.2 2.0{q0}\n"
        + f"HETATM 6 C C   . GLY B 2 . 1.9 2.5 2.0{q0}\n"
        + f"HETATM 7 O O   . GLY B 2 . 0.9 3.1 2.0{q0}\n"
        + f"HETATM 8 O OXT . GLY B 2 . 2.9 3.1 2.0{qm}\n"
        + hxt
    )


class TestScoreLigandCase:
    def test_self_pose_perfect(self, peptide) -> None:
        base = peptide("ALA", "GLY", "SER", ligands=("ACT",))
        system = base.system
        coords = base.coordinates.copy()
        lig_start = system.component_atom_ptr[system.instance_component_ptr[1]]
        coords[lig_start:] = coords[lig_start:] - coords[lig_start] + np.array([4.0, 2.5, 1.0])
        structure, _ = replace_coordinates(
            base,
            np.arange(len(coords)),
            coords,
            scope=np.ones(len(coords), dtype=bool),
            evidence=CoordinateEvidence.OBSERVED,
        )

        target = FoldBenchTarget("interface_protein_ligand", ("B",), ("ligand",))
        scope = GeometryScope.prepare(structure, target)
        prepared = prepare_ligand_reference(scope, torch.device("cpu"))
        (scored,) = score_ligand_case([prepared], [structure], torch.device("cpu"))[0]
        assert scored.error is None
        assert scored.metrics is not None
        assert scored.metrics["ligand_rmsd"] == pytest.approx(0.0, abs=1e-6)
        assert scored.metrics["lddt_pli"] == pytest.approx(1.0)

    @pytest.mark.parametrize("charge_mode", ["absent", "unknown"])
    def test_unspecified_formal_charge(self, library, charge_mode: str) -> None:
        ref, _ = read_structure(parse_source(_gly_complex_cif(charge_mode="declared"), format="mmcif"), library=library)
        unplaced, _ = read_structure(
            parse_source(_gly_complex_cif(charge_mode=charge_mode), format="mmcif"), library=library
        )
        protonated, _ = read_structure(
            parse_source(_gly_complex_cif(charge_mode=charge_mode, place_hxt=True), format="mmcif"), library=library
        )

        scope = GeometryScope.prepare(
            ref, FoldBenchTarget("interface_protein_ligand", ("A", "B"), ("protein", "ligand"))
        )
        prepared = prepare_ligand_reference(scope, torch.device("cpu"))
        (accepted,), (rejected,) = score_ligand_case(
            [prepared], [unplaced, protonated], torch.device("cpu"), allow_incomplete=True
        )
        assert accepted.error is None and accepted.metrics is not None
        assert accepted.metrics["ligand_rmsd"] == pytest.approx(0.0, abs=1e-6)
        assert isinstance(rejected.error, CandidateIdentityError)
