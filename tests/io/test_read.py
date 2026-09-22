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

import numpy as np
import pytest
from numpy.typing import NDArray

from ofoldx.chemistry.declarations import AssumptionRule, AssumptionSet
from ofoldx.chemistry.definitions import StereoBasis, define_component, load_library, write_artifact
from ofoldx.chemistry.rdkit import StereoArbitration, constraint_features
from ofoldx.chemistry.smiles import read_smiles
from ofoldx.data.molecular import AtomSite, BondKind, DefinitionScope, MolecularSystem
from ofoldx.data.projection import project_atoms
from ofoldx.data.structure import CoordinateEvidence, CopyKind, OperationNumbering, Structure, replace_coordinates
from ofoldx.data.validation import STRUCTURE_COLUMNS, SYSTEM_COLUMNS
from ofoldx.errors import ContradictionError, InsufficientInformationError, InvalidRequestError, SourceRef
from ofoldx.io import parse_source, read_input, read_structure, save_structure, write_structure
from ofoldx.provenance import Basis, Resolution, known, resolution, state

from ..chemistry.builders import make_items, provenance

SSBOND = "SSBOND   1 CYS A    1    CYS B    1"  # blank symmetry is not stated
# a CRO chromophore (stereocentres CA1, CB1; a Z double bond) observed at one atom
CHROMOPHORE = """data_CRO
_entity.id 1
_entity.type non-polymer
_struct_asym.id A
_struct_asym.entity_id 1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_seq_id
_atom_site.auth_asym_id
HETATM 1 C CA2 CRO A 1 . 1.0 2.0 3.0 1 A
"""
ALANINE = CHROMOPHORE.replace("data_CRO", "data_ALA\n_chem_comp.id ALA").replace("CA2 CRO", "CA ALA")
ALTERNATES = """data_alternates
loop_
_entity.id
_entity.type
1 non-polymer
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 1
C 1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.auth_seq_id
_atom_site.auth_asym_id
HETATM 1 C CA A ALA A 1 0 0 0 0.70 1 A
HETATM 2 C CA B ALA A 1 10 0 0 0.30 1 A
HETATM 3 C CA D ALA B 1 {compatible} 0 0 0.39 1 B
HETATM 4 C CA C ALA B 1 {incompatible} 0 0 0.61 1 B
HETATM 5 C CA {independent_a} ALA C 1 20 0 0 0.20 1 C
HETATM 6 C CA {independent_b} ALA C 1 25 0 0 0.80 1 C
HETATM 7 N N . ALA C 1 30 0 0 1.00 1 C
"""
CHARGED_COPIES = ALTERNATES.partition("HETATM 1 ")[0] + "_atom_site.pdbx_formal_charge\n"
ALTERNATE_ENSEMBLES = """loop_
_atom_sites_alt_gen.ens_id
_atom_sites_alt_gen.alt_id
1 A
1 D
2 B
2 C
"""
# QQQ is defined in no scope (neither the subset nor the file): no component of the read has a definition
UNDEFINED = CHROMOPHORE.replace("CA2 CRO", "C1 QQQ") + "HETATM 2 O O1 QQQ A 1 . 2.0 2.0 3.0 1 A\n"
COVALE = """_struct_conn.id covale1
_struct_conn.conn_type_id covale
_struct_conn.ptnr1_label_asym_id A
_struct_conn.ptnr1_label_comp_id QQQ
_struct_conn.ptnr1_label_seq_id .
_struct_conn.ptnr1_label_atom_id C1
_struct_conn.ptnr2_label_asym_id A
_struct_conn.ptnr2_label_comp_id QQQ
_struct_conn.ptnr2_label_seq_id .
_struct_conn.ptnr2_label_atom_id O1
_struct_conn.ptnr1_symmetry 1_555
_struct_conn.ptnr2_symmetry 1_555
"""
CELL = """_cell.length_a 74.800
_cell.length_b 74.800
_cell.length_c 30.00
_cell.angle_alpha 90.00
_cell.angle_beta 90.00
_cell.angle_gamma 120.0
"""
FRACT = "".join(  # the cell's fractionalisation, as wwPDB prints it
    f"_atom_sites.fract_transf_matrix[{i + 1}][{j + 1}] {value}\n"
    for i, row in enumerate(("0.013369 0.007719 0.000000", "0.000000 0.015437 0.000000", "0.000000 0.000000 0.033333"))
    for j, value in enumerate(row.split())
) + "".join(f"_atom_sites.fract_transf_vector[{i}] 0.00000\n" for i in (1, 2, 3))
PLACEHOLDER = CELL.replace("74.800", "1.000").replace("30.00", "1.00").replace("120.0", "90.00")
EM = "_exptl.entry_id ALA\n_exptl.method 'ELECTRON MICROSCOPY'\n"
ASSEMBLY = """loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 'identity operation' 1 0 0 0 0 1 0 0 0 0 1 0
2 'point symmetry operation' 1 0 0 40 0 1 0 0 0 0 1 0
_pdbx_struct_assembly.id 1
_pdbx_struct_assembly_gen.assembly_id 1
_pdbx_struct_assembly_gen.oper_expression 1,2
_pdbx_struct_assembly_gen.asym_id_list A
"""
# 2zex: a triclinic cell, its fractionalisation printed to six decimals (off the cell's by 6 of its half-units), and
# crystal operator rows wwPDB computed from the cell: 1_556 as deposited, 1_655 one angstrom off
TRICLINIC = (
    """_cell.length_a 32.466
_cell.length_b 48.829
_cell.length_c 49.356
_cell.angle_alpha 62.03
_cell.angle_beta 84.88
_cell.angle_gamma 85.95
_symmetry.space_group_name_H-M 'P 1'
"""
    + "".join(
        f"_atom_sites.fract_transf_matrix[{i + 1}][{j + 1}] {value}\n"
        for i, row in enumerate(
            ("0.030801 -0.002180 -0.001974", "0.000000 0.020531 -0.010803", "0.000000 0.000000 0.022987")
        )
        for j, value in enumerate(row.split())
    )
    + "".join(f"_atom_sites.fract_transf_vector[{i}] 0.00000\n" for i in (1, 2, 3))
)
CRYSTAL_OPERATORS = """loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.name
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 'identity operation' 1_555 1 0 0 0 0 1 0 0 0 0 1 0
2 'crystal symmetry operation' 1_556 1.0000000000 0.0000000000 0.0000000000 4.4046269361
0.0000000000 1.0000000000 0.0000000000 22.8945042048 0.0000000000 0.0000000000 1.0000000000 43.5023640136
3 'crystal symmetry operation' 1_655 1.0000000000 0.0000000000 0.0000000000 33.4660000000
0.0000000000 1.0000000000 0.0000000000 0.0000000000 0.0000000000 0.0000000000 1.0000000000 0.0000000000
loop_
_pdbx_struct_assembly.id
1
2
3
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
1 1 A
2 2 A
3 3 A
"""
# a ZN coordinated by its own 2_554 image in P 21 21 21, 3 A away under ITA's -x+1/2,-y,z+1/2 and 13 A under the
# table's x+1/2,-y+1/2,-z: the order PHENIX writes
SCREWED = """data_ZN
_entity.id 1
_entity.type non-polymer
_struct_asym.id B
_struct_asym.entity_id 1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
HETATM 1 ZN ZN ZN B 1 . 2.500 0.000 0.600
_struct_conn.id metalc1
_struct_conn.conn_type_id metalc
_struct_conn.ptnr1_label_asym_id B
_struct_conn.ptnr1_label_comp_id ZN
_struct_conn.ptnr1_label_seq_id .
_struct_conn.ptnr1_label_atom_id ZN
_struct_conn.ptnr2_label_asym_id B
_struct_conn.ptnr2_label_comp_id ZN
_struct_conn.ptnr2_label_seq_id .
_struct_conn.ptnr2_label_atom_id ZN
_struct_conn.ptnr1_symmetry 1_555
_struct_conn.ptnr2_symmetry 2_554
_cell.length_a 10.0
_cell.length_b 20.0
_cell.length_c 6.0
_cell.angle_alpha 90.0
_cell.angle_beta 90.0
_cell.angle_gamma 90.0
_symmetry.space_group_name_H-M 'P 21 21 21'
loop_
_space_group_symop.id
_space_group_symop.operation_xyz
1 x,y,z
2 x+1/2,-y+1/2,-z
3 -x,y+1/2,-z+1/2
4 -x+1/2,-y,z+1/2
"""
DECLARED, DERIVED = state(Resolution.KNOWN, Basis.DECLARED), state(Resolution.KNOWN, Basis.DERIVED)
IDENTITY = ("1.000000  0.000000  0.000000", "0.000000  1.000000  0.000000", "0.000000  0.000000  1.000000")


def disulfides(structure) -> NDArray[np.bool_]:
    r"""The edges between two observed sulfur atoms."""
    system = structure.system
    sulfur = np.flatnonzero((system.atomic_number == 16) & structure.coordinate_mask)
    first, second = system.edge_index
    return np.isin(first, sulfur) & np.isin(second, sulfur)


def names(structure, component: int) -> set[str]:
    system = structure.system
    start, stop = system.component_atom_ptr[component : component + 2]
    return set(system.text("atom", system.atom_symbol[start:stop]).tolist())


def bond_order(system, first, second) -> int | None:
    a, b = system.edge_index
    (edge,) = np.flatnonzero(((a == first) & (b == second)) | ((a == second) & (b == first)))
    if known(system.bond_order_state[edge]):
        return int(system.bond_order[edge])
    assert resolution(system.bond_order_state[edge]) == Resolution.UNKNOWN
    return None


@pytest.fixture
def read(library):
    def read(text: str, *, format: str = "mmcif", **options):
        return read_structure(parse_source(text, format=format), library=library, **options)

    return read


class TestReadInput:
    def test_structure(self, peptide) -> None:
        structure = peptide("ALA")

        assert read_input(structure) is structure

    @pytest.mark.parametrize("suffix", ["safetensors", "SAFETENSORS"])
    def test_native_artifact(self, tmp_path, peptide, suffix) -> None:
        structure = peptide("ALA", "GLY")
        save_structure(structure, tmp_path / f"sample.{suffix}")

        assert read_input(tmp_path / f"sample.{suffix}").digest() == structure.digest()


class TestReadRecovery:
    @pytest.mark.parametrize("label_chain", [".", "A"])
    def test_recovers_missing_identity(self, read, label_chain):
        text = f"""data_example
loop_
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
1 C CA ALA {label_chain} 1 A 1 2 3
2 C CA ALA {label_chain} 2 A 4 5 6
"""
        with pytest.raises(ContradictionError, match="residue_unbound"):
            read(text)
        with pytest.warns(UserWarning, match="atom_site_identity_recovered"):
            structure, report = read(text, errors="recover")
        observed = structure.coordinate_evidence == CoordinateEvidence.OBSERVED
        assert structure.coordinates[observed].tolist() == [[1, 2, 3], [4, 5, 6]]
        assert not known(structure.component_author_number_state).any()
        assert not structure.system.instance_connections_complete.any()
        assert "coordinate_only_read" not in report.summary()

    def test_duplicate_keeps_first(self, read):
        text = ALANINE + "HETATM 2 C CA ALA A 1 . 4 5 6 1 A\n"
        with pytest.raises(ContradictionError, match="duplicate_atom"):
            read(text)
        with pytest.warns(UserWarning, match="duplicate_atom_ignored"):
            structure, report = read(text, errors="recover")
        assert structure.coordinates[structure.coordinate_mask].tolist() == [[1, 2, 3]]
        assert structure.component_author_number.tolist() == [1]
        (issue,) = report.records.where(code="duplicate_atom_ignored")
        assert [ref.row for ref in issue.sources] == [0, 1]

    def test_discards_invalid_occupancy(self, library, mmcif_text):
        text = mmcif_text.replace(" D CA ", " C CA ").replace("3.000 1.00", "3.000 -99(1)")
        source = parse_source(text, format="mmcif")
        with pytest.warns(UserWarning, match="occupancy_discarded"):
            structure, report = read_structure(source, errors="recover", library=library)
        n, ca = structure.system.atom_index([AtomSite("A", 0, name) for name in ("N", "CA")])
        assert structure.coordinates[n].tolist() == [1, 2, 3]
        assert not known(structure.occupancy_state[n]) and not known(structure.occupancy_uncertainty_state[n])
        assert structure.occupancy[ca] == 1 and bond_order(structure.system, n, ca) == 1
        assert "coordinate_only_read" not in report.summary()
        assert (
            "occupancy_discarded" not in read_structure(source, model=2, errors="recover", library=library)[1].summary()
        )
        with pytest.raises(ContradictionError, match="occupancy_out_of_range"):
            read_structure(source, library=library, errors="record")

    @pytest.mark.parametrize(
        ("occupancy", "esd"), [("0.50", "-0.01"), ("0.50(1)", "0.02")], ids=["negative", "conflict"]
    )
    def test_discards_invalid_uncertainty(self, read, occupancy, esd):
        text = ALANINE.replace("HETATM 1", "_atom_site.occupancy\n_atom_site.occupancy_esd\nHETATM 1")
        with pytest.warns(UserWarning, match="occupancy_uncertainty_discarded"):
            structure, report = read(f"{text.rstrip()} {occupancy} {esd}\n", errors="recover")
        (ca,) = structure.system.atom_index([AtomSite("A", 0, "CA")])
        assert structure.occupancy[ca] == 0.5 and not known(structure.occupancy_uncertainty_state[ca])
        assert "coordinate_only_read" not in report.summary()

    @pytest.mark.parametrize(
        ("occupancy", "x", "ranking"),
        [("?", 0, "source_order"), ("0.6", 10, "known_occupancy"), ("-0.02(1)", 10, "known_occupancy")],
        ids=["missing", "mixed", "within-uncertainty"],
    )
    def test_unknown_alternate_occupancy(self, read, occupancy, x, ranking):
        text = ALTERNATES.partition("HETATM 1 ")[0] + f"""HETATM 1 C CA B ALA A 1 0 0 0 ? 1 A
HETATM 2 C CA A ALA A 1 10 0 0 {occupancy} 1 A
"""
        with pytest.warns(UserWarning, match="altloc_occupancy_recovered"):
            structure, report = read(text, errors="recover")
        assert structure.coordinates[structure.coordinate_mask, 0].tolist() == [x]
        if occupancy == "-0.02(1)":
            assert structure.occupancy[structure.coordinate_mask].tolist() == [-0.02]
        (issue,) = report.records.where(code="altloc_occupancy_recovered")
        assert issue.detail["ranking"] == ranking
        assert issue.sources[0].item == "occupancy"
        assert "altloc_tie_by_label" not in report.summary()

    def test_unreadable_file_is_empty(self, tmp_path, monkeypatch):
        path = tmp_path / "broken.cif"
        path.write_text("data_broken\nloop_\n_atom_site.id\n'\n")
        monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(tmp_path / "ccd.safetensors"))
        with pytest.warns(UserWarning, match="coordinate_only_read"):
            structure, report = read_structure(path, errors="recover")
        assert structure.coordinates.shape == (0, 3)
        assert report.selection.errors == "recover"
        assert report.source.path == str(path)
        assert report.source.format == "mmcif"
        (issue,) = report.records.where(code="coordinate_only_read")
        assert issue.detail["error"] == "cif_syntax"

    def test_listed_sequence(self, library):
        source = parse_source("SEQRES   1 A    3  CYS GLY\nEND\n", format="pdb")
        with pytest.raises(ContradictionError, match="pdb_column"):
            read_structure(source, library=library)
        with pytest.warns(UserWarning, match="seqres_count_mismatch"):
            structure, report = read_structure(source, library=library, errors="recover")
        assert structure.system.text("component", structure.system.component_symbol).tolist() == ["CYS", "GLY"]
        (issue,) = report.records.where(code="seqres_count_mismatch")
        assert issue.detail == {"chain": "A", "declared": 3, "actual": 2}
        assert issue.sources == (SourceRef("SEQRES", 0, "numRes"),)
        with pytest.raises(ContradictionError, match="pdb_column"):
            read_structure(source, library=library)

    def test_undeclared_chain(self, library, mmcif_text):
        text = mmcif_text.replace(" D CA ", " C CA ").replace("ZN B 2 . ? 5.1", "ZN C 2 . ? 5.1")
        source = parse_source(text, format="mmcif")
        with pytest.warns(UserWarning, match="undeclared_chain"):
            structure, report = read_structure(source, model=2, library=library, errors="recover")
        (issue,) = report.records.where(code="undeclared_chain")
        assert issue.detail == {"chain": "C", "model": 2}
        assert issue.sources == (SourceRef("atom_site", 5, "label_asym_id", source.block),)
        assert "C" in structure.system.text("instance", structure.system.instance_symbol)
        _, other = read_structure(source, model=1, library=library, errors="recover")
        assert "undeclared_chain" not in other.summary()
        with pytest.raises(ContradictionError, match="asym_undeclared"):
            read_structure(source, model=2, library=library)

    def test_later_model_adds_water(self, library, mmcif_text):
        text = mmcif_text.replace(" D CA ", " C CA ").replace(
            "2 non-polymer 'zinc ion'", "2 non-polymer Zn\n3 water HOH"
        )
        text = text.replace(
            "loop_\n_struct_conn.id", "HETATM 7 O O . HOH C 3 . ? 3 4 5 1 20 102 HOH P O 2\nloop_\n_struct_conn.id"
        )
        source = parse_source(text, format="mmcif")
        structure, report = read_structure(source, model=2, library=library)
        (oxygen,) = structure.system.atom_index([AtomSite("C", 0, "O")])
        assert structure.coordinates[oxygen].tolist() == [3, 4, 5]
        assert report.summary()["model_water_chain"] == 1
        assert "model_water_chain" not in read_structure(source, model=1, library=library)[1].summary()

    def test_observed_element(self, read):
        text = ALANINE.replace("1 C CA ALA", "1 N CA ALA")
        with pytest.warns(UserWarning, match="element_differs_from_reference"):
            structure, report = read(text, errors="recover")
        assert structure.system.atomic_number.tolist() == [7]
        assert structure.coordinates.tolist() == [[1.0, 2.0, 3.0]]
        assert not structure.system.component_topology_complete.any()
        (issue,) = report.records.where(code="element_differs_from_reference")
        assert issue.sources[0] == SourceRef("atom_site", 0, block="ALA")

    def test_warnings_by_code(self, tmp_path, monkeypatch, ccd_artifact):
        monkeypatch.setenv("OFOLDX_CCD_ARTIFACT", str(ccd_artifact))
        path = tmp_path / "two.pdb"
        path.write_text("SEQRES   1 A    2  GLY\nSEQRES   1 B    2  ALA\nEND\n")
        with pytest.warns(UserWarning, match="seqres_count_mismatch") as caught:
            structure = read_input(path, errors="recover")
        assert sum("seqres_count_mismatch" in str(w.message) for w in caught) == 1
        assert len(structure.system.instance_symbol) == 2


class TestReadStructure:
    @pytest.mark.parametrize(
        ("sequence", "index", "heavy", "hydrogens"),
        [
            ("ACE GLY", 0, {"C", "O", "CH3"}, 3),
            ("FOR GLY", 0, {"C", "O"}, 1),
            ("GLY NH2", 1, {"N"}, 2),
            ("GLY NME", 1, {"N", "C"}, 4),
        ],
        ids=["acetyl", "formyl", "amide", "methylamide"],
    )
    def test_unobserved_cap(self, read, sequence, index, heavy, hydrogens):
        structure, _ = read(f"SEQRES   1 A    2  {sequence}\nEND\n", format="pdb")
        retained = names(structure, index)
        assert heavy <= retained
        assert len(retained - heavy) == hydrogens
        assert structure.system.component_topology_complete[index]
        assert not structure.system.component_heavy_atoms_complete[index]

    def test_assumed_junction_hydrogens(self, read, dipeptide):
        rules = AssumptionSet(frozenset({AssumptionRule.UNSTATED_JUNCTION_STANDARD}))
        structure, report = read(dipeptide(nstd_linkage="?"), assumptions=rules)
        assert report.summary()["standard_junction_assumed"] == 1
        system = structure.select(hydrogens=False).system
        (n,) = system.atom_index([AtomSite("A", 1, "N")])
        assert system.implicit_hydrogens_state[n] == state(Resolution.KNOWN, Basis.ASSUMED)

    def test_assumed_metal_coordination(self, read, atom_line):
        link = f"LINK{'':8}N    GLY A   1{'':16}ZN    ZN B 101"
        nitrogen = atom_line(1, "N", "GLY", "A", 1, element="N")
        zinc = atom_line(2, "ZN", "ZN", "B", 101, (3.1, 2, 3), element="ZN", record="HETATM")
        rules = AssumptionSet(frozenset({AssumptionRule.LINK_METAL_COORDINATION}))
        structure, report = read("\n".join([link, nitrogen, "TER", zinc, "END"]), format="pdb", assumptions=rules)
        (record,) = report.records.where(code="link_coordination_assumed")
        assert record.sources[0].category == "LINK"
        system = structure.system
        (n,) = system.atom_index([AtomSite("A", 0, "N")])
        assert system.implicit_hydrogens_state[n] == state(Resolution.KNOWN, Basis.ASSUMED)
        assert system.atom_valence_state[n] == state(Resolution.KNOWN, Basis.REFERENCE)

    def test_junction_removes_leaving_atoms(self, read, dipeptide):
        structure, _ = read(dipeptide())
        assert not {"OXT", "HXT"} & names(structure, 0)
        assert "H2" not in names(structure, 1)
        assert {"OXT", "HXT"} <= names(structure, 1)

    def test_materialised_hydrogens_unobserved(self, read, dipeptide):
        structure, _ = read(dipeptide())
        hydrogen = structure.system.atomic_number == 1
        assert hydrogen.any()
        assert (structure.coordinate_evidence[hydrogen] == CoordinateEvidence.NONE).all()
        assert (structure.coordinate_evidence[~hydrogen] == CoordinateEvidence.OBSERVED).all()

    def test_report_names_value(self, read, dipeptide):
        structure, report = read(dipeptide())
        assert report.structure_digest == structure.digest()
        assert report.bulk["standard_junction_endpoint"] == 2
        assert report.source.format == "mmcif"

    def test_charge_finding_sources(self, read, dipeptide):
        text = dipeptide().replace("? 1 GLY A O 1", "-1 1 GLY A O 1")
        _, report = read(text)
        (finding,) = report.unknowns().where(code="no_balancing_fragment_absent")
        assert [ref.row for ref in finding.sources if ref.category == "atom_site"] == [3]
        assert any(ref.category == "artifact" for ref in finding.sources)

    def test_identity_assembly_bond(self, read, disulfide):
        source = "".join(line for line in disulfide.splitlines(keepends=True) if not line.startswith("ATOM 3 H"))
        operators = ASSEMBLY.replace("oper_expression 1,2", "oper_expression 1").replace(
            "asym_id_list A", "asym_id_list A,B"
        )
        structure, _ = read(source + operators, assembly="1")
        assert [structure.copy_id(i).asym for i in range(2)] == ["A", "B"]
        assert disulfides(structure).sum() == 1
        assert not len(structure.system.external_atom)

    def test_assembly_finding_subject(self, read, dipeptide):
        text = dipeptide().replace("? 1 GLY A O 1", "-1 1 GLY A O 1")
        operators = ASSEMBLY.replace("1 0 0 0 0 1", "1 0 0 0.0005 0 1", 1).replace("1 0 0 40", "1.000015 0 0 0")
        structure, report = read(text + operators, assembly="1")
        (finding,) = report.unknowns().where(code="no_balancing_fragment_absent")
        (oxygen,) = structure.system.atom_index([AtomSite("A", 0, "O")])
        assert finding.subject[1] == oxygen

    def test_isolated_charge_change(self, read):
        items = make_items(
            {"id": "ION", "type": "NON-POLYMER"},
            atoms={"atom_id": ["X1"], "type_symbol": ["CL"], "charge": [-1]},
        )
        definition = define_component(items, scope=DefinitionScope.CALLER)
        text = CHARGED_COPIES + "HETATM 1 CL X1 . ION A 1 0 0 0 1 1 A 0\n"
        structure, report = read(text, components={"ION": definition})
        system = structure.system
        assert structure.atom_site_charge[0] == system.formal_charge[0] == 0
        assert structure.atom_site_charge_state[0] == system.formal_charge_state[0] == DECLARED
        assert definition.charge[0] == -1
        assert not known(system.implicit_hydrogens_state[0])
        assert system.component_protonation_only[0] and not system.component_topology_complete[0]
        assert "charge_differs" in report.summary()

    def test_local_carboxylate(self, read):
        text = CHARGED_COPIES + """HETATM 1 C C . ALA A 1 0 0 0 1 1 A ?
HETATM 2 O O . ALA A 1 1.2 0 0 1 1 A -1
HETATM 3 O OXT . ALA A 1 -0.6 1.1 0 1 1 A ?
HETATM 4 C C . ALA B 1 10 0 0 1 1 B ?
HETATM 5 O O . ALA B 1 11.2 0 0 1 1 B -1
HETATM 6 O OXT . ALA B 1 9.4 1.1 0 1 1 B ?
HETATM 7 H HXT . ALA B 1 8.4 1.1 0 1 1 B ?
HETATM 8 C C . ALA C 1 20 0 0 1 1 C ?
HETATM 9 O O . ALA C 1 21.2 0 0 1 1 C 0
HETATM 10 O OXT . ALA C 1 19.4 1.1 0 1 1 C ?
"""
        structure, _ = read(text)
        system = structure.system
        for chain, charge, orders in [("A", -1, (1, 2)), ("B", -1, (2, 1)), ("C", 0, (2, 1))]:
            c, o, oxt, hxt = system.atom_index([AtomSite(chain, 0, name) for name in ("C", "O", "OXT", "HXT")])
            assert structure.atom_site_charge_state[o] == DECLARED
            assert structure.atom_site_charge[o] == system.formal_charge[o] == charge
            assert system.formal_charge[oxt] == 0
            assert (bond_order(system, c, o), bond_order(system, c, oxt)) == orders
            assert (hxt >= 0) == (chain != "A")
            if hxt >= 0:
                assert structure.coordinate_mask[hxt] == (chain == "B")

    @pytest.mark.parametrize("restated", [False, True], ids=["reference", "restated"])
    def test_guanidinium_resonance(self, read, restated):
        ligand = read_smiles("NC(=[NH2+])NCCNC(=[NH2+])N", component_id="LIG").component
        text = CHARGED_COPIES + """HETATM 1 N N1 . LIG A 1 0 0 0 1 1 A 1
HETATM 2 C C1 . LIG A 1 1 0 0 1 1 A 0
HETATM 3 N N2 . LIG A 1 2 0 0 1 1 A 0
HETATM 4 N N5 . LIG A 1 5 0 0 1 1 A 0
HETATM 5 C C4 . LIG A 1 6 0 0 1 1 A 0
HETATM 6 N N6 . LIG A 1 7 0 0 1 1 A 1
HETATM 7 N N1 . LIG B 1 0 5 0 1 1 B 0
HETATM 8 C C1 . LIG B 1 1 5 0 1 1 B 0
HETATM 9 N N2 . LIG B 1 2 5 0 1 1 B 1
"""
        if restated:
            text += COVALE.replace("QQQ", "LIG").replace("O1", "N2")
        structure, report = read(text, components={"LIG": ligand})
        system = structure.system
        for chain, sites in [("A", ("C1", "N1", "N2")), ("A", ("C4", "N6", "N5")), ("B", ("C1", "N2", "N1"))]:
            carbon, charged, neutral = system.atom_index([AtomSite(chain, 0, name) for name in sites])
            assert system.formal_charge[[charged, neutral]].tolist() == [1, 0]
            assert system.atom_valence[[charged, neutral]].tolist() == [4, 3]
            assert (bond_order(system, carbon, charged), bond_order(system, carbon, neutral)) == (2, 1)
        assert system.component_topology_complete.all()
        assert not system.implicit_hydrogens.any()
        assert report.summary()["local_bond_order"] == 4

    def test_shared_guanidinium_nitrogen(self, read):
        ligand = read_smiles("NC(=[NH2+])NC(=[NH2+])N", component_id="LIG").component
        text = CHARGED_COPIES + """HETATM 1 N N2 . LIG A 1 0 0 0 1 1 A 0
HETATM 2 C C1 . LIG A 1 1 0 0 1 1 A 0
HETATM 3 N N3 . LIG A 1 2 0 0 1 1 A 1
HETATM 4 C C2 . LIG A 1 3 0 0 1 1 A 0
HETATM 5 N N4 . LIG A 1 4 0 0 1 1 A 0
"""
        structure, _ = read(text, components={"LIG": ligand})
        system = structure.system
        left, bridge, right = system.atom_index([AtomSite("A", 0, name) for name in ("C1", "N3", "C2")])
        assert bond_order(system, left, bridge) == bond_order(system, right, bridge) == 1
        assert system.formal_charge[bridge] == 1

    @pytest.mark.parametrize(
        "neighbour, charge",
        [(0, 0), (1, 0), (0, "?"), (0, None)],
        ids=["neutral", "protonated-neighbour", "unknown", "missing-nitrogen"],
    )
    def test_iminium_addition(self, read, neighbour, charge):
        ligand = read_smiles("NC(=[NH2+])N", component_id="LIG").component
        text = CHARGED_COPIES + f"""HETATM 1 C C1 . LIG A 1 0 0 0 1 1 A 0
HETATM 2 N N1 . LIG A 1 1 0 0 1 1 A {neighbour}
HETATM 3 N N2 . LIG A 1 0 1 0 1 1 A {charge}
HETATM 4 N N3 . LIG A 1 0 0 1 1 1 A 0
HETATM 5 H H3 . LIG A 1 0 2 0 1 1 A 0
HETATM 6 H H4 . LIG A 1 1 1 0 1 1 A 0
HETATM 7 S SG . CYS B 1 -1 0 0 1 1 B ?
_struct_conn.id link
_struct_conn.conn_type_id covale
_struct_conn.ptnr1_label_asym_id A
_struct_conn.ptnr1_label_comp_id LIG
_struct_conn.ptnr1_label_atom_id C1
_struct_conn.ptnr2_label_asym_id B
_struct_conn.ptnr2_label_comp_id CYS
_struct_conn.ptnr2_label_atom_id SG
_struct_conn.ptnr1_symmetry 1_555
_struct_conn.ptnr2_symmetry 1_555
_struct_conn.pdbx_value_order sing
"""
        if charge is None:
            text = "".join(
                row
                for row in text.splitlines(keepends=True)
                if not row.startswith(("HETATM 3 ", "HETATM 5 ", "HETATM 6 "))
            )
        structure, report = read(text, components={"LIG": ligand})
        system = structure.system
        carbon, first, second = system.atom_index([AtomSite("A", 0, name) for name in ("C1", "N1", "N2")])
        if charge is None:
            assert "internal_edit_unresolved" in report.summary()
            assert bond_order(system, carbon, second) is None
            return
        assert bond_order(system, carbon, first) == bond_order(system, carbon, second) == 1
        assert system.atom_valence[carbon] == 4 and system.formal_charge[first] == neighbour
        if charge == "?":
            assert not known(system.formal_charge_state[second]) and not known(system.atom_valence_state[second])
        else:
            assert system.formal_charge[second] == charge and system.atom_valence[second] == 3

    def test_terminal_oxygen_charge(self, read):
        text = CHARGED_COPIES + """HETATM 1 P P . DA A 1 0 0 0 1 1 A ?
HETATM 2 O OP1 . DA A 1 1.4 0 0 1 1 A -1
HETATM 3 O OP2 . DA A 1 -0.5 1.4 0 1 1 A ?
HETATM 4 O OP3 . DA A 1 -0.5 -1.4 0 1 1 A ?
HETATM 5 P P . DA B 1 10 0 0 1 1 B ?
HETATM 6 O OP1 . DA B 1 11.4 0 0 1 1 B -1
HETATM 7 O OP2 . DA B 1 9.5 1.4 0 1 1 B ?
HETATM 8 O OP3 . DA B 1 9.5 -1.4 0 1 1 B -1
HETATM 9 ZN ZN . ZN C 1 13.4 0 0 1 1 C ?
_struct_conn.id metalc1
_struct_conn.conn_type_id metalc
_struct_conn.ptnr1_label_asym_id B
_struct_conn.ptnr1_label_comp_id DA
_struct_conn.ptnr1_label_seq_id .
_struct_conn.ptnr1_label_atom_id OP1
_struct_conn.ptnr2_label_asym_id C
_struct_conn.ptnr2_label_comp_id ZN
_struct_conn.ptnr2_label_seq_id .
_struct_conn.ptnr2_label_atom_id ZN
_struct_conn.ptnr1_symmetry 1_555
_struct_conn.ptnr2_symmetry 1_555
_symmetry.space_group_name_H-M 'P 1'
"""
        structure, report = read(text)
        system = structure.system
        assert np.count_nonzero(system.bond_kind == BondKind.COORDINATION) == 1
        sites = ("P", "OP1", "OP2", "OP3", "HOP2", "HOP3")
        p, o1, o2, o3, h2, h3 = system.atom_index([AtomSite("B", 0, name) for name in sites])
        assert system.formal_charge[[o1, o3]].tolist() == [-1, -1]
        assert (bond_order(system, p, o1), bond_order(system, p, o2), bond_order(system, p, o3)) == (1, 2, 1)
        assert h2 == h3 == -1
        (unknown,) = report.unknowns().where(code="no_balancing_fragment_absent")
        assert unknown.subject[1] == system.atom_index([AtomSite("A", 0, "OP1")])[0]

    def test_aromatic_proton_position(self, read):
        text = CHARGED_COPIES + """HETATM 1 N ND1 . HIS A 1 0 0 0 1 1 A 0
HETATM 2 C CE1 . HIS A 1 1.1 0.8 0 1 1 A ?
HETATM 3 N NE2 . HIS A 1 2.2 0 0 1 1 A 0
HETATM 4 N ND1 . HIS B 1 10 0 0 1 1 B 0
HETATM 5 C CE1 . HIS B 1 11.1 0.8 0 1 1 B ?
HETATM 6 N NE2 . HIS B 1 12.2 0 0 1 1 B 0
HETATM 7 H HD1 . HIS B 1 9.0 0.3 0 1 1 B ?
HETATM 8 N ND1 . HIS C 1 20 0 0 1 1 C 0
HETATM 9 C CE1 . HIS C 1 21.1 0.8 0 1 1 C ?
HETATM 10 N NE2 . HIS C 1 22.2 0 0 1 1 C 0
HETATM 11 H HE2 . HIS C 1 23.2 0.3 0 1 1 C ?
"""
        structure, report = read(text)
        losses = report.records.where(code="reference_proton_lost")
        assert {rec.detail["hydrogen"] for rec in losses} == {"HD1", "HE2"}
        sources = {ref.row for record in losses for ref in record.sources if ref.category == "atom_site"}
        assert {6, 10} <= sources
        system = structure.system
        for chain, proton, orders in [("A", None, (None, None)), ("B", "HD1", (1, 2)), ("C", "HE2", (2, 1))]:
            nd, c, ne = system.atom_index([AtomSite(chain, 0, name) for name in ("ND1", "CE1", "NE2")])
            assert structure.atom_site_charge_state[nd] == DECLARED
            assert structure.atom_site_charge[nd] == system.formal_charge[nd] == 0
            expected = Resolution.KNOWN if proton else Resolution.UNKNOWN
            assert (resolution(system.implicit_hydrogens_state[[nd, ne]]) == expected).all()
            assert (bond_order(system, nd, c), bond_order(system, ne, c)) == orders
            for name in ("HD1", "HE2"):
                (h,) = system.atom_index([AtomSite(chain, 0, name)])
                assert (h >= 0) == (name == proton)
                if h >= 0:
                    assert structure.coordinate_mask[h]

    @pytest.mark.parametrize(
        ("charge", "repeated"),
        [("0", False), ("-1", False), ("?", False), ("0", True)],
        ids=["alcohol", "alkoxide", "unknown", "connectivity-restated"],
    )
    @pytest.mark.parametrize(
        "assumptions",
        [AssumptionSet.EMPTY, AssumptionSet(frozenset({AssumptionRule.UNSTATED_COVALENT_ORDER_SINGLE}))],
        ids=["default", "assume-single"],
    )
    def test_carbonyl_addition(self, read, charge, repeated, assumptions):
        text = CHARGED_COPIES + f"""HETATM 1 C C . ALA A 1 0 0 0 1 1 A ?
HETATM 2 O O . ALA A 1 1.4 0 0 1 1 A {charge}
HETATM 3 C CA . ALA A 1 -0.5 1.4 0 1 1 A ?
HETATM 4 N N . ALA B 1 -0.5 -0.7 1.2 1 1 B ?
HETATM 5 C CB . ALA C 1 -0.5 -0.7 -1.2 1 1 C ?
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_symmetry
_struct_conn.pdbx_value_order
one covale B ALA N A ALA C 1_555 1_555 ?
two covale A ALA C C ALA CB 1_555 1_555 sing
"""
        if repeated:
            text += "three covale A ALA C A ALA O 1_555 1_555 ?\n"
        structure, report = read(text, assumptions=assumptions)
        system = structure.system
        c, o, n = system.atom_index([AtomSite("A", 0, "C"), AtomSite("A", 0, "O"), AtomSite("B", 0, "N")])
        assert bond_order(system, c, o) == 1, report.summary()
        assert bond_order(system, c, n) == 1
        assert state(Resolution.KNOWN, Basis.ASSUMED) not in system.bond_order_state
        assert "covalent_order_assumed" not in report.summary()
        assert "OXT" not in names(structure, 0)
        if charge == "?":
            assert not known(system.formal_charge_state[o]) and not known(system.implicit_hydrogens_state[o])
            assert "product_state_unresolved" in report.summary()
        else:
            assert system.formal_charge[o] == int(charge) and system.implicit_hydrogens[o] == 1 + int(charge)
            assert "product_state_unresolved" not in report.summary()

    def test_model_selected(self, read, dipeptide):
        first, _ = read(dipeptide(models=2))
        second, report = read(dipeptide(models=2), model=2)
        assert report.selection.model_number == 2
        assert not np.array_equal(first.coordinates, second.coordinates)

    @pytest.mark.parametrize("declared", [False, True], ids=["overlap", "declared-ensemble"])
    def test_coherent_altloc(self, read, declared):
        compatible = 14.0 if declared else 10.3
        text = ALTERNATES.format(
            compatible=compatible,
            incompatible=4.0 if declared else 0.3,
            independent_a="E" if declared else "A",
            independent_b="F" if declared else "B",
        )
        if declared:
            text += ALTERNATE_ENSEMBLES
        local, _ = read(text)
        coherent, report = read(text, altloc="coherent")
        sites = [AtomSite(chain, 0, "CA") for chain in ("A", "B", "C")]
        local_atoms, selected_atoms = local.system.atom_index(sites), coherent.system.atom_index(sites)
        np.testing.assert_equal(local.coordinates[local_atoms, 0], [0.0, 4.0 if declared else 0.3, 25.0])
        np.testing.assert_equal(coherent.coordinates[selected_atoms, 0], [0.0, compatible, 25.0])
        nitrogen = coherent.system.atom_index([AtomSite("C", 0, "N")])
        np.testing.assert_equal(coherent.coordinates[nitrogen, 0], [30.0])
        assert report.selection.coherent_alternates == ((0, "A"), (2, "D"))

    def test_compatible_occupancy_sampling(self, read):
        text = ALTERNATES.format(compatible=14.0, incompatible=4.0, independent_a="E", independent_b="F")
        text += ALTERNATE_ENSEMBLES
        sites = [AtomSite(chain, 0, "CA") for chain in ("A", "B", "C")]

        def selections(seed):
            generator = np.random.default_rng(seed)
            result = []
            for _ in range(24):
                structure, report = read(text, altloc="sample_occupancy", generator=generator)
                indices = structure.system.atom_index(sites)
                result.append(tuple(structure.coordinates[indices, 0]))
                labels = report.selection.coherent_alternates
                assert len(labels) == 3 and report.selection.altloc == "sample_occupancy"
            return result

        states = selections(7)
        assert states == selections(7)
        assert {(a, b) for a, b, _ in states} == {(0.0, 14.0), (10.0, 4.0)}
        assert {c for a, b, c in states if (a, b) == (0.0, 14.0)} == {20.0, 25.0}

    @pytest.mark.parametrize(
        ("x", "y", "ensemble"), [(20, 30, ALTERNATE_ENSEMBLES), (10.8, 0.8, "")], ids=["ensemble", "overlap"]
    )
    def test_linked_occupancy(self, library, x, y, ensemble):
        # Three sites report the same 70/30 event. Its weight must not be cubed.
        text = ALTERNATES.partition("HETATM 1 ")[0] + f"""HETATM 1 C CA A ALA A 1 0 0 0 0.70 1 A
HETATM 2 C CA B ALA A 1 10 0 0 0.30 1 A
HETATM 3 C CA D ALA B 1 {x} 0 0 0.70 1 B
HETATM 4 C CA C ALA B 1 {y} 0 0 0.30 1 B
HETATM 5 C CA A ALA C 1 1.6 0 0 0.70 1 C
HETATM 6 C CA B ALA C 1 11.6 0 0 0.30 1 C
"""
        source = parse_source(text + ensemble, format="mmcif")
        generator = np.random.default_rng(7)
        states = []
        for _ in range(64):
            _, report = read_structure(source, library=library, altloc="sample_occupancy", generator=generator)
            states.append(tuple(label for _, label in report.selection.coherent_alternates))
        assert set(states) == {("A", "D", "A"), ("B", "C", "B")}
        assert states.count(("A", "D", "A")) / len(states) == pytest.approx(0.70, abs=0.16)

    def test_linked_zero_occupancy(self, read):
        text = ALTERNATES.format(compatible=14.0, incompatible=4.0, independent_a="E", independent_b="F")
        # Coherent selection favors A/D, but D has zero sampling weight.
        text = text.replace("0.39", "0.00").replace("0.61", "0.10") + ALTERNATE_ENSEMBLES
        generator = np.random.default_rng(8)
        for _ in range(12):
            _, report = read(text, altloc="sample_occupancy", generator=generator)
            assert report.selection.coherent_alternates[:2] == ((1, "B"), (3, "C"))

    def test_zero_weight_occupancy_fallback(self, read):
        text = ALTERNATES.format(compatible=14.0, incompatible=4.0, independent_a="E", independent_b="F")
        text = text.replace("0.20", "0.00").replace("0.80", "0.00")
        structure, _ = read(text, altloc="sample_occupancy", generator=np.random.default_rng(9))
        atom = structure.system.atom_index([AtomSite("C", 0, "CA")]).item()
        assert structure.coordinates[atom, 0] == 20.0

    def test_occupancy_requires_generator(self, read):
        with pytest.raises(InvalidRequestError) as raised:
            read(ALANINE, altloc="sample_occupancy")
        assert raised.value.code == "value_invalid"

    def test_coherent_altloc_refuses_incompatible_states(self, read):
        text = ALTERNATES.format(compatible=0.2, incompatible=0.3, independent_a="A", independent_b="B")
        text = text.replace("10 0 0 0.30", "0.4 0 0 0.30")
        with pytest.raises(InsufficientInformationError) as raised:
            read(text, altloc="coherent")
        assert raised.value.code == "altloc_no_coherent_state"
        with pytest.warns(UserWarning, match="altloc_selection_recovered"):
            recovered, report = read(text, altloc="coherent", errors="recover")
        assert report.selection.altloc == "highest_occupancy"
        assert recovered.digest() == read(text)[0].digest()

    @pytest.mark.parametrize("occupancy", [".", "?"], ids=["blank", "unknown"])
    def test_coherent_altloc_requires_occupancy(self, read, occupancy):
        text = ALTERNATES.format(compatible=10.3, incompatible=0.3, independent_a="A", independent_b="B")
        with pytest.raises(InsufficientInformationError) as raised:
            read(text.replace("0.61", occupancy), altloc="coherent")
        assert raised.value.code == "altloc_occupancy_unknown"

    @pytest.mark.parametrize(
        ("nstd_linkage", "expected"), [("no", 1.34), ("yes", 11.34)], ids=["standard", "nonstandard"]
    )
    def test_coherent_altloc_respects_standard_junction(self, read, dipeptide, nstd_linkage, expected):
        header = dipeptide(nstd_linkage=nstd_linkage).partition("ATOM 1 ")[0]
        text = header + """ATOM 1 C C A GLY A 1 1 ? 0 0 0 0.70 10 ? 1 GLY A C 1
ATOM 2 C C B GLY A 1 1 ? 10 0 0 0.30 10 ? 1 GLY A C 1
ATOM 3 N N A GLY A 1 2 ? 1.34 0 0 0.39 10 ? 2 GLY A N 1
ATOM 4 N N B GLY A 1 2 ? 11.34 0 0 0.61 10 ? 2 GLY A N 1
"""
        structure, _ = read(text, altloc="coherent", errors="record")
        nitrogen = structure.system.atom_index([AtomSite("A", 1, "N")])
        np.testing.assert_allclose(structure.coordinates[nitrogen, 0], [expected])

    @pytest.mark.parametrize(
        ("fixed", "shared"), [("N", False), ("C", False), ("C", True)], ids=["fixed-N", "fixed-C", "shared-C"]
    )
    def test_coherent_altloc_keeps_fixed_junction(self, read, dipeptide, fixed, shared):
        header = dipeptide().partition("ATOM 1 ")[0]
        varying = "N" if fixed == "C" else "C"
        positions = {"C": (1, 0.0), "N": (2, 1.34)}
        fixed_position, fixed_x = positions[fixed]
        variable_position, variable_x = positions[varying]
        observations = [
            (fixed, fixed, ".", fixed_position, fixed_x, 0, 1.0),
            (varying, varying, "A", variable_position, 10, 0, 0.7),
            (varying, varying, "B", variable_position, variable_x, 0, 0.3),
        ]
        if shared:
            observations.extend(
                [
                    ("C", "CA", "A", fixed_position, -1, 2, 0.75),
                    ("C", "CA", "B", fixed_position, -1, -2, 0.25),
                ]
            )
        text = header + "".join(
            f"ATOM {i} {element} {atom} {label} GLY A 1 {position} ? {x} {y} 0 {occupancy} 10 ? "
            f"{position} GLY A {atom} 1\n"
            for i, (element, atom, label, position, x, y, occupancy) in enumerate(observations, 1)
        )
        sites = [AtomSite("A", 0, "C"), AtomSite("A", 1, "N")]
        for policy, expected in (("highest_occupancy", 10.0 - fixed_x), ("coherent", 1.34)):
            structure, _ = read(text, altloc=policy)
            carbon, nitrogen = structure.coordinates[structure.system.atom_index(sites)]
            assert np.linalg.norm(carbon - nitrogen) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("connection", "expected"),
        [
            ("hydrog A GLY 1 O A GLY 2 N 1_555 1_555", 1.34),
            ("covale A GLY 2 N A GLY 1 C 1_555 1_555", 1.34),
            ("covale A GLY 1 CA A GLY 2 CA 1_555 1_555", 1.34),
            ("covale A GLY 1 CA A GLY 2 N ? 1_555", 1.34),
            ("covale A GLY 1 CA A GLY 2 N 1_555 1_555", 8.66),
        ],
        ids=["contact", "restated-junction", "other-atoms", "unknown-frame", "other-junction"],
    )
    def test_coherent_altloc_interprets_explicit_connections(self, read, dipeptide, connection, expected):
        header = dipeptide().partition("ATOM 1 ")[0]
        text = header + f"""ATOM 1 C C A GLY A 1 1 ? 10 0 0 0.70 10 ? 1 GLY A C 1
ATOM 2 C C B GLY A 1 1 ? 0 0 0 0.30 10 ? 1 GLY A C 1
ATOM 3 N N . GLY A 1 2 ? 1.34 0 0 1.00 10 ? 2 GLY A N 1
ATOM 4 O O . GLY A 1 1 ? 1.34 2.8 0 1.00 10 ? 1 GLY A O 1
ATOM 5 C CA . GLY A 1 1 ? 0 1.3 0 1.00 10 ? 1 GLY A CA 1
ATOM 6 C CA . GLY A 1 2 ? 2.8 0 0 1.00 10 ? 2 GLY A CA 1
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_symmetry
conn1 {connection}
"""
        structure, _ = read(text, altloc="coherent", errors="record")
        sites = [AtomSite("A", 0, "C"), AtomSite("A", 1, "N")]
        carbon, nitrogen = structure.coordinates[structure.system.atom_index(sites)]
        assert np.linalg.norm(carbon - nitrogen) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("shared", "occupancy", "expected"),
        [(False, 1.0, 10.0), (True, 1.0, 10.0), (True, 0.0, 0.0)],
        ids=["fixed", "shared", "zero-occupancy"],
    )
    def test_coherent_altloc_checks_fixed_overlap(self, read, shared, occupancy, expected):
        header = ALTERNATES.partition("HETATM 1 ")[0]
        text = header + f"""HETATM 1 C CA A ALA A 1 0 0 0 0.70 1 A
HETATM 2 C CA B ALA A 1 10 0 0 0.30 1 A
HETATM 3 C CA . ALA B 1 0.3 0 0 {occupancy} 1 B
"""
        if shared:
            text += """HETATM 4 C CB A ALA B 1 5 2 0 0.75 1 B
HETATM 5 C CB B ALA B 1 5 -2 0 0.25 1 B
"""
        structure, _ = read(text, altloc="coherent")
        atom = structure.system.atom_index([AtomSite("A", 0, "CA")]).item()
        assert structure.coordinates[atom, 0] == expected

    @pytest.mark.parametrize(
        ("label", "component", "atom", "entity", "occupancy", "selected_alt", "masked_row"),
        [("B", "HOH", "O", 2, 0.4, 0.0, 2), (".", "ZN", "ZN", 3, 0.5, 0.0, 2), ("B", "HOH", "O", 2, 1.0, 10.0, 3)],
        ids=["lettered-water", "unlettered-ion", "fully-occupied-water"],
    )
    def test_coherent_altloc_respects_conditional_occupancy(
        self, read, label, component, atom, entity, occupancy, selected_alt, masked_row
    ):
        header = (
            ALTERNATES.partition("HETATM 1 ")[0]
            .replace("1 non-polymer\n", "1 non-polymer\n2 water\n3 non-polymer\n")
            .replace("B 1\nC 1\n", f"B {entity}\nC 2\nD 2\n")
        )
        text = header + f"""HETATM 1 C CA A ALA A 1 0 0 0 0.55 1 A
HETATM 2 C CA B ALA A 1 10 0 0 0.45 1 A
HETATM 3 {atom} {atom} {label} {component} B {entity} 0.3 0 0 {occupancy} 1 B
HETATM 4 O O A HOH C 2 10.3 0 0 0.10 1 C
HETATM 5 O O . HOH D 2 20 0 0 0.10 1 D
"""
        structure, report = read(text, altloc="coherent")
        sites = [AtomSite("A", 0, "CA"), AtomSite("B", 0, atom), AtomSite("C", 0, "O"), AtomSite("D", 0, "O")]
        selected = structure.system.atom_index(sites)
        assert (selected >= 0).all()
        assert structure.coordinates[selected[0], 0] == selected_alt
        assert structure.coordinate_mask[selected].tolist() == [True, masked_row != 2, masked_row != 3, True]
        assert report.selection.coherent_absences == (masked_row,)

    @pytest.mark.parametrize("entity, component, atom", [("water", "HOH", "O"), ("non-polymer", "ZN", "ZN")])
    def test_sample_optional_site(self, library, entity, component, atom):
        header = ALTERNATES.partition("HETATM 1 ")[0].replace("1 non-polymer", f"1 non-polymer\n2 {entity}")
        text = header.replace("B 1\nC 1\n", "B 2\n") + f"""HETATM 1 C CA A ALA A 1 0 0 0 0.60 1 A
HETATM 2 C CA B ALA A 1 10 0 0 0.40 1 A
HETATM 3 {atom} {atom} . {component} B 2 0.3 0 0 0.40 1 B
"""
        source = parse_source(text, format="mmcif")
        generator = np.random.default_rng(42)
        states = []
        for _ in range(64):
            structure, _ = read_structure(source, library=library, altloc="sample_occupancy", generator=generator)
            a, b = structure.system.atom_index([AtomSite("A", 0, "CA"), AtomSite("B", 0, atom)])
            states.append((structure.coordinates[a, 0], structure.coordinate_mask[b]))
        assert set(states) == {(0.0, False), (10.0, False), (10.0, True)}
        assert states.count((0.0, False)) / len(states) == pytest.approx(0.60, abs=0.16)

    @pytest.mark.parametrize(
        ("entity", "component", "atom", "expected", "neighbor_present"),
        [("non-polymer", "ZN", "ZN", 10.0, True), ("water", "HOH", "O", 0.0, False)],
        ids=["ion-before-water", "water-against-water"],
    )
    def test_altloc_water_priority(self, read, entity, component, atom, expected, neighbor_present):
        header = ALTERNATES.partition("HETATM 1 ")[0].replace("1 non-polymer", f"1 water\n2 {entity}")
        text = header.replace("B 1\nC 1\n", "B 2\n") + f"""HETATM 1 O O A HOH A 1 0 0 0 0.80 1 A
HETATM 2 O O B HOH A 1 10 0 0 0.10 1 A
HETATM 3 {atom} {atom} . {component} B 2 0.3 0 0 0.15 1 B
"""
        structure, _ = read(text, altloc="coherent")
        water, neighbor = structure.system.atom_index([AtomSite("A", 0, "O"), AtomSite("B", 0, atom)])
        assert structure.coordinate_mask[[water, neighbor]].tolist() == [True, neighbor_present]
        assert structure.coordinates[water, 0] == expected

    @pytest.mark.parametrize(
        ("label", "oxygen_label", "occupancy", "linked", "first", "absent"),
        [
            ("B", "B", 0.35, False, 0.65, True),
            (".", ".", 0.35, False, 0.65, True),
            ("B", "B", 0.35, False, 0.45, False),
            ("B", ".", 0.35, False, 0.65, False),
            ("B", "B", 1.0, False, 0.65, False),
            ("B", "B", 0.35, True, 0.65, False),
        ],
        ids=["lettered", "unlettered", "minor-clash", "shared-atom", "full-atom", "covalent"],
    )
    def test_coherent_altloc_ligand(self, read, label, oxygen_label, occupancy, linked, first, absent):
        header = ALTERNATES.partition("HETATM 1 ")[0].replace("1 non-polymer", "1 non-polymer\n2 non-polymer")
        text = header.replace("B 1\nC 1\n", "B 2\n") + f"""HETATM 1 C CA A ALA A 1 0 0 0 {first:.2f} 1 A
HETATM 2 C CA B ALA A 1 10 0 0 {1 - first:.2f} 1 A
HETATM 3 C C {label} ACT B 2 0.3 0 0 0.35 1 B
HETATM 4 O O {oxygen_label} ACT B 2 1.5 0 0 {occupancy} 1 B
HETATM 5 O OXT {label} ACT B 2 0 1.2 0 0.35 1 B
HETATM 6 C CH3 {label} ACT B 2 -1.1 0 0 0.35 1 B
"""
        if linked:
            text += COVALE.replace("QQQ", "ACT").replace("asym_id A", "asym_id B").replace("C1", "C").replace("O1", "O")
        structure, report = read(text, altloc="coherent")
        sites = [AtomSite("A", 0, "CA"), *(AtomSite("B", 0, name) for name in ("C", "O", "OXT", "CH3"))]
        receptor, *ligand = structure.system.atom_index(sites)
        assert structure.coordinates[receptor, 0] == (0.0 if absent else 10.0)
        assert structure.coordinate_mask[ligand].tolist() == [not absent] * 4
        assert report.selection.coherent_absences == ((2,) if absent else ())

    def test_unknown_model_refused(self, read, dipeptide):
        with pytest.raises(InvalidRequestError) as raised:
            read(dipeptide(), model=9)
        assert raised.value.code == "model_unknown"

    @pytest.mark.parametrize("policy", ["Raise", "ignore", True])
    def test_unknown_policy_refused(self, read, disulfide, policy):  # never a silent "record"
        with pytest.raises(InvalidRequestError) as raised:
            read(disulfide, errors=policy)
        assert raised.value.code == "value_invalid"

    def test_conflict_raises(self, read, disulfide):
        with pytest.raises(ContradictionError) as raised:
            read(disulfide)
        assert raised.value.code == "read_conflicts"
        assert len(raised.value.detail["report"].conflicts())

    def test_conflict_recorded(self, read, disulfide):
        structure, report = read(disulfide, errors="record")
        assert report.selection.errors == "record"
        assert "placed_leaving_atom" in report.summary()
        assert report.structure_digest == structure.digest()

    def test_restated_disulfide_counted_once(self, read, pdb_text):  # SSBOND and CONECT, one edge
        text = pdb_text.replace(SSBOND, f"{SSBOND:<59}{'1555':>6} {'1555':>6}")
        structure, _ = read(text, format="pdb", errors="record")
        bonded = disulfides(structure)
        assert bonded.sum() == 1
        assert structure.system.bond_kind[bonded][0] == BondKind.COVALENT

    def test_ambiguous_conect_serial(self, read, pdb_text):  # CONECT 1 names SG A and ZN
        text = pdb_text.replace("HETATM    3 ZN", "HETATM    1 ZN")
        with pytest.raises(ContradictionError) as raised:
            read(text, format="pdb")
        assert raised.value.code == "key_invalid"
        with pytest.warns(UserWarning, match="coordinate_only_read"):
            structure, report = read(text, format="pdb", errors="recover")
        assert np.count_nonzero(structure.coordinate_evidence == CoordinateEvidence.OBSERVED) == 3
        assert report.source.format == "pdb"

    def test_blank_symmetry_restatement_ambiguous(self, read, pdb_text):  # identity or image partner
        with pytest.raises(InsufficientInformationError) as raised:
            read(pdb_text, format="pdb")
        assert raised.value.code == "read_ambiguous_connections" and len(raised.value.candidates) == 2
        assert {ref.category for ref in raised.value.refs if isinstance(ref, SourceRef)} == {"SSBOND", "CONECT"}
        assert [record.code for record in raised.value.detail["connections"]] == ["ambiguous_connection"]
        _, report = read(pdb_text, format="pdb", errors="record")
        assert report.summary()["ambiguous_connection"] == 1
        with pytest.warns(UserWarning, match="ambiguous_connection"):
            _, recovered = read(pdb_text, format="pdb", errors="recover")
        assert recovered.structure_digest == report.structure_digest

    @pytest.mark.parametrize(
        ("symmetry", "code"), [("", "ambiguous_connection"), (f"{'1555':>6} {'2555':>6}", "conflicting_connection")]
    )
    def test_stated_disulfide_kept_once(self, read, pdb_text, symmetry, code):  # it is an edge in every reading
        stated, other = f"{SSBOND:<59}{'1555':>6} {'1555':>6}", f"{SSBOND.replace('SSBOND   1', 'SSBOND   2'):<59}"
        text = pdb_text.replace(SSBOND, f"{stated}\n{other}{symmetry}")
        structure, report = read(text, format="pdb", errors="record")
        assert disulfides(structure).sum() == 1 and report.summary()[code] == 1

    def test_implausible_restatement_conflict(self, read, pdb_text):  # the 2555 image lies beyond any contact
        text = pdb_text.replace(SSBOND, f"{SSBOND:<59}{'1555':>6} {'2555':>6}")
        with pytest.raises(ContradictionError) as raised:
            read(text, format="pdb")
        assert raised.value.code == "read_conflicts"
        assert "contact_implausible" in raised.value.detail["report"].summary()

    @pytest.mark.parametrize("restated", [{"reverse": True}, {"ids": ("2", "1")}], ids=["reversed", "renumbered"])
    def test_restated_source_reads_same(self, read, zinc_site, restated):  # its identity row represents the edge
        def outcome(text):  # every column but the file's own operation names, and every finding
            structure, report = read(text)
            columns = columns_of(structure)
            del columns["operation_id"]
            return columns, dict(report.summary())

        assert outcome(zinc_site(**restated)) == outcome(zinc_site())

    @pytest.mark.parametrize(
        ("site", "numbering"),
        [
            pytest.param("RCSB", OperationNumbering.ITA, id="rcsb"),
            pytest.param("PDBE", OperationNumbering.ITA, id="pdbe"),
            pytest.param("?", OperationNumbering.FILE, id="unknown"),  # only a recognised archive site marks it
            pytest.param("XYZ", OperationNumbering.FILE, id="other"),
            pytest.param(None, OperationNumbering.FILE, id="user"),
        ],
    )
    def test_wwpdb_codes_read_by_ita(self, read, site, numbering):  # a user file keeps its table's ids
        status = f"_pdbx_database_status.process_site {site}\n" if site else ""
        structure, report = read(SCREWED + status, errors="record")
        system, conflicts = structure.system, int(numbering == OperationNumbering.FILE)
        assert structure.operation_numbering.tolist() == [numbering]
        assert report.records.counts().get("contact_implausible", 0) == conflicts
        assert known(system.transform_state[system.external_transform]).all() == (not conflicts)

    @pytest.mark.parametrize(("assembly", "deviates"), [("1", 0), ("2", 0), ("3", 1)])
    def test_applied_operators_checked(self, read, assembly, deviates):  # 2zex: assembly 1 applies only 1_555
        _, report = read(ALANINE + TRICLINIC + CRYSTAL_OPERATORS, assembly=assembly, errors="record")
        assert report.records.counts().get("operator_matrix_deviates", 0) == deviates

    def test_unparsed_operators_read_unknown(self, read, zinc_site):  # 1l6j: a trailing comma after every operator
        text = zinc_site().replace(" x,y,z\n", " x,y,z,\n").replace(" -x,y,-z\n", " -x,y,-z,\n")
        structure, report = read(text)  # 2_555 names an Unknown operation, but no reading bonds covalently
        assert structure.operation_numbering.tolist() == [OperationNumbering.NONE]
        assert report.summary()["operation_table_unparsable"] == 2 and report.summary()["ambiguous_connection"] == 1

    def test_setting_operations_not_stored(self, read, zinc_site):  # the space group's setting regenerates them
        structure, _ = read(zinc_site().split("loop_\n_space_group_symop")[0])
        assert structure.operation_numbering.tolist() == [OperationNumbering.ITA]
        assert len(structure.operation_id) == 0 and structure.symbols()["operation"] == ()
        assert known(structure.system.transform_state).all()  # 2_555 still names -x,y,-z

    @pytest.mark.parametrize(("connection", "edges"), [("", []), (COVALE, [[0, 1]])], ids=["none", "struct_conn"])
    def test_undefined_components_read_observed(self, read, connection, edges):  # the observed graph, facts Unknown
        structure, report = read(UNDEFINED + connection)
        system = structure.system
        assert system.text("atom", system.atom_symbol).tolist() == ["C1", "O1"]
        assert system.edge_index.T.tolist() == edges and not system.component_topology_complete.any()
        assert report.summary()["reference_incomplete_not_in_library"] == 1

    @pytest.mark.parametrize(("component", "findings"), [("ALA", 2), ("UNL", 0)])
    def test_extra_atom_finding_needs_atoms(self, read, component, findings):  # UNL: its reference_incomplete_absent
        _, report = read(UNDEFINED.replace("QQQ", component))
        assert report.summary().get("observed_atom_not_in_reference", 0) == findings

    @pytest.mark.parametrize("residue", ["GLY", "MSE"], ids=["standard", "modified"])
    def test_sequence_only_source_reads(self, read, dipeptide, residue):
        sequence = dipeptide().split("loop_\n_atom_site")[0]
        structure, _ = read(sequence.replace("GLY", residue))
        assert structure.system.text("component", structure.system.component_symbol).tolist() == [residue, residue]
        assert structure.system.component_topology_complete.all()
        assert (structure.coordinate_evidence == CoordinateEvidence.NONE).all()

    def test_sequence_only_pdb_reads(self, read):  # no ATOM/HETATM: as an mmCIF without atom_site
        structure, _ = read("SEQRES   1 A    2  GLY GLY\nEND\n", format="pdb")
        assert structure.system.text("component", structure.system.component_symbol).tolist() == ["GLY", "GLY"]
        assert (structure.coordinate_evidence == CoordinateEvidence.NONE).all()

    def test_residueless_asym_reads(self, read):  # an asym nothing gives residues: an instance without components
        structure, _ = read(CHROMOPHORE.split("loop_")[0])
        assert structure.system.instance_component_ptr.tolist() == [0, 0]

    def test_chain_from_observed_residue(self, read, dipeptide):  # residue 1 unobserved, no scheme names its chain
        head, tail = dipeptide().split("loop_\n_pdbx_poly_seq_scheme")
        text = head + tail[tail.index("loop_\n_atom_site") :]
        structure, _ = read("\n".join(line for line in text.splitlines() if " GLY A 1 1 ? " not in line))
        chain, chain_state = structure.instance_author_chain[0], structure.instance_author_chain_state[0]
        assert (structure.symbols()["chain"][chain], chain_state) == ("A", state(Resolution.KNOWN, Basis.DECLARED))

    @pytest.mark.parametrize(("stated", "unknown"), [("GLY GLY A", "GLY GLY ?"), ("GLY 1 1", "GLY ? 1")])
    def test_scheme_unknown_part_from_rows(self, read, dipeptide, stated, unknown):  # the rows state what `?` leaves
        structure, _ = read(dipeptide().replace(stated, unknown))
        assert structure.instance_author_chain_state.tolist() == [DECLARED]
        assert structure.component_author_number.tolist() == [1, 2]

    def test_author_number_as_source_reads(self, read, atom_line):  # "+1" (mmCIF) and hybrid-36 "A000" (PDB)
        signed, _ = read(ALANINE.replace(" 1 A\n", " +1 A\n"))
        hybrid, _ = read(atom_line(1, "ZN", "ZN", "A", "A000", element="ZN", record="HETATM") + "\nEND\n", format="pdb")
        numbers = [(s.component_author_number[0], s.component_author_number_state[0]) for s in (signed, hybrid)]
        assert numbers == [(1, DECLARED), (10000, DECLARED)]

    def test_blank_chain_assembly(self, read, atom_line):  # a REMARK 350 list naming no chain names the blank chain
        lines = ["REMARK 350 BIOMOLECULE: 1", "REMARK 350 APPLY THE FOLLOWING TO CHAINS:  "]
        lines += [f"REMARK 350   BIOMT{k}   1  {row}        0.00000" for k, row in enumerate(IDENTITY, 1)]
        structure, _ = read(
            "\n".join([*lines, atom_line(1, "CA", "GLY", " ", 1), "END"]) + "\n", format="pdb", assembly="1"
        )
        assert structure.instance_copy_kind.tolist() == [CopyKind.ASSEMBLY]

    def test_remark_465_number_kept(self, read, atom_line):
        lines = ["SEQRES   1 A    2  GLY GLY", "REMARK 465   M RES C SSSEQI", "REMARK 465     GLY A     7"]
        structure, _ = read("\n".join([*lines, atom_line(1, "CA", "GLY", "A", 8), "END"]) + "\n", format="pdb")
        texts = [structure.symbols()["author_number"][k] for k in structure.component_author_text]
        assert texts == ["7", "8"] and structure.component_author_number.tolist() == [7, 8]


def columns_of(structure) -> dict:
    r"""Every column, code columns as text, but the source document (a written file is a new source) and the definition
    scope (a file-scope definition equal to the archive's reads back at archive scope).
    """
    values = {}
    for record, specs in ((structure.system, SYSTEM_COLUMNS), (structure, STRUCTURE_COLUMNS)):
        for name, (*_, family) in specs.items():
            if name not in ("source_sha256", "component_definition_scope"):
                column = record.arrays()[name]
                symbols = np.asarray((*record.symbols()[family], ""), dtype=object) if family else None
                values[name] = (symbols[column] if family else column).tolist()
    return values


def with_system(structure, column: str, row: int, value) -> Structure:
    r"""``structure`` with one cell of its system changed."""
    arrays = structure.system.build()
    arrays.columns[column][row] = value
    return Structure.from_arrays(MolecularSystem.from_arrays(arrays), structure.build())


@pytest.fixture
def reread(library, tmp_path):
    def reread(structure, report):
        write_structure(structure, tmp_path / "x.cif", definitions=report.definitions, library=library)
        return read_structure(tmp_path / "x.cif", library=library, errors="record")

    return reread


class TestRoundtrip:
    r"""A native write → read keeps the graph, the knowledge states and their bases."""

    @pytest.fixture
    def library(self, ccd, tmp_path):  # ALA's CA parity inverted by its descriptor
        first = define_component(ccd["ALA"], scope=DefinitionScope.ARCHIVE)
        basis = np.array([StereoBasis.DESCRIPTOR_VERIFIED], np.uint8)
        parity = (3 - first.stereo_parity).astype(np.int8)
        arbitration = StereoArbitration(parity, first.stereo_neighbors, basis, ("CA",), (), True)
        verified = define_component(ccd["ALA"], scope=DefinitionScope.ARCHIVE, stereo=arbitration)
        write_artifact([verified], tmp_path / "ccd.safetensors", provenance("verified"))
        return load_library(tmp_path / "ccd.safetensors")

    @pytest.mark.parametrize("length_c", ["30.00", "3E2"])  # 3E2: a unit above the units digit
    def test_printed_resolution_restored(self, read, reread, length_c):  # 1sbs: 74.800 written 74.8 widened it
        structure, report = read(ALANINE.replace("1.0 2.0 3.0", "1.500 2.000 3.000") + CELL.replace("30.00", length_c))
        assert columns_of(reread(structure, report)[0]) == columns_of(structure)

    @pytest.mark.parametrize(
        ("crystal", "frame"),
        [
            pytest.param(CELL, (Resolution.KNOWN, Basis.DERIVED), id="derived"),
            pytest.param(CELL + FRACT, (Resolution.KNOWN, Basis.DECLARED), id="declared"),
            pytest.param(PLACEHOLDER + EM, (Resolution.INAPPLICABLE, Basis.DEFINED), id="inapplicable"),
        ],
    )
    def test_frame_restored(self, read, reread, crystal, frame):  # the frame, its state and unit
        structure, report = read(ALANINE + crystal)
        assert structure.frame_state.tolist() == [state(*frame)]
        assert columns_of(reread(structure, report)[0]) == columns_of(structure)

    def test_occupancy_su_restored(self, read, reread):  # 1.02 is kept by its su
        text = ALANINE.replace("_atom_site.Cartn_z\n", "_atom_site.Cartn_z\n_atom_site.occupancy\n")
        structure, report = read(text.replace("1.0 2.0 3.0", "1.0 2.0 3.0 1.02(1)"))
        row = structure.coordinate_mask  # CA, the one atom_site row
        assert (structure.occupancy[row].tolist(), structure.occupancy_uncertainty[row].tolist()) == ([1.02], [0.01])
        assert columns_of(reread(structure, report)[0]) == columns_of(structure)

    def test_verified_parity_restored(self, read, reread):  # 1dct: a differing file scope over an arbitrated entry
        text = ALANINE.replace("_chem_comp.id ALA", "_chem_comp.id ALA\n_chem_comp.one_letter_code X")
        structure, report = read(text)
        again, again_report = reread(structure, report)
        assert again_report.definitions.by_id["ALA"].stereo_basis.tolist() == [StereoBasis.DESCRIPTOR_VERIFIED]
        assert columns_of(again) == columns_of(structure)

    def test_same_library_records_nothing(self, read, reread):
        structure, report = read(ALANINE)
        assert not len(reread(structure, report)[1].records.where(code="written_library_differs"))

    def test_other_library_names_both(self, read, library, ccd_artifact, tmp_path):  # 1dct reread without arbitration
        structure, report = read(ALANINE)
        write_structure(structure, tmp_path / "x.cif", definitions=report.definitions, library=library)
        other = load_library(ccd_artifact)
        _, again = read_structure(tmp_path / "x.cif", library=other, errors="record")
        (found,) = again.records.where(code="written_library_differs")
        assert found.detail == {
            "written_version": "verified",
            "written_sha256": report.definitions.library.sha256,
            "content_version": "subset",
            "sha256": other.provenance.sha256,
        }


class TestPrivateCategories:
    r"""Each private category of a written file restores the facts it carries."""

    def test_fact_basis_restores_conflict(self, read, reread):
        structure, report = read(CHROMOPHORE + "_reflns.pdbx_ordinal 1\n_reflns.d_resolution_high 0\n")
        assert columns_of(reread(structure, report)[0]) == columns_of(structure)

    def test_coordinate_evidence_restores_prediction(self, read, reread):
        structure, report = read(CHROMOPHORE)
        placed = structure.coordinate_evidence == CoordinateEvidence.OBSERVED
        atoms = np.flatnonzero(placed)
        predicted = replace_coordinates(
            structure, atoms, structure.coordinates[atoms], scope=placed, evidence=CoordinateEvidence.PREDICTED
        )[0]
        assert columns_of(reread(predicted, report)[0]) == columns_of(predicted)

    @pytest.mark.parametrize("model, evidence", [(1, CoordinateEvidence.PREDICTED), (2, CoordinateEvidence.GENERATED)])
    def test_coordinate_evidence_by_model(self, read, dipeptide, model, evidence):
        text = dipeptide(models=2) + """loop_
_ofoldx_coordinate_evidence.atom_site_id
_ofoldx_coordinate_evidence.evidence
1 predicted
10 generated
"""
        structure, _ = read(text, model=model)
        (n,) = structure.system.atom_index([AtomSite("A", 0, "N")])
        assert structure.coordinate_evidence[n] == evidence

    def test_instance_restores_assembly_copies(self, read, reread):
        structure, report = read(CHROMOPHORE + ASSEMBLY, assembly="1")
        assert (structure.instance_copy_kind == CopyKind.ASSEMBLY).all()
        assert columns_of(reread(structure, report)[0]) == columns_of(structure)

    def test_instance_keeps_connections_open(self, read, reread, disulfide):  # 1gkt: the partner is not modelled
        structure, report = read("\n".join(line for line in disulfide.splitlines() if " B 1 1 " not in line) + "\n")
        assert not structure.system.instance_connections_complete.any()
        assert columns_of(reread(structure, report)[0]) == columns_of(structure)

    @pytest.fixture
    def ligand(self, read):
        def ligand(smiles):
            component = read_smiles(smiles, component_id="SMIL1").component
            return read(CHROMOPHORE.replace("CA2 CRO", "C1 SMIL1"), components={"SMIL1": component})

        return ligand

    @pytest.mark.parametrize(
        ("smiles", "hydrogens"),
        [
            ("C[C@H](O)F", True),
            ("C[C@H](O)F", False),
            ("Cl[C@](F)(Br)I", True),
            ("F/C=C/F", True),
            ("N[C@H](F)[C@H](Cl)Br |r|", True),
            ("N[C@H](F)[C@H](Cl)Br |o1:1,3|", False),
            ("N[C@H](F)[C@H](Cl)Br |&1:1,o1:3|", True),
        ],
    )
    def test_smiles_stereo_roundtrip(self, ligand, reread, smiles, hydrogens):
        original, report = ligand(smiles)
        columns = {k: v for k, v in columns_of(original).items() if k.startswith("stereo") or k == "atom_symbol"}
        assert columns["stereocentre_parity"] or columns["stereobond_value"]
        value = original.select(hydrogens=hydrogens)
        for _ in range(2):
            value, report = reread(value, report)
            restored = columns_of(value)
            assert {k: restored[k] for k in columns} == columns

    @pytest.mark.parametrize(
        ("smiles", "column"), [("C[C@H](O)F", "stereocentre_state"), ("F/C=C/F", "stereobond_state")]
    )
    def test_cleared_stereo_stays_unknown(self, ligand, reread, smiles, column):
        original, report = ligand(smiles)
        projected, _ = project_atoms(original, original.system.atomic_number != 9)
        restored, _ = reread(projected, report)
        assert restored.system.arrays()[column].tolist() == [state(Resolution.UNKNOWN, Basis.DERIVED)]

    @pytest.mark.parametrize("group", ["r", "o1:1,3"])
    def test_projected_stereogroup(self, ligand, library, tmp_path, group):
        original, report = ligand(f"N[C@H](F)[C@H](Cl)Br |{group}|")
        projected, _ = project_atoms(original, original.system.atomic_number != 9)
        path = tmp_path / "ligand.cif"
        write_structure(projected, path, definitions=report.definitions, library=library)
        for components in (None, report.definitions.by_id):
            restored, _ = read_structure(path, components=components, library=library)
            system = restored.system
            assert system.stereogroup_kind.tolist() == original.system.stereogroup_kind.tolist()
            assert system.stereogroup_member.tolist() == [1]
            assert not len(constraint_features(system, np.arange(len(system.atom_symbol))).chiral)

    @pytest.mark.parametrize(
        ("smiles", "opposite"),
        [
            ("C[C@H](O)F", "C[C@@H](O)F"),
            ("F/C=C/F", r"F/C=C\F"),
            ("N[C@H](F)[C@H](Cl)Br |r|", "N[C@H](F)[C@H](Cl)Br |o1:1,3|"),
        ],
    )
    def test_conflicting_stereo_refused(self, ligand, reread, library, tmp_path, smiles, opposite):
        structure, report = reread(*ligand(smiles))
        path = tmp_path / "ligand.cif"
        write_structure(structure, path, definitions=report.definitions, library=library)
        component = read_smiles(opposite, component_id="SMIL1").component
        with pytest.raises(ContradictionError) as raised:
            read_structure(path, components={"SMIL1": component}, library=library)
        assert raised.value.code == "private_row_invalid"

    def test_single_bond_stereo_refused(self, ligand, read, library, tmp_path):
        structure, report = ligand("F/C=C/F")
        path = tmp_path / "ligand.cif"
        write_structure(structure, path, definitions=report.definitions, library=library)
        with pytest.raises(ContradictionError) as raised:
            read(path.read_text().replace("DOUB", "SING"))
        assert raised.value.code == "private_row_invalid"

    @pytest.mark.parametrize("column", ["stereocentre_state", "stereobond_state"])
    def test_configuration_restores_derived_state(self, read, reread, column):
        structure, report = read(CHROMOPHORE)
        derived = with_system(structure, column, 0, DERIVED)
        assert columns_of(reread(derived, report)[0]) == columns_of(derived)

    @pytest.mark.parametrize(
        "rows",
        [
            "_ofoldx_instance.asym_id\n_ofoldx_instance.copy_kind\n_ofoldx_instance.connections\n"
            "A deposited complete\nA crystal complete",
            "_ofoldx_atom_parity.asym_id\n_ofoldx_atom_parity.component\n_ofoldx_atom_parity.atom_id\n"
            f"_ofoldx_atom_parity.parity\n_ofoldx_atom_parity.state\nA 0 CA1 1 {DERIVED}\nA 0 CA1 2 {DERIVED}",
            "_ofoldx_instance.asym_id\n_ofoldx_instance.copy_kind\nA deposited\n",
            "_ofoldx_instance.asym_id\n_ofoldx_instance.copy_kind\n_ofoldx_instance.connections\nA deposited bogus",
            "_ofoldx_atom_parity.asym_id\n_ofoldx_atom_parity.component\n_ofoldx_atom_parity.atom_id\n"
            f"_ofoldx_atom_parity.parity\n_ofoldx_atom_parity.state\nA 0 CA1 9 {DERIVED}",
            "_ofoldx_stereogroup.asym_id\n_ofoldx_stereogroup.component\n_ofoldx_stereogroup.atom_id\n"
            "_ofoldx_stereogroup.group_id\n_ofoldx_stereogroup.kind\nA 0 CA1 1 AND\nA 0 CA1 2 OR",
            "_ofoldx_library.content_version\n_ofoldx_library.sha256\nsubset ?",
        ],
        ids=[
            "instance-repeated",
            "atom_parity-repeated",
            "instance-without-connections",
            "instance-unlisted-connections",
            "atom_parity-bad-parity",
            "stereogroup-repeated",
            "library-without-sha256",
        ],
    )
    def test_malformed_private_row_refused(self, read, rows):  # two statements of one fact, or an absent one
        with pytest.raises(ContradictionError) as raised:
            read(f"{CHROMOPHORE}loop_\n{rows}\n")
        assert raised.value.code == "private_row_invalid"
