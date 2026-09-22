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

from ofoldx.chemistry.declarations import AssumptionRule, AssumptionSet
from ofoldx.chemistry.realize import valence_excess
from ofoldx.data.molecular import ELEMENTS, AtomSite, BondKind, BondOrigin, EndpointState
from ofoldx.errors import ContradictionError, InsufficientInformationError
from ofoldx.io import load_structure, parse_source, read_structure, save_structure, write_structure
from ofoldx.io.connections import glycosylation_order
from ofoldx.provenance import Basis, Resolution, known, state

N = ELEMENTS.index("N")
C = ELEMENTS.index("C")
NONPOLYMER = """_entity.id 1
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
"""
# an IAS (CCD parent ?) whose _pdbx_struct_mod_residue row leaves its parent unstated
UNSTATED_PARENT = f"""data_IAS
{NONPOLYMER}HETATM 1 C CA IAS A 1 . 1.0 2.0 3.0 1 A
_pdbx_struct_mod_residue.id 1
_pdbx_struct_mod_residue.auth_asym_id A
_pdbx_struct_mod_residue.auth_seq_id 1
_pdbx_struct_mod_residue.auth_comp_id IAS
_pdbx_struct_mod_residue.parent_comp_id ?
"""
# a label MSE at author address {residue} (number chain component), a → MET row at {row} (chain number component)
ADDRESSED_MSE = f"""data_MSE
{NONPOLYMER}_atom_site.auth_comp_id
HETATM 1 C CA MSE A 1 . 1.0 2.0 3.0 {{residue}}
loop_
_pdbx_struct_mod_residue.id
_pdbx_struct_mod_residue.auth_asym_id
_pdbx_struct_mod_residue.auth_seq_id
_pdbx_struct_mod_residue.auth_comp_id
_pdbx_struct_mod_residue.parent_comp_id
1 {{row}} MET
"""
# two MSE copies of one entity (asyms B, C) at one author address A 1, one MSE → MET row naming it
TWO_COPIES = (
    ADDRESSED_MSE.format(residue="1 A MSE\nHETATM 2 C CA MSE C 1 . 4.0 2.0 3.0 1 A MSE", row="A 1 MSE")
    .replace("_struct_asym.id A\n_struct_asym.entity_id 1", "loop_\n_struct_asym.id\n_struct_asym.entity_id\nB 1\nC 1")
    .replace("MSE A 1 .", "MSE B 1 .")
)
# position A 1 is MSE or ALA (microheterogeneity); the MSE → MET annotation names the MSE
MICROHETEROGENEOUS = """data_MH
_entity.id 1
_entity.type polymer
_entity_poly.entity_id 1
_entity_poly.type polypeptide(L)
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
_entity_poly_seq.hetero
1 1 MSE y
1 1 ALA y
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
_atom_site.occupancy
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.auth_comp_id
HETATM 1 C CA MSE A 1 1 1.0 2.0 3.0 {mse} 1 A MSE
ATOM 2 C CA ALA A 1 1 1.0 2.0 3.0 {ala} 1 A ALA
_pdbx_struct_mod_residue.id 1
_pdbx_struct_mod_residue.auth_asym_id A
_pdbx_struct_mod_residue.auth_seq_id 1
_pdbx_struct_mod_residue.auth_comp_id MSE
_pdbx_struct_mod_residue.parent_comp_id MET
"""


class TestGlycosylationOrder:
    @pytest.fixture
    def link(self, archive):
        asn, nag = archive("ASN"), archive("NAG")
        atoms = np.array([[asn.atom_names.index("ND2"), nag.atom_names.index("C1")]], dtype=np.int32)
        return asn, nag, atoms

    def test_role_defines_order(self, link):
        asn, nag, atoms = link
        defined, findings = glycosylation_order(["N-Glycosylation"], [(asn, nag)], atoms, np.array([[N, C]]))
        assert defined.tolist() == [True] and findings == (None,)

    def test_incompatible_element(self, link):
        asn, nag, atoms = link
        defined, findings = glycosylation_order(["O-Glycosylation"], [(asn, nag)], atoms, np.array([[N, C]]))
        assert defined.tolist() == [False] and findings == ("role_atoms_incompatible",)

    def test_untestable_saccharide(self, link):
        asn, _, atoms = link
        defined, findings = glycosylation_order(["N-Glycosylation"], [(asn, None)], atoms, np.array([[N, C]]))
        assert defined.tolist() == [False] and findings == ("role_environment_unknown",)

    def test_no_role(self, link):
        asn, nag, atoms = link
        defined, findings = glycosylation_order([None], [(asn, nag)], atoms, np.array([[N, C]]))
        assert defined.tolist() == [False] and findings == (None,)


# a metalc between the two atoms of ``unknown_element``'s LIG
METALC = """loop_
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
metalc1 metalc A LIG . C1 A LIG . X1 1_555 1_555
"""


def unknown_element(observed: str) -> str:
    r"""A file-scope LIG whose X1 states no element (``type_symbol ?``), its ``atom_site`` row typed ``observed``."""
    return f"""data_LIG
_chem_comp.id LIG
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
LIG C1 C
LIG X1 ?
{NONPOLYMER}HETATM 1 C C1 LIG A 1 . 1.0 2.0 3.0 1 A
HETATM 2 {observed} X1 LIG A 1 . 2.4 2.0 3.0 1 A
"""


class TestUnknownReferenceElement:
    def test_observed_element_fills_unknown(self, library):
        source = parse_source(unknown_element("N"), format="mmcif")
        structure, report = read_structure(source, library=library, errors="record")
        system = structure.system
        x1 = system.text("atom", system.atom_symbol).tolist().index("X1")
        assert "element_differs_from_reference" not in report.summary()
        assert system.atomic_number[x1] == N
        assert system.atomic_number_state[x1] == state(Resolution.KNOWN, Basis.DECLARED)

    # a `?`, `.` or absent type is missing information, the row kept with its kind undetermined in the
    # type field's own state, never a Conflict, never filled by link_metal_coordination (a PDB LINK's rule)
    @pytest.mark.parametrize(
        ("conn_type", "kind", "kind_state"),
        [
            ("metalc", BondKind.COORDINATION, state(Resolution.KNOWN, Basis.DEFINED)),
            ("?", 0, state(Resolution.UNKNOWN, Basis.DECLARED)),
            (".", 0, state(Resolution.INAPPLICABLE, Basis.DECLARED)),
            ("", 0, state(Resolution.UNKNOWN, Basis.NONE)),
        ],
        ids=["metalc", "unknown", "inapplicable", "absent"],
    )
    def test_observed_metal_kind(self, library, conn_type, kind, kind_state):
        rows = METALC.replace("metalc1 metalc", f"metalc1 {conn_type}")
        rows = rows if conn_type else rows.replace("_struct_conn.conn_type_id\n", "")
        source = parse_source(unknown_element("ZN") + rows, format="mmcif")
        metal = AssumptionSet(frozenset({AssumptionRule.LINK_METAL_COORDINATION}))
        structure, report = read_structure(source, library=library, errors="record", assumptions=metal)
        assert not {"kind_element_mismatch", "conn_type_enumeration"} & set(report.summary())
        assert structure.system.bond_kind.tolist() == [kind]
        assert structure.system.bond_kind_state.tolist() == [kind_state]


# an ALA whose observed H3 (no CCD counterpart) lies 0.99 Å from N and 1.99 Å from CA
ALANINE = {
    "N": "1.000 2.000 3.000",
    "CA": "2.450 2.000 3.000",
    "C": "3.000 3.400 3.000",
    "O": "2.300 4.400 3.000",
    "CB": "3.000 1.200 4.200",
    "H3": "0.700 2.900 3.300",
}


def alanine(*unknown: str) -> str:
    r"""``ALANINE`` as an mmCIF entry, the ``unknown`` atoms' coordinates ``?``."""
    rows = [
        f"HETATM {k} {name[0]} {name} ALA A 1 . {'? ? ?' if name in unknown else xyz} 1 A"
        for k, (name, xyz) in enumerate(ALANINE.items(), 1)
    ]
    return f"data_ALA\n{NONPOLYMER}" + "\n".join(rows) + "\n"


class TestModifiedResidues:
    def test_unstated_parent_annotates_none(self, library):
        structure, _ = read_structure(parse_source(UNSTATED_PARENT, format="mmcif"), library=library)
        assert not len(structure.system.component_parent)

    @pytest.mark.parametrize(
        ("residue", "row", "parent"),
        [
            ("0 A MSE", "A 0 MSE", ["MET"]),
            ("0 A MSE", "A ? MSE", []),
            ("? A MSE", "A 0 MSE", []),
            ("0 ? MSE", "? 0 MSE", []),
            ("0 . MSE", ". 0 MSE", ["MET"]),
            ("1A A MSE", "A 1A MSE", ["MET"]),
            ("1A A MSE", "A 2B MSE", []),
            ("01 A MSE", "A 1 MSE", []),
            ("1 A SEM", "A 1 SEM", ["MET"]),
            ("1 A SEM", "A 1 MSE", []),
            ("1 A ?", "A 1 MSE", []),
        ],
        ids=[
            "stated",
            "row-number",
            "residue-number",
            "chain",
            "chain-none",
            "token",
            "other-token",
            "padded-token",
            "author-component",
            "label-component",
            "residue-component",
        ],
    )
    def test_address_matches_as_stated(self, library, residue, row, parent):
        source = parse_source(ADDRESSED_MSE.format(residue=residue, row=row), format="mmcif")
        structure, report = read_structure(source, library=library)
        system = structure.system
        assert system.text("parent", system.component_parent).tolist() == parent
        assert system.text("parent", system.component_definition_parent).tolist() == ["MET"]
        assert report.summary().get("modified_residue_unbound", 0) == (not parent)  # declared but unrealised

    @pytest.fixture
    def labelled(self):
        r"""The A 0 MSE → MET row also stating ``label_asym_id`` (the MSE's is A)."""
        text = ADDRESSED_MSE.format(residue="0 A MSE", row="A 0 MSE")
        row = "\n1 A 0 MSE MET"
        return lambda label: parse_source(
            text.replace(row, f"\n_pdbx_struct_mod_residue.label_asym_id{row} {label}"), format="mmcif"
        )

    def test_stated_label_binds(self, library, labelled):
        system = read_structure(labelled("A"), library=library)[0].system
        assert system.text("parent", system.component_parent).tolist() == ["MET"]

    def test_other_label_conflicts(self, library, labelled):  # the label part is one more statement
        with pytest.raises(ContradictionError, match="label_auth_conflict"):
            read_structure(labelled("B"), library=library)

    @pytest.mark.parametrize(
        ("number", "error", "code"),
        [
            ("99", ContradictionError, "label_auth_conflict"),
            ("?", InsufficientInformationError, "modified_residue_ambiguous"),
        ],
        ids=["conflicting", "unspecified"],
    )
    def test_repeated_branch_address(self, library, branched_pair, number, error, code):
        text = branched_pair + f"""_pdbx_struct_mod_residue.label_asym_id B
_pdbx_struct_mod_residue.label_seq_id .
_pdbx_struct_mod_residue.auth_asym_id B
_pdbx_struct_mod_residue.auth_seq_id {number}
_pdbx_struct_mod_residue.auth_comp_id NAG
_pdbx_struct_mod_residue.parent_comp_id NAG
"""
        with pytest.raises(error, match=code):
            read_structure(parse_source(text, format="mmcif"), library=library)

    @pytest.mark.parametrize("chain", ["A", " "], ids=["named", "blank"])
    def test_pdb_blank_chain_matches(self, library, atom_line, chain):
        lines = [f"MODRES 1ABC MSE {chain}    1  MET", atom_line(1, "CA", "MSE", chain, 1, record="HETATM"), "END"]
        system = read_structure(parse_source("\n".join(lines), format="pdb"), library=library)[0].system
        assert system.text("parent", system.component_parent).tolist() == ["MET"]

    def test_shared_address_is_ambiguous(self, library):
        with pytest.raises(InsufficientInformationError) as raised:
            read_structure(parse_source(TWO_COPIES, format="mmcif"), library=library)
        assert raised.value.code == "modified_residue_ambiguous" and len(raised.value.candidates) == 2

    def test_label_address_binds(self, library):  # the copies of one author chain differ only there
        items = "_pdbx_struct_mod_residue.label_asym_id\n_pdbx_struct_mod_residue.label_seq_id\n"
        text = TWO_COPIES.replace("\n1 A 1 MSE MET", f"\n{items}1 A 1 MSE MET C .")
        system = read_structure(parse_source(text, format="mmcif"), library=library)[0].system
        assert np.diff(system.component_parent_ptr).tolist() == [0, 1]

    @pytest.mark.parametrize(("mse", "ala", "parent"), [(0.7, 0.3, ["MET"]), (0.3, 0.7, [])], ids=["MSE", "ALA"])
    def test_annotation_names_its_component(self, library, mse, ala, parent):
        source = parse_source(MICROHETEROGENEOUS.format(mse=mse, ala=ala), format="mmcif")
        system = read_structure(source, library=library)[0].system
        assert system.text("parent", system.component_parent).tolist() == parent


class TestModelContacts:
    def test_metal_image(self, library, mmcif_text):
        text = mmcif_text.replace(" D CA ", " C CA ").replace(
            "_struct_conn.ptnr1_symmetry", "_struct_conn.ptnr1_symmetry\n_struct_conn.ptnr2_symmetry"
        )
        text = text.replace("ZN 1_555", "ZN 1_555 1_455").replace("5.0 5.0 5.0", "13.0 2.0 3.0")
        source = parse_source(text, format="mmcif")
        first, _ = read_structure(source, model=1, library=library)
        second, report = read_structure(source, model=2, library=library)
        assert BondKind.COORDINATION in first.system.external_kind
        assert not len(second.system.external_atom)
        assert not second.system.instance_connections_complete.any()
        assert report.summary()["model_contact_unresolved"] == 1
        with pytest.raises(ContradictionError, match="read_conflicts"):
            read_structure(parse_source(text.replace("13.0 2.0 3.0", "5.0 2.0 3.0"), format="mmcif"), library=library)

    @pytest.mark.parametrize(
        ("label_x", "author_xyz", "label_occupancy", "author_occupancy", "author_atom", "partner"),
        [
            pytest.param(24, "3 2 3", 1, 1, "ZN", "C", id="renumbered"),
            pytest.param(3, "24 2 3", 1, 1, "ZN", "B", id="label"),
            pytest.param(3, "4 2 3", 1, 1, "ZN", None, id="ambiguous"),
            pytest.param(24, "-1 2 3", 1, 0.35, "ZN", None, id="vacant"),
            pytest.param(24, "3 2 3", 1, 0, "ZN", None, id="zero-candidate"),
            pytest.param(3, "30 2 3", 0, 1, "ZN", "B", id="replacement-too-far"),
            pytest.param(24, "? ? ?", 1, 1, "ZN", None, id="missing-coordinate"),
            pytest.param(24, "3 2 3", 1, 1, "X1", None, id="name-conflict"),
        ],
    )
    def test_renumbered_zinc(
        self, library, mmcif_text, label_x, author_xyz, label_occupancy, author_occupancy, author_atom, partner
    ):
        text = mmcif_text.replace(" D CA ", " C CA ").replace("B 2\nloop_", "B 2\nC 2\nloop_", 1)
        scheme = """loop_
_pdbx_nonpoly_scheme.asym_id
_pdbx_nonpoly_scheme.entity_id
_pdbx_nonpoly_scheme.mon_id
_pdbx_nonpoly_scheme.ndb_seq_num
_pdbx_nonpoly_scheme.pdb_seq_num
_pdbx_nonpoly_scheme.pdb_strand_id
B 2 ZN 1 101 P
C 2 ZN 1 102 P
"""
        text = text.replace("loop_\n_atom_site.group_PDB", scheme + "loop_\n_atom_site.group_PDB")
        # The major side-chain alternative excludes the partially occupied ion at x = -1.
        text = text.replace(
            "5.1 5.1 5.1 . 20.0 101 ZN P ZN 2",
            f"{label_x} 2 3 {label_occupancy} 20 102 ZN P ZN 2\n"
            f"HETATM 7 ZN ZN . ZN C 2 . ? {author_xyz} {author_occupancy} 20 101 ZN P {author_atom} 2\n"
            "ATOM 8 C CB A ALA A 1 1 ? -1.2 2 3 0.65 15 10 ALA P CB 2\n"
            "ATOM 9 C CB B ALA A 1 1 ? 6.5 2 3 0.35 15 10 ALA P CB 2",
        )
        text = text.replace(
            "metalc1 metalc A ALA 1 N B ZN . ZN 1_555",
            "_struct_conn.ptnr2_symmetry\n_struct_conn.ptnr2_auth_asym_id\n_struct_conn.ptnr2_auth_seq_id\n"
            "_struct_conn.ptnr2_auth_atom_id\nmetalc1 metalc A ALA 1 N B ZN . ZN 1_555 1_555 P 101 ZN",
        )
        structure, report = read_structure(
            parse_source(text, format="mmcif"), model=2, altloc="coherent", library=library
        )
        system = structure.system
        edges = system.edge_index[:, system.bond_kind == BondKind.COORDINATION]
        if partner is None:
            assert not edges.size and report.summary()["model_contact_unresolved"] == 1
        else:
            expected = system.atom_index([AtomSite("A", 0, "N"), AtomSite(partner, 0, "ZN")])
            assert edges.T.tolist() == [expected.tolist()]


class TestSharedSiteAtoms:
    def test_shared_pdb_link(self, library, atom_line):
        lines = [
            f"LINK{'':8}C    MSE A   1{'':16}N    GLY B   1",
            atom_line(1, "CA", "MSE", "A", 1).replace(" MSE", "AMSE"),
            atom_line(2, "CA", "ALA", "A", 1).replace(" ALA", "BALA"),
            atom_line(3, "C", "MSE", "A", 1),
            atom_line(4, "N", "GLY", "B", 1, (2.34, 2, 3), element="N"),
            "END",
        ]
        structure, _ = read_structure(parse_source("\n".join(lines), format="pdb"), library=library, altloc="B")
        system = structure.system
        atoms = system.atom_index([AtomSite("A", 0, "C"), AtomSite("B", 0, "N")])
        assert system.edge_index[:, system.bond_origin == BondOrigin.CONNECTION].T.tolist() == [atoms.tolist()]

    @pytest.mark.parametrize(
        ("declared", "occupancy"),
        [(True, 1), (False, 1), (True, 0.4)],
        ids=["declared", "proximity-only", "not-shared"],
    )
    def test_shared_branch_link(self, library, branched_pair, branch_link, declared, occupancy):
        # Only the first alternative carries the common O4 and the branch declaration.
        text = branched_pair.replace("B 1 NAG 1 B NAG 1", "B 1 FRU 1 B FRU 1\nB 1 NAG 1 B NAG 1")
        text = text.replace("1 O O4 . NAG B 1 . 1 B NAG 1", f"1 O O4 . FRU B 1 . 1 B FRU {occupancy}")
        text += """3 C C4 A FRU B 1 . 1 B FRU 0.4 -1.5 0 0
4 C C4 B NAG B 1 . 1 B NAG 0.6 -1.4 0 0
"""
        if declared:
            text += branch_link("FRU")
        structure, _ = read_structure(parse_source(text, format="mmcif"), library=library, altloc="B")
        system = structure.system
        o4, c1, ho4, o1 = system.atom_index(
            [AtomSite("B", 0, "O4"), AtomSite("B", 1, "C1"), AtomSite("B", 0, "HO4"), AtomSite("B", 1, "O1")]
        )
        assert min(o4, c1) >= 0
        assert structure.coordinate_mask[[o4, c1]].tolist() == [occupancy == 1, True]
        a, b = system.edge_index
        bond = ((a == o4) & (b == c1)) | ((a == c1) & (b == o4))
        if declared and occupancy == 1:
            assert system.bond_origin[bond].tolist() == [BondOrigin.BRANCH_LINK]
            assert system.bond_order[bond].tolist() == [1]
            assert ho4 == o1 == -1
        else:
            assert not bond.any() and min(ho4, o1) >= 0

    @pytest.fixture
    def alternatives(self):
        text = MICROHETEROGENEOUS.format(mse=0.4, ala=0.6).partition("_pdbx_struct_mod_residue.id")[0]
        text = text.replace("_atom_site.label_atom_id", "_atom_site.label_alt_id\n_atom_site.label_atom_id")
        return text.replace("1 C CA MSE", "1 C A CA MSE").replace("2 C CA ALA", "2 C B CA ALA")

    @pytest.mark.parametrize("owner", ["MSE", "ALA"], ids=["first", "second"])
    def test_shared_author_name(self, library, alternatives, owner):
        # Two unselected components share an author ID. Either can carry the common carbon.
        text = alternatives.replace("1 1 ALA y", "1 1 ALA y\n1 1 SER y\n1 2 GLY n")
        text = text.partition("HETATM 1")[0] + f"""_atom_site.auth_atom_id
ATOM 1 C A CA MSE A 1 1 1 2 3 0.2 1 A MSE CA
ATOM 2 C B CA ALA A 1 1 2 2 3 0.2 1 A MSE CA
ATOM 3 C C CA SER A 1 1 3 2 3 0.6 1 A SER CA
ATOM 4 C . C {owner} A 1 1 0 0 0 1 1 A MSE CO
ATOM 5 N . N GLY A 1 2 1.34 0 0 1 2 A GLY N
_struct_conn.id link
_struct_conn.conn_type_id covale
_struct_conn.ptnr1_auth_asym_id A
_struct_conn.ptnr1_auth_seq_id 1
_struct_conn.ptnr1_auth_comp_id MSE
_struct_conn.ptnr1_auth_atom_id CO
_struct_conn.ptnr2_auth_asym_id A
_struct_conn.ptnr2_auth_seq_id 2
_struct_conn.ptnr2_auth_comp_id GLY
_struct_conn.ptnr2_auth_atom_id N
_struct_conn.ptnr1_symmetry 1_555
_struct_conn.ptnr2_symmetry 1_555
"""
        structure, report = read_structure(parse_source(text, format="mmcif"), library=library)
        system = structure.system
        carbon, nitrogen = system.atom_index([AtomSite("A", 0, "C"), AtomSite("A", 1, "N")])
        a, b = system.edge_index
        assert ((a == carbon) & (b == nitrogen)).sum() == 1
        (finding,) = report.records.where(code="shared_site_atom")
        assert finding.sources[0].row == 3

    @pytest.mark.parametrize("distance", [0.2, 8.66], ids=["overlap", "severed"])
    def test_shared_peptide_carbon(self, library, alternatives, distance):
        text = alternatives.replace("1 1 ALA y", "1 1 ALA y\n1 2 GLY n").replace(
            "loop_\n_entity_poly_seq", "_entity_poly.nstd_linkage no\nloop_\n_entity_poly_seq"
        )
        text += f"""ATOM 3 C . C MSE A 1 1 0 0 0 1 1 A MSE
ATOM 4 N C N GLY A 1 2 {distance} 0 0 0.7 2 A GLY
ATOM 5 N D N GLY A 1 2 1.34 0 0 0.3 2 A GLY
"""
        structure, _ = read_structure(parse_source(text, format="mmcif"), altloc="coherent", library=library)
        carbon, nitrogen = structure.system.atom_index([AtomSite("A", 0, "C"), AtomSite("A", 1, "N")])
        assert np.linalg.norm(structure.coordinates[carbon] - structure.coordinates[nitrogen]) == pytest.approx(1.34)


class TestPolymerJunctions:
    @pytest.mark.parametrize("missing", ["residues", "atoms", "termini"])
    def test_terminal_evidence(self, library, dipeptide, missing, tmp_path):
        text = dipeptide()
        if missing == "residues":
            text = text.partition("ATOM 5 ")[0]
        elif missing == "atoms":
            text = "".join(row for row in text.splitlines(keepends=True) if not row.startswith("ATOM 5 "))
        text += "ATOM 10 O OXT . GLY A 1 1 ? 3 1 0 1 10 ? 1 GLY A OXT 1\n"
        if missing == "termini":
            text += "ATOM 11 H H2 . GLY A 1 2 ? 4 1 0 1 10 ? 2 GLY A H2 1\n"
        else:
            tag = f"_pdbx_unobs_or_zero_occ_{missing}"
            text += f"{tag}.PDB_model_num 1\n{tag}.occupancy_flag 1\n{tag}.label_asym_id A\n"
            text += f"{tag}.label_seq_id 2\n{tag}.label_comp_id GLY\n"
            if missing == "atoms":
                text += f"{tag}.label_atom_id N\n"
        structure, report = read_structure(parse_source(text, format="mmcif"), library=library)
        system = structure.system
        assert not system.instance_connections_complete.any()
        assert BondOrigin.JUNCTION not in system.bond_origin
        assert structure.coordinate_mask[system.atom_index([AtomSite("A", 0, "OXT")])].all()
        assert "junction_unresolved_terminus" in report.summary()
        write_structure(structure, tmp_path / "gap.cif", library=library)
        restored, _ = read_structure(tmp_path / "gap.cif", library=library)
        np.testing.assert_array_equal(restored.system.edge_index, system.edge_index)
        link = METALC.replace("metalc1 metalc A LIG . C1 A LIG . X1", "link covale A GLY 1 C A GLY 2 N")
        with pytest.raises(ContradictionError, match="read_conflicts"):
            read_structure(parse_source(text + link, format="mmcif"), library=library)

    @pytest.mark.parametrize(
        "model, distance", [(1, "5.00"), (2, "5.00"), (1, "4.99")], ids=["match", "other-model", "stale"]
    )
    def test_linkage_outlier(self, library, dipeptide, model, distance, tmp_path):
        text = dipeptide().replace("3.800 0.000 0.000", "7.000 1.420 0.000")
        text += f"""ATOM 10 O OXT . GLY A 1 1 ? 3 1 0 1 10 ? 1 GLY A OXT 1
_pdbx_validate_polymer_linkage.PDB_model_num {model}
_pdbx_validate_polymer_linkage.auth_asym_id_1 A
_pdbx_validate_polymer_linkage.auth_seq_id_1 1
_pdbx_validate_polymer_linkage.auth_comp_id_1 GLY
_pdbx_validate_polymer_linkage.auth_atom_id_1 C
_pdbx_validate_polymer_linkage.auth_asym_id_2 A
_pdbx_validate_polymer_linkage.auth_seq_id_2 2
_pdbx_validate_polymer_linkage.auth_comp_id_2 GLY
_pdbx_validate_polymer_linkage.auth_atom_id_2 N
_pdbx_validate_polymer_linkage.dist {distance}
"""
        source = parse_source(text, format="mmcif")
        if model != 1 or distance != "5.00":
            with pytest.raises(ContradictionError, match="read_conflicts"):
                read_structure(source, library=library)
            return
        structure, report = read_structure(source, library=library)
        assert BondOrigin.JUNCTION not in structure.system.bond_origin
        assert not structure.system.instance_connections_complete.any()
        assert structure.coordinate_mask[structure.system.atom_index([AtomSite("A", 0, "OXT")])].all()
        records = report.records.where(code="junction_unresolved_terminus")
        assert any(ref.category == "pdbx_validate_polymer_linkage" for rec in records for ref in rec.sources)
        write_structure(structure, tmp_path / "gap.cif", library=library)
        restored, _ = read_structure(tmp_path / "gap.cif", library=library)
        assert BondOrigin.JUNCTION not in restored.system.bond_origin

    @pytest.mark.parametrize("distance", [3.8, 9.0], ids=["within-reach", "beyond-reach"])
    def test_missing_port_reach(self, library, dipeptide, distance):
        text = dipeptide().partition("ATOM 2 ")[0]
        text += f"""ATOM 5 N N . GLY A 1 2 ? {distance} 0 0 1 10 ? 2 GLY A N 1
ATOM 6 H H . GLY A 1 2 ? {distance} 1 0 1 10 ? 2 GLY A H 1
ATOM 7 H H2 . GLY A 1 2 ? {distance} 0 1 1 10 ? 2 GLY A H2 1
"""
        source = parse_source(text, format="mmcif")
        if distance == 3.8:
            with pytest.raises(ContradictionError, match="read_conflicts"):
                read_structure(source, library=library)
            return
        structure, report = read_structure(source, library=library)
        assert structure.coordinate_mask.sum() == 4
        assert BondOrigin.JUNCTION not in structure.system.bond_origin
        assert "junction_unresolved_terminus" in report.summary()

    def test_equivalent_terminal_hydrogen(self, dipeptide, library):
        text = "".join(row for row in dipeptide().splitlines(keepends=True) if " GLY A 1 1 " not in row)
        text += """ATOM 10 D D2 . GLY A 1 2 ? 4 1 0 1 10 ? 2 GLY A D2 1
_pdbx_unobs_or_zero_occ_residues.PDB_model_num 1
_pdbx_unobs_or_zero_occ_residues.occupancy_flag 1
_pdbx_unobs_or_zero_occ_residues.label_asym_id A
_pdbx_unobs_or_zero_occ_residues.label_seq_id 1
_pdbx_unobs_or_zero_occ_residues.label_comp_id GLY
"""
        structure, _ = read_structure(parse_source(text, format="mmcif"), library=library)
        assert BondOrigin.JUNCTION in structure.system.bond_origin

    @pytest.mark.parametrize(("leaving", "order", "expected"), [("Y", "?", 1), ("N", "?", 0), ("Y", "doub", 2)])
    def test_explicit_peptide_link(self, library, dipeptide, leaving, order, expected):
        text = dipeptide().replace("1 2 GLY", "1 2 IMN").replace("2 2 GLY GLY", "2 2 IMN IMN")
        text = text.replace("GLY A 1 2", "IMN A 1 2")
        text += f"""
_chem_comp.id IMN
_chem_comp.type 'L-PEPTIDE LINKING'
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
IMN N N 0 N
IMN CA C 0 N
IMN H H 0 {leaving}
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
IMN N CA doub
IMN N H sing
"""
        link = METALC.replace("metalc1 metalc A LIG . C1 A LIG . X1", "c1 covale A IMN 2 N A GLY 1 C").replace(
            "_struct_conn.ptnr2_symmetry\n", "_struct_conn.ptnr2_symmetry\n_struct_conn.pdbx_value_order\n"
        )
        source = parse_source(text + link.replace("1_555 1_555", f"1_555 1_555 {order}"), format="mmcif")
        system = read_structure(source, library=library)[0].system
        (edge,) = np.flatnonzero(system.bond_origin == BondOrigin.CONNECTION)
        assert system.bond_order[edge] == expected
        if expected:
            evidence = Basis.DEFINED if order == "?" else Basis.DECLARED
            assert system.bond_order_state[edge] == state(Resolution.KNOWN, evidence)
        else:
            assert not known(system.bond_order_state[edge])

    @pytest.mark.parametrize(
        ("residue", "left", "right", "distance", "leaving", "retained"),
        [("GLY", "C", "N", 1.33, "OXT", 1), ("DA", "O3'", "P", 1.61, "OP3", 0), ("U", "O3'", "P", 1.61, "OP3", 0)],
        ids=["peptide", "dna", "rna"],
    )
    def test_observed_junction(self, library, atom_line, residue, left, right, distance, leaving, retained):
        first = atom_line(1, left, residue, "A", 1, element=left[0])
        second = atom_line(2, right, residue, "A", 2, (1 + distance, 2, 3), element=right[0])
        source = parse_source("\n".join([first, second, "TER", "END"]), format="pdb")
        structure, report = read_structure(source, library=library)
        system = structure.system
        names = system.text("atom", system.atom_symbol)
        owner = np.repeat([0, 1], np.diff(system.component_atom_ptr))
        a, b = system.edge_index
        assert names[system.edge_index[:, owner[a] != owner[b]].T].tolist() == [[left, right]]
        assert owner[names == leaving].tolist() == [retained]
        assert system.component_topology_complete.all()
        assert len(report.records.where(code="seqres_absent")) == 1
        (inferred,) = report.records.where(code="junction_inferred_from_coordinates")
        assert [ref.category for ref in inferred.sources] == ["ATOM", "ATOM"]

    @pytest.mark.parametrize(
        ("position", "occupancy", "header"),
        [(8.0, 1.0, []), (2.33, 0.0, []), (2.33, 1.0, ["REMARK 465   M RES C SSSEQI", "REMARK 465     GLY A     2"])],
        ids=["distant", "unobserved", "missing"],
    )
    def test_unresolved_junction(self, library, atom_line, position, occupancy, header):
        first = atom_line(1, "C", "GLY", "A", 1)
        second = atom_line(2, "N", "GLY", "A", 3, (position, 2, 3), element="N")
        second = second[:54] + f"{occupancy:6.2f}" + second[60:]
        source = parse_source("\n".join([*header, first, second, "END"]), format="pdb")
        assumptions = AssumptionSet(frozenset({AssumptionRule.PDB_JUNCTION_FROM_GEOMETRY}))
        structure, report = read_structure(source, library=library, assumptions=assumptions)
        system = structure.system
        assert not (system.bond_origin == BondOrigin.JUNCTION).any()
        assert not system.component_topology_complete.any()
        assert report.records.where(code="junction_unresolved_missing_seqres")

    @pytest.mark.parametrize(("partner", "number"), [("GLY", 1), ("NME", 3)], ids=["cyclic", "capped"])
    def test_terminal_link(self, library, atom_line, partner, number):
        link = f"LINK{'':8}C    GLY A   2{'':16}N    {partner} A{number:4}"
        rows = [atom_line(1, "C", "GLY", "A", 1), atom_line(2, "N", "GLY", "A", 2, (2.33, 2, 3), element="N")]
        rows += [atom_line(3, "C", "GLY", "A", 2, (5, 2, 3)), "TER"]
        if partner == "GLY":
            rows.insert(0, atom_line(4, "N", partner, "A", number, (6.33, 2, 3), element="N"))
        else:
            rows.append(atom_line(4, "N", partner, "A", number, (6.33, 2, 3), element="N", record="HETATM"))
        source = parse_source("\n".join([link, *rows, "END"]), format="pdb")
        structure, _ = read_structure(source, library=library)
        system = structure.system
        assert "OXT" not in system.text("atom", system.atom_symbol)
        assert system.component_topology_complete.all()

    @pytest.mark.parametrize(
        ("positions", "gaps"),
        [
            ([(5, " "), (5, "A"), (5, "B"), (6, " ")], 0),
            ([(111, " "), (111, "A"), (111, "B"), (112, "B"), (112, "A"), (112, " ")], 3),
            ([(109, " "), (114, " ")], 1),
        ],
        ids=["ascending", "reverse-insertions", "numbering-gap"],
    )
    def test_pdb_numbering(self, library, atom_line, positions, gaps):
        lines = []
        for i, (number, insertion) in enumerate(positions):
            for name, dx in (("N", 0.0), ("C", 2.67)):
                line = atom_line(len(lines) + 1, name, "GLY", "A", number, (4 * i + dx, 0, 0), element=name)
                lines.append(line[:26] + insertion + line[27:])
        source = parse_source("\n".join([*lines, "END"]), format="pdb")
        strict, report = read_structure(source, library=library)
        assert (strict.system.bond_origin == BondOrigin.JUNCTION).sum() == len(positions) - 1 - gaps
        assert bool(report.records.where(code="pdb_nonsequential_polymer_gap")) == bool(gaps)

        assumptions = AssumptionSet(frozenset({AssumptionRule.PDB_JUNCTION_FROM_GEOMETRY}))
        structure, report = read_structure(source, library=library, assumptions=assumptions)
        system = structure.system
        junctions = system.bond_origin == BondOrigin.JUNCTION
        assert junctions.sum() == len(positions) - 1
        assert np.count_nonzero(system.text("atom", system.atom_symbol) == "OXT") == 1
        assert (system.bond_order_state[junctions] == state(Resolution.KNOWN, Basis.ASSUMED)).sum() == gaps
        accepted = report.records.where(code="pdb_junction_assumed")
        assert len(accepted) == gaps
        assert all([ref.category for ref in record.sources] == ["ATOM", "ATOM"] for record in accepted)

    def test_missing_reverse_insertion(self, library, atom_line):
        first = atom_line(1, "C", "GLY", "A", 111)
        second = atom_line(2, "N", "GLY", "A", 112, (2.33, 2, 3), element="N")
        lines = ["REMARK 465   M RES C SSSEQI", "REMARK 465     GLY A   112B"]
        lines += [first[:26] + "B" + first[27:], second[:26] + "A" + second[27:], "END"]
        rules = AssumptionSet(frozenset({AssumptionRule.PDB_JUNCTION_FROM_GEOMETRY}))
        structure, _ = read_structure(parse_source("\n".join(lines), format="pdb"), library=library, assumptions=rules)
        assert not (structure.system.bond_origin == BondOrigin.JUNCTION).any()

    def test_coordination_keeps_peptide_bond(self, library, dipeptide):
        metal = "HETATM 10 ZN ZN . GLY A 1 1 ? 2.8 0 0 1.00 10 ? 1 GLY A ZN 1\n"
        link = METALC.replace("A LIG . C1 A LIG . X1", "A GLY 1 ZN A GLY 2 N")
        structure, _ = read_structure(parse_source(dipeptide() + metal + link, format="mmcif"), library=library)
        assert (structure.system.bond_kind == BondKind.COORDINATION).sum() == 1
        assert (structure.system.bond_origin == BondOrigin.JUNCTION).sum() == 1

    @pytest.mark.parametrize(("linked", "junctions"), [(False, [2, 2]), (True, [1, 1])])
    def test_pdb_junction_in_mmcif(self, library, atom_line, tmp_path, linked, junctions):
        rows = [atom_line(1, "C", "ALA", "A", 1), atom_line(2, "N", "GLY", "A", 2, (2.33, 2.0, 3.0), element="N")]
        rows += [atom_line(3, "CA", "GLY", "A", 2, (1.0, 3.5, 3.0)), atom_line(4, "C", "GLY", "A", 2, (5.0, 5.0, 5.0))]
        rows += [atom_line(5, "N", "ALA", "A", 3, (6.33, 5.0, 5.0), element="N")]
        link = f"LINK{'':8}C    ALA A   1{'':16}CA   GLY A   2"  # pair 1-2 joined otherwise: the derived `yes`
        text = "\n".join(["SEQRES   1 A    3  ALA GLY ALA", *([link] if linked else []), *rows, "END"])
        pdb, report = read_structure(parse_source(text, format="pdb"), library=library)
        write_structure(pdb, tmp_path / "x.cif", definitions=report.definitions)
        again, _ = read_structure(tmp_path / "x.cif", library=library)
        assert [(value.system.bond_origin == BondOrigin.JUNCTION).sum() for value in (pdb, again)] == junctions


# ALA C on the two-fold axis of P 1 2 1 in ITA numbering (no table, the name stated by _space_group alone) and GLY N
# off it: -x,y,-z fixes C only within a tolerance, which never overrides the junction's one neighbour
JUNCTION_ON_AXIS = """data_PDN
_entity.id 1
_entity.type polymer
_entity_poly.entity_id 1
_entity_poly.type 'polypeptide(L)'
_entity_poly.nstd_linkage no
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 GLY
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
ATOM 1 C C ALA A 1 1 0.000 5.000 0.000
ATOM 2 N N GLY A 1 2 1.330 5.000 0.000
_cell.length_a 10.0
_cell.length_b 20.0
_cell.length_c 30.0
_cell.angle_alpha 90.0
_cell.angle_beta 90.0
_cell.angle_gamma 90.0
_space_group.name_H-M_alt 'P 1 2 1'
"""


class TestSiteSymmetry:
    def test_unstated_coordinates_decide_nothing(self, library, zinc_site):  # `?` reads 0, on the two-fold axis
        text = zinc_site().replace("0.000 5.000 0.000", "? ? ?")
        _, report = read_structure(parse_source(text, format="mmcif"), library=library, errors="record")
        summary = report.summary()
        codes = ("special_position_unplaced", "ambiguous_connection", "contact_implausible")
        assert [summary.get(code) for code in codes] == [1, 1, None]

    def test_axis_never_conflicts_topology(self, library):  # the junction's one neighbour at C stands
        system = read_structure(parse_source(JUNCTION_ON_AXIS, format="mmcif"), library=library)[0].system
        carbon = system.text("atom", system.atom_symbol).tolist().index("C")
        assert system.atom_endpoint_state[carbon] == EndpointState.DERIVED_FROM_REFERENCE


class TestZeroOccupancy:
    @pytest.mark.parametrize(("occupancy", "kept"), [("0.00", False), ("0.01", True)], ids=["zero", "small"])
    def test_zero_row_may_leave(self, library, disulfide, occupancy, kept):  # no evidence the atom stays
        text = disulfide.replace("1.300 0.000 0.000 1.00", f"1.300 0.000 0.000 {occupancy}")
        structure, report = read_structure(parse_source(text, format="mmcif"), library=library, errors="record")
        system = structure.system
        assert ("HG" in system.text("atom", system.atom_symbol).tolist()) is kept
        assert ("placed_leaving_atom" in report.summary()) is kept


# a disulf between the SG of two definition-less ZZZ, B's of element {element}; its order item absent (the default)
LOOSE_DISULFIDE = (
    "data_SS\n"
    + NONPOLYMER.replace(
        "_struct_asym.id A\n_struct_asym.entity_id 1", "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\nB 1"
    )
    + "HETATM 1 S SG ZZZ A 1 . 0.000 0.000 0.000 1 A\nHETATM 2 {element} SG ZZZ B 1 . 0.000 2.050 0.000 1 B\n"
    + METALC.replace("metalc1 metalc A LIG . C1 A LIG . X1", "disulf1 disulf A ZZZ . SG B ZZZ . SG")
)


class TestDisulfide:
    @pytest.mark.parametrize("kind, complete", [("hydrog", True), ("disulf", False)])
    def test_absent_partner(self, library, disulfide, kind, complete):
        text = "\n".join(line for line in disulfide.splitlines() if " B 1 1 " not in line)
        source = parse_source(text.replace("disulf1 disulf", f"disulf1 {kind}") + "\n", format="mmcif")
        structure, _ = read_structure(source, library=library)
        assert structure.system.instance_connections_complete.tolist() == [complete, complete]

    @pytest.mark.parametrize(
        ("element", "findings", "order"),
        [("S", [], 1), ("SE", ["disulf_selenium_endpoint"], 0), ("X", [], 0), ("C", ["type_vs_element"], 0)],
    )
    def test_ssbond_reads_as_disulf(self, library, atom_line, element, findings, order):  # one rule for both
        ssbond = f"{'SSBOND   1 ZZZ A    1    ZZZ B    1':<59}{'1555':>6} {'1555':>6}"
        ends = [atom_line(1, "SG", "ZZZ", "A", 1, (0.0, 0.0, 0.0), element="S", record="HETATM")]
        ends.append(atom_line(2, "SG", "ZZZ", "B", 1, (0.0, 2.05, 0.0), element=element, record="HETATM"))
        pdb = parse_source("\n".join([ssbond, *ends, "END"]), format="pdb")
        for source in (pdb, parse_source(LOOSE_DISULFIDE.format(element=element), format="mmcif")):
            structure, report = read_structure(source, library=library, errors="record")
            system, summary = structure.system, report.summary()
            assert [code for code in ("disulf_selenium_endpoint", "type_vs_element") if code in summary] == findings
            assert (system.bond_order.tolist(), known(system.bond_order_state).tolist()) == ([order], [bool(order)])

    def test_conflict_clears_defined_order(self, library):
        defined = state(Resolution.KNOWN, Basis.DEFINED)
        text = (
            LOOSE_DISULFIDE.format(element="C")
            .replace(
                "_struct_conn.ptnr2_symmetry\n",
                "_struct_conn.ptnr2_symmetry\n_struct_conn.pdbx_value_order\n",
            )
            .replace("1_555 1_555", "1_555 1_555 sing")
            + "loop_\n_ofoldx_fact_basis.category\n_ofoldx_fact_basis.row\n"
            f"_ofoldx_fact_basis.item\n_ofoldx_fact_basis.state\nstruct_conn 0 pdbx_value_order {defined}\n"
        )
        structure, report = read_structure(parse_source(text, format="mmcif"), library=library, errors="record")
        assert "type_vs_element" in report.summary()
        assert structure.system.bond_order.tolist() == [0]
        assert not known(structure.system.bond_order_state).any()


class TestAltlocExclusion:
    @pytest.mark.parametrize(
        ("partner", "exclusive"), [("ZN  B ZN A 101", False), ("SG  BCYS A   1", True)], ids=["other", "same"]
    )
    def test_exclusive_within_one_residue(self, library, pdb_text, atom_line, partner, exclusive):
        link = next(line for line in pdb_text.splitlines() if line.startswith("LINK"))
        first = atom_line(1, "SG", "CYS", "A", 1, element="S", charge="1-")
        second = atom_line(4, "SG", "CYS", "A", 1, element="S").replace("SG   CYS", "SG  BCYS")
        text = pdb_text.replace(link, link.replace("ZN    ZN A 101", partner)).replace(first, f"{first}\n{second}")
        text = text.replace("SG   CYS A   1", "SG  ACYS A   1").replace("ZN    ZN A 101", "ZN  B ZN A 101")
        _, report = read_structure(parse_source(text, format="pdb"), library=library, errors="record")
        assert ("altloc_exclusive_endpoints" in report.summary()) is exclusive


class TestHydrogenAttribution:
    @pytest.mark.parametrize(
        ("unknown", "hydrogens"),
        [
            ((), {"HA", "HB1", "HB2", "HB3", "HXT", "H3"}),
            (("H3",), {"H3"}),
            (("N",), {"HA", "HB1", "HB2", "HB3", "H3"}),
        ],
        ids=["located", "hydrogen-unlocated", "host-unlocated"],
    )
    def test_undecided_parent_keeps_observed(self, library, unknown, hydrogens):  # only a located H attributes
        structure, _ = read_structure(parse_source(alanine(*unknown), format="mmcif"), library=library)
        system = structure.system
        assert set(system.text("atom", system.atom_symbol[system.atomic_number == 1]).tolist()) == hydrogens

    def test_parent_unknown_cites_hydrogen(self, library):  # every heavy atom of ALA may host the unlocated H3
        _, report = read_structure(parse_source(alanine("H3"), format="mmcif"), library=library)
        found = report.records.where(code="hydrogen_count_unknown")
        cited = [(found[k].detail["cause"], tuple(ref.row for ref in found[k].sources)) for k in range(len(found))]
        assert cited == [("hydrogen_parent_unknown", (5,))] * 6


# A file-defined methanimine with every reference hydrogen observed and an extra one at the imine nitrogen.
IMINE = f"""data_LIG
_chem_comp.id LIG
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
LIG X1 N 0
LIG C1 C 0
LIG A H 0
LIG B H 0
LIG C H 0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
LIG X1 C1 doub
LIG X1 A sing
LIG C1 B sing
LIG C1 C sing
{NONPOLYMER}_atom_site.pdbx_formal_charge
_atom_site.occupancy
HETATM 1 N X1 LIG A 1 . 0.000 0.000 0.000 1 A ? 1
HETATM 2 C C1 LIG A 1 . -1.270 0.000 0.000 1 A ? 1
HETATM 3 H A LIG A 1 . 0.500 0.866 0.000 1 A ? 1
HETATM 4 H B LIG A 1 . -1.800 0.940 0.000 1 A ? 1
HETATM 5 H C LIG A 1 . -1.800 -0.940 0.000 1 A ? 1
HETATM 6 H P LIG A 1 . 0.500 -0.866 0.000 1 A ? 1
"""


class TestExplicitProton:
    @pytest.mark.parametrize(
        "occupancy, restated", [(0.5, False), (0.5, True), (0.2, False)], ids=["matched", "restated", "mismatched"]
    )
    def test_tetravalent_nitrogen(self, library, tmp_path, occupancy, restated):
        text = f"""data_charged
{NONPOLYMER}_atom_site.pdbx_formal_charge
_atom_site.occupancy
HETATM 1 N NZ LYS A 1 . 0 0 0 1 A 0 0.5
HETATM 2 C CE LYS A 1 . 1.5 0 0 1 A 0 0.5
HETATM 3 H HZ1 LYS A 1 . -0.3 0.9 0 1 A 0 0.5
HETATM 4 H HZ2 LYS A 1 . -0.3 -0.5 0.8 1 A 0 0.5
HETATM 5 H HZ3 LYS A 1 . -0.3 -0.5 -0.8 1 A 0 {occupancy}
"""
        if restated:
            text += METALC.replace("metalc", "covale").replace("LIG", "LYS").replace("C1", "CE").replace("X1", "NZ")
        source = parse_source(text, format="mmcif")
        if occupancy != 0.5:
            with pytest.raises(ContradictionError, match="read_conflicts"):
                read_structure(source, library=library)
            return
        structure, report = read_structure(source, library=library)
        (finding,) = report.records.where(code="local_formal_charge")
        assert {ref.row for ref in finding.sources if ref.category == "atom_site"} == set(range(5))
        write_structure(structure, tmp_path / "charge.cif", library=library)
        restored, _ = read_structure(tmp_path / "charge.cif", library=library)
        for value in (structure, restored):
            (n,) = value.system.atom_index([AtomSite("A", 0, "NZ")])
            assert value.atom_site_charge[n] == 0 and value.atom_site_charge_state[n] == state(
                Resolution.KNOWN, Basis.DECLARED
            )
            assert value.system.formal_charge[n] == 1 and value.system.formal_charge_state[n] == state(
                Resolution.KNOWN, Basis.DERIVED
            )
            assert value.system.atom_valence[n] == 4
            assert value.coordinate_mask.sum() == 5

    @pytest.mark.parametrize(("element", "mass"), [("H", 0), ("D", 2)])
    @pytest.mark.parametrize(("charge", "basis"), [("?", Basis.DERIVED), ("1", Basis.DECLARED)])
    def test_protonated_imine(self, library, element, mass, charge, basis):
        text = IMINE.replace("6 H P", f"6 {element} P").replace("1 A ? 1", f"1 A {charge} 1", 1)
        structure, report = read_structure(parse_source(text, format="mmcif"), library=library)
        system = structure.system
        names = system.text("atom", system.atom_symbol).tolist()
        n, h = names.index("X1"), names.index("P")
        assert system.isotope[h] == mass and system.atomic_number[h] == 1
        assert system.formal_charge[[n, h]].tolist() == [1, 0]
        assert system.formal_charge_state[n] == state(Resolution.KNOWN, basis)
        assert known(structure.atom_site_charge_state[n]) == (charge == "1")
        assert system.component_topology_complete.all() and system.component_hydrogens_complete.all()
        assert not system.implicit_hydrogens.any()
        excess = valence_excess(system)
        assert known(excess.state).all() and not excess.excess.any()
        (edge,) = np.flatnonzero((system.edge_index == h).any(axis=0))
        assert n in system.edge_index[:, edge] and system.bond_kind[edge] == BondKind.COVALENT
        assert system.bond_order[edge] == 1 and system.bond_order_state[edge] == state(Resolution.KNOWN, Basis.DERIVED)
        record = report.records.where(code="explicit_hydrogen_attached")[0]
        assert record.detail == {"host": "X1"}
        assert {ref.row for ref in record.sources if ref.category == "atom_site"} == {0, 5}

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("0.500 -0.866", "-0.500 -0.866"),
            ("0.500 -0.866", "0.500 0.866"),
            ("0.500 -0.866 0.000", "? ? ?"),
            ("0.500 -0.866 0.000 1 A ? 1", "0.500 -0.866 0.000 1 A ? 0"),
            ("0.000 0.000 0.000 1 A ?", "0.000 0.000 0.000 1 A 0"),
            ("-0.866 0.000 1 A ?", "-0.866 0.000 1 A 1"),
            ("HETATM 3 H A LIG A 1 . 0.500 0.866 0.000 1 A ? 1\n", ""),
            ("LIG X1 C1 doub", "LIG X1 C1 ?"),
            ("LIG X1 C1 doub", "LIG X1 C1 sing"),
        ],
        ids=["two-hosts", "duplicate", "unlocated", "zero", "neutral", "ion", "missing-h", "order", "open-valence"],
    )
    def test_unresolved_proton(self, library, old, new):
        source = parse_source(IMINE.replace(old, new), format="mmcif")
        structure, report = read_structure(source, library=library)
        system = structure.system
        h = system.text("atom", system.atom_symbol).tolist().index("P")
        assert h not in system.edge_index and not system.component_topology_complete.any()
        assert "explicit_hydrogen_attached" not in report.summary()

    def test_generated_hydrogen(self, library):
        text = IMINE + "_ofoldx_coordinate_evidence.atom_site_id 6\n_ofoldx_coordinate_evidence.evidence predicted\n"
        structure, _ = read_structure(parse_source(text, format="mmcif"), library=library)
        assert not structure.system.component_topology_complete.any()

    def test_delocalised_charge(self, library):
        formamidine = IMINE.replace("LIG B H 0", "LIG B N 0\nLIG D H 0\nLIG E H 0")
        formamidine = formamidine.replace("LIG C1 B sing", "LIG C1 B sing\nLIG B D sing\nLIG B E sing")
        formamidine = formamidine.replace("4 H B", "4 N B") + """HETATM 7 H D LIG A 1 . -2.8 0.94 0 1 A ? 1
HETATM 8 H E LIG A 1 . -1.3 1.8 0 1 A ? 1
"""
        structure, report = read_structure(parse_source(formamidine, format="mmcif"), library=library)
        system = structure.system
        names = system.text("atom", system.atom_symbol).tolist()
        sites = [names.index("X1"), names.index("B")]
        assert not known(system.formal_charge_state[sites]).any()
        assert "charge_localization_ambiguous" in report.summary()
        assert names.index("P") in system.edge_index

    def test_read_back(self, library, tmp_path):
        structure, report = read_structure(parse_source(IMINE, format="mmcif"), library=library)
        native, cif = tmp_path / "imine.safetensors", tmp_path / "imine.cif"
        save_structure(structure, native)
        restored = load_structure(native)
        assert restored.digest() == structure.digest()
        write_structure(restored, cif, definitions=report.definitions, library=library)
        again, _ = read_structure(cif, library=library)
        assert again.system.component_topology_complete.all()
        assert again.system.formal_charge.sum() == 1 and not known(again.atom_site_charge_state).any()
        for name in ("edge_index", "bond_order", "bond_order_state", "bond_origin", "formal_charge_state"):
            np.testing.assert_array_equal(getattr(again.system, name), getattr(structure.system, name))


def zinc_alanine(name: str) -> str:
    r"""``alanine()`` with a deuterium row named ``name`` at its HA site and a ZN (asym B) that a ``metalc`` binds to
    the ALA atom ``name``.
    """
    asyms = "loop_\n_entity.id\n_entity.type\n1 non-polymer\n2 non-polymer\n"
    asyms += "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\nB 2\n"
    text = alanine().replace(
        "_entity.id 1\n_entity.type non-polymer\n_struct_asym.id A\n_struct_asym.entity_id 1\n", asyms
    )
    text += f"HETATM 7 D {name} ALA A 1 . 2.800 1.300 2.200 1 A\nHETATM 8 ZN ZN ZN B 2 . 4.500 0.500 1.500 2 A\n"
    return text + METALC.replace("A LIG . C1 A LIG . X1", f"A ALA . {name} B ZN . ZN")


class TestObservedIsotope:
    @pytest.mark.parametrize("name", ["HA", "DA"])
    def test_connection_binds_where_row_binds(self, library, name):  # DA is HA's row, so its endpoint is HA
        source = parse_source(zinc_alanine(name), format="mmcif")
        structure, report = read_structure(source, library=library, errors="record")
        system = structure.system
        names = system.text("atom", system.atom_symbol).tolist()
        zinc = names.index("ZN")
        partners = [names[a + b - zinc] for a, b in system.edge_index.T.tolist() if zinc in (a, b)]
        assert partners == ["HA"] and "edge_endpoint_unrealised" not in report.summary()

    def test_hydrogen_beside_deuterium_kept(self, library):  # one site, an H and a D row: neither is dropped
        rows = "HETATM 7 H HA ALA A 1 . 2.800 1.300 2.200 1 A\nHETATM 8 D DA ALA A 1 . 2.800 1.300 2.200 1 A\n"
        source = parse_source(alanine() + rows, format="mmcif")
        structure, _ = read_structure(source, library=library, errors="record")
        observed = structure.system.text("atom", structure.system.atom_symbol[structure.coordinate_mask])
        assert {"HA", "DA"} <= set(observed.tolist())

    @pytest.mark.parametrize(
        ("row", "change"),
        [("D HA", ("", "")), ("D DA", ("", "")), ("D HA", ("C CB", "N CB"))],
        ids=["reference", "mapped-name", "unusable"],
    )
    def test_stated_deuterium_is_kept(self, library, row, change):
        text = (alanine() + f"HETATM 7 {row} ALA A 1 . 2.800 1.300 2.200 1 A\n").replace(*change)
        structure, _ = read_structure(parse_source(text, format="mmcif"), library=library, errors="record")
        system = structure.system
        stated = system.isotope > 0
        assert system.text("atom", system.atom_symbol[stated]).tolist() == ["HA"]
        assert system.isotope[stated].tolist() == [2]

    @pytest.mark.parametrize(("symbol", "differs"), [("D", False), ("T", True)])
    def test_other_mass_number_is_unusable(self, library, symbol, differs):  # DOD's D1 states mass number 2
        rows = f"HETATM 1 O O DOD A 1 . 0.0 0.0 0.0 1 A\nHETATM 2 {symbol} D1 DOD A 1 . 0.96 0.0 0.0 1 A\n"
        source = parse_source(f"data_DOD\n{NONPOLYMER}{rows}", format="mmcif")
        _, report = read_structure(source, library=library, errors="record")
        assert ("element_differs_from_reference" in report.summary()) is differs
