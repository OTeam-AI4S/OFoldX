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

from ofoldx.chemistry.construction import Molecule, Recipe, polymer_sequence
from ofoldx.chemistry.definitions import ComponentLibrary, artifact_columns
from ofoldx.chemistry.smiles import read_smiles
from ofoldx.data.molecular import AtomSite, BondOrigin, MonomerType
from ofoldx.errors import ContradictionError, InsufficientInformationError
from ofoldx.msa import MSA, MsaCollection, save_msa_collection
from ofoldx.pipelines.input import resolve_msa_input, resolve_polymer_input, resolve_structure_input


@pytest.fixture
def system(polymers):
    r"""Proteins A and B (entity P, AG) and a ligand L."""
    return polymers(("A", "P", ("ALA", "GLY")), ("B", "P", ("ALA", "GLY")), ("L", "Z", ("ZN",)))


@pytest.fixture
def a3m(tmp_path):
    path = tmp_path / "input.a3m"
    path.write_text(">query\nAG\n>first\nAA\n>second\nGG\n")
    return path


class TestPolymerInput:
    @pytest.mark.parametrize("copies", [1, 100], ids=["short", "long"])
    def test_inline_protein(self, library, copies):
        structure = resolve_polymer_input("GAK" * copies, library=library)

        system = structure.system
        assert system.text("instance", system.instance_symbol).tolist() == ["chain_1"]
        assert system.text("component", system.component_symbol).tolist() == ["GLY", "ALA", "LYS"] * copies

    def test_missing_fasta(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError):
            resolve_polymer_input("missing.fasta")

    @pytest.mark.parametrize("symbol", ["-", "*"], ids=["gap", "stop"])
    def test_invalid_inline_sequence(self, invalid, symbol):
        invalid(resolve_polymer_input, "GAK" * 100 + symbol, code="request_invalid_sequence")

    def test_fasta_entities(self, tmp_path, library):
        path = tmp_path / "sample.test.FAA"
        path.write_text(">first\nGA\n>second\nKA\n>third\nGA\n")

        system = resolve_polymer_input(path, library=library).system

        assert system.text("instance", system.instance_symbol).tolist() == ["first", "second", "third"]
        assert system.instance_entity.tolist() == [0, 1, 0]

    @pytest.mark.parametrize("text", [">A\nGA\n>A\nKA\n", ">chain_2\nGA\n>\nKA\n"])
    def test_duplicate_name(self, tmp_path, library, text):
        path = tmp_path / "input.faa"
        path.write_text(text)

        with pytest.raises(ContradictionError) as caught:
            resolve_polymer_input(path, library=library)
        assert caught.value.code == "sequence_name_duplicate"

    @pytest.mark.parametrize("name", ["input.fna", "input.fa.gz", "input.fa.cif"])
    def test_unsupported_suffix(self, tmp_path, invalid, name):
        path = tmp_path / name
        path.write_text(">chain\nACG\n")

        invalid(resolve_polymer_input, path, code="format_unknown")

    def test_structure(self, peptide):
        structure = peptide("ALA")

        assert resolve_polymer_input(structure) is structure


class TestStructureInput:
    def test_typed_polymers(self, library):
        polymers = [polymer_sequence("A", monomer) for monomer in (MonomerType.RNA, MonomerType.DNA)]

        structure, definitions = resolve_structure_input(polymers, library=library)

        assert set(definitions.by_id) == {"A", "DA"}
        assert structure.system.component_monomer_type.tolist() == [MonomerType.RNA, MonomerType.DNA]

    def test_recipe_components(self, library):
        ligand = read_smiles("C[C@H](O)F", component_id="MYLIG").component
        recipe = Recipe({"drug": Molecule(("MYLIG",))}, {"L": "drug"})

        structure, definitions = resolve_structure_input(recipe, library=library, components={"MYLIG": ligand})

        assert definitions.by_id["MYLIG"].digest == ligand.digest
        assert len(structure.system.atom_symbol) == len(ligand.atom_names)

    def test_complex(self, library):
        target = {
            "entities": [
                {"id": ["A", "B"], "protein": "ga"},
                {"id": "R", "rna": "A"},
                {"id": "D", "dna": "A"},
                {"id": "L", "smiles": "C[C@H](O)F"},
                {"id": "Z", "ccd": "ZN"},
            ]
        }

        structure, definitions = resolve_structure_input(target, library=library)

        system = structure.system
        assert system.text("instance", system.instance_symbol).tolist() == ["A", "B", "R", "D", "L", "Z"]
        assert system.instance_entity.tolist() == [0, 0, 1, 2, 3, 4]
        names = system.text("component", system.component_symbol).tolist()
        assert names[:6] == ["GLY", "ALA", "GLY", "ALA", "A", "DA"]
        assert names[7:] == ["ZN"]
        assert len(definitions.by_id[names[6]].stereo_centre) == 1

    def test_smiles_collisions(self, library):
        archived = read_smiles("O", component_id="S0001").component
        caller = read_smiles("N", component_id="S0002").component
        ligand = read_smiles("CO", component_id="S0003").component
        ccd = ComponentLibrary(artifact_columns([archived, ligand]), library.provenance)
        target = {
            "entities": [
                {"id": "L", "smiles": "CCO"},
                {"id": "M", "smiles": "CC"},
                {"id": "A", "ccd": "S0003"},
            ]
        }

        structure, definitions = resolve_structure_input(target, library=ccd, components={"S0002": caller})

        assert {"S0001", "S0002"}.isdisjoint(definitions.by_id)
        assert definitions.by_id["S0003"].digest == ligand.digest
        assert len(set(structure.system.component_symbol)) == 3

    @pytest.mark.parametrize(
        "target",
        [
            Recipe({"M": Molecule(("S0001",))}, {"Z": "M"}),
            {"entities": [{"id": "L", "smiles": "CCO"}, {"id": "Z", "ccd": "S0001"}]},
        ],
    )
    def test_unknown_component(self, library, target):
        with pytest.raises(InsufficientInformationError) as caught:
            resolve_structure_input(target, library=library)
        assert caught.value.code == "component_not_in_library"

    def test_disulfide(self, library):
        bond = {"first": ["A", 0, "SG"], "second": ["B", 0, "SG"], "order": 1, "leaving": [["HG"], ["HG"]]}
        target = {"entities": [{"id": ["A", "B"], "protein": "C"}], "bonds": [bond]}

        structure, _ = resolve_structure_input(target, library=library)

        system = structure.system
        edges = system.bond_origin == BondOrigin.RECIPE
        assert system.bond_order[edges].tolist() == [1]
        assert set(system.edge_index[:, edges].ravel()) == set(system.atom_index([AtomSite(c, 0, "SG") for c in "AB"]))
        assert system.atom_index([AtomSite(c, 0, "HG") for c in "AB"]).tolist() == [-1, -1]

    def test_duplicate_instance(self, invalid, library):
        entities = [{"id": "A", "protein": "GA"}, {"id": "A", "rna": "A"}]
        invalid(resolve_structure_input, {"entities": entities}, library=library)


class TestMsaInput:
    def test_every_instance(self, a3m, system):
        pools = resolve_msa_input(a3m, system, monomer_types={MonomerType.PROTEIN})

        assert sorted(pools) == ["A", "B"]
        assert {pool.entity_id for pool in pools.values()} == {"P"}
        assert {pool.unpaired_sequences for pool in pools.values()} == {("AG", "AA", "GG")}

    def test_ambiguous_entity(self, a3m, polymers):
        system = polymers(("A", "P", ("ALA", "GLY")), ("B", "Q", ("GLY", "ALA")))

        with pytest.raises(InsufficientInformationError) as caught:
            resolve_msa_input(a3m, system, monomer_types={MonomerType.PROTEIN})
        assert caught.value.code == "msa_entity_unresolved"
        assert len(caught.value.candidates) == 2

    @pytest.mark.parametrize("suffix", ["safetensors", "SAFETENSORS"])
    def test_native_collection(self, tmp_path, system, suffix):
        counts = np.zeros((2, 2), dtype=np.uint32)
        msa = MSA("P", ("AG", "AA"), counts, ("AG",), counts[:1])
        path = tmp_path / f"input.msa.{suffix}"
        save_msa_collection(MsaCollection((msa,), np.array([[0], [1]]), np.array([[True], [False]])), path)

        restored = resolve_msa_input(path, system, monomer_types={MonomerType.PROTEIN})

        assert isinstance(restored, MsaCollection)
        assert restored.msas[0].unpaired_sequences == ("AG", "AA")
