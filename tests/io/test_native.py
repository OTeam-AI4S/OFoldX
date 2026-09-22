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

r"""Tests for native structure and definition artifacts."""

from __future__ import annotations

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file
from safetensors.torch import save_file as save_tensors

from ofoldx.chemistry.definitions import (
    ArtifactProvenance,
    ComponentLibrary,
    Definitions,
    artifact_columns,
    define_component,
)
from ofoldx.chemistry.rdkit import StereoArbitration
from ofoldx.chemistry.smiles import read_smiles
from ofoldx.data.molecular import AtomSite, DefinitionScope
from ofoldx.errors import ContradictionError, SourceRef
from ofoldx.io import parse_source, read_structure, write_structure
from ofoldx.io.native import load_definitions, load_structure, save_structure
from ofoldx.provenance import Records

from ..chemistry.builders import glycine_columns, make_items, provenance

CHAINS = (("A", "1", ("ALA", "GLY")), ("B", "2", ("ZN",)))


@pytest.fixture
def saved_structure(placed, tmp_path):
    structure = placed(*CHAINS)
    path = tmp_path / "structure.safetensors"
    save_structure(structure, path)
    return path, structure


@pytest.fixture
def defined(placed, archive, library, tmp_path):
    r"""``placed(*CHAINS)`` saved with definitions of one SMILES ligand and CCD ALA: (path, ligand)."""
    path = tmp_path / "x.safetensors"
    ligand = read_smiles("CCO", component_id="LIG").component
    refs = {"LIG": (SourceRef("caller", 0, item="LIG"),)}
    definitions = Definitions({"LIG": ligand, "ALA": archive("ALA")}, Records.empty(), library.provenance, refs)
    save_structure(placed(*CHAINS), path, definitions=definitions)
    return path, ligand


class TestStructureArtifact:
    def test_renamed_reference(self, linked_phosphate, library, tmp_path):
        source, _ = linked_phosphate()
        structure, _ = read_structure(source, library=library)
        path = tmp_path / "dna.safetensors"
        save_structure(structure.select(water=False), path)
        system = load_structure(path).system
        (observed,) = system.atom_index([AtomSite("A", 1, "O1P")])
        (reference,) = system.atom_index([AtomSite("A", 1, "OP2")], reference=True)
        assert observed == reference >= 0

    @pytest.mark.parametrize("supplemented", [False, True])
    @pytest.mark.parametrize("with_definitions", [False, True])
    def test_reference_provenance(self, atom_line, tmp_path, supplemented, with_definitions):
        # A contradicted reference is retained even when its names are unchanged.
        empty = (np.zeros(0, np.int8), np.zeros((0, 4), np.int16), np.zeros(0, np.uint8))
        stereo = StereoArbitration(*empty, (), (), True)
        columns = glycine_columns()
        caller = define_component(make_items(**columns), scope=DefinitionScope.CALLER, stereo=stereo)
        if supplemented:
            del columns["component"]["one_letter_code"]
        archive = define_component(make_items(**columns), scope=DefinitionScope.ARCHIVE, stereo=stereo)
        library = ComponentLibrary(artifact_columns([archive]), provenance())
        source = parse_source(atom_line(1, "CA", "GLY", "A", 1) + "\nEND\n", format="pdb")
        structure, report = read_structure(source, library=library, components={"GLY": caller} if supplemented else {})
        path = tmp_path / "structure.safetensors"
        save_structure(structure, path, definitions=report.definitions if with_definitions else None)
        (reference,) = load_structure(path).system.reference_components
        assert reference.digest == caller.digest
        assert reference.supplemented is supplemented

    def test_roundtrip(self, saved_structure):
        path, structure = saved_structure
        assert load_structure(path).digest() == structure.digest()
        assert load_definitions(path) is None

    def test_damaged_payload(self, saved_structure):
        path, _ = saved_structure
        path.write_bytes(path.read_bytes()[:-1])
        with pytest.raises(ContradictionError) as caught:
            load_structure(path)
        assert caught.value.code == "native_corrupt"

    def test_invalid_coordinate_dtype(self, saved_structure):
        path, _ = saved_structure
        with safe_open(path, framework="pt") as data:
            columns = {name: data.get_tensor(name).clone() for name in data.keys()}
            metadata = data.metadata()
        columns["structure.coordinates"] = columns["structure.coordinates"].bfloat16()
        save_tensors(columns, path, metadata=metadata)
        with pytest.raises(ContradictionError, match="native_corrupt"):
            load_structure(path)

    @pytest.mark.parametrize("load", [load_structure, load_definitions], ids=["structure", "definitions"])
    def test_changed_coordinate_refused(self, defined, load):
        path, _ = defined
        with safe_open(path, framework="numpy") as data:
            columns = {name: data.get_tensor(name).copy() for name in data.keys()}
            metadata = data.metadata()
        coordinate = columns["structure.coordinates"].flat
        coordinate[0] = np.nextafter(coordinate[0], np.inf)
        save_file(columns, path, metadata=metadata)
        with pytest.raises(ContradictionError) as caught:
            load(path)
        assert caught.value.code == "native_corrupt"

    def test_definitions_roundtrip(self, defined, library):
        path, ligand = defined
        loaded = load_definitions(path)
        assert (list(loaded.by_id), loaded.by_id["LIG"].digest, loaded.by_id["LIG"].scope) == (
            ["LIG"],
            ligand.digest,
            ligand.scope,
        )
        assert loaded.library == library.provenance

    @pytest.mark.parametrize("missing", [None, ("component", "one_letter_code"), ("atoms", "charge")])
    @pytest.mark.parametrize("writer", ["original", "absent", "different"])
    def test_caller_supplements_archive(self, missing, writer, atom_line, tmp_path, monkeypatch):
        monkeypatch.delenv("OFOLDX_CCD_ARTIFACT", raising=False)
        columns = glycine_columns()
        caller = define_component(make_items(**columns), scope=DefinitionScope.CALLER)
        if missing:
            group, item = missing
            del columns[group][item]
        archive = define_component(make_items(**columns), scope=DefinitionScope.ARCHIVE)
        library = ComponentLibrary(artifact_columns([archive]), provenance())
        source = parse_source(atom_line(1, "CA", "GLY", "A", 1) + "\nEND\n", format="pdb")
        structure, report = read_structure(source, library=library, components={"GLY": caller})
        path = tmp_path / "structure.safetensors"
        save_structure(structure, path, definitions=report.definitions)
        loaded = load_definitions(path)
        assert loaded.by_id == ({"GLY": report.definitions.by_id["GLY"]} if missing else {})

        # Another CCD can match the supplement or disagree with the archived linking type.
        peer = caller
        if missing is None:
            columns["component"]["type"] = "PEPTIDE LINKING"
            peer = define_component(make_items(**columns), scope=DefinitionScope.ARCHIVE)
        other = ComponentLibrary(artifact_columns([peer]), ArtifactProvenance("other", "a" * 64))
        write_library = {"original": library, "absent": None, "different": other}[writer]
        cif = tmp_path / "structure.cif"
        write_structure(load_structure(path), cif, identity="assign", library=write_library, definitions=loaded)
        _, restored = read_structure(cif, library=library)
        assert restored.definitions.by_id["GLY"].digest == caller.digest
        assert not len(restored.records.where(code="written_library_differs"))
