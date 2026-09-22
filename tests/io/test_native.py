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

from ofoldx.chemistry.definitions import Definitions
from ofoldx.chemistry.smiles import read_smiles
from ofoldx.errors import ContradictionError, SourceRef
from ofoldx.io.native import load_definitions, load_structure, save_structure
from ofoldx.provenance import Records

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
