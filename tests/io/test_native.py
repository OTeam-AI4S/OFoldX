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

"""Tests for native structure and definition artifacts."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save, save_file

from ofoldx.chemistry.definitions import Definitions
from ofoldx.chemistry.smiles import read_smiles
from ofoldx.errors import ContradictionError, SourceRef
from ofoldx.io.native import load_definitions, load_structure, save_structure
from ofoldx.provenance import Records

CHAINS = (("A", "1", ("ALA", "GLY")), ("B", "2", ("ZN",)))


def split_artifact(data: bytes):
    size = int.from_bytes(data[:8], "little")
    return json.loads(data[8 : 8 + size]), data[8 + size :]


def write_checked_artifact(path, header, payload: bytes) -> None:
    # The checksum covers the length and bytes of the unpadded canonical header, followed by the payload.
    metadata = header["__metadata__"]
    metadata.pop("sha256", None)
    canonical = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    metadata["sha256"] = hashlib.sha256(len(canonical).to_bytes(8, "little") + canonical + payload).hexdigest()
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(len(text).to_bytes(8, "little") + text + payload)


def edit_columns(path, edit) -> None:
    with safe_open(path, framework="numpy") as data:
        columns = {name: data.get_tensor(name).copy() for name in data.keys()}
        metadata = data.metadata()
    edit(columns)
    write_checked_artifact(path, *split_artifact(save(columns, metadata=metadata)))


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
    def test_round_trip(self, saved_structure):
        path, structure = saved_structure
        assert load_structure(path).digest() == structure.digest()
        assert load_definitions(path) is None

    def test_foreign_schema_refused(self, tmp_path, invalid):
        path = tmp_path / "foreign.safetensors"
        save_file({"x": np.zeros(1)}, path, metadata={"schema": "ofoldx.other/1"})
        invalid(load_structure, path, code="native_schema_version")

    def test_damaged_payload(self, saved_structure):
        path, _ = saved_structure
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with pytest.raises(ContradictionError) as caught:
            load_structure(path)
        assert caught.value.code == "native_corrupt"

    def test_invalid_tensor_range(self, saved_structure):
        path, _ = saved_structure
        header, payload = split_artifact(path.read_bytes())
        header["structure.b_factor"]["data_offsets"][1] += 1
        write_checked_artifact(path, header, payload)
        with pytest.raises(ContradictionError) as caught:
            load_structure(path)
        assert caught.value.code == "native_corrupt"

    def test_invalid_value_refused(self, saved_structure, invalid):
        path, _ = saved_structure
        edit_columns(path, lambda columns: columns["structure.occupancy"].fill(2))
        invalid(load_structure, path)

    @pytest.mark.parametrize(
        "edit",
        [
            pytest.param(lambda columns: columns.pop("structure.b_factor"), id="missing-column"),
            pytest.param(
                lambda columns: columns.update({"structure.b_factor": columns["structure.b_factor"].astype(np.int32)}),
                id="wrong-dtype",
            ),
            pytest.param(
                lambda columns: columns.update({"structure.symbols.chain.offset": np.array([0, 2, 1], np.int64)}),
                id="unordered-offsets",
            ),
        ],
    )
    def test_malformed_tensors(self, edit, saved_structure):
        path, _ = saved_structure
        edit_columns(path, edit)
        with pytest.raises(ContradictionError) as caught:
            load_structure(path)
        assert caught.value.code == "native_corrupt"

    def test_definitions_round_trip(self, defined, library):  # the archive's ALA comes back from the library
        path, ligand = defined
        loaded = load_definitions(path)
        assert (list(loaded.by_id), loaded.by_id["LIG"].digest, loaded.by_id["LIG"].scope) == (
            ["LIG"],
            ligand.digest,
            ligand.scope,
        )
        assert loaded.library == library.provenance

    @pytest.mark.parametrize(
        "edit",
        [
            pytest.param(lambda columns: np.put(columns["definitions.artifact.charge"], 0, 1), id="definition-digest"),
            pytest.param(
                lambda columns: columns.update({"definitions.scope": np.zeros(0, np.uint8)}), id="missing-scope"
            ),
            pytest.param(lambda columns: columns["definitions.library"].fill(ord("[")), id="invalid-json"),
            pytest.param(
                lambda columns: np.put(columns["definitions.artifact.component_id"], 0, 0xFF), id="invalid-utf8"
            ),
        ],
    )
    def test_malformed_definitions(self, edit, defined):
        path = defined[0]
        edit_columns(path, edit)
        with pytest.raises(ContradictionError) as caught:
            load_definitions(path)
        assert caught.value.code == "native_corrupt"
