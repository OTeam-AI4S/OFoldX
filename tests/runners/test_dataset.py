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

import gzip
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from ofoldx.data.structure import Structure
from ofoldx.errors import ContradictionError, InvalidRequestError
from ofoldx.io import read_structure, save_structure, write_structure
from ofoldx.models.alphafold3 import AlphaFold3Processor
from ofoldx.runners.dataset import StructureDataset

ASSEMBLY = b"""
loop_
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


def _identity(structure: Structure) -> Structure:
    return structure


def _pools(structure: Structure, *, msa: Any) -> Any:
    return msa


@pytest.fixture
def artifact(tmp_path, peptide) -> Path:
    """A native artifact of chain A (ALA, GLY) and a ligand B."""
    path = tmp_path / "sample.safetensors"
    save_structure(peptide("ALA", "GLY", ligands=("ACT",)), path)
    return path


@pytest.fixture
def manifest(tmp_path):
    def write(*records: dict[str, Any]) -> Path:
        path = tmp_path / "records.jsonl"
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path

    return write


class TestManifest:
    @pytest.mark.parametrize(
        ("record", "message"),
        [
            ({"msas": {}}, "unknown dataset record key"),
            ({"msa": [{}]}, "must be a JSON object"),
            ({"target": "target.safetensors"}, "requires `path`"),
            ({"target": {"path": "target.safetensors", "instance_ids": [True]}}, "must be a list of strings"),
        ],
    )
    def test_schema(self, artifact, manifest, record, message) -> None:
        with pytest.raises(ValueError, match=message):
            StructureDataset(manifest({"structure": str(artifact), **record}), _identity)

    def test_native_structure(self, artifact, manifest, peptide) -> None:
        value, index, path = StructureDataset(manifest({"structure": artifact.name}), _identity)[0]

        assert value.digest() == peptide("ALA", "GLY", ligands=("ACT",)).digest()
        assert (index, path) == (0, str(artifact))

    def test_target(self, tmp_path, manifest, peptide, library, ccd_artifact) -> None:
        source = peptide("ALA", "GLY")
        artifact = tmp_path / "source.safetensors"
        save_structure(source, artifact)
        arrays = source.build()
        arrays.columns["coordinates"] += np.array([11.0, 17.0, 23.0])
        truth = Structure.from_arrays(source.system, arrays)
        target_path = artifact.with_name("truth.cif")
        write_structure(truth, target_path, identity="assign", library=library)
        truth, _ = read_structure(target_path, library=library)
        record = {"structure": artifact.name, "target": {"path": target_path.name}}
        processor = AlphaFold3Processor()
        with patch.dict(os.environ, {"OFOLDX_CCD_ARTIFACT": str(ccd_artifact)}):
            (prepared, target), _, _ = StructureDataset(manifest(record), processor.prepare)[0]

        mask = target.coordinate_mask[0].cpu().numpy()
        assert mask.any()
        np.testing.assert_array_equal(target.coordinates[0, mask].cpu().numpy(), truth.coordinates[mask])
        np.testing.assert_array_equal(prepared.context.structure.coordinates, source.coordinates)

    def test_mixed_structures(self, tmp_path: Path) -> None:
        source = tmp_path / "mixed.jsonl"
        source.write_text('native.safetensors\n{"structure": "raw.mmcif.gz"}\n', encoding="utf-8")

        dataset = StructureDataset(source, _identity)

        assert dataset.records == [str(tmp_path / "native.safetensors"), {"structure": str(tmp_path / "raw.mmcif.gz")}]

    def test_bad_raw_target_reports_path(self, artifact, manifest) -> None:
        target = artifact.with_name("truth.cif")
        target.touch()
        source = manifest({"structure": artifact.name, "target": {"path": target.name}})

        with pytest.raises(ContradictionError, match="cif_syntax") as error:
            StructureDataset(source, _identity)[0]

        assert error.value.__notes__ == [f"dataset index=0, structure={artifact}, target={target}"]

    def test_unlabelled_sample(self, artifact):
        (prepared, target), _, _ = StructureDataset(artifact, AlphaFold3Processor().prepare)[0]
        assert target is None
        assert prepared.context.structure.coordinates.shape[-1] == 3

    def test_msa_record(self, tmp_path, artifact, manifest) -> None:
        (tmp_path / "chain.a3m").write_text(">query\nAG\n>hit\nAA\n")
        record = {"structure": artifact.name, "msa": {"path": "chain.a3m", "entity_id": "P"}}

        pools, _, _ = StructureDataset(manifest(record), _pools)[0]

        assert list(pools) == ["A"]
        assert pools["A"].unpaired_sequences == ("AG", "AA")


class TestStructureDataset:
    def test_mmcif_assembly(self, tmp_path, peptide, library, ccd_artifact) -> None:
        source = tmp_path / "sample.cif"
        write_structure(peptide("ALA", "GLY"), source, identity="assign", library=library)
        compressed = tmp_path / "sample.mmcif.gz"
        compressed.write_bytes(gzip.compress(source.read_bytes() + ASSEMBLY))
        structure, _ = read_structure(compressed, assembly="1", library=library)
        artifact = source.with_suffix(".safetensors")
        save_structure(structure, artifact)

        with patch.dict(os.environ, {"OFOLDX_CCD_ARTIFACT": str(ccd_artifact)}):
            deposited, _, _ = StructureDataset(compressed, _identity)[0]
            parsed, index, path = StructureDataset(compressed, _identity, assembly="1")[0]
        native, _, _ = StructureDataset(artifact, _identity)[0]

        assert len(deposited.system.instance_symbol) == 1
        assert len(parsed.system.instance_symbol) == 2
        assert parsed.digest() == native.digest()
        assert (index, path) == (0, str(compressed))

    def test_indexed_msa(self, tmp_path, artifact) -> None:
        directory = tmp_path / "msa" / "1"
        directory.mkdir(parents=True)
        (directory / "pairing.a3m").write_text(">query\nAG\n>UniRef100_P1_9606/\nGG\n")
        (directory / "non_pairing.a3m").write_text(">query\nAG\n")

        pools, _, _ = StructureDataset(artifact, _pools, msa_index={"AG": "1"}, msa_root=tmp_path / "msa")[0]

        assert pools["A"].unpaired_sequences == ("AG", "GG")

    @pytest.mark.parametrize("glob", [False, True], ids=["directory", "glob"])
    @pytest.mark.parametrize("native", [False, True], ids=["mmcif-only", "with-native"])
    def test_source_discovery(self, tmp_path: Path, glob: bool, native: bool) -> None:
        mmcif = ("first.cif.gz", "fourth.mmcif")
        artifacts = ("third.safetensors", "fifth.safetensors") if native else ()
        for name in (*mmcif, *artifacts, "second.pdb", "ignored.txt"):
            (tmp_path / name).touch()

        dataset = StructureDataset(tmp_path / "*" if glob else tmp_path, _identity)

        assert dataset.records == [str(tmp_path / name) for name in sorted(artifacts or mmcif)]

    @pytest.mark.parametrize("source", ["file", "manifest", "directory", "glob"])
    def test_refuses_pdb(self, tmp_path, manifest, source) -> None:
        structure = tmp_path / "sample.pdb"
        structure.touch()
        named = {"directory": tmp_path, "glob": tmp_path / "*"}.get(source, structure)

        with pytest.raises(InvalidRequestError, match="dataset_format") as error:
            StructureDataset(manifest({"structure": structure.name}) if source == "manifest" else named, _identity)

        assert str(named) in str(error.value)

    def test_error_context(self, artifact) -> None:
        def fail(_structure: Structure) -> None:
            raise ValueError("processor failed")

        with pytest.raises(ValueError, match="processor failed") as error:
            StructureDataset(artifact, fail)[0]

        assert error.value.__notes__ == [f"dataset index=0, structure={artifact}"]

    def test_epoch(self, artifact) -> None:
        def random(_structure: Structure, *, generator: np.random.Generator) -> float:
            return float(generator.random())

        dataset = StructureDataset(artifact, random, seed=1016)
        first = dataset[0][0]
        assert first == dataset[0][0]

        dataset.set_epoch(1)
        assert first != dataset[0][0]

        restored = StructureDataset(artifact, random, seed=1016)
        restored.load_state_dict(dataset.state_dict())
        assert restored[0][0] == dataset[0][0]
