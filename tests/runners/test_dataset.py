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
from ofoldx.runners.dataset import InferenceDataset, StructureDataset, resolve_records


def _identity(structure: Structure) -> Structure:
    return structure


def _pools(structure: Structure, *, msa: Any) -> Any:
    return msa


@pytest.fixture
def artifact(tmp_path, peptide) -> Path:
    r"""A native artifact of chain A (ALA, GLY) and a ligand B."""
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
            ({"reference": "truth.cif"}, "unknown dataset record key"),
            ({"msa": [{}]}, "object for msa"),
            ({"metadata": []}, "object for metadata"),
            ({"target": {"instance_ids": ["A"]}}, "requires `path`"),
            ({"target": {"path": "target.safetensors", "instance_ids": [True]}}, "must be a list of strings"),
        ],
    )
    def test_schema(self, artifact, manifest, record, message) -> None:
        with pytest.raises(ValueError, match=message):
            StructureDataset(manifest({"structure": str(artifact), **record}), _identity)

    @pytest.mark.usefixtures("local_ccd")
    def test_fasta_complex(self, tmp_path):
        path = tmp_path / "sample.fasta"
        path.write_text(">first\nGA\n>second\nKA\n")
        case = InferenceDataset(path)[0]
        system = case.structure.system
        assert system.text("instance", system.instance_symbol).tolist() == ["first", "second"]
        assert not case.structure.coordinate_mask.any()

    def test_native_structure(self, artifact, manifest, peptide) -> None:
        metadata = {"source": {"assembly": "2", "repairs": ["water"]}}
        dataset = StructureDataset(manifest({"structure": artifact.name, "metadata": metadata}), _identity)
        value, index, path = dataset[0]

        assert dataset.records[index].metadata == metadata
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

        assert [row.structure_path for row in dataset.records] == [
            str(tmp_path / "native.safetensors"),
            str(tmp_path / "raw.mmcif.gz"),
        ]

    def test_bad_raw_target_reports_path(self, artifact, manifest) -> None:
        target = artifact.with_name("truth.cif")
        target.touch()
        source = manifest({"structure": artifact.name, "target": {"path": target.name}})

        with pytest.raises(ContradictionError, match="cif_syntax") as error:
            StructureDataset(source, _identity)[0]

        assert error.value.__notes__ == [
            f"dataset index=0, case={artifact.stem}, structure={artifact}, target={target}"
        ]

    def test_unlabelled_sample(self, artifact):
        (prepared, target), _, _ = StructureDataset(artifact, AlphaFold3Processor().prepare)[0]
        assert target is None
        assert prepared.context.structure.coordinates.shape[-1] == 3

    @pytest.mark.parametrize("explicit", [True, False], ids=["entity", "path"])
    def test_msa_record(self, tmp_path, artifact, manifest, explicit) -> None:
        (tmp_path / "chain.a3m").write_text(">query\nAG\n>hit\nAA\n")
        msa = {"path": "chain.a3m", "entity_id": "P"} if explicit else "chain.a3m"
        record = {"structure": artifact.name, "msa": msa}

        pools, _, _ = StructureDataset(manifest(record), _pools)[0]

        assert list(pools) == ["A"]
        assert pools["A"].unpaired_sequences == ("AG", "AA")

    @pytest.mark.parametrize(
        ("msa", "message"),
        [
            ({"path": "chain.a3m", "entity_id": "P", "typo": 1}, "unknown msa key"),
            ({"path": "chain.a3m"}, "nonempty string path and entity_id"),
            ({"path": "", "entity_id": "P"}, "nonempty string path and entity_id"),
            ({"path": "chain.a3m", "entity_id": ""}, "nonempty string path and entity_id"),
        ],
    )
    def test_rejects_invalid_msa_object(self, artifact, manifest, msa, message) -> None:
        with pytest.raises(ValueError, match=message):
            resolve_records(manifest({"structure": artifact.name, "msa": msa}))

    def test_inference_skips_target(self, artifact, manifest, peptide) -> None:
        source = manifest({"structure": artifact.name, "target": "missing.cif"})
        case = InferenceDataset(source)[0]
        assert case.structure.digest() == peptide("ALA", "GLY", ligands=("ACT",)).digest()
        with pytest.raises(FileNotFoundError, match="missing.cif"):
            StructureDataset(source, _identity)[0]

    def test_case_names(self, tmp_path) -> None:
        cases = tmp_path / "cases.json"
        rows = [{"structure": path} for path in ("sample_2.pdb", "sample.cif.gz", "sample.pdb.gz")]
        cases.write_text(json.dumps(rows), encoding="utf-8")
        assert [record.name for record in resolve_records(cases)] == ["sample_2", "sample", "sample_3"]
        cases.write_text(json.dumps([{"name": "x", **row} for row in rows]), encoding="utf-8")
        with pytest.raises(ValueError, match="unique"):
            resolve_records(cases)


class TestStructureDataset:
    def test_mmcif_assembly(self, tmp_path, peptide, library, ccd_artifact, assembly_categories) -> None:
        source = tmp_path / "sample.cif"
        write_structure(peptide("ALA", "GLY"), source, identity="assign", library=library)
        compressed = tmp_path / "sample.mmcif.gz"
        compressed.write_bytes(gzip.compress(source.read_bytes() + assembly_categories))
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
    @pytest.mark.parametrize("native", [False, True], ids=["raw", "with-native"])
    def test_source_discovery(self, tmp_path: Path, glob: bool, native: bool) -> None:
        raw = ("first.cif.gz", "fourth.mmcif", "second.pdb")
        artifacts = ("third.safetensors", "fifth.safetensors") if native else ()
        for name in (*raw, *artifacts, "ignored.txt"):
            (tmp_path / name).touch()

        dataset = StructureDataset(tmp_path / "*" if glob else tmp_path, _identity)

        assert [row.structure_path for row in dataset.records] == [
            str(tmp_path / name) for name in sorted(artifacts or raw)
        ]

    @pytest.mark.usefixtures("local_ccd")
    @pytest.mark.parametrize("compressed", [False, True], ids=["pdb", "pdb-gz"])
    def test_pdb_input(self, tmp_path, compressed) -> None:
        source = Path(__file__).resolve().parents[2] / "examples" / "data" / "tripeptide.pdb"
        path = tmp_path / ("sample.pdb.gz" if compressed else "sample.pdb")
        path.write_bytes(gzip.compress(source.read_bytes()) if compressed else source.read_bytes())

        value, _, _ = StructureDataset(path, _identity)[0]
        assert value.digest() == read_structure(source)[0].digest()

    def test_invalid_format(self, manifest) -> None:
        with pytest.raises(InvalidRequestError, match="dataset_format"):
            resolve_records(manifest({"structure": "sample.txt"}))

    def test_error_context(self, artifact) -> None:
        def fail(_structure: Structure) -> None:
            raise ValueError("processor failed")

        with pytest.raises(ValueError, match="processor failed") as error:
            StructureDataset(artifact, fail)[0]

        assert error.value.__notes__ == [f"dataset index=0, case={artifact.stem}, structure={artifact}"]

    def test_explicit_generator(self, artifact) -> None:
        generator = np.random.default_rng(18)
        dataset = StructureDataset(
            artifact,
            lambda structure, generator: generator.random(),
            processor_kwargs={"generator": generator},
            seed=1016,
        )
        assert [dataset[0][0], dataset[0][0]] == list(np.random.default_rng(18).random(2))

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
