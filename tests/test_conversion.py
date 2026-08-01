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

import hashlib
import json
from os.path import relpath
from pathlib import Path

import pytest
from huggingface_hub.errors import HFValidationError

import ofoldx
from ofoldx.conversion import SourceCheckpoint, save_repository
from ofoldx.models.mpnn_packer import MpnnPackerConfig, MpnnPackerModel, MpnnPackerPipeline, MpnnPackerProcessor
from ofoldx.models.proteinmpnn import (
    ProteinMpnnConfig,
    ProteinMpnnDesignAndPackPipeline,
    ProteinMpnnModel,
    ProteinMpnnPipeline,
    ProteinMpnnProcessor,
)
from tests.pipelines.test_composite import PairConditionedPipeline, RepositoryPairComponent

CONVERTER = "ofoldx.models.proteinmpnn.convert.convert_proteinmpnn_checkpoint"


@pytest.fixture
def designer():
    model = ProteinMpnnModel(ProteinMpnnConfig(hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1))
    return ProteinMpnnPipeline(model=model, processor=ProteinMpnnProcessor())


@pytest.fixture
def export(tmp_path, repository_pipeline):
    def save(sources, **options):
        destination = tmp_path / "converted"
        save_repository(repository_pipeline, destination, sources=sources, converter=CONVERTER, **options)
        return destination

    return save


def recorded_files(source):
    return {entry["name"]: (entry["size"], entry["sha256"]) for entry in source["files"]}


def digests(files):
    return {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items()}


class TestSaveRepository:
    @pytest.mark.parametrize("sharded", [False, True], ids=("single", "sharded"))
    def test_source_record(self, tmp_path, export, sharded):
        source = tmp_path / "source"
        source.mkdir()
        if sharded:
            checkpoint = source / "model.safetensors.index.json"
            checkpoint.write_text(json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}))
            (source / "one.safetensors").write_bytes(b"one")
            (source / "two.safetensors").write_bytes(b"two")
        else:
            checkpoint = source / "weights.ckpt"
            checkpoint.write_bytes(b"original weights")
        destination = export(
            {"checkpoint": SourceCheckpoint(checkpoint, revision="source-commit")},
            options={"variant": "test-selected-variant"},
        )

        record = json.loads((destination / "conversion.json").read_text())
        assert record["license"] == "AGPL-3.0-or-later"
        assert record["options"]["variant"] == "test-selected-variant"
        assert record["sources"]["checkpoint"]["revision"] == "source-commit"
        assert recorded_files(record["sources"]["checkpoint"]) == digests(
            {path.name: path.read_bytes() for path in source.iterdir()}
        )
        actual = hashlib.sha256((destination / "model.json").read_bytes()).hexdigest()
        assert record["initial_artifacts"]["model.json"]["sha256"] == actual

    def test_reexport_inventories_current_workflow(self, tmp_path, repository_pipeline):
        destination = tmp_path / "converted"
        pair = RepositoryPairComponent(model=repository_pipeline.model, processor=repository_pipeline.processor)
        composite = PairConditionedPipeline(pair=pair)
        sources = {"checkpoint": None}
        save_repository(composite, destination, sources=sources, converter=CONVERTER)
        record = json.loads((destination / "conversion.json").read_text())
        assert set(record["initial_artifacts"]) == {
            "pair/model.json",
            "pair/model.safetensors",
            "pair/processor.json",
            "pipeline.json",
        }
        old_weights = (destination / "pair" / "model.safetensors").read_bytes()

        save_repository(repository_pipeline, destination, sources=sources, converter=CONVERTER)

        record = json.loads((destination / "conversion.json").read_text())
        assert set(record["initial_artifacts"]) == {
            "model.json",
            "model.safetensors",
            "pipeline.json",
            "processor.json",
        }
        assert (destination / "pair" / "model.safetensors").read_bytes() == old_weights

    def test_failed_upload_keeps_repository(self, tmp_path, export, repository_pipeline):
        destination = tmp_path / "converted"
        destination.mkdir()
        caller_license = destination / "license.md"
        caller_license.write_text("Caller AGPL notice\n")
        checkpoint = tmp_path / "source.ckpt"
        checkpoint.write_bytes(b"weights")

        with pytest.raises(HFValidationError):
            export({"checkpoint": checkpoint}, repo_id="invalid repository name")

        assert caller_license.read_text() == "Caller AGPL notice\n"
        assert (destination / "license-faq.md").is_file()
        assert (destination / "README.md").is_file()
        assert (destination / "conversion.json").is_file()
        assert isinstance(ofoldx.pipeline("fold", model=destination, backend="eager"), type(repository_pipeline))

    @pytest.mark.parametrize("reference_type", [str, Path, SourceCheckpoint])
    def test_missing_source(self, tmp_path, export, reference_type):
        reference = reference_type(relpath(tmp_path / "weights" / "missing.ckpt"))

        with pytest.raises(FileNotFoundError):
            export({"checkpoint": reference})

        assert not (tmp_path / "converted").exists()

    def test_missing_notice_keeps_export(self, tmp_path, export, repository_pipeline):
        destination = export({"checkpoint": None})
        manifest = (destination / "conversion.json").read_bytes()
        scale = repository_pipeline.processor.config.scale
        repository_pipeline.processor.config.scale = scale + 1

        source = SourceCheckpoint(license_files=(tmp_path / "missing-license",))
        with pytest.raises(FileNotFoundError):
            export({"checkpoint": source})

        assert ofoldx.AutoProcessor.from_pretrained(destination).config.scale == scale
        assert (destination / "conversion.json").read_bytes() == manifest

    @pytest.mark.parametrize("compound", [False, True], ids=("paired", "compound"))
    def test_reload(self, tmp_path, designer, compound):
        if compound:
            packer = MpnnPackerPipeline(
                model=MpnnPackerModel(MpnnPackerConfig(hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1)),
                processor=MpnnPackerProcessor(),
            )
            workflow = ProteinMpnnDesignAndPackPipeline(designer=designer, packer=packer)
        else:
            workflow = designer
        checkpoint = tmp_path / "original.pt"
        checkpoint.write_bytes(b"original")
        notice = tmp_path / "UPSTREAM-LICENSE"
        notice.write_text("Original upstream notice\n")
        destination = tmp_path / "converted"
        save_repository(
            workflow,
            destination,
            sources={"checkpoint": SourceCheckpoint(checkpoint, license_files=(notice,))},
            converter=CONVERTER,
        )

        loaded = ofoldx.pipeline("design", model=destination, backend="eager")

        assert type(loaded) is type(workflow)
        assert (destination / "licenses" / "checkpoint" / notice.name).read_text() == notice.read_text()
        if not compound:
            assert ofoldx.pipeline("score", model=destination, backend="eager").task == "score"

    def test_snapshot_shards(self, tmp_path, export):
        cache = tmp_path / "models--example--model"
        blobs = cache / "blobs"
        blobs.mkdir(parents=True)
        index = "model.safetensors.index.json"
        index_bytes = json.dumps(
            {"weight_map": {"a": "first.safetensors", "b": "first.safetensors", "c": "alias.safetensors"}}
        ).encode()
        (blobs / "index").write_bytes(index_bytes)
        revisions = {"one": b"first revision", "two": b"second revision"}
        sources = {}
        for revision, contents in revisions.items():
            snapshot = cache / "snapshots" / revision
            snapshot.mkdir(parents=True)
            (blobs / revision).write_bytes(contents)
            (snapshot / index).symlink_to("../../blobs/index")
            for name in ("first.safetensors", "alias.safetensors"):
                (snapshot / name).symlink_to(f"../../blobs/{revision}")
            sources[revision] = snapshot / index

        destination = export(sources)

        records = json.loads((destination / "conversion.json").read_text())["sources"]
        for revision, contents in revisions.items():
            assert records[revision]["reference"] == str(sources[revision])
            assert recorded_files(records[revision]) == digests(
                {index: index_bytes, "first.safetensors": contents, "alias.safetensors": contents}
            )

    @pytest.mark.parametrize("shard", ["../outside", "/outside", "nested/../../outside", "", "."])
    def test_invalid_shard_path(self, tmp_path, export, shard):
        index = tmp_path / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"weight": shard}}))

        with pytest.raises(ValueError, match="stay within the repository"):
            export({"checkpoint": index})

        assert not (tmp_path / "converted").exists()

    @pytest.mark.parametrize("broken_link", [False, True], ids=("missing", "broken-link"))
    def test_missing_shard(self, tmp_path, export, broken_link):
        source = tmp_path / "source"
        source.mkdir()
        shard = "weights.safetensors"
        if broken_link:
            (source / shard).symlink_to(tmp_path / "missing")
        index = source / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"weight": shard}}))

        with pytest.raises(FileNotFoundError):
            export({"checkpoint": index})

        assert not (tmp_path / "converted").exists()

    def test_directory_source(self, tmp_path, export):
        source = tmp_path / "source"
        (source / "nested").mkdir(parents=True)
        (source / ".git").mkdir()
        (source / "config.json").write_bytes(b"config")
        (source / "nested" / "weights").write_bytes(b"weights")
        (source / ".git" / "ignore").write_bytes(b"metadata")

        destination = export({"checkpoint": source})

        record = json.loads((destination / "conversion.json").read_text())["sources"]["checkpoint"]
        assert record["kind"] == "directory" and record["reference"] == str(source)
        assert recorded_files(record) == digests({"config.json": b"config", "nested/weights": b"weights"})

    @pytest.mark.parametrize("directory_link", [False, True], ids=("file-link", "directory-link"))
    def test_external_shard(self, tmp_path, export, directory_link):
        source = tmp_path / "source"
        source.mkdir()
        outside = tmp_path / "other_disk"
        outside.mkdir()
        payload = b"external shard"
        (outside / "weights.safetensors").write_bytes(payload)
        if directory_link:
            (source / "linked").symlink_to(outside, target_is_directory=True)
            name = "linked/weights.safetensors"
        else:
            (source / "weights.safetensors").symlink_to(outside / "weights.safetensors")
            name = "weights.safetensors"
        index = source / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"weight": name}}))

        destination = export({"checkpoint": index})

        record = json.loads((destination / "conversion.json").read_text())["sources"]["checkpoint"]
        assert recorded_files(record) == digests({index.name: index.read_bytes(), name: payload})
