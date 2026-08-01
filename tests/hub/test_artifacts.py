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

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
import torch
import yaml
from safetensors.torch import load_file

import ofoldx
from ofoldx import AutoModel, AutoProcessor
from ofoldx.errors import InvalidRequestError
from ofoldx.hub import save_model
from ofoldx.models.oinvfold import (
    OInvFoldPolymerConfig,
    OInvFoldPolymerModel,
    OInvFoldPolymerProcessor,
    OInvFoldPolymerProcessorConfig,
)
from tests.pipelines.repository import CompositeChildPipeline, RepositoryCompositePipeline


class TestSaveModel:
    @pytest.mark.parametrize("existing", [False, True])
    @pytest.mark.parametrize("mismatch", ["architecture", "modality"])
    def test_invalid_export_preserves_repository(
        self, tmp_path: Path, repository_model, repository_processor, existing: bool, mismatch: str
    ) -> None:
        destination = tmp_path / "repository"
        before = {}
        if existing:
            save_model(destination, model=repository_model, processor=repository_processor)
            (destination / "pipeline.json").write_text('{"pipeline": "existing-workflow"}\n', encoding="utf-8")
            before = {path.name: path.read_bytes() for path in destination.iterdir()}
        if mismatch == "architecture":
            model, processor = repository_model, repository_processor
            processor.config.architecture = "test_repository"
            error = pytest.raises(
                ValueError, match="Processor config must not contain repository architecture metadata"
            )
        else:
            model = OInvFoldPolymerModel(
                OInvFoldPolymerConfig(
                    modality="dna", hidden_size=16, num_encoder_blocks=1, num_virtual_atoms=2, decoder_hidden_size=32
                )
            )
            processor = OInvFoldPolymerProcessor(OInvFoldPolymerProcessorConfig(modality="rna"))
            error = pytest.raises(InvalidRequestError, match="value_invalid.*modality")

        with error:
            save_model(destination, model=model, processor=processor)

        if existing:
            assert {path.name: path.read_bytes() for path in destination.iterdir()} == before
        else:
            assert not destination.exists()

    @pytest.mark.parametrize(
        ("max_shard_size", "sharded"),
        [("5GB", False), (16, True)],
    )
    def test_save_model(
        self,
        tmp_path: Path,
        repository_model,
        repository_processor,
        max_shard_size: int | str,
        sharded: bool,
    ) -> None:
        save_model(
            tmp_path,
            model=repository_model,
            processor=repository_processor,
            max_shard_size=max_shard_size,
        )

        assert (tmp_path / "model.safetensors").is_file() == (not sharded)
        assert (tmp_path / "model.safetensors.index.json").is_file() == sharded
        assert json.loads((tmp_path / "model.json").read_text()) == {
            "architecture": "test_repository",
            "width": 3,
        }
        assert json.loads((tmp_path / "processor.json").read_text()) == {
            "dtype": "float16",
            "scale": 2,
        }
        assert yaml.safe_load((tmp_path / "meta.yaml").read_text()) == {
            "library": "ofoldx",
            "version": ofoldx.__version__,
            "architecture": "test_repository",
        }
        if not sharded:
            assert set(load_file(tmp_path / "model.safetensors")) == set(repository_model.state_dict())

    def test_processor_files(self, tmp_path: Path, repository_model, repository_processor, register_model) -> None:
        class AssetProcessor(type(repository_processor)):
            def save_files(self, directory: Path) -> None:
                directory.mkdir()
                (directory / "labels.txt").write_bytes(self.labels)

            def load_files(self, directory: Path) -> None:
                self.labels = (directory / "labels.txt").read_bytes()

        register_model("test_processor_files", model=type(repository_model), processor=AssetProcessor)
        processor = AssetProcessor()
        processor.labels = b"alpha beta"
        save_model(tmp_path, model=repository_model, processor=processor)
        restored = AutoProcessor.from_pretrained(tmp_path)
        assert restored.labels == processor.labels
        save_model(tmp_path, model=repository_model, processor=repository_processor)
        assert not (tmp_path / "processor_files" / "labels.txt").exists()

    def test_concurrent_saves(self, tmp_path: Path, repository_model, repository_processor) -> None:
        start = Barrier(2)

        def save(width: int, max_shard_size: int | str) -> None:
            model = type(repository_model)(type(repository_model.config)(width=width))
            processor = type(repository_processor)(type(repository_processor.config)(scale=width))
            start.wait(timeout=10)
            save_model(tmp_path, model=model, processor=processor, max_shard_size=max_shard_size)

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(save, 3, "5GB")
            second = executor.submit(save, 4, 16)
            first.result()
            second.result()

        model = AutoModel.from_pretrained(tmp_path)
        processor = AutoProcessor.from_pretrained(tmp_path)
        assert (model.config.width, processor.config.scale) in {(3, 3), (4, 4)}

    @pytest.mark.usefixtures("composite_pipelines")
    def test_replaces_composite(self, tmp_path: Path, repository_model, repository_processor) -> None:
        leaf = CompositeChildPipeline(model=repository_model, processor=repository_processor)
        nested = RepositoryCompositePipeline(root=leaf, child=leaf)
        RepositoryCompositePipeline(root=nested, child=leaf).save(tmp_path, max_shard_size=16)
        notes = tmp_path / "root" / "child" / "notes.txt"
        notes.write_text("Local notes\n", encoding="utf-8")
        backup = tmp_path / "backup" / "model.safetensors"
        backup.parent.mkdir()
        backup.write_bytes(b"unmanaged")

        save_model(tmp_path, model=repository_model, processor=repository_processor)

        assert AutoModel.from_pretrained(tmp_path).config == repository_model.config
        assert set(tmp_path.rglob("*.safetensors*")) == {tmp_path / "model.safetensors", backup}
        assert not list(tmp_path.rglob("pipeline.json"))
        assert notes.read_text(encoding="utf-8") == "Local notes\n"
        assert backup.read_bytes() == b"unmanaged"

    def test_preserves_reused_config(
        self, tmp_path: Path, repository_model, repository_processor, register_model
    ) -> None:
        class CachedConfigModel(type(repository_model)):
            def __init__(self, config=None) -> None:
                super().__init__(config)
                self.config_values = super().repository_config()

            def repository_config(self) -> dict[str, object]:
                return self.config_values

        register_model("test_cached_config", model=CachedConfigModel, processor=type(repository_processor))
        model = CachedConfigModel(repository_model.config)

        for directory in (tmp_path / "first", tmp_path / "second"):
            save_model(directory, model=model, processor=repository_processor)
            restored = AutoModel.from_pretrained(directory)
            assert type(restored) is CachedConfigModel
            assert restored.config == model.config

        assert model.repository_config() == dict(model.config)

    def test_invalid_metadata_preserves_repository(
        self, tmp_path: Path, repository_model, repository_processor
    ) -> None:
        destination = tmp_path / "repository"
        save_model(destination, model=repository_model, processor=repository_processor)
        (destination / "pipeline.json").write_text('{"pipeline": "existing-workflow"}\n', encoding="utf-8")
        before = {path.name: path.read_bytes() for path in destination.iterdir()}

        updated_config = type(repository_model.config)(width=repository_model.config.width + 1)
        updated_model = type(repository_model)(updated_config)
        invalid_processor = type(repository_processor)()
        invalid_processor.config.invalid_value = float("nan")

        with pytest.raises(ValueError, match="Out of range float values"):
            save_model(destination, model=updated_model, processor=invalid_processor)

        assert {path.name: path.read_bytes() for path in destination.iterdir()} == before
        assert AutoModel(destination).config == repository_model.config
        assert AutoProcessor(destination).config == repository_processor.config

    def test_publish_conflict_preserves_model(self, tmp_path: Path, repository_model, repository_processor) -> None:
        save_model(tmp_path, model=repository_model, processor=repository_processor)
        marker = tmp_path / "pipeline.json"
        marker.mkdir()
        note = marker / "note.txt"
        note.write_text("keep", encoding="utf-8")
        changed = type(repository_processor)(type(repository_processor.config)(scale=7))

        with pytest.raises(IsADirectoryError):
            save_model(tmp_path, model=repository_model, processor=changed)

        assert AutoProcessor(tmp_path).config == repository_processor.config
        assert AutoModel(tmp_path).config == repository_model.config
        assert note.read_text(encoding="utf-8") == "keep"

    def test_rejected_weights_preserve_repository(self, tmp_path: Path, repository_model, repository_processor) -> None:
        destination = tmp_path / "repository"
        save_model(destination, model=repository_model, processor=repository_processor, max_shard_size=16)
        (destination / "pipeline.json").write_text('{"pipeline": "existing-workflow"}\n', encoding="utf-8")
        backup = destination / "model.safetensors.backup"
        backup.write_bytes(b"keep")
        before = {path.name: path.read_bytes() for path in destination.iterdir()}
        assert "model.safetensors.index.json" in before

        updated_config = type(repository_model.config)(width=repository_model.config.width + 1)
        updated_model = type(repository_model)(updated_config)
        updated_model.bias = updated_model.weight

        with pytest.raises(RuntimeError, match="safetensors elided repository state-dict keys"):
            save_model(destination, model=updated_model, processor=repository_processor)

        assert {path.name: path.read_bytes() for path in destination.iterdir()} == before
        assert AutoModel(destination).config == repository_model.config
        assert AutoProcessor(destination).config == repository_processor.config

        save_model(destination, model=repository_model, processor=repository_processor)

        assert list(destination.glob("*.safetensors")) == [destination / "model.safetensors"]
        assert not (destination / "model.safetensors.index.json").exists()
        assert not (destination / "pipeline.json").exists()
        assert backup.read_bytes() == b"keep"
        assert AutoModel(destination).config == repository_model.config
        assert AutoProcessor(destination).config == repository_processor.config

    def test_packed_storage_views(self, tmp_path: Path, repository_model, repository_processor) -> None:
        packed = torch.arange(6, dtype=torch.float32)
        repository_model.weight = torch.nn.Parameter(packed[:3])
        repository_model.bias = torch.nn.Parameter(packed[3:])
        save_model(tmp_path, model=repository_model, processor=repository_processor)
        restored = AutoModel.from_pretrained(tmp_path)
        assert torch.equal(restored.weight, packed[:3])
        assert torch.equal(restored.bias, packed[3:])
