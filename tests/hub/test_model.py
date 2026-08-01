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

import huggingface_hub
import pytest
import torch
from chanfig import Config
from safetensors.torch import save_file

from ofoldx.hub import (
    ResolvedRepository,
    hydrate_weights,
    load_model,
    load_model_state_dict,
    load_processor,
    load_registered_model,
    load_registered_processor,
    resolve_repository,
    save_model,
)


class _ExternalConfig:
    def __init__(self, vocab_size: int = 33, hidden_size: int = 960) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

    def to_dict(self) -> dict[str, int]:
        return {"vocab_size": self.vocab_size, "hidden_size": self.hidden_size}


class _NestedConfig(Config):
    size: int = 4


class _ParentConfig(Config):
    width: int = 3
    nested: _NestedConfig = _NestedConfig()
    external: _ExternalConfig = _ExternalConfig(vocab_size=72, hidden_size=2560)

    def __init__(self, *args, **kwargs):
        if args and isinstance(args[0], dict) and isinstance(args[0].get("external"), dict):
            first = dict(args[0])
            first["external"] = _ExternalConfig(**first["external"])
            args = (first, *args[1:])
        super().__init__(*args, **kwargs)

    def dict(self, flatten: bool = False):
        data = dict(super().dict(flatten))
        data["external"] = self.external.to_dict()
        return data


class _SubConfig(_ParentConfig):
    pass


class TestHydrateWeights:
    def test_hub_requires_commit(self, tmp_path):
        repository = ResolvedRepository(tmp_path, repository="example/model")

        with pytest.raises(ValueError, match="requires its immutable commit"):
            hydrate_weights(repository)

    def test_rejects_invalid_weight_paths(self, tmp_path):
        with pytest.raises(ValueError, match="subdirectory"):
            hydrate_weights(ResolvedRepository(tmp_path), subdirectory="../outside")
        (tmp_path / "model.safetensors").mkdir()
        with pytest.raises(ValueError, match="must contain exactly one"):
            hydrate_weights(ResolvedRepository(tmp_path))


class TestLoadModel:
    def test_metadata_only_hub_snapshot(self, tmp_path, monkeypatch, repository_model, repository_processor):
        repo_id = "example/model"
        commit = "0123456789abcdef0123456789abcdef01234567"
        remote = tmp_path / repo_id / commit
        save_model(remote, model=repository_model, processor=repository_processor)
        metadata = tmp_path / "metadata"
        metadata.mkdir()
        (metadata / "model.json").write_bytes((remote / "model.json").read_bytes())

        def snapshot_download(*, repo_id, revision, **kwargs):
            return str(tmp_path / repo_id / revision)

        monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
        model = type(repository_model)(repository_model.config)
        with torch.no_grad():
            model.weight.add_(7)

        restored = load_registered_model(ResolvedRepository(metadata, repo_id, commit), model)

        assert restored is model
        torch.testing.assert_close(restored.state_dict(), repository_model.state_dict())

    @pytest.mark.parametrize("offline", [False, True])
    def test_hub_shards(self, tmp_path, monkeypatch, repository_model, repository_processor, offline):
        snapshot = tmp_path / "models--example--model" / "snapshots" / ("a" * 40)
        save_model(snapshot, model=repository_model, processor=repository_processor, max_shard_size=16)

        def download(*, filename="", local_files_only=False, **kwargs):
            assert local_files_only is offline
            return str(snapshot / filename)

        monkeypatch.setattr("ofoldx.hub.HF_HUB_OFFLINE", False)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
        source = resolve_repository("example/model", local_files_only=offline, allow_patterns=("model.json",))

        restored = load_model(source)

        torch.testing.assert_close(restored.state_dict(), repository_model.state_dict())

    def test_referenced_weights(self, tmp_path, repository_model):
        class LinkedModel(type(repository_model)):
            def load_repository_state_dict(self, state_dict, *, token=None, cache_dir=None, local_files_only=False):
                assert local_files_only
                assert cache_dir == tmp_path
                super().load_repository_state_dict(state_dict)

        commit = "b" * 40
        snapshot = tmp_path / "models--example--model" / "snapshots" / commit
        snapshot.mkdir(parents=True)
        save_file(repository_model.state_dict(), snapshot / "model.safetensors")
        repository = ResolvedRepository(snapshot, "example/model", commit, local_files_only=True)
        restored = load_registered_model(repository, LinkedModel())
        torch.testing.assert_close(restored.state_dict(), repository_model.state_dict())

    def test_sharded_repository(self, tmp_path, repository_model, repository_processor):
        save_model(tmp_path, model=repository_model, processor=repository_processor, max_shard_size=16)

        restored = load_model(ResolvedRepository(tmp_path))

        assert type(restored) is type(repository_model)
        assert not restored.training
        torch.testing.assert_close(restored.state_dict(), repository_model.state_dict())

        index = tmp_path / "model.safetensors.index.json"
        renamed = index.rename(tmp_path / "checkpoint.safetensors.index.json")
        torch.testing.assert_close(load_model_state_dict(renamed), repository_model.state_dict())

    def test_incomplete_checkpoint(self, tmp_path, repository_model, repository_processor):
        save_model(tmp_path, model=repository_model, processor=repository_processor)
        save_file({}, tmp_path / "model.safetensors", metadata={"format": "pt"})

        with pytest.raises(RuntimeError):
            load_model(ResolvedRepository(tmp_path))

    def test_registered_load_respects_native_architecture(
        self, tmp_path, repository_model, repository_processor, register_model
    ):
        class OtherModel(type(repository_model)):
            pass

        register_model("test_other_load_architecture", model=OtherModel, processor=type(repository_processor))
        save_model(tmp_path, model=repository_model, processor=repository_processor)
        other = OtherModel(repository_model.config)
        with torch.no_grad():
            other.weight.add_(7)
        before = other.weight.detach().clone()

        with pytest.raises(TypeError, match="architecture 'test_repository' requires RepositoryModel"):
            load_registered_model(ResolvedRepository(tmp_path), other)

        torch.testing.assert_close(other.weight, before)
        assert other.training
        restored = load_registered_model(ResolvedRepository(tmp_path / "model.safetensors"), other)
        assert restored is other
        torch.testing.assert_close(restored.state_dict(), repository_model.state_dict())

    def test_default_device(self, tmp_path, repository_model, repository_processor):
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required to test reloading a model from another device")

        save_model(tmp_path, model=repository_model, processor=repository_processor)
        reference = torch.full((), 2, dtype=torch.float64)
        repository_model.register_buffer("reference", reference, persistent=False)
        repository_model.to(device="cuda")

        restored = load_registered_model(ResolvedRepository(tmp_path), repository_model)

        assert restored is repository_model
        assert not restored.training
        assert {(value.device.type, value.dtype) for value in restored.parameters()} == {("cpu", torch.float32)}
        torch.testing.assert_close(restored.get_buffer("reference"), reference)

    @pytest.mark.parametrize(
        ("placement", "error"),
        [
            pytest.param({"dtype": torch.int64}, TypeError, id="dtype"),
            pytest.param({"device": "invalid"}, RuntimeError, id="device"),
        ],
    )
    def test_invalid_placement(self, tmp_path, repository_model, repository_processor, placement, error):
        save_model(tmp_path, model=repository_model, processor=repository_processor)
        with torch.no_grad():
            repository_model.weight.add_(7)
        before = repository_model.weight.detach().clone()

        with pytest.raises(error):
            load_registered_model(ResolvedRepository(tmp_path), repository_model, **placement)

        torch.testing.assert_close(repository_model.weight, before)

    def test_loads_subclass_config(self, tmp_path, repository_model, repository_processor, register_model):
        class SubModel(type(repository_model)):
            config_class = _SubConfig

            def repository_config(self):
                return self.config.dict()

        register_model("test_subclass_config", model=SubModel, processor=type(repository_processor))
        model = SubModel(_SubConfig())
        save_model(tmp_path, model=model, processor=repository_processor)

        restored = load_model(ResolvedRepository(tmp_path))

        assert isinstance(restored.config, _SubConfig)
        assert isinstance(restored.config.nested, _NestedConfig)
        assert restored.config.nested.size == 4
        assert isinstance(restored.config.external, _ExternalConfig)
        assert restored.config.external.vocab_size == 72
        assert restored.config.external.hidden_size == 2560


class TestLoadModelStateDict:
    def test_missing_weights(self, tmp_path):
        with pytest.raises(ValueError, match="must contain exactly one"):
            load_model_state_dict(tmp_path)
        with pytest.raises(FileNotFoundError):
            load_model_state_dict(tmp_path / "model.safetensors")

    @pytest.mark.parametrize(
        ("metadata", "message"),
        [
            ({}, "weight_map must be a JSON object"),
            ({"weight_map": {"weight": 0}}, "weight_map values must be strings"),
        ],
    )
    def test_invalid_shard_metadata(self, tmp_path, metadata, message):
        index = tmp_path / "model.safetensors.index.json"
        index.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(TypeError, match=message):
            load_model_state_dict(index)

    def test_ambiguous_directory(self, tmp_path):
        single = tmp_path / "model.safetensors"
        index = tmp_path / "model.safetensors.index.json"
        shard = tmp_path / "model-00001-of-00001.safetensors"
        save_file({"weight": torch.tensor(1)}, single)
        save_file({"weight": torch.tensor(2)}, shard)
        index.write_text(json.dumps({"weight_map": {"weight": shard.name}}), encoding="utf-8")

        with pytest.raises(ValueError, match="must contain exactly one"):
            load_model_state_dict(tmp_path)

        assert load_model_state_dict(single)["weight"].item() == 1
        assert load_model_state_dict(index)["weight"].item() == 2


class TestLoadProcessor:
    @pytest.fixture
    def repository(self, tmp_path, repository_model, repository_processor):
        save_model(tmp_path, model=repository_model, processor=repository_processor)
        return ResolvedRepository(tmp_path)

    def test_saved_config(self, repository, repository_processor):
        restored = load_processor(repository)

        assert type(restored) is type(repository_processor)
        assert restored.config.scale == repository_processor.config.scale
        assert restored.dtype == repository_processor.dtype

    def test_registered_architecture(self, repository, repository_model, repository_processor, register_model):
        class OtherProcessor(type(repository_processor)):
            pass

        registration = register_model(
            "test_other_processor_architecture", model=type(repository_model), processor=OtherProcessor
        )

        with pytest.raises(TypeError, match="architecture 'test_repository' requires RepositoryProcessor"):
            load_registered_processor(repository, registration)

        (repository.path / "model.json").unlink()
        assert isinstance(load_registered_processor(repository, registration), OtherProcessor)

    def test_config_defaults(self, repository, repository_processor):
        metadata_path = repository.path / "processor.json"
        metadata_path.write_text(json.dumps({"dtype": "float16"}), encoding="utf-8")
        defaults = type(repository_processor.config)()

        restored = load_processor(repository)

        assert restored.config.scale == defaults.scale

    @pytest.mark.parametrize(
        ("metadata", "error", "message"),
        [
            ({}, TypeError, "dtype"),
            ({"dtype": "invalid"}, ValueError, "unsupported processor dtype"),
            ({"dtype": "long"}, ValueError, "unsupported processor dtype"),
            ({"dtype": "float16", "architecture": "test_repository"}, ValueError, "architecture"),
        ],
        ids=("missing-dtype", "unknown-dtype", "non-floating-dtype", "duplicate-architecture"),
    )
    def test_invalid_metadata(self, repository, metadata, error, message):
        (repository.path / "processor.json").write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(error, match=message):
            load_processor(repository)
