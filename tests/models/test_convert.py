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

r"""Behavior of ofoldx.models.convert."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import HFValidationError

import ofoldx
from ofoldx.data.tokenization import TOKEN_INDEX, TOKENS
from ofoldx.models.convert import (
    ConvertConfig,
    canonical_word_embeddings,
    canonicalize_feature_projections,
    save_repository,
    source_vocabulary_projection,
)
from ofoldx.models.mpnn_packer import MpnnPackerConfig, MpnnPackerModel, MpnnPackerPipeline, MpnnPackerProcessor
from ofoldx.models.proteinmpnn import (
    ProteinMpnnConfig,
    ProteinMpnnDesignAndPackPipeline,
    ProteinMpnnModel,
    ProteinMpnnPipeline,
    ProteinMpnnProcessor,
)

SOURCE = tuple("ARNDCQEGHILKMFPSTWYVX")


class TestConvertConfig:
    def test_cli_parse(self):
        config = ConvertConfig()
        config.parse(
            args=[
                "--checkpoint_path",
                "/tmp/weights.pt",
                "--output_dir",
                "/tmp/out",
                "--private",
                "true",
            ]
        )
        assert config.checkpoint_path == "/tmp/weights.pt"
        assert config.output_dir == "/tmp/out"
        assert config.private is True


class TestCanonicalWordEmbeddings:
    @pytest.mark.parametrize("dim", [0, -1])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_residue_embeddings(self, dim, dtype):
        rows = torch.arange(len(SOURCE) * 3, dtype=dtype).reshape(-1, 3)
        (converted,) = canonical_word_embeddings(
            rows.movedim(0, dim), vocabulary=SOURCE, aliases={"OTHER": "X"}, dim=dim
        )
        canonical = converted.movedim(dim, 0)
        assert canonical.shape == (len(TOKENS), 3)
        torch.testing.assert_close(canonical[[TOKEN_INDEX[token] for token in SOURCE]], rows)
        torch.testing.assert_close(canonical[TOKEN_INDEX["B"]], (rows[SOURCE.index("D")] + rows[SOURCE.index("N")]) / 2)
        torch.testing.assert_close(canonical[TOKEN_INDEX["OTHER"]], rows[SOURCE.index("X")])

    def test_source_vocabulary_projection(self):
        source_index = {token: row for row, token in enumerate(SOURCE)}
        projection = source_vocabulary_projection(source_index, {"OTHER": "X"})
        assert projection.shape == (len(SOURCE), len(TOKENS))
        assert projection[source_index["A"], TOKEN_INDEX["A"]] == 1.0
        assert projection[source_index["X"], TOKEN_INDEX["OTHER"]] == 1.0
        assert projection[source_index["D"], TOKEN_INDEX["B"]] == 0.5
        assert projection[source_index["N"], TOKEN_INDEX["B"]] == 0.5
        assert projection[:, TOKEN_INDEX["<pad>"]].sum() == 0.0

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_canonicalize_feature_projections(self, dtype):
        source_index = {token: row for row, token in enumerate(SOURCE)}
        transform = source_vocabulary_projection(source_index, {"OTHER": "X"}).to(dtype=dtype)
        prefix_size = 3
        old_width = prefix_size + len(SOURCE)
        generator = torch.Generator().manual_seed(0)
        norm_weight = torch.randn(old_width, generator=generator, dtype=dtype)
        norm_bias = torch.randn(old_width, generator=generator, dtype=dtype)
        proj_weight = torch.randn(4, old_width, generator=generator, dtype=dtype)
        proj_bias = torch.randn(4, generator=generator, dtype=dtype)

        state = {
            "norm.weight": norm_weight.clone(),
            "norm.bias": norm_bias.clone(),
            "proj.weight": proj_weight.clone(),
            "proj.bias": proj_bias.clone(),
        }
        canonicalize_feature_projections(
            state,
            normalization="norm.",
            projections=("proj.",),
            target="proj.",
            feature_transform=transform,
        )

        prefix = torch.randn(2, prefix_size, generator=generator, dtype=dtype)
        canonical_tail = F.one_hot(torch.tensor([TOKEN_INDEX["B"], TOKEN_INDEX["OTHER"]]), len(TOKENS)).to(dtype)
        source_features = torch.cat((prefix, canonical_tail @ transform.T), dim=-1)
        expected = F.linear(
            F.layer_norm(source_features, (old_width,), norm_weight, norm_bias, eps=1e-5),
            proj_weight,
            proj_bias,
        )

        mean = (prefix.sum(dim=-1, keepdim=True) + (canonical_tail * state["proj.feature_sum"]).sum(-1, True)) / (
            state["proj.normalization_width"]
        )
        centered_prefix = prefix - mean
        centered_tail = canonical_tail - mean * state["proj.feature_origin"]
        tail_sq = (centered_tail * (centered_tail @ state["proj.feature_gram"])).sum(-1, keepdim=True)
        variance = (centered_prefix.square().sum(-1, keepdim=True) + tail_sq) / state["proj.normalization_width"]
        normalized = torch.cat((centered_prefix, centered_tail), dim=-1) * torch.rsqrt(variance + 1e-5)
        actual = F.linear(normalized, state["proj.weight"], state["proj.bias"])

        torch.testing.assert_close(actual, expected)


class TestSaveRepository:
    @pytest.mark.parametrize("compound", [False, True], ids=("model", "composite"))
    def test_reload_and_documents(self, tmp_path, compound):
        designer = ProteinMpnnPipeline(
            model=ProteinMpnnModel(ProteinMpnnConfig(hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1)),
            processor=ProteinMpnnProcessor(),
        )
        if compound:
            packer = MpnnPackerPipeline(
                model=MpnnPackerModel(MpnnPackerConfig(hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1)),
                processor=MpnnPackerProcessor(),
            )
            workflow = ProteinMpnnDesignAndPackPipeline(designer=designer, packer=packer)
        else:
            workflow = designer
        notice = tmp_path / "UPSTREAM-LICENSE"
        notice.write_text("Original upstream notice\n")
        destination = tmp_path / "converted"
        config = ConvertConfig(output_dir=str(destination))

        save_repository(workflow, config, license_files=(notice,))

        loaded = ofoldx.pipeline("design", model=destination, backend="eager")
        assert type(loaded) is type(workflow)
        assert (destination / "README.md").is_file()
        assert (destination / "license.md").is_file()
        assert (destination / "license-faq.md").is_file()
        assert not (destination / "conversion.json").exists()
        assert (destination / "licenses" / notice.name).read_text() == notice.read_text()
        if not compound:
            assert ofoldx.pipeline("score", model=destination, backend="eager").task == "score"

    @pytest.mark.parametrize("configured", [False, True], ids=["directory", "config"])
    def test_disabled_upload(self, tmp_path, repository_pipeline, configured):
        destination = tmp_path / "local"
        repo_id = "invalid repository name"
        if configured:
            output = ConvertConfig(output_dir=str(destination), repo_id=repo_id, push_to_hub=False)
            save_repository(repository_pipeline, output, family="proteinmpnn")
        else:
            save_repository(repository_pipeline, destination, family="proteinmpnn", repo_id=repo_id, push_to_hub=False)
        assert isinstance(ofoldx.pipeline("fold", model=destination, backend="eager"), type(repository_pipeline))

    def test_failed_upload_keeps_repository(self, tmp_path, repository_pipeline):
        destination = tmp_path / "converted"
        destination.mkdir()
        caller_license = destination / "license.md"
        caller_license.write_text("Caller AGPL notice\n")

        with pytest.raises(HFValidationError):
            save_repository(
                repository_pipeline,
                destination,
                family="proteinmpnn",
                repo_id="invalid repository name",
            )

        assert caller_license.read_text() == "Caller AGPL notice\n"
        assert (destination / "license-faq.md").is_file()
        assert (destination / "README.md").is_file()
        assert not (destination / "conversion.json").exists()
        assert isinstance(ofoldx.pipeline("fold", model=destination, backend="eager"), type(repository_pipeline))

    def test_missing_notice_keeps_existing_export(self, tmp_path, repository_pipeline):
        destination = tmp_path / "converted"
        save_repository(repository_pipeline, destination, family="proteinmpnn")
        scale = repository_pipeline.processor.config.scale
        repository_pipeline.processor.config.scale = scale + 1

        with pytest.raises(FileNotFoundError):
            save_repository(
                repository_pipeline,
                destination,
                family="proteinmpnn",
                license_files=(tmp_path / "missing-license",),
            )

        assert ofoldx.AutoProcessor.from_pretrained(destination).config.scale == scale
