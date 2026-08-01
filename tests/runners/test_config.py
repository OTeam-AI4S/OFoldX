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

from pathlib import Path

import pytest
import torch

from ofoldx.runners.config import DatasetConfig, EvalConfig, InferConfig, RunnerConfig

STRUCTURE = Path(__file__).resolve().parents[2] / "examples" / "data" / "tripeptide.pdb"


class TestDatasetConfig:
    def test_structure_options(self) -> None:
        with pytest.raises(ValueError, match="offline preparation"):
            DatasetConfig({"source": str(STRUCTURE), "structure": {"model": 1}})

    def test_processing(self) -> None:
        config = DatasetConfig({"processing": {"filter_by_occupancy": False}})

        assert not config.processing.filter_by_occupancy


class TestRunnerConfig:
    def test_merged_data(self) -> None:
        config = RunnerConfig({"model": {"architecture": "proteinmpnn"}})
        config.merge({"data": {"train": str(STRUCTURE)}})

        config.boot()

        assert isinstance(config.data.train, DatasetConfig)
        assert config.model.architecture == "proteinmpnn"
        assert config.data.train.source == str(STRUCTURE)
        with pytest.raises(ValueError, match="backend"):
            RunnerConfig({"model": {"architecture": "proteinmpnn"}, "backend": "unknown"})

    def test_compile_scope(self) -> None:
        config = RunnerConfig(
            {
                "model": {"architecture": "proteinmpnn"},
                "compile": {
                    "enabled": True,
                    "scope": "regions",
                    "fullgraph": True,
                    "dynamic": True,
                },
            }
        )

        assert config.compile.scope == "regions"
        with pytest.raises(ValueError, match="compile.scope"):
            RunnerConfig(
                {
                    "model": {"architecture": "proteinmpnn"},
                    "compile": {"scope": "blocks"},
                }
            )
        with pytest.raises(ValueError, match="compile.fullgraph"):
            RunnerConfig(
                {
                    "model": {"architecture": "proteinmpnn"},
                    "compile": {
                        "enabled": True,
                        "scope": "regions",
                        "dynamic": True,
                    },
                }
            )


class TestInferConfig:
    def test_seed_round_trip(self, tmp_path: Path) -> None:
        config = RunnerConfig(infer={"seeds": [11, 0], "pipeline": "local"})
        path = tmp_path / "runner.yaml"
        config.yaml(path)
        restored = RunnerConfig().parse(["--config", str(path)], default_config="config")

        assert config.infer.seeds == restored.infer.seeds == (11, 0)

    @pytest.mark.parametrize("seeds", [(-1,), (11, 11), (True, False), "123", ("7", ",", "1", "1")])
    def test_invalid_seeds(self, seeds) -> None:
        with pytest.raises(ValueError, match="distinct nonnegative integers"):
            InferConfig(seeds=seeds)

    @pytest.mark.parametrize("seed", [False, 1.9], ids=["bool", "float"])
    def test_invalid_single_seed(self, seed) -> None:
        with pytest.raises(ValueError, match="nonnegative integers"):
            InferConfig(options={"seed": seed})

    @pytest.mark.parametrize(
        ("seeds", "options"),
        [
            ([0], {"seed": 0}),
            ([0], {"generator": torch.Generator()}),
            ([], {"seed": 0, "generator": torch.Generator()}),
        ],
        ids=["list-single", "list-generator", "single-generator"],
    )
    def test_conflicting_random_sources(self, seeds, options) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):
            InferConfig(seeds=seeds, options=options)


class TestEvalConfig:
    def test_metric_parsing(self) -> None:
        cfg = EvalConfig(metrics="lddt, ilddt, tm_score, lddt")
        assert cfg.metrics == ("lddt", "interchain_lddt", "tm_score")
        all_cfg = EvalConfig(metrics="all")
        assert {"lddt", "tm_score", "dockq", "ligand_rmsd", "sequence_recovery"} <= set(all_cfg.metrics)

    @pytest.mark.parametrize("metrics", ["not_a_metric", ["a", "l", "l"]], ids=["unknown", "characters"])
    def test_invalid_metric(self, metrics) -> None:
        with pytest.raises(ValueError, match="unsupported metric"):
            EvalConfig(metrics=metrics)
