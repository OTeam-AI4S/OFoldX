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

r"""Behavior of ofoldx.runners.runner."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ofoldx import pipeline, save_model
from ofoldx.data.molecular import MolecularSystem, MonomerType
from ofoldx.data.structure import Structure
from ofoldx.data.tokenization import TOKEN_INDEX, TOKENS, TokenLayout
from ofoldx.errors import UnsupportedError
from ofoldx.io import save_structure, write_structure
from ofoldx.models.proteinmpnn import (
    ProteinMpnnConfig,
    ProteinMpnnModel,
    ProteinMpnnProcessor,
    ProteinMpnnScorePipeline,
)
from ofoldx.models.registry import MODELS
from ofoldx.models.targets import SequenceTarget
from ofoldx.pipelines import PIPELINES, ComponentSpec, CompositePipeline, FoldPipeline
from ofoldx.provenance import Basis, Resolution, state
from ofoldx.results import FoldPrediction, FoldResult, Score
from ofoldx.runners import Runner, RunnerConfig
from ofoldx.runners.infer import InferenceRecord
from tests.pipelines.repository import RepositoryModel, RepositoryProcessor
from tests.runners.pipelines import MockCompositeFoldPipeline, MockFoldPipeline


@pytest.fixture
def score_pipeline() -> ProteinMpnnScorePipeline:
    model = ProteinMpnnModel(ProteinMpnnConfig(hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1))
    return ProteinMpnnScorePipeline(model=model, processor=ProteinMpnnProcessor.from_model(model))


@pytest.fixture
def make_runner(tmp_path: Path):
    counter = 0

    def build(*, cropper=None, architecture: str = "proteinmpnn", **values: Any) -> Runner:
        nonlocal counter
        counter += 1
        has_infer_pipeline = isinstance(values.get("infer"), dict) and "pipeline" in values["infer"]
        default_model = (
            {}
            if has_infer_pipeline
            else {
                "architecture": architecture,
                "hidden_size": 8,
                "num_encoder_blocks": 1,
                "num_decoder_blocks": 1,
                "num_neighbors": 2,
                "dropout": 0.0,
            }
        )
        config: dict[str, Any] = {
            "stack": "torch",
            "device": "cpu",
            "model": default_model,
            "data": {},
            "logging": {"enabled": False},
            "tensorboard": {"enabled": False},
            "ckpt": {"enabled": False, "backend": "file"},
            "workspace": {"root": str(tmp_path / f"ws_{counter}")},
        }
        if not has_infer_pipeline:
            config["steps"] = 1
            config["optim"] = {"type": "adamw"}
        config.update(values)
        return Runner(config, cropper=cropper)

    return build


def _first_token(structure, layout: TokenLayout, *, required, generator) -> np.ndarray:
    del structure, required, generator
    keep = np.zeros(len(layout.token_component), dtype=bool)
    keep[0] = True
    return keep


def _consume_inference(rank: int, config: dict[str, Any]) -> None:
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    torch.set_num_threads(1)
    MODELS.register("test_repository", model=RepositoryModel, processor=RepositoryProcessor)
    PIPELINES.register("test_mock_fold", pipeline=MockFoldPipeline)
    runner = Runner(config)
    try:
        for _ in runner.infer(stream=True):
            pass
    finally:
        runner.close()


class TestRunner:
    @pytest.mark.usefixtures("local_ccd")
    def test_resume_seed_exports(self, tmp_path, trunk_repo, artifact, make_runner, monkeypatch):
        output = tmp_path / "predictions"
        options = {"pipeline": str(trunk_repo), "output": str(output), "seeds": [7, 9]}
        pending = {7}
        original = MockFoldPipeline.fold

        def predict(self, structure, *, seed):
            if seed not in pending:
                raise RuntimeError(f"unexpected seed {seed}")
            pending.remove(seed)
            result = original(self, structure, seed=seed)
            if seed == 9:
                result.predictions[0].scores.clear()
            result.predictions[0].scores["ptm"] = Score(seed / 10, preferred="higher")
            return result

        monkeypatch.setattr(MockFoldPipeline, "fold", predict)

        def run():
            runner = make_runner(infer=options, data={"infer": str(artifact)}, optim=None, training=False)
            try:
                return runner.infer()[0]
            finally:
                runner.close()

        with pytest.raises(RuntimeError, match="unexpected seed 9"):
            run()
        pending.add(9)
        resumed = run()
        assert [item.seed for item in resumed.predictions] == ["7", "9"]
        assert [item.ranking_score for item in resumed.predictions] == [0.7, 0.9]
        assert not resumed.results and not pending
        (output / resumed.predictions[0].prediction_path).write_bytes(b"incomplete")
        pending.add(7)
        assert run().predictions == resumed.predictions
        assert not pending
        options["resume"] = False
        pending.update((7, 9))
        assert run().predictions == resumed.predictions
        assert not pending

    def test_exports_native_repository(self, tmp_path: Path, artifact: Path, peptide, make_runner) -> None:
        runner = make_runner(data={"train": str(artifact)}, seed=1016)
        try:
            structure = peptide("ALA", "GLY", "LYS")
            model = runner.unwrap(runner.model)
            processor = ProteinMpnnProcessor(
                runner.processor.config, device=runner.device, dtype=runner.processor.dtype
            )
            reference = ProteinMpnnScorePipeline(model=model.eval(), processor=processor)
            metric = "global_sequence_nll"
            before = reference(structure, seed=1013).scores[metric].value

            runner.train()
            model.eval()
            expected = reference(structure, seed=1013).scores[metric].value
            assert expected != pytest.approx(before)

            repository = tmp_path / "native"
            save_model(repository, model=model.to("cpu"), processor=runner.processor)
            loaded = pipeline("score", model=repository, device=runner.device)
            assert loaded(structure, seed=1013).scores[metric].value == pytest.approx(expected)
        finally:
            runner.close()

    def test_live_train_and_infer(self, artifact: Path, peptide, make_runner) -> None:
        structure = peptide("ALA", "GLY", "LYS")
        runner = make_runner(
            seed=1016,
            optim={"type": "adamw", "lr": 1e-2},
            data={"train": str(artifact), "infer": str(artifact)},
            infer={"task": "score"},
        )
        try:
            assert runner.evaluate_splits == []
            assert runner.infer_splits == ["infer"]
            before = runner.infer()[0].results[1016].scores["global_sequence_nll"].value
            runner.train()
            records = runner.infer()
            assert isinstance(records[0], InferenceRecord)
            after = records[0].results[1016].scores["global_sequence_nll"].value
            assert after != pytest.approx(before)

            direct = ProteinMpnnScorePipeline(
                model=runner.unwrap(runner.model).eval(),
                processor=runner.processor,
            )
            assert after == pytest.approx(direct(structure, seed=1016).scores["global_sequence_nll"].value)
        finally:
            runner.close()

    def test_loss_without_task(self, tmp_path: Path, artifact: Path, make_runner, score_pipeline) -> None:
        repo = tmp_path / "model"
        save_model(repo, model=score_pipeline.model, processor=score_pipeline.processor)
        runner = make_runner(training=False, infer={"pipeline": str(repo)}, data={"val": str(artifact)})
        try:
            assert np.isfinite(runner.evaluate()["val"].loss)
        finally:
            runner.close()

    @pytest.mark.parametrize("objective", [False, True], ids=["metrics", "metrics-and-loss"])
    @pytest.mark.usefixtures("local_ccd")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_saved_task(
        self,
        tmp_path: Path,
        artifact: Path,
        make_runner,
        omit_tokens,
        score_pipeline,
        objective: bool,
        dtype: torch.dtype,
    ) -> None:
        source = tmp_path / "score"
        score_pipeline.save(source)
        options = {
            "training": False,
            "data": {"val": str(artifact)},
            "eval": {"objective": objective, "metrics": ["sequence_recovery"]},
        }
        runner = make_runner(**options, infer={"pipeline": str(source)})
        try:
            with pytest.raises(ValueError, match="ScoreResult"):
                runner.evaluate()
        finally:
            runner.close()

        runner = make_runner(
            **options,
            infer={
                "pipeline": str(source),
                "task": "design",
                "dtype": str(dtype).removeprefix("torch."),
                "options": {"global_omit_tokens": omit_tokens},
            },
        )
        try:
            assert next(runner.pipeline.model.parameters()).dtype == runner.pipeline.processor.dtype == dtype
            result = runner.evaluate()["val"]
            assert 0 <= result.sequence_recovery <= 1
            assert ("loss" in result) is objective
        finally:
            runner.close()

    def test_lazy_composite(self, tmp_path: Path, artifact: Path, make_runner, register_pipeline) -> None:
        class LazyComposite(MockCompositeFoldPipeline):
            @property
            def components(self):
                raise AssertionError("eagerly accessed lazy components")

            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                instance = object.__new__(cls)
                CompositePipeline.__init__(instance, {})
                return instance

        register_pipeline("test_lazy_composite", pipeline=LazyComposite)
        (tmp_path / "pipeline.json").write_text(json.dumps({"pipeline": "test_lazy_composite", "components": {}}))
        runner = make_runner(training=False, data={"infer": str(artifact)}, infer={"pipeline": str(tmp_path)})
        try:
            assert isinstance(runner.pipeline, LazyComposite)
            assert len(runner.model) == 0
        finally:
            runner.close()

    def test_custom_pipeline_loader(
        self, tmp_path: Path, artifact: Path, make_runner, register_pipeline, repository_model, repository_processor
    ) -> None:
        class Custom(MockFoldPipeline):
            task = "test_loader"

            @classmethod
            def from_pretrained(
                cls, pretrained_model_name_or_path, *, token=None, device=None, dtype=None, backend=None
            ):
                workflow = super().from_pretrained(
                    pretrained_model_name_or_path, token=token, device=device, dtype=dtype, backend=backend
                )
                workflow.processor.config.scale = 7
                return workflow

        register_pipeline("test_custom_loader", pipeline=Custom, default=True)
        repo = tmp_path / "model"
        save_model(repo, model=repository_model, processor=repository_processor)
        runner = make_runner(
            training=False, data={"infer": str(artifact)}, infer={"pipeline": str(repo), "task": Custom.task}
        )
        try:
            assert runner.pipeline.processor.config.scale == 7
        finally:
            runner.close()

    @pytest.mark.parametrize(
        ("model", "message"),
        [
            ({"architecture": "proteinmpnn"}, "model.architecture"),
            ({"pretrained": "./other"}, "model.pretrained"),
            ({"revision": "other"}, "model.revision"),
        ],
        ids=["architecture", "repository", "revision"],
    )
    def test_conflicting_sources(self, trunk_repo: Path, artifact: Path, make_runner, model, message) -> None:
        infer = {"pipeline": str(trunk_repo)}
        if "revision" in model:
            infer["revision"] = "main"
        with pytest.raises(ValueError, match=message):
            make_runner(training=False, data={"infer": str(artifact)}, model=model, infer=infer)

    @pytest.mark.parametrize("corrupt", ["templates", "structure"])
    def test_incomplete_input(
        self, tmp_path: Path, artifact: Path, trunk_repo: Path, manifest, make_runner, corrupt: str
    ) -> None:
        (tmp_path / "bad.safetensors").write_bytes(b"broken")
        bad = {"name": "bad", "structure": artifact.name}
        bad[corrupt] = "bad.safetensors"
        cases = manifest(bad, {"name": "good", "structure": artifact.name})
        report = tmp_path / "evaluation.json"
        runner = make_runner(
            training=False,
            infer={"pipeline": str(trunk_repo), "allow_incomplete": True},
            data={"val": str(cases), "infer": str(cases)},
            eval={"metrics": ["lddt"], "objective": False, "output": str(report)},
        )
        try:
            failed, good = runner.infer()
            assert not failed.results and good.results
            runner.evaluate()
        finally:
            runner.close()
        split = json.loads(report.read_text())["splits"]["val"]
        assert split["summary"]["top1"]["lddt"] == {"mean": 1.0, "n_scored": 1, "n_cases": 2}
        assert "native_corrupt" in failed.failures[0].error
        assert split["cases"][0]["error"] == failed.failures[0].error
        assert split["cases"][0]["top1"] == split["cases"][0]["best"] == {"lddt": None}

    @pytest.mark.parametrize(("seed", "expected"), [(None, 13), (0, 0)], ids=["inherit", "zero"])
    def test_inference_seed(self, seed, expected, artifact: Path, trunk_repo: Path, make_runner) -> None:
        runner = make_runner(
            training=False,
            seed=13,
            infer={"pipeline": str(trunk_repo), "seeds": None, "options": {"seed": seed, "generator": None}},
            data={"infer": str(artifact)},
        )
        try:
            record = runner.infer()[0]
        finally:
            runner.close()
        assert list(record.results) == [expected]
        score = record.results[expected].predictions[0].scores["ranking_score"]
        assert score.value == pytest.approx(0.9 + 0.001 * expected)

    @pytest.mark.parametrize("config_type", [dict, RunnerConfig], ids=["mapping", "config"])
    def test_generator_stream(self, artifact: Path, trunk_repo: Path, tmp_path, config_type, monkeypatch) -> None:
        def sample(self, structure, *, generator):
            return torch.rand((), generator=generator)

        monkeypatch.setattr(MockFoldPipeline, "fold", sample)
        stream = torch.Generator().manual_seed(31)
        config = config_type(
            stack="torch",
            device="cpu",
            training=False,
            logging={"enabled": False},
            workspace={"root": str(tmp_path / "ws")},
            infer={"pipeline": str(trunk_repo), "options": {"generator": stream}},
            data={"infer": str(artifact)},
        )
        runner = Runner(config)
        try:
            draws = [runner.infer()[0].results[None] for _ in range(2)]
        finally:
            runner.close()
        draws.append(torch.rand((), generator=stream))
        torch.testing.assert_close(torch.stack(draws), torch.rand(3, generator=torch.Generator().manual_seed(31)))
        # The saved settings can construct a fresh Runner without the caller's stream.
        Runner(runner.config).close()
        assert config["infer"]["options"]["generator"] is stream

    def test_unsupported_seeds(self, tmp_path: Path, artifact: Path, repository_pipeline, make_runner) -> None:
        repository = tmp_path / "unseeded"
        repository_pipeline.save(repository)
        runner = make_runner(
            training=False,
            infer={"pipeline": str(repository), "seeds": [13, 71]},
            data={"infer": str(artifact)},
        )
        try:
            with pytest.raises(ValueError, match="does not accept.*seed"):
                runner.infer()
        finally:
            runner.close()

    @pytest.mark.parametrize("failed_sample", [0, 1], ids=["first", "second"])
    def test_candidate_write_failure(
        self, tmp_path: Path, artifact: Path, trunk_repo: Path, make_runner, monkeypatch, failed_sample: int
    ) -> None:
        def write(structure, path, **kwargs):
            if path.name == f"13-{failed_sample}.cif":
                raise UnsupportedError("write_identifier_unfit")
            return write_structure(structure, path, **kwargs)

        monkeypatch.setattr("ofoldx.runners.infer.write_structure", write)
        output = tmp_path / "out"
        runner = make_runner(
            training=False,
            data={"infer": str(artifact)},
            infer={
                "pipeline": str(trunk_repo),
                "seeds": [13],
                "options": {"num_samples": 2},
                "allow_incomplete": True,
                "output": str(output),
            },
        )
        try:
            record = runner.infer()[0]
        finally:
            runner.close()
        rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
        assert [row["sample"] for row in rows] == [str(1 - failed_sample)]
        assert all((output / row["prediction_path"]).is_file() for row in rows)
        failure = json.loads((output / "inference-failures.jsonl").read_text())
        assert failure == record.failures[0].to_dict()
        assert (failure["case_id"], failure["seed"], failure["sample"]) == (artifact.stem, 13, failed_sample)
        assert "write_identifier_unfit" in failure["error"]

        report = tmp_path / "metrics.json"
        evaluation = make_runner(
            training=False,
            data={"val": str(artifact)},
            infer={"allow_incomplete": True},
            eval={"metrics": ["lddt"], "predictions": str(output), "output": str(report)},
        )
        try:
            evaluation.evaluate()
        finally:
            evaluation.close()
        summary = json.loads(report.read_text())["splits"]["val"]["summary"]
        assert summary["top1"]["lddt"]["n_scored"] == int(failed_sample != 0)
        assert summary["best"]["lddt"]["n_scored"] == 1

    def test_templates_require_support(self, tmp_path: Path, artifact: Path, trunk_repo: Path, make_runner) -> None:
        cases_path = tmp_path / "cases.json"
        cases_path.write_text(json.dumps([{"name": "case-1", "structure": artifact.name}]), encoding="utf-8")
        runner = make_runner(
            infer={"pipeline": str(trunk_repo)},
            data={"infer": str(cases_path)},
        )
        try:
            case = runner.datasets["infer"][0]
            with pytest.raises(ValueError, match="template-capable folding pipeline"):
                runner.infer_step(
                    [
                        type(case)(
                            index=case.index,
                            name=case.name,
                            structure_path=case.structure_path,
                            structure=case.structure,
                            templates=(object(),),  # type: ignore[arg-type]
                        )
                    ]
                )
        finally:
            runner.close()

    @pytest.mark.usefixtures("local_ccd")
    @pytest.mark.parametrize("suffix", ["json", "jsonl"])
    def test_shared_manifest(
        self, tmp_path: Path, artifact: Path, peptide, make_runner, omit_tokens: list[str], suffix: str
    ) -> None:
        truth = peptide("GLY", "LYS", "ALA")
        reference = tmp_path / "truth.safetensors"
        save_structure(truth, reference)
        cases = tmp_path / f"cases.{suffix}"
        case = {"name": "case-1", "structure": artifact.name}
        if suffix == "json":
            cases.write_text(json.dumps([{**case, "target": reference.name}]), encoding="utf-8")
        else:
            cases.write_text(json.dumps({**case, "target": {"path": reference.name}}) + "\n", encoding="utf-8")
        output = tmp_path / "report.json"
        runner = make_runner(
            seed=1016,
            data={split: str(cases) for split in ("train", "val", "infer")},
            infer={"task": "design", "options": {"global_omit_tokens": omit_tokens}},
            eval={"metrics": ["sequence_recovery"], "output": str(output)},
        )
        try:
            expected_tokens = [TOKEN_INDEX["G"], TOKEN_INDEX["K"], TOKEN_INDEX["A"]]
            for split in ("train", "val"):
                (_, target), _, _ = runner.datasets[split][0]
                assert target.tokens[0].tolist() == expected_tokens
            assert runner.infer()[0].case_id == "case-1"
            runner.evaluate()
            report = json.loads(output.read_text(encoding="utf-8"))["splits"]["val"]
            assert np.isfinite(report["summary"]["objective"]["loss"])
            assert report["summary"]["top1"]["sequence_recovery"]["n_scored"] == 1
            assert report["cases"][0]["case_id"] == "case-1"
            assert report["cases"][0]["reference_path"] == str(reference)
        finally:
            runner.close()

    @pytest.mark.usefixtures("local_ccd")
    def test_periodic_step_evaluation(
        self, tmp_path: Path, artifact: Path, peptide, manifest, make_runner, omit_tokens: list[str]
    ) -> None:
        val_records = []
        for idx, seq in enumerate((("ALA", "GLY", "SER"), ("GLY", "SER", "LYS"), ("SER", "LYS", "ALA"))):
            path = tmp_path / f"val_{idx}.safetensors"
            save_structure(peptide(*seq), path)
            val_records.append({"structure": path.name})
        val_manifest = manifest(*val_records, name="val_cases.jsonl")

        report_path = tmp_path / "periodic_eval.json"
        ws_dir = tmp_path / "ws_periodic"
        runner = make_runner(
            seed=1016,
            steps=2,
            optim={"type": "adamw", "lr": 1.0e-3},
            data={"train": str(artifact), "val": str(val_manifest)},
            dataloader={"batch_size": 1},
            evaluation={"interval": 1, "steps": 1},
            infer={"options": {"global_omit_tokens": omit_tokens}},
            eval={"metrics": ["sequence_recovery"], "output": str(report_path)},
            score={"split": "val", "metric": "sequence_recovery", "mode": "max"},
            workspace={"dir": str(ws_dir)},
        )
        try:
            results = runner.train()
            for step in (1, 2):
                assert "loss" in results[step]["val"]
                assert 0.0 <= float(results[step]["val"]["sequence_recovery"]) <= 1.0

            report = json.loads(report_path.read_text(encoding="utf-8"))["splits"]["val"]
            assert report["n_cases"] == 1
            assert "loss" in report["summary"]["objective"]
            best_payload = json.loads((ws_dir / "best.json").read_text(encoding="utf-8"))
            assert "sequence_recovery" in best_payload["val"]
        finally:
            runner.close()

    @pytest.mark.usefixtures("local_ccd")
    @pytest.mark.parametrize("enabled", [False, True], ids=["online", "ema"])
    def test_ema_evaluation_preference(self, tmp_path: Path, peptide, make_runner, enabled: bool) -> None:
        case_path = tmp_path / "case.safetensors"
        save_structure(peptide("ALA", "ALA", "ALA", "ALA"), case_path)

        runner = make_runner(
            seed=1016,
            steps=None,
            epochs=1,
            ema={"enabled": enabled, "decay": 0.9},
            optim={"type": "adamw", "lr": 0.0},
            data={"train": str(case_path), "val": str(case_path)},
            eval={"metrics": ["sequence_recovery"]},
        )
        try:
            projection = runner.unwrap(runner.model).output_projection
            with torch.no_grad():
                projection.weight.zero_()
                projection.bias.fill_(-100.0)
                projection.bias[TOKEN_INDEX["A"]] = 100.0
                runner.update_ema()
                projection.bias[TOKEN_INDEX["A"]] = -100.0
                projection.bias[TOKEN_INDEX["G"]] = 100.0

            results = runner.train()
            assert results[0]["val"]["sequence_recovery"] == (1.0 if enabled else 0.0)
        finally:
            runner.close()

    def test_ema_includes_step_updates(self, artifact: Path, make_runner, monkeypatch) -> None:
        @torch.no_grad()
        def update(model, success):
            if success:
                model.output_projection.bias.add_(1)

        registration = MODELS["proteinmpnn"]
        training = registration.training._replace(after_optimizer_step=update)
        monkeypatch.setitem(MODELS, "proteinmpnn", registration._replace(training=training))
        runner = make_runner(data={"train": str(artifact)}, optim={"type": "adamw", "lr": 0.0}, ema={"enabled": True})
        try:
            bias = runner.unwrap(runner.model).output_projection.bias
            expected = bias.detach() + 1
            runner.train()
            torch.testing.assert_close(runner.ema.module.output_projection.bias, expected)
            runner.update_ema()
            torch.testing.assert_close(bias, expected)
        finally:
            runner.close()

    def test_forward_arguments(self, artifact: Path, make_runner) -> None:
        runner = make_runner(data={"train": str(artifact)}, forward={"coordinate_noise": 0.1})
        try:
            batch = runner.collate_fn([runner.datasets["train"][0]])
            assert batch["input"]["coordinate_noise"] == 0.1
        finally:
            runner.close()

    @pytest.mark.usefixtures("local_ccd")
    def test_writes_ensemble(
        self, artifact: Path, tmp_path: Path, make_runner, mock_fold_pipeline: MockFoldPipeline, register_pipeline
    ) -> None:
        class EnsembleFold(CompositePipeline, FoldPipeline):
            component_layout = (ComponentSpec("first", "first"), ComponentSpec("second", "second"))

            def __init__(self, *, first: MockFoldPipeline, second: MockFoldPipeline) -> None:
                super().__init__({"first": first, "second": second})

            def prediction_count(self, num_samples: int) -> int:
                return num_samples * len(self.component_layout)

            def prepare(self, structure: Structure) -> Structure:
                return structure

            def forward(self, prepared: Structure, *, num_samples: int = 1, seed: int = 0) -> FoldResult:
                predictions = tuple(
                    prediction
                    for child in self.components.values()
                    for prediction in child(prepared, num_samples=num_samples, seed=seed).predictions
                )
                return FoldResult(predictions=predictions)

            def postprocess(self, prepared: Structure, output: FoldResult) -> FoldResult:
                del prepared
                return output

            def fold(self, structure: Structure, *, num_samples: int = 1, seed: int = 0) -> FoldResult:
                return self.postprocess(
                    structure, self.forward(self.prepare(structure), num_samples=num_samples, seed=seed)
                )

        register_pipeline("test_ensemble_fold", pipeline=EnsembleFold)
        repository = tmp_path / "model"
        EnsembleFold(first=mock_fold_pipeline, second=mock_fold_pipeline).save(repository)
        output = tmp_path / "predictions"
        runner = make_runner(
            training=False,
            seed=1016,
            data={"infer": str(artifact)},
            infer={"pipeline": str(repository), "options": {"num_samples": 2}, "output": str(output)},
        )
        try:
            runner.infer()
        finally:
            runner.close()

        rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
        assert [int(row["sample"]) for row in rows] == [0, 1, 2, 3]
        assert all((output / row["prediction_path"]).is_file() for row in rows)
        assert all(np.isfinite(row["ranking_score"]) for row in rows)

    @pytest.mark.parametrize(
        ("scope", "regions"),
        [("model", None), ("regions", None), ("regions", ["trunk"])],
        ids=["model", "automatic", "named"],
    )
    @pytest.mark.parametrize("repository", ["trunk_repo", "composite_repo"])
    def test_pipeline_inference_compiles(
        self, scope: str, regions: list[str] | None, repository: str, artifact: Path, make_runner, monkeypatch, request
    ) -> None:
        def forward(_model, value):
            return value + (2 if torch.compiler.is_compiling() else 1)

        def fold(pipeline, structure: Structure, **_options: Any) -> FoldResult:
            score = float(pipeline.model(torch.ones(())).item())
            return FoldResult(predictions=(FoldPrediction(structure, scores={"ranking_score": Score(score)}),))

        monkeypatch.setattr(RepositoryModel, "forward", forward)
        if regions:
            monkeypatch.setattr(RepositoryModel, "compile_regions", lambda model: {"trunk": (model,)}, raising=False)
        else:
            monkeypatch.setattr(RepositoryModel, "compilation_region_groups", lambda model: ((model,),))
        monkeypatch.setattr(MockFoldPipeline, "fold", fold)
        repo = request.getfixturevalue(repository)
        runner = make_runner(
            training=False,
            data={"infer": str(artifact)},
            infer={"pipeline": str(repo)},
            compile={
                "enabled": True,
                "backend": "eager",
                "scope": scope,
                "regions": regions,
                "fullgraph": True,
                "dynamic": True,
            },
        )
        try:
            prediction = next(iter(runner.infer()[0].results.values())).predictions[0]
            assert prediction.scores["ranking_score"].value == 3.0
        finally:
            runner.close()

    @pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires the Gloo backend")
    def test_distributed_stream_manifest(self, tmp_path: Path, artifact: Path, trunk_repo: Path, manifest) -> None:
        case_ids = ["case-1", "case-2", "case-3", "case-4", "case-5"]
        cases = manifest(*({"name": case, "structure": artifact.name} for case in case_ids))
        output = tmp_path / "predictions"
        config = {
            "stack": "torch",
            "device": "cpu",
            "training": False,
            "dist": {
                "backend": "gloo",
                "init_method": f"file://{tmp_path / 'rendezvous'}",
                "init_timeout_seconds": 30,
            },
            "data": {"infer": str(cases)},
            "infer": {"pipeline": str(trunk_repo), "output": str(output)},
            "logging": {"enabled": False},
            "tensorboard": {"enabled": False},
            "workspace": {"root": str(tmp_path / "ws")},
        }

        torch.multiprocessing.spawn(_consume_inference, args=(config,), nprocs=2)

        rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
        assert [row["case_id"] for row in rows] == case_ids
        assert all((output / row["prediction_path"]).is_file() for row in rows)

    @pytest.mark.usefixtures("local_ccd")
    def test_evaluate_exported_assembly(
        self, tmp_path: Path, peptide, library, assembly_categories: bytes, trunk_repo: Path, make_runner
    ) -> None:
        reference = tmp_path / "reference.cif"
        write_structure(peptide("ALA", "GLY", "LYS"), reference, identity="assign", library=library)
        reference.write_bytes(reference.read_bytes() + assembly_categories)
        split = {"source": str(reference), "assembly": "1"}
        output = tmp_path / "predictions"

        inference = make_runner(
            training=False,
            data={"infer": split},
            infer={"pipeline": str(trunk_repo), "output": str(output)},
        )
        try:
            inference.infer()
        finally:
            inference.close()

        # Offline scoring only requires the reference and exported predictions.
        cases = tmp_path / "cases.json"
        case = {"name": reference.stem, "structure": "missing.cif", "target": reference.name, "msa": "missing.a3m"}
        cases.write_text(json.dumps([case]), encoding="utf-8")
        evaluation = make_runner(
            training=False,
            model={},
            pretrained=str(tmp_path / "missing.pt"),
            data={"val": {**split, "source": str(cases)}},
            eval={"metrics": ["lddt"], "predictions": str(output)},
        )
        try:
            assert evaluation.evaluate()["val"].lddt == pytest.approx(1.0, abs=1e-3)
        finally:
            evaluation.close()

    def test_offline_evaluate_allow_incomplete(self, tmp_path: Path, peptide, make_runner) -> None:
        ref_path, ok_path = tmp_path / "ref.safetensors", tmp_path / "ok.safetensors"
        for path in (ref_path, ok_path):
            save_structure(peptide("ALA", "GLY", "LYS"), path)
        cases = tmp_path / "cases.json"
        cases.write_text(json.dumps([{"name": "c1", "structure": ref_path.name}]), encoding="utf-8")
        preds = tmp_path / "preds"
        preds.mkdir()
        rows = [("0", 0.9, "gone.cif"), ("1", 0.5, "../ok.safetensors")]
        (preds / "predictions.jsonl").write_text(
            "".join(
                json.dumps({"case_id": "c1", "sample": s, "ranking_score": r, "prediction_path": p}) + "\n"
                for s, r, p in rows
            ),
            encoding="utf-8",
        )
        for allow, failed in ((False, True), (True, False)):
            runner = make_runner(
                training=False,
                data={"val": str(cases)},
                infer={"allow_incomplete": allow},
                eval={"metrics": ["lddt"], "predictions": str(preds)},
            )
            try:
                if failed:
                    with pytest.raises(FileNotFoundError):
                        runner.evaluate()
                else:
                    assert np.isnan(runner.evaluate()["val"].lddt)
            finally:
                runner.close()

    def test_independent_sequence_truth(self, tmp_path: Path, peptide, manifest, make_runner) -> None:
        source = peptide("ALA", "GLY", "LYS")
        truth = peptide("GLY", "LYS", "ALA")
        source_path, truth_path = tmp_path / "source.safetensors", tmp_path / "truth.safetensors"
        save_structure(source, source_path)
        save_structure(truth, truth_path)
        examples = manifest({"structure": source_path.name, "target": {"path": truth_path.name}})
        runner = make_runner(data={"train": str(examples), "validation": str(examples)}, seed=1016)
        try:
            sample = runner.datasets["train"][0]
            (features, target), _, _ = sample
            baseline = runner.processor.prepare_input(source)
            assert isinstance(target, SequenceTarget)
            torch.testing.assert_close(features.to_dict(), baseline.features.to_dict())
            assert not torch.equal(target.tokens, features.sequence_tokens)
            original_tokens = features.sequence_tokens.clone()

            model = runner.unwrap(runner.model).eval()
            prediction, _ = runner.evaluate_step(runner.collate_fn([sample]))
            teacher = features.clone(recurse=False)
            teacher.sequence_tokens = target.tokens
            expected = model(teacher.to(runner.device), decoding_ranks=prediction.decoding_ranks)
            torch.testing.assert_close(prediction.logits, expected.logits)

            model.train()
            runner.train()
            eval_metrics = runner.evaluate()
            assert eval_metrics
            torch.testing.assert_close(features.sequence_tokens, original_tokens)
        finally:
            runner.close()

    def test_unpredicted_sequence_rejected(self, tmp_path: Path, peptide, polymers, manifest, make_runner) -> None:
        source = peptide("ALA", "GLY", "LYS")
        arrays = polymers(("A", "P", ("ALA", "SEC", "PYL"))).build()
        arrays.columns["component_monomer_type"][:] = MonomerType.PROTEIN
        arrays.columns["component_monomer_type_state"][:] = state(Resolution.KNOWN, Basis.DEFINED)
        truth = Structure.unobserved(MolecularSystem.from_arrays(arrays))
        source_path, truth_path = tmp_path / "source.safetensors", tmp_path / "truth.safetensors"
        save_structure(source, source_path)
        save_structure(truth, truth_path)
        examples = manifest({"structure": source_path.name, "target": {"path": truth_path.name}})
        runner = make_runner(data={"train": str(examples)})
        try:
            sample = runner.datasets["train"][0]
            features, target = sample[0]
            assert target.mask.all()
            assert target.tokens[0, 1:].tolist() == [TOKENS.index("U"), TOKENS.index("O")]
            batch = runner.collate_fn([sample])
            assert batch["loss_normalizer"] == 3
            with pytest.raises(UnsupportedError, match="model_capacity"):
                runner.train_step(batch)
            torch.testing.assert_close(
                features.sequence_tokens, runner.processor.prepare_input(source).features.sequence_tokens
            )
        finally:
            runner.close()

    def test_missing_sequence_history(self, peptide, make_runner) -> None:
        runner = make_runner()
        try:
            features = runner.processor.prepare_input(peptide("ALA", "GLY", "LYS")).features
            target = SequenceTarget(features.sequence_tokens.clone(), torch.tensor([[True, False, True]]))
            batch = runner.collate_fn([((features, target), 0, "partial-sequence")])
            before = features.sequence_tokens.clone()
            with pytest.raises(ValueError, match="known truth throughout"):
                runner.train_step(batch)
            torch.testing.assert_close(features.sequence_tokens, before)
        finally:
            runner.close()

    def test_train_split_crop(self, artifact: Path, make_runner) -> None:
        runner = make_runner(seed=1016, cropper=_first_token, data={"train": str(artifact), "val": str(artifact)})
        try:
            assert runner.datasets["train"][0][0][0].sequence_tokens.shape[-1] == 1
            assert runner.datasets["val"][0][0][0].sequence_tokens.shape[-1] == 3
        finally:
            runner.close()

    def test_collate_context(self, artifact: Path, make_runner) -> None:
        runner = make_runner(data={"train": str(artifact)})
        try:
            with pytest.raises(TypeError) as error:
                runner.collate_fn([(object(), 0, "sample")])
            assert error.value.__notes__ == ["dataset samples: index=0, structure=sample"]
        finally:
            runner.close()

    def test_sampling_conflict(self, tmp_path: Path, manifest, make_runner) -> None:
        structure = tmp_path / "structure.cif"
        structure.touch()
        index = manifest(
            {"structure": structure.name, "sample_type": "structure", "weight": 1.0}, name="sampling.jsonl"
        )
        with pytest.raises(ValueError, match="cannot be combined"):
            make_runner(
                data={"train": {"source": str(structure), "sampling": {"index": str(index)}}},
                dataloader={"sampler": "random"},
            )
