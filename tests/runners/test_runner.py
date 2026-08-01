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
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from ofoldx import pipeline, save_model
from ofoldx.data.molecular import MolecularSystem, MonomerType
from ofoldx.data.structure import Structure
from ofoldx.data.tokenization import TOKEN_INDEX, TOKENS, TokenLayout
from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.io import save_structure, write_structure
from ofoldx.models.alphafold2 import (
    AlphaFold2Casp14Pipeline,
    AlphaFold2Config,
    AlphaFold2Model,
    AlphaFold2Pipeline,
    AlphaFold2Processor,
)
from ofoldx.models.proteinmpnn import ProteinMpnnProcessor, ProteinMpnnScorePipeline
from ofoldx.models.targets import SequenceTarget
from ofoldx.provenance import Basis, Resolution, state
from ofoldx.results import FoldPrediction, FoldResult, Score
from ofoldx.runners import Runner
from ofoldx.runners.infer import InferenceRecord
from tests.conftest import RepositoryModel
from tests.models.alphafold2.conftest import alphafold2_values
from tests.runners.conftest import MockFoldPipeline


def _tiny_model(name: str) -> dict[str, Any]:
    r"""Minimal model configuration dictionary for Runner family smoke tests."""
    if name == "proteinmpnn":
        return {
            "architecture": "proteinmpnn",
            "hidden_size": 8,
            "num_encoder_blocks": 1,
            "num_decoder_blocks": 1,
            "num_neighbors": 2,
            "dropout": 0.0,
        }
    if name in {"odesign", "odesign_ligand"}:
        return {
            "architecture": name,
            "single_size": 16,
            "pair_size": 8,
            "constraint_embeddings": {"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 4},
            "trunk": {"num_msa_stages": 1, "num_pairformer_blocks": 1},
            "denoiser": {
                "atom_hidden_size": 8,
                "atom_pair_hidden_size": 4,
                "token_hidden_size": 16,
                "num_token_encoder_blocks": 1,
                "num_token_encoder_attention_heads": 1,
                "num_atom_encoder_blocks": 1,
                "num_atom_encoder_attention_heads": 1,
                "num_atom_decoder_blocks": 1,
                "num_atom_decoder_attention_heads": 1,
                "num_query_atoms": 4,
                "num_key_atoms": 4,
            },
            "pairwise": {"num_distogram_bins": 4, "bond_hidden_size": 8},
        }
    if name in {"opendde1", "opendde2"}:
        return {
            "architecture": name,
            "single_size": 16,
            "pair_size": 8,
            "atom_token_size": 16,
            "diffusion_pair_size": 8,
            "num_recycles": 1,
            "trunk": {
                "num_pairformer_blocks": 1,
                "num_pair_attention_heads": 4,
                "triangle_attention_head_size": 4,
                "num_msa_stages": 1,
            },
            "template": {"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
            "structural_tokens": {"num_refiner_blocks": 1, "num_pair_attention_heads": 4},
            "denoiser": {"num_token_encoder_blocks": 1, "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
            "confidence": {"num_pairformer_blocks": 1, "num_pair_attention_heads": 4},
        }
    if name == "membranempnn":
        return {
            "architecture": "membranempnn",
            "label_mode": "global",
            "hidden_size": 8,
            "num_encoder_blocks": 1,
            "num_decoder_blocks": 1,
            "num_neighbors": 2,
        }
    if name == "ofoldna":
        return {
            "architecture": "ofoldna",
            "single_size": 16,
            "pair_size": 8,
            "num_recycles": 1,
            "trunk": {"num_pairformer_blocks": 1, "num_msa_stages": 1},
            "template": {"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
            "secondary_structure": {"hidden_size": 8, "num_blocks": 1},
            "denoiser": {"num_token_encoder_blocks": 1, "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
            "confidence": {"num_pairformer_blocks": 1},
        }
    if name in {"ofold", "ofold_moe"}:
        return {
            "architecture": "ofold",
            "single_size": 16,
            "pair_size": 8,
            "moe": {"num_experts": 4, "top_k": 2, "hidden_divisor": 2} if name == "ofold_moe" else None,
            "num_recycles": 1,
            "template": {"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
            "trunk": {"num_pairformer_blocks": 1, "num_msa_stages": 2},
            "denoiser": {
                "num_token_encoder_blocks": 1,
                "num_token_encoder_attention_heads": 1,
                "atom_hidden_size": 8,
                "atom_pair_hidden_size": 4,
                "token_hidden_size": 16,
                "num_atom_encoder_blocks": 1,
                "num_atom_encoder_attention_heads": 1,
                "num_atom_decoder_blocks": 1,
                "num_atom_decoder_attention_heads": 1,
                "num_query_atoms": 32,
                "num_key_atoms": 128,
            },
            "confidence": {"num_pairformer_blocks": 1},
        }
    if name == "mol1":
        return {
            "architecture": "mol1",
            "single_size": 8,
            "pair_size": 8,
            "num_recycles": 1,
            "trunk": {
                "num_pairmixer_blocks": 1,
                "num_pairformer_blocks": 1,
                "pairmixer_pair_size": 6,
                "pairformer_pair_size": 4,
                "num_msa_stages": 1,
                "msa_size": 8,
                "msa_outer_product_hidden_size": 4,
                "msa_triangle_multiplication_hidden_size": 8,
                "msa_triangle_attention_head_size": 4,
                "num_msa_triangle_attention_heads": 1,
                "trunk_triangle_attention_head_size": 2,
                "num_trunk_triangle_attention_heads": 2,
                "num_pair_attention_heads": 1,
            },
            "template": {
                "hidden_size": 4,
                "num_blocks": 1,
                "num_distogram_bins": 4,
                "triangle_multiplication_hidden_size": 4,
                "triangle_attention_head_size": 2,
                "num_triangle_attention_heads": 1,
            },
            "denoiser": {
                "atom_hidden_size": 8,
                "atom_pair_hidden_size": 4,
                "token_hidden_size": 16,
                "num_token_encoder_blocks": 1,
                "num_token_encoder_attention_heads": 1,
                "num_atom_encoder_blocks": 1,
                "num_atom_encoder_attention_heads": 1,
                "num_atom_decoder_blocks": 1,
                "num_atom_decoder_attention_heads": 1,
                "num_query_atoms": 4,
                "num_key_atoms": 8,
            },
            "confidence": {
                "num_pairformer_blocks": 1,
                "num_pair_attention_heads": 1,
                "triangle_multiplication_hidden_size": 8,
                "triangle_attention_head_size": 4,
                "num_triangle_attention_heads": 1,
            },
        }
    raise KeyError(name)


@pytest.fixture
def make_runner(tmp_path: Path):
    counter = 0

    def build(*, cropper=None, architecture: str = "proteinmpnn", **values: Any) -> Runner:
        nonlocal counter
        counter += 1
        has_infer_pipeline = isinstance(values.get("infer"), dict) and "pipeline" in values["infer"]
        default_model = {} if has_infer_pipeline else {**_tiny_model("proteinmpnn"), "architecture": architecture}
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


def _required_tokens(structure, layout: TokenLayout, *, required, generator) -> np.ndarray:
    del structure, layout, generator
    return required.copy()


class _EmaContainer(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def update(self, _source: nn.Module) -> None:
        return None

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)


def _consume_inference(rank: int, config: dict[str, Any]) -> None:
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    torch.set_num_threads(1)
    runner = Runner(config)
    try:
        for _ in runner.infer(stream=True):
            pass
    finally:
        runner.close()


class TestRunner:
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
    @pytest.mark.parametrize("wrapped_ema", [False, True], ids=["direct_model", "module_wrapper"])
    def test_ema_evaluation_preference(self, tmp_path: Path, peptide, make_runner, wrapped_ema: bool) -> None:
        case_path = tmp_path / "case.safetensors"
        save_structure(peptide("ALA", "ALA", "ALA", "ALA"), case_path)

        runner = make_runner(
            seed=1016,
            steps=None,
            epochs=1,
            optim={"type": "adamw", "lr": 0.0},
            data={"train": str(case_path), "val": str(case_path)},
            eval={"metrics": ["sequence_recovery"]},
        )
        try:
            online_model = runner.unwrap(runner.model)
            ema_shadow = deepcopy(online_model).eval()
            with torch.no_grad():
                online_model.output_projection.weight.zero_()
                online_model.output_projection.bias.fill_(-100.0)
                online_model.output_projection.bias[TOKEN_INDEX["G"]] = 100.0

                ema_shadow.output_projection.weight.zero_()
                ema_shadow.output_projection.bias.fill_(-100.0)
                ema_shadow.output_projection.bias[TOKEN_INDEX["A"]] = 100.0

            runner.ema = _EmaContainer(ema_shadow) if wrapped_ema else ema_shadow
            results = runner.train()
            assert float(results[0]["val"]["sequence_recovery"]) == pytest.approx(1.0)
        finally:
            runner.close()

    def test_forward_arguments(self, artifact: Path, make_runner) -> None:
        runner = make_runner(data={"train": str(artifact)}, forward={"coordinate_noise": 0.1})
        try:
            batch = runner.collate_fn([runner.datasets["train"][0]])
            assert batch["input"]["coordinate_noise"] == 0.1
        finally:
            runner.close()

    def test_writes_ensemble(self, artifact: Path, tmp_path: Path, make_runner) -> None:
        config = AlphaFold2Config({**alphafold2_values(False, False), "num_ensembles": 8})
        child = AlphaFold2Pipeline(model=AlphaFold2Model(config).eval(), processor=AlphaFold2Processor())
        pipeline = AlphaFold2Casp14Pipeline(model_1=child, model_2=child, model_3=child, model_4=child, model_5=child)
        repository = tmp_path / "model"
        pipeline.save(repository)
        output = tmp_path / "predictions"
        runner = make_runner(
            training=False,
            seed=1016,
            data={"infer": str(artifact)},
            infer={
                "pipeline": str(repository),
                "options": {"num_samples": 2, "num_recycles": 1, "models_to_relax": "none"},
                "output": str(output),
            },
        )
        try:
            runner.infer()
        finally:
            runner.close()

        rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
        assert [int(row["sample"]) for row in rows] == list(range(10))
        assert all((output / row["prediction_path"]).is_file() for row in rows)
        assert all(0.0 <= row["ranking_score"] <= 100.0 for row in rows)

    @pytest.mark.parametrize("scope", ["model", "regions"])
    @pytest.mark.parametrize("repository", ["trunk_repo", "composite_repo"])
    def test_pipeline_inference_compiles(
        self, scope: str, repository: str, artifact: Path, make_runner, monkeypatch, request
    ) -> None:
        def forward(_model, value):
            return value + (2 if torch.compiler.is_compiling() else 1)

        def fold(pipeline, structure: Structure, **_options: Any) -> FoldResult:
            score = float(pipeline.model(torch.ones(())).item())
            return FoldResult(predictions=(FoldPrediction(structure, scores={"ranking_score": Score(score)}),))

        monkeypatch.setattr(RepositoryModel, "forward", forward)
        monkeypatch.setattr(RepositoryModel, "compilation_region_groups", lambda model: ((model,),))
        monkeypatch.setattr(MockFoldPipeline, "fold", fold)
        repo = request.getfixturevalue(repository)
        runner = make_runner(
            training=False,
            data={"infer": str(artifact)},
            infer={"pipeline": str(repo)},
            gradient_checkpointing=scope == "regions",
            compile={"enabled": True, "backend": "eager", "scope": scope, "fullgraph": True, "dynamic": True},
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

        evaluation = make_runner(
            training=False,
            model={},
            data={"val": split},
            eval={"metrics": ["lddt"], "predictions": str(output)},
        )
        try:
            assert evaluation.evaluate()["val"].lddt == pytest.approx(1.0, abs=1e-3)
        finally:
            evaluation.close()

    def test_oinvfold_modality(self, make_runner) -> None:
        runner = make_runner(
            model={"architecture": "oinvfold", "modality": "rna", "hidden_size": 16, "num_encoder_blocks": 1},
        )
        try:
            assert runner.processor.config.modality == "rna"
        finally:
            runner.close()

    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {"seed": 1013, "template_distogram": {"min_distance": 4.0}},
            {"atom_features": {"element_vocab_size": 128}},
        ],
        ids=["defaults", "overrides", "conflict"],
    )
    def test_processor_defaults(self, artifact: Path, make_runner, overrides: dict) -> None:
        model = {
            "architecture": "alphafold3",
            "single_size": 16,
            "pair_size": 8,
            "atom_features": {"element_vocab_size": 131, "atom_name_vocab_size": 67},
            "template": {"num_distogram_bins": 3},
            "trunk": {"num_pairformer_blocks": 1, "num_msa_stages": 1},
            "denoiser": {"num_token_encoder_blocks": 1, "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
            "confidence": {"num_pairformer_blocks": 1},
        }
        if "atom_features" in overrides:
            with pytest.raises(InvalidRequestError, match="atom_features"):
                make_runner(model=model, processor=overrides)
            return

        runner = make_runner(model=model, processor=overrides, data={"train": str(artifact)})
        try:
            (features, _), _, _ = runner.datasets["train"][0]
            assert features.atom_features.shape[-1] == 1 + 131 + 4 * 67
            assert features.template_features.distogram.shape[-1] == 3
            assert runner.processor.config.seed == overrides.get("seed", 1016)
            distance = overrides.get("template_distogram", {}).get("min_distance", 3.25)
            assert runner.processor.config.template_distogram.min_distance == distance
        finally:
            runner.close()

    @pytest.mark.parametrize(
        ("architecture", "processor", "width"),
        [("grnade_v0_3_2", {}, 131), ("grnade", {"num_rbf": 4, "positional_embedding_size": 7}, 22)],
        ids=["legacy-default", "custom-features"],
    )
    def test_grnade_edge_width(self, make_runner, architecture: str, processor: dict, width: int) -> None:
        model = {"architecture": architecture, "num_blocks": 1}
        runner = make_runner(model=model, processor=processor)
        try:
            assert runner.unwrap(runner.model).config.edge_scalar_size == width
            assert runner.processor.config.edge_scalar_size == width
        finally:
            runner.close()

        with pytest.raises(InvalidRequestError, match="edge_scalar_size"):
            make_runner(model={**model, "edge_scalar_size": width + 1}, processor=processor)

    def test_ligand_training(self, tmp_path: Path, peptide, manifest, make_runner) -> None:
        records = []
        for idx, seq in enumerate((("ALA", "GLY"), ("ALA", "GLY", "LYS"))):
            context = tmp_path / f"context_{idx}.safetensors"
            truth = tmp_path / f"truth_{idx}.safetensors"
            save_structure(peptide(*seq), context)
            save_structure(peptide(*seq, ligands=("ACT",)), truth)
            records.append({"structure": str(context), "target": {"path": str(truth), "instance_ids": ["B"]}})
        source_manifest = manifest(*records)
        runner = make_runner(
            model=_tiny_model("odesign_ligand"),
            data={"train": str(source_manifest)},
            forward={"num_recycles": 1, "coordinate_augmentation": False},
            dataloader={"batch_size": 2, "num_workers": 0},
        )
        try:
            (input, target), _, _ = runner.datasets["train"][0]
            generated = input.generated_atom_mask[0]
            expected = runner.processor.prepare_input(peptide("ALA", "GLY"), generated_atoms=int(generated.sum()))
            torch.testing.assert_close(input.to_dict(), expected.features.to_dict())
            assert target.coordinate_mask[0, generated].all()
            assert generated[target.covalent_bond_index[0]].all(dim=-1).any()
            model = runner.unwrap(runner.model)
            before = {name: value.detach().clone() for name, value in model.named_parameters()}

            runner.train()

            assert all(torch.isfinite(value).all() for value in model.parameters())
            assert any(not torch.equal(value, before[name]) for name, value in model.named_parameters())
        finally:
            runner.close()

    @pytest.mark.parametrize("architecture", ["proteinmpnn", "ligandmpnn"])
    def test_independent_sequence_truth(
        self, tmp_path: Path, peptide, manifest, make_runner, architecture: str
    ) -> None:
        source = peptide("ALA", "GLY", "LYS")
        truth = peptide("GLY", "LYS", "ALA")
        source_path, truth_path = tmp_path / "source.safetensors", tmp_path / "truth.safetensors"
        save_structure(source, source_path)
        save_structure(truth, truth_path)
        examples = manifest({"structure": source_path.name, "target": {"path": truth_path.name}})
        runner = make_runner(
            architecture=architecture,
            data={"train": str(examples), "validation": str(examples)},
            seed=1016,
        )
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

    def test_supervision_and_train_crop(self, tmp_path: Path, artifact: Path, peptide, manifest, make_runner) -> None:
        cropped_mpnn = make_runner(seed=1016, cropper=_first_token, data={"train": str(artifact), "val": str(artifact)})
        try:
            assert cropped_mpnn.datasets["train"][0][0][0].sequence_tokens.shape[-1] == 1
            assert cropped_mpnn.datasets["val"][0][0][0].sequence_tokens.shape[-1] == 3
        finally:
            cropped_mpnn.close()

        source = peptide("ALA", "GLY", ligands=("ACT",))
        arrays = source.build()
        arrays.columns["coordinates"] += np.array([11.0, 17.0, 23.0])
        truth = Structure.from_arrays(source.system, arrays)
        source_path, truth_path = tmp_path / "source.safetensors", tmp_path / "truth.safetensors"
        save_structure(source, source_path)
        save_structure(truth, truth_path)
        examples = manifest({"structure": source_path.name, "target": {"path": truth_path.name}})
        runner = make_runner(
            model=_tiny_model("odesign"),
            processor={"artifact": "protein_rigid"},
            seed=1016,
            cropper=_required_tokens,
            data={"train": str(examples), "validation": str(examples)},
            dataloader={"batch_size": 1, "num_workers": 0},
        )
        try:
            inputs = {}
            for split in ("train", "validation"):
                sample = runner.datasets[split][0]
                (features, target), _, _ = sample
                baseline = runner.processor.prepare_input(
                    source,
                    cropper=_required_tokens if split == "train" else None,
                    generator=np.random.default_rng(1016),
                )
                torch.testing.assert_close(features.to_dict(), baseline.features.to_dict())
                fixed = features.fixed_coordinate_mask[0]
                rows = baseline.context.slots.atom[~fixed]
                torch.testing.assert_close(
                    target.coordinates[0, ~fixed],
                    torch.as_tensor(truth.coordinates[rows], dtype=target.coordinates.dtype),
                )
                torch.testing.assert_close(
                    target.coordinates[0, fixed], features.observed_positions[0, fixed].to(target.coordinates.dtype)
                )
                collated = runner.collate_fn([sample])
                torch.testing.assert_close(collated["input"]["input"].to_dict(), baseline.features.to_dict())
                torch.testing.assert_close(collated["target"]["target"].coordinates, target.coordinates)
                inputs[split] = features
            assert inputs["train"].token_mask.shape[-1] == 2
            assert inputs["validation"].token_mask.shape[-1] > 2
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

    @pytest.mark.parametrize(
        "family",
        ["opendde1", "opendde2", "membranempnn", "mol1", "ofoldna", "ofold", "ofold_moe"],
    )
    def test_family_training(self, tmp_path: Path, artifact: Path, peptide, manifest, make_runner, family: str) -> None:
        second = tmp_path / "dipeptide.safetensors"
        save_structure(peptide("ALA", "GLY"), second)
        pair_manifest = manifest({"structure": str(artifact)}, {"structure": str(second)})
        batched = family in {"membranempnn", "mol1", "ofoldna"}
        data: dict[str, Any] = {"train": str(pair_manifest) if batched else str(artifact)}
        if family == "membranempnn":
            data = {"train": {"source": str(pair_manifest), "processing": {"membrane_labels": 1}}}
        forward = {"compute_auxiliary_heads": True} if family.startswith("opendde") else {}
        dataloader = {"batch_size": 2} if batched else {}

        runner = make_runner(model=_tiny_model(family), data=data, dataloader=dataloader, forward=forward, seed=1016)
        try:
            parameters = list(runner.unwrap(runner.model).parameters())
            before = [parameter.detach().clone() for parameter in parameters]
            runner.train()
            assert all(torch.isfinite(parameter).all() for parameter in parameters)
            assert any(not torch.equal(old, current) for old, current in zip(before, parameters, strict=True))
        finally:
            runner.close()
