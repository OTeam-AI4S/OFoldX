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

r"""Unified training, evaluation, and Pipeline inference Runner."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from math import isfinite
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import quote

import danling as dl
import torch
import torch.distributed as dist
from chanfig import Config
from danling.data import StepProxyLoader
from danling.utils import RoundDict
from torch import Tensor, nn
from torch.utils.data import DistributedSampler

from .._version import __version__
from ..base import Model, Processor
from ..data.crop import Cropper
from ..data.structure import Structure
from ..errors import OFoldXError
from ..functions.backend import Backend
from ..hub import (
    MODEL_METADATA,
    ResolvedRepository,
    classify_reference,
    model_values,
    resolve_repository,
)
from ..hub.model import load_model_pair
from ..modules.moe import clear_moe_pending_counts
from ..pipelines import PIPELINES, CompositePipeline, FoldPipeline, ModelPipeline, Pipeline, PipelineRegistration
from ..pipelines.composite import iter_models
from ..pipelines.loading import load_resolved_pipeline
from ..registry import MODELS, ModelRegistration, TrainingSpec
from ..results import FoldResult
from .config import DEFAULT_EVAL_METRICS, RunnerConfig
from .dataset import (
    InferenceCase,
    InferenceDataset,
    SampledStructureDataset,
    StructureDataset,
    build_msa_loader,
    collate_with_context,
    load_structure,
    resolve_records,
)
from .environment import inference_backend, runtime_info
from .evaluate import (
    CaseEvaluation,
    evaluate_case_candidates,
    extract_record_candidates,
    index_saved_predictions,
    summarize_case_evaluations,
)
from .infer import (
    InferenceFailure,
    InferenceRecord,
    InferenceShardSampler,
    PredictionCandidate,
    SavedPrediction,
    SeedCandidates,
    publish_inference_manifests,
    publish_json,
    rank_saved_predictions,
    resolve_infer_dtype,
    write_seed_predictions,
)
from .resume import CaseProgress, repository_signature
from .sampling import WeightedEpochSampler, read_sampling_index


class Runner(dl.Runner):
    r"""
    Train, evaluate, and run Pipeline inference from a single configuration.

    Training and evaluation splits use the family's ``processor.prepare`` contract and
    registered scientific objective. Inference splits (``data.infer`` or ``infer_splits``)
    execute the selected ``ModelPipeline`` or ``CompositePipeline``, sharing DanLing's
    device placement, distributed sharding, precision autocast, and compilation lifecycle.

    Args:
        config: Runner, model, processor, inference, and dataset configuration.
        cropper: Optional structural-token crop policy applied only to training splits.
    """

    config: RunnerConfig
    model: nn.Module
    ema: nn.Module | None
    processor: Processor
    pipeline: Pipeline | None
    cropper: Cropper | None

    def __new__(
        cls,
        config: RunnerConfig | Mapping[str, Any],
        *,
        cropper: Cropper | None = None,
    ) -> Any:
        r"""Forward only the config through DanLing's stack-selecting constructor."""
        del cropper
        return super().__new__(cls, config)

    def __init__(
        self,
        config: RunnerConfig | Mapping[str, Any],
        *,
        cropper: Cropper | None = None,
    ) -> None:
        if not isinstance(config, RunnerConfig):
            config = RunnerConfig(config)
        # Keep the caller's stream out of saved settings without mutating its options.
        self._infer_generator = config.infer.options.get("generator")
        if "generator" in config.infer.options:
            options = {key: value for key, value in config.infer.options.items() if key != "generator"}
            config = RunnerConfig({**config, "infer": {**config.infer, "options": options}})
        config.boot()

        train_splits, eval_splits, infer_splits = configured_split_roles(config)
        training_enabled = config.get("training") is not False
        active_train_splits = train_splits if training_enabled else set()

        predictions_source = config.eval.predictions
        if predictions_source and config.eval.objective is True:
            raise ValueError("eval.objective cannot be enabled when scoring offline eval.predictions")
        if config.eval.objective is False and eval_splits and not config.eval.metrics and not predictions_source:
            raise ValueError("enable eval.objective or specify eval.metrics for evaluation splits")

        if not active_train_splits and not config.checkpoint and not config.resume and not config.pretrained:
            config.ckpt.enabled = False
            config.ckpt.backend = "file"

        self.pipeline = None
        self._registration: ModelRegistration | None = None
        self._repository: ResolvedRepository | None = None
        self._inference_signature: str | None = None
        self._eval_reports: dict[str, Any] = {}
        self._in_top_level_evaluate = False
        self._training: TrainingSpec | None = None
        self._inside_optimizer_step = False
        self._infer_dtype = resolve_infer_dtype(config.infer.dtype)
        self.cropper = cropper
        if predictions_source and not active_train_splits and not infer_splits:
            super().__init__(config)
            self.model = nn.Identity()
            self.collate_fn = _identity_collate
            return

        registration, repository, values = _resolve_model_source(config)
        self._registration = registration
        self._repository = repository
        training = registration.training if registration is not None else None
        training_model = bool(active_train_splits or (training_enabled and config.get("optim")))
        objective = config.eval.objective
        if objective is None:
            objective = training is not None or not config.eval.metrics
        if training_model or (eval_splits and not predictions_source and objective):
            if training is None:
                name = f"architecture {registration.id!r}" if registration is not None else "the composite pipeline"
                raise ValueError(f"{name} has no built-in Runner objective")
            self._training = training
            if config.ddp.get("find_unused_parameters") is None:
                config.ddp.find_unused_parameters = training.find_unused_parameters

        super().__init__(config)
        online_metrics = bool(eval_splits and config.eval.metrics and not predictions_source)
        saved_pipeline = repository is not None and (repository.path / "pipeline.json").is_file()
        needs_pipeline = bool(
            infer_splits or online_metrics or (self._training is None and (config.infer.task or saved_pipeline))
        )
        exclude_score = online_metrics and not infer_splits
        # Computing loss during evaluation must not change the requested inference precision.
        dtype = None if training_model else self._infer_dtype
        if repository is not None and needs_pipeline:
            task = config.infer.task
            if task is None and not saved_pipeline:
                assert registration is not None
                task = _resolve_pipeline_registration(registration.id, None, exclude_score=exclude_score).task
            self.pipeline = load_resolved_pipeline(
                repository,
                task=task,
                dtype=dtype,
                backend=cast(Backend, config.backend),
            )
            if isinstance(self.pipeline, ModelPipeline):
                self.model = self.pipeline.model
                self.processor = (
                    copy.copy(self.pipeline.processor) if self._training is not None else self.pipeline.processor
                )
            elif isinstance(self.pipeline, CompositePipeline):
                self.model = nn.ModuleList(iter_models(self.pipeline, resident=True))
            else:
                raise TypeError("Runner requires a ModelPipeline or CompositePipeline")
        else:
            assert registration is not None
            if repository is None:
                self.model, self.processor = self._build(registration)
            else:
                self.model, self.processor = load_model_pair(repository, registration, values)
            self.processor.validate_model_input_layout(cast(Model, self.model))
            cast(Model, self.model).set_backend(cast(Backend, config.backend))
            if needs_pipeline:
                if dtype is not None:
                    self.model.to(dtype=dtype)
                    self.processor.to(dtype=dtype)
                self.pipeline = self._build_model_pipeline(exclude_score=exclude_score)

        if self._training is not None:
            if config.gradient_checkpointing:
                cast(Model, self.model).gradient_checkpointing_enable()
            self.criterion = self._training.criterion(cast(Model, self.model), self.processor)
            forward = dict(self._training.forward or ())
            forward.update(config.forward)
            self.collate_fn = partial(_runner_collate, collate_fn=self._training.collate, forward=forward)
        else:
            self.collate_fn = _identity_collate
        self.model.train(bool(active_train_splits))

        self._configure_inference_dataloaders(infer_splits)
        self.datasets.update(self.build_datasets())

    @property
    def infer_splits(self) -> list[str]:
        r"""Configured or default inference split names."""
        configured = self.config.get("infer_splits")
        if configured is not None:
            return self._sorted_unique(configured)
        splits = self.datasets if self.datasets else self.config.data
        train_splits = set(self.train_splits)
        return [split for split in splits if split == "infer" and split not in train_splits]

    @property
    def evaluate_splits(self) -> list[str]:
        r"""Configured or inferred evaluation split names, excluding training and inference splits."""
        configured = self.config.get("evaluate_splits")
        if configured is not None:
            return self._sorted_unique(configured)
        train_splits, _eval_splits, infer_splits = configured_split_roles(self.config)
        splits = set(self.datasets) | set(self.config.data)
        if not splits:
            return []
        excluded = set(self.train_splits) | set(self.infer_splits) | train_splits | infer_splits
        return sorted(split for split in splits if split not in excluded)

    @property
    def _publishes_outputs(self) -> bool:
        # Every FT replica covers the full evaluation set in its own process group.
        return self.fault_tolerance is None or self.fault_tolerance.replica_id == 0

    def auto_restore(self) -> None:
        r"""Offline scoring only reads saved predictions; there are no model weights to restore."""
        if self._registration is not None or self.pipeline is not None:
            super().auto_restore()

    def materialize_model(self) -> None:
        r"""Materialize the root model, Pipeline processors, or OFoldX-owned compile regions."""
        if self._training is None:
            if self.pipeline is not None:
                self.pipeline.to(device=self.device, dtype=self._infer_dtype)
                if self.compiler.enabled:
                    for model in iter_models(self.pipeline):
                        self.compile_model(model)
            elif self.model is not None:
                self.model = self.materialize_model_values(self.model)
            if self.ema is not None:
                self.ema = self.ema.to(self.device)
            return

        if self.compiler.enabled and self.config.compile.scope == "regions" and self.config.stack != "ddp":
            raise NotImplementedError("regional compilation currently requires the ddp runner stack")
        super().materialize_model()
        if isinstance(self.pipeline, ModelPipeline):
            self.pipeline.processor.to(device=self.device, dtype=self._infer_dtype)

    def compile_model(self, model: nn.Module) -> nn.Module:
        r"""Compile OFoldX region groups or shared Pipeline models in place. DanLing resolves named regions."""
        if not self.compiler.enabled or self.config.compile.regions:
            return super().compile_model(model)
        if self.config.compile.scope == "regions":
            groups = cast(Model, model).compilation_region_groups()
            if not groups:
                raise ValueError(f"{type(model).__name__} does not define compilation regions")
            for group in groups:
                self.compiler.compile_modules(group)
            return model
        if self.pipeline is not None and any(leaf is model for leaf in iter_models(self.pipeline)):
            self.compiler.compile_modules((model,))
            return model
        return super().compile_model(model)

    def update_ema(self) -> None:
        r"""Commit model updates before DanLing snapshots a successful step, including when EMA is disabled."""
        if self._inside_optimizer_step and self._training is not None and self._training.after_optimizer_step:
            self._training.after_optimizer_step(self.unwrap(self.model), True)
        super().update_ema()

    def optimizer_step(self) -> bool:
        self._inside_optimizer_step = True
        try:
            success = super().optimizer_step()
        finally:
            self._inside_optimizer_step = False
        if not success and self._training is not None and self._training.after_optimizer_step:
            self._training.after_optimizer_step(self.unwrap(self.model), False)
        return success

    def train_step(self, data: Any) -> tuple[Any, Tensor | None]:
        if self._training is None:
            raise ValueError("this Runner was initialized for inference only and has no training objective")
        return super().train_step(self._execution_data(data))

    def evaluate_step(self, data: Any) -> tuple[Any, Tensor | None]:
        if self._training is None:
            raise ValueError("this Runner was initialized without a training/evaluation objective")
        return super().evaluate_step(self._execution_data(data))

    def evaluate_epoch(self, split: str = "val") -> RoundDict:
        r"""Evaluate one full split across configured objective loss and/or ``eval.metrics``."""
        metrics = self._configured_eval_metrics()
        run_objective = self._should_evaluate_objective()
        result_index = int(getattr(self, "_evaluation_result_index", self.train_state.epoch))
        result = super().evaluate_epoch(split) if run_objective else RoundDict()
        return self._merge_split_evaluation(
            split,
            result,
            run_objective=run_objective,
            metrics=metrics,
            result_index=result_index,
            max_cases=None,
        )

    def evaluate_steps(self, split: str = "val", steps: int | None = None) -> RoundDict:
        r"""Evaluate a step-bounded prefix of ``split`` across objective loss and/or ``eval.metrics``."""
        resolved_steps = self._resolve_evaluation_steps(split, steps)
        metrics = self._configured_eval_metrics()
        run_objective = self._should_evaluate_objective()
        result = super().evaluate_steps(split, steps=resolved_steps) if run_objective else RoundDict()
        if resolved_steps == 0:
            return result
        max_cases = self._resolve_eval_case_budget(split, resolved_steps)
        return self._merge_split_evaluation(
            split,
            result,
            run_objective=run_objective,
            metrics=metrics,
            result_index=int(self.train_state.global_step),
            max_cases=max_cases,
        )

    def evaluate(  # type: ignore[override]
        self,
        splits: Sequence[str] | str | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        r"""
        Evaluate configured objective loss and/or ``ofoldx.metrics`` structure & sequence scores.

        Delegates per-split work to [`evaluate_epoch`][], which also runs automatically during
        training periodic/epoch evaluations (preferring ``self.ema`` over ``self.model`` when EMA
        is attached), and writes an optional JSON report to ``eval.output``.
        """
        target_splits = self._sorted_unique(splits) if splits is not None else list(self.evaluate_splits)
        metrics = self._configured_eval_metrics()
        for split in target_splits:
            self._eval_reports.pop(split, None)

        previous = self._in_top_level_evaluate
        self._in_top_level_evaluate = True
        try:
            if splits is not None:
                result = super().evaluate(target_splits, *args, **kwargs)
            else:
                result = super().evaluate(*args, **kwargs)
        finally:
            self._in_top_level_evaluate = previous

        if self.config.eval.output and self.is_main_process and self._publishes_outputs:
            if metrics:
                report_splits = {
                    split: self._eval_reports[split] for split in target_splits if split in self._eval_reports
                }
                self._write_eval_output(self.config.eval.output, report_splits)
            else:
                self._write_eval_output(self.config.eval.output, plain_dict(result))
        return result

    def infer_step(self, data: Any) -> list[InferenceRecord]:  # type: ignore[override]
        r"""Execute the bound task Pipeline on one batch of ``InferenceCase`` items."""
        pipeline = self._require_pipeline()
        cases = list(data) if isinstance(data, Sequence) and not isinstance(data, (str, bytes)) else [data]
        output_dir = self._inference_output_dir(self.split)
        allow_incomplete = bool(self.config.infer.allow_incomplete)

        records: list[InferenceRecord] = []
        with torch.no_grad():
            for case in cases:
                if not isinstance(case, InferenceCase):
                    raise TypeError(f"Expected an InferenceCase on inference split, got {type(case).__name__}")
                records.append(
                    self._infer_case(
                        pipeline,
                        case,
                        output_dir=output_dir,
                        allow_incomplete=allow_incomplete,
                    )
                )
        return records

    def infer(  # type: ignore[override]
        self,
        split: str = "infer",
        *,
        steps: int | None = None,
        stream: bool | None = None,
        manifest: Mapping[str, Any] | None = None,
    ) -> list[InferenceRecord] | Iterator[list[InferenceRecord]]:
        r"""
        Run Pipeline inference on ``split`` and publish optional output manifests.

        With ``infer.output``, ``manifest.json`` records this invocation's inference environment and optional
        run metadata from ``manifest``. Candidate structures are written under
        ``structures/`` during ``infer_step`` and ``predictions.jsonl`` /
        ``inference-failures.jsonl`` are published atomically once all batches complete.
        Multiple configured splits use separate ``split-<name>/`` output directories.
        For distributed streaming, exhaust the iterator on every rank to publish the manifests.
        """
        pipeline = self._require_pipeline()
        output_dir = self._inference_output_dir(split) if self._publishes_outputs else None
        self._inference_signature = None
        if (
            output_dir is not None
            and self.config.infer.resume
            and self._infer_generator is None
            and self._training is None
            and pipeline.source is not None
            and not self.config.checkpoint
            and not self.config.resume
        ):
            self._inference_signature = repository_signature(
                pipeline.source.path,
                pipeline=pipeline.id,
                backend=self.config.backend,
                precision=self.precision,
                dtype=self.config.infer.dtype,
            )
        if output_dir is not None and (not self.distributed or self.is_main_process):
            publish_json(
                output_dir / "manifest.json",
                {**(manifest or {}), "ofoldx_version": __version__, "inference_backend": self._inference_backend()},
            )
        raw = super().infer(split=split, steps=steps, stream=stream)
        if isinstance(raw, list):
            records = cast(list[InferenceRecord], raw)
            if output_dir is not None and (not self.distributed or self.is_main_process):
                publish_inference_manifests(output_dir, records)
            return records

        iterator = cast(Iterator[list[InferenceRecord]], raw)
        if output_dir is None:
            return iterator
        return self._stream_and_publish(iterator, output_dir)

    def build_evaluation_dataset(self, dataset: Any) -> Any:
        if not isinstance(dataset, StructureDataset):
            return super().build_evaluation_dataset(dataset)
        evaluation = copy.copy(dataset)
        evaluation._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        return evaluation

    def build_datasampler(self, dataset: Any, *, split: str, shuffle: bool) -> Any:
        if isinstance(dataset, InferenceDataset):
            if self.distributed:
                return InferenceShardSampler(len(dataset), num_replicas=self.world_size, rank=self.rank)
            return super().build_datasampler(dataset, split=split, shuffle=False)

        sampler = super().build_datasampler(dataset, split=split, shuffle=shuffle)
        if not isinstance(dataset, SampledStructureDataset):
            return sampler
        if isinstance(sampler, DistributedSampler):
            num_replicas = sampler.num_replicas
            rank = sampler.rank
        else:
            num_replicas = 1
            rank = 0
        return WeightedEpochSampler(
            dataset.weights,
            dataset.num_epoch_samples,
            replacement=dataset.replacement,
            num_replicas=num_replicas,
            rank=rank,
            seed=dataset.sampling_seed,
        )

    def build_datasets(self) -> dict[str, Any]:
        train_splits, _, infer_splits = configured_split_roles(self.config)
        training_enabled = self.config.get("training") is not False
        datasets: dict[str, Any] = {}
        include_msa = not isinstance(self.pipeline, FoldPipeline) or self.pipeline.supports_msa

        for split, split_config in self.config.data.items():
            if split in train_splits and not training_enabled:
                continue
            source = split_config.source
            if source is None:
                raise ValueError(f"data.{split}.source is required")
            dataset_options = {
                "assembly": split_config.assembly,
                "msa_index": split_config.msa_index,
                "msa_root": split_config.msa_root,
            }
            if split in infer_splits:
                if split_config.sampling is not None:
                    raise ValueError("weighted sampling is only available for training splits")
                datasets[split] = InferenceDataset(
                    source,
                    include_msa=include_msa,
                    allow_incomplete=bool(self.config.infer.allow_incomplete),
                    **dataset_options,
                )
                continue

            if self._training is None:
                continue
            processor = partial(_prepare, self.processor, target_source=self._training.target_source)
            sampling = split_config.sampling
            processor_kwargs = dict(split_config.processing)
            is_train_split = split in train_splits
            if self.cropper is not None and is_train_split:
                processor_kwargs = {**processor_kwargs, "cropper": self.cropper}
            if sampling is None:
                datasets[split] = StructureDataset(
                    source,
                    processor,
                    processor_kwargs=processor_kwargs,
                    seed=None if self.config.seed is None else int(self.config.seed),
                    **dataset_options,
                )
                continue
            if not is_train_split:
                raise ValueError("weighted sampling is only available for training splits")
            if not isinstance(sampling, Mapping):
                raise ValueError("data split sampling must be a mapping")
            dataloader = self.config.get("dataloader", {})
            split_dataloader = dataloader.get(split, {})
            if any(dataloader.get(key) is not None for key in ("sampler", "batch_sampler")) or (
                isinstance(split_dataloader, Mapping)
                and any(split_dataloader.get(key) is not None for key in ("sampler", "batch_sampler"))
            ):
                raise ValueError("weighted sampling cannot be combined with a custom sampler or batch_sampler")
            entries = read_sampling_index(sampling["index"])
            datasets[split] = SampledStructureDataset(
                source,
                processor,
                entries,
                num_epoch_samples=sampling.get("num_epoch_samples"),
                replacement=sampling.get("replacement", True),
                sampling_seed=1016 if self.config.seed is None else int(self.config.seed),
                processor_kwargs=processor_kwargs,
                seed=None if self.config.seed is None else int(self.config.seed),
                **dataset_options,
            )
        return datasets

    def _discard_pending_optimizer_step(self, remainder: int | None = None) -> None:
        super()._discard_pending_optimizer_step(remainder)
        if self.model is not None:
            clear_moe_pending_counts(self.unwrap(self.model))

    def _configure_inference_dataloaders(self, infer_splits: set[str]) -> None:
        for split in sorted(infer_splits):
            existing = self.config.dataloader.get(split)
            split_cfg = dict(existing) if isinstance(existing, Mapping) else {}
            split_cfg.setdefault("batch_size", 1)
            split_cfg.setdefault("shuffle", False)
            split_cfg.setdefault("drop_last", False)
            self.config.dataloader[split] = split_cfg

    def _build_model_pipeline(self, *, exclude_score: bool = False) -> ModelPipeline[Any, Any]:
        if self._registration is None:
            raise ValueError("cannot construct a ModelPipeline without a registered model architecture")
        registration = _resolve_pipeline_registration(
            self._registration.id, self.config.infer.task, exclude_score=exclude_score
        )
        target_model = cast(Model, self.unwrap(self.model))
        pipeline_processor = copy.copy(self.processor).to(device=self.device, dtype=self._infer_dtype)
        pipeline_class = cast(Callable[..., ModelPipeline[Any, Any]], registration.pipeline)
        return pipeline_class(
            model=target_model,
            processor=pipeline_processor,
            source=self._repository,
        )

    def _require_pipeline(self, *, exclude_score: bool = False) -> Pipeline:
        if self.pipeline is None:
            self.pipeline = self._build_model_pipeline(exclude_score=exclude_score)
        if isinstance(self.pipeline, ModelPipeline):
            self.pipeline.processor.to(device=self.device, dtype=self._infer_dtype)
        return self.pipeline

    def _configured_eval_metrics(self) -> tuple[str, ...]:
        metrics = tuple(self.config.eval.metrics)
        if not metrics and self.config.eval.predictions:
            metrics = DEFAULT_EVAL_METRICS
        return metrics

    def _should_evaluate_objective(self) -> bool:
        return (
            self._training is not None and self.config.eval.objective is not False and not self.config.eval.predictions
        )

    def _resolve_evaluation_steps(self, split: str, steps: int | None) -> int:
        if steps is None:
            total_steps = self.steps
            if total_steps is None:
                raise ValueError("cannot infer evaluation steps: step budget is unavailable; pass `steps`")
            resolved = max(total_steps // 20, 1)
            if split in self.dataloaders:
                loader_len = self._loader_length(self.dataloaders[split])
                if loader_len is not None and loader_len > 0:
                    resolved = min(resolved, loader_len)
        else:
            resolved = steps
        if resolved < 0:
            raise ValueError(f"invalid steps: expected a non-negative value, got {resolved}")
        return resolved

    def _resolve_eval_case_budget(self, split: str, steps: int) -> int:
        batch_size = 1
        if split in self.dataloaders:
            loader_bs = getattr(self.dataloaders[split], "batch_size", None)
            if isinstance(loader_bs, int) and loader_bs > 0:
                batch_size = loader_bs
        else:
            split_dl = self.config.dataloader.get(split)
            cfg_bs = (split_dl.get("batch_size") if isinstance(split_dl, Mapping) else None) or (
                self.config.dataloader.get("batch_size")
            )
            if isinstance(cfg_bs, int) and cfg_bs > 0:
                batch_size = cfg_bs
        return steps * batch_size * self.world_size

    def _active_eval_model(self) -> nn.Module:
        target = self.ema if self.ema is not None else self.model
        unwrapped = self.unwrap(target)
        inner = getattr(unwrapped, "module", None)
        if not isinstance(unwrapped, Model) and isinstance(inner, nn.Module):
            unwrapped = self.unwrap(inner)
        return unwrapped

    def _resolve_evaluation_pipeline(self) -> tuple[Pipeline, list[tuple[nn.Module, bool]]]:
        pipeline = self._require_pipeline(exclude_score=True)
        restorations: list[tuple[nn.Module, bool]] = []
        seen: set[int] = set()
        for candidate in (self.ema, self.model):
            if isinstance(candidate, nn.Module) and id(candidate) not in seen:
                seen.add(id(candidate))
                restorations.append((candidate, candidate.training))
                candidate.eval()

        if not isinstance(pipeline, ModelPipeline):
            return pipeline, restorations

        active_model = self._active_eval_model()
        if id(active_model) not in seen:
            seen.add(id(active_model))
            restorations.append((active_model, active_model.training))
            active_model.eval()

        if self.ema is not None and pipeline.model is not active_model:
            # Preserve the selected workflow and its options while evaluating the shadow weights.
            pipeline = copy.copy(pipeline)
            pipeline.model = active_model
        return pipeline, restorations

    def _inference_backend(self) -> dict[str, object]:
        r"""Describe this runner's model execution settings."""
        return inference_backend(
            self.device, dtype=self._infer_dtype, precision=self.precision, backend=self.config.backend
        )

    def _write_eval_output(self, output: str, splits: Mapping[str, Any]) -> None:
        r"""Keep the scoring environment separate from any online inference."""
        destination = Path(output).expanduser().resolve()
        if destination.suffix.lower() != ".json":
            destination /= "evaluation.json"
        report: dict[str, Any] = {"ofoldx_version": __version__, "device": str(self.device), "splits": splits}
        if self._configured_eval_metrics():
            report["score_backend"] = runtime_info((self.device,))
            if not self.config.eval.predictions:
                report["inference_backend"] = self._inference_backend()
        else:
            report["score_backend"] = self._inference_backend()
        publish_json(destination, report)

    def _merge_split_evaluation(
        self,
        split: str,
        result: RoundDict,
        *,
        run_objective: bool,
        metrics: Sequence[str],
        result_index: int,
        max_cases: int | None,
    ) -> RoundDict:
        if not metrics:
            return result
        flat_metrics, split_report = self._evaluate_split_metrics(split, metrics, max_cases=max_cases)
        if run_objective:
            objective_scalars = {
                str(key): float(value) for key, value in plain_dict(result).items() if isinstance(value, (int, float))
            }
            if objective_scalars:
                split_report["summary"]["objective"] = objective_scalars
        result.update(flat_metrics)
        if flat_metrics:
            self.write_result(RoundDict(flat_metrics), split, result_index)
        self._eval_reports[split] = split_report
        if (
            not self._in_top_level_evaluate
            and self.config.eval.output
            and self.is_main_process
            and self._publishes_outputs
        ):
            self._write_eval_output(self.config.eval.output, self._eval_reports)
        return result

    def _evaluate_split_metrics(
        self,
        split: str,
        metrics: Sequence[str],
        *,
        max_cases: int | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        if split not in self.config.data or self.config.data[split].source is None:
            raise ValueError(f"data.{split}.source is required for evaluation")
        split_config = self.config.data[split]
        dataset = self.datasets.get(split)
        records = dataset.records if dataset is not None else resolve_records(split_config.source)
        if max_cases is not None:
            records = records[: max(0, max_cases)]
        allow_incomplete = bool(self.config.infer.allow_incomplete)
        predictions_source = self.config.eval.predictions
        saved_index = (
            index_saved_predictions(predictions_source, records, allow_incomplete=allow_incomplete)
            if predictions_source
            else None
        )

        pipeline: Pipeline | None = None
        include_msa = True
        msa_loader = None
        restorations: list[tuple[nn.Module, bool]] = []
        if saved_index is None:
            pipeline, restorations = self._resolve_evaluation_pipeline()
            include_msa = not isinstance(pipeline, FoldPipeline) or pipeline.supports_msa
            if include_msa:
                msa_loader = (
                    dataset.msa_loader
                    if dataset is not None
                    else build_msa_loader(split_config.msa_index, split_config.msa_root)
                )

        indices = InferenceShardSampler(len(records), num_replicas=self.world_size, rank=self.rank)

        local_evaluations: list[CaseEvaluation] = []
        try:
            with torch.no_grad():
                for case_idx in indices:
                    record = records[case_idx]
                    input_error = None
                    candidates: Sequence[PredictionCandidate[Structure | None]]
                    if saved_index is not None:
                        reference = record.load_reference(assembly=split_config.assembly)
                        saved_rows = saved_index.get(record.name, [])
                        if not saved_rows and not allow_incomplete:
                            raise ValueError(f"Missing saved predictions for evaluation case {record.name!r}")
                        loaded: list[PredictionCandidate[Structure | None]] = []
                        load_errors: list[str] = []
                        for row in saved_rows:
                            try:
                                structure = load_structure(str(row.structure))
                            except (OSError, OFoldXError) as exc:
                                if not allow_incomplete:
                                    raise
                                load_errors.append(f"{type(exc).__name__}: {exc}")
                                structure = None
                            loaded.append(
                                PredictionCandidate(row.seed, row.sample, row.ranking_score, structure, row.eligible)
                            )
                        candidates = loaded
                        if load_errors:
                            input_error = "; ".join(load_errors)
                    else:
                        assert pipeline is not None
                        case = record.load_input(
                            assembly=split_config.assembly,
                            msa_loader=msa_loader,
                            include_msa=include_msa,
                            allow_incomplete=allow_incomplete,
                        )
                        input_error = case.error
                        if input_error is not None and case.structure is None and record.target_path is None:
                            # The failed input is also the implicit reference. Keep the case without reopening it.
                            local_evaluations.append(
                                CaseEvaluation(
                                    index=record.index,
                                    case_id=record.name,
                                    reference_path=record.reference_path,
                                    top1=dict.fromkeys(metrics),
                                    best=dict.fromkeys(metrics),
                                    error=input_error,
                                )
                            )
                            continue
                        reference = record.load_reference(assembly=split_config.assembly, structure=case.structure)
                        prediction = self._infer_case(
                            pipeline,
                            case,
                            output_dir=None,
                            allow_incomplete=allow_incomplete,
                        )
                        candidates = extract_record_candidates(prediction)
                    evaluation = evaluate_case_candidates(
                        case_index=record.index,
                        case_id=record.name,
                        reference_path=record.reference_path,
                        reference=reference,
                        candidates=candidates,
                        metrics=metrics,
                        device=self.device,
                    )
                    if input_error is not None:
                        evaluation = replace(evaluation, error=input_error)
                    local_evaluations.append(evaluation)
        finally:
            for module, was_training in reversed(restorations):
                module.train(was_training)

        if self.distributed and dist.is_available() and dist.is_initialized():
            gathered: list[list[CaseEvaluation] | None] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local_evaluations)
            all_evaluations = [item for group in gathered if group is not None for item in group]
        else:
            all_evaluations = local_evaluations
        return summarize_case_evaluations(all_evaluations, metrics)

    def _infer_case(
        self,
        pipeline: Pipeline,
        case: InferenceCase,
        *,
        output_dir: Path | None,
        allow_incomplete: bool,
    ) -> InferenceRecord:
        if case.error is not None:
            return InferenceRecord(
                index=case.index,
                case_id=case.name,
                structure_path=case.structure_path,
                results={},
                failures=(InferenceFailure(case_id=case.name, error=case.error),),
            )
        assert case.structure is not None

        if isinstance(pipeline, FoldPipeline) and case.templates is not None and not pipeline.supports_templates:
            message = "Template evidence requires a template-capable folding pipeline"
            if not allow_incomplete:
                raise ValueError(message)
            return InferenceRecord(
                index=case.index,
                case_id=case.name,
                structure_path=case.structure_path,
                results={},
                failures=(InferenceFailure(case_id=case.name, error=f"ValueError: {message}"),),
            )

        options = dict(self.config.infer.options)
        if isinstance(pipeline, FoldPipeline) and not pipeline.supports_sampling_steps:
            options.pop("num_sampling_steps", None)
        msa = None if (isinstance(pipeline, FoldPipeline) and not pipeline.supports_msa) else case.msa
        if msa is not None:
            options["msa"] = msa
        if case.templates is not None:
            options["templates"] = case.templates

        single = options.pop("seed", None)
        seeds = self.config.infer.seeds if single is None else (single,)
        if self._infer_generator is not None:
            options["generator"] = self._infer_generator
        accepts_seed = _pipeline_accepts_seed(pipeline)
        if seeds and not accepts_seed:
            raise ValueError(f"{type(pipeline).__name__} does not accept an explicit inference seed")
        default_seed = self.config.seed if accepts_seed and self._infer_generator is None else None
        seed_plan: Sequence[int | None] = seeds or (default_seed,)

        results: dict[int | None, Any] = {}
        failures: list[InferenceFailure] = []
        expected_samples = options.get("num_samples") if isinstance(options.get("num_samples"), int) else None
        if expected_samples is not None and isinstance(pipeline, FoldPipeline):
            expected_samples = pipeline.prediction_count(expected_samples)

        if not self._publishes_outputs:
            output_dir = None
        progress = None
        if output_dir is not None and self._inference_signature is not None and None not in seed_plan:
            progress = CaseProgress(output_dir, case, self._inference_signature, options)
        proposals: dict[int | None, SeedCandidates[SavedPrediction | None]] = {}
        resumed = False
        for seed in seed_plan:
            if progress is not None and seed is not None:
                saved = progress.load(seed)
                if saved is not None:
                    proposals[seed] = saved
                    resumed = True
                    continue
            call_kwargs = dict(options)
            if seed is not None:
                call_kwargs["seed"] = seed
            try:
                with self.infer_context():
                    result = pipeline(case.structure, **call_kwargs)
            except OFoldXError as error:
                if not allow_incomplete:
                    raise
                failures.append(
                    InferenceFailure(case_id=case.name, seed=seed, error=f"{type(error).__name__}: {error}")
                )
                continue

            if (
                expected_samples is not None
                and isinstance(result, FoldResult)
                and len(result.predictions) != expected_samples
            ):
                raise ValueError(f"Expected {expected_samples} predictions, got {len(result.predictions)}")

            results[seed] = result
            if output_dir is not None:
                saved = write_seed_predictions(
                    result,
                    seed=seed,
                    case_id=case.name,
                    case_index=case.index,
                    output_dir=output_dir,
                    definitions=case.definitions,
                    failures=failures if allow_incomplete else None,
                )
                if saved is not None:
                    proposals[seed] = saved
                    if progress is not None and seed is not None and all(row is not None for row, _ in saved.rows):
                        progress.save(seed, saved)

        predictions = tuple(rank_saved_predictions(proposals))
        retained_results = {} if resumed or (self.distributed and output_dir is not None) else results
        return InferenceRecord(
            index=case.index,
            case_id=case.name,
            structure_path=case.structure_path,
            results=retained_results,
            predictions=predictions,
            failures=tuple(failures),
        )

    def _inference_output_dir(self, split: str) -> Path | None:
        r"""Resolve the output directory for one configured inference split."""
        if not self.config.infer.output:
            return None
        output_dir = Path(self.config.infer.output).expanduser().resolve()
        if len(self.infer_splits) > 1:
            output_dir /= f"split-{quote(split, safe='')}"
        return output_dir

    def _stream_and_publish(
        self,
        iterator: Iterator[list[InferenceRecord]],
        output_dir: Path,
    ) -> Iterator[list[InferenceRecord]]:
        r"""Yield each batch while collecting only its manifest metadata."""
        collected: list[InferenceRecord] = []
        for batch in iterator:
            collected.extend(replace(item, results={}) for item in batch)
            yield batch
        if not self.distributed:
            publish_inference_manifests(output_dir, collected)
            return

        gathered: list[list[InferenceRecord] | None] | None = (
            [None] * dist.get_world_size() if self.is_main_process else None
        )
        dist.gather_object(collected, gathered, dst=0)
        if gathered is not None:
            records = [item for group in gathered if group is not None for item in group]
            publish_inference_manifests(output_dir, sorted(records, key=lambda record: record.index))

    def _build(self, registration: ModelRegistration) -> tuple[Model, Processor]:
        values = {
            key: value
            for key, value in self.config.model.items()
            if key not in {"architecture", "pretrained", "revision"}
        }
        processor_class = cast(Callable[..., Processor], registration.processor)
        config_class = registration.processor.config_class
        processor_values = dict(self.config.processor)
        if config_class is None and processor_values:
            raise ValueError(f"{registration.id} has a configuration-free Processor; drop the processor overrides")

        from_model = getattr(registration.processor, "from_model", None)
        has_processor_defaults = registration.processor.model_config_defaults is not Processor.model_config_defaults
        if from_model is None or config_class is None or has_processor_defaults:
            processor = processor_class() if config_class is None else processor_class(config_class(processor_values))
            model_config = registration.model.config_class({**processor.model_config_defaults(), **values})
            return registration.model(model_config), processor

        model = registration.model(registration.model.config_class(values))
        processor = cast(Processor, from_model(model))
        if not processor_values:
            return model, processor

        defaults = cast(Config, processor.config)
        merged = Config(defaults.dict()).merge(processor_values)
        return model, processor_class(config_class(merged.dict()), device=processor.device, dtype=processor.dtype)

    def _execution_data(self, data: Any) -> Any:
        r"""Prepare objective-specific model arguments for training and evaluation."""
        assert self._training is not None
        teacher_input = self._training.teacher_input
        if teacher_input is None:
            return data
        data = self.to_device(data)
        inputs = data["input"]
        arguments = inputs if isinstance(inputs, Mapping) and "input" in inputs else {"input": inputs}
        model = self.unwrap(self.model)
        prepared = teacher_input(arguments["input"], data["target"]["target"], model)
        return {**data, "input": {**arguments, **prepared}}

    def _set_loader_epoch(self, loader: Any, epoch: int) -> None:
        sampler = getattr(loader, "sampler", None)
        if isinstance(sampler, WeightedEpochSampler):
            epoch = max(epoch, sampler.epoch)
        super()._set_loader_epoch(loader, epoch)
        if isinstance(loader, StepProxyLoader):
            return
        loader.dataset.set_epoch(epoch)


def _identity_collate(batch: list[Any]) -> list[Any]:
    return batch


def _runner_collate(
    batch: list[Any],
    *,
    collate_fn: Callable[[list[Any]], dict[str, Any]],
    forward: Mapping[str, Any],
) -> Any:
    if batch and isinstance(batch[0], InferenceCase):
        return batch
    return collate_with_context(batch, collate_fn=collate_fn, forward=forward)


def configured_split_roles(config: RunnerConfig) -> tuple[set[str], set[str], set[str]]:
    all_splits = set(config.data.keys())
    train_splits = (
        set(Runner._sorted_unique(config.train_splits)) if config.train_splits is not None else ({"train"} & all_splits)
    )
    infer_splits = (
        set(Runner._sorted_unique(config.infer_splits))
        if config.infer_splits is not None
        else ({"infer"} & (all_splits - train_splits))
    )
    eval_splits = (
        set(Runner._sorted_unique(config.evaluate_splits))
        if config.evaluate_splits is not None
        else (all_splits - train_splits - infer_splits)
    )
    return train_splits, eval_splits, infer_splits


def _resolve_model_source(
    config: RunnerConfig,
) -> tuple[ModelRegistration | None, ResolvedRepository | None, dict[str, object]]:
    r"""Select one snapshot and validate any declared architecture before deciding which losses to run."""
    model, infer = config.model, config.infer
    source = model.pretrained or infer.pipeline
    if not source:
        return MODELS.lookup(model.architecture), None, {}
    if model.pretrained and infer.pipeline and model.pretrained != infer.pipeline:
        first, second = classify_reference(model.pretrained), classify_reference(infer.pipeline)
        if not (isinstance(first, Path) and isinstance(second, Path) and first.resolve() == second.resolve()):
            raise ValueError("model.pretrained and infer.pipeline must refer to the same repository")
    if model.revision and infer.revision and model.revision != infer.revision:
        raise ValueError("model.revision and infer.revision must agree")
    if config.processor:
        raise ValueError("a repository loads its published Processor config; drop the processor overrides")
    overrides = sorted(key for key in model if key not in {"architecture", "pretrained", "revision"})
    if overrides:
        raise ValueError(f"a repository loads its published Model config; drop the model override(s) {overrides}")

    repository = resolve_repository(
        source, revision=model.revision or infer.revision, allow_patterns=(*MODEL_METADATA, "pipeline.json")
    )
    if repository.commit:
        if model.pretrained or model.revision:
            model.revision = repository.commit
        if infer.pipeline or infer.revision:
            infer.revision = repository.commit
    if (repository.path / "pipeline.json").is_file() and not (repository.path / "model.json").is_file():
        if model.architecture:
            raise ValueError("a composite pipeline has no single model.architecture")
        return None, repository, {}

    registration, values = model_values(repository.path)
    if model.architecture and model.architecture.lower() != registration.id:
        raise ValueError(
            f"model.architecture {model.architecture!r} does not match repository architecture {registration.id!r}"
        )
    return registration, repository, values


def _resolve_pipeline_registration(
    architecture: str,
    task: str | None,
    *,
    exclude_score: bool = False,
) -> PipelineRegistration:
    if task is not None:
        return PIPELINES.for_model(architecture, task)
    matches = [
        registration for registration in PIPELINES.values() if registration.model_architecture == architecture.lower()
    ]
    if exclude_score and len(matches) > 1:
        non_score = [registration for registration in matches if registration.task != "score"]
        if non_score:
            matches = non_score
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"architecture {architecture!r} has no registered default Pipeline; set `infer.task`")
    tasks = ", ".join(sorted(registration.task for registration in matches))
    raise ValueError(f"architecture {architecture!r} supports multiple tasks ({tasks}); set `infer.task`")


def plain_dict(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): plain_dict(v) for k, v in value.items()}
    if isinstance(value, Tensor):
        value = float(value.detach().cpu().item()) if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [plain_dict(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def _pipeline_accepts_seed(pipeline: Pipeline) -> bool:
    parameters = inspect.signature(pipeline.__call__).parameters
    return "seed" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _prepare(
    processor: Any,
    structure: Structure,
    *,
    target_source: Literal["structure", "objective"],
    target: Structure | None = None,
    **options: Any,
) -> tuple[Any, Any]:
    r"""Prepare one example using the target source declared by its scientific objective."""
    if target_source == "objective":
        if target is not None:
            raise ValueError(
                "this objective derives supervision from its input; an independent structure target is invalid"
            )
        prepared, truth = processor.prepare(structure, **options)
    else:
        prepared, truth = processor.prepare(structure, target=structure if target is None else target, **options)
    return prepared.features, truth
