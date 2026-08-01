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

from ..data.crop import Cropper
from ..data.structure import Structure
from ..errors import OFoldXError
from ..hub import (
    PIPELINE_METADATA,
    PROCESSOR_METADATA,
    ResolvedRepository,
    load_json_object,
    load_model,
    load_processor,
    model_values,
    resolve_repository,
)
from ..models.base import Model, Processor
from ..models.registry import MODELS, ModelRegistration
from ..models.training import TrainingSpec
from ..modules.backend import Backend
from ..modules.moe import clear_moe_pending_counts, prepare_moe_optimizer_step
from ..pipelines import PIPELINES, CompositePipeline, FoldPipeline, ModelPipeline, Pipeline, PipelineTask
from ..pipelines.loading import load_pipeline
from ..results import FoldResult
from .config import DEFAULT_EVAL_METRICS, RunnerConfig
from .dataset import InferenceCase, InferenceDataset, SampledStructureDataset, StructureDataset, collate_with_context
from .evaluate import (
    CaseEvaluation,
    build_msa_loader,
    evaluate_case_candidates,
    extract_record_candidates,
    index_saved_predictions,
    load_evaluation_case,
    resolve_evaluation_specs,
    summarize_case_evaluations,
)
from .infer import (
    InferenceFailure,
    InferenceRecord,
    InferenceShardSampler,
    SavedPrediction,
    publish_inference_manifests,
    publish_json,
    resolve_infer_dtype,
    write_case_predictions,
)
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
        config.boot()

        train_splits, eval_splits, infer_splits = _configured_split_roles(config)
        training_enabled = config.get("training") is not False
        active_train_splits = train_splits if training_enabled else set()

        pipeline_source = config.infer.get("pipeline")
        pretrained_source = config.model.get("pretrained")
        architecture_source = config.model.get("architecture")
        predictions_source = config.eval.get("predictions")

        if predictions_source and config.eval.objective is True:
            raise ValueError("eval.objective cannot be enabled when scoring offline eval.predictions")
        if config.eval.objective is False and eval_splits and not config.eval.metrics and not predictions_source:
            raise ValueError("enable eval.objective or specify eval.metrics for evaluation splits")

        is_offline_eval = bool(
            predictions_source and not pipeline_source and not pretrained_source and not architecture_source
        )
        if not active_train_splits and not config.checkpoint and not config.resume and not config.pretrained:
            config.ckpt.enabled = False
            config.ckpt.backend = "file"

        self.pipeline = None
        self._ema_pipeline: tuple[int, ModelPipeline[Any, Any]] | None = None
        self._eval_reports: dict[str, Any] = {}
        self._in_top_level_evaluate = False
        self._training: TrainingSpec | None = None
        self._registration: ModelRegistration | None = None
        self._repository: ResolvedRepository | None = None
        self._infer_dtype = resolve_infer_dtype(config.infer.dtype)

        if is_offline_eval:
            self._objective_enabled = False
            super().__init__(config)
            self.model = nn.Identity()
            self.cropper = cropper
            self.collate_fn = _identity_collate
            return

        objective_available = _source_has_training_objective(
            pipeline_source=pipeline_source,
            pretrained_source=pretrained_source,
            architecture_source=architecture_source,
            revision=config.infer.get("revision") or config.model.get("revision"),
        )
        if active_train_splits or (training_enabled and config.get("optim")):
            wants_objective = True
        elif eval_splits and not predictions_source:
            if config.eval.objective is not None:
                wants_objective = bool(config.eval.objective)
            elif config.eval.metrics:
                wants_objective = objective_available
            else:
                wants_objective = True
        else:
            wants_objective = False

        self._objective_enabled = wants_objective
        is_pipeline_only = not wants_objective and bool(
            infer_splits
            or config.infer.get("pipeline")
            or config.infer.get("task")
            or (eval_splits and config.eval.metrics and not predictions_source)
        )

        if is_pipeline_only and (pipeline_source or pretrained_source):
            if dict(config.processor):
                raise ValueError("a repository loads its published Processor config; drop the processor overrides")
            overrides = sorted(key for key in config.model if key not in {"architecture", "pretrained", "revision"})
            if overrides:
                raise ValueError(
                    f"a repository loads its published Model config; drop the model override(s) {overrides}"
                )
            source = pipeline_source or pretrained_source
            revision = config.infer.get("revision") or config.model.get("revision")
            loaded = _load_runner_pipeline(
                cast(str, source),
                task=cast(PipelineTask | None, config.infer.get("task")),
                revision=revision,
                dtype=self._infer_dtype,
                exclude_score=bool(config.eval.metrics and not infer_splits),
                backend=cast(Backend, config.backend),
            )
            if loaded.source is not None and loaded.source.commit:
                if pipeline_source:
                    config.infer.revision = loaded.source.commit
                else:
                    config.model.revision = loaded.source.commit
            super().__init__(config)
            self.pipeline = loaded
            if isinstance(loaded, ModelPipeline):
                self.model = loaded.model
                self.processor = loaded.processor
            elif isinstance(loaded, CompositePipeline):
                self.model = _CompositeModelContainer(loaded)
            self.cropper = cropper
            self.collate_fn = _identity_collate
            self.model.eval()
            self._configure_inference_dataloaders(infer_splits)
            self.datasets.update(self.build_datasets())
            return

        if pipeline_source and not pretrained_source and not architecture_source:
            pretrained_source = pipeline_source

        repository = None
        model_config = config.model
        if pretrained_source:
            if dict(config.processor):
                raise ValueError("a repository loads its published Processor config; drop the processor overrides")
            overrides = sorted(key for key in model_config if key not in {"architecture", "pretrained", "revision"})
            if overrides:
                raise ValueError(
                    f"a repository loads its published Model config; drop the model override(s) {overrides}"
                )
            resolved = resolve_repository(
                pretrained_source,
                revision=model_config.get("revision") or config.infer.get("revision"),
                allow_patterns=PROCESSOR_METADATA,
            )
            registration, _ = model_values(resolved.path)
            selected = model_config.get("architecture")
            if selected and selected.lower() != registration.id:
                raise ValueError(
                    f"model.architecture {selected!r} does not match repository architecture {registration.id!r}"
                )
            if resolved.commit:
                config.model.revision = resolved.commit
            repository = resolved
        else:
            registration = MODELS.lookup(model_config["architecture"])

        training = registration.training
        if self._objective_enabled:
            if training is None:
                raise ValueError(f"architecture {registration.id!r} has no built-in Runner objective")
            if config.ddp.get("find_unused_parameters") is None:
                config.ddp.find_unused_parameters = training.find_unused_parameters

        super().__init__(config)
        self._registration = registration
        self._repository = repository
        self.model, self.processor = self._build(registration, repository)
        MODELS.for_pair(cast(Model, self.model), self.processor)
        self.processor.validate_model_input_layout(cast(Model, self.model))
        cast(Model, self.model).set_backend(cast(Backend, config.backend))
        if config.gradient_checkpointing:
            cast(Model, self.model).gradient_checkpointing_enable()

        self._training = training
        if self._objective_enabled and training is not None:
            self.criterion = training.criterion(cast(Model, self.model), self.processor)
            forward = dict(training.forward or ())
            forward.update(config.forward)
            self.collate_fn = partial(
                _runner_collate,
                collate_fn=training.collate,
                forward=forward,
            )
            if active_train_splits:
                self.model.train()
            else:
                self.model.eval()
        else:
            self.collate_fn = _identity_collate
            self.model.eval()

        needs_pipeline = bool(
            infer_splits
            or config.infer.get("task")
            or is_pipeline_only
            or (eval_splits and config.eval.metrics and not predictions_source)
        )
        if needs_pipeline:
            self.pipeline = self._build_model_pipeline(exclude_score=bool(config.eval.metrics and not infer_splits))

        self.cropper = cropper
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
        train_splits, _eval_splits, infer_splits = _configured_split_roles(self.config)
        splits = set(self.datasets) | set(self.config.data)
        if not splits:
            return []
        excluded = set(self.train_splits) | set(self.infer_splits) | train_splits | infer_splits
        return sorted(split for split in splits if split not in excluded)

    def materialize_model(self) -> None:
        r"""Materialize the root model, Pipeline processors, or OFoldX-owned compile regions."""
        if not self._objective_enabled:
            if self.pipeline is not None:
                self.pipeline.to(device=self.device, dtype=self._infer_dtype)
                if self.compiler.enabled:
                    for model in _leaf_models(self.pipeline):
                        if self.config.compile.scope == "regions":
                            self._compile_owned_regions(model)
                        else:
                            self.compile_model(model)
            elif self.model is not None:
                self.model = self.materialize_model_values(self.model)
            if self.ema is not None:
                self.ema = self.ema.to(self.device)
            return

        if self.config.compile.scope == "model" or not self.compiler.enabled:
            super().materialize_model()
        else:
            if self.config.stack != "ddp":
                raise NotImplementedError("regional compilation currently requires the ddp runner stack")

            # Regional compilation skips only the root model compile. The caller's
            # DDP policy must still cover DDP construction; PyTorch selects its
            # reducer there, before the regional callables compile lazily.
            with self.compiler.ddp_optimizer():
                compile_enabled = self.compiler.config.enabled
                self.compiler.config.enabled = False
                try:
                    super().materialize_model()
                finally:
                    self.compiler.config.enabled = compile_enabled

            self._compile_owned_regions(cast(Model, self.unwrap(self.model)))

        if isinstance(self.pipeline, ModelPipeline):
            self.pipeline.processor.to(device=self.device, dtype=self._infer_dtype)

    def compile_model(self, model: nn.Module) -> nn.Module:
        r"""Compile models shared with a Pipeline in place."""
        if (
            self.compiler.enabled
            and not self.config.compile.regions
            and self.pipeline is not None
            and any(leaf is model for leaf in _leaf_models(self.pipeline))
        ):
            self.compiler.compile_modules((model,))
            return model
        return super().compile_model(model)

    def optimizer_step(self) -> bool:
        if self.model is not None:
            prepare_moe_optimizer_step(self.unwrap(self.model))
        success = super().optimizer_step()
        if self._training is not None and self._training.after_optimizer_step is not None:
            self._training.after_optimizer_step(self.unwrap(self.model), success)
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

        if self.config.eval.output and (not self.distributed or self.is_main_process):
            if metrics:
                report_splits = {
                    split: self._eval_reports[split] for split in target_splits if split in self._eval_reports
                }
                _write_eval_output(self.config.eval.output, {"splits": report_splits})
            else:
                _write_eval_output(self.config.eval.output, {"splits": _plain_dict(result)})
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
    ) -> list[InferenceRecord] | Iterator[list[InferenceRecord]]:
        r"""
        Run Pipeline inference on ``split`` and publish optional output manifests.

        When ``infer.output`` is configured, candidate structures are written under
        ``structures/`` during ``infer_step`` and ``predictions.jsonl`` /
        ``inference-failures.jsonl`` are published atomically once all batches complete.
        Multiple configured splits use separate ``split-<name>/`` output directories.
        For distributed streaming, exhaust the iterator on every rank to publish the manifests.
        """
        self._require_pipeline()
        output_dir = self._inference_output_dir(split)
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

    def build_evaluation_dataloader(self, split: str) -> Any:
        source = dict(self.dataloaders.items())[split]
        dataset = getattr(source, "dataset", None)
        if not isinstance(dataset, StructureDataset):
            return super().build_evaluation_dataloader(split)

        eval_dataset = copy.copy(dataset)
        eval_dataset._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        sampler: Any = self.build_datasampler(eval_dataset, split=split, shuffle=False)
        seed = torch.initial_seed() if self.config.seed is None else int(self.config.seed) + int(self.rank)
        orig_gen = getattr(source, "generator", None)
        gen = torch.Generator().manual_seed(orig_gen.initial_seed() if orig_gen is not None else seed)
        kwargs: dict[str, Any] = {
            name: getattr(source, name)
            for name in (
                "num_workers",
                "collate_fn",
                "pin_memory",
                "timeout",
                "worker_init_fn",
                "multiprocessing_context",
                "prefetch_factor",
                "persistent_workers",
                "pin_memory_device",
                "in_order",
                "snapshot_every_n_steps",
            )
            if hasattr(source, name)
        }
        kwargs["generator"] = gen
        kwargs.update(
            sampler=sampler,
            batch_size=source.batch_size,
            drop_last=source.drop_last,
        )
        loader_cls = cast(Callable[..., Any], type(source))
        return loader_cls(eval_dataset, **kwargs)

    def build_datasampler(self, dataset: Any, *, split: str, shuffle: bool) -> Any:
        if isinstance(dataset, InferenceDataset):
            if self.distributed:
                num_replicas, rank = self.world_size, self.rank
                if self.fault_tolerance is not None:
                    num_replicas, rank = self.fault_tolerance.data_parallel_info(num_replicas, rank)
                return InferenceShardSampler(len(dataset), num_replicas=num_replicas, rank=rank)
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
        train_splits, _eval_splits, infer_splits = _configured_split_roles(self.config)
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

            if not self._objective_enabled:
                continue
            if self._training is None:
                raise ValueError(f"split {split!r} requires an architecture with a built-in Runner objective")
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

    def _build_model_pipeline(
        self,
        *,
        exclude_score: bool = False,
        model: Model | None = None,
    ) -> ModelPipeline[Any, Any]:
        if self._registration is None:
            raise ValueError("cannot construct a ModelPipeline without a registered model architecture")
        registration = _resolve_pipeline_registration(
            self._registration.id,
            self.config.infer.get("task"),
            exclude_score=exclude_score,
        )
        target_model = cast(Model, self.unwrap(self.model)) if model is None else model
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
        return self._objective_enabled and self.config.eval.objective is not False and not self.config.eval.predictions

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
        num_replicas = 1
        if self.distributed:
            num_replicas, _ = self.world_size, self.rank
            if self.fault_tolerance is not None:
                num_replicas, _ = self.fault_tolerance.data_parallel_info(num_replicas, 0)
        return steps * batch_size * max(num_replicas, 1)

    def _active_eval_model(self) -> nn.Module:
        target = self.ema if self.ema is not None else self.model
        unwrapped = self.unwrap(target)
        inner = getattr(unwrapped, "module", None)
        if not isinstance(unwrapped, Model) and isinstance(inner, nn.Module):
            unwrapped = self.unwrap(inner)
        return unwrapped

    def _resolve_evaluation_pipeline(self) -> tuple[Pipeline, list[tuple[nn.Module, bool]]]:
        restorations: list[tuple[nn.Module, bool]] = []
        seen: set[int] = set()
        for candidate in (self.ema, self.model):
            if isinstance(candidate, nn.Module) and id(candidate) not in seen:
                seen.add(id(candidate))
                restorations.append((candidate, candidate.training))
                candidate.eval()

        if isinstance(self.pipeline, CompositePipeline):
            return self.pipeline, restorations

        active_model = self._active_eval_model()
        if id(active_model) not in seen:
            seen.add(id(active_model))
            restorations.append((active_model, active_model.training))
            active_model.eval()

        if isinstance(self.pipeline, ModelPipeline) and self.pipeline.model is active_model:
            self.pipeline.processor.to(device=self.device, dtype=self._infer_dtype)
            return self.pipeline, restorations

        if self.ema is not None and isinstance(active_model, Model):
            if self._ema_pipeline is None or self._ema_pipeline[0] != id(active_model):
                self._ema_pipeline = (
                    id(active_model),
                    self._build_model_pipeline(exclude_score=True, model=active_model),
                )
            ema_pipeline = self._ema_pipeline[1]
            ema_pipeline.processor.to(device=self.device, dtype=self._infer_dtype)
            return ema_pipeline, restorations

        pipeline = self._require_pipeline(exclude_score=True)
        return pipeline, restorations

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
                str(key): float(value) for key, value in _plain_dict(result).items() if isinstance(value, (int, float))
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
            and (not self.distributed or self.is_main_process)
        ):
            _write_eval_output(self.config.eval.output, {"splits": dict(self._eval_reports)})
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
        specs = resolve_evaluation_specs(cast(str, split_config.source))
        if max_cases is not None:
            specs = specs[: max(0, max_cases)]
        predictions_source = self.config.eval.predictions
        saved_index = index_saved_predictions(predictions_source, specs) if predictions_source else None

        pipeline: Pipeline | None = None
        include_msa = True
        msa_loader = None
        restorations: list[tuple[nn.Module, bool]] = []
        if saved_index is None:
            pipeline, restorations = self._resolve_evaluation_pipeline()
            include_msa = not isinstance(pipeline, FoldPipeline) or pipeline.supports_msa
            msa_loader = build_msa_loader(split_config)

        if self.distributed:
            num_replicas, rank = self.world_size, self.rank
            if self.fault_tolerance is not None:
                num_replicas, rank = self.fault_tolerance.data_parallel_info(num_replicas, rank)
            indices = list(InferenceShardSampler(len(specs), num_replicas=num_replicas, rank=rank))
        else:
            indices = list(range(len(specs)))

        allow_incomplete = bool(self.config.infer.allow_incomplete)
        local_evaluations: list[CaseEvaluation] = []
        try:
            with torch.no_grad():
                for case_idx in indices:
                    spec = specs[case_idx]
                    case, reference = load_evaluation_case(
                        spec,
                        assembly=split_config.assembly,
                        msa_loader=msa_loader,
                        include_msa=include_msa,
                        load_input=(saved_index is None),
                    )
                    if saved_index is not None:
                        saved_rows = saved_index.get(spec.name, [])
                        if not saved_rows and not allow_incomplete:
                            raise ValueError(f"Missing saved predictions for evaluation case {spec.name!r}")
                        candidates = [
                            (
                                seed_lbl,
                                sample_lbl,
                                rank_score,
                                load_evaluation_case(
                                    replace(spec, reference_path=str(pred_path)),
                                    load_input=False,
                                )[1],
                            )
                            for seed_lbl, sample_lbl, rank_score, pred_path in saved_rows
                        ]
                    else:
                        assert pipeline is not None and case is not None
                        record = self._infer_case(
                            pipeline,
                            case,
                            output_dir=None,
                            allow_incomplete=allow_incomplete,
                        )
                        candidates = extract_record_candidates(record)
                    local_evaluations.append(
                        evaluate_case_candidates(
                            case_index=spec.index,
                            case_id=spec.name,
                            reference_path=spec.reference_path,
                            reference=reference,
                            candidates=candidates,
                            metrics=metrics,
                            device=self.device,
                        )
                    )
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

        seeds = self.config.infer.seeds
        accepts_seed = _pipeline_accepts_seed(pipeline)
        if seeds:
            seed_plan: Sequence[int | None] = seeds
        elif "seed" in options:
            seed_plan = (int(options.pop("seed")),)
        elif "generator" not in options and accepts_seed and self.config.seed is not None:
            seed_plan = (int(self.config.seed),)
        else:
            seed_plan = (None,)

        results: dict[int | None, Any] = {}
        predictions: list[SavedPrediction] = []
        failures: list[InferenceFailure] = []
        expected_samples = options.get("num_samples") if isinstance(options.get("num_samples"), int) else None
        if expected_samples is not None and isinstance(pipeline, FoldPipeline):
            expected_samples = pipeline.prediction_count(expected_samples)

        for seed in seed_plan:
            call_kwargs = dict(options)
            if seed is not None and accepts_seed:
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
                saved, write_failures = write_case_predictions(
                    result,
                    case_id=case.name,
                    case_index=case.index,
                    seed=seed,
                    output_dir=output_dir,
                    allow_incomplete=allow_incomplete,
                )
                predictions.extend(saved)
                failures.extend(write_failures)

        retained_results = {} if (self.distributed and output_dir is not None) else results
        return InferenceRecord(
            index=case.index,
            case_id=case.name,
            structure_path=case.structure_path,
            results=retained_results,
            predictions=tuple(predictions),
            failures=tuple(failures),
        )

    def _compile_owned_regions(self, model: Model) -> None:
        r"""Compile the region groups declared by one native model."""
        groups = model.compilation_region_groups()
        if not groups:
            raise ValueError(f"{type(model).__name__} does not define compilation regions")
        for group in groups:
            self.compiler.compile_modules(group)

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

    def _build(
        self,
        registration: ModelRegistration,
        repository: ResolvedRepository | None,
    ) -> tuple[Model, Processor]:
        if repository is not None:
            loaded_processor = load_processor(repository)
            model = load_model(repository)
            return model, loaded_processor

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


class _CompositeModelContainer(nn.Module):
    r"""Lightweight ``nn.Module`` wrapper holding leaf models of a ``CompositePipeline``."""

    def __init__(self, pipeline: CompositePipeline) -> None:
        super().__init__()
        self.models = nn.ModuleList(_leaf_models(pipeline))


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


def _configured_split_roles(config: RunnerConfig) -> tuple[set[str], set[str], set[str]]:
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


def _resolve_pipeline_registration(
    architecture: str,
    task: str | None,
    *,
    exclude_score: bool = False,
) -> Any:
    if task is not None:
        return PIPELINES.for_model(architecture, task)
    MODELS.lookup(architecture)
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


def _load_runner_pipeline(
    source: str,
    *,
    task: PipelineTask | None,
    revision: str | None,
    dtype: torch.dtype | None,
    exclude_score: bool = False,
    backend: Backend,
) -> Pipeline:
    resolved = resolve_repository(
        source,
        revision=revision,
        allow_patterns=(*PIPELINE_METADATA, "model.json"),
    )
    if task is None and not (resolved.path / "pipeline.json").exists():
        architecture = load_json_object(resolved.path / "model.json").get("architecture")
        if not isinstance(architecture, str):
            raise TypeError("model.json architecture must be a string")
        task = _resolve_pipeline_registration(architecture, None, exclude_score=exclude_score).task
    return load_pipeline(resolved, task=task, dtype=dtype, backend=backend)


def _source_has_training_objective(
    *,
    pipeline_source: str | None,
    pretrained_source: str | None,
    architecture_source: str | None,
    revision: str | None,
) -> bool:
    if architecture_source:
        return MODELS.lookup(architecture_source).training is not None
    source = pretrained_source or pipeline_source
    if not source:
        return False
    resolved = resolve_repository(
        source,
        revision=revision,
        allow_patterns=(*PIPELINE_METADATA, "model.json"),
    )
    if not (resolved.path / "model.json").exists():
        return False
    architecture = load_json_object(resolved.path / "model.json").get("architecture")
    if not isinstance(architecture, str):
        return False
    return MODELS.lookup(architecture).training is not None


def _plain_dict(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain_dict(v) for k, v in value.items()}
    if isinstance(value, Tensor):
        return float(value.detach().cpu().item()) if value.numel() == 1 else value.detach().cpu().tolist()
    return value


def _write_eval_output(output: str, payload: Mapping[str, Any]) -> Path:
    destination = Path(output).expanduser().resolve()
    if destination.suffix.lower() != ".json":
        destination = destination / "evaluation.json"
    publish_json(destination, payload)
    return destination


def _pipeline_accepts_seed(pipeline: Pipeline) -> bool:
    parameters = inspect.signature(pipeline.__call__).parameters
    return "seed" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _leaf_models(pipeline: Pipeline) -> list[Model]:
    if isinstance(pipeline, ModelPipeline):
        return [pipeline.model]
    if isinstance(pipeline, CompositePipeline):
        models: list[Model] = []
        seen: set[int] = set()
        for child in pipeline.components.values():
            for model in _leaf_models(child):
                if id(model) not in seen:
                    seen.add(id(model))
                    models.append(model)
        return models
    return []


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
