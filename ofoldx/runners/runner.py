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

r"""Unified training and evaluation for architectures with grounded objectives."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Literal, cast

import danling as dl
import torch
from chanfig import Config
from danling.data import StepProxyLoader
from torch import Tensor
from torch.utils.data import DistributedSampler

from ..data.crop import Cropper
from ..data.structure import Structure
from ..hub import PROCESSOR_METADATA, ResolvedRepository, model_values, resolve_repository
from ..hub.model import _load_model, _load_processor
from ..model import Model
from ..models.registry import MODELS, ModelRegistration
from ..modules.backend import Backend
from ..processor import Processor
from .config import RunnerConfig
from .dataset import SampledStructureDataset, StructureDataset, collate_with_context
from .sampling import WeightedEpochSampler, read_sampling_index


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


class Runner(dl.Runner):
    r"""
    Train and evaluate one registered architecture from a single config.

    Every split uses the same ``processor.prepare`` sample interface, returning prepared
    input and a separate typed target. The objective declares whether truth comes from
    an independent structure (the source by default) or from its own input-corruption
    protocol. The Runner adds its automatic cropper only to training splits.

    Runner checkpoints are training artifacts: ``.pth`` files retain model or
    training state, while a native inference repository also records its Processor.
    Export the trained Model and retained Processor as a native repository before
    loading a prediction Pipeline:

    ```python
    from ofoldx import pipeline, save_model

    save_model("./trained-model", model=runner.unwrap(runner.model), processor=runner.processor)
    predictor = pipeline("design", model="./trained-model")
    result = predictor(structure)
    ```

    The task and scientific input follow the trained architecture; this example
    uses a sequence-design Model.

    When building from configuration, a paired processor factory supplies model-dependent defaults.
    Explicit processor options override those defaults.
    Processors can supply model defaults for feature dimensions they determine.

    Args:
        config: Runner, model, processor, and dataset configuration.
        cropper: Optional structural-token crop policy applied only to training splits.
    """

    config: RunnerConfig
    model: Model
    processor: Processor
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

        repository = None
        model_config = config.model
        if model_config.get("pretrained"):
            if dict(config.processor):
                raise ValueError("a repository loads its published Processor config; drop the processor overrides")
            overrides = sorted(key for key in model_config if key not in {"architecture", "pretrained", "revision"})
            if overrides:
                raise ValueError(
                    f"a repository loads its published Model config; drop the model override(s) {overrides}"
                )
            resolved = resolve_repository(
                model_config["pretrained"],
                revision=model_config.get("revision"),
                allow_patterns=PROCESSOR_METADATA,
            )
            registration, values = model_values(resolved.path)
            selected = model_config.get("architecture")
            if selected and selected != registration.id:
                raise ValueError(
                    f"model.architecture {selected!r} does not match repository architecture {registration.id!r}"
                )
            if resolved.commit:
                config.model.revision = resolved.commit
            repository = resolved, values
        else:
            registration = MODELS.lookup_model(model_config["architecture"])

        training = registration.training
        if training is None:
            raise ValueError(f"architecture {registration.id!r} has no built-in Runner objective")
        if config.ddp.get("find_unused_parameters") is None:
            config.ddp.find_unused_parameters = training.find_unused_parameters

        super().__init__(config)
        self.model, self.processor = self._build(registration, repository)
        MODELS.for_pair(self.model, self.processor)
        self.processor.validate_model_input_layout(self.model)
        self.model.set_backend(cast(Backend, config.backend))
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.criterion = training.criterion(self.model, self.processor)
        forward = dict(training.forward or ())
        forward.update(config.forward)
        self.collate_fn = partial(
            collate_with_context,
            collate_fn=training.collate,
            forward=forward,
        )
        self._training = training
        self.cropper = cropper
        self.model.train()
        self.datasets.update(self.build_datasets())

    def materialize_model(self) -> None:
        r"""Materialize the root model or its OFoldX-owned compile regions."""
        if self.config.compile.scope == "model" or not self.compiler.enabled:
            super().materialize_model()
            return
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

        model = cast(Model, self.unwrap(self.model))
        groups = model.compilation_region_groups()
        if not groups:
            raise ValueError(f"{type(model).__name__} does not define compilation regions")
        for group in groups:
            self.compiler.compile_modules(group)

    def _build(
        self,
        registration: ModelRegistration,
        repository: tuple[ResolvedRepository, dict[str, object]] | None,
    ) -> tuple[Model, Processor]:
        if repository is not None:
            resolved, values = repository
            loaded_processor = _load_processor(resolved, registration.processor, device=None, dtype=None)
            model = _load_model(resolved, registration, values, device=torch.device("cpu"), dtype=None, token=None)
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
        if from_model is None or config_class is None:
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
        teacher_input = self._training.teacher_input
        if teacher_input is None:
            return data
        data = self.to_device(data)
        inputs = data["input"]
        arguments = inputs if isinstance(inputs, Mapping) and "input" in inputs else {"input": inputs}
        model = self.unwrap(self.model)
        prepared = teacher_input(arguments["input"], data["target"]["target"], model)
        return {**data, "input": {**arguments, **prepared}}

    def optimizer_step(self) -> bool:
        success = super().optimizer_step()
        callback = self._training.after_optimizer_step
        if callback is not None:
            callback(self.unwrap(self.model), success)
        return success

    def train_step(self, data: Any) -> tuple[Any, Tensor | None]:
        return super().train_step(self._execution_data(data))

    def evaluate_step(self, data: Any) -> tuple[Any, Tensor | None]:
        return super().evaluate_step(self._execution_data(data))

    def infer_step(self, data: Any) -> list[Any]:
        r"""
        State that the Runner does not predict.

        A forward call means something different in each family --- logits here, one
        denoising step at a sampled noise level there --- so no single step yields a
        prediction. The Pipeline that owns the family does.
        """
        raise NotImplementedError(
            "the Runner trains and evaluates; export a native repository with "
            "save_model(directory, model=runner.unwrap(runner.model), processor=runner.processor), "
            "then load it with ofoldx.pipeline(...) to predict"
        )

    def _set_loader_epoch(self, loader: Any, epoch: int) -> None:
        sampler = getattr(loader, "sampler", None)
        if isinstance(sampler, WeightedEpochSampler):
            epoch = max(epoch, sampler.epoch)
        super()._set_loader_epoch(loader, epoch)
        if isinstance(loader, StepProxyLoader):
            return
        loader.dataset.set_epoch(epoch)

    def build_datasampler(self, dataset: Any, *, split: str, shuffle: bool) -> Any:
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
        processor = partial(_prepare, self.processor, target_source=self._training.target_source)

        datasets: dict[str, Any] = {}
        for split, split_config in self.config.data.items():
            source = split_config.source
            if source is None:
                raise ValueError(f"data.{split}.source is required")
            sampling = split_config.sampling
            processor_kwargs = dict(split_config.processing)
            dataset_options = {
                "assembly": split_config.assembly,
                "msa_index": split_config.msa_index,
                "msa_root": split_config.msa_root,
            }
            is_train_split = split in self.train_splits or (self.config.train_splits is None and split == "train")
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
