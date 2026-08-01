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

r"""Common lifecycle and data-preparation contracts for OFoldX models and processors."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Protocol, Self, cast

import chanfig
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .errors import RequestRef, fail
from .functions.backend.resolve import PUBLIC_BACKENDS, Backend
from .modules.compilation import CompilationRegionGroups, CompilationRegionOwner


@dataclass(frozen=True)
class PreparationSpec:
    r"""Frozen snapshot of the processor and its configuration when the input was prepared."""

    processor: str
    configuration: str


class Model(nn.Module):
    r"""
    Base class for OFoldX models.

    Args:
        config: Architecture configuration stored with the model.
    """

    config_class: ClassVar[type[chanfig.Config]]
    config: chanfig.Config
    backend: Backend

    def __init__(self, config: chanfig.Config) -> None:
        super().__init__()
        self.config = config
        self.backend = "auto"

    def post_init(self, *, backend: Backend | None = None) -> None:
        r"""
        Initialize model parameters and select a backend.

        Subclasses may override this hook when initialization requires additional
        model-wide work.

        Args:
            backend: Optional model-wide Backend selected after parameter
                initialization. ``None`` preserves each child Module's
                construction-time backend.
        """
        self.initialize_parameters()
        if backend is not None:
            self.set_backend(backend)

    def initialize_parameters(self) -> None:
        r"""
        Initialize parameters owned by the model.

        The default implementation leaves module constructors' initialization
        unchanged. Subclasses may override it for architecture-specific rules.
        """

    def repository_config(self) -> dict[str, Any]:
        r"""Return the configuration stored in a model repository."""
        return dict(self.config)

    def repository_state_dict(self) -> dict[str, Tensor]:
        r"""Return parameters owned by this repository, excluding separately referenced models."""
        return self.state_dict()

    def load_repository_state_dict(
        self,
        state_dict: Mapping[str, Tensor],
        *,
        token: str | None = None,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        r"""Strictly restore repository parameters and any explicitly referenced models."""
        self.load_state_dict(state_dict, strict=True, assign=True)

    def compilation_region_groups(self) -> CompilationRegionGroups:
        r"""Collect and validate regions declared explicitly by module owners."""
        root_modules = tuple(self.modules())
        root_module_ids = {id(module) for module in root_modules}
        groups = tuple(
            group
            for module in root_modules
            if isinstance(module, CompilationRegionOwner)
            for group in module.local_compilation_region_groups()
        )

        seen: set[int] = set()
        regions: list[nn.Module] = []
        for group in groups:
            if not group:
                raise ValueError("compilation region groups must be non-empty")
            for region in group:
                if not isinstance(region, nn.Module) or id(region) not in root_module_ids:
                    raise ValueError("compilation regions must belong to the model")
                if id(region) in seen:
                    raise ValueError("a compilation region may appear only once")
                seen.add(id(region))
                regions.append(region)

        region_ids = {id(region) for region in regions}
        for region in regions:
            descendant_ids = {id(descendant) for descendant in tuple(region.modules())[1:]}
            if descendant_ids & region_ids:
                raise ValueError("compilation regions may not contain one another")
        return groups

    def set_backend(self, backend: Backend) -> Self:
        r"""
        Select the backend used by dispatched model operators.

        Args:
            backend: Backend name. ``"auto"`` selects the best available implementation,
                while the remaining values express a model-wide provider
                preference. An operator that does not implement that provider
                uses its public default.

        Returns:
            This model.

        Raises:
            ValueError: If ``backend`` is not supported.
        """
        if backend not in PUBLIC_BACKENDS:
            raise ValueError(f"backend must be one of: {', '.join(sorted(PUBLIC_BACKENDS))}")
        self._set_backend(backend)
        self.backend = backend
        return self

    @property
    def is_gradient_checkpointing(self) -> bool:
        r"""Whether gradient checkpointing is enabled on any repeated module."""
        return any(
            hasattr(module, "gradient_checkpointing") and module.gradient_checkpointing for module in self.modules()
        )

    def gradient_checkpointing_enable(self) -> Self:
        r"""
        Enable gradient checkpointing on supported repeated modules.

        Checkpointing remains inactive in evaluation and no-grad execution.

        Returns:
            This model.

        Raises:
            ValueError: If this model has no checkpointable repeated module.
        """
        checkpoint_function = self._checkpoint_function()
        found = False
        for module in self.modules():
            if hasattr(module, "gradient_checkpointing"):
                checkpointing_module = cast(_GradientCheckpointingModule, module)
                checkpointing_module._gradient_checkpointing_func = checkpoint_function
                checkpointing_module.gradient_checkpointing = True
                found = True
        if not found:
            raise ValueError(f"{type(self).__name__} does not support gradient checkpointing")
        return self

    def gradient_checkpointing_disable(self) -> Self:
        r"""
        Disable gradient checkpointing on every repeated module.

        Returns:
            This model.
        """
        for module in self.modules():
            if hasattr(module, "gradient_checkpointing"):
                cast(_GradientCheckpointingModule, module).gradient_checkpointing = False
        return self

    def _checkpoint_function(self) -> Callable[..., object]:
        return partial(checkpoint, use_reentrant=False)

    def _set_backend(self, backend: Backend) -> None:
        for module in self.modules():
            if module is not self and hasattr(module, "backend"):
                cast(_BackendModule, module).backend = backend


class Processor:
    r"""
    Base class for task data preparation, configuration, and tensor placement.

    ``config_class`` owns the Processor's repository configuration schema.
    ``config`` stores one instance of that schema; both are ``None`` for
    configuration-free Processors.

    Args:
        device: Device used for newly created tensors. Defaults to CPU.
        dtype: Floating-point dtype used for newly created tensors. Defaults to
            ``torch.float32``.

    Notes:
        ``prepare_input`` builds the family's features and preparation context.
        ``prepare_target`` aligns a concrete truth value against that same context.
        ``prepare`` composes the two and returns an ordinary ``(input, target)`` tuple;
        its target is ``None`` when no external truth is supplied. These operations
        describe data, not train/eval/inference modes.

        The full preparation configuration is retained for provenance. Reusing a prepared input
        requires the same processor type and the same interpretation of its target labels.
        Changes to input sampling options do not alter an existing correspondence.

        Preparation and execution randomness are separate. The concrete objective
        or sampler constructs teacher history, masking, noise, and other execution
        variables using its own explicit scientific options and generator.
    """

    config_class: ClassVar[type[chanfig.Config] | None] = None
    config: chanfig.Config | None = None
    device: torch.device
    dtype: torch.dtype

    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        validate_floating_dtype(dtype)
        self.device = torch.device("cpu" if device is None else device)
        self.dtype = torch.float32 if dtype is None else dtype

    def save_files(self, directory: Path) -> None:
        r"""Write processor-owned files to a private staging directory, creating it if needed."""

    def load_files(self, directory: Path) -> None:
        r"""Restore processor-owned files from the local model snapshot."""

    @property
    def preparation_spec(self) -> PreparationSpec:
        r"""Snapshot representation settings independently of tensor placement and random-stream state."""
        values = {} if self.config is None else dict(self.config)
        return PreparationSpec(
            self._processor_name,
            json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False),
        )

    def prepare_input(self, *args: Any, **options: Any) -> Any:
        r"""
        Prepare task features and canonical correspondence.

        Concrete families expose their scientific arguments on this operation.
        """
        raise NotImplementedError(f"{type(self).__name__} has no input preparation")

    def prepare_target(self, *args: Any, **options: Any) -> Any:
        r"""
        Align truth to an existing prepared input without repeating its preparation.

        Families implement the target types supported by their scientific tasks.
        The default implementation raises an error when target preparation is not supported.
        """
        fail("model_capacity", RequestRef("target", f"{type(self).__name__} supervision"))

    def prepare(self, *args: Any, target: Any = None, **options: Any) -> tuple[Any, Any | None]:
        r"""
        Prepare input and optional truth as an ``(input, target)`` pair.

        Args:
            *args: Input values passed to ``prepare_input``.
            target: Optional truth aligned to the prepared input by ``prepare_target``.
            **options: Task options passed to ``prepare_input``.

        Returns:
            The prepared input and target. The second item is ``None`` if no target is supplied.

        Examples:
            Align labels to the same extent as the prepared input.

            >>> class SliceProcessor(Processor):
            ...     def prepare_input(self, values, *, length):
            ...         return values[:length]
            ...     def prepare_target(self, values, *, prepared):
            ...         return values[:len(prepared)]
            >>> processor = SliceProcessor()
            >>> processor.prepare("ABCD", length=2)
            ('AB', None)
            >>> processor.prepare("ABCD", length=2, target=(1, 2, 3, 4))
            ('AB', (1, 2))
        """
        prepared = self.prepare_input(*args, **options)
        truth = None if target is None else self.prepare_target(target, prepared=prepared)
        return prepared, truth

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Self:
        r"""
        Update the tensor device and dtype used by this processor.

        Args:
            device: New tensor device. ``None`` preserves the current device.
            dtype: New floating-point dtype. ``None`` preserves the current dtype.

        Returns:
            This processor after in-place placement update.
        """
        validate_floating_dtype(dtype)
        if device is not None:
            self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        return self

    def model_config_defaults(self) -> dict[str, object]:
        r"""Return model defaults derived from the processor's prepared feature layout."""
        return {}

    def validate_model_input_layout(self, model: Model) -> None:
        r"""
        Validate Processor settings that determine the Model's tensor layout.

        Most Processors have no configurable layout. Families whose Processor
        configuration changes tensor ranks or fixed dimensions override this hook.
        """

    @property
    def _processor_name(self) -> str:
        return f"{type(self).__module__}.{type(self).__qualname__}"

    def _validate_prepared(self, prepared: Any, **target_options: object) -> None:
        spec = prepared.context.spec
        if spec is None or spec.processor != self._processor_name:
            fail("value_invalid", RequestRef("prepared", "incompatible processor representation"))
        if target_options:
            original = json.loads(spec.configuration)
            for name, value in target_options.items():
                if original.get(name) != value:
                    fail("value_invalid", RequestRef("prepared", f"incompatible {name}"))


def validate_floating_dtype(dtype: torch.dtype | None) -> None:
    r"""Require a floating-point torch dtype when one is supplied."""
    if dtype is not None and (not isinstance(dtype, torch.dtype) or not dtype.is_floating_point):
        raise TypeError(f"dtype must be a floating-point torch dtype, got {dtype!r}")


class _GradientCheckpointingModule(Protocol):
    gradient_checkpointing: bool
    _gradient_checkpointing_func: Callable[..., object]


class _BackendModule(Protocol):
    backend: Backend
