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

r"""Model and Processor registration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import import_module
from importlib.util import find_spec
from typing import Any, Generic, Literal, NamedTuple, TypeVar, cast

import chanfig
from torch import Tensor

from .base import Model, Processor

_ARCHITECTURE_PACKAGES = {
    "abodybuilder2": "immunebuilder",
    "nanobodybuilder2": "immunebuilder",
    "tcrbuilder2": "immunebuilder",
    "tcrbuilder2_plus": "immunebuilder",
}


class TrainingSpec(NamedTuple):
    r"""Training operations provided by a registered model and processor."""

    collate: Callable[[list[Any]], dict[str, Any]]
    criterion: Callable[[Model, Processor], Callable[[Any, Any], Tensor]]
    target_source: Literal["structure", "objective"] = "structure"
    find_unused_parameters: bool = False
    forward: Mapping[str, Any] | None = None
    teacher_input: Callable[..., Mapping[str, Any]] | None = None
    after_optimizer_step: Callable[[Model, bool], None] | None = None


class ModelRegistration(NamedTuple):
    r"""
    Classes registered under one architecture ID.

    Attributes:
        id: Canonical lowercase architecture ID stored in model metadata.
        model: Registered model class.
        processor: Registered processor class.
        training: Training operations for this architecture, if available.
    """

    id: str
    model: type[Model]
    processor: type[Processor]
    training: TrainingSpec | None = None


def import_builtin(id: str) -> None:
    r"""
    Import the built-in family that owns an architecture or Pipeline ID, if one does.

    A family registers its IDs when its package is imported, and names each of them
    after itself, so the owner is the longest underscore-delimited prefix of ``id``
    that names a package under ``ofoldx.models``. IDs whose family package uses another name are listed
    explicitly. An ID belonging to anyone else names none and imports nothing, leaving
    the caller to fail on the ID it was actually given.

    Args:
        id: Architecture or Pipeline identifier (matched case-insensitively).
    """
    name = id.lower()
    owner = _ARCHITECTURE_PACKAGES.get(name)
    if owner is not None:
        import_module(f"{__package__}.models.{owner}")
        return
    while name:
        # A prefix that is not one identifier cannot name a family package, and asking
        # find_spec for it would look for the dotted parents it reads into instead.
        if name.isidentifier():
            spec = find_spec(f"{__package__}.models.{name}")
            if spec is not None and spec.submodule_search_locations is not None:
                import_module(spec.name)
                return
        name = name.rpartition("_")[0]


_Registration = TypeVar("_Registration")


class Registry(chanfig.FlatDict, Generic[_Registration]):
    r"""Keep identifiers atomic and in registration order, including IDs containing dots."""

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str) and not self.is_registered(key):
            import_builtin(key)
        return self.is_registered(key)

    def is_registered(self, key: object) -> bool:
        r"""Check the current entries without discovering the family during its own registration."""
        return super().__contains__(key.lower() if isinstance(key, str) else key)

    def get(self, key: Any, default: Any = None) -> Any:
        return super().get(key.lower() if isinstance(key, str) else key, default)

    def set(self, name: str, value: _Registration) -> None:
        super().set(name.lower(), value)

    def delete(self, name: str) -> None:
        super().delete(name.lower())

    def pop(self, name: str, *args: Any) -> Any:
        return super().pop(name.lower(), *args)

    def __getitem__(self, key: Any) -> _Registration:
        return cast(_Registration, super().__getitem__(key))

    def lookup(self, name: str, default: Any = chanfig.registry.Null) -> _Registration:
        r"""Return a registration by ID, importing the owning family on a miss."""
        registration = self.get(name)
        if registration is not None:
            return cast(_Registration, registration)
        if default is chanfig.registry.Null or default is None:
            raise ValueError(f"Component {name.lower()} is not registered.")
        return cast(_Registration, default)


class ModelRegistry(Registry[ModelRegistration]):
    r"""Case-insensitive registry of Model, Processor, and configuration identities."""

    def register(
        self,
        id: str,
        *,
        model: type[Model],
        processor: type[Processor],
        training: TrainingSpec | None = None,
    ) -> ModelRegistration:
        r"""
        Register one architecture, retaining the first Model default for its Config.

        Explicit architecture IDs may share a Config class. Repository loading uses
        the canonical registered ID; Config-only construction retains its first binding.

        Args:
            id: Architecture ID stored in model metadata (canonicalized to lowercase).
            model: Model class implementing the architecture.
            processor: Processor class producing the model's inputs.
            training: Training operations for this architecture, if available.
        """
        if id == "":
            raise ValueError("model architecture id must be nonempty")

        canonical = id.lower()
        if self.is_registered(canonical):
            raise ValueError(f"model architecture id is already registered: {id!r}")
        if any(item.model is model and item.processor is processor for item in self.values()):
            raise ValueError("Model/Processor pair is already registered")

        # Resolve the required class before making it visible to other config lookups.
        _ = model.config_class
        registration = ModelRegistration(canonical, model, processor, training)
        self[canonical] = registration
        return registration

    def model_for_config(self, config: chanfig.Config) -> type[Model]:
        r"""Return the first registered Model for the exact configuration class."""
        for item in self.values():
            if item.model.config_class is type(config):
                return item.model
        raise KeyError(type(config))

    def for_pair(self, model: Model, processor: Processor) -> ModelRegistration:
        r"""Return the registration matching both objects' exact classes."""
        for item in self.values():
            if item.model is type(model) and item.processor is type(processor):
                return item
        raise KeyError((type(model), type(processor)))


#: Global registry of OFoldX model architectures.
MODELS = ModelRegistry()
