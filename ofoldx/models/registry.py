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

from importlib import import_module
from importlib.util import find_spec
from typing import Any, NamedTuple, cast

import chanfig

from .base import Model, Processor
from .training import TrainingSpec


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
    that names a package here. An ID belonging to anyone else names none and imports
    nothing, leaving the caller to fail on the ID it was actually given.

    Args:
        id: Architecture or Pipeline identifier (matched case-insensitively).
    """
    name = id.lower()
    while name:
        # A prefix that is not one identifier cannot name a family package, and asking
        # find_spec for it would look for the dotted parents it reads into instead.
        if name.isidentifier():
            spec = find_spec(f"{__package__}.{name}")
            if spec is not None and spec.submodule_search_locations is not None:
                import_module(spec.name)
                return
        name = name.rpartition("_")[0]


class ModelRegistry(chanfig.Registry):
    r"""Case-insensitive registry of Model, Processor, and configuration identities."""

    def __init__(self) -> None:
        super().__init__()
        self.setattr("_pairs", {})
        self.setattr("_config_models", {})

    def register(  # type: ignore[override]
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
        self._import_builtin(canonical)
        if super().__contains__(canonical):
            raise ValueError(f"model architecture id is already registered: {id!r}")

        pair = (model, processor)
        pairs: dict[tuple[type[Model], type[Processor]], ModelRegistration] = self.getattr("_pairs")
        if pair in pairs:
            raise ValueError("Model/Processor pair is already registered")

        config_class = model.config_class
        registration = ModelRegistration(canonical, model, processor, training)
        self.set(canonical, registration)
        pairs[pair] = registration
        config_models: dict[type[chanfig.Config], type[Model]] = self.getattr("_config_models")
        config_models.setdefault(config_class, model)
        return registration

    def get(self, key: Any, default: Any = None) -> Any:
        if isinstance(key, str):
            canonical = key.lower()
            self._import_builtin(canonical)
            return super().get(canonical, default)
        return super().get(key, default)

    def __getitem__(self, key: Any) -> ModelRegistration:
        if isinstance(key, str):
            canonical = key.lower()
            self._import_builtin(canonical)
            return cast(ModelRegistration, super().__getitem__(canonical))
        return cast(ModelRegistration, super().__getitem__(key))

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            canonical = key.lower()
            self._import_builtin(canonical)
            return super().__contains__(canonical)
        return super().__contains__(key)

    def lookup(self, name: str, default: Any = chanfig.registry.Null) -> ModelRegistration:
        r"""Return the registration for an architecture ID (case-insensitive)."""
        return cast(ModelRegistration, super().lookup(name, default=default))

    def model_for_config(self, config: chanfig.Config) -> type[Model]:
        r"""Return the Model class registered for a configuration's exact class."""
        config_models: dict[type[chanfig.Config], type[Model]] = self.getattr("_config_models")
        return config_models[type(config)]

    def for_pair(self, model: Model, processor: Processor) -> ModelRegistration:
        r"""Return the registration matching both objects' exact classes."""
        pairs: dict[tuple[type[Model], type[Processor]], ModelRegistration] = self.getattr("_pairs")
        return pairs[type(model), type(processor)]

    def _import_builtin(self, canonical_id: str) -> None:
        if not super().__contains__(canonical_id):
            import_builtin(canonical_id)


#: Global registry of OFoldX model architectures.
MODELS = ModelRegistry()
