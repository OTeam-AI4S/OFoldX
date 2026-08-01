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

r"""Automatic Model and Processor factories."""

from __future__ import annotations

from os import PathLike
from typing import TYPE_CHECKING, cast

import chanfig
import torch

from ..functions.backend import Backend
from .base import Model, Processor, validate_floating_dtype
from .registry import MODELS

if TYPE_CHECKING:
    from ..hub import ResolvedRepository


class AutoModel:
    r"""
    Construct a registered Model from a config or repository.

    Repository loads default to CPU. Omitting ``dtype`` preserves the restored model dtypes.
    """

    def __new__(  # type: ignore[misc]
        cls,
        source: chanfig.Config | str | PathLike[str] | ResolvedRepository,
        *,
        revision: str | None = None,
        token: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: Backend | None = None,
    ) -> Model:
        r"""Construct from a configuration or load from a local or Hub repository."""
        if isinstance(source, chanfig.Config):
            if revision is not None or token is not None:
                raise ValueError("revision and token apply only to repositories")
            return cls.from_config(source, device=device, dtype=dtype, backend=backend)
        from ..hub import MODEL_METADATA, resolve_repository
        from ..hub.model import load_model

        repository = resolve_repository(source, revision=revision, allow_patterns=MODEL_METADATA, token=token)
        model = load_model(repository, device=device, dtype=dtype, token=token)
        if backend is not None:
            model.set_backend(backend)
        return model

    @classmethod
    def from_config(
        cls,
        config: chanfig.Config,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: Backend | None = None,
    ) -> Model:
        r"""
        Construct the Model registered for an exact config class.

        Omitting ``device`` and ``dtype`` keeps the placement chosen by the model constructor.
        """
        validate_floating_dtype(dtype)
        model_class = MODELS.model_for_config(config)
        model = model_class(config)
        if device is not None or dtype is not None:
            model.to(device=device, dtype=dtype)
        if backend is not None:
            model.set_backend(backend)
        return model

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str] | ResolvedRepository,
        *,
        revision: str | None = None,
        token: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        backend: Backend | None = None,
    ) -> Model:
        r"""
        Load the Model declared by a local or Hugging Face repository.

        Repository loads default to CPU. Omitting ``dtype`` preserves the restored model dtypes.
        """
        if isinstance(pretrained_model_name_or_path, chanfig.Config):
            raise TypeError("from_pretrained requires a repository, not a model configuration")
        return cls(
            pretrained_model_name_or_path, revision=revision, token=token, device=device, dtype=dtype, backend=backend
        )


class AutoProcessor:
    r"""
    Load a registered Processor from a repository.

    Repository loads default to CPU. Omitting ``dtype`` preserves the saved processor output dtype.
    """

    def __new__(  # type: ignore[misc]
        cls,
        repository: str | PathLike[str] | ResolvedRepository,
        *,
        revision: str | None = None,
        token: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Processor:
        r"""Load the registered Processor from a local or Hub repository."""
        from ..hub import PROCESSOR_METADATA, resolve_repository
        from ..hub.model import load_processor

        resolved = resolve_repository(repository, revision=revision, allow_patterns=PROCESSOR_METADATA, token=token)
        return load_processor(resolved, device=device, dtype=dtype)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str] | ResolvedRepository,
        *,
        revision: str | None = None,
        token: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Processor:
        r"""
        Load the Processor declared by a local or Hugging Face repository.

        Repository loads default to CPU. Omitting ``dtype`` preserves the saved processor output dtype.
        """
        return cast(
            Processor, cls(pretrained_model_name_or_path, revision=revision, token=token, device=device, dtype=dtype)
        )
