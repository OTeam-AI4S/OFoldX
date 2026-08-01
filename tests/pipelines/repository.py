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

from typing import cast

import chanfig
import torch
from torch import nn

from ofoldx.models.base import Model, Processor
from ofoldx.pipelines import ComponentSpec, CompositePipeline, FoldPipeline, ModelPipeline, Pipeline


class RepositoryConfig(chanfig.Config):
    width: int = 3


class RepositoryProcessorConfig(chanfig.Config):
    scale: int = 1


class RepositoryModel(Model):
    config_class = RepositoryConfig

    def __init__(self, config: RepositoryConfig | None = None) -> None:
        config = RepositoryConfig() if config is None else config
        super().__init__(config)
        self.weight = nn.Parameter(torch.arange(config.width, dtype=torch.float32))
        self.bias = nn.Parameter(torch.arange(config.width, dtype=torch.float32) + config.width)


class RepositoryProcessor(Processor):
    config_class = RepositoryProcessorConfig
    config: RepositoryProcessorConfig

    def __init__(
        self,
        config: RepositoryProcessorConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(device=device, dtype=dtype)
        self.config = RepositoryProcessorConfig() if config is None else config


class RepositoryModelPipeline(ModelPipeline[Model, Processor], FoldPipeline):
    model_architecture = "test_repository"

    def prepare(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.processor.config.scale

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.model.weight + self.model.bias

    def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return output

    def fold(self, input: torch.Tensor) -> torch.Tensor:
        prepared = self.prepare(input)
        return self.postprocess(prepared, self.forward(prepared))


class CompositeChildPipeline(RepositoryModelPipeline):
    pass


class ShiftedChildPipeline(CompositeChildPipeline):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) + 2.0


class RepositoryCompositePipeline(CompositePipeline, FoldPipeline):
    component_layout = (
        ComponentSpec("root", "root"),
        ComponentSpec("child", "child"),
    )

    def __init__(
        self,
        *,
        root: Pipeline,
        child: Pipeline,
    ) -> None:
        super().__init__({"root": root, "child": child})

    @property
    def root(self) -> CompositeChildPipeline:
        return cast(CompositeChildPipeline, self.components["root"])

    @property
    def child(self) -> CompositeChildPipeline:
        return cast(CompositeChildPipeline, self.components["child"])

    def prepare(self, input: torch.Tensor) -> torch.Tensor:
        return self.root.prepare(input)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = self.root.postprocess(input, self.root.forward(input))
        return self.child(output)

    def postprocess(self, input: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return output

    def fold(self, input: torch.Tensor) -> torch.Tensor:
        prepared = self.prepare(input)
        return self.postprocess(prepared, self.forward(prepared))
