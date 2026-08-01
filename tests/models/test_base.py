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

r"""Behavior of ofoldx.models.base."""

from __future__ import annotations

import chanfig
import pytest
import torch
from torch import nn

from ofoldx.models.base import Model, Processor
from ofoldx.modules.compilation import HomogeneousBlockRegions


class DummyOperator(nn.Module):
    def __init__(self, backend: str = "auto") -> None:
        super().__init__()
        self.backend = backend


class RepeatedModule(HomogeneousBlockRegions, nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList((DummyOperator(), DummyOperator()))


class NestedRepeatedModule(HomogeneousBlockRegions, nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList((RepeatedModule(), DummyOperator()))


class UnownedModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList((DummyOperator(),))


class DummyModel(Model):
    config_class = chanfig.Config

    def __init__(self) -> None:
        super().__init__(chanfig.Config())
        self.operator = DummyOperator("eager")
        self.repeated = RepeatedModule()
        self.unowned = UnownedModule()
        self.post_init()


class TestModel:
    def test_backend_default(self) -> None:
        model = DummyModel()
        assert model.backend == "auto"
        assert model.operator.backend == "eager"

    @pytest.mark.parametrize("backend", ["auto", "eager", "sdpa", "oops", "cueq", "apex", "deepspeed"])
    def test_set_backend(self, backend: str) -> None:
        model = DummyModel()
        assert model.set_backend(backend) is model
        assert model.backend == backend
        assert model.operator.backend == backend

    def test_gradient_checkpointing(self) -> None:
        model = DummyModel()
        assert not model.is_gradient_checkpointing
        assert model.gradient_checkpointing_enable() is model
        assert model.is_gradient_checkpointing
        assert model.gradient_checkpointing_disable() is model
        assert not model.is_gradient_checkpointing

    def test_compilation_regions(self) -> None:
        model = DummyModel()
        assert model.compilation_region_groups() == (tuple(model.repeated.blocks),)

        model.repeated = NestedRepeatedModule()
        with pytest.raises(ValueError, match="contain one another"):
            model.compilation_region_groups()


class TestProcessor:
    def test_device_and_dtype(self) -> None:
        processor = Processor()
        assert processor.device == torch.device("cpu")
        assert processor.dtype == torch.float32

        processor = Processor(device="meta", dtype=torch.float64)
        assert processor.to() is processor
        assert processor.device == torch.device("meta")
        assert processor.dtype == torch.float64

        processor.to(device="cpu", dtype=torch.float32)
        assert processor.device == torch.device("cpu")
        assert processor.dtype == torch.float32

    @pytest.mark.parametrize("dtype", [torch.int64, torch.complex64])
    def test_invalid_dtype(self, dtype: torch.dtype) -> None:
        with pytest.raises(TypeError, match="floating-point torch dtype"):
            Processor(dtype=dtype)

        processor = Processor()
        with pytest.raises(TypeError, match="floating-point torch dtype"):
            processor.to(device="meta", dtype=dtype)

        assert processor.device == torch.device("cpu")
        assert processor.dtype == torch.float32
