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

r"""Behavior of ofoldx.models.registry."""

from __future__ import annotations

import pytest

from ofoldx.models import Model
from ofoldx.models.registry import ModelRegistry
from tests.pipelines.repository import RepositoryModel, RepositoryProcessor


class TestModelRegistry:
    def test_missing_config_class(self) -> None:
        class Incomplete(Model):
            pass

        registry = ModelRegistry()
        with pytest.raises(AttributeError, match="config_class"):
            registry.register("family", model=Incomplete, processor=RepositoryProcessor)
        registry.register("family", model=RepositoryModel, processor=RepositoryProcessor)
        assert registry.model_for_config(RepositoryModel().config) is RepositoryModel

    def test_remove_config_default(self) -> None:
        class Alternative(RepositoryModel):
            pass

        registry = ModelRegistry()
        model, processor = RepositoryModel(), RepositoryProcessor()
        registry.register("family.first", model=RepositoryModel, processor=RepositoryProcessor)
        registry.register("second", model=Alternative, processor=RepositoryProcessor)
        assert registry.model_for_config(model.config) is RepositoryModel

        del registry["family.first"]
        assert registry.model_for_config(model.config) is Alternative
        with pytest.raises(KeyError):
            registry.for_pair(model, processor)

        registry.register("family.first", model=RepositoryModel, processor=RepositoryProcessor)
        assert registry.for_pair(model, processor).id == "family.first"
        assert registry.model_for_config(model.config) is Alternative
