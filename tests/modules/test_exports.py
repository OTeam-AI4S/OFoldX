# OFoldX
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OFoldX.

# OFoldX is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# OFoldX is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

import importlib
from pathlib import Path

import ofoldx.modules as modules


class TestModuleExports:
    def test_subpackage_all_names_resolve(self) -> None:
        root = Path(modules.__file__).parent
        for init in sorted(root.glob("*/__init__.py")):
            package = importlib.import_module(f"ofoldx.modules.{init.parent.name}")
            names = package.__all__
            for name in names:
                assert hasattr(package, name), f"ofoldx.modules.{init.parent.name}.{name}"

    def test_curated_top_level_exports(self) -> None:
        for name in ("Gvp", "GvpDropout", "GvpLayerNorm"):
            assert hasattr(modules, name)
        assert hasattr(importlib.import_module("ofoldx.modules.head"), "TokenConfidenceOutputHead")
        assert hasattr(importlib.import_module("ofoldx.modules.denoiser"), "DenoisingConditioner")
