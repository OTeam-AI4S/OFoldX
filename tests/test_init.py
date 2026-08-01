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

import subprocess
import sys
from pathlib import Path

import pytest

import ofoldx


class TestPackage:
    def test_version(self):
        assert isinstance(ofoldx.__version__, str)
        assert ofoldx.__version__
        assert ofoldx.version == ofoldx.__version__

    def test_unknown_attribute(self):
        with pytest.raises(AttributeError):
            _ = ofoldx.missing_attribute

    def test_public_exports(self):
        script = """
import sys

import ofoldx

public = {"AutoModel", "Structure", "pipeline"}
assert public <= set(dir(ofoldx))
assert "torch" not in sys.modules

namespace = {}
exec("from ofoldx import *", namespace)
assert public <= namespace.keys()
assert "import_module" not in namespace
"""
        subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], check=True)
