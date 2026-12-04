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

r"""Input preparation with OFold MSA evidence."""

import numpy as np
import pytest

from ofoldx.errors import InvalidRequestError
from ofoldx.models.ofold import OFoldProcessor
from ofoldx.msa import MSA


class TestMsaArgument:
    def test_invalid_msa_is_rejected(self, peptide) -> None:
        structure = peptide("ALA", "GLY")
        counts = np.zeros((2, 2), dtype=np.uint32)
        pool = MSA("P", ("AG", "AA"), counts, ("AG",), counts[:1])
        processor = OFoldProcessor()
        with pytest.raises(InvalidRequestError, match="expected a mapping"):
            processor.prepare_input(structure, msa="pool.a3m")  # type: ignore[arg-type]
        with pytest.raises(InvalidRequestError, match="unknown instance id"):
            processor.prepare_input(structure, msa={"missing": pool})
