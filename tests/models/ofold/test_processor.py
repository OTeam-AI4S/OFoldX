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

r"""Behavior of ofoldx.models.ofold.processor."""

from __future__ import annotations

import pytest

from ofoldx.errors import InvalidRequestError
from ofoldx.models.ofold import OFoldProcessor, OFoldProcessorConfig


class TestOFoldProcessor:
    def test_tfg_and_cropper(self, peptide):
        structure = peptide("ALA", "GLY")
        processor = OFoldProcessor(OFoldProcessorConfig(augment_reference_positions=False, min_evidence_chain_length=6))
        assert processor.config.min_evidence_chain_length == 6
        prepared = processor.prepare_input(structure, tfg_guidance=True)
        assert prepared.context.scope.rule == "all" and prepared.context.scope.frame == "new"
        assert prepared.features.tfg_features is not None
        with pytest.raises(InvalidRequestError):
            processor.prepare_input(structure, cropper=object())
