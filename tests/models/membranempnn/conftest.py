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

import pytest
import torch

from ofoldx.models.membranempnn import (
    MembraneMpnnConfig,
    MembraneMpnnModel,
    MembraneMpnnPipeline,
    MembraneMpnnProcessor,
    MembraneMpnnProcessorConfig,
)


@pytest.fixture
def designer() -> MembraneMpnnPipeline:
    torch.manual_seed(1016)
    config = MembraneMpnnConfig(
        label_mode="per_residue", hidden_size=8, num_encoder_blocks=1, num_decoder_blocks=1, num_neighbors=2
    )
    return MembraneMpnnPipeline(
        model=MembraneMpnnModel(config).eval(),
        processor=MembraneMpnnProcessor(MembraneMpnnProcessorConfig(label_mode="per_residue")),
    )
