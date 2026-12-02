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

r"""Behavior of ofoldx.models.ofantibody.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ofoldx
from ofoldx.data.molecular import ComponentRef
from ofoldx.errors import InvalidRequestError
from ofoldx.models.conditions import Hotspot
from ofoldx.models.design import PositionSelection
from ofoldx.models.ofantibody import OFAntibodyBackbonePipeline, OFAntibodyConfig, OFAntibodyModel, OFAntibodyProcessor


@pytest.fixture
def pipeline(antibody_model) -> OFAntibodyBackbonePipeline:
    return OFAntibodyBackbonePipeline(model=antibody_model, processor=OFAntibodyProcessor())


class TestOFAntibodyBackbonePipeline:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_roundtrips_across_dtypes(self, antibody_model, antibody_complex, library, tmp_path, dtype):
        config = OFAntibodyConfig(
            antibody_model.config,
            atom_features={"element_vocab_size": 131, "atom_name_vocab_size": 67},
            sampler={**antibody_model.config.sampler.dict(), "max_noise_level": 1.0},
        )
        model = OFAntibodyModel(config)
        flow = OFAntibodyBackbonePipeline(model=model, processor=OFAntibodyProcessor.from_model(model))
        flow.save(tmp_path)
        loaded = ofoldx.pipeline("design", model=tmp_path, dtype=dtype, backend="eager")
        cdr = ComponentRef("B", 1)
        result = loaded.design(
            antibody_complex,
            design=PositionSelection(components=(cdr,)),
            hotspots=(Hotspot(residues=(ComponentRef("A", 1),)),),
            library=library,
            num_candidates=2,
            seed=1016,
        )
        assert len(result.predictions) == 2
        assert result.generated_components == (cdr,)
        assert np.isfinite(float(result.best.scores["ranking_score"].value))
        assert "pae" in result.best.pair_metrics
        assert "plddt" in result.best.metrics

    @pytest.mark.parametrize(("option", "value"), [("decode_head", "unknown_head"), ("arm_routes", {"B": 1})])
    def test_refuses_invalid_options(self, pipeline, antibody_complex, library, option, value):
        design = PositionSelection(components=(ComponentRef("B", 1),))
        with pytest.raises(InvalidRequestError, match=option):
            pipeline.design(antibody_complex, design=design, library=library, **{option: value})
