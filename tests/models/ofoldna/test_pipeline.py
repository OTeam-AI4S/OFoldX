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

r"""Behavior of ofoldx.models.ofoldna.pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx import pipeline
from ofoldx.chemistry.construction import Recipe, build_system, polymer_sequence
from ofoldx.data.molecular import MonomerType
from ofoldx.data.structure import Structure
from ofoldx.models.ofoldna import (
    OFoldNAModel,
    OFoldNAPipeline,
    OFoldNAProcessor,
    OFoldNASamplingOutput,
    OFoldNATfgGuidance,
)


class TestOFoldNAPipeline:
    def test_fold_repository(self, tmp_path, library, ofoldna_config):
        config = ofoldna_config(
            atom_features={"element_vocab_size": 131, "atom_name_vocab_size": 67},
            max_relative_residue=35,
            max_relative_chain=3,
            template={"hidden_size": 8, "num_blocks": 1, "num_distogram_bins": 3},
            denoiser={"num_token_encoder_blocks": 1, "num_atom_encoder_blocks": 1, "num_atom_decoder_blocks": 1},
        )
        model = OFoldNAModel(config)
        OFoldNAPipeline(model=model, processor=OFoldNAProcessor.from_model(model)).save(tmp_path)
        loaded = pipeline("fold", model=tmp_path, backend="eager")
        assert isinstance(loaded, OFoldNAPipeline)
        assert loaded.model.config.max_relative_residue == 35
        assert loaded.model.config.max_relative_chain == 3
        assert loaded.processor.config.atom_features == config.atom_features
        assert loaded.processor.config.template_distogram.num_bins == 3

        system, _, _ = build_system(Recipe({"R": polymer_sequence("ACGU", MonomerType.RNA)}, {"A": "R"}), library)
        structure = Structure.unobserved(system)
        prepared = loaded.prepare(structure, secondary_structure="(..)", generator=np.random.default_rng(1016))
        options = {"num_samples": 1, "num_recycles": 1, "num_sampling_steps": 1}
        output = loaded.forward(prepared, generator=torch.Generator().manual_seed(1016), **options)
        assert isinstance(output, OFoldNASamplingOutput)
        assert output.secondary_structure_logits.shape == (1, 4, 4)

        result = loaded.postprocess(prepared, output)
        prediction = result.best_by("ranking_score")
        assert np.isnan(prediction.scores["iptm"].value)
        assert prediction.scores["ranking_score"].value == pytest.approx(0.2 * prediction.scores["ptm"].value)
        placed = prediction.structure.coordinate_mask
        assert placed.any()
        assert np.isfinite(prediction.structure.coordinates[placed]).all()
        assert np.isfinite(prediction.scores["mean_plddt"].value)

        guidance = OFoldNATfgGuidance(
            rho=0.025,
            num_inner_steps=1,
            num_projection_inner_steps=1,
            num_projection_outer_steps=1,
        )
        guided = loaded(structure, tfg_guidance=guidance, seed=1016, **options)
        assert guided.predictions[0].structure.coordinate_mask.any()
