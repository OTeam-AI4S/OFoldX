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

r"""Behavior of ofoldx.models.alphafold2.objective."""

from __future__ import annotations

import torch

from ofoldx.models.alphafold2.objective import AlphaFold2MaskedMsaLoss
from ofoldx.models.training import collate


class TestAlphaFold2MaskedMsaLoss:
    def test_ragged_masked_msa(self, peptide, tiny_alphafold2):
        pipeline = tiny_alphafold2("monomer")
        pipeline.model.train()
        pipeline.model.config.msa.masked_msa_enabled = True
        pipeline.model.config.msa.masked_msa_replace_fraction = 1.0
        inputs = [pipeline.prepare(peptide(*residues)).features for residues in (("ALA", "GLY"), ("ALA", "GLY", "SER"))]
        prediction = pipeline.model(collate(inputs))
        loss = AlphaFold2MaskedMsaLoss(backend="eager")(prediction, None)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [parameter.grad for parameter in pipeline.model.parameters() if parameter.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)

    def test_empty_bert_mask(self, peptide, tiny_alphafold2):
        pipeline = tiny_alphafold2("monomer")
        prediction = pipeline.model(pipeline.prepare(peptide("ALA", "GLY")).features)
        prediction.bert_mask = torch.zeros_like(prediction.bert_mask)
        loss = AlphaFold2MaskedMsaLoss(backend="eager")(prediction, None)
        assert torch.isfinite(loss) and loss.item() == 0.0
