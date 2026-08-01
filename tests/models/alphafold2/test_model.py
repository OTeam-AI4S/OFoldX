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

"""Behavior of ofoldx.models.alphafold2.model."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ofoldx.data.tokenization import TOKEN_INDEX, TOKENS
from ofoldx.errors import InvalidRequestError
from ofoldx.models.alphafold2 import (
    AlphaFold2Config,
    alphafold2_predicted_interface_tm_score,
    alphafold2_predicted_tm_score,
)
from ofoldx.models.alphafold2.objective import AlphaFold2MaskedMsaLoss
from ofoldx.training import collate


@pytest.mark.parametrize("kind", ["monomer", "multimer"])
@torch.inference_mode()
def test_ragged_batch(kind, peptide, tiny_alphafold2):
    pipeline = tiny_alphafold2(kind, template=None)
    structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
    inputs = [pipeline.prepare(structure).features for structure in structures]
    prediction = pipeline.model(collate(inputs))

    positions = prediction.final_atom_positions.unbind(0)
    assert [coordinates.shape for coordinates in positions] == [(2, 37, 3), (3, 37, 3)]
    assert all(torch.isfinite(coordinates).all() for coordinates in positions)
    for logits in prediction.masked_msa_logits.unbind(0):
        assert logits.shape[-1] == len(TOKENS)
        assert torch.isfinite(logits[..., TOKEN_INDEX["A"]]).all()
        assert torch.isneginf(logits[..., TOKEN_INDEX["OTHER"]]).all()
        mask_logits = logits[..., TOKEN_INDEX["<mask>"]]
        assert bool(torch.isneginf(mask_logits).all()) == (kind == "multimer")


def test_ragged_training(peptide, tiny_alphafold2):
    pipeline = tiny_alphafold2("monomer")
    pipeline.model.train()
    pipeline.model.config.msa.masked_msa_enabled = True
    pipeline.model.config.msa.masked_msa_replace_fraction = 1.0
    inputs = [pipeline.prepare(peptide(*residues)).features for residues in (("ALA", "GLY"), ("ALA", "GLY", "SER"))]
    prediction = pipeline.model(collate(inputs))
    loss = AlphaFold2MaskedMsaLoss()(prediction, None)
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize("kind", ["monomer", "multimer"])
@torch.inference_mode()
def test_recycling_uses_current_config(kind, peptide, tiny_alphafold2):
    pipeline = tiny_alphafold2(kind)
    model = pipeline.model
    features = pipeline.prepare(peptide("ALA", "GLY")).features

    model.config.num_recycles = 0
    with pytest.raises(InvalidRequestError, match="num_recycles"):
        model(features)

    model.config.num_ensembles = 0
    with pytest.raises(InvalidRequestError, match="num_ensembles"):
        model(features, num_recycles=1)

    model.config.num_ensembles = 2
    output = model(features, num_recycles=1)
    assert torch.isfinite(output.final_atom_positions).all()


@torch.inference_mode()
def test_msa_availability(peptide, tiny_alphafold2):
    pipeline = tiny_alphafold2("monomer")
    value = pipeline.prepare(peptide("ALA", "GLY")).features
    value.residue_mask = torch.tensor([[1.0, 0.0]])
    value.msa_tokens = torch.tensor([[[1, 0]]])
    value.msa_deletion_counts = torch.tensor([[[3.0, 0.0]]])
    expected = pipeline.model(value)

    value.msa_tokens[0, 0, 1] = -10000
    value.msa_deletion_counts[0, 0, 1] = torch.nan
    actual = pipeline.model(value)

    torch.testing.assert_close(actual.distogram_logits, expected.distogram_logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.final_atom_positions, expected.final_atom_positions, rtol=0, atol=0)
    assert value.msa_tokens[0, 0, 1] == -10000
    assert torch.isnan(value.msa_deletion_counts[0, 0, 1])


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


@pytest.fixture(scope="class")
def tm_case(floating_dtype: torch.dtype):
    index = torch.arange(3 * 3 * 7, dtype=floating_dtype).reshape(3, 3, 7)
    logits = (index * 0.37).sin() + (index.remainder(5) * 0.173)
    weights = torch.tensor([0.25, 0.70, 1.13], dtype=floating_dtype)
    roles = torch.tensor([0, 0, 1])
    config = AlphaFold2Config({"heads": {"predicted_aligned_error": {"num_pae_bins": 7}}})
    breaks = np.linspace(0.0, 31.0, 6)
    step = breaks[1] - breaks[0]
    centers = np.r_[breaks + step / 2, breaks[-1] + 3 * step / 2]
    scale = 1.24 * (19 - 15) ** (1.0 / 3.0) - 1.8
    terms = _softmax(logits.double().numpy()) @ (1 / (1 + (centers / scale) ** 2))
    source = weights.double().numpy()
    target = np.broadcast_to(source, terms.shape)
    means = (terms * target).sum(axis=-1) / target.sum(axis=-1)
    ptm = means[np.argmax(means * source)]
    cross = target * (roles.numpy()[:, None] != roles.numpy()[None, :])
    means = (terms * cross).sum(axis=-1) / cross.sum(axis=-1)
    iptm = means[np.argmax(means * source)]
    tolerance = 2e-13 if floating_dtype == torch.float64 else 2e-6
    return logits, weights, roles, config, ptm, iptm, tolerance


class TestTmScore:
    def test_ptm(self, tm_case):
        logits, weights, _, config, expected, _, tolerance = tm_case
        score = alphafold2_predicted_tm_score(logits, weights, config, backend="eager")
        assert score == pytest.approx(expected, rel=tolerance, abs=tolerance)

    def test_iptm(self, tm_case):
        logits, weights, roles, config, _, expected, tolerance = tm_case
        score = alphafold2_predicted_interface_tm_score(logits, roles, weights, config, backend="eager")
        assert score == pytest.approx(expected, rel=tolerance, abs=tolerance)
