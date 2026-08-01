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

"""Behavior of ofoldx.models.boltz1.model."""

import pytest
import torch

from ofoldx.errors import InvalidRequestError, UnsupportedError
from ofoldx.models.boltz1 import Boltz1Model, Boltz1Processor
from ofoldx.training import coordinate_batch, denoising_criterion


@pytest.mark.parametrize("imitate_trunk", [False, True])
def test_repository_roundtrip(tmp_path, boltz1_config, native_repository_roundtrip, peptide, imitate_trunk):
    config = boltz1_config(imitate_trunk=imitate_trunk, use_single_diffusion=True)
    config.denoiser.align_reverse_diffusion = True
    config.max_relative_residue = 3
    config.max_relative_chain = 1
    model = Boltz1Model(config).double().eval().set_backend("eager")
    processor = Boltz1Processor(dtype=torch.float64)

    loaded, loaded_processor = native_repository_roundtrip(model, processor, tmp_path / "native")
    features = loaded_processor.prepare_input(peptide("GLY", "ALA")).features
    output = loaded.sample(features, num_samples=2, num_sampling_steps=1)

    assert loaded.config.denoiser.align_reverse_diffusion
    assert (loaded.config.max_relative_residue, loaded.config.max_relative_chain) == (3, 1)
    assert output.coordinates.shape == (1, 2, features.atom_mask.shape[-1], 3)
    assert torch.isfinite(output.coordinates).all()
    assert output.plddt is not None and torch.isfinite(output.plddt).all()
    without_confidence = loaded.sample(features, num_samples=1, num_sampling_steps=1, compute_confidence=False)
    assert without_confidence.plddt is None
    confidence = loaded.confidence(features, num_samples=1, num_sampling_steps=1)
    assert confidence.plddt.shape == (1, 1, features.token_mask.shape[-1])


@torch.inference_mode()
def test_msa_availability(peptide, boltz1_config):
    torch.manual_seed(1016)
    config = boltz1_config()
    config.use_msa = True
    config.trunk.num_msa_blocks = 1
    config.trunk.use_paired_feature = True
    model = Boltz1Model(config).half().eval().set_backend("eager")
    value = Boltz1Processor().prepare_input(peptide("ALA", "GLY")).features
    value.msa_mask = torch.tensor([[[True, False]]])
    value.token_mask = torch.tensor([[True, False]])
    value.msa_tokens = torch.tensor([[[1, -10000]]])
    value.has_deletion = torch.tensor([[[1.0, torch.nan]]])
    value.deletion_value = torch.tensor([[[0.5, torch.nan]]])
    value.msa_paired = torch.tensor([[[0.0, torch.nan]]])

    assert torch.isfinite(model.representations(value).pair).all()
    assert value.msa_tokens[0, 0, 1] == -10000
    assert torch.isnan(value.deletion_value[0, 0, 1])
    value.msa_tokens[0, 0, 0] = -1
    with pytest.raises(InvalidRequestError, match="MSA tokens"):
        model.representations(value)
    value.msa_tokens[0, 0, 0] = 1
    value.deletion_value[0, 0, 0] = 70000.0
    with pytest.raises(UnsupportedError, match="not representable"):
        model.representations(value)


def test_ragged_training(peptide, boltz1_config):
    model = Boltz1Model(boltz1_config()).train().set_backend("eager")
    processor = Boltz1Processor()
    structures = (peptide("ALA", "GLY"), peptide("ALA", "GLY", "SER"))
    samples = []
    for structure in structures:
        prepared, target = processor.prepare(structure, target=structure)
        samples.append((prepared.features, target))
    batch = coordinate_batch(samples)
    output = model(**batch["input"])
    loss = denoising_criterion(model, processor)(output, batch["target"])
    assert torch.isfinite(loss)
    loss.backward()
