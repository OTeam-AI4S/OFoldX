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

from ofoldx.pipelines import resolve_generator
from ofoldx.pipelines.generator import resolve_generators


class TestResolveGenerator:
    def test_default(self) -> None:
        assert resolve_generator(seed=None, generator=None) is None

    def test_supplied(self) -> None:
        supplied = torch.Generator()

        assert resolve_generator(device="cuda", seed=None, generator=supplied) is supplied

    def test_seed(self) -> None:
        generator = resolve_generator(device="cpu", seed=1016, generator=None)

        assert generator is not None
        assert generator.device == torch.device("cpu")
        assert generator.initial_seed() == 1016

    def test_conflict(self) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):
            resolve_generator(seed=1016, generator=torch.Generator())

    def test_preparation_stream(self) -> None:
        generator = torch.Generator().manual_seed(1016)
        replay = torch.Generator().manual_seed(1016)

        def draw(stream):
            _, rng = resolve_generators(device="cpu", seed=None, generator=stream)
            assert rng is not None
            return rng.random()

        sequence = (draw(generator), draw(generator))
        assert sequence[0] != sequence[1]
        assert sequence == (draw(replay), draw(replay))

    def test_seeded_preparation(self) -> None:
        sampling, preparation = resolve_generators(device="cpu", seed=1016, generator=None)
        assert preparation is not None
        _, replay = resolve_generators(device="cpu", seed=1016, generator=None)
        assert replay is not None
        assert preparation.random() == replay.random()
        expected = torch.rand(3, generator=torch.Generator().manual_seed(1016))
        torch.testing.assert_close(torch.rand(3, generator=sampling), expected)
