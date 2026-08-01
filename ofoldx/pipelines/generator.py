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

r"""Random-generator handling shared by task pipelines."""

from __future__ import annotations

import numpy as np
import torch


def resolve_generator(
    *,
    device: torch.device | str | None = None,
    seed: int | None,
    generator: torch.Generator | None,
) -> torch.Generator | None:
    r"""
    Resolve mutually exclusive seed and generator arguments.

    Args:
        device: Device the seeded generator is bound to when ``seed`` is given.
        seed: Optional integer seed; mutually exclusive with ``generator``.
        generator: Optional caller-supplied RNG; mutually exclusive with ``seed``.

    Returns:
        ``generator`` when supplied; a fresh ``Generator(device).manual_seed(seed)`` when only
            ``seed`` is given; ``None`` (ambient RNG) when neither is given.

    Raises:
        ValueError: If both ``seed`` and ``generator`` are supplied.
    """
    if seed is not None and generator is not None:
        raise ValueError("seed and generator are mutually exclusive")
    if generator is not None:
        return generator
    if seed is not None:
        return torch.Generator(device=device).manual_seed(seed)
    return None


def resolve_generators(
    *,
    device: torch.device | str,
    seed: int | None,
    generator: torch.Generator | None,
    random_preparation: bool = True,
) -> tuple[torch.Generator | None, np.random.Generator | None]:
    r"""Resolve sampling and preparation streams for a complete call.

    A fixed seed initializes both streams independently, preserving seeded replay.
    A supplied sampling generator advances once to seed stochastic preparation.
    """
    sampling = resolve_generator(device=device, seed=seed, generator=generator)
    if sampling is None or not random_preparation:
        return sampling, None
    if seed is not None:
        return sampling, np.random.default_rng(sampling.initial_seed())
    return sampling, draw_numpy_generator(sampling)


def draw_numpy_generator(generator: torch.Generator | None) -> np.random.Generator | None:
    r"""Draw a NumPy stream from the current state of a PyTorch generator on its own device."""
    if generator is None:
        return None
    seed = torch.randint(2**62, (), generator=generator, device=generator.device)
    return np.random.default_rng(int(seed))
