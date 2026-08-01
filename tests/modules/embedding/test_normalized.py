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

r"""Behaviour of ofoldx.modules.embedding.normalized: canonical moment-normalized feature projection."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.errors import InvalidRequestError
from ofoldx.models.convert import canonicalize_feature_projections
from ofoldx.modules.embedding.normalized import NormalizedFeatureProjection

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class TestNormalizedFeatureProjection:
    @pytest.mark.parametrize("feature_size", [0, -1, 7])
    def test_invalid_feature_size(self, feature_size: int) -> None:
        with pytest.raises(InvalidRequestError, match="feature_size"):
            NormalizedFeatureProjection(6, 4, feature_size=feature_size)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("bias", [False, True])
    def test_canonical_moments_and_gradients(self, dtype: torch.dtype, bias: bool) -> None:
        torch.manual_seed(1016)
        prefix_size, canonical_tail_size, source_tail_size, output_size = 3, 4, 5, 6
        input_size = prefix_size + canonical_tail_size
        source_size = prefix_size + source_tail_size
        feature_transform = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.5, 0.0, 0.5],
            ],
            dtype=dtype,
        )
        norm_weight = torch.randn(source_size, dtype=dtype)
        norm_bias = torch.randn(source_size, dtype=dtype) if bias else None
        linear_weight = torch.randn(output_size, source_size, dtype=dtype)
        linear_bias = torch.randn(output_size, dtype=dtype) if bias else None

        state: dict[str, torch.Tensor] = {"norm.weight": norm_weight, "linear.weight": linear_weight}
        if norm_bias is not None:
            state["norm.bias"] = norm_bias
        if linear_bias is not None:
            state["linear.bias"] = linear_bias

        canonicalize_feature_projections(
            state,
            normalization="norm.",
            projections=("linear.",),
            target="layer.",
            feature_transform=feature_transform,
        )
        layer = NormalizedFeatureProjection(input_size, output_size, feature_size=canonical_tail_size, bias=bias).to(
            dtype
        )
        layer.load_state_dict({k.removeprefix("layer."): v for k, v in state.items()})

        canonical_features = torch.randn(2, 4, input_size, dtype=dtype, requires_grad=True)
        source_features = torch.cat(
            (canonical_features[..., :prefix_size], canonical_features[..., prefix_size:] @ feature_transform.T),
            dim=-1,
        )
        expected = F.linear(
            F.layer_norm(source_features, (source_size,), norm_weight, norm_bias, eps=1e-5),
            linear_weight,
            linear_bias,
        )
        actual = layer(canonical_features)
        torch.testing.assert_close(actual, expected)

        direction = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, canonical_features, direction)[0],
            torch.autograd.grad(expected, canonical_features, direction)[0],
        )

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dtype_and_reload(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        moment_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        layer = NormalizedFeatureProjection(6, 4, feature_size=3, bias=False).to(dtype=dtype)
        output = layer(torch.randn(2, 5, 6, dtype=dtype))
        assert output.dtype == dtype and output.shape == (2, 5, 4) and torch.isfinite(output).all()

        saved = {k: v.to(dtype=dtype) if v.is_floating_point() else v for k, v in layer.state_dict().items()}
        reloaded = NormalizedFeatureProjection(6, 4, feature_size=3, bias=False)
        reloaded.load_state_dict(saved, assign=True)
        for name in ("feature_sum", "feature_gram", "feature_origin"):
            assert reloaded.state_dict()[name].dtype == moment_dtype
