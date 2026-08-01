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
import torch.nn.functional as F

from ofoldx.errors import InvalidRequestError
from ofoldx.models.convert import canonicalize_feature_projections
from ofoldx.modules.embedding import NormalizedFeatureProjection


class TestNormalizedFeatureProjection:
    @pytest.mark.parametrize("feature_size", [0, -1, 7])
    def test_invalid_feature_size(self, feature_size: int) -> None:
        with pytest.raises(InvalidRequestError, match="feature_size"):
            NormalizedFeatureProjection(6, 4, feature_size=feature_size)

    @pytest.mark.parametrize("bias", [False, True])
    def test_canonical_moments_and_gradients(self, bias: bool) -> None:
        torch.manual_seed(1016)
        prefix_size = 3
        canonical_tail_size = 4
        source_tail_size = 5
        output_size = 6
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
            dtype=torch.float64,
        )
        norm_weight = torch.randn(source_size, dtype=torch.float64)
        norm_bias = torch.randn(source_size, dtype=torch.float64) if bias else None
        linear_weight = torch.randn(output_size, source_size, dtype=torch.float64)
        linear_bias = torch.randn(output_size, dtype=torch.float64) if bias else None

        state: dict[str, torch.Tensor] = {
            "norm.weight": norm_weight,
            "linear.weight": linear_weight,
        }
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
        substate = {key.removeprefix("layer."): value for key, value in state.items()}

        layer = NormalizedFeatureProjection(
            input_size,
            output_size,
            feature_size=canonical_tail_size,
            bias=bias,
        ).double()
        layer.load_state_dict(substate)

        canonical_features = torch.randn(2, 4, input_size, dtype=torch.float64, requires_grad=True)
        prefix = canonical_features[..., :prefix_size]
        tail = canonical_features[..., prefix_size:]
        source_features = torch.cat((prefix, tail @ feature_transform.T), dim=-1)
        expected = F.linear(
            F.layer_norm(source_features, (source_size,), norm_weight, norm_bias, eps=1e-5),
            linear_weight,
            linear_bias,
        )
        actual = layer(canonical_features)
        torch.testing.assert_close(actual, expected)

        direction = torch.randn_like(actual)
        actual_grad = torch.autograd.grad(actual, canonical_features, direction)[0]
        expected_grad = torch.autograd.grad(expected, canonical_features, direction)[0]
        torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_low_precision_dtype_preservation(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        layer = NormalizedFeatureProjection(6, 4, feature_size=3, bias=False).to(dtype=dtype)
        features = torch.randn(2, 5, 6, dtype=dtype)
        output = layer(features)
        assert isinstance(layer, torch.nn.Linear)
        assert output.dtype == dtype
        assert output.shape == (2, 5, 4)
        assert torch.isfinite(output).all()
        assert tuple(layer.state_dict()) == (
            "weight",
            "feature_sum",
            "feature_gram",
            "feature_origin",
            "normalization_width",
        )
