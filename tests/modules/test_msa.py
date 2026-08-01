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
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://ofoldx.valtech.ai/about/license-faq/>.

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.msa import (
    MsaEncoder,
    MsaPairBlock,
    MsaPairWeightedAveraging,
    MsaRowGate,
    MsaUpdateBlock,
    OuterProductMean,
    PostProjectionOuterProductMean,
)


def build_encoder(*, num_stages: int = 2, **kwargs) -> MsaEncoder:
    return MsaEncoder(
        msa_size=4,
        pair_size=4,
        msa_vocab_size=3,
        token_feature_size=3,
        num_stages=num_stages,
        outer_product_hidden_size=2,
        num_msa_attention_heads=2,
        triangle_multiplication_hidden_size=4,
        triangle_attention_head_size=2,
        num_triangle_attention_heads=2,
        msa_dropout=0.0,
        pair_dropout=0.0,
        **kwargs,
    )


class TestOuterProductMean:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        ("module_type", "divide_before", "eps"),
        [
            pytest.param(OuterProductMean, True, 0.0, id="pre"),
            pytest.param(PostProjectionOuterProductMean, False, 1e-3, id="post"),
        ],
    )
    def test_pre_and_post_projection(
        self,
        dtype: torch.dtype,
        module_type: type[OuterProductMean] | type[PostProjectionOuterProductMean],
        divide_before: bool,
        eps: float,
    ) -> None:
        torch.manual_seed(1016)
        module = module_type(msa_size=4, hidden_size=2, pair_size=5).to(dtype)
        with torch.no_grad():
            module.output_projection.bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5], dtype=dtype))

        valid = torch.tensor([[[True, True, False], [True, True, True]]])
        mask = valid.to(dtype).requires_grad_()
        msa = torch.randn(1, 2, 3, 4, dtype=dtype)
        msa[~valid] = torch.nan
        msa.requires_grad_()

        actual = module(msa, msa_mask=mask)
        clean_msa = torch.where(valid[..., None], msa, 0.0)
        normalized = F.layer_norm(clean_msa, (4,), module.msa_norm.weight, module.msa_norm.bias, module.msa_norm.eps)
        left = module.left_projection(normalized) * mask[..., None]
        right = module.right_projection(normalized) * mask[..., None]
        outer = torch.einsum("bsia,bsjc->bijac", left, right).flatten(-2)
        count = torch.einsum("bsi,bsj->bij", mask, mask)[..., None]
        expected = (
            module.output_projection(outer / count.clamp_min(1.0))
            if divide_before
            else module.output_projection(outer) / (count + eps)
        )

        torch.testing.assert_close(actual, expected)
        msa_grad, mask_grad = torch.autograd.grad(actual.square().sum(), (msa, mask), retain_graph=True)
        expected_mask_grad = torch.autograd.grad(expected.square().sum(), mask)[0]
        assert torch.isfinite(msa_grad).all() and torch.count_nonzero(msa_grad[~valid]) == 0
        torch.testing.assert_close(mask_grad, expected_mask_grad)

    @pytest.mark.parametrize(
        ("module_type", "shape"),
        [
            pytest.param(OuterProductMean, (2, 3, 5, 8), id="batch"),
            pytest.param(PostProjectionOuterProductMean, (2, 3, 4, 5, 8), id="samples"),
        ],
    )
    def test_sample_axes_broadcast(self, module_type: type, shape: tuple[int, ...]) -> None:
        torch.manual_seed(1016)
        module = module_type(msa_size=8, hidden_size=4, pair_size=6)
        msa = torch.randn(*shape, requires_grad=True)
        mask = torch.rand(*shape[-3:-1], requires_grad=True)

        actual = module(msa, mask)
        batch = msa.flatten(0, -4)
        expanded = mask.expand(batch.shape[:-1]).contiguous()
        expected = module(batch, expanded).unflatten(0, shape[:-3])
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        inputs = (msa, mask)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)
        )

    @pytest.mark.parametrize("module_type", [OuterProductMean, PostProjectionOuterProductMean])
    def test_empty_depth(self, module_type: type) -> None:
        module = module_type(msa_size=8, hidden_size=4, pair_size=6)
        msa = torch.empty(2, 0, 5, 8)
        output = module(msa)
        bias = module.output_projection.bias
        expected = bias if module_type is OuterProductMean else bias / module.eps
        torch.testing.assert_close(output, expected.expand(2, 5, 5, 6))


class TestMsaPairWeightedAveraging:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_additive_mask_bias(self, dtype: torch.dtype) -> None:
        module = MsaPairWeightedAveraging(4, 4, 1, mask_mode="add", mask_value=-1e6, mask_in_projection_dtype=False)
        with torch.no_grad():
            module.value_projection.weight.copy_(torch.eye(4))
            module.output_projection.weight.copy_(torch.eye(4))
            module.gate_projection.weight.zero_()
            module.pair_projection.weight.copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
            module.pair_norm.bias[0] = 1.0
        msa = torch.eye(4)[:3].reshape(1, 1, 3, 4)
        keys = torch.tensor([[0.0, 0.0, 1.0, -1.0], [0.0, 1.0, -1.0, 0.0], [0.0, -1.0, 1.0, 0.0]])
        pair = keys.expand(1, 3, 3, 4).clone().requires_grad_()
        valid = torch.tensor([True, True, False])
        keep = (valid[:, None] & valid[None, :]).unsqueeze(0)
        with torch.autocast("cpu", dtype=dtype, enabled=dtype != torch.float32):
            output = module(msa, pair, keep)
        normalized = F.layer_norm(pair, (4,), bias=module.pair_norm.bias)
        logits = module.pair_projection(normalized).squeeze(-1) + (~keep).float() * (-1e6)
        expected = (0.5 * (logits.softmax(-1) @ F.layer_norm(msa[:, 0], (4,)))).unsqueeze(1).to(output.dtype)
        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(
            torch.autograd.grad(output[..., 0].sum(), pair)[0],
            torch.autograd.grad(expected.float()[..., 0].sum(), pair)[0],
            rtol=2e-2,
            atol=2e-2,
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_uniform_masked_average(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        module = MsaPairWeightedAveraging(msa_size=4, pair_size=5, num_attention_heads=2, head_size=3).to(dtype)
        with torch.no_grad():
            module.pair_projection.weight.zero_()
        msa = torch.randn(1, 2, 3, 4, dtype=dtype, requires_grad=True)
        pair = torch.randn(1, 3, 3, 5, dtype=dtype, requires_grad=True)
        pair_mask = torch.tensor([[[True, True, False], [False, True, True], [True, False, True]]])

        output = module(msa, pair, pair_mask=pair_mask)
        normalized = F.layer_norm(msa, (4,), module.msa_norm.weight, module.msa_norm.bias, module.msa_norm.eps)
        values = F.linear(normalized, module.value_projection.weight).reshape(1, 2, 3, 2, 3)
        weights = pair_mask[0].to(dtype) / pair_mask[0].to(dtype).sum(dim=-1, keepdim=True)
        averaged = torch.einsum("ij,bsjhd->bsihd", weights, values).flatten(-2)
        expected = module.output_projection(averaged * torch.sigmoid(module.gate_projection(normalized)))

        torch.testing.assert_close(output, expected)
        assert all(g is not None for g in torch.autograd.grad(output.sum(), (msa, pair)))


class TestMsaUpdateBlock:
    def test_inference_row_chunking(self) -> None:
        torch.manual_seed(1016)
        block = MsaUpdateBlock(msa_size=8, pair_size=8, num_attention_heads=2).eval()
        msa = torch.randn(1, 7, 4, 8)
        pair = torch.randn(1, 4, 4, 8)
        pair_mask = torch.tensor([[[True, True, True, False]]]).expand(1, 4, 4)

        with torch.no_grad():
            block.inference_msa_cell_chunk_size = None
            unchunked = block(msa, pair, pair_mask=pair_mask)
            block.inference_msa_cell_chunk_size = 8
            chunked = block(msa, pair, pair_mask=pair_mask)
        torch.testing.assert_close(chunked, unchunked)


class TestMsaPairBlock:
    def test_inference_row_chunking(self) -> None:
        torch.manual_seed(1016)
        block = MsaPairBlock(
            msa_size=8,
            pair_size=8,
            outer_product_hidden_size=4,
            num_msa_attention_heads=2,
            msa_attention_head_size=4,
        ).eval()
        msa = torch.randn(1, 7, 4, 8)
        pair = torch.randn(1, 4, 4, 8)
        msa_mask = torch.ones(1, 7, 4, dtype=torch.bool)
        pair_mask = torch.tensor([[[True, True, True, False]]]).expand(1, 4, 4)

        with torch.no_grad():
            block.inference_msa_cell_chunk_size = None
            expected = block(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
            block.inference_msa_cell_chunk_size = 8
            chunked = block(msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)
        torch.testing.assert_close(chunked, expected)


class TestMsaRowGate:
    def test_normalized_weights_and_gradients(self) -> None:
        torch.manual_seed(1016)
        gate = MsaRowGate(msa_size=8, query_size=6, hidden_size=4, uniform_floor=0.2, gap_token_id=2)
        msa = torch.randn(1, 4, 3, 8, requires_grad=True)
        query = torch.randn(1, 3, 6, requires_grad=True)
        msa_mask = torch.tensor(
            [[[True, True, True], [True, True, False], [True, False, False], [False, False, False]]]
        )
        weights = gate(
            msa,
            query,
            msa_mask=msa_mask,
            msa_tokens=torch.tensor([[[0, 1, 0], [0, 2, 0], [1, 2, 2], [2, 2, 2]]]),
            query_tokens=torch.tensor([[0, 1, 0]]),
            deletion_value=torch.rand(1, 4, 3),
        )
        assert weights.shape == (1, 4) and weights[0, 3].item() == pytest.approx(0.0)
        assert (weights[0, :3] >= 0.2 - 1e-6).all() and weights[0, :3].sum().item() == pytest.approx(3.0, abs=1e-5)
        grads = torch.autograd.grad((weights * torch.tensor([[1.0, 2.0, 3.0, 4.0]])).sum(), (msa, query))
        assert all(torch.isfinite(g).all() for g in grads)

    def test_ignores_masked_payload(self) -> None:
        torch.manual_seed(1016)
        gate = MsaRowGate(msa_size=4)
        msa = torch.randn(2, 3, 4, requires_grad=True)
        query = torch.randn(3, 4, requires_grad=True)
        deletion = torch.rand(2, 3, requires_grad=True)
        msa_mask = torch.tensor([[True, True, True], [True, False, True]])
        token_mask = torch.tensor([True, True, False])
        available = msa_mask & token_mask

        expected = gate(msa, query, msa_mask=msa_mask, token_mask=token_mask, deletion_value=deletion)
        expected_grads = torch.autograd.grad(expected[0], (msa, query, deletion, *gate.parameters()))
        msa = msa.detach().masked_fill(~available.unsqueeze(-1), torch.nan).requires_grad_()
        query = query.detach().masked_fill(~available.any(dim=-2).unsqueeze(-1), torch.nan).requires_grad_()
        deletion = deletion.detach().masked_fill(~available, torch.nan).requires_grad_()
        actual = gate(msa, query, msa_mask=msa_mask, token_mask=token_mask, deletion_value=deletion)

        torch.testing.assert_close(actual, expected)
        grads = torch.autograd.grad(actual[0], (msa, query, deletion, *gate.parameters()))
        torch.testing.assert_close(grads, expected_grads)


class TestMsaEncoder:
    @pytest.mark.parametrize("msa_update_first", [False, True])
    def test_shapes_availability_and_gradients(self, msa_update_first: bool) -> None:
        encoder = build_encoder(msa_update_first=msa_update_first)
        tokens = torch.tensor([[[1, 2, -1], [0, 1, 999]]])
        mask = torch.tensor([[[True, True, False], [True, True, False]]])
        continuous = torch.randn(1, 2, 3, 2)
        continuous[~mask] = torch.nan
        continuous.requires_grad_()
        pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        token_embedding = torch.randn(1, 3, 3, requires_grad=True)

        out_msa, out_pair = encoder(tokens, continuous, pair, token_embedding, msa_mask=mask)
        assert out_msa.shape == (1, 2, 3, 4) and out_pair.shape == (1, 3, 3, 4)
        grads = torch.autograd.grad(out_msa.sum() + out_pair.sum(), (continuous, pair, token_embedding))
        assert all(torch.isfinite(g).all() for g in grads)
        assert torch.count_nonzero(grads[0][~mask]) == 0

    def test_row_gated_fullgraph_compile(self) -> None:
        torch.manual_seed(1016)
        encoder = build_encoder(row_gate_hidden_size=4, row_gate_uniform_floor=0.1, row_gate_gap_token_id=2).eval()
        compiled = torch.compile(encoder, backend="aot_eager", fullgraph=True, dynamic=True)

        for depth in (3, 5):
            tokens = torch.randint(3, (1, depth, 3))
            msa = torch.randn(1, depth, 3, 2, requires_grad=True)
            pair = torch.randn(1, 3, 3, 4)
            embedding = torch.randn(1, 3, 3)
            actual = compiled(tokens, msa, pair, embedding)
            torch.testing.assert_close(actual, encoder(tokens, msa, pair, embedding))
            assert torch.isfinite(torch.autograd.grad(actual[0].sum() + actual[1].sum(), msa)[0]).all()
