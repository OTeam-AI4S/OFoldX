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

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor

from ofoldx.modules.msa import (
    MsaEncoder,
    MsaPairBlock,
    MsaPairWeightedAveraging,
    MsaRowGate,
    MsaUpdateBlock,
    OuterProductMean,
    PostProjectionOuterProductMean,
)
from tests.modules import require_oops


def build_encoder(backend: str = "eager", *, num_stages: int = 2, **kwargs) -> MsaEncoder:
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
        backend=backend,
        **kwargs,
    )


class TestOuterProductMean:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("module_type", [OuterProductMean, PostProjectionOuterProductMean])
    @pytest.mark.parametrize("ragged", [(0,), (0, 1)], ids=["depth", "depth-and-tokens"])
    def test_unmasked_ragged_depth(self, dtype: torch.dtype, module_type, ragged) -> None:
        torch.manual_seed(1016)
        module = module_type(2, 1, 1, backend="eager").to(dtype)
        short = torch.randn(1, 2, 2, dtype=dtype, requires_grad=True)
        long = torch.randn(3, 3 if len(ragged) == 2 else 2, 2, dtype=dtype, requires_grad=True)
        batch = NestedTensor((short, long), ragged_dims=ragged)
        actual = module(batch)[0]
        expected = module(short)
        torch.testing.assert_close(actual, expected)
        inputs = (short, *module.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)
        )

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
        module = module_type(msa_size=4, hidden_size=2, pair_size=5, backend="eager").to(dtype)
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

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_cuda_auto_fallback(self, dtype: torch.dtype) -> None:
        expected = OuterProductMean(msa_size=4, hidden_size=2, pair_size=3, backend="eager").to("cuda", dtype)
        actual = deepcopy(expected)
        actual.backend = "auto"
        msa = torch.randn(1, 2, 3, 4, dtype=dtype, device="cuda")
        tol = {"rtol": 3e-4, "atol": 3e-5} if dtype == torch.float32 else {}
        torch.testing.assert_close(actual(msa), expected(msa), **tol)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("module_type", [OuterProductMean, PostProjectionOuterProductMean])
    @pytest.mark.parametrize("shape", [(2, 3, 5, 8), (2, 3, 4, 5, 8), (2, 0, 5, 8)])
    def test_cuda_axes_and_masks(self, module_type: type, shape: tuple[int, ...]) -> None:
        require_oops("outer_product_mean")
        torch.manual_seed(1016)
        reference = module_type(msa_size=8, hidden_size=4, pair_size=6, backend="eager").cuda()
        actual = deepcopy(reference)
        actual.backend = "auto"
        msa = torch.randn(*shape, device="cuda", requires_grad=True)
        ref_msa = msa.detach().clone().requires_grad_()
        mask = torch.rand(*shape[-3:-1], device="cuda", requires_grad=True)

        out = actual(msa, mask)
        expected = reference(ref_msa, mask)
        assert out.shape == (*shape[:-3], shape[-2], shape[-2], 6)
        torch.testing.assert_close(out, expected, rtol=3e-4, atol=3e-5)
        for got, want in zip(
            torch.autograd.grad(out.square().sum(), (msa, *actual.parameters())),
            torch.autograd.grad(expected.square().sum(), (ref_msa, *reference.parameters())),
            strict=True,
        ):
            torch.testing.assert_close(got, want, rtol=8e-4, atol=8e-5)


class TestMsaPairWeightedAveraging:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize(
        ("dtype", "use_mask"),
        [(torch.float16, True), (torch.bfloat16, True), (torch.float32, True), (torch.float64, False)],
    )
    def test_auto_fallback(self, dtype: torch.dtype, use_mask: bool) -> None:
        torch.manual_seed(1016)
        module = MsaPairWeightedAveraging(4, 4, 2).to(device="cuda", dtype=dtype)
        msa = torch.randn(1, 2, 3, 4, dtype=dtype, device="cuda")
        pair = torch.randn(1, 3, 3, 4, dtype=dtype, device="cuda", requires_grad=True)
        mask = torch.tensor([[[1, 0, 1], [0, 1, 1], [1, 1, 0]]], device="cuda") if use_mask else None
        actual = module(msa, pair, mask)
        module.backend = "eager"
        expected = module(msa, pair, mask.bool() if mask is not None else None)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), pair), torch.autograd.grad(expected.sum(), pair))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("unbatched", [True, False], ids=["unbatched", "mixed-branches"])
    def test_auto_pair_layout(self, unbatched: bool) -> None:
        module = MsaPairWeightedAveraging(4, 4, 2).cuda()
        msa = torch.randn(1, 2, 3, 4, device="cuda")
        pair = torch.randn(1, 3, 3, 4, device="cuda")
        if unbatched:
            msa, pair = msa[0], pair[0]
        else:
            module.pair_norm.bfloat16()
            module.pair_projection.bfloat16()
            pair = pair.bfloat16()
        pair.requires_grad_()
        actual = module(msa, pair)
        module.backend = "eager"
        expected = module(msa, pair)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), pair), torch.autograd.grad(expected.sum(), pair))

    @pytest.mark.parametrize(
        ("dtype", "valid_logit", "winner"),
        [(torch.float32, -1048576.0, 1), (torch.bfloat16, -1048576.0, 1), (torch.float16, -65504.0, 0)],
    )
    @pytest.mark.parametrize(
        ("device", "backend"),
        [
            ("cpu", "eager"),
            pytest.param(
                "cuda", "oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
            ),
        ],
    )
    def test_finite_mask_bias(
        self, dtype: torch.dtype, valid_logit: float, winner: int, device: str, backend: str
    ) -> None:
        if backend == "oops":
            require_oops("pair_weighted_average")
        module = MsaPairWeightedAveraging(2, 2, 1, backend=backend).to(device=device, dtype=dtype)
        with torch.no_grad():
            module.pair_norm.bias[0] = valid_logit
            module.pair_projection.weight.copy_(torch.tensor([[1.0, 0.0]]))
            module.value_projection.weight.copy_(torch.eye(2))
            module.gate_projection.weight.zero_()
            module.output_projection.weight.copy_(torch.eye(2))
        msa = torch.tensor([[[[1.0, -1.0], [-1.0, 1.0]]]], device=device, dtype=dtype)
        pair = torch.zeros(1, 2, 2, 2, device=device, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[[True, False], [False, False]]], device=device)
        update = module(msa, pair, mask)
        values = F.layer_norm(msa, (2,), eps=module.msa_norm.eps) * 0.5
        torch.testing.assert_close(update[:, :, 0], values[:, :, winner])
        torch.testing.assert_close(update[:, :, 1], values.mean(2))
        gradient = torch.autograd.grad(update[:, :, 1, 0].sum(), pair)[0]
        torch.testing.assert_close(gradient, torch.zeros_like(pair))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize(
        ("device", "backend"),
        [
            ("cpu", "eager"),
            pytest.param(
                "cuda", "oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
            ),
        ],
    )
    def test_additive_mask_bias(self, dtype: torch.dtype, device: str, backend: str) -> None:
        if backend == "oops":
            require_oops("pair_weighted_average")
        module = MsaPairWeightedAveraging(
            4, 4, 1, mask_mode="add", mask_value=-1e6, mask_in_projection_dtype=False, backend=backend
        ).to(device=device)
        with torch.no_grad():
            module.value_projection.weight.copy_(torch.eye(4))
            module.output_projection.weight.copy_(torch.eye(4))
            module.gate_projection.weight.zero_()
            module.pair_projection.weight.copy_(torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
            module.pair_norm.bias[0] = 1.0
        msa = torch.eye(4, device=device)[:3].reshape(1, 1, 3, 4)
        keys = torch.tensor([[0.0, 0.0, 1.0, -1.0], [0.0, 1.0, -1.0, 0.0], [0.0, -1.0, 1.0, 0.0]], device=device)
        pair = keys.expand(1, 3, 3, 4).clone().requires_grad_()
        valid = torch.tensor([True, True, False], device=device)
        keep = (valid[:, None] & valid[None, :]).unsqueeze(0)
        with torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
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
        module = MsaPairWeightedAveraging(
            msa_size=4, pair_size=5, num_attention_heads=2, head_size=3, backend="eager"
        ).to(dtype)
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
        block = MsaUpdateBlock(msa_size=8, pair_size=8, num_attention_heads=2, backend="eager").eval()
        msa = torch.randn(1, 7, 4, 8)
        pair = torch.randn(1, 4, 4, 8)
        pair_mask = torch.tensor([[[True, True, True, False]]]).expand(1, 4, 4)

        with torch.no_grad():
            block.inference_msa_cell_chunk_size = None
            unchunked = block(msa, pair, pair_mask=pair_mask)
            block.inference_msa_cell_chunk_size = 8
            chunked = block(msa, pair, pair_mask=pair_mask)
        torch.testing.assert_close(chunked, unchunked)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("backend", ["auto", "oops"])
    def test_cuda_autocast_residual(self, dtype: torch.dtype, backend: str) -> None:
        if backend == "oops":
            require_oops("pair_weighted_average", "transition")
        torch.manual_seed(1016)
        module = MsaUpdateBlock(msa_size=8, pair_size=4, num_attention_heads=2, dropout=0.25, backend=backend).cuda()
        msa = torch.randn(1, 3, 4, 8, device="cuda", dtype=dtype, requires_grad=True)
        pair = torch.randn(1, 4, 4, 4, device="cuda", dtype=dtype, requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = module(msa, pair)
        assert output.dtype == dtype
        grads = torch.autograd.grad(output.float().square().sum(), (msa, pair, *module.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)


class TestMsaPairBlock:
    def test_inference_row_chunking(self) -> None:
        torch.manual_seed(1016)
        block = MsaPairBlock(
            msa_size=8,
            pair_size=8,
            outer_product_hidden_size=4,
            num_msa_attention_heads=2,
            msa_attention_head_size=4,
            backend="eager",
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
        gate = MsaRowGate(msa_size=8, query_size=6, hidden_size=4, uniform_floor=0.2, gap_token_id=2, backend="eager")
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
        gate = MsaRowGate(msa_size=4, backend="eager")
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

    @pytest.mark.parametrize(
        ("device", "backend"),
        [
            ("cpu", "eager"),
            pytest.param(
                "cuda", "auto", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
            ),
            pytest.param(
                "cuda", "oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
            ),
        ],
    )
    def test_ragged_and_inferred_mask(self, device: str, backend: str) -> None:
        if backend == "oops":
            require_oops("pair_weighted_average", "transition")
        torch.manual_seed(1016)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        encoder = build_encoder(backend=backend).to(device=device, dtype=dtype).eval()
        reference = build_encoder().to(device=device, dtype=dtype).eval()
        reference.load_state_dict(encoder.state_dict())

        samples = []
        for depth, count in ((2, 3), (4, 5)):
            tokens = torch.randint(3, (depth, count), device=device)
            msa = torch.randn(depth, count, 2, device=device, dtype=dtype, requires_grad=True)
            pair = torch.randn(count, count, 4, device=device, dtype=dtype)
            embedding = torch.randn(count, 3, device=device, dtype=dtype)
            msa_mask = torch.ones(depth, count, device=device, dtype=torch.bool)
            msa_mask[:, -1] = False
            samples.append((tokens, msa, pair, embedding, msa_mask))

        ragged_dims = ((0, 1), (0, 1), (0, 1), (0,), (0, 1))
        packed = [
            NestedTensor(parts, ragged_dims=dims)
            for parts, dims in zip(zip(*samples, strict=True), ragged_dims, strict=True)
        ]
        actual = encoder(packed[0], packed[1], packed[2], packed[3], msa_mask=packed[4])
        expected = [reference(s[0][None], s[1][None], s[2][None], s[3][None], msa_mask=s[4][None]) for s in samples]
        tol = {"rtol": 0.1, "atol": 0.1} if dtype == torch.bfloat16 else {}
        for output, parts in zip(actual, zip(*expected, strict=True), strict=True):
            torch.testing.assert_close(tuple(output.unbind(0)), tuple(p.squeeze(0) for p in parts), **tol)

        grads = torch.autograd.grad(
            sum(v.values().float().square().sum() for v in actual), tuple(s[1] for s in samples)
        )
        for grad, sample in zip(grads, samples, strict=True):
            assert torch.isfinite(grad).all() and not grad[~sample[4]].any()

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
