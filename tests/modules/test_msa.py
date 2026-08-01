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
    MsaPairWeightedAveraging,
    MsaUpdateBlock,
    OuterProductMean,
    PostProjectionOuterProductMean,
)
from tests.modules import require_oops


def _encoder(backend: str = "eager", *, num_stages: int = 2) -> MsaEncoder:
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
    )


@pytest.mark.parametrize(
    ("module_type", "normalize_before_projection", "denominator_epsilon"),
    [
        pytest.param(OuterProductMean, True, 0.0, id="pre-projection"),
        pytest.param(PostProjectionOuterProductMean, False, 1e-3, id="post-projection"),
    ],
)
def test_outer_product_mean_equation(
    module_type: type[OuterProductMean] | type[PostProjectionOuterProductMean],
    normalize_before_projection: bool,
    denominator_epsilon: float,
) -> None:
    torch.manual_seed(1016)
    module = module_type(
        msa_size=4,
        hidden_size=2,
        pair_size=5,
        backend="eager",
    )
    with torch.no_grad():  # non-zero bias so the divide/project branches place it differently
        module.output_projection.bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5]))
    batch, seqs, residues, msa_size = 1, 2, 3, 4
    msa = torch.randn(batch, seqs, residues, msa_size)
    # mask off residue 2 of sequence 0 so pairs touching it see count 1 instead of 2
    msa_mask = torch.tensor([[[True, True, False], [True, True, True]]])

    output = module(msa, msa_mask=msa_mask)

    # expected recomputed from the outer-product-mean definition via F.* builtins (independent contraction)
    norm = module.msa_norm
    normalized = F.layer_norm(msa, (msa_size,), norm.weight, norm.bias, norm.eps)
    left = F.linear(normalized, module.left_projection.weight)
    right = F.linear(normalized, module.right_projection.weight)
    keep = msa_mask.to(msa.dtype)[..., None]
    left, right = left * keep, right * keep
    outer = torch.einsum("bsia,bsjc->bijac", left, right).reshape(batch, residues, residues, -1)
    count = torch.einsum("bsi,bsj->bij", keep[..., 0], keep[..., 0])[..., None]
    out_w, out_b = module.output_projection.weight, module.output_projection.bias
    if normalize_before_projection:
        expected = F.linear(outer / count.clamp(min=1), out_w, out_b)
    else:
        expected = F.linear(outer, out_w, out_b) / (count + denominator_epsilon)

    torch.testing.assert_close(output, expected)


class TestMsaEncoder:
    def test_shapes_and_gradients(self) -> None:
        msa_tokens = torch.randint(3, (1, 2, 3))
        msa_continuous = torch.randn(1, 2, 3, 2, requires_grad=True)
        pair = torch.randn(1, 3, 3, 4, requires_grad=True)
        token_embedding = torch.randn(1, 3, 3, requires_grad=True)

        output_msa, output_pair = _encoder()(msa_tokens, msa_continuous, pair, token_embedding)
        (output_msa.sum() + output_pair.sum()).backward()

        assert output_msa.shape == (1, 2, 3, 4)
        assert output_pair.shape == pair.shape
        assert msa_continuous.grad is not None
        assert pair.grad is not None
        assert token_embedding.grad is not None

    def test_dynamic_fullgraph(self) -> None:
        encoder = _encoder().eval()
        compiled = torch.compile(encoder, backend="aot_eager", fullgraph=True, dynamic=True)

        for depth in (3, 5):
            tokens = torch.randint(3, (1, depth, 3))
            msa = torch.randn(1, depth, 3, 2, requires_grad=True)
            pair = torch.randn(1, 3, 3, 4)
            actual = compiled(tokens, msa, pair)

            torch.testing.assert_close(actual, encoder(tokens, msa, pair))
            gradient = torch.autograd.grad(sum(value.square().sum() for value in actual), msa)[0]
            assert torch.isfinite(gradient).all()

    @pytest.mark.parametrize(
        ("device", "backend"),
        [
            ("cpu", "eager"),
            pytest.param(
                "cuda", "auto", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
            ),
            pytest.param(
                "cuda", "oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
            ),
        ],
    )
    def test_ragged_matches_dense(self, device: str, backend: str) -> None:
        if backend == "oops":
            require_oops("pair_weighted_average", "transition")
        torch.manual_seed(1016)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        encoder = _encoder(backend=backend).to(device=device, dtype=dtype).eval()
        reference = _encoder().to(device=device, dtype=dtype).eval()
        reference.load_state_dict(encoder.state_dict())

        samples = []
        for depth, count in ((2, 3), (4, 5)):
            tokens = torch.randint(3, (depth, count), device=device)
            msa = torch.randn(depth, count, 2, device=device, dtype=dtype, requires_grad=True)
            pair = torch.randn(count, count, 4, device=device, dtype=dtype)
            embedding = torch.randn(count, 3, device=device, dtype=dtype)
            msa_mask = torch.ones(depth, count, device=device, dtype=torch.bool)
            msa_mask[0, 0] = False
            pair_mask = torch.ones(count, count, device=device, dtype=torch.bool)
            pair_mask[0, 1] = False
            samples.append((tokens, msa, pair, embedding, msa_mask, pair_mask))

        def encode(model, inputs):
            tokens, msa, pair, embedding, msa_mask, pair_mask = inputs
            return model(tokens, msa, pair, embedding, msa_mask=msa_mask, pair_mask=pair_mask)

        ragged_dims = ((0, 1), (0, 1), (0, 1), (0,), (0, 1), (0, 1))
        packed = [
            NestedTensor(parts, ragged_dims=dims)
            for parts, dims in zip(zip(*samples, strict=True), ragged_dims, strict=True)
        ]
        actual = encode(encoder, packed)
        expected = [encode(reference, [value.unsqueeze(0) for value in sample]) for sample in samples]
        tolerance = {"rtol": 0.1, "atol": 0.1} if dtype == torch.bfloat16 else {}

        for output, parts in zip(actual, zip(*expected, strict=True), strict=True):
            torch.testing.assert_close(tuple(output.unbind(0)), tuple(part.squeeze(0) for part in parts), **tolerance)

        msa_inputs = tuple(sample[1] for sample in samples)
        packed_loss = sum(value.values().float().square().sum() for value in actual)
        gradients = torch.autograd.grad(packed_loss, msa_inputs)
        for gradient, sample in zip(gradients, samples, strict=True):
            assert torch.isfinite(gradient).all()
            assert not gradient[~sample[4]].any()

        if device == "cpu":
            dense_loss = sum(value.square().sum() for sample in expected for value in sample)
            expected_gradients = torch.autograd.grad(dense_loss, msa_inputs)
            torch.testing.assert_close(gradients, expected_gradients)

    def test_inferred_pair_mask(self) -> None:
        encoder = _encoder().eval()
        masks = [torch.tensor([[True, False], [True, False]]), torch.tensor([[True, False, True]])]
        present = [mask.any(dim=0) for mask in masks]
        msa_mask = NestedTensor(masks, ragged_dims=(0, 1))
        pair_mask = NestedTensor([valid[:, None] & valid[None, :] for valid in present], ragged_dims=(0, 1))
        tokens = NestedTensor([torch.zeros_like(mask, dtype=torch.long) for mask in masks], ragged_dims=(0, 1))
        msa = NestedTensor([torch.randn(*mask.shape, 2) for mask in masks], ragged_dims=(0, 1))
        pair = NestedTensor([torch.randn(valid.numel(), valid.numel(), 4) for valid in present], ragged_dims=(0, 1))

        actual = encoder(tokens, msa, pair, msa_mask=msa_mask)
        expected = encoder(tokens, msa, pair, msa_mask=msa_mask, pair_mask=pair_mask)

        for output, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(tuple(output.unbind(0)), tuple(reference.unbind(0)))


def test_pair_weighted_average() -> None:
    torch.manual_seed(1016)
    module = MsaPairWeightedAveraging(
        msa_size=4,
        pair_size=5,
        num_attention_heads=2,
        head_size=3,
        backend="eager",
    )
    # zero the pair projection so logits vanish and softmax-over-valid-j becomes a hand-computable uniform average
    with torch.no_grad():
        module.pair_projection.weight.zero_()
    batch, seqs, residues, msa_size, heads = 1, 2, 3, 4, 2
    head_size = 3
    msa = torch.randn(batch, seqs, residues, msa_size)
    pair = torch.randn(batch, residues, residues, 5)
    # distinct per-row valid sets: row 0 -> {0,1}, row 1 -> {1,2}, row 2 -> {0,2}
    pair_mask = torch.tensor([[[True, True, False], [False, True, True], [True, False, True]]])

    output = module(msa, pair, pair_mask=pair_mask)

    # expected from the PWA definition with weights derived by hand (uniform over valid j, no softmax replay)
    normalized = F.layer_norm(msa, (msa_size,), module.msa_norm.weight, module.msa_norm.bias, module.msa_norm.eps)
    values = F.linear(normalized, module.value_projection.weight).reshape(batch, seqs, residues, heads, head_size)
    weights = pair_mask[0].to(values.dtype)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    averaged = torch.einsum("ij,bsjhd->bsihd", weights, values).reshape(
        batch,
        seqs,
        residues,
        heads * head_size,
    )
    gated = averaged * torch.sigmoid(F.linear(normalized, module.gate_projection.weight))
    expected = F.linear(gated, module.output_projection.weight)

    torch.testing.assert_close(output, expected)


class TestMsaUpdateBlock:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA OOps kernels")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("backend", ["auto", "oops"])
    def test_autocast_residual(self, dtype: torch.dtype, backend: str) -> None:
        if backend == "oops":
            require_oops("pair_weighted_average", "transition")
        torch.manual_seed(1016)
        module = MsaUpdateBlock(msa_size=8, pair_size=4, num_attention_heads=2, dropout=0.25, backend=backend).cuda()
        msa = torch.randn(1, 3, 4, 8, device="cuda", dtype=dtype)
        pair = torch.randn(1, 4, 4, 4, device="cuda", dtype=dtype)
        results = []
        for direct in (True, False):
            module.zero_grad(set_to_none=True)
            current_msa = msa.detach().clone().requires_grad_()
            current_pair = pair.detach().clone().requires_grad_()
            torch.manual_seed(1013)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if direct:
                    refined = current_msa + module.rowwise_dropout(
                        module.msa_pair_weighted_averaging(current_msa, current_pair)
                    )
                    output = refined + module.transition(refined)
                else:
                    output = module(current_msa, current_pair)
            assert output.dtype == dtype
            torch.testing.assert_close(current_msa, msa)
            torch.testing.assert_close(current_pair, pair)
            output.float().square().sum().backward()
            gradients = []
            for gradient in (current_msa.grad, current_pair.grad, *(p.grad for p in module.parameters())):
                assert gradient is not None
                gradients.append(gradient.detach().clone())
            results.append((output.detach().clone(), *gradients))
        for actual, expected in zip(results[1], results[0], strict=True):
            torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("payload", [-1, 10000])
def test_encoder_categorical_availability(payload):
    encoder = _encoder(num_stages=0).double()
    tokens = torch.tensor([[[1, payload]]])
    mask = torch.tensor([[[True, False]]])
    continuous = torch.tensor([[[[0.0, 0.2], [torch.nan, torch.inf]]]], dtype=torch.float64, requires_grad=True)
    pair = torch.zeros(1, 2, 2, 4, dtype=torch.float64)
    msa, _ = encoder(tokens, continuous, pair, msa_mask=mask)
    reference, _ = encoder(
        tokens.masked_fill(~mask, 0), torch.where(mask[..., None], continuous, 0), pair, msa_mask=mask
    )
    torch.testing.assert_close(msa, reference)
    gradient = torch.autograd.grad(msa.sum(), continuous)[0]
    assert torch.isfinite(gradient).all()
    assert torch.equal(gradient[~mask], torch.zeros_like(gradient[~mask]))


@pytest.mark.parametrize("module_type", [OuterProductMean, PostProjectionOuterProductMean])
@pytest.mark.parametrize("numeric", [False, True])
def test_outer_product_unavailable_payload(module_type, numeric):
    module = module_type(msa_size=4, hidden_size=2, pair_size=3, backend="eager").double()
    mask = torch.tensor([[[True, False], [True, True]]])
    coefficients = mask.double().requires_grad_() if numeric else mask
    values = torch.randn(1, 2, 2, 4, dtype=torch.float64)
    values[~mask] = torch.nan
    values.requires_grad_()
    result = module(values, msa_mask=coefficients)
    assert torch.isfinite(result).all()
    gradient = torch.autograd.grad(result.square().sum(), values)[0]
    assert torch.isfinite(gradient).all()
    assert torch.equal(gradient[~mask], torch.zeros_like(gradient[~mask]))


def test_outer_product_coefficient_gradient():
    module = OuterProductMean(msa_size=4, hidden_size=2, pair_size=3, backend="eager").double()
    values = torch.randn(1, 2, 2, 4, dtype=torch.float64)
    mask = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]], dtype=torch.float64, requires_grad=True)
    actual = module(values, msa_mask=mask)
    normalized = F.layer_norm(values, (4,), module.msa_norm.weight, module.msa_norm.bias, module.msa_norm.eps)
    left = module.left_projection(normalized) * mask[..., None]
    right = module.right_projection(normalized) * mask[..., None]
    outer = torch.einsum("bsih,bsjk->bijhk", left, right).flatten(-2)
    count = torch.einsum("bsi,bsj->bij", mask, mask)[..., None]
    expected = module.output_projection(outer / count.clamp_min(1))
    torch.testing.assert_close(actual, expected)
    actual_gradient = torch.autograd.grad(actual.square().sum(), mask, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected.square().sum(), mask)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the OOps backend")
class TestOuterProductBackends:
    def test_auto_fallback(self):
        oops = pytest.importorskip("oops")
        if not hasattr(oops, "outer_product_mean") or not hasattr(oops, "OOpsUnsupportedError"):
            pytest.skip("this OOps installation does not provide outer-product mean")
        expected = OuterProductMean(msa_size=4, hidden_size=2, pair_size=3, backend="eager").double().cuda()
        actual = deepcopy(expected)
        actual.backend = "auto"
        msa = torch.randn(1, 2, 3, 4, dtype=torch.float64, device="cuda", requires_grad=True)
        torch.testing.assert_close(actual(msa), expected(msa))
        actual.backend = "oops"
        with pytest.raises(oops.OOpsUnsupportedError):
            actual(msa)

    @pytest.mark.parametrize("module_type", [OuterProductMean, PostProjectionOuterProductMean])
    @pytest.mark.parametrize("prefix", [(), (2,), (2, 3)])
    @pytest.mark.parametrize("broadcast_mask", [False, True])
    def test_sample_axes(self, module_type, prefix, broadcast_mask):
        require_oops("outer_product_mean")
        torch.manual_seed(1016)
        reference = module_type(msa_size=8, hidden_size=4, pair_size=6, backend="eager").cuda()
        actual = deepcopy(reference)
        actual.backend = "auto"
        msa = torch.randn(*prefix, 3, 5, 8, device="cuda", requires_grad=True)
        ref_msa = msa.detach().clone().requires_grad_()
        mask_prefix = () if broadcast_mask else prefix
        mask = torch.rand(*mask_prefix, 3, 5, device="cuda") > 0.3
        out = actual(msa, mask)
        expected = reference(ref_msa, mask)
        assert out.shape == (*prefix, 5, 5, 6)
        torch.testing.assert_close(out, expected, rtol=3e-4, atol=3e-5)
        for got, want in zip(
            torch.autograd.grad(out.square().sum(), (msa, *actual.parameters())),
            torch.autograd.grad(expected.square().sum(), (ref_msa, *reference.parameters())),
            strict=True,
        ):
            torch.testing.assert_close(got, want, rtol=8e-4, atol=8e-5)

    @pytest.mark.parametrize("module_type", [OuterProductMean, PostProjectionOuterProductMean])
    @pytest.mark.parametrize("shape", [(2, 3, 0, 5, 8), (2, 3, 2, 0, 8), (2, 0, 3, 5, 8)])
    def test_empty_axes(self, module_type, shape):
        require_oops("outer_product_mean")
        reference = module_type(msa_size=8, hidden_size=4, pair_size=6, backend="eager").cuda()
        actual = deepcopy(reference)
        actual.backend = "auto"
        msa = torch.randn(*shape, device="cuda", requires_grad=True)
        ref_msa = msa.detach().clone().requires_grad_()
        mask = torch.ones(*shape[:-1], dtype=torch.bool, device="cuda")
        out, expected = actual(msa, mask), reference(ref_msa, mask)
        assert out.shape == (*shape[:-3], shape[-2], shape[-2], 6)
        torch.testing.assert_close(out, expected)
        for got, want in zip(
            torch.autograd.grad(out.sum(), (msa, *actual.parameters())),
            torch.autograd.grad(expected.sum(), (ref_msa, *reference.parameters())),
            strict=True,
        ):
            torch.testing.assert_close(got, want)

    @pytest.mark.parametrize("module_type", [OuterProductMean, PostProjectionOuterProductMean])
    def test_broadcast_mask_gradients(self, module_type):
        require_oops("outer_product_mean")
        torch.manual_seed(1016)
        reference = module_type(msa_size=8, hidden_size=4, pair_size=6, backend="eager").cuda()
        actual = deepcopy(reference)
        actual.backend = "auto"
        msa = torch.randn(2, 4, 3, 5, 8, device="cuda").transpose(1, 2).requires_grad_()
        ref_msa = msa.detach().clone().requires_grad_()
        mask = torch.rand(1, 1, 4, 5, device="cuda", requires_grad=True)
        ref_mask = mask.detach().clone().requires_grad_()
        out, expected = actual(msa, mask), reference(ref_msa, ref_mask)
        torch.testing.assert_close(out, expected, rtol=3e-4, atol=3e-5)
        for got, want in zip(
            torch.autograd.grad(out.square().sum(), (msa, mask, *actual.parameters())),
            torch.autograd.grad(expected.square().sum(), (ref_msa, ref_mask, *reference.parameters())),
            strict=True,
        ):
            torch.testing.assert_close(got, want, rtol=8e-4, atol=8e-5)
