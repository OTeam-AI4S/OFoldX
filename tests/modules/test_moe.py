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

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor

from ofoldx.data.tokenization import TOKENS
from ofoldx.modules.feed_forward import FeedForward
from ofoldx.modules.moe import (
    MODALITIES,
    PAIR_ROUTING_GROUPS,
    MoEAtomPair,
    MoEConfig,
    MoEExperts,
    MoERouting,
    MoETransition,
    build_pair_routing,
    moe_checkpoint,
    multimodal_moe_routing,
    restore_moe_routing,
    token_modalities_from_classes,
    update_moe_after_optimizer_step,
)
from ofoldx.modules.transition import ConditionedTransition, Transition
from tests.modules import require_oops

CPU_DTYPES = [torch.float32, torch.float64]
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class TestMoERouting:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"num_experts": 0},
            {"num_experts": 4, "top_k": 5},
            {"floor_ema_beta": 1.0},
            {"floor_max_bias": 0.0},
        ],
    )
    def test_config_validation(self, overrides: dict[str, float], invalid) -> None:
        assert MoEConfig(num_experts=8, top_k=2, hidden_divisor=2).num_experts == 8
        invalid(MoEConfig, **overrides)

    def test_multimodal_token_and_pair(self) -> None:
        assert len(MODALITIES) == 4 and len(PAIR_ROUTING_GROUPS) == 14
        token_ids = torch.tensor(
            [[TOKENS.index("A"), TOKENS.index("DNA_A"), TOKENS.index("RNA_A"), TOKENS.index("OTHER"), 0]]
        )
        token_mask = torch.tensor([[True, True, True, True, False]])
        chain_index = torch.tensor([[0, 1, 2, 3, -1]])

        modalities = token_modalities_from_classes(token_ids)
        assert modalities[0, :4].tolist() == [0, 1, 2, 3]

        padded = modalities.clone()
        padded[0, 4] = -99
        pair_groups, pair_mask = build_pair_routing(padded, chain_index, token_mask)
        assert pair_mask is not None and pair_groups.shape == (1, 5, 5)
        assert [int(pair_groups[0, i, i]) for i in range(4)] == [0, 1, 2, 3]
        assert int(pair_groups[0, 0, 1]) == int(pair_groups[0, 1, 0]) == 5
        assert int(pair_groups[0, 1, 2]) == int(pair_groups[0, 2, 1]) == 9
        assert not bool(pair_mask[0, :, 4].any())


class TestMoEExperts:
    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("dtype", CPU_DTYPES)
    def test_packed_adamw(self, compiled: bool, dtype: torch.dtype) -> None:
        torch.manual_seed(47)
        cfg = MoEConfig(num_experts=3, top_k=1, hidden_divisor=1)
        model = MoEExperts(4, 6, cfg, groups=3, backend="eager").to(dtype)
        model.routing_bias.copy_(2 * torch.eye(3))
        forward = torch.compile(model, fullgraph=True, backend="aot_eager") if compiled else model
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
        reference = model.output_weight.detach().clone().requires_grad_()
        reference_optimizer = torch.optim.AdamW([reference], lr=0.01, weight_decay=0.1)
        hidden = torch.randn(2, 4, dtype=dtype)

        # Expert 0 builds momentum then sits idle. The last step has only padding.
        for active in (0, 1, 2):
            mask = torch.tensor([active != 2, False])
            optimizer.zero_grad()
            reference_optimizer.zero_grad()
            groups = torch.tensor([active, 2])
            forward(hidden, groups, mask, collect_stats=False).sum().backward()

            gate = F.linear(hidden[mask], model.gate_weight[active].detach())
            value = F.linear(hidden[mask], model.value_weight[active].detach())
            F.linear(F.silu(gate) * value, reference[active]).sum().backward()
            torch.testing.assert_close(model.output_weight.grad, reference.grad)

            before = model.output_weight.detach().clone()
            optimizer.step()
            reference_optimizer.step()
            torch.testing.assert_close(model.output_weight, reference)
            torch.testing.assert_close(optimizer.state[model.output_weight], reference_optimizer.state[reference])
            torch.testing.assert_close(model.output_weight[2], before[2] * 0.999)
            if active == 1:
                assert not torch.allclose(model.output_weight[0], before[0] * 0.999)

    @pytest.mark.parametrize(
        ("dtype", "buffer_dtype"),
        [
            (torch.float16, torch.float32),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.float32),
            (torch.float64, torch.float64),
        ],
    )
    def test_buffer_precision_on_cast(self, dtype: torch.dtype, buffer_dtype: torch.dtype) -> None:
        cfg = MoEConfig(num_experts=4, top_k=2, hidden_divisor=2)
        experts = MoEExperts(8, 16, cfg, groups=4, activation="swiglu")
        expected_fp32 = float(torch.tensor(1.0 + 1.0e-6, dtype=torch.float32).item())
        experts.routing_bias.fill_(1.0e-5)
        experts.modality_floor_load_ema.fill_(expected_fp32)

        experts.to(dtype)
        assert experts.router.weight.dtype == dtype
        assert experts.routing_bias.dtype == buffer_dtype
        assert experts.global_routing_bias.dtype == buffer_dtype
        assert experts.modality_floor_load_ema.dtype == buffer_dtype
        assert experts.modality_floor_assignment_ema.dtype == buffer_dtype
        assert float(experts.modality_floor_load_ema[0, 0].item()) == expected_fp32 > 1.0

    @pytest.mark.parametrize("dtype", CPU_DTYPES)
    def test_missing_expert(self, dtype: torch.dtype) -> None:
        config = MoEConfig(num_experts=2, top_k=1, hidden_divisor=1)
        model = MoEExperts(4, 4, config, groups=1).to(dtype)
        model.global_routing_bias[1] = 2
        weights = (model.gate_weight[:1], model.value_weight[:1], model.output_weight[:1])
        with pytest.raises(ValueError, match="one row per routed expert"):
            model(torch.ones(1, 4, dtype=dtype), torch.tensor([0]), None, expert_weights=weights)

    @pytest.mark.parametrize("external", [False, True], ids=["native", "external"])
    @pytest.mark.parametrize("activation", ["swiglu", "relu"])
    @pytest.mark.parametrize(
        ("device", "backend", "dtype", "amp_dtype"),
        [
            ("cpu", "eager", torch.float32, None),
            ("cpu", "eager", torch.float64, None),
            pytest.param("cuda", "eager", torch.float32, None, marks=CUDA),
            pytest.param("cuda", "eager", torch.bfloat16, None, marks=CUDA),
            pytest.param("cuda", "oops", torch.float32, None, marks=CUDA),
            pytest.param("cuda", "oops", torch.bfloat16, None, marks=CUDA),
            pytest.param("cuda", "oops", torch.float16, torch.float32, marks=CUDA),
            pytest.param("cuda", "oops", torch.bfloat16, torch.float32, marks=CUDA),
            pytest.param("cuda", "oops", torch.float32, torch.float16, marks=CUDA),
            pytest.param("cuda", "oops", torch.float32, torch.bfloat16, marks=CUDA),
        ],
        ids=[
            "cpu-fp32",
            "cpu-fp64",
            "cuda-eager-fp32",
            "cuda-eager-bf16",
            "oops-fp32",
            "oops-bf16",
            "oops-fp16-to-fp32",
            "oops-bf16-to-fp32",
            "oops-amp-fp16",
            "oops-amp-bf16",
        ],
    )
    def test_expert_projections(
        self,
        activation: str,
        device: str,
        backend: str,
        external: bool,
        dtype: torch.dtype,
        amp_dtype: torch.dtype | None,
    ) -> None:
        if device == "cuda" and torch.bfloat16 in (dtype, amp_dtype) and not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA BF16 required")
        if backend == "oops":
            if activation == "swiglu":
                require_oops("routed_swiglu")
            else:
                require_oops("moe_dispatch", "grouped_mm", "moe_combine")
        torch.manual_seed(43)
        cfg = MoEConfig(num_experts=3, top_k=2, hidden_divisor=2, routed_scale=0.75)
        experts = MoEExperts(8, 8, cfg, groups=1, activation=activation, backend=backend).to(device, dtype).eval()
        experts.global_routing_bias[2] = -2  # Always select experts 0 and 1.
        hidden = torch.rand(5, 8, device=device, dtype=dtype, requires_grad=True)
        groups = torch.zeros(5, device=device, dtype=torch.long)
        if activation == "swiglu":
            native = (experts.gate_weight, experts.value_weight, experts.output_weight)
        else:
            native = (experts.input_weight, experts.intermediate_weight, experts.output_weight)
        assert [w.shape for w in native] == [(3, 4, 8), (3, 4, 8 if activation == "swiglu" else 4), (3, 8, 4)]
        sources = tuple(torch.rand_like(w, requires_grad=True) for w in native) if external else native
        weights = tuple(w * 0.25 for w in sources) if external else native

        accumulation_dtype = torch.promote_types(dtype, torch.float32)
        scores = F.linear(hidden.to(accumulation_dtype), experts.router.weight.to(accumulation_dtype)).sigmoid()[:, :2]
        routes = scores / scores.sum(-1, keepdim=True)
        forward = experts
        if external and backend == "eager" and (device == "cpu" or dtype == torch.bfloat16):
            forward = torch.compile(experts, fullgraph=True, backend="aot_eager")
        with torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
            actual = forward(hidden, groups, None, expert_weights=weights if external else None)
            expected = experts.shared_expert(hidden).to(accumulation_dtype)
            routed = hidden.to(amp_dtype) if amp_dtype is not None else hidden
            for index in range(2):
                first, second, third = (w[index] for w in weights)
                projected = F.linear(routed, first)
                if activation == "swiglu":
                    value = F.linear(routed, second)
                    activated = F.silu(projected) * value
                else:
                    activated = F.relu(F.linear(F.relu(projected), second))
                expected = expected + cfg.routed_scale * routes[:, index, None] * F.linear(activated, third)
        expected = expected.to(dtype)

        tolerance = {
            torch.float16: {"rtol": 5e-3, "atol": 5e-4},
            torch.bfloat16: {"rtol": 3e-2, "atol": 4e-3},
        }.get(projected.dtype, {})
        torch.testing.assert_close(actual, expected, **tolerance)
        inputs = (hidden, experts.router.weight, *experts.shared_expert.parameters(), *sources)
        grad = torch.randn_like(actual)
        expected_grads = torch.autograd.grad(expected, inputs, grad, retain_graph=True)
        actual.backward(grad)
        torch.testing.assert_close(tuple(t.grad for t in inputs), expected_grads, **tolerance)
        if external:
            assert all(w.grad is None for w in native)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("dtype", CPU_DTYPES)
    def test_nested_tensor_forward(self, batch_first: bool, dtype: torch.dtype) -> None:
        cfg = MoEConfig(num_experts=3, top_k=2, hidden_divisor=1)
        experts = MoEExperts(4, 4, cfg, groups=4, backend="eager").to(dtype).eval()
        parts = [torch.randn(2, 4, dtype=dtype), torch.randn(3, 4, dtype=dtype)]
        group_parts = [torch.tensor([0, 1]), torch.tensor([2, 3, 0])]

        hidden = NestedTensor(parts, ragged_dims=(0,), batch_first=batch_first, padding_value=3, mask_value=True)
        groups = NestedTensor(group_parts, ragged_dims=(0,), batch_first=batch_first)
        with torch.no_grad():
            out = experts(hidden, groups, None)
            expected = [experts(p, g, None) for p, g in zip(parts, group_parts, strict=True)]
        assert isinstance(out, NestedTensor)
        assert out.batch_first == batch_first
        assert out.padding_value == hidden.padding_value
        assert out.mask_value == hidden.mask_value
        assert out.shape == hidden.shape
        for got, want in zip(out, expected, strict=True):
            torch.testing.assert_close(got, want)


@pytest.mark.parametrize("dtype", CPU_DTYPES)
class TestMoETransition:
    @pytest.mark.parametrize("route", ["ambient", "explicit", "direct"])
    def test_checkpoint_replay(self, route: str, dtype: torch.dtype) -> None:
        cfg = MoEConfig(num_experts=3, top_k=2, hidden_divisor=1)
        transition = MoETransition(Transition(4, expansion=2, backend="eager"), cfg).to(dtype)
        hidden = torch.randn(1, 2, 4, dtype=dtype, requires_grad=True)
        routing = MoERouting(token=torch.tensor([[0, 1]], dtype=torch.int32))
        if route == "ambient":
            with restore_moe_routing(routing):
                output = moe_checkpoint(transition, hidden)
        elif route == "explicit":
            output = moe_checkpoint(transition, hidden, routing=routing)
        else:
            output = moe_checkpoint(transition.feed_forward, hidden, routing.token, None)

        loss = output.sum()
        first = torch.autograd.grad(loss, hidden, retain_graph=True)
        torch.testing.assert_close(torch.autograd.grad(loss, hidden), first)
        update_moe_after_optimizer_step(transition, True)
        assert transition.feed_forward.token_window.tolist() == [1, 1, 0, 0]
        assert transition.feed_forward.load_window.sum(-1).tolist() == [2, 2, 0, 0]

    def test_chunked_inference_parity(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        cfg = MoEConfig(num_experts=4, top_k=2, hidden_divisor=2)
        layer = MoETransition(Transition(8, expansion=2, backend="eager"), cfg, "pair").to(dtype).eval()

        token_mask = torch.tensor([[True, True, False, True, False]])
        pair_mask = token_mask.unsqueeze(-1) & token_mask.unsqueeze(-2)
        hidden = torch.randn(1, 5, 5, 8, dtype=dtype).masked_fill(~pair_mask.unsqueeze(-1), float("nan"))
        groups = torch.randint(0, 14, (1, 5, 5)).masked_fill(~pair_mask, -17)
        routing = SimpleNamespace(pair=groups, pair_mask=pair_mask, collect_stats=False)

        with torch.no_grad():
            layer.feed_forward.inference_position_chunk_size = None
            unchunked = layer(hidden, routing=routing)
            layer.feed_forward.inference_position_chunk_size = 6
            chunked = layer(hidden, routing=routing)

        assert torch.isfinite(chunked).all()
        torch.testing.assert_close(chunked, unchunked)

    def test_checkpoint_and_load_balancing(self, dtype: torch.dtype) -> None:
        torch.manual_seed(42)
        cfg = MoEConfig(
            num_experts=4,
            top_k=1,
            hidden_divisor=2,
            bias_update_rate=0.01,
            floor_min_effective_experts=3.5,
            floor_update_rate=0.02,
            floor_min_positions=4,
        )
        transition = MoETransition(Transition(8, expansion=2, backend="eager"), cfg, "token").to(dtype).train()
        with torch.no_grad():
            transition.feed_forward.router.weight.zero_()
            transition.feed_forward.router.weight[0].fill_(5.0)

        hidden = torch.ones(2, 3, 8, dtype=dtype, requires_grad=True)
        routing = MoERouting(
            token=torch.tensor([[0, 0, 1], [0, 0, 1]]),
            token_mask=torch.tensor([[True, True, True], [True, True, False]]),
        )

        # Failed optimizer step discards accumulated routing counts without updating biases
        with restore_moe_routing(routing):
            moe_checkpoint(transition, hidden).sum().backward()
        update_moe_after_optimizer_step(transition, False)
        assert int(transition.feed_forward.global_bias_update_steps.item()) == 0
        assert transition.feed_forward.token_window.tolist() == [0, 0, 0, 0]

        # Successful step commits single-pass counts (checkpoint replay does not double-count)
        transition.zero_grad(set_to_none=True)
        with restore_moe_routing(routing):
            moe_checkpoint(transition, hidden.detach().requires_grad_()).sum().backward()
        update_moe_after_optimizer_step(transition, True)

        assert int(transition.feed_forward.global_bias_update_steps.item()) == 1
        assert transition.feed_forward.token_window.tolist() == [4, 1, 0, 0]
        assert float(transition.feed_forward.global_routing_bias[0].item()) < 0.0
        assert transition.feed_forward.bias_update_steps.tolist() == [1, 0, 0, 0]
        assert float(transition.feed_forward.routing_bias[0, 0].item()) < 0.0
        assert float(transition.feed_forward.routing_bias[1].abs().max().item()) == 0.0

    def test_multimodal_gradients(self, dtype: torch.dtype) -> None:
        torch.manual_seed(99)
        cfg = MoEConfig(num_experts=4, top_k=1, hidden_divisor=2)
        transition = MoETransition(ConditionedTransition(8, 6, expansion=2, backend="eager"), cfg).to(dtype)
        atom_pair = MoEAtomPair(FeedForward(4, 8, num_hidden_layers=2, bias=False, activation="relu"), cfg).to(dtype)
        hidden = torch.ones(1, 3, 8, dtype=dtype, requires_grad=True)
        cond = torch.ones(1, 3, 6, dtype=dtype, requires_grad=True)
        atom_pair_hidden = torch.ones(1, 2, 2, 2, 4, dtype=dtype, requires_grad=True)
        with multimodal_moe_routing(
            token_modalities=torch.tensor([[0, 1, 2]]),
            token_mask=torch.tensor([[True, True, True]]),
            chain_index=torch.tensor([[0, 0, 1]]),
        ) as ctx:
            ctx.atom_pair = torch.zeros(1, 2, 2, 2, dtype=torch.long)
            ctx.atom_pair_mask = torch.ones(1, 2, 2, 2, dtype=torch.bool)
            loss = transition(hidden, cond).sum() + atom_pair(atom_pair_hidden).sum()
        loss.backward()
        for layer in (transition, atom_pair):
            assert all(p.grad is not None for p in layer.feed_forward.parameters())
