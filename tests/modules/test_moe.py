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

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ofoldx.modules.feedforward import FeedForward
from ofoldx.modules.moe import (
    MoeAtomPair,
    MoeConfig,
    MoeExperts,
    MoeRouting,
    MoeTransition,
    moe_checkpoint,
    multimodal_moe_routing,
    restore_moe_routing,
    update_moe_after_optimizer_step,
)
from ofoldx.modules.transition import ConditionedTransition, Transition

CPU_DTYPES = [torch.float32, torch.float64]


class TestMoeConfig:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"num_experts": 0},
            {"num_experts": 4, "top_k": 5},
            {"floor_ema_beta": 1.0},
            {"floor_max_bias": 0.0},
        ],
        ids=["experts", "top-k", "ema-decay", "bias-limit"],
    )
    def test_config_validation(self, overrides: dict[str, float], invalid) -> None:
        assert MoeConfig(num_experts=8, top_k=2, hidden_divisor=2).num_experts == 8
        invalid(MoeConfig, **overrides)


class TestMoeExperts:
    @pytest.mark.parametrize("dtype", CPU_DTYPES)
    def test_packed_adamw(self, dtype: torch.dtype) -> None:
        torch.manual_seed(47)
        config = MoeConfig(num_experts=3, top_k=1, hidden_divisor=1)
        model = MoeExperts(4, 6, config, num_groups=3).to(dtype)
        model.routing_bias.copy_(2 * torch.eye(3))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
        reference = model.output_weight.detach().clone().requires_grad_()
        reference_optimizer = torch.optim.AdamW([reference], lr=0.01, weight_decay=0.1)
        hidden = torch.randn(2, 4, dtype=dtype)

        for active in (0, 1, 2):
            mask = torch.tensor([active != 2, False])
            optimizer.zero_grad()
            reference_optimizer.zero_grad()
            group_indices = torch.tensor([active, 2])
            model(hidden, group_indices, mask, collect_stats=False).sum().backward()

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

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_buffer_precision_on_cast(self, dtype: torch.dtype) -> None:
        config = MoeConfig(num_experts=4, top_k=2, hidden_divisor=2)
        experts = MoeExperts(8, 16, config, num_groups=4, activation="swiglu")
        experts.routing_bias.fill_(1.0e-5)
        experts.modality_floor_load_ema.fill_(1.0)

        experts.to(dtype)
        assert experts.router.weight.dtype == dtype
        assert experts.routing_bias.dtype == dtype
        assert experts.global_routing_bias.dtype == dtype
        assert experts.modality_floor_load_ema.dtype == dtype
        assert experts.modality_floor_assignment_ema.dtype == dtype

    @pytest.mark.parametrize("dtype", CPU_DTYPES)
    def test_missing_expert(self, dtype: torch.dtype) -> None:
        config = MoeConfig(num_experts=2, top_k=1, hidden_divisor=1)
        model = MoeExperts(4, 4, config, num_groups=1).to(dtype)
        model.global_routing_bias[1] = 2
        weights = (model.gate_weight[:1], model.value_weight[:1], model.output_weight[:1])
        with pytest.raises(ValueError, match="one row per routed expert"):
            model(torch.ones(1, 4, dtype=dtype), torch.tensor([0]), None, expert_weights=weights)

    @pytest.mark.parametrize("external", [False, True], ids=["native", "external"])
    @pytest.mark.parametrize("activation", ["swiglu", "relu"])
    @pytest.mark.parametrize("dtype", CPU_DTYPES)
    def test_expert_projections(self, activation: str, external: bool, dtype: torch.dtype) -> None:
        torch.manual_seed(43)
        config = MoeConfig(num_experts=3, top_k=2, hidden_divisor=2, routed_scale=0.75)
        experts = MoeExperts(8, 8, config, num_groups=1, activation=activation).to(dtype).eval()
        experts.global_routing_bias[2] = -2
        hidden = torch.rand(5, 8, dtype=dtype, requires_grad=True)
        group_indices = torch.zeros(5, dtype=torch.long)
        if activation == "swiglu":
            native = (experts.gate_weight, experts.value_weight, experts.output_weight)
        else:
            native = (experts.input_weight, experts.intermediate_weight, experts.output_weight)
        assert [w.shape for w in native] == [(3, 4, 8), (3, 4, 8 if activation == "swiglu" else 4), (3, 8, 4)]
        sources = tuple(torch.rand_like(w, requires_grad=True) for w in native) if external else native
        weights = tuple(w * 0.25 for w in sources) if external else native

        scores = F.linear(hidden, experts.router.weight).sigmoid()[:, :2]
        routing_weights = scores / scores.sum(-1, keepdim=True)
        actual = experts(hidden, group_indices=group_indices, mask=None, expert_weights=weights if external else None)
        expected = experts.shared_expert(hidden)
        for index in range(2):
            first, second, third = (w[index] for w in weights)
            projected = F.linear(hidden, first)
            if activation == "swiglu":
                activated = F.silu(projected) * F.linear(hidden, second)
            else:
                activated = F.relu(F.linear(F.relu(projected), second))
            expected = expected + config.routed_scale * routing_weights[:, index, None] * F.linear(activated, third)

        torch.testing.assert_close(actual, expected)
        inputs = (hidden, experts.router.weight, *experts.shared_expert.parameters(), *sources)
        grad = torch.randn_like(actual)
        expected_grads = torch.autograd.grad(expected, inputs, grad, retain_graph=True)
        actual.backward(grad)
        torch.testing.assert_close(tuple(t.grad for t in inputs), expected_grads)
        if external:
            assert all(w.grad is None for w in native)


@pytest.mark.parametrize("dtype", CPU_DTYPES)
class TestMoeTransition:
    @pytest.mark.parametrize("route", ["ambient", "explicit", "direct", "compiled"])
    def test_checkpoint_replay(self, route: str, dtype: torch.dtype) -> None:
        config = MoeConfig(num_experts=3, top_k=2, hidden_divisor=1)
        transition = MoeTransition(Transition(4, expansion=2), config).to(dtype)
        hidden = torch.randn(1, 2, 4, dtype=dtype, requires_grad=True)
        routing = MoeRouting(token=torch.tensor([[0, 1]], dtype=torch.int32))
        if route == "ambient":
            with restore_moe_routing(routing):
                output = moe_checkpoint(transition, hidden)
        elif route in {"explicit", "compiled"}:
            forward = (
                torch.compile(moe_checkpoint, fullgraph=True, backend="aot_eager")
                if route == "compiled"
                else moe_checkpoint
            )
            output = forward(transition, hidden, routing=routing)
        else:
            output = moe_checkpoint(transition.feed_forward, hidden, routing.token, None)

        loss = output.sum()
        first = torch.autograd.grad(loss, hidden, retain_graph=True)
        torch.testing.assert_close(torch.autograd.grad(loss, hidden), first)
        update_moe_after_optimizer_step(transition, True)
        assert transition.feed_forward.token_window.tolist() == [1, 1, 0, 0]
        assert transition.feed_forward.load_window.sum(-1).tolist() == [2, 2, 0, 0]

    def test_msa_mask(self, dtype: torch.dtype) -> None:
        config = MoeConfig(num_experts=2, top_k=1, hidden_divisor=1)
        layer = MoeTransition(Transition(4, expansion=2), config).to(dtype).eval()
        tokens = torch.tensor([[0, 1, 0]])
        token_mask = torch.tensor([[True, False, True]])
        msa_mask = torch.tensor([[[True, True, False], [False, True, True]]])
        valid = msa_mask & token_mask[:, None]
        hidden = torch.randn(1, 2, 3, 4, dtype=dtype).masked_fill(~valid.unsqueeze(-1), torch.nan)

        actual = layer(hidden, mask=msa_mask, routing=MoeRouting(token=tokens, token_mask=token_mask))
        expected = layer(hidden[valid], routing=MoeRouting(token=tokens[:, None].expand_as(valid)[valid]))
        torch.testing.assert_close(actual[valid], expected)
        torch.testing.assert_close(actual[~valid], torch.zeros_like(actual[~valid]))

    def test_masked_conditioning(self, dtype: torch.dtype) -> None:
        config = MoeConfig(num_experts=2, top_k=1, hidden_divisor=1)
        layer = MoeTransition(ConditionedTransition(4, 3), config).to(dtype).eval()
        mask = torch.tensor([[True, False, True], [False, True, True]])
        groups = torch.tensor([[0, 1, 0], [2, 1, 0]])
        hidden = torch.randn(2, 3, 4, dtype=dtype).masked_fill(~mask.unsqueeze(-1), torch.nan).requires_grad_()
        conditioning = torch.randn(2, 3, 3, dtype=dtype).masked_fill(~mask.unsqueeze(-1), torch.nan).requires_grad_()

        actual = layer(hidden, conditioning, routing=MoeRouting(token=groups, token_mask=mask))
        expected = layer(hidden[mask], conditioning[mask], routing=MoeRouting(token=groups[mask]))
        torch.testing.assert_close(actual[mask], expected)
        torch.testing.assert_close(actual[~mask], torch.zeros_like(actual[~mask]))
        inputs = (hidden, conditioning, *layer.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)
        )

    def test_chunked_inference_parity(self, dtype: torch.dtype) -> None:
        torch.manual_seed(1016)
        config = MoeConfig(num_experts=4, top_k=2, hidden_divisor=2)
        layer = MoeTransition(Transition(8, expansion=2), config, "pair").to(dtype).eval()

        token_mask = torch.tensor([[True, True, False, True, False]])
        pair_mask = token_mask.unsqueeze(-1) & token_mask.unsqueeze(-2)
        hidden = torch.randn(1, 5, 5, 8, dtype=dtype).masked_fill(~pair_mask.unsqueeze(-1), float("nan"))
        group_indices = torch.randint(0, 14, (1, 5, 5)).masked_fill(~pair_mask, -17)
        routing = SimpleNamespace(pair=group_indices, pair_mask=pair_mask, collect_stats=False)

        with torch.no_grad():
            layer.feed_forward.inference_position_chunk_size = None
            unchunked = layer(hidden, routing=routing)
            layer.feed_forward.inference_position_chunk_size = 6
            chunked = layer(hidden, routing=routing)

        assert torch.isfinite(chunked).all()
        torch.testing.assert_close(chunked, unchunked)

    def test_checkpoint_and_load_balancing(self, dtype: torch.dtype) -> None:
        torch.manual_seed(42)
        config = MoeConfig(
            num_experts=4,
            top_k=1,
            hidden_divisor=2,
            bias_update_rate=0.01,
            floor_min_effective_experts=3.5,
            floor_update_rate=0.02,
            floor_min_positions=4,
        )
        transition = MoeTransition(Transition(8, expansion=2), config, "token").to(dtype).train()
        with torch.no_grad():
            transition.feed_forward.router.weight.zero_()
            transition.feed_forward.router.weight[0].fill_(5.0)

        hidden = torch.ones(2, 3, 8, dtype=dtype, requires_grad=True)
        routing = MoeRouting(
            token=torch.tensor([[0, 0, 1], [0, 0, 1]]),
            token_mask=torch.tensor([[True, True, True], [True, True, False]]),
        )

        with restore_moe_routing(routing):
            moe_checkpoint(transition, hidden).sum().backward()
        update_moe_after_optimizer_step(transition, False)
        assert int(transition.feed_forward.global_bias_update_steps.item()) == 0
        assert transition.feed_forward.token_window.tolist() == [0, 0, 0, 0]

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
        config = MoeConfig(num_experts=4, top_k=1, hidden_divisor=2)
        transition = MoeTransition(ConditionedTransition(8, 6, expansion=2).to(dtype), config)
        atom_pair = MoeAtomPair(FeedForward(4, 8, num_hidden_layers=2, bias=False, activation="relu").to(dtype), config)
        hidden = torch.ones(1, 3, 8, dtype=dtype, requires_grad=True)
        conditioning = torch.ones(1, 3, 6, dtype=dtype, requires_grad=True)
        atom_pair_hidden = torch.ones(1, 2, 2, 2, 4, dtype=dtype, requires_grad=True)
        with multimodal_moe_routing(
            token_modalities=torch.tensor([[0, 1, 2]]),
            token_mask=torch.tensor([[True, True, True]]),
            chain_index=torch.tensor([[0, 0, 1]]),
            atom_to_token=torch.zeros(1, 4, dtype=torch.long),
            atom_mask=torch.ones(1, 4, dtype=torch.bool),
            num_query_atoms=2,
            num_key_atoms=2,
        ):
            loss = transition(hidden, conditioning).sum() + atom_pair(atom_pair_hidden).sum()
        loss.backward()
        for layer in (transition, atom_pair):
            assert all(p.dtype == dtype and p.grad is not None for p in layer.feed_forward.parameters())
