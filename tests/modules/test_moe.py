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
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from danling.tensors import NestedTensor
from torch import nn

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
    clear_moe_inference_cache,
    enable_moe_optimizer_preparation,
    fixed_moe_inference_weights,
    moe_checkpoint,
    multimodal_moe_routing,
    prepare_moe_optimizer_step,
    restore_moe_routing,
    token_modalities_from_classes,
    update_moe_after_optimizer_step,
)
from ofoldx.modules.transition import ConditionedTransition, Transition
from tests.modules import require_oops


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
    @pytest.mark.parametrize("backend", ["eager", "aot_eager"])
    def test_compiled_optimizer_step(self, backend: str) -> None:
        torch.manual_seed(47)
        cfg = MoEConfig(num_experts=3, top_k=1, hidden_divisor=1)
        model = MoEExperts(4, 4, cfg, groups=3).train()
        model.backend = "eager"
        with torch.no_grad():
            model.routing_bias.copy_(10.0 * torch.eye(3))
        model.enable_optimizer_preparation()
        forward = torch.compile(model, backend=backend, fullgraph=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        hidden = torch.randn(2, 4)
        groups = torch.tensor([1, 0])
        mask = torch.tensor([True, False])
        weights = [expert.output_projection.weight for expert in model.experts]
        before = [weight.detach().clone() for weight in weights]
        forward(hidden, torch.full_like(groups, 2), None, collect_stats=False)
        output = forward(hidden, groups, mask, collect_stats=False)
        output.square().sum().backward()
        model.prepare_optimizer_step()
        optimizer.step()

        assert torch.equal(weights[0], before[0])  # Masked input.
        assert not torch.equal(weights[1], before[1])
        assert torch.equal(weights[2], before[2])  # Forward only.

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

    def test_fixed_inference_weights_scope(self) -> None:
        torch.manual_seed(7)
        cfg = MoEConfig(num_experts=3, top_k=1, hidden_divisor=1)
        experts = MoEExperts(4, 4, cfg, groups=2, activation="swiglu").eval()
        experts.backend = "eager"
        hidden = torch.randn(3, 4)
        groups = torch.tensor([0, 1, 0])

        with torch.no_grad():
            with fixed_moe_inference_weights():
                scoped = experts(hidden, groups, None)
                explicit = experts(hidden, groups, None, expert_weights=experts.prepare_weights())
            torch.testing.assert_close(scoped, explicit)

            for expert in experts.experts:
                expert.gate_projection.weight.add_(2.0)
            clear_moe_inference_cache(experts)
            updated = experts(hidden, groups, None)
            assert not torch.allclose(scoped, updated)

            reloaded = deepcopy(experts)
            reloaded.load_state_dict(experts.state_dict())
            torch.testing.assert_close(reloaded(hidden, groups, None), updated)

    @pytest.mark.parametrize("activation", ["swiglu", "relu"])
    @pytest.mark.parametrize(
        ("device", "backend"),
        [
            ("cpu", "eager"),
            pytest.param(
                "cuda", "eager", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
            ),
            pytest.param(
                "cuda", "oops", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
            ),
        ],
    )
    def test_explicit_expert_weights(self, activation: str, device: str, backend: str) -> None:
        if backend == "oops":
            if activation == "swiglu":
                require_oops("routed_swiglu")
            else:
                require_oops("moe_dispatch", "grouped_mm", "moe_combine")
        torch.manual_seed(43)
        cfg = MoEConfig(num_experts=3, top_k=2, hidden_divisor=1, routed_scale=0.75)
        experts = MoEExperts(8, 4, cfg, groups=1, activation=activation).to(device).eval()
        experts.backend = backend
        experts.global_routing_bias[2] = -2  # Always select experts 0 and 1.
        hidden = torch.rand(5, 8, device=device, requires_grad=True)
        groups = torch.zeros(5, device=device, dtype=torch.long)
        weights = tuple((torch.rand_like(w) * 0.25).requires_grad_() for w in experts.prepare_weights())

        actual = experts(hidden, groups, None, expert_weights=weights)
        scores = experts.router(hidden).sigmoid()[:, :2]
        routes = scores / scores.sum(-1, keepdim=True)
        expected = experts.shared_expert(hidden)
        for index in range(2):
            first, second, third = (w[index] for w in weights)
            projected = F.linear(hidden, first)
            if activation == "swiglu":
                activated = F.silu(projected) * F.linear(hidden, second)
            else:
                activated = F.relu(F.linear(F.relu(projected), second))
            expected = expected + cfg.routed_scale * routes[:, index, None] * F.linear(activated, third)

        torch.testing.assert_close(actual, expected)
        inputs = (hidden, experts.router.weight, *weights)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad)
        )

    @pytest.mark.parametrize("batch_first", [True, False])
    def test_nested_tensor_forward(self, batch_first: bool) -> None:
        cfg = MoEConfig(num_experts=3, top_k=2, hidden_divisor=1)
        experts = MoEExperts(4, 4, cfg, groups=4, activation="swiglu").eval()
        experts.backend = "eager"
        parts = [torch.randn(2, 4), torch.randn(3, 4)]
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


class TestMoETransition:
    def test_chunked_inference_parity(self) -> None:
        torch.manual_seed(1016)
        cfg = MoEConfig(num_experts=4, top_k=2, hidden_divisor=2)
        layer = MoETransition(Transition(8, expansion=2, backend="eager"), cfg, "pair").eval()
        layer.feed_forward.backend = "eager"

        token_mask = torch.tensor([[True, True, False, True, False]])
        pair_mask = token_mask.unsqueeze(-1) & token_mask.unsqueeze(-2)
        hidden = torch.randn(1, 5, 5, 8).masked_fill(~pair_mask.unsqueeze(-1), float("nan"))
        groups = torch.randint(0, 14, (1, 5, 5)).masked_fill(~pair_mask, -17)
        routing = SimpleNamespace(pair=groups, pair_mask=pair_mask, collect_stats=False)

        with torch.no_grad():
            layer.feed_forward.inference_position_chunk_size = None
            unchunked = layer(hidden, routing=routing)
            layer.feed_forward.inference_position_chunk_size = 6
            chunked = layer(hidden, routing=routing)

        assert torch.isfinite(chunked).all()
        torch.testing.assert_close(chunked, unchunked)

    def test_checkpoint_and_load_balancing(self) -> None:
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
        transition = MoETransition(Transition(8, expansion=2, backend="eager"), cfg, "token").train()
        transition.feed_forward.backend = "eager"
        with torch.no_grad():
            transition.feed_forward.router.weight.zero_()
            transition.feed_forward.router.weight[0].fill_(5.0)

        hidden = torch.ones(2, 3, 8, requires_grad=True)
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

    def test_optimizer_step_preparation(self) -> None:
        torch.manual_seed(99)
        cfg = MoEConfig(num_experts=4, top_k=1, hidden_divisor=2)
        container = nn.ModuleDict(
            {
                "cond": MoETransition(ConditionedTransition(8, 6, expansion=2, backend="eager"), cfg, "token"),
                "atom_pair": MoEAtomPair(FeedForward(4, 8, num_hidden_layers=2, bias=False, activation="relu"), cfg),
            }
        ).train()
        for mod in container.modules():
            if isinstance(mod, MoEExperts):
                mod.backend = "eager"
                with torch.no_grad():
                    mod.global_routing_bias.fill_(-10.0)
                    mod.global_routing_bias[1] = 10.0

        enable_moe_optimizer_preparation(container)
        hidden = torch.ones(1, 3, 8, requires_grad=True)
        cond = torch.ones(1, 3, 6, requires_grad=True)
        atom_pair_hidden = torch.ones(1, 2, 2, 2, 4, requires_grad=True)
        with multimodal_moe_routing(
            token_modalities=torch.tensor([[0, 1, 2]]),
            token_mask=torch.tensor([[True, True, True]]),
            chain_index=torch.tensor([[0, 0, 1]]),
        ) as ctx:
            ctx.atom_pair = torch.zeros(1, 2, 2, 2, dtype=torch.long)
            ctx.atom_pair_mask = torch.ones(1, 2, 2, 2, dtype=torch.bool)
            loss = container["cond"](hidden, cond).sum() + container["atom_pair"](atom_pair_hidden).sum()
        loss.backward()

        for mod in container.modules():
            if isinstance(mod, MoEExperts):
                for idx in (0, 2, 3):
                    for param in mod.experts[idx].parameters():
                        param.grad = torch.zeros_like(param)

        prepare_moe_optimizer_step(container)
        for mod in container.modules():
            if isinstance(mod, MoEExperts):
                for idx in (0, 2, 3):
                    assert all(param.grad is None for param in mod.experts[idx].parameters())
                assert all(param.grad is not None for param in mod.experts[1].parameters())
                assert all(param.grad is not None for param in mod.shared_expert.parameters())
                assert mod.router.weight.grad is not None
