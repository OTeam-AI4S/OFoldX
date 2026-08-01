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

r"""Training-free guidance terms, schedules, and composition config."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, cast

import torch
from tensordict import TensorClass
from torch import Tensor

from ...data.guidance import ContactGuidanceContext
from ...errors import RequestRef, fail
from ...functions.diffusion.sampling import draw_normal


def steering_features(input: Any, *, atom_features: Tensor, element_slice: slice) -> dict[str, Tensor]:
    r"""
    Assemble the guidance steering feature dict consumed by the physical potentials.

    Args:
        input: Input batch providing the constraint index and mask tensors.
        atom_features: Atom features with shape ``(B, M, atom_feature_size)``.
        element_slice: Element channels in the atom features.

    Returns:
        Mapping from steering feature name to a device-placed tensor (empty tensors when a feature is absent).
    """
    device = atom_features.device
    return {
        "atom_to_token": input.atom_to_token.to(device=device),
        "chain_index": input.chain_index.to(device=device, dtype=torch.long),
        "atom_mask": input.atom_mask.to(device=device),
        "reference_elements": atom_features[..., element_slice].to(device=device),
        "geometry_pair_index": input.geometry_pair_index.to(device=device, dtype=torch.long),
        "geometry_bond_mask": input.geometry_bond_mask.to(device=device, dtype=torch.bool),
        "geometry_angle_mask": input.geometry_angle_mask.to(device=device, dtype=torch.bool),
        "geometry_upper_bounds": input.geometry_upper_bounds.to(device=device),
        "geometry_lower_bounds": input.geometry_lower_bounds.to(device=device),
        "chiral_atom_index": input.chiral_atom_index.to(device=device, dtype=torch.long),
        "chiral_atom_positive": input.chiral_atom_positive.to(device=device, dtype=torch.bool),
        "stereobond_index": input.stereobond_index.to(device=device, dtype=torch.long),
        "stereobond_trans": input.stereobond_trans.to(device=device, dtype=torch.bool),
        "planar_bond_index": input.planar_bond_index.to(device=device, dtype=torch.long),
        "connected_chain_index": input.connected_chain_index.to(device=device, dtype=torch.long),
        "connected_atom_index": input.connected_atom_index.to(device=device, dtype=torch.long),
        "symmetric_chain_index": input.symmetric_chain_index.to(device=device, dtype=torch.long),
    }


def contact_guidance_contexts(
    input: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[ContactGuidanceContext, ...]:
    r"""Lower coordinate-invariant contact and template guidance inputs once per sampler call."""
    contexts = []
    for batch_index in range(input.atom_mask.shape[0]):
        contact_pair_index = input.contact_pair_index[batch_index].to(device=device, dtype=torch.long)
        contact_threshold = input.contact_thresholds[batch_index].to(device=device, dtype=dtype)
        contact_union_index = input.contact_union_index[batch_index].to(device=device, dtype=torch.long)
        contact_union_masks = tuple(contact_union_index == union for union in contact_union_index.unique())
        if input.template_force is None:
            template_reference = None
            template_reference_mask = None
            template_frame_index = None
            template_threshold = None
        else:
            template_force = input.template_force[batch_index].to(device=device, dtype=torch.bool)
            template_reference = cast(Tensor, input.template_pseudo_beta_positions)[batch_index, template_force].to(
                device=device, dtype=dtype
            )
            template_reference_mask = cast(Tensor, input.template_pseudo_beta_mask)[batch_index, template_force].to(
                device=device, dtype=dtype
            )
            template_reference_mask = template_reference_mask * input.token_mask[batch_index].to(
                device=device, dtype=dtype
            )
            template_frame_index = cast(Tensor, input.template_visibility_index)[batch_index, template_force].to(
                device=device, dtype=torch.long
            )
            template_threshold = cast(Tensor, input.template_force_threshold)[batch_index, template_force].to(
                device=device, dtype=dtype
            )
        token_representative_atom_index = input.token_representative_atom_index[batch_index].to(
            device=device, dtype=torch.long
        )
        atom_to_token = input.atom_to_token[batch_index].to(device=device, dtype=torch.long)
        contexts.append(
            ContactGuidanceContext(
                contact_pair_index=contact_pair_index,
                contact_threshold=contact_threshold,
                contact_union_masks=contact_union_masks,
                template_reference=template_reference,
                template_reference_mask=template_reference_mask,
                template_frame_index=template_frame_index,
                template_threshold=template_threshold,
                token_representative_atom_index=token_representative_atom_index,
                atom_to_token=atom_to_token,
            )
        )
    return tuple(contexts)


def contact_guidance_active(contexts: tuple[ContactGuidanceContext, ...]) -> bool:
    r"""Return whether any context carries contact or template guidance constraints."""
    return any(
        context.contact_pair_index.shape[1]
        or (context.template_reference is not None and context.template_reference.shape[0])
        for context in contexts
    )


@dataclass(frozen=True)
class TfgVinaStericTerm:
    r"""
    Configure the interchain Vina steric TFG term.

    Attributes:
        interval: Number of diffusion transitions between evaluations.
        weight: Energy weight or normalized-time schedule.
        buffer: Fractional active-pair threshold below the van-der-Waals
            equilibrium distance.
    """

    interval: int = 1
    weight: float | Callable[[float], float] = 0.1
    buffer: float | Callable[[float], float] = 0.225


@dataclass(frozen=True)
class TfgExperimentalTorsionTerm:
    r"""
    Configure the experimental-torsion TFG term.

    Attributes:
        interval: Number of diffusion transitions between evaluations.
        weight: Energy weight or normalized-time schedule.
    """

    interval: int = 1
    weight: float | Callable[[float], float] = 0.0015


@dataclass(frozen=True)
class TfgInterchainBondTerm:
    r"""
    Configure the covalent interchain-bond TFG term.

    Attributes:
        interval: Number of diffusion transitions between evaluations.
        weight: Energy weight or normalized-time schedule.
        buffer: Flat-bottom upper bond distance in angstroms, or its schedule.
    """

    interval: int = 1
    weight: float | Callable[[float], float] = 0.15
    buffer: float | Callable[[float], float] = 2.0


@dataclass(frozen=True)
class TfgPairwiseDistanceTerm:
    r"""
    Configure the component-local bond, angle, and clash TFG term.

    Attributes:
        interval: Number of diffusion transitions between evaluations.
        weight: Energy weight or normalized-time schedule.
        enable_projection: Whether this term participates in projection.
        bond_buffer: Fractional slack for direct-bond bounds, or its schedule.
        angle_buffer: Fractional slack for angle-derived bounds, or its schedule.
        clash_buffer: Fractional slack for non-bonded lower bounds, or its schedule.
    """

    interval: int = 1
    weight: float | Callable[[float], float] = 0.5
    enable_projection: bool = True
    bond_buffer: float | Callable[[float], float] = 0.0
    angle_buffer: float | Callable[[float], float] = 0.0
    clash_buffer: float | Callable[[float], float] = 0.0


@dataclass(frozen=True)
class TfgChiralAtomTerm:
    r"""
    Configure the tetrahedral-chirality TFG term.

    Attributes:
        interval: Number of diffusion transitions between evaluations.
        weight: Energy weight or normalized-time schedule. Projection is
            independent of this weight.
        enable_projection: Whether this term participates in projection.
        buffer: Minimum signed chiral angle in radians, or its schedule.
        scale_x: Preserve affected-chain radii of gyration after projection.
    """

    interval: int = 1
    weight: float | Callable[[float], float] = 0.0
    enable_projection: bool = True
    buffer: float | Callable[[float], float] = 0.6155
    scale_x: bool = True


@dataclass(frozen=True)
class TfgStereobondTerm:
    r"""
    Configure the stereogenic double-bond TFG term.

    Attributes:
        interval: Number of diffusion transitions between evaluations.
        weight: Energy weight or normalized-time schedule.
        buffer: Angular tolerance in radians, or its schedule.
    """

    interval: int = 1
    weight: float | Callable[[float], float] = 0.25
    buffer: float | Callable[[float], float] = 0.52360


@dataclass(frozen=True)
class TfgPlanarImproperTerm:
    r"""
    Configure the planar-improper TFG term.

    Attributes:
        interval: Number of diffusion transitions between evaluations.
        weight: Energy weight or normalized-time schedule.
    """

    interval: int = 1
    weight: float | Callable[[float], float] = 0.12


@dataclass(frozen=True)
class TfgLinearBondTerm:
    r"""
    Configure the linear-bond TFG term.

    Attributes:
        interval: Number of diffusion transitions between evaluations.
        weight: Energy weight or normalized-time schedule.
        buffer: Angular tolerance in radians, or its schedule.
    """

    interval: int = 1
    weight: float | Callable[[float], float] = 0.25
    buffer: float | Callable[[float], float] = 0.08726646259


@dataclass(frozen=True)
class TfgGuidance:
    r"""
    Configure training-free chemical guidance.

    ``TfgGuidance()`` is the released enabled configuration. Set an
    individual term to ``None`` to remove it.

    Attributes:
        rho: Strength of the gradient propagated through the denoiser to noisy
            coordinates.
        mu: Direct clean-coordinate log-probability ascent step size.
        monte_carlo_std: Standard deviation of clean-coordinate perturbations
            used for Monte Carlo smoothing.
        num_monte_carlo_samples: Number of Monte Carlo perturbations when the
            standard deviation is nonzero.
        num_outer_steps: TFG predictor-corrector iterations per diffusion transition.
        num_inner_steps: Direct clean-coordinate refinement iterations per outer step.
        num_projection_outer_steps: Passes over the chiral-then-pairwise projection order.
        num_projection_inner_steps: Projection updates for each enabled projection term.
        vina_steric: Interchain Vina steric term, or ``None``.
        experimental_torsion: Experimental-torsion term, or ``None``.
        interchain_bond: Covalent interchain-bond term, or ``None``.
        pairwise_distance: Component-local distance term, or ``None``.
        chiral_atom: Tetrahedral-chirality term, or ``None``.
        stereobond: Stereogenic double-bond term, or ``None``.
        planar_improper: Planar-improper term, or ``None``.
        linear_bond: Linear-bond term, or ``None``.
    """

    rho: float = 0.0
    mu: float = 0.1
    monte_carlo_std: float = 0.0
    num_monte_carlo_samples: int = 1
    num_outer_steps: int = 1
    num_inner_steps: int = 20
    num_projection_outer_steps: int = 2
    num_projection_inner_steps: int = 10
    vina_steric: TfgVinaStericTerm | None = field(default_factory=TfgVinaStericTerm)
    experimental_torsion: TfgExperimentalTorsionTerm | None = field(default_factory=TfgExperimentalTorsionTerm)
    interchain_bond: TfgInterchainBondTerm | None = field(default_factory=TfgInterchainBondTerm)
    pairwise_distance: TfgPairwiseDistanceTerm | None = field(default_factory=TfgPairwiseDistanceTerm)
    chiral_atom: TfgChiralAtomTerm | None = field(default_factory=TfgChiralAtomTerm)
    stereobond: TfgStereobondTerm | None = field(default_factory=TfgStereobondTerm)
    planar_improper: TfgPlanarImproperTerm | None = field(default_factory=TfgPlanarImproperTerm)
    linear_bond: TfgLinearBondTerm | None = field(default_factory=TfgLinearBondTerm)


def validate_tfg_guidance(guidance: TfgGuidance) -> None:
    if guidance.num_monte_carlo_samples < 1:
        fail("value_invalid", RequestRef("num_monte_carlo_samples", str(guidance.num_monte_carlo_samples)))
    if guidance.num_outer_steps < 1:
        fail("value_invalid", RequestRef("num_outer_steps", str(guidance.num_outer_steps)))
    if guidance.num_inner_steps < 0:
        fail("value_invalid", RequestRef("num_inner_steps", str(guidance.num_inner_steps)))
    if guidance.num_projection_outer_steps < 0:
        fail("value_invalid", RequestRef("num_projection_outer_steps", str(guidance.num_projection_outer_steps)))
    if guidance.num_projection_inner_steps < 0:
        fail("value_invalid", RequestRef("num_projection_inner_steps", str(guidance.num_projection_inner_steps)))

    terms = (
        guidance.vina_steric,
        guidance.experimental_torsion,
        guidance.interchain_bond,
        guidance.pairwise_distance,
        guidance.chiral_atom,
        guidance.stereobond,
        guidance.planar_improper,
        guidance.linear_bond,
    )
    if all(term is None for term in terms):
        fail("value_invalid", RequestRef("tfg_guidance", "no term"))
    for term in terms:
        if term is not None and term.interval < 1:
            fail("value_invalid", RequestRef(f"{type(term).__name__}.interval", str(term.interval)))


def tfg_scalar(
    value: float | Callable[[float], float],
    time: float,
) -> float:
    return float(value(time) if callable(value) else value)


def tfg_monte_carlo_noise(
    guidance: TfgGuidance,
    coordinates: Tensor,
    *,
    generator: torch.Generator | None,
) -> Tensor:
    if guidance.monte_carlo_std == 0.0:
        return coordinates.new_zeros((1, *coordinates.shape))
    noise = draw_normal(
        (guidance.num_monte_carlo_samples, *coordinates.shape),
        device=coordinates.device,
        dtype=coordinates.dtype,
        generator=generator,
    )
    return guidance.monte_carlo_std * noise


def clone_for_grad(value: Any) -> Any:
    r"""Clone tensors inside nested conditioning containers outside inference mode."""
    if isinstance(value, (TensorClass, Tensor)):
        return value.clone()
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{item.name: clone_for_grad(getattr(value, item.name)) for item in fields(value)})
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(clone_for_grad(getattr(value, name)) for name in value._fields))
    if isinstance(value, tuple):
        return tuple(clone_for_grad(item) for item in value)
    return value
