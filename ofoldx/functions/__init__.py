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


r"""Stateless tensor operations and losses."""

from __future__ import annotations

from .alignment import affine_gap_alignment, gdt_paths, inter_residue_lddt_counts, tm_search
from .atom.window import atom_to_token_mean, token_pair_to_atom_window_gather, token_to_atom_broadcast
from .attention import multihead_projected_attention, projected_attention, triangle_attention
from .batch import (
    flatten_batch,
    insert_sample_axis,
    nested_batch_dim,
    nested_gather,
    nested_like,
    repeat_batch,
    unflatten_batch,
)
from .equivariant import spherical_harmonics, spherical_harmonics_up_to
from .feedforward import swiglu, transition
from .geometry import (
    atom37_to_torsion_angles,
    axis_angle_to_matrix,
    axis_angle_to_quaternion,
    coordinate_distogram,
    dihedral_angle,
    frames_to_atom14_positions,
    matrix_to_axis_angle,
    matrix_to_quaternion,
    modify_conformer_batch,
    modify_conformer_torsion_angles,
    pairwise_distance,
    quaternion_to_matrix,
    rotation_from_two_vectors,
    smoothed_vector_norm,
    torsion_angles_to_frames,
    uniform_random_rotation,
    virtual_beta_carbon,
    weighted_rigid_align,
)
from .graph import gather_nodes, masked_knn
from .guidance import (
    contact_guidance_energy,
    contact_guidance_gradient,
    template_guidance_energy,
    template_guidance_gradient,
)
from .losses import (
    allatom_lddt,
    allatom_lddt_loss,
    backbone_bond_geometry_gradient,
    backbone_bond_geometry_loss,
    c6d_loss,
    chiral_gradient,
    chiral_loss,
    cross_entropy,
    fape_loss,
    general_fape_loss,
    hydrogen_bond_energy,
    hydrogen_bond_gradient,
    lddt,
    lennard_jones_energy,
    lennard_jones_gradient,
    resolve_equiv_natives,
    resolve_symmetry,
    structure_loss,
    torsion_angle_loss,
)
from .moe import build_atom_window_routing, build_pair_routing, token_modalities_from_classes
from .msa import (
    categorical_msa_projection,
    outer_product_mean,
    pair_weighted_average,
    sample_msa_row_indices,
    select_msa_row_indices,
)
from .normalization import adaptive_layer_norm, layer_norm
from .pair import (
    banded_pair_mask,
    factorized_pair_linear,
    pair_mask_from_msa_mask,
    pair_mask_from_token_mask,
    pair_norm_projection,
    triangle_multiplication,
)
from .potential import (
    chain_center_separation,
    flat_bottom_radial_potential,
    indexed_distance,
    indexed_distance_with_gradient,
    indexed_signed_dihedral,
    indexed_signed_dihedral_with_gradient,
    linear_flat_bottom_derivative,
    linear_flat_bottom_energy,
    smooth_coordination_potential,
    substrate_interaction_potential,
)
from .projection import project_categories, project_counts, project_features
from .radial import gaussian_radial_basis, radial_basis, uniform_radial_basis
from .reduction import grouped_softmax, indexed_sum, indexed_weighted_mean, weighted_mean
from .symmetry import (
    apply_coordinate_symmetry,
    apply_pair_symmetry,
    copy_main_repeat_1d,
    copy_main_repeat_2d,
    fit_symmetry,
    selected_symmetry_operators,
    symmetry_meta,
    symmetry_operator_table,
    symmetry_subunit_categories,
    update_coordinate_symmetry_subunits,
    update_symmetric_rotations,
    update_symmetry_subunits,
)

__all__ = [
    "adaptive_layer_norm",
    "affine_gap_alignment",
    "allatom_lddt",
    "allatom_lddt_loss",
    "apply_coordinate_symmetry",
    "apply_pair_symmetry",
    "atom37_to_torsion_angles",
    "atom_to_token_mean",
    "axis_angle_to_matrix",
    "axis_angle_to_quaternion",
    "backbone_bond_geometry_gradient",
    "backbone_bond_geometry_loss",
    "banded_pair_mask",
    "build_atom_window_routing",
    "build_pair_routing",
    "c6d_loss",
    "categorical_msa_projection",
    "chain_center_separation",
    "chiral_gradient",
    "chiral_loss",
    "contact_guidance_energy",
    "contact_guidance_gradient",
    "coordinate_distogram",
    "copy_main_repeat_1d",
    "copy_main_repeat_2d",
    "cross_entropy",
    "dihedral_angle",
    "factorized_pair_linear",
    "fape_loss",
    "fit_symmetry",
    "flat_bottom_radial_potential",
    "flatten_batch",
    "frames_to_atom14_positions",
    "gather_nodes",
    "gaussian_radial_basis",
    "gdt_paths",
    "general_fape_loss",
    "grouped_softmax",
    "hydrogen_bond_energy",
    "hydrogen_bond_gradient",
    "indexed_distance",
    "indexed_distance_with_gradient",
    "indexed_signed_dihedral",
    "indexed_signed_dihedral_with_gradient",
    "indexed_sum",
    "indexed_weighted_mean",
    "insert_sample_axis",
    "inter_residue_lddt_counts",
    "layer_norm",
    "lddt",
    "lennard_jones_energy",
    "lennard_jones_gradient",
    "linear_flat_bottom_derivative",
    "linear_flat_bottom_energy",
    "masked_knn",
    "matrix_to_axis_angle",
    "matrix_to_quaternion",
    "modify_conformer_batch",
    "modify_conformer_torsion_angles",
    "multihead_projected_attention",
    "nested_batch_dim",
    "nested_gather",
    "nested_like",
    "outer_product_mean",
    "pair_mask_from_msa_mask",
    "pair_mask_from_token_mask",
    "pair_norm_projection",
    "pair_weighted_average",
    "pairwise_distance",
    "project_categories",
    "project_counts",
    "project_features",
    "projected_attention",
    "quaternion_to_matrix",
    "radial_basis",
    "repeat_batch",
    "resolve_equiv_natives",
    "resolve_symmetry",
    "rotation_from_two_vectors",
    "sample_msa_row_indices",
    "select_msa_row_indices",
    "selected_symmetry_operators",
    "smooth_coordination_potential",
    "smoothed_vector_norm",
    "spherical_harmonics",
    "spherical_harmonics_up_to",
    "structure_loss",
    "substrate_interaction_potential",
    "swiglu",
    "symmetry_meta",
    "symmetry_operator_table",
    "symmetry_subunit_categories",
    "template_guidance_energy",
    "template_guidance_gradient",
    "tm_search",
    "token_modalities_from_classes",
    "token_pair_to_atom_window_gather",
    "token_to_atom_broadcast",
    "torsion_angle_loss",
    "torsion_angles_to_frames",
    "transition",
    "triangle_attention",
    "triangle_multiplication",
    "unflatten_batch",
    "uniform_radial_basis",
    "uniform_random_rotation",
    "update_coordinate_symmetry_subunits",
    "update_symmetric_rotations",
    "update_symmetry_subunits",
    "virtual_beta_carbon",
    "weighted_mean",
    "weighted_rigid_align",
]
