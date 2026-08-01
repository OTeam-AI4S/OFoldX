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

r"""PyTorch RFdiffusion model."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from operator import attrgetter
from operator import index as integer_index
from typing import TYPE_CHECKING, Literal, NamedTuple, NotRequired, TypeAlias, cast

import numpy as np
import torch
import torch.nn.functional as F
from tensordict import TensorClass, tensorclass
from torch import Tensor, einsum, nn

from ...data.residue_constants import AMINO_ACID_ONE_TO_THREE
from ...data.tokenization import STANDARD_AMINO_ACID_TOKENS, TOKEN_INDEX, TOKENS
from ...errors import RequestRef, fail
from ...metrics import categorical_expectation
from ...modules.attention import (
    GatedMultiheadAttentionProjection,
    MultiheadAttention,
    MultiheadAttentionProjection,
    ProjectedAttention,
)
from ...modules.attention.msa import MsaColumnAttention, MsaColumnGlobalAttention
from ...modules.backend import (
    LayerNorm,
    Se3Basis,
    SegmentSoftmaxCsr,
    SegmentSumCsr,
    WeightedTensorProduct,
)
from ...modules.batch import flatten_batch, repeat_batch
from ...modules.diffusion.ddpm import ddpm_forward_step, ddpm_posterior
from ...modules.diffusion.igso3 import (
    calculate_igso3,
    so3_exp_map,
    so3_log_map,
    so3_project_to_rotation,
)
from ...modules.diffusion.sampling import draw_normal
from ...modules.dropout import StructuredDropout
from ...modules.feed_forward import FeedForward
from ...modules.functional import banded_pair_mask, radial_basis, weighted_mean
from ...modules.geometry import (
    apply_rigid_transform,
    dihedral_angle,
    kabsch_transform,
    quaternion_to_rotation,
    rotation_from_two_vectors,
    smoothed_vector_norm,
    virtual_beta_carbon,
)
from ...modules.msa import OuterProductMean
from ...modules.potential import (
    flat_bottom_radial_potential,
    smooth_coordination_potential,
    substrate_interaction_potential,
)
from ...modules.transition import FeedForwardTransition
from ..base import Model
from ..processing import (
    batch_model_validation,
    project_model_coordinates,
    project_model_features,
    skip_model_validation,
)
from ..tensors import TensorCollection
from .config import RfDiffusionConfig, RfDiffusionPairwiseGeometryConfig, RfDiffusionSe3Config

_MASK_CLASS = TOKEN_INDEX["<mask>"]


_UNKNOWN_CLASS = TOKEN_INDEX["X"]


# Fixed dimensions of the RFdiffusion IGSO(3) lookup table (num_sigma x num_omega). The
# table cannot be regenerated exactly from compact parameters, so it is stored as persistent float32 buffers.
_NUM_IGSO3_SIGMA = 500


_NUM_IGSO3_OMEGA = 1000


IGSO3_FIELDS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("cdf", (_NUM_IGSO3_SIGMA, _NUM_IGSO3_OMEGA)),
    ("score_norm", (_NUM_IGSO3_SIGMA, _NUM_IGSO3_OMEGA)),
    ("exp_score_norms", (_NUM_IGSO3_SIGMA,)),
    ("discrete_omega", (_NUM_IGSO3_OMEGA,)),
    ("discrete_sigma", (_NUM_IGSO3_SIGMA,)),
)
_IGSO3_FIELDS = IGSO3_FIELDS


_PAIR_MIN_DISTANCE = 2.0


_PAIR_MAX_DISTANCE = 20.0


_NUM_PAIR_DISTANCE_BINS = 36


RFDIFFUSION_RESIDUE_TYPES = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
    "MAS",
)


#: Index into the parallel atom14 geometry tables.
RFDIFFUSION_RESIDUE_TYPE_INDEX = {name: index for index, name in enumerate(RFDIFFUSION_RESIDUE_TYPES)}


_UNKNOWN_ATOM14_ROW = RFDIFFUSION_RESIDUE_TYPE_INDEX["UNK"]


_MASK_ATOM14_ROW = RFDIFFUSION_RESIDUE_TYPE_INDEX["MAS"]


RFDIFFUSION_UNKNOWN_TOKEN_ID = _UNKNOWN_CLASS


RFDIFFUSION_MASK_TOKEN_ID = _MASK_CLASS


_RESIDUE_TOKEN_ID = {
    **{AMINO_ACID_ONE_TO_THREE[token]: TOKEN_INDEX[token] for token in STANDARD_AMINO_ACID_TOKENS},
    "UNK": RFDIFFUSION_UNKNOWN_TOKEN_ID,
    "MAS": RFDIFFUSION_MASK_TOKEN_ID,
}


_ATOM14_ROWS_BY_TOKEN = torch.full((len(TOKENS),), _UNKNOWN_ATOM14_ROW, dtype=torch.int64)


for _residue_name, _token_id in _RESIDUE_TOKEN_ID.items():
    _ATOM14_ROWS_BY_TOKEN[_token_id] = RFDIFFUSION_RESIDUE_TYPE_INDEX[_residue_name]


RFDIFFUSION_ATOM14_NAMES = (
    ("N", "CA", "C", "O", "CB", None, None, None, None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2", None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "SG", None, None, None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2", None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", None, None, None, None, None),
    ("N", "CA", "C", "O", None, None, None, None, None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2", None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1", None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "SD", "CE", None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "CD", None, None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "OG", None, None, None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "OG1", "CG2", None, None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", None, None),
    ("N", "CA", "C", "O", "CB", "CG1", "CG2", None, None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", None, None, None, None, None, None, None, None, None),
    ("N", "CA", "C", "O", "CB", None, None, None, None, None, None, None, None, None),
)


_CHI_ATOM_NAMES: tuple[tuple[tuple[str, str, str, str] | None, ...], ...] = (
    (None, None, None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1"), None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1"), None, None),
    (("N", "CA", "CB", "SG"), None, None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1"), None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1"), None),
    (None, None, None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1"), None, None),
    (("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1"), None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1"), None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"), ("CB", "CG", "SD", "CE"), None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1"), None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), None, None),
    (("N", "CA", "CB", "OG"), None, None, None),
    (("N", "CA", "CB", "OG1"), None, None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1"), None, None),
    (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1"), None, None),
    (("N", "CA", "CB", "CG1"), None, None, None),
    (None, None, None, None),
    (None, None, None, None),
)


_INITIAL_COORDINATES = torch.full((27, 3), float("nan"))


_INITIAL_COORDINATES[0] = torch.tensor([-0.5272, 1.3593, 0.0000])


_INITIAL_COORDINATES[1] = torch.tensor([0.0000, 0.0000, 0.0000])


_INITIAL_COORDINATES[2] = torch.tensor([1.5233, 0.0000, 0.0000])


_INITIAL_COORDINATES[3] = torch.tensor([2.0505, 1.3593, 0.0000])


_INITIAL_COORDINATES[4] = torch.tensor([-0.5291, -0.7749, -1.2056])


_RF_IDEAL_ATOM14_COORDINATES: tuple[
    tuple[tuple[str, int, tuple[float, float, float]], ...],
    ...,
] = (
    (  # ALA
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5289, -0.7734, -1.1991)),
    ),
    (  # ARG
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5042, -0.7698, -1.2118)),
        ("CG", 4, (0.6396, 1.3794, 0.0)),
        ("CD", 5, (0.5492, 1.3801, 0.0)),
        ("NE", 6, (0.5423, 1.3491, 0.0)),
        ("CZ", 7, (0.7650, 1.1090, 0.0)),
        ("NH1", 7, (0.2012, 2.2965, 0.0)),
        ("NH2", 7, (2.0824, 1.0030, 0.0)),
    ),
    (  # ASN
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5341, -0.7799, -1.1874)),
        ("CG", 4, (0.5778, 1.3881, 0.0)),
        ("OD1", 5, (0.6331, 1.0620, 0.0)),
        ("ND2", 5, (0.5839, -1.1711, 0.0)),
    ),
    (  # ASP
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5162, -0.7757, -1.2144)),
        ("CG", 4, (0.5926, 1.4028, 0.0)),
        ("OD1", 5, (0.5746, 1.0629, 0.0)),
        ("OD2", 5, (0.5738, -1.0627, 0.0)),
    ),
    (  # CYS
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5046, -0.7727, -1.2189)),
        ("SG", 4, (0.7386, 1.6511, 0.0)),
    ),
    (  # GLN
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5226, -0.7776, -1.2109)),
        ("CG", 4, (0.6225, 1.3857, 0.0)),
        ("CD", 5, (0.5788, 1.4021, 0.0)),
        ("OE1", 6, (0.6347, 1.0584, 0.0)),
        ("NE2", 6, (0.5908, -1.1895, 0.0)),
    ),
    (  # GLU
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5197, -0.7737, -1.2137)),
        ("CG", 4, (0.6287, 1.3862, 0.0)),
        ("CD", 5, (0.5850, 1.3849, 0.0)),
        ("OE1", 6, (0.5752, 1.0618, 0.0)),
        ("OE2", 6, (0.5741, -1.0635, 0.0)),
    ),
    (  # GLY
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
    ),
    (  # HIS
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5163, -0.7809, -1.2129)),
        ("CG", 4, (0.6016, 1.3710, 0.0)),
        ("ND1", 6, (-1.8631, -1.0722, 0.0)),
        ("CD2", 5, (0.8918, -1.0184, 0.0)),
        ("CE1", 5, (2.0299, 0.8564, 0.0)),
        ("NE2", 6, (-1.8625, 1.0707, 0.0)),
    ),
    (  # ILE
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5140, -0.7885, -1.2184)),
        ("CG1", 4, (0.5339, 1.4348, 0.0)),
        ("CG2", 4, (0.5319, -0.7693, -1.1994)),
        ("CD1", 5, (0.6106, 1.3829, 0.0)),
    ),
    (  # LEU
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.525, -0.0, -0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5175, -0.7692, -1.2220)),
        ("CG", 4, (0.6652, 1.3823, 0.0)),
        ("CD1", 5, (0.5083, 1.4353, 0.0)),
        ("CD2", 5, (0.5079, -0.7600, 1.2163)),
    ),
    (  # LYS
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5259, -0.7785, -1.2069)),
        ("CG", 4, (0.6291, 1.3869, 0.0)),
        ("CD", 5, (0.5526, 1.4174, 0.0)),
        ("CE", 6, (0.5544, 1.4170, 0.0)),
        ("NZ", 7, (0.5566, 1.3801, 0.0)),
    ),
    (  # MET
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5331, -0.7727, -1.2048)),
        ("CG", 4, (0.6298, 1.3858, 0.0)),
        ("SD", 5, (0.6953, 1.6645, 0.0)),
        ("CE", 6, (0.3383, 1.7581, 0.0)),
    ),
    (  # PHE
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5150, -0.7729, -1.2156)),
        ("CG", 4, (0.6060, 1.3746, 0.0)),
        ("CD1", 5, (0.7078, 1.1928, 0.0)),
        ("CD2", 5, (0.7084, -1.1920, 0.0)),
        ("CE1", 5, (2.0900, 1.1940, 0.0)),
        ("CE2", 5, (2.0897, -1.1939, 0.0)),
        ("CZ", 5, (2.7809, 0.0, 0.0)),
    ),
    (  # PRO
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5649, -0.5888, -1.2966)),
        ("CG", 4, (0.3657, 1.4451, 0.0)),
        ("CD", 5, (0.3744, 1.4582, 0.0)),
    ),
    (  # SER
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5146, -0.7595, -1.2073)),
        ("OG", 4, (0.5021, 1.3081, 0.0)),
    ),
    (  # THR
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5172, -0.7952, -1.2130)),
        ("OG1", 4, (0.4804, 1.3506, 0.0)),
        ("CG2", 4, (0.5334, -0.7239, -1.2267)),
    ),
    (  # TRP
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5136, -0.7712, -1.2173)),
        ("CG", 4, (0.5984, 1.3741, 0.0)),
        ("CD1", 5, (0.8151, 1.0921, 0.0)),
        ("CD2", 5, (0.8753, -1.1538, 0.0)),
        ("NE1", 5, (2.1309, 0.7003, 0.0)),
        ("CE2", 5, (2.1865, -0.6707, 0.0)),
        ("CE3", 5, (0.6541, -2.5366, 0.0)),
        ("CZ2", 5, (3.2813, -1.5205, 0.0)),
        ("CZ3", 5, (1.7521, -3.3888, 0.0)),
        ("CH2", 5, (3.0315, -2.8930, 0.0)),
    ),
    (  # TYR
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5305, -0.7799, -1.2051)),
        ("CG", 4, (0.6104, 1.3840, 0.0)),
        ("CD1", 5, (0.6936, 1.2013, 0.0)),
        ("CD2", 5, (0.6934, -1.2011, 0.0)),
        ("CE1", 5, (2.0751, 1.2013, 0.0)),
        ("CE2", 5, (2.0748, -1.2011, 0.0)),
        ("CZ", 5, (2.7648, 0.0, 0.0)),
        ("OH", 5, (4.1408, 0.0, 0.0)),
    ),
    (  # VAL
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5105, -0.7712, -1.2317)),
        ("CG1", 4, (0.5326, 1.4252, 0.0)),
        ("CG2", 4, (0.5177, -0.7693, 1.2057)),
    ),
    (  # UNK
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5289, -0.7734, -1.1991)),
    ),
    (  # MAS
        ("N", 0, (-0.5272, 1.3593, 0.0)),
        ("CA", 0, (0.0, 0.0, 0.0)),
        ("C", 0, (1.5233, 0.0, 0.0)),
        ("O", 3, (0.6303, 1.0574, 0.0)),
        ("CB", 8, (-0.5289, -0.7734, -1.1991)),
    ),
)


class RfDiffusionModel(Model):
    r"""
    Generate protein backbones with RFdiffusion.

    Accepts [`RfDiffusionInput`][ofoldx.models.rfdiffusion.model.RfDiffusionInput] -- one realised candidate on its
    residue and atom14 axes -- and returns
    [`RfDiffusionOutput`][ofoldx.models.rfdiffusion.model.RfDiffusionOutput] from one denoising pass; ``sample`` runs
    the reverse trajectory and [`RfDiffusionPipeline`][ofoldx.models.rfdiffusion.RfDiffusionPipeline] realises the
    candidate and decodes the sample onto its target.

    Args:
        config: Model architecture and inference configuration.

    Examples:
        Run one denoising pass with a small untrained graph and a locally defined residue.

        >>> import numpy as np
        >>> import torch
        >>> from ofoldx.chemistry import ComponentLibrary, PolymerSequence, Recipe, build_system
        >>> from ofoldx.chemistry.definitions import DefinitionScope, artifact_columns, define_component
        >>> from ofoldx.data import CoordinateEvidence, Structure, replace_coordinates
        >>> from ofoldx.io.cif import parse_cif
        >>> from ofoldx.io.mmcif.decode import decode_components
        >>> from ofoldx.models.rfdiffusion import RfDiffusionConfig, RfDiffusionModel, RfDiffusionProcessor
        >>> block = parse_cif('''data_GLY
        ... _chem_comp.id GLY
        ... _chem_comp.type 'PEPTIDE LINKING'
        ... _chem_comp.one_letter_code G
        ... loop_
        ... _chem_comp_atom.comp_id _chem_comp_atom.atom_id _chem_comp_atom.type_symbol
        ... GLY N N   GLY CA C   GLY C C   GLY O O
        ... loop_
        ... _chem_comp_bond.comp_id _chem_comp_bond.atom_id_1 _chem_comp_bond.atom_id_2 _chem_comp_bond.value_order
        ... GLY N CA SING   GLY CA C SING   GLY C O DOUB
        ... ''').block(0)
        >>> items = decode_components(block.categories, block=block.name).components["GLY"]
        >>> glycine = define_component(items, scope=DefinitionScope.ARCHIVE)
        >>> library = ComponentLibrary(artifact_columns((glycine,)), None)
        >>> recipe = Recipe({"chain": PolymerSequence("polypeptide(L)", ("GLY",))}, {"A": "chain"})
        >>> system, _, _ = build_system(recipe, library)
        >>> positions = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.4, 0.0], [2.5, 2.0, 0.0]])
        >>> structure, _ = replace_coordinates(
        ...     Structure.unobserved(system), np.arange(4), positions,
        ...     scope=np.ones(4, dtype=bool), evidence=CoordinateEvidence.OBSERVED,
        ... )
        >>> inputs = RfDiffusionProcessor().prepare_input(structure, library=library).features
        >>> config = RfDiffusionConfig(denoiser={
        ...     "num_extra_blocks": 0, "num_main_blocks": 0, "num_refinement_blocks": 1,
        ... })
        >>> model = RfDiffusionModel(config).eval().set_backend("eager")
        >>> with torch.inference_mode():
        ...     output = model(inputs)
        >>> output.backbone_coordinates.shape
        torch.Size([1, 1, 3, 3])
    """

    config_class = RfDiffusionConfig
    config: RfDiffusionConfig

    def __init__(self, config: RfDiffusionConfig | None = None) -> None:
        config = self.config_class() if config is None else config
        super().__init__(config)
        denoiser, preprocess = config.denoiser, config.preprocess
        self.denoiser = RfDiffusionDenoiser(
            num_extra_blocks=denoiser.num_extra_blocks,
            num_main_blocks=denoiser.num_main_blocks,
            num_refinement_blocks=denoiser.num_refinement_blocks,
            msa_size=denoiser.msa_size,
            full_msa_size=denoiser.full_msa_size,
            pair_size=denoiser.pair_size,
            template_size=denoiser.template_size,
            num_msa_attention_heads=denoiser.num_msa_attention_heads,
            num_pair_attention_heads=denoiser.num_pair_attention_heads,
            num_template_attention_heads=denoiser.num_template_attention_heads,
            hidden_size=denoiser.hidden_size,
            template_hidden_size=denoiser.template_hidden_size,
            dropout=denoiser.dropout,
            template_single_feature_size=preprocess.template_single_feature_size,
            template_pair_feature_size=preprocess.template_pair_feature_size,
            freeze_track_motif=denoiser.freeze_track_motif,
            trunk_se3=denoiser.trunk_se3,
            refinement_se3=denoiser.refinement_se3,
            pairwise_geometry=denoiser.pairwise_geometry,
        )
        self.num_timesteps = config.diffuser.num_timesteps
        self.template_single_feature_size = preprocess.template_single_feature_size
        self.template_pair_feature_size = preprocess.template_pair_feature_size
        self.sidechain_input = preprocess.sidechain_input
        self.structure_self_conditioning = preprocess.structure_self_conditioning
        self.all_atom_reconstruction = RfDiffusionAllAtomReconstruction()
        # Conversion fills these persistent buffers from the released IGSO(3)
        # lookup table before the model repository is saved.
        for name, shape in _IGSO3_FIELDS:
            self.register_buffer(f"igso3_{name}", torch.zeros(shape, dtype=torch.float32), persistent=True)
        self.register_buffer(
            "igso3_schedule_present",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )
        self.post_init()

    def forward(
        self,
        input: RfDiffusionInput,
        *,
        previous_single: Tensor | None = None,
        previous_pair: Tensor | None = None,
        previous_state: Tensor | None = None,
    ) -> RfDiffusionOutput:
        r"""
        Run one differentiable RFdiffusion denoising pass.

        ``B`` is batch size, ``N`` is residue count, and ``T`` is the number of
        structure-update blocks.

        Args:
            input: Processed input containing noisy atom coordinates with shape
                ``(B, N, A, 3)`` in angstroms and one diffusion timestep per batch item.
            previous_single: Recycled single representation with shape
                ``(B, N, C_single)``, or `None` to start from zeros.
            previous_pair: Recycled pair representation with shape
                ``(B, N, N, C_pair)``, or `None` to start from zeros.
            previous_state: Recycled structure-state representation with shape
                ``(B, N, C_state)``, or `None` to start from zeros.

        Returns:
            An [`RfDiffusionOutput`][] containing final backbone coordinates with shape
                ``(B, N, 3, 3)``, residue and pair representations, sequence and confidence
                logits, and structure trajectories with a leading ``T`` axis.
        """
        input = _normalize_rfdiffusion_input(input, dtype=self.denoiser.msa_embeddings.input_projection.weight.dtype)
        backbone_available = input.noisy_coordinate_mask[..., :3].all()
        if torch.compiler.is_compiling():
            torch._assert_async(backbone_available, "RFdiffusion forward requires a complete noisy backbone")
        elif not bool(backbone_available):
            fail("value_invalid", RequestRef("noisy_coordinate_mask", "incomplete N/CA/C"))
        recycle = (previous_single, previous_pair, previous_state)
        if any(value is None for value in recycle) and not all(value is None for value in recycle):
            fail("value_invalid", RequestRef("previous_state", "partial recycle state"))

        with skip_model_validation():
            (
                latent_msa,
                full_msa,
                template_single_features,
                template_pair_features,
                template_coordinates,
                template_torsion_features,
                template_coordinate_mask,
            ) = self._features(input)
            denoiser_output = self.denoiser(
                latent_msa,
                full_msa,
                input.residue_type_features,
                input.noisy_coordinates,
                input.residue_index,
                template_single_features=template_single_features,
                template_pair_features=template_pair_features,
                template_coordinates=template_coordinates,
                template_torsion_features=template_torsion_features,
                coordinate_mask=input.noisy_coordinate_mask,
                template_coordinate_mask=template_coordinate_mask,
                previous_msa=previous_single,
                previous_pair=previous_pair,
                previous_state=previous_state,
                fixed_structure_mask=input.motif_mask,
                cyclic_mask=input.cyclic_mask,
            )
        geometry_logits = denoiser_output.geometry_logits
        return RfDiffusionOutput(
            single=denoiser_output.single,
            pair=denoiser_output.pair,
            backbone_coordinates=denoiser_output.backbone_coordinates,
            state=denoiser_output.state,
            torsion_angles=denoiser_output.torsion_angles,
            sequence_logits=denoiser_output.sequence_logits,
            plddt_fraction=denoiser_output.plddt_fraction,
            distance_logits=geometry_logits.distance_logits.movedim(1, -1),
            omega_logits=geometry_logits.omega_logits.movedim(1, -1),
            theta_logits=geometry_logits.theta_logits.movedim(1, -1),
            phi_logits=geometry_logits.phi_logits.movedim(1, -1),
            plddt_logits=denoiser_output.plddt_logits.movedim(1, -1),
            resolved_log_odds=denoiser_output.resolved_log_odds,
            backbone_trajectory=denoiser_output.backbone_trajectory,
            torsion_trajectory=denoiser_output.torsion_trajectory,
            batch_size=[],
        )

    @torch.inference_mode()
    def sample(
        self,
        input: RfDiffusionInput,
        *,
        num_sampling_steps: int | None = None,
        final_step: int = 1,
        partial_steps: int | None = None,
        noise_scale_ca: float = 1.0,
        final_noise_scale_ca: float | None = None,
        ca_noise_schedule: Literal["constant", "linear"] = "constant",
        noise_scale_frame: float = 1.0,
        final_noise_scale_frame: float | None = None,
        frame_noise_schedule: Literal["constant", "linear"] = "constant",
        align_motif: bool = True,
        self_conditioning: bool = True,
        symmetric_self_conditioning: bool = True,
        return_trajectory: bool = False,
        symmetry_recenter: bool = True,
        symmetry_radius_angstrom: float = 10.0,
        guidance_scale: float = 10.0,
        guidance_decay: str = "constant",
        generator: torch.Generator | None = None,
    ) -> RfDiffusionSamplingOutput:
        r"""
        Sample one raw RFdiffusion backbone on the processed model axes.

        ``self_conditioning`` feeds the preceding predicted-clean backbone into
        the next denoising step. ``symmetric_self_conditioning`` first projects
        that backbone through the declared point group.

        Args:
            input: Single-item processed candidate input (`B=1`).
            num_sampling_steps: Number of reverse-diffusion steps. ``None`` uses the model configuration.
            final_step: Timestep sampling stops at.
            partial_steps: Number of partial-diffusion steps when diffusing an existing structure.
            noise_scale_ca: Translation-noise scale.
            final_noise_scale_ca: Translation-noise scale at the final step under ``ca_noise_schedule``.
            ca_noise_schedule: Schedule interpolating between initial and final translation-noise scales.
            noise_scale_frame: Rotation-noise scale.
            final_noise_scale_frame: Rotation-noise scale at the final step under ``frame_noise_schedule``.
            frame_noise_schedule: Schedule interpolating between initial and final rotation-noise scales.
            align_motif: Whether each step aligns the predicted structure onto the fixed motif.
            self_conditioning: Whether the preceding predicted-clean backbone conditions the next step.
            symmetric_self_conditioning: Whether self-conditioning first projects through the point group.
            return_trajectory: Whether to retain per-step trajectory coordinates and pLDDT fractions.
            symmetry_recenter: Whether symmetric copies are recentered each step.
            symmetry_radius_angstrom: Radial offset applied to recentered symmetric copies.
            guidance_scale: Scale applied to guidance-potential gradients.
            guidance_decay: Decay schedule of ``guidance_scale`` across reverse timesteps.
            generator: Optional PyTorch random generator controlling reverse sampling.

        Returns:
            An [`RfDiffusionSamplingOutput`][] containing sampled atom14 coordinates, pLDDT fractions, and
                an optional reverse trajectory.

        Raises:
            ModelCapacityError: ``model_capacity`` if ``input`` has batch size other than 1.
        """
        input = _normalize_rfdiffusion_input(input, dtype=self.denoiser.msa_embeddings.input_projection.weight.dtype)
        if input.residue_type_features.shape[0] != 1:
            fail("model_capacity", RequestRef("input", f"batch of {input.residue_type_features.shape[0]}"))
        sampler = RfDiffusionSampler(
            self.config,
            denoiser=self.denoiser,
            all_atom_reconstruction=self.all_atom_reconstruction,
            igso3_schedule=self._igso3_schedule(),
            final_step=final_step,
            partial_steps=partial_steps,
            noise_scale_ca=noise_scale_ca,
            final_noise_scale_ca=final_noise_scale_ca,
            ca_noise_schedule=ca_noise_schedule,
            noise_scale_frame=noise_scale_frame,
            final_noise_scale_frame=final_noise_scale_frame,
            frame_noise_schedule=frame_noise_schedule,
            align_motif=align_motif,
            self_conditioning=self_conditioning,
            symmetric_self_conditioning=symmetric_self_conditioning,
            symmetry_recenter=symmetry_recenter,
            symmetry_radius_angstrom=symmetry_radius_angstrom,
            guidance_scale=guidance_scale,
            guidance_decay=guidance_decay,
            backend=self.backend,
        )
        with skip_model_validation():
            return sampler.sample(
                input,
                num_sampling_steps=num_sampling_steps,
                return_trajectory=return_trajectory,
                generator=generator,
            )

    def _igso3_schedule(self) -> dict[str, np.ndarray] | None:
        r"""Return the converted IGSO(3) lookup table when present."""
        if bool(self.igso3_schedule_present):
            schedule: dict[str, np.ndarray] = {}
            for name, _ in _IGSO3_FIELDS:
                buffer = getattr(self, f"igso3_{name}").detach().cpu()
                schedule[name] = buffer.to(dtype=torch.promote_types(buffer.dtype, torch.float32)).numpy()
            return schedule
        return None

    def _features(
        self,
        input: RfDiffusionInput,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Build the exact MSA/template feature channels."""
        residue_type_features = input.residue_type_features
        latent_msa = torch.cat(
            (
                residue_type_features[:, None],
                residue_type_features[:, None],
                torch.zeros_like(residue_type_features[:, None, :, :4]),
            ),
            dim=-1,
        )
        latent_msa[:, :, 0, 2 * len(TOKENS) + 2] = 1
        latent_msa[:, :, -1, 2 * len(TOKENS) + 3] = 1
        full_msa = torch.cat(
            (residue_type_features[:, None], torch.zeros_like(residue_type_features[:, None, :, :3])), dim=-1
        )
        full_msa[:, :, 0, len(TOKENS) + 1] = 1
        full_msa[:, :, -1, len(TOKENS) + 2] = 1

        masked = residue_type_features[..., _MASK_CLASS] > 0.5
        visible_residue_type_features = residue_type_features.clone()
        visible_residue_type_features[..., _MASK_CLASS] = 0
        visible_residue_type_features[..., _UNKNOWN_CLASS] = visible_residue_type_features[
            ..., _UNKNOWN_CLASS
        ].masked_fill(masked, 1)
        template_single_features = visible_residue_type_features[:, None]
        time = 1 - input.timestep.to(residue_type_features.dtype) / float(self.num_timesteps)
        time = (
            time[:, None]
            .expand_as(input.motif_mask)
            .masked_fill(
                input.motif_mask,
                1,
            )
        )
        template_single_features = torch.cat((template_single_features, time[:, None, :, None]), dim=-1)
        extra_template_features = self.template_single_feature_size - len(TOKENS)
        if extra_template_features >= 3:
            template_single_features = torch.cat(
                (
                    template_single_features,
                    torch.zeros_like(time[:, None, :, None]),
                    input.hotspot_mask[:, None, :, None].to(residue_type_features.dtype),
                ),
                dim=-1,
            )
        if extra_template_features == 7:
            template_single_features = torch.cat((template_single_features, input.secondary_structure[:, None]), dim=-1)

        coordinate_mask = input.noisy_coordinate_mask.clone()
        if self.sidechain_input:
            coordinate_mask[:, :, 3:] &= ~masked[:, :, None]
        else:
            coordinate_mask[:, :, 3:] &= input.motif_mask[:, :, None]
        coordinates = input.noisy_coordinates.masked_fill(~coordinate_mask[..., None], float("nan"))
        template_coordinates = torch.cat(
            (
                coordinates[:, None],
                torch.full_like(coordinates[:, None, :, :1, :].expand(-1, -1, -1, 13, -1), float("nan")),
            ),
            dim=3,
        )
        template_coordinate_mask = F.pad(coordinate_mask[:, None], (0, 13), value=False)
        template_pair_features = _template_pair_features(
            template_coordinates, coordinate_mask=template_coordinate_mask, backend=self.backend
        )
        chain_index = input.chain_index
        template_torsion_features = _template_torsion_features(
            template_coordinates,
            _atom14_residue_rows(template_single_features[..., : len(TOKENS)].argmax(dim=-1).squeeze(1)),
            F.pad(coordinate_mask[:, None], (0, 13), value=False),
            input.residue_index,
            chain_index,
            backend=self.backend,
        )
        if self.structure_self_conditioning:
            template_pair_features.zero_()
            template_coordinates = torch.zeros_like(template_coordinates)
            template_coordinate_mask = torch.zeros_like(template_coordinate_mask)
        if self.template_pair_feature_size == 47:
            template_pair_features = torch.cat((template_pair_features, input.block_adjacency[:, None]), dim=-1)
        return (
            latent_msa,
            full_msa,
            template_single_features,
            template_pair_features,
            template_coordinates,
            template_torsion_features,
            template_coordinate_mask,
        )


class RfDiffusionDenoiser(nn.Module):
    r"""RoseTTAFold trunk driving one RFdiffusion denoising step."""

    def __init__(
        self,
        num_extra_blocks: int,
        num_main_blocks: int,
        num_refinement_blocks: int,
        msa_size: int,
        full_msa_size: int,
        pair_size: int,
        template_size: int,
        num_msa_attention_heads: int,
        num_pair_attention_heads: int,
        num_template_attention_heads: int,
        hidden_size: int,
        template_hidden_size: int,
        dropout: float,
        template_single_feature_size: int,
        template_pair_feature_size: int,
        freeze_track_motif: bool,
        trunk_se3: RfDiffusionSe3Config,
        refinement_se3: RfDiffusionSe3Config,
        *,
        pairwise_geometry: RfDiffusionPairwiseGeometryConfig | None = None,
    ) -> None:
        super().__init__()
        state_size = refinement_se3.output_scalar_size

        self.freeze_track_motif = freeze_track_motif
        self.msa_embeddings = RfDiffusionMsaEmbeddings(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
            dropout=dropout,
        )
        self.extra_msa_embeddings = RfDiffusionExtraMsaEmbeddings(
            msa_size=full_msa_size,
            input_feature_size=len(TOKENS) + 3,
            dropout=dropout,
        )
        self.recycling_embeddings = RfDiffusionRecyclingEmbeddings(
            msa_size=msa_size,
            pair_size=pair_size,
            state_size=state_size,
        )
        self.template_embedder = RfDiffusionTemplateEmbedder(
            pair_size=pair_size,
            template_size=template_size,
            state_size=state_size,
            num_attention_heads=num_template_attention_heads,
            hidden_size=template_hidden_size,
            dropout=0.25,
            template_single_feature_size=template_single_feature_size,
            template_pair_feature_size=template_pair_feature_size,
        )
        self.trunk = RfDiffusionTrunk(
            num_extra_blocks=num_extra_blocks,
            num_main_blocks=num_main_blocks,
            num_refinement_blocks=num_refinement_blocks,
            msa_size=msa_size,
            full_msa_size=full_msa_size,
            pair_size=pair_size,
            hidden_size=hidden_size,
            num_msa_attention_heads=num_msa_attention_heads,
            num_pair_attention_heads=num_pair_attention_heads,
            trunk_se3=trunk_se3,
            refinement_se3=refinement_se3,
            dropout=dropout,
        )
        self.pairwise_geometry_head = RfDiffusionPairwiseGeometryHead(pair_size, config=pairwise_geometry)
        self.masked_token_head = RfDiffusionMaskedTokenHead(msa_size)
        self.predicted_lddt_head = RfDiffusionPredictedLddtHead(state_size)
        self.experimentally_resolved_head = RfDiffusionExperimentallyResolvedHead(msa_size, state_size)

    def forward(
        self,
        latent_msa: Tensor,
        full_msa: Tensor,
        residue_type_features: Tensor,
        coordinates: Tensor,
        residue_index: Tensor,
        template_single_features: Tensor | None = None,
        template_pair_features: Tensor | None = None,
        template_coordinates: Tensor | None = None,
        template_torsion_features: Tensor | None = None,
        previous_msa: Tensor | None = None,
        previous_pair: Tensor | None = None,
        previous_state: Tensor | None = None,
        fixed_structure_mask: Tensor | None = None,
        cyclic_mask: Tensor | None = None,
        coordinate_mask: Tensor | None = None,
        template_coordinate_mask: Tensor | None = None,
    ) -> _RfDiffusionDenoiserOutput:
        if any(
            value is None
            for value in (
                template_single_features,
                template_pair_features,
                template_coordinates,
                template_torsion_features,
            )
        ):
            fail("value_invalid", RequestRef("template_features", "None"))
        if coordinate_mask is None:
            coordinate_mask = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        dtype = self.msa_embeddings.input_projection.weight.dtype
        coordinates = project_model_coordinates(
            coordinates, coordinate_mask, dtype=dtype, feature="RFdiffusion denoiser coordinates"
        )
        latent_msa = project_model_features(
            latent_msa, torch.ones_like(latent_msa, dtype=torch.bool), dtype=dtype, feature="RFdiffusion latent MSA"
        )
        full_msa = project_model_features(
            full_msa, torch.ones_like(full_msa, dtype=torch.bool), dtype=dtype, feature="RFdiffusion full MSA"
        )
        residue_type_features = project_model_features(
            residue_type_features,
            torch.ones_like(residue_type_features, dtype=torch.bool),
            dtype=dtype,
            feature="RFdiffusion residue features",
        )
        complete_backbone = coordinate_mask[..., :3].all()
        if torch.compiler.is_compiling():
            torch._assert_async(complete_backbone, "RFdiffusion denoiser requires a complete noisy backbone")
        elif not bool(complete_backbone):
            fail("value_invalid", RequestRef("coordinate_mask", "incomplete N/CA/C"))
        batch_size, _, num_residues = latent_msa.shape[:3]
        latent_msa, pair, state = self.msa_embeddings(
            latent_msa,
            residue_type_features,
            residue_index,
            cyclic_mask,
        )
        full_msa = self.extra_msa_embeddings(full_msa, residue_type_features)

        if previous_msa is None:
            previous_msa = torch.zeros_like(latent_msa[:, 0])
            previous_pair = torch.zeros_like(pair)
            previous_state = torch.zeros_like(state)
        msa_recycle, pair_recycle, state_recycle = self.recycling_embeddings(
            previous_msa,
            cast(Tensor, previous_pair),
            coordinates,
            cast(Tensor, previous_state),
        )
        latent_msa[:, 0] = latent_msa[:, 0] + msa_recycle.reshape(batch_size, num_residues, -1)
        pair = pair + pair_recycle
        state = state + state_recycle

        # Time features are injected by the sampler's preprocess(); no timestep_embedder here.
        pair, state = self.template_embedder(
            template_single_features,
            template_pair_features,
            template_torsion_features,
            template_coordinates,
            pair,
            state,
            coordinate_mask=template_coordinate_mask,
        )
        if fixed_structure_mask is None:
            fixed_structure_mask = torch.zeros(
                (batch_size, num_residues),
                dtype=torch.bool,
                device=latent_msa.device,
            )
        elif fixed_structure_mask.ndim == 1:
            fixed_structure_mask = fixed_structure_mask.unsqueeze(0).expand(batch_size, -1)
        frozen_mask = fixed_structure_mask if self.freeze_track_motif else torch.zeros_like(fixed_structure_mask)
        trunk_output = self.trunk(
            residue_type_features,
            latent_msa,
            full_msa,
            pair,
            coordinates[:, :, :3],
            state,
            residue_index,
            fixed_structure_mask=frozen_mask,
            cyclic_mask=cyclic_mask,
        )

        local = coordinates[:, :, :3] - coordinates[:, :, 1].unsqueeze(-2)
        backbone_trajectory = torch.einsum(
            "sblij,blaj->sblai",
            trunk_output.rotation_trajectory,
            local,
        )
        backbone_trajectory = backbone_trajectory + trunk_output.translation_trajectory.unsqueeze(-2)
        final_coordinates = backbone_trajectory[-1]

        geometry_logits = self.pairwise_geometry_head(trunk_output.pair)
        sequence_logits = self.masked_token_head(trunk_output.msa)
        plddt_logits = self.predicted_lddt_head(trunk_output.state)
        resolved_log_odds = self.experimentally_resolved_head(
            trunk_output.msa[:, 0],
            trunk_output.state,
        )
        return _RfDiffusionDenoiserOutput(
            single=trunk_output.msa[:, 0],
            pair=trunk_output.pair,
            backbone_coordinates=final_coordinates,
            state=trunk_output.state,
            torsion_angles=trunk_output.torsion_trajectory[-1],
            sequence_logits=sequence_logits.permute(0, 2, 1),
            plddt_fraction=_plddt_expectation(plddt_logits),
            geometry_logits=geometry_logits,
            plddt_logits=plddt_logits,
            resolved_log_odds=resolved_log_odds,
            backbone_trajectory=backbone_trajectory,
            torsion_trajectory=trunk_output.torsion_trajectory,
        )


class RfDiffusionMsaEmbeddings(nn.Module):
    r"""Embed the latent MSA, pair, and node-state representations from residue-type features."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        state_size: int = 32,
        input_feature_size: int = 2 * len(TOKENS) + 4,
        min_position: int = -32,
        max_position: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_feature_size, msa_size)
        self.query_embedding = nn.Embedding(len(TOKENS), msa_size)
        self.dropout = nn.Dropout(dropout)
        self.left_pair_embedding = nn.Embedding(len(TOKENS), pair_size)
        self.right_pair_embedding = nn.Embedding(len(TOKENS), pair_size)
        self.relative_position_embedding = RfDiffusionRelativePositionEmbedding(
            pair_size, min_position=min_position, max_position=max_position, dropout=dropout
        )
        self.state_embedding = nn.Embedding(len(TOKENS), state_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.input_projection)
        _initialize_lecun_normal(self.query_embedding)
        _initialize_lecun_normal(self.left_pair_embedding)
        _initialize_lecun_normal(self.right_pair_embedding)
        _initialize_lecun_normal(self.state_embedding)
        _zero_bias(self.input_projection)

    def forward(
        self,
        msa: torch.Tensor,
        residue_type_features: torch.Tensor,
        residue_index: torch.Tensor,
        cyclize: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        msa_depth = msa.shape[1]
        msa = self.input_projection(msa)
        query = _one_hot_lookup(residue_type_features, self.query_embedding).unsqueeze(1)
        msa = self.dropout(msa + query.expand(-1, msa_depth, -1, -1))

        left = _one_hot_lookup(residue_type_features, self.left_pair_embedding).unsqueeze(1)
        right = _one_hot_lookup(residue_type_features, self.right_pair_embedding).unsqueeze(2)
        pair = self.relative_position_embedding(left + right, residue_index, cyclize)

        state = self.dropout(_one_hot_lookup(residue_type_features, self.state_embedding))
        return msa, pair, state


class RfDiffusionExtraMsaEmbeddings(nn.Module):
    r"""Embed the extra (full) MSA stack from its raw features."""

    def __init__(
        self,
        msa_size: int = 256,
        input_feature_size: int = len(TOKENS) + 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_feature_size, msa_size)
        self.query_embedding = nn.Embedding(len(TOKENS), msa_size)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.input_projection)
        _zero_bias(self.input_projection)

    def forward(self, msa: torch.Tensor, residue_type_features: torch.Tensor) -> torch.Tensor:
        msa_depth = msa.shape[1]
        msa = self.input_projection(msa)
        query = _one_hot_lookup(residue_type_features, self.query_embedding).unsqueeze(1)
        return self.dropout(msa + query.expand(-1, msa_depth, -1, -1))


class RfDiffusionTemplateEmbedder(nn.Module):
    r"""Fold template features into the pair and node-state representations."""

    def __init__(
        self,
        template_single_feature_size: int,
        template_pair_feature_size: int,
        torsion_size: int = 30,
        pair_size: int = 128,
        state_size: int = 32,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        hidden_size: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.pair_projection = nn.Linear(template_single_feature_size * 2 + template_pair_feature_size, template_size)
        self.template_pair_stack = RfDiffusionTemplatePairStack(
            num_blocks=num_blocks,
            template_size=template_size,
            num_attention_heads=num_attention_heads,
            hidden_size=hidden_size,
            dropout=dropout,
        )
        self.template_pair_norm = LayerNorm(template_size)
        self.single_feed_forward = FeedForward(
            template_single_feature_size + torsion_size,
            template_size,
            template_size,
            activation="relu",
        )
        self.state_attention = MultiheadAttention(
            MultiheadAttentionProjection(
                hidden_size=state_size,
                num_attention_heads=num_attention_heads,
                head_size=hidden_size,
                query_size=state_size,
                key_size=template_size,
                value_size=template_size,
                query_bias=False,
                output_bias=True,
            )
        )
        self.pair_attention = MultiheadAttention(
            MultiheadAttentionProjection(
                hidden_size=pair_size,
                num_attention_heads=num_attention_heads,
                head_size=hidden_size,
                query_size=pair_size,
                key_size=template_size,
                value_size=template_size,
                query_bias=False,
                output_bias=True,
            )
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.pair_projection)
        _zero_bias(self.pair_projection)
        nn.init.kaiming_normal_(self.single_feed_forward.input_projection.weight, nonlinearity="relu")
        _zero_bias(self.single_feed_forward.input_projection)
        _initialize_lecun_normal(self.single_feed_forward.output_projection)
        _zero_bias(self.single_feed_forward.output_projection)
        for attention in (self.state_attention, self.pair_attention):
            projection = attention.projection
            nn.init.xavier_uniform_(projection.query_projection.weight)
            nn.init.xavier_uniform_(projection.key_projection.weight)
            nn.init.xavier_uniform_(projection.value_projection.weight)
            nn.init.zeros_(projection.output_projection.weight)
            nn.init.zeros_(projection.output_projection.bias)

    def forward(
        self,
        template_single_features: torch.Tensor,
        template_pair_features: torch.Tensor,
        template_torsion_features: torch.Tensor,
        template_coordinates: torch.Tensor,
        pair: torch.Tensor,
        state: torch.Tensor,
        *,
        coordinate_mask: Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if coordinate_mask is None:
            coordinate_mask = torch.ones_like(template_coordinates[..., 0], dtype=torch.bool)
        template_coordinates = project_model_coordinates(
            template_coordinates,
            coordinate_mask,
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion embedded template coordinates",
        )
        template_single_features = project_model_features(
            template_single_features,
            torch.ones_like(template_single_features, dtype=torch.bool),
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion template single features",
        )
        template_pair_features = project_model_features(
            template_pair_features,
            torch.ones_like(template_pair_features, dtype=torch.bool),
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion template pair features",
        )
        torsions = template_torsion_features.reshape(*template_torsion_features.shape[:-1], 10, 3)
        torsion_mask = project_model_features(
            torsions[..., 2:],
            torch.ones_like(torsions[..., 2:], dtype=torch.bool),
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion template torsion availability",
        )
        torsion_values = project_model_features(
            torsions[..., :2],
            torsion_mask > 0,
            dtype=self.pair_projection.weight.dtype,
            feature="RFdiffusion template torsion values",
        )
        template_torsion_features = torch.cat((torsion_values, torsion_mask), dim=-1).flatten(-2)
        batch_size, num_templates, num_residues, _ = template_single_features.shape

        left = template_single_features.unsqueeze(3).expand(-1, -1, -1, num_residues, -1)
        right = template_single_features.unsqueeze(2).expand(-1, -1, num_residues, -1, -1)
        template_pair = self.pair_projection(torch.cat((template_pair_features, left, right), dim=-1))

        template_coordinates = template_coordinates.reshape(batch_size * num_templates, num_residues, -1, 3)
        radial_features = _radial_basis(torch.cdist(template_coordinates[:, :, 1], template_coordinates[:, :, 1]))
        calpha_mask = coordinate_mask[..., 1].reshape(batch_size * num_templates, num_residues)
        radial_features = radial_features * (calpha_mask[:, :, None] & calpha_mask[:, None, :])[..., None]
        template_pair = self.template_pair_norm(self.template_pair_stack(template_pair, radial_features))

        template_single = torch.cat((template_single_features, template_torsion_features), dim=-1)
        template_single = self.single_feed_forward(template_single)

        state_query = state.reshape(batch_size * num_residues, 1, -1)
        template_single = template_single.permute(0, 2, 1, 3).reshape(batch_size * num_residues, num_templates, -1)
        state_update = self.state_attention(state_query, template_single, template_single)
        state = state + state_update.reshape(batch_size, num_residues, -1)

        pair_query = pair.reshape(batch_size * num_residues * num_residues, 1, -1)
        template_pair = template_pair.permute(0, 2, 3, 1, 4).reshape(
            batch_size * num_residues * num_residues, num_templates, -1
        )
        pair_update = self.pair_attention(pair_query, template_pair, template_pair)
        pair = pair + pair_update.reshape(batch_size, num_residues, num_residues, -1)
        return pair, state


class RfDiffusionTemplatePairStack(nn.Module):
    r"""Stack of pair-update blocks that refines the template pair representation."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        num_blocks: int = 2,
        template_size: int = 64,
        num_attention_heads: int = 4,
        hidden_size: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            RfDiffusionPairBlock(
                pair_size=template_size,
                num_attention_heads=num_attention_heads,
                hidden_size=hidden_size,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        )

    def forward(self, template_pair: torch.Tensor, radial_features: torch.Tensor) -> torch.Tensor:
        batch_size, num_templates, num_residues = template_pair.shape[:3]
        template_pair = template_pair.reshape(batch_size * num_templates, num_residues, num_residues, -1)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                template_pair = cast(
                    Tensor,
                    self._gradient_checkpointing_func(
                        block.__call__,
                        template_pair,
                        radial_features,
                    ),
                )
            else:
                template_pair = block(template_pair, radial_features)
        return template_pair.reshape(batch_size, num_templates, num_residues, num_residues, -1)


class RfDiffusionRecyclingEmbeddings(nn.Module):
    r"""Fold the previous iteration's MSA, pair, state, and structure back into the trunk inputs."""

    def __init__(self, msa_size: int = 256, pair_size: int = 128, state_size: int = 32) -> None:
        super().__init__()
        self.state_norm = LayerNorm(state_size)
        self.pair_projection = nn.Linear(36 + state_size * 2, pair_size)
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.pair_projection)
        _zero_bias(self.pair_projection)

    def forward(
        self,
        msa: torch.Tensor,
        pair: torch.Tensor,
        coordinates: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, num_residues = pair.shape[:2]
        state = self.state_norm(state)
        left_state = state.unsqueeze(2).expand(-1, -1, num_residues, -1)
        right_state = state.unsqueeze(1).expand(-1, num_residues, -1, -1)

        cbeta = virtual_beta_carbon(coordinates[:, :, 0], coordinates[:, :, 1], coordinates[:, :, 2])
        dist = _radial_basis(torch.cdist(cbeta, cbeta))
        dist = self.pair_projection(torch.cat((dist, left_state, right_state), dim=-1))

        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair) + dist
        return msa, pair, state


class RfDiffusionTrunk(nn.Module):
    r"""The RoseTTAFold track: stacked iteration blocks plus a top-k structure refiner."""

    _gradient_checkpointing_func: Callable[..., object]

    def __init__(
        self,
        num_extra_blocks: int = 4,
        num_main_blocks: int = 12,
        num_refinement_blocks: int = 4,
        msa_size: int = 256,
        full_msa_size: int = 64,
        pair_size: int = 128,
        hidden_size: int = 32,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        dropout: float = 0.15,
        *,
        trunk_se3: RfDiffusionSe3Config,
        refinement_se3: RfDiffusionSe3Config,
    ) -> None:
        super().__init__()

        self.num_refinement_blocks = num_refinement_blocks
        self.gradient_checkpointing = False
        self.state_input_projection = nn.Linear(refinement_se3.output_scalar_size, trunk_se3.output_scalar_size)

        self.extra_blocks = nn.ModuleList(
            [
                RfDiffusionTrunkBlock(
                    msa_block=partial(
                        RfDiffusionMsaBlock,
                        column_attention=MsaColumnGlobalAttention,
                        column_projection=attrgetter("attention"),
                    ),
                    msa_size=full_msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    msa_attention_head_size=8,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    se3_config=trunk_se3,
                )
                for _ in range(num_extra_blocks)
            ]
        )

        self.main_blocks = nn.ModuleList(
            [
                RfDiffusionTrunkBlock(
                    msa_size=msa_size,
                    pair_size=pair_size,
                    num_msa_attention_heads=num_msa_attention_heads,
                    num_pair_attention_heads=num_pair_attention_heads,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    se3_config=trunk_se3,
                )
                for _ in range(num_main_blocks)
            ]
        )

        self.state_output_projection = nn.Linear(trunk_se3.output_scalar_size, refinement_se3.output_scalar_size)
        if num_refinement_blocks > 0:
            self.refinement_update = RfDiffusionStructureUpdate(
                msa_size=msa_size,
                pair_size=pair_size,
                se3_config=refinement_se3,
            )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.state_input_projection)
        nn.init.zeros_(self.state_input_projection.bias)
        _initialize_lecun_normal(self.state_output_projection)
        nn.init.zeros_(self.state_output_projection.bias)

    def forward(
        self,
        residue_type_features: Tensor,
        msa: Tensor,
        full_msa: Tensor,
        pair: Tensor,
        initial_coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        cyclic_mask: Tensor | None = None,
        fixed_structure_mask: Tensor | None = None,
    ) -> RfDiffusionTrunkOutput:
        fixed_structure_mask = (
            torch.zeros_like(residue_index, dtype=torch.bool) if fixed_structure_mask is None else fixed_structure_mask
        )
        if fixed_structure_mask.ndim == 1:
            fixed_structure_mask = fixed_structure_mask.unsqueeze(0).expand(residue_index.shape[0], -1)
        rotations, translations, local_coordinates = _initial_frames(initial_coordinates)
        state = self.state_input_projection(state)

        rotation_steps: list[Tensor] = []
        translation_steps: list[Tensor] = []
        torsion_steps: list[Tensor] = []

        for block in self.extra_blocks:
            rotations = rotations.detach()
            translations = translations.detach()
            coordinates = apply_rigid_transform(local_coordinates, rotations, translations)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                block_output = cast(
                    _RfDiffusionTrunkBlockOutput,
                    self._gradient_checkpointing_func(
                        block.__call__,
                        full_msa,
                        pair,
                        rotations,
                        translations,
                        coordinates,
                        state,
                        residue_index,
                        fixed_structure_mask=fixed_structure_mask,
                        cyclic_mask=cyclic_mask,
                    ),
                )
            else:
                block_output = block(
                    full_msa,
                    pair,
                    rotations,
                    translations,
                    coordinates,
                    state,
                    residue_index,
                    fixed_structure_mask=fixed_structure_mask,
                    cyclic_mask=cyclic_mask,
                )
            full_msa = block_output.msa
            pair = block_output.pair
            rotations = block_output.rotations
            translations = block_output.translations
            state = block_output.state
            rotation_steps.append(rotations)
            translation_steps.append(translations)
            torsion_steps.append(block_output.torsion_angles)

        for block in self.main_blocks:
            rotations = rotations.detach()
            translations = translations.detach()
            coordinates = apply_rigid_transform(local_coordinates, rotations, translations)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                block_output = cast(
                    _RfDiffusionTrunkBlockOutput,
                    self._gradient_checkpointing_func(
                        block.__call__,
                        msa,
                        pair,
                        rotations,
                        translations,
                        coordinates,
                        state,
                        residue_index,
                        fixed_structure_mask=fixed_structure_mask,
                        cyclic_mask=cyclic_mask,
                    ),
                )
            else:
                block_output = block(
                    msa,
                    pair,
                    rotations,
                    translations,
                    coordinates,
                    state,
                    residue_index,
                    fixed_structure_mask=fixed_structure_mask,
                    cyclic_mask=cyclic_mask,
                )
            msa = block_output.msa
            pair = block_output.pair
            rotations = block_output.rotations
            translations = block_output.translations
            state = block_output.state
            rotation_steps.append(rotations)
            translation_steps.append(translations)
            torsion_steps.append(block_output.torsion_angles)

        state = self.state_output_projection(state)
        for _ in range(self.num_refinement_blocks):
            rotations = rotations.detach()
            translations = translations.detach()
            coordinates = apply_rigid_transform(local_coordinates, rotations, translations)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                structure_output = cast(
                    _RfDiffusionStructureUpdateOutput,
                    self._gradient_checkpointing_func(
                        self.refinement_update.__call__,
                        msa,
                        pair,
                        rotations,
                        translations,
                        coordinates,
                        state,
                        residue_index,
                        num_neighbors=64,
                        fixed_structure_mask=fixed_structure_mask,
                        cyclic_mask=cyclic_mask,
                    ),
                )
            else:
                structure_output = self.refinement_update(
                    msa,
                    pair,
                    rotations,
                    translations,
                    coordinates,
                    state,
                    residue_index,
                    num_neighbors=64,
                    fixed_structure_mask=fixed_structure_mask,
                    cyclic_mask=cyclic_mask,
                )
            rotations = structure_output.rotations
            translations = structure_output.translations
            state = structure_output.state
            rotation_steps.append(rotations)
            translation_steps.append(translations)
            torsion_steps.append(structure_output.torsion_angles)
        return RfDiffusionTrunkOutput(
            msa=msa,
            pair=pair,
            rotation_trajectory=torch.stack(rotation_steps, dim=0),
            translation_trajectory=torch.stack(translation_steps, dim=0),
            torsion_trajectory=torch.stack(torsion_steps, dim=0),
            state=state,
        )


class RfDiffusionMsaBlock(nn.Module):
    r"""Update the MSA representation from the pair, structure, and node-state signals."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        num_attention_heads: int = 8,
        state_size: int = 16,
        head_size: int = 32,
        dropout: float = 0.15,
        *,
        column_attention: Callable[..., nn.Module] = MsaColumnAttention,
        column_projection: Callable[[nn.Module], GatedMultiheadAttentionProjection] = attrgetter(
            "attention.projection"
        ),
    ) -> None:
        super().__init__()
        self.pair_norm = LayerNorm(pair_size)
        self.pair_projection = nn.Linear(pair_size + 36, pair_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, msa_size)
        self.row_attention = RfDiffusionMsaRowAttentionWithPairBias(
            msa_size=msa_size, pair_size=pair_size, num_attention_heads=num_attention_heads, head_size=head_size
        )
        self.row_dropout = StructuredDropout(dropout, broadcast_dims=1)
        self.column_attention = column_attention(
            msa_size=msa_size, num_attention_heads=num_attention_heads, head_size=head_size
        )
        self._column_projection = column_projection
        self.transition = FeedForwardTransition(msa_size, expansion=4, dropout=dropout)
        _initialize_relu_transition(self.transition)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.pair_projection)
        _initialize_lecun_normal(self.state_projection)
        nn.init.zeros_(self.pair_projection.bias)
        nn.init.zeros_(self.state_projection.bias)
        projection = self._column_projection(self.column_attention)
        nn.init.xavier_uniform_(projection.query_projection.weight)
        nn.init.xavier_uniform_(projection.key_projection.weight)
        nn.init.xavier_uniform_(projection.value_projection.weight)
        nn.init.zeros_(projection.gate_projection.weight)
        nn.init.ones_(projection.gate_projection.bias)
        nn.init.zeros_(projection.output_projection.weight)
        nn.init.zeros_(projection.output_projection.bias)

    def forward(self, msa: Tensor, pair: Tensor, radial_features: Tensor, state: Tensor) -> Tensor:
        batch_size, _, num_residues = msa.shape[:3]
        pair_bias = torch.cat((self.pair_norm(pair), radial_features), dim=-1)
        pair_bias = self.pair_projection(pair_bias)

        query_update = self.state_projection(self.state_norm(state)).reshape(batch_size, 1, num_residues, -1)
        msa = _query_state_update(msa, query_update)

        msa = msa + self.row_dropout(self.row_attention(msa, pair_bias))
        msa = msa + self.column_attention(msa)
        return msa + self.transition(msa)


class RfDiffusionTrunkBlock(nn.Module):
    r"""One RoseTTAFold iteration block over the MSA, pair, and structure representations."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        num_msa_attention_heads: int = 8,
        num_pair_attention_heads: int = 4,
        hidden_size: int = 32,
        msa_attention_head_size: int | None = None,
        dropout: float = 0.15,
        *,
        se3_config: RfDiffusionSe3Config,
        msa_block: Callable[..., nn.Module] = RfDiffusionMsaBlock,
    ) -> None:
        super().__init__()
        msa_attention_head_size = hidden_size if msa_attention_head_size is None else msa_attention_head_size
        state_size = se3_config.output_scalar_size

        self.msa_block = msa_block(
            msa_size=msa_size,
            pair_size=pair_size,
            num_attention_heads=num_msa_attention_heads,
            state_size=state_size,
            head_size=msa_attention_head_size,
            dropout=dropout,
        )
        self.outer_product_mean = RfDiffusionOuterProductMean(
            msa_size=msa_size, hidden_size=hidden_size // 2, pair_size=pair_size
        )
        self.pair_block = RfDiffusionPairBlock(
            pair_size=pair_size, num_attention_heads=num_pair_attention_heads, hidden_size=hidden_size, dropout=dropout
        )
        self.structure_update = RfDiffusionStructureUpdate(
            msa_size=msa_size,
            pair_size=pair_size,
            se3_config=se3_config,
        )

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        input_rotations: Tensor,
        input_translations: Tensor,
        coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        fixed_structure_mask: Tensor,
        cyclic_mask: Tensor | None = None,
    ) -> _RfDiffusionTrunkBlockOutput:
        radial_features = _backbone_ca_radial_features(coordinates)
        msa = self.msa_block(msa, pair, radial_features, state)
        pair = pair + self.outer_product_mean(msa)
        pair = self.pair_block(pair, radial_features)
        structure_output = self.structure_update(
            msa,
            pair,
            input_rotations,
            input_translations,
            coordinates,
            state,
            residue_index,
            fixed_structure_mask=fixed_structure_mask,
            cyclic_mask=cyclic_mask,
            num_neighbors=0,
        )
        return _RfDiffusionTrunkBlockOutput(
            msa=msa,
            pair=pair,
            rotations=structure_output.rotations,
            translations=structure_output.translations,
            state=structure_output.state,
            torsion_angles=structure_output.torsion_angles,
        )


class RfDiffusionRelativePositionEmbedding(nn.Module):
    r"""Relative-position embedding added to the pair representation."""

    def __init__(self, hidden_size: int, min_position: int = -32, max_position: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.min_position = min_position
        self.max_position = max_position
        self.num_bins = abs(min_position) + max_position + 1
        self.embedding = nn.Embedding(self.num_bins, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, pair: torch.Tensor, residue_index: torch.Tensor, cyclize: torch.Tensor | None = None
    ) -> torch.Tensor:
        boundaries = torch.arange(self.min_position, self.max_position, device=pair.device)
        seqsep = residue_index[:, None, :] - residue_index[:, :, None]
        cyclic_residues = _cyclic_mask(cyclize, residue_index)

        if cyclic_residues is not None:
            chain_indices = _chain_indices(residue_index)
            same_chain = chain_indices[:, :, None] == chain_indices[:, None, :]
            same_cycle = same_chain & cyclic_residues[:, :, None] & cyclic_residues[:, None, :]
            cycle_length = (same_chain & cyclic_residues[:, None, :]).sum(dim=-1)[:, :, None]
            half = cycle_length // 2
            seqsep = torch.where(same_cycle & (seqsep > half), seqsep - cycle_length, seqsep)
            seqsep = torch.where(same_cycle & (seqsep < -half), seqsep + cycle_length, seqsep)

        relpos = torch.bucketize(seqsep, boundaries).long()
        return self.dropout(pair + self.embedding(relpos))


class RfDiffusionPairBlock(nn.Module):
    r"""Update the pair representation with structure-biased axial attention."""

    def __init__(
        self,
        pair_size: int = 128,
        num_attention_heads: int = 4,
        hidden_size: int = 32,
        rbf_size: int = 36,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.radial_feed_forward = FeedForward(rbf_size, hidden_size, pair_size, activation="relu")
        self.row_attention = RfDiffusionPairAxialAttention(
            pair_size, pair_size, num_attention_heads, hidden_size, is_row=True
        )
        self.row_dropout = StructuredDropout(dropout, broadcast_dims=1)
        self.column_attention = RfDiffusionPairAxialAttention(
            pair_size, pair_size, num_attention_heads, hidden_size, is_row=False
        )
        self.column_dropout = StructuredDropout(dropout, broadcast_dims=2)
        self.transition = FeedForwardTransition(pair_size, expansion=2, dropout=0.1)
        _initialize_relu_transition(self.transition)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.radial_feed_forward.input_projection.weight, nonlinearity="relu")
        nn.init.zeros_(self.radial_feed_forward.input_projection.bias)
        _initialize_lecun_normal(self.radial_feed_forward.output_projection)
        nn.init.zeros_(self.radial_feed_forward.output_projection.bias)

    def forward(self, pair: Tensor, radial_features: Tensor) -> Tensor:
        structure_bias = self.radial_feed_forward(radial_features)
        pair = pair + self.row_dropout(self.row_attention(pair, structure_bias))
        pair = pair + self.column_dropout(self.column_attention(pair, structure_bias))
        return pair + self.transition(pair)


class RfDiffusionOuterProductMean(OuterProductMean):
    r"""Compute the MSA outer-product update for the pair representation."""

    def __init__(
        self,
        msa_size: int = 256,
        hidden_size: int = 32,
        pair_size: int = 128,
    ) -> None:
        super().__init__(
            msa_size=msa_size,
            hidden_size=hidden_size,
            pair_size=pair_size,
        )
        self.left_projection = nn.Linear(msa_size, hidden_size)
        self.right_projection = nn.Linear(msa_size, hidden_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.left_projection)
        _initialize_lecun_normal(self.right_projection)
        nn.init.zeros_(self.left_projection.bias)
        nn.init.zeros_(self.right_projection.bias)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)


class RfDiffusionStructureUpdate(nn.Module):
    r"""Structure-update module: refine backbone frames with an SE(3)-equivariant transformer."""

    def __init__(
        self,
        msa_size: int = 256,
        pair_size: int = 128,
        *,
        se3_config: RfDiffusionSe3Config,
    ) -> None:
        super().__init__()
        input_scalar_size = se3_config.input_scalar_size
        state_size = se3_config.output_scalar_size
        edge_size = se3_config.edge_size

        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)
        self.node_projection = nn.Linear(msa_size + state_size, input_scalar_size)
        self.node_norm = LayerNorm(input_scalar_size)
        self.pair_norm = LayerNorm(pair_size)
        self.pair_projection = nn.Linear(pair_size, edge_size)
        self.pair_edge_norm = LayerNorm(edge_size)
        self.geometry_projection = nn.Linear(edge_size + 36 + 1, edge_size)
        self.geometry_norm = LayerNorm(edge_size)
        self.structure_module = RfDiffusionSe3StructureModule(se3_config)
        self.torsion_head = RfDiffusionTorsionHead(msa_size=msa_size, state_size=state_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.node_projection)
        _initialize_lecun_normal(self.pair_projection)
        _initialize_lecun_normal(self.geometry_projection)
        nn.init.zeros_(self.node_projection.bias)
        nn.init.zeros_(self.pair_projection.bias)
        nn.init.zeros_(self.geometry_projection.bias)

    def forward(
        self,
        msa: Tensor,
        pair: Tensor,
        input_rotations: Tensor,
        input_translations: Tensor,
        coordinates: Tensor,
        state: Tensor,
        residue_index: Tensor,
        fixed_structure_mask: Tensor | None,
        cyclic_mask: Tensor | None = None,
        num_neighbors: int = 64,
    ) -> _RfDiffusionStructureUpdateOutput:
        # SE(3)/frame geometry must run in fp32; disable autocast device-generically. A "cuda"-hardcoded
        # guard is a no-op on CPU/MPS/XPU, where an ambient autocast would silently downcast this math.
        with torch.autocast(device_type=msa.device.type, enabled=False):
            struct_dtype = self.node_projection.weight.dtype
            msa = msa.to(dtype=struct_dtype)
            pair = pair.to(dtype=struct_dtype)
            input_rotations = input_rotations.to(dtype=struct_dtype)
            input_translations = input_translations.to(dtype=struct_dtype)
            coordinates = coordinates.to(dtype=struct_dtype)
            state = state.to(dtype=struct_dtype)
            batch_size, _, num_residues = msa.shape[:3]
            fixed_structure_mask = (
                torch.zeros_like(residue_index, dtype=torch.bool)
                if fixed_structure_mask is None
                else fixed_structure_mask
            )
            if fixed_structure_mask.ndim == 1:
                fixed_structure_mask = fixed_structure_mask.unsqueeze(0).expand(batch_size, -1)

            node = torch.cat((self.msa_norm(msa[:, 0]), self.state_norm(state)), dim=-1)
            node = self.node_norm(self.node_projection(node))
            pair = self.pair_edge_norm(self.pair_projection(self.pair_norm(pair)))

            neighbor = _sequence_separation(residue_index, cyclic_mask)
            pair = torch.cat((pair, _backbone_ca_radial_features(coordinates), neighbor), dim=-1)
            pair = self.geometry_norm(self.geometry_projection(pair))

            ca_coordinates = coordinates[:, :, 1, :]
            graph, edge_features = (
                _top_k_graph(ca_coordinates, pair, residue_index, num_neighbors=num_neighbors)
                if num_neighbors != 0
                else _fullgraph(ca_coordinates, pair, residue_index)
            )
            vector_features = (coordinates - ca_coordinates.unsqueeze(2)).reshape(batch_size * num_residues, -1, 3)
            shift = self.structure_module(
                graph,
                node.reshape(batch_size * num_residues, -1, 1),
                vector_features,
                edge_features,
            )

            state = shift["0"].reshape(batch_size, num_residues, -1)
            offset = shift["1"].reshape(batch_size, num_residues, 2, 3)
            offset = offset.masked_fill(fixed_structure_mask[:, :, None, None], 0)

            translations = offset[:, :, 0, :] / 10.0
            rotation_vector = offset[:, :, 1, :] / 100.0
            quaternion = torch.cat((torch.ones_like(rotation_vector[..., :1]), rotation_vector), dim=-1)
            delta_rotations = quaternion_to_rotation(quaternion).to(device=coordinates.device)
            rotations = einsum("bnij,bnjk->bnik", delta_rotations, input_rotations)
            translations = translations + input_translations
            torsion_angles = self.torsion_head(msa[:, 0], state)
            return _RfDiffusionStructureUpdateOutput(
                rotations=rotations,
                translations=translations,
                state=state,
                torsion_angles=torsion_angles,
            )


class RfDiffusionMsaSequenceWeighting(nn.Module):
    r"""Per-head softmax weights over MSA rows relative to the query row."""

    def __init__(self, msa_size: int, num_attention_heads: int, head_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.scale = 1.0 / math.sqrt(self.head_size)
        self.query_projection = nn.Linear(msa_size, num_attention_heads * head_size)
        self.key_projection = nn.Linear(msa_size, num_attention_heads * head_size)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.xavier_uniform_(self.key_projection.weight)

    def forward(self, msa: torch.Tensor) -> torch.Tensor:
        batch_size, msa_depth, num_residues = msa.shape[:3]
        query = self.query_projection(msa[:, 0]).view(
            batch_size, 1, num_residues, self.num_attention_heads, self.head_size
        )
        key = self.key_projection(msa).view(
            batch_size, msa_depth, num_residues, self.num_attention_heads, self.head_size
        )
        attn = einsum("bqihd,bkihd->bkihq", query * self.scale, key)
        return self.dropout(F.softmax(attn, dim=1))


class RfDiffusionMsaRowAttentionWithPairBias(nn.Module):
    r"""Row (per-column) MSA attention biased by the pair representation and gated."""

    def __init__(
        self, msa_size: int = 256, pair_size: int = 128, num_attention_heads: int = 8, head_size: int = 32
    ) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.pair_norm = LayerNorm(pair_size)
        self.sequence_weighting = RfDiffusionMsaSequenceWeighting(msa_size, num_attention_heads, head_size, dropout=0.1)
        self.query_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.key_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.value_projection = nn.Linear(msa_size, num_attention_heads * head_size, bias=False)
        self.bias_projection = nn.Linear(pair_size, num_attention_heads, bias=False)
        self.gate_projection = nn.Linear(msa_size, num_attention_heads * head_size)
        self.attention = ProjectedAttention()
        self.output_projection = nn.Linear(num_attention_heads * head_size, msa_size)
        self.scale = 1 / math.sqrt(head_size)
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.reset_parameters()

    def reset_parameters(self) -> None:
        initialize_rfdiffusion_attention_projections(
            self.query_projection,
            self.key_projection,
            self.value_projection,
            self.bias_projection,
            self.gate_projection,
            self.output_projection,
        )

    def forward(self, msa: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
        batch_size, msa_depth, num_residues = msa.shape[:3]
        msa = self.msa_norm(msa)
        pair = self.pair_norm(pair)
        seq_weight = self.sequence_weighting(msa)
        query = self.query_projection(msa).reshape(
            batch_size, msa_depth, num_residues, self.num_attention_heads, self.head_size
        )
        key = self.key_projection(msa).reshape(
            batch_size, msa_depth, num_residues, self.num_attention_heads, self.head_size
        )
        value = self.value_projection(msa).reshape(
            batch_size, msa_depth, num_residues, self.num_attention_heads, self.head_size
        )
        bias = self.bias_projection(pair)
        gate = torch.sigmoid(self.gate_projection(msa))
        query = query * seq_weight.expand(-1, -1, -1, -1, self.head_size)
        query = query.permute(0, 3, 2, 1, 4).reshape(
            batch_size,
            self.num_attention_heads,
            num_residues,
            msa_depth * self.head_size,
        )
        key = key.permute(0, 3, 2, 1, 4).reshape(
            batch_size,
            self.num_attention_heads,
            num_residues,
            msa_depth * self.head_size,
        )
        value = value.permute(0, 3, 2, 1, 4).reshape(
            batch_size,
            self.num_attention_heads,
            num_residues,
            msa_depth * self.head_size,
        )
        out = self.attention(
            query,
            key,
            value,
            biases=(bias.permute(0, 3, 1, 2),),
            scale=self.scale,
        )
        out = (
            out.reshape(
                batch_size,
                self.num_attention_heads,
                num_residues,
                msa_depth,
                self.head_size,
            )
            .permute(0, 3, 2, 1, 4)
            .reshape(batch_size, msa_depth, num_residues, -1)
        )
        return self.output_projection(gate * out)


class RfDiffusionPairAxialAttention(nn.Module):
    r"""Axial (row or column) attention over the pair representation with an additive bias, gated."""

    def __init__(
        self,
        pair_size: int,
        bias_size: int,
        num_attention_heads: int,
        head_size: int,
        is_row: bool = True,
    ) -> None:
        super().__init__()
        self.is_row = is_row
        self.pair_norm = LayerNorm(pair_size)
        self.bias_norm = LayerNorm(bias_size)
        self.query_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.key_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.value_projection = nn.Linear(pair_size, num_attention_heads * head_size, bias=False)
        self.bias_projection = nn.Linear(bias_size, num_attention_heads, bias=False)
        self.gate_projection = nn.Linear(pair_size, num_attention_heads * head_size)
        self.attention = ProjectedAttention()
        self.output_projection = nn.Linear(num_attention_heads * head_size, pair_size)
        self.scale = 1 / math.sqrt(head_size)
        self.num_attention_heads = num_attention_heads
        self.head_size = head_size
        self.reset_parameters()

    def reset_parameters(self) -> None:
        initialize_rfdiffusion_attention_projections(
            self.query_projection,
            self.key_projection,
            self.value_projection,
            self.bias_projection,
            self.gate_projection,
            self.output_projection,
        )

    def forward(self, pair: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        batch_size, num_residues = pair.shape[:2]
        if self.is_row:
            pair = pair.permute(0, 2, 1, 3)
            bias = bias.permute(0, 2, 1, 3)
        pair = self.pair_norm(pair)
        bias = self.bias_norm(bias)
        query = self.query_projection(pair).reshape(
            batch_size, num_residues, num_residues, self.num_attention_heads, self.head_size
        )
        key = self.key_projection(pair).reshape(
            batch_size, num_residues, num_residues, self.num_attention_heads, self.head_size
        )
        value = self.value_projection(pair).reshape(
            batch_size, num_residues, num_residues, self.num_attention_heads, self.head_size
        )
        bias = self.bias_projection(bias)
        gate = torch.sigmoid(self.gate_projection(pair))
        query = query.permute(0, 3, 2, 1, 4).reshape(
            batch_size,
            self.num_attention_heads,
            num_residues,
            num_residues * self.head_size,
        )
        key = key.permute(0, 3, 2, 1, 4).reshape(
            batch_size,
            self.num_attention_heads,
            num_residues,
            num_residues * self.head_size,
        )
        value = value.permute(0, 3, 2, 1, 4).reshape(
            batch_size,
            self.num_attention_heads,
            num_residues,
            num_residues * self.head_size,
        )
        out = self.attention(
            query,
            key,
            value,
            biases=(bias.permute(0, 3, 1, 2),),
            scale=self.scale / math.sqrt(num_residues),
        )
        out = (
            out.reshape(
                batch_size,
                self.num_attention_heads,
                num_residues,
                num_residues,
                self.head_size,
            )
            .permute(0, 2, 3, 1, 4)
            .reshape(batch_size, num_residues, num_residues, -1)
        )
        out = self.output_projection(gate * out)
        if self.is_row:
            out = out.permute(0, 2, 1, 3)
        return out


class RfDiffusionGraph:
    r"""Sparse residue graph consumed by the SE(3) transformer."""

    def __init__(
        self,
        coordinates: torch.Tensor,
        pair: torch.Tensor,
        batch: torch.Tensor,
        source_residue_index: torch.Tensor,
        destination_residue_index: torch.Tensor,
        edge_mask: torch.Tensor,
        *,
        batch_size: int,
        num_residues: int,
    ) -> None:
        source = batch * num_residues + source_residue_index
        destination = batch * num_residues + destination_residue_index
        order = torch.argsort(destination * (batch_size * num_residues) + source, stable=True)
        source, destination = source[order], destination[order]
        batch = batch[order]
        source_residue_index = source_residue_index[order]
        destination_residue_index = destination_residue_index[order]
        self.edge_mask = edge_mask[order]
        self.source = source
        self.destination = destination
        self.relative_positions = (
            coordinates[batch, destination_residue_index, :] - coordinates[batch, source_residue_index, :]
        ).detach()
        self.relative_positions = self.relative_positions.masked_fill(~self.edge_mask[:, None], 0)
        self.relative_positions[:, 0] = self.relative_positions[:, 0].masked_fill(~self.edge_mask, 1)
        self.edge_features = pair[batch, source_residue_index, destination_residue_index][..., None]
        self.edge_features = self.edge_features.masked_fill(~self.edge_mask[:, None, None], 0)
        self.num_nodes = batch_size * num_residues
        counts = torch.zeros(self.num_nodes, dtype=torch.long, device=coordinates.device)
        counts.scatter_add_(0, destination, torch.ones_like(destination))
        self.row_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))

    def edges(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.source, self.destination


class RfDiffusionSe3Fiber(dict[int, int]):
    r"""Degree-to-channel structure of an SE(3)-equivariant feature space."""

    def __init__(self, structure: Mapping[int, int] | Iterable[tuple[int, int]]) -> None:
        super().__init__(sorted(dict(structure).items()))

    def __missing__(self, degree: int) -> int:
        return 0

    @property
    def degrees(self) -> list[int]:
        return sorted(self)

    @property
    def channel_sizes(self) -> list[int]:
        return [self[degree] for degree in self.degrees]

    @property
    def feature_size(self) -> int:
        return sum(channel_size * _degree_to_representation_size(degree) for degree, channel_size in self.items())

    @staticmethod
    def create(num_degrees: int, hidden_size: int) -> RfDiffusionSe3Fiber:
        return RfDiffusionSe3Fiber((degree, hidden_size) for degree in range(num_degrees))

    def __add__(self, other):
        if isinstance(other, RfDiffusionSe3Fiber):
            return RfDiffusionSe3Fiber({degree: channel_size + other[degree] for degree, channel_size in self.items()})
        if isinstance(other, int):
            return RfDiffusionSe3Fiber({degree: channel_size + other for degree, channel_size in self.items()})
        return NotImplemented


class RfDiffusionSe3TensorProductConvolution(nn.Module):
    r"""A single degree-in to degree-out SE(3) convolution parameterized by a radial profile."""

    def __init__(
        self,
        num_basis_components: int,
        input_channel_size: int,
        output_channel_size: int,
        edge_size: int,
        use_layer_norm: bool,
    ) -> None:
        super().__init__()
        self.num_basis_components = num_basis_components
        self.output_channel_size = output_channel_size
        self.input_channel_size = input_channel_size
        self.radial_profile = FeedForward(
            input_size=edge_size,
            hidden_size=32,
            output_size=num_basis_components * input_channel_size * output_channel_size,
            num_hidden_layers=2,
            norm=LayerNorm if use_layer_norm else nn.Identity,
            output_bias=False,
            activation="relu",
        )
        self.tensor_product = WeightedTensorProduct()

    def forward(self, features: Tensor, invariant_edge_features: Tensor, basis: Tensor | None) -> Tensor:
        radial_weights = self.radial_profile(invariant_edge_features).view(
            -1, self.output_channel_size, self.input_channel_size * self.num_basis_components
        )
        if basis is None:
            return radial_weights @ features
        return self.tensor_product(features, basis, radial_weights)


class RfDiffusionSe3Linear(nn.Module):
    r"""Degree-wise equivariant linear layer: an independent channel mix per representation degree."""

    def __init__(self, fiber_in: RfDiffusionSe3Fiber, fiber_out: RfDiffusionSe3Fiber) -> None:
        super().__init__()
        self.weights = nn.ParameterDict(
            {
                str(degree_out): nn.Parameter(
                    torch.randn(output_channel_size, fiber_in[degree_out]) / math.sqrt(fiber_in[degree_out])
                )
                for degree_out, output_channel_size in fiber_out.items()
            }
        )

    def forward(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            degree: torch.einsum("oc,ncd->nod", weight, features[degree]) for degree, weight in self.weights.items()
        }


class RfDiffusionSe3Norm(nn.Module):
    r"""Equivariant norm-nonlinearity: rescale each degree's feature by a learned function of its norm."""

    NORM_CLAMP = 2**-24

    def __init__(self, fiber: RfDiffusionSe3Fiber, nonlinearity: nn.Module | None = None) -> None:
        super().__init__()
        self.fiber = fiber
        self.group_norm = nn.GroupNorm(num_groups=len(fiber.degrees), num_channels=sum(fiber.channel_sizes))
        self.nonlinearity = nn.ReLU() if nonlinearity is None else nonlinearity

    def forward(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        output: dict[str, Tensor] = {}
        norms = [
            features[str(degree)].norm(dim=-1, keepdim=True).clamp(min=self.NORM_CLAMP) for degree in self.fiber.degrees
        ]
        fused_norms = torch.cat(norms, dim=-2)
        new_norms = self.nonlinearity(self.group_norm(fused_norms.squeeze(-1))).unsqueeze(-1)
        new_norms = torch.chunk(new_norms, chunks=len(self.fiber.degrees), dim=-2)
        for norm, new_norm, degree in zip(norms, new_norms, self.fiber.degrees):
            output[str(degree)] = features[str(degree)] / norm * new_norm
        return output


class RfDiffusionSe3Convolution(nn.Module):
    r"""SE(3)-equivariant graph convolution (message passing) between two fibers."""

    def __init__(
        self,
        fiber_in: RfDiffusionSe3Fiber,
        fiber_out: RfDiffusionSe3Fiber,
        fiber_edge: RfDiffusionSe3Fiber,
        pool: bool = True,
        use_layer_norm: bool = False,
        self_interaction: bool = False,
        max_degree: int = 1,
    ) -> None:
        super().__init__()
        self.pool = pool
        self.fiber_in = fiber_in
        self.fiber_out = fiber_out
        self.self_interaction = self_interaction
        self.max_degree = max_degree
        input_channel_sizes = {
            channel_size + fiber_edge[degree] * (degree > 0) for degree, channel_size in self.fiber_in.items()
        }
        output_channel_sizes = set(self.fiber_out.values())
        unique_input_channel_size = len(input_channel_sizes) == 1
        degrees_up_to_max = list(range(max_degree + 1))
        edge_size = fiber_edge[0] + 1
        self.combine_input_degrees = unique_input_channel_size and fiber_in.degrees == degrees_up_to_max
        self.output_convolutions = nn.ModuleDict()
        self.input_convolutions = nn.ModuleDict()

        if self.combine_input_degrees:
            for degree_out, output_channel_size in fiber_out.items():
                num_basis_components = sum(
                    _degree_to_representation_size(min(degree_out, degree)) for degree in fiber_in.degrees
                )
                self.output_convolutions[str(degree_out)] = RfDiffusionSe3TensorProductConvolution(
                    num_basis_components,
                    list(input_channel_sizes)[0],
                    output_channel_size,
                    edge_size=edge_size,
                    use_layer_norm=use_layer_norm,
                )
        else:
            for degree_in, input_channel_size in fiber_in.items():
                num_basis_components = sum(
                    _degree_to_representation_size(min(degree_in, degree)) for degree in fiber_out.degrees
                )
                self.input_convolutions[str(degree_in)] = RfDiffusionSe3TensorProductConvolution(
                    num_basis_components,
                    input_channel_size,
                    list(output_channel_sizes)[0],
                    edge_size=edge_size,
                    use_layer_norm=use_layer_norm,
                )

        if self_interaction:
            self.self_interaction_weights = nn.ParameterDict()
            for degree_out, output_channel_size in fiber_out.items():
                if fiber_in[degree_out]:
                    self.self_interaction_weights[str(degree_out)] = nn.Parameter(
                        torch.randn(output_channel_size, fiber_in[degree_out]) / math.sqrt(fiber_in[degree_out])
                    )
        self.segment_sum = SegmentSumCsr()

    def forward(
        self,
        node_features: dict[str, Tensor],
        edge_features: dict[str, Tensor],
        graph,
        basis: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        invariant_edge_features = edge_features["0"].squeeze(-1)
        source, destination = graph.edges()
        in_features = []
        for degree_in in self.fiber_in.degrees:
            source_node_features = node_features[str(degree_in)][source]
            if degree_in > 0 and str(degree_in) in edge_features:
                source_node_features = torch.cat([source_node_features, edge_features[str(degree_in)]], dim=1)
            in_features.append(source_node_features)

        out: dict[str, Tensor]
        if self.combine_input_degrees:
            in_features_fused = torch.cat(in_features, dim=-1)
            out = {
                str(degree_out): self.output_convolutions[str(degree_out)](
                    in_features_fused, invariant_edge_features, basis[f"out{degree_out}_fused"]
                )
                for degree_out in self.fiber_out.degrees
            }
        else:
            out_tensor = torch.zeros((), dtype=in_features[0].dtype, device=in_features[0].device)
            for degree_in, feature in zip(self.fiber_in.degrees, in_features):
                out_tensor = out_tensor + self.input_convolutions[str(degree_in)](
                    feature, invariant_edge_features, basis[f"in{degree_in}_fused"]
                )
            out = _unfuse_features(out_tensor, self.fiber_out.degrees)

        for degree_out in self.fiber_out.degrees:
            if self.self_interaction and str(degree_out) in self.self_interaction_weights:
                destination_features = node_features[str(degree_out)][destination]
                out[str(degree_out)] = out[str(degree_out)] + torch.einsum(
                    "oc,ecd->eod", self.self_interaction_weights[str(degree_out)], destination_features
                )
            out[str(degree_out)] = out[str(degree_out)].masked_fill(
                ~graph.edge_mask[:, None, None],
                0,
            )
            if self.pool:
                out[str(degree_out)] = self.segment_sum(
                    out[str(degree_out)],
                    graph.row_offsets,
                    num_segments=graph.num_nodes,
                )
        return out


class RfDiffusionSe3KeyValueProjection(nn.Module):
    r"""
    Project node features to the fused key and value representations used by SE(3) attention.

    The wrapped convolution retains its fixed degree-keyed output contract. Packing
    degrees for multi-head attention is owned here by the mathematical key/value
    projection rather than exposed as an alternate convolution return type.
    """

    def __init__(
        self,
        fiber_in: RfDiffusionSe3Fiber,
        key_fiber: RfDiffusionSe3Fiber,
        value_fiber: RfDiffusionSe3Fiber,
        fiber_edge: RfDiffusionSe3Fiber,
        *,
        use_layer_norm: bool,
        max_degree: int,
    ) -> None:
        super().__init__()
        self.key_fiber = key_fiber
        self.value_fiber = value_fiber
        self.convolution = RfDiffusionSe3Convolution(
            fiber_in,
            value_fiber + key_fiber,
            pool=False,
            fiber_edge=fiber_edge,
            use_layer_norm=use_layer_norm,
            max_degree=max_degree,
        )

    def forward(
        self,
        node_features: dict[str, Tensor],
        edge_features: dict[str, Tensor],
        graph: RfDiffusionGraph,
        basis: dict[str, Tensor],
    ) -> tuple[Tensor, Tensor]:
        projected = self.convolution(node_features, edge_features, graph, basis)
        values = {str(degree): projected[str(degree)][:, : self.value_fiber[degree]] for degree in self.value_fiber}
        keys = {str(degree): projected[str(degree)][:, self.value_fiber[degree] :] for degree in self.key_fiber}
        return _fuse_features(keys, self.key_fiber.degrees), _fuse_features(values, self.value_fiber.degrees)


class RfDiffusionSe3Attention(nn.Module):
    r"""Multi-head SE(3)-equivariant attention over graph edges."""

    def __init__(
        self, num_attention_heads: int, key_fiber: RfDiffusionSe3Fiber, value_fiber: RfDiffusionSe3Fiber
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.key_fiber = key_fiber
        self.value_fiber = value_fiber
        self.segment_softmax = SegmentSoftmaxCsr()
        self.segment_sum = SegmentSumCsr()

    def forward(
        self,
        value: Tensor,
        key: Tensor,
        query: dict[str, Tensor],
        graph,
    ) -> dict[str, Tensor]:
        key_heads = key.reshape(key.shape[0], self.num_attention_heads, -1)
        query_tensor = torch.cat([query[str(degree)] for degree in self.key_fiber.degrees], dim=-1)
        query_heads = query_tensor.reshape(query_tensor.shape[0], self.num_attention_heads, -1)

        edge_weights = (key_heads * query_heads[graph.destination]).sum(dim=-1) / math.sqrt(self.key_fiber.feature_size)
        edge_weights = edge_weights.masked_fill(
            ~graph.edge_mask[:, None],
            torch.finfo(edge_weights.dtype).min,
        )
        edge_weights = self.segment_softmax(edge_weights, graph.row_offsets)
        edge_weights = edge_weights.masked_fill(~graph.edge_mask[:, None], 0)[..., None, None]

        value_heads = value.view(value.shape[0], self.num_attention_heads, -1, value.shape[-1])
        feat_out = self.segment_sum(
            edge_weights * value_heads,
            graph.row_offsets,
            num_segments=graph.num_nodes,
        )
        feat_out = feat_out.view(feat_out.shape[0], -1, feat_out.shape[-1])
        return _unfuse_features(feat_out, self.value_fiber.degrees)


class RfDiffusionSe3AttentionBlock(nn.Module):
    r"""One SE(3)-equivariant attention block: key/value convolution, query linear, attention, and projection."""

    def __init__(
        self,
        fiber_in: RfDiffusionSe3Fiber,
        fiber_out: RfDiffusionSe3Fiber,
        fiber_edge: RfDiffusionSe3Fiber,
        num_attention_heads: int = 4,
        channel_reduction_factor: int = 2,
        use_layer_norm: bool = False,
        max_degree: int = 1,
    ) -> None:
        super().__init__()
        value_fiber = RfDiffusionSe3Fiber(
            (degree, channel_size // channel_reduction_factor) for degree, channel_size in fiber_out.items()
        )
        key_query_fiber = RfDiffusionSe3Fiber(
            (degree, channel_size) for degree, channel_size in value_fiber.items() if degree in fiber_in.degrees
        )
        self.key_value_projection = RfDiffusionSe3KeyValueProjection(
            fiber_in,
            key_query_fiber,
            value_fiber,
            fiber_edge,
            use_layer_norm=use_layer_norm,
            max_degree=max_degree,
        )
        self.query_projection = RfDiffusionSe3Linear(fiber_in, key_query_fiber)
        self.attention = RfDiffusionSe3Attention(num_attention_heads, key_query_fiber, value_fiber)
        self.output_projection = RfDiffusionSe3Linear(value_fiber + fiber_in, fiber_out)
        self.output_norm = RfDiffusionSe3Norm(fiber_out)

    def forward(
        self,
        node_features: dict[str, Tensor],
        edge_features: dict[str, Tensor],
        graph: RfDiffusionGraph,
        basis: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        key, value = self.key_value_projection(node_features, edge_features, graph, basis)
        query = self.query_projection(node_features)
        z = self.attention(value, key, query, graph)
        z_concat = {
            degree: torch.cat([value, node_features[degree]], dim=1) if degree in node_features else value
            for degree, value in z.items()
        }
        return self.output_norm(self.output_projection(z_concat))


class RfDiffusionSe3Transformer(nn.Module):
    r"""Stack of equivariant attention blocks plus a final convolution over a residue graph."""

    def __init__(
        self,
        num_blocks: int,
        fiber_in: RfDiffusionSe3Fiber,
        fiber_hidden: RfDiffusionSe3Fiber,
        fiber_out: RfDiffusionSe3Fiber,
        num_attention_heads: int,
        channel_reduction_factor: int,
        fiber_edge: RfDiffusionSe3Fiber | None = None,
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        fiber_edge = RfDiffusionSe3Fiber({}) if fiber_edge is None else fiber_edge
        self.max_degree = max(*fiber_in.degrees, *fiber_hidden.degrees, *fiber_out.degrees)
        self.basis = Se3Basis(self.max_degree)
        blocks = []
        for _ in range(num_blocks):
            blocks.append(
                RfDiffusionSe3AttentionBlock(
                    fiber_in=fiber_in,
                    fiber_out=fiber_hidden,
                    fiber_edge=fiber_edge,
                    num_attention_heads=num_attention_heads,
                    channel_reduction_factor=channel_reduction_factor,
                    use_layer_norm=use_layer_norm,
                    max_degree=self.max_degree,
                )
            )
            fiber_in = fiber_hidden
        self.blocks = nn.ModuleList(blocks)
        self.output_projection = RfDiffusionSe3Convolution(
            fiber_in=fiber_in,
            fiber_out=fiber_out,
            fiber_edge=fiber_edge,
            self_interaction=True,
            use_layer_norm=use_layer_norm,
            max_degree=self.max_degree,
        )

    def forward(
        self,
        graph,
        node_features: dict[str, Tensor],
        edge_features: dict[str, Tensor] | None = None,
        basis: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        basis = basis or self.basis(graph.relative_positions)
        edge_features = _populated_edge_features(graph.relative_positions, edge_features)
        for block in self.blocks:
            node_features = block(node_features, edge_features, graph, basis)
        return self.output_projection(node_features, edge_features, graph, basis)


class RfDiffusionSe3StructureModule(nn.Module):
    r"""Adapt the SE(3) transformer to RFdiffusion structure features."""

    def __init__(self, config: RfDiffusionSe3Config) -> None:
        super().__init__()
        self.input_vector_size = config.input_vector_size
        fiber_edge = RfDiffusionSe3Fiber({0: config.edge_size})
        fiber_in = RfDiffusionSe3Fiber({0: config.input_scalar_size, 1: config.input_vector_size})
        fiber_hidden = RfDiffusionSe3Fiber.create(config.num_degrees, config.hidden_size)
        fiber_out = RfDiffusionSe3Fiber({0: config.output_scalar_size, 1: config.output_vector_size})
        self.transformer = RfDiffusionSe3Transformer(
            num_blocks=config.num_blocks,
            fiber_in=fiber_in,
            fiber_hidden=fiber_hidden,
            fiber_out=fiber_out,
            num_attention_heads=config.num_attention_heads,
            channel_reduction_factor=config.channel_reduction_factor,
            fiber_edge=fiber_edge,
            use_layer_norm=True,
        )

    def forward(
        self,
        graph,
        type_0_features: Tensor,
        type_1_features: Tensor | None = None,
        edge_features: Tensor | None = None,
    ) -> dict[str, Tensor]:
        node_features = {"0": type_0_features}
        if self.input_vector_size > 0:
            if type_1_features is None:
                fail("value_invalid", RequestRef("type_1_features", "None"))
            node_features["1"] = type_1_features
        return self.transformer(graph, node_features, {"0": edge_features})


class RfDiffusionAllAtomReconstruction(nn.Module):
    r"""
    Reconstruct RFdiffusion atom14 coordinates from backbone frames and raw predicted ``(cos, sin)`` torsion pairs.

    Nonzero pairs and chemistry axes normalize exactly; zero pairs and absent
    axes contribute identity rotations. Backbone frame vectors are nondegenerate.
    """

    base_frame_transforms: Tensor
    base_frame_coordinates: Tensor
    frame_indices: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.backend = "auto"
        frame_indices, base_frame_transforms, base_frame_coordinates = _RF_ATOM14_KINEMATICS
        self.register_buffer("base_frame_transforms", base_frame_transforms, persistent=False)
        self.register_buffer("base_frame_coordinates", base_frame_coordinates, persistent=False)
        self.register_buffer("frame_indices", frame_indices, persistent=False)

    def forward(
        self,
        sequence: torch.Tensor,
        coordinates: torch.Tensor,
        alphas: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = sequence.long()
        batch_size, num_residues = coordinates.shape[:2]
        if alphas is None:
            alphas = torch.zeros((batch_size, num_residues, 10, 2), dtype=coordinates.dtype, device=coordinates.device)
            alphas[..., 0] = 1.0
        alphas = alphas.to(device=coordinates.device, dtype=coordinates.dtype)

        translations = coordinates[..., 1, :]
        rotations = rotation_from_two_vectors(
            coordinates[..., 2, :] - translations,
            coordinates[..., 0, :] - translations,
            eps=0,
            backend=self.backend,
        )
        rtf0 = torch.eye(4, dtype=coordinates.dtype, device=coordinates.device).repeat(batch_size, num_residues, 1, 1)
        rtf0[:, :, :3, :3] = rotations
        rtf0[:, :, :3, 3] = translations

        x_axis = coordinates.new_tensor((1.0, 0.0, 0.0))
        z_axis = coordinates.new_tensor((0.0, 0.0, 1.0))
        rts = self.base_frame_transforms.to(device=coordinates.device, dtype=coordinates.dtype)[sequence]
        rtf1 = torch.einsum("blij,bljk,blkm->blim", rtf0, rts[:, :, 0], _rotation_about_axis(alphas[:, :, 0], x_axis))
        rtf2 = torch.einsum("blij,bljk,blkm->blim", rtf0, rts[:, :, 1], _rotation_about_axis(alphas[:, :, 1], x_axis))
        rtf3 = torch.einsum("blij,bljk,blkm->blim", rtf0, rts[:, :, 2], _rotation_about_axis(alphas[:, :, 2], x_axis))

        base_coordinates = self.base_frame_coordinates.to(device=coordinates.device, dtype=coordinates.dtype)[sequence]
        nc_midpoint = 0.5 * (base_coordinates[:, :, 2, :3] + base_coordinates[:, :, 0, :3])
        ca_ref = base_coordinates[:, :, 1, :3]
        cb_ref = torch.where(
            (sequence != RFDIFFUSION_RESIDUE_TYPE_INDEX["GLY"])[..., None], base_coordinates[:, :, 4, :3], ca_ref
        )
        cb_axis_1 = torch.cross(cb_ref - ca_ref, nc_midpoint - ca_ref, dim=-1)

        nc_projection = base_coordinates[:, :, 2, :3] - base_coordinates[:, :, 0, :3]
        nc_projection = nc_projection - (
            torch.sum(nc_projection * nc_midpoint, dim=-1, keepdim=True)
            / torch.sum(nc_midpoint * nc_midpoint, dim=-1, keepdim=True)
            * nc_midpoint
        )
        cb_axis_2 = torch.cross(cb_ref - ca_ref, nc_projection, dim=-1)
        cb_rot_1 = _rotation_about_axis(alphas[:, :, 7], cb_axis_1)
        cb_rot_2 = _rotation_about_axis(alphas[:, :, 8], cb_axis_2)
        rtf8 = torch.einsum("blij,bljk,blkm->blim", rtf0, cb_rot_1, cb_rot_2)

        rtf4 = torch.einsum(
            "blij,bljk,blkm,blmn->blin",
            rtf8,
            rts[:, :, 3],
            _rotation_about_axis(alphas[:, :, 3], x_axis),
            _rotation_about_axis(alphas[:, :, 9], z_axis),
        )
        rtf5 = torch.einsum("blij,bljk,blkm->blim", rtf4, rts[:, :, 4], _rotation_about_axis(alphas[:, :, 4], x_axis))
        rtf6 = torch.einsum("blij,bljk,blkm->blim", rtf5, rts[:, :, 5], _rotation_about_axis(alphas[:, :, 5], x_axis))
        rtf7 = torch.einsum("blij,bljk,blkm->blim", rtf6, rts[:, :, 6], _rotation_about_axis(alphas[:, :, 6], x_axis))
        frames = torch.stack((rtf0, rtf1, rtf2, rtf3, rtf4, rtf5, rtf6, rtf7, rtf8), dim=2)

        gather_index = self.frame_indices.to(device=coordinates.device)[sequence][..., None, None].repeat(1, 1, 1, 4, 4)
        atom_frames = frames.gather(2, gather_index)
        output_coordinates = torch.einsum("bltij,bltj->blti", atom_frames, base_coordinates)
        return frames, output_coordinates[..., :14, :3]


class RfDiffusionTorsionBlock(nn.Module):
    r"""One residual ReLU feed-forward unit in the torsion head."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.feed_forward = FeedForward(hidden_size, hidden_size, activation="relu")
        nn.init.kaiming_normal_(self.feed_forward.input_projection.weight, nonlinearity="relu")
        nn.init.zeros_(self.feed_forward.input_projection.bias)
        nn.init.zeros_(self.feed_forward.output_projection.weight)
        nn.init.zeros_(self.feed_forward.output_projection.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = F.relu(hidden)
        return hidden + self.feed_forward(hidden)


class RfDiffusionTorsionHead(nn.Module):
    r"""
    Predict ten raw ``(cos, sin)`` torsion pairs from the MSA row and node state.

    All-atom reconstruction owns pair normalization and the zero-pair identity convention.
    """

    def __init__(
        self,
        msa_size: int = 256,
        state_size: int = 32,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.msa_projection = nn.Linear(msa_size, hidden_size)
        self.state_norm = LayerNorm(state_size)
        self.state_projection = nn.Linear(state_size, hidden_size)
        self.blocks = nn.ModuleList(RfDiffusionTorsionBlock(hidden_size) for _ in range(2))
        self.output_projection = nn.Linear(hidden_size, 20)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _initialize_lecun_normal(self.msa_projection)
        _initialize_lecun_normal(self.state_projection)
        _initialize_lecun_normal(self.output_projection)
        nn.init.zeros_(self.msa_projection.bias)
        nn.init.zeros_(self.state_projection.bias)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, sequence: Tensor, state: Tensor) -> Tensor:
        batch_size, num_residues = sequence.shape[:2]
        hidden = self.msa_projection(self.msa_norm(sequence)) + self.state_projection(self.state_norm(state))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_projection(F.relu_(hidden)).view(batch_size, num_residues, 10, 2)


class RfDiffusionPairwiseGeometryHead(nn.Module):
    r"""Predict the RfDiffusion 6D distance/orientation logits from the pair representation."""

    def __init__(self, input_size: int, *, config: RfDiffusionPairwiseGeometryConfig | None = None) -> None:
        super().__init__()
        config = RfDiffusionPairwiseGeometryConfig() if config is None else config
        self.asymmetric_bins = (config.num_theta_bins, config.num_phi_bins)
        self.symmetric_bins = (config.num_distance_bins, config.num_omega_bins)
        self.asymmetric_projection = nn.Linear(input_size, sum(self.asymmetric_bins))
        self.symmetric_projection = nn.Linear(input_size, sum(self.symmetric_bins))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _zero_init(self.symmetric_projection)
        _zero_init(self.asymmetric_projection)

    def forward(
        self,
        pair: torch.Tensor,
    ) -> _RfDiffusionGeometryLogits:
        theta_logits, phi_logits = self.asymmetric_projection(pair).split(self.asymmetric_bins, dim=-1)

        symmetric_logits = self.symmetric_projection(pair)
        symmetric_logits = symmetric_logits + symmetric_logits.transpose(1, 2)
        distance_logits, omega_logits = symmetric_logits.split(self.symmetric_bins, dim=-1)
        return _RfDiffusionGeometryLogits(
            distance_logits=_channel_first(distance_logits),
            omega_logits=_channel_first(omega_logits),
            theta_logits=_channel_first(theta_logits),
            phi_logits=_channel_first(phi_logits),
        )


class RfDiffusionMaskedTokenHead(nn.Module):
    r"""Predict per-position logits over the canonical classes from the MSA representation."""

    trained_classes: Tensor

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_size, len(TOKENS))
        trained = torch.tensor([token == "X" or token in STANDARD_AMINO_ACID_TOKENS for token in TOKENS], device="cpu")
        self.register_buffer("trained_classes", trained, persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _zero_init(self.projection)

    def forward(self, msa: torch.Tensor) -> torch.Tensor:
        batch_size, msa_depth, num_residues = msa.shape[:3]
        logits = self.projection(msa).masked_fill(~self.trained_classes.to(msa.device), -torch.inf).movedim(-1, 1)
        return logits.reshape(batch_size, len(TOKENS), msa_depth * num_residues)


class RfDiffusionPredictedLddtHead(nn.Module):
    r"""Predict binned per-residue pLDDT logits from the node state."""

    def __init__(self, input_size: int, num_plddt_bins: int = 50) -> None:
        super().__init__()
        self.projection = nn.Linear(input_size, num_plddt_bins)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _zero_init(self.projection)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.projection(state).movedim(-1, 1)


class RfDiffusionExperimentallyResolvedHead(nn.Module):
    r"""Predict the per-residue "experimentally resolved" logit from the MSA row and node state."""

    def __init__(self, msa_size: int, state_size: int) -> None:
        super().__init__()
        self.msa_norm = LayerNorm(msa_size)
        self.state_norm = LayerNorm(state_size)
        self.projection = nn.Linear(msa_size + state_size, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _zero_init(self.projection)

    def forward(self, sequence: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        normalized_sequence = self.msa_norm(sequence)
        normalized_state = self.state_norm(state)
        logits = self.projection(torch.cat((normalized_sequence, normalized_state), dim=-1))
        return logits.squeeze(-1)


class RfDiffusionTranslationDiffuser:
    r"""Discrete Gaussian translation diffuser for backbone CA positions."""

    def __init__(
        self,
        num_timesteps: int,
        beta_initial: float,
        beta_final: float,
    ) -> None:
        self.num_timesteps = integer_index(num_timesteps)
        self.beta_schedule, _, _ = _beta_schedule(
            self.num_timesteps,
            beta_initial,
            beta_final,
        )

    def diffuse_translations(
        self,
        coordinates: Tensor,
        *,
        diffusion_mask: Tensor | None = None,
        variance_scale: float = 1.0,
        num_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        bb_stack: list[Tensor] = []
        delta_stack: list[Tensor] = []
        current = coordinates
        num_steps = self.num_timesteps if num_steps is None else integer_index(num_steps)
        if not 1 <= num_steps <= self.num_timesteps:
            fail("value_invalid", RequestRef("num_steps", str(num_steps)))
        for t in range(1, num_steps + 1):
            current, delta = self.apply_kernel(
                current,
                t,
                diffusion_mask=diffusion_mask,
                variance_scale=variance_scale,
                generator=generator,
            )
            bb_stack.append(current)
            delta_stack.append(delta)
        return torch.stack(bb_stack).transpose(0, 1), torch.stack(delta_stack).transpose(0, 1)

    def apply_kernel(
        self,
        x: Tensor,
        t: int,
        *,
        diffusion_mask: Tensor | None = None,
        variance_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        t_idx = t - 1
        ca_coordinates = x[:, 1]
        beta_t = self.beta_schedule.to(device=x.device, dtype=x.dtype)[t_idx]
        _, delta = ddpm_forward_step(
            ca_coordinates,
            beta_t,
            variance_scale=variance_scale,
            generator=generator,
        )
        if diffusion_mask is not None:
            delta[diffusion_mask.to(device=delta.device).bool()] = 0
        return x + delta[:, None], delta


class RfDiffusionIgso3Diffuser(nn.Module):
    r"""
    Isotropic-Gaussian-on-SO(3) (IGSO3) rotation diffuser and reverse sampler.

    The IGSO(3) lookup table is held in non-persistent buffers. Direct construction
    without a table calculates it once.

    Examples:
        >>> import torch
        >>> from ofoldx.models.rfdiffusion.model import RfDiffusionIgso3Diffuser, calculate_igso3
        >>> raw = calculate_igso3(num_sigma=4, min_sigma=0.02, max_sigma=1.5, num_omega=8, num_terms=8)
        >>> schedule = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in raw.items()}
        >>> diffuser = RfDiffusionIgso3Diffuser(
        ...     num_timesteps=10, min_sigma=0.02, max_sigma=1.5, min_b=1.5, max_b=2.5,
        ...     num_sigma=4, num_omega=8, num_terms=8, schedule="exponential", igso3_schedule=schedule,
        ... )
        >>> with torch.inference_mode():
        ...     frame = torch.eye(3).unsqueeze(0)
        ...     diffuser.reverse_sample_vectorized(frame, frame, 5, 0.0).shape
        torch.Size([1, 3, 3])
    """

    # The score-norm table buffer avoids the ``score_norm`` method name; every other
    # ``calculate_igso3`` key registers under its own name.
    _BUFFER_NAMES: dict[str, str] = {"score_norm": "score_norm_table"}

    cdf: Tensor
    score_norm_table: Tensor
    exp_score_norms: Tensor
    discrete_omega: Tensor
    discrete_sigma: Tensor

    def __init__(
        self,
        *,
        num_timesteps: int,
        min_sigma: float,
        max_sigma: float,
        min_b: float,
        max_b: float,
        num_omega: int = _NUM_IGSO3_OMEGA,
        num_sigma: int = _NUM_IGSO3_SIGMA,
        schedule: str = "linear",
        num_terms: int = 2000,
        igso3_schedule: Mapping[str, Tensor | np.ndarray] | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backend = backend
        self.num_timesteps = integer_index(num_timesteps)
        self.schedule = schedule
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self.min_b = float(min_b)
        self.max_b = float(max_b)
        if self.schedule == "linear":
            self.max_sigma = float(self.sigma(torch.tensor(1.0)))
        if self.schedule not in {"linear", "exponential"}:
            fail("value_invalid", RequestRef("schedule", str(schedule)))
        self.num_omega = integer_index(num_omega)
        self.num_sigma = integer_index(num_sigma)
        self.num_terms = integer_index(num_terms)
        self.step_size = 1 / self.num_timesteps
        if igso3_schedule is None:
            igso3_schedule = {
                key: torch.as_tensor(value)
                for key, value in calculate_igso3(
                    num_sigma=self.num_sigma,
                    min_sigma=self.min_sigma,
                    max_sigma=self.max_sigma,
                    num_omega=self.num_omega,
                    num_terms=self.num_terms,
                ).items()
            }
        for key, value in igso3_schedule.items():
            self.register_buffer(
                self._BUFFER_NAMES.get(key, key),
                torch.as_tensor(value),
                persistent=False,
            )

    def sigma_idx(self, sigma: Tensor | float) -> Tensor:
        sigma_tensor = torch.as_tensor(
            sigma,
            dtype=self.discrete_sigma.dtype,
            device=self.discrete_sigma.device,
        )
        return torch.searchsorted(self.discrete_sigma, sigma_tensor, right=True) - 1

    def _schedule_dtype(self, value: Tensor | float | int) -> torch.dtype:
        base_dtype = self.discrete_sigma.dtype if hasattr(self, "discrete_sigma") else torch.float32
        if isinstance(value, Tensor) and value.is_floating_point():
            return torch.promote_types(value.dtype, base_dtype)
        return torch.promote_types(base_dtype, torch.float32)

    def t_to_idx(self, t: int | Tensor) -> Tensor:
        dtype = self._schedule_dtype(t)
        sigma = self.sigma(torch.as_tensor(t, dtype=dtype) / self.num_timesteps).to(
            dtype=self.discrete_sigma.dtype,
            device=self.discrete_sigma.device,
        )
        return self.sigma_idx(sigma)

    def sigma(self, t: Tensor | float) -> Tensor:
        t_tensor = torch.as_tensor(t, dtype=self._schedule_dtype(t))
        if torch.any(t_tensor < 0) or torch.any(t_tensor > 1):
            fail("value_invalid", RequestRef("t", str(t)))
        if self.schedule == "exponential":
            sigma = t_tensor * math.log10(self.max_sigma) + (1 - t_tensor) * math.log10(self.min_sigma)
            return 10**sigma
        return self.min_sigma + t_tensor * self.min_b + 0.5 * (t_tensor**2) * (self.max_b - self.min_b)

    def diffusion_coefficient(self, t: float | Tensor) -> Tensor:
        dtype = self._schedule_dtype(t)
        device = t.device if isinstance(t, Tensor) else self.discrete_sigma.device
        with torch.inference_mode(False), torch.enable_grad():
            t_tensor = (
                t.detach().to(device=device, dtype=dtype).clone()
                if isinstance(t, Tensor)
                else torch.tensor(t, device=device, dtype=dtype)
            ).requires_grad_(True)
            sigma_sq = self.sigma(t_tensor) ** 2
            grad = torch.autograd.grad(sigma_sq.sum(), t_tensor)[0]
            result = torch.sqrt(grad)
        return result.clone() if torch.is_inference_mode_enabled() else result

    def sample(
        self,
        ts: np.ndarray,
        *,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if np.any(np.asarray(ts) == 0):
            fail("value_invalid", RequestRef("ts", "zero timestep"))
        device = self.discrete_omega.device
        all_samples = []
        for t in ts:
            sigma_idx = int(self.t_to_idx(int(t)))
            cdf = self.cdf[sigma_idx]
            rng_device = torch.device("cpu") if generator is None else generator.device
            uniform = torch.rand(num_samples, device=rng_device, generator=generator)
            all_samples.append(
                _interp1d(
                    uniform.to(device=device, dtype=self.discrete_omega.dtype),
                    cdf,
                    self.discrete_omega,
                )
            )
        return torch.stack(all_samples, dim=0)

    def sample_vec(
        self,
        ts: np.ndarray,
        *,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        rng_device = torch.device("cpu") if generator is None else generator.device
        axes = torch.randn((len(ts), num_samples, 3), device=rng_device, generator=generator)
        axes = axes.to(device=self.discrete_omega.device, dtype=self.discrete_omega.dtype)
        axes = axes / torch.linalg.vector_norm(axes, dim=-1, keepdim=True)
        return axes * self.sample(ts, num_samples=num_samples, generator=generator)[..., None]

    def score_norm(self, t: int, omega: Tensor) -> Tensor:
        omega_tensor = torch.as_tensor(
            omega,
            dtype=self.discrete_omega.dtype,
            device=self.discrete_omega.device,
        )
        sigma_idx = int(self.t_to_idx(t))
        scores = self.score_norm_table[sigma_idx]
        interpolated = _interp1d(omega_tensor, self.discrete_omega, scores)
        return torch.where(
            omega_tensor <= self.discrete_omega[0], scores[0] * omega_tensor / self.discrete_omega[0], interpolated
        )

    def diffuse_frames(
        self,
        coordinates: Tensor | np.ndarray,
        *,
        t_list: np.ndarray | None = None,
        diffusion_mask: np.ndarray | Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        device = self.discrete_omega.device
        coordinate_tensor = torch.as_tensor(coordinates, dtype=self.discrete_omega.dtype, device=device)
        t_values = np.arange(self.num_timesteps) + 1 if t_list is None else np.asarray(t_list, dtype=np.int64)
        num_res = coordinate_tensor.shape[0]
        N = coordinate_tensor[None, :, 0]
        Ca = coordinate_tensor[None, :, 1]
        C = coordinate_tensor[None, :, 2]
        R_true, Ca_true = rotation_from_two_vectors(C - Ca, N - Ca, backend=self.backend), Ca
        R_true = R_true[0]
        Ca_true = Ca_true[0]
        sampled_rots = self.sample_vec(t_values, num_samples=num_res, generator=generator)
        if diffusion_mask is not None:
            mask = torch.as_tensor(diffusion_mask, dtype=coordinate_tensor.dtype, device=device)
            sampled_rots = sampled_rots * (1 - mask[None, :, None])
        R_sampled = so3_exp_map(sampled_rots.reshape(-1, 3)).reshape(len(t_values), num_res, 3, 3)
        R_perturbed = torch.einsum("tnij,njk->tnik", R_sampled, R_true)
        perturbed = (
            torch.einsum("tnij,naj->tnai", R_sampled, coordinate_tensor[:, :3] - Ca_true[:, None])
            + Ca_true[None, :, None]
        )
        return perturbed.transpose(0, 1), R_perturbed.transpose(0, 1)

    def reverse_sample_vectorized(
        self,
        rotations_t: Tensor | np.ndarray,
        rotations_0: Tensor | np.ndarray,
        t: int,
        noise_level: float,
        *,
        mask: Tensor | None = None,
        return_perturb: bool = False,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        R_t_raw = torch.as_tensor(rotations_t)
        svd_dtype = torch.promote_types(R_t_raw.dtype, torch.float32) if R_t_raw.is_floating_point() else torch.float32
        R_t_t = R_t_raw.to(dtype=svd_dtype)
        R_0_t = torch.as_tensor(rotations_0, dtype=svd_dtype, device=R_t_t.device)
        R_0t = torch.einsum("...ij,...kj->...ik", R_t_t, R_0_t)
        # ``Rotation.from_matrix(R_0t).as_rotvec()`` in pure torch: SVD-orthonormalise the
        # relative rotation in at least float32, then take the rotation logarithm.
        rotvec = so3_log_map(so3_project_to_rotation(R_0t), backend=self.backend).to(dtype=R_t_t.dtype)
        omega_value = torch.linalg.norm(rotvec, dim=-1)
        denom = omega_value.to(self.discrete_omega).clamp_min(self.discrete_omega[0])
        score_norm = self.score_norm(t, denom)
        scale = score_norm / denom
        score = rotvec * scale.to(device=rotvec.device, dtype=rotvec.dtype)[:, None]
        rot_g = self.diffusion_coefficient(torch.as_tensor(t / self.num_timesteps, dtype=svd_dtype)).to(
            device=score.device, dtype=score.dtype
        )
        rng_device = score.device if generator is None else generator.device
        z = torch.randn(score.shape, dtype=score.dtype, device=rng_device, generator=generator).to(score.device)
        z = z * noise_level
        delta_r = (rot_g**2) * self.step_size * score
        perturb_tangent = delta_r + rot_g * math.sqrt(self.step_size) * z
        if mask is not None:
            perturb_tangent = perturb_tangent * (1 - mask.long()).to(device=perturb_tangent.device)[:, None]
        perturb = so3_exp_map(perturb_tangent)
        if return_perturb:
            return perturb
        return torch.einsum("...ij,...jk->...ik", perturb, R_t_t)


class RfDiffusionDiffuser:
    r"""RFdiffusion forward pose diffuser coupling translation and rotation noise."""

    def __init__(
        self,
        num_timesteps: int,
        beta_initial: float,
        beta_final: float,
        min_sigma: float,
        max_sigma: float,
        min_b: float,
        max_b: float,
        so3_schedule_type: str,
        coordinate_scale: float,
        *,
        variance_scale: float = 1.0,
        partial_timesteps: int | None = None,
        num_terms: int = 2000,
        num_igso3_omega: int = _NUM_IGSO3_OMEGA,
        num_igso3_sigma: int = _NUM_IGSO3_SIGMA,
        igso3_schedule: Mapping[str, Tensor | np.ndarray] | None = None,
        backend: str = "auto",
    ) -> None:
        self.backend = backend
        self.num_timesteps = integer_index(num_timesteps)
        self.partial_timesteps = None if partial_timesteps is None else integer_index(partial_timesteps)
        if self.partial_timesteps is not None and not 0 < self.partial_timesteps <= self.num_timesteps:
            fail("value_invalid", RequestRef("partial_timesteps", str(partial_timesteps)))
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self.coordinate_scale = float(coordinate_scale)
        self.variance_scale = float(variance_scale)
        self.so3_diffuser = RfDiffusionIgso3Diffuser(
            num_timesteps=self.num_timesteps,
            min_sigma=self.min_sigma,
            max_sigma=self.max_sigma,
            schedule=so3_schedule_type,
            min_b=min_b,
            max_b=max_b,
            num_terms=num_terms,
            num_omega=num_igso3_omega,
            num_sigma=num_igso3_sigma,
            igso3_schedule=igso3_schedule,
            backend=backend,
        )
        self.eucl_diffuser = RfDiffusionTranslationDiffuser(
            self.num_timesteps,
            beta_initial,
            beta_final,
        )

    def diffuse_pose(
        self,
        coordinates: Tensor,
        atom_mask: Tensor,
        *,
        include_motif_sidechains: bool = True,
        diffusion_mask: Tensor | None = None,
        t_list: np.ndarray | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        state_mask = atom_mask.bool().clone()
        state_mask[..., :3] = True
        coordinates = project_model_coordinates(coordinates, state_mask, feature="RFdiffusion forward diffusion state")
        if diffusion_mask is None:
            diffusion_mask = torch.zeros(len(coordinates.squeeze()), dtype=torch.bool, device=coordinates.device)
        diffusion_mask = diffusion_mask.to(device=coordinates.device).bool()
        if diffusion_mask.any():
            motif_com = coordinates[diffusion_mask, 1].mean(dim=0)
            coordinates = coordinates - motif_com
        else:
            coordinates = coordinates - coordinates[:, 1].mean(dim=0)
        true_coordinates = coordinates
        t_values = (
            np.arange(1, self.num_timesteps + 1, dtype=np.int64)
            if t_list is None
            else np.asarray(t_list, dtype=np.int64)
        )
        if t_values.ndim != 1 or len(t_values) == 0 or np.any(t_values < 1) or np.any(t_values > self.num_timesteps):
            fail("value_invalid", RequestRef("t_list", str(t_values.tolist())))
        max_step = int(t_values.max())
        scaled = coordinates * self.coordinate_scale
        _diffused_T, deltas = self.eucl_diffuser.diffuse_translations(
            scaled[:, :3],
            diffusion_mask=diffusion_mask,
            variance_scale=self.variance_scale,
            num_steps=max_step,
            generator=generator,
        )
        deltas = deltas / self.coordinate_scale
        frame_coordinates, _frames = self.so3_diffuser.diffuse_frames(
            scaled[:, :3],
            diffusion_mask=diffusion_mask,
            t_list=t_values,
            generator=generator,
        )
        frame_coordinates = (
            frame_coordinates.to(device=coordinates.device, dtype=coordinates.dtype) / self.coordinate_scale
        )
        cum_delta = deltas.cumsum(dim=1)
        requested = torch.as_tensor(t_values - 1, dtype=torch.long, device=cum_delta.device)
        cum_delta = cum_delta.index_select(1, requested)
        diffused_bb = (frame_coordinates + cum_delta[:, :, None]).transpose(0, 1)
        t_steps, num_residues = diffused_bb.shape[:2]
        diffused_fa = torch.full(
            (t_steps, num_residues, 27, 3),
            float("nan"),
            dtype=coordinates.dtype,
            device=coordinates.device,
        )
        diffused_fa[:, :, :3] = diffused_bb
        if include_motif_sidechains:
            preserve = diffusion_mask[:, None] & atom_mask.to(device=coordinates.device, dtype=torch.bool)
            diffused_fa = torch.where(preserve[None, :, :, None], true_coordinates[None], diffused_fa)
        return diffused_fa, true_coordinates


class RfDiffusionSampler:
    r"""PyTorch reverse-diffusion loop over one canonical RFdiffusion input."""

    def __init__(
        self,
        config: RfDiffusionConfig,
        *,
        denoiser: RfDiffusionDenoiser,
        all_atom_reconstruction: RfDiffusionAllAtomReconstruction,
        igso3_schedule: Mapping[str, Tensor | np.ndarray] | None = None,
        final_step: int = 1,
        partial_steps: int | None = None,
        noise_scale_ca: float = 1.0,
        final_noise_scale_ca: float | None = None,
        ca_noise_schedule: Literal["constant", "linear"] = "constant",
        noise_scale_frame: float = 1.0,
        final_noise_scale_frame: float | None = None,
        frame_noise_schedule: Literal["constant", "linear"] = "constant",
        align_motif: bool = True,
        self_conditioning: bool = True,
        symmetric_self_conditioning: bool = True,
        symmetry_recenter: bool = True,
        symmetry_radius_angstrom: float = 10.0,
        guidance_scale: float = 10.0,
        guidance_decay: str = "constant",
        backend: str = "auto",
    ) -> None:
        self.backend = backend
        final_step = integer_index(final_step)
        partial_steps = None if partial_steps is None else integer_index(partial_steps)
        if not 1 <= final_step <= config.diffuser.num_timesteps:
            fail("value_invalid", RequestRef("final_step", str(final_step)))
        if partial_steps is not None and not 1 <= partial_steps <= config.diffuser.num_timesteps:
            fail("value_invalid", RequestRef("partial_steps", str(partial_steps)))
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            fail("value_invalid", RequestRef("guidance_scale", str(guidance_scale)))
        if guidance_decay not in {"constant", "linear", "quadratic", "cubic"}:
            fail("value_invalid", RequestRef("guidance_decay", str(guidance_decay)))
        self.config = config
        self.denoiser = denoiser
        self.all_atom_reconstruction = all_atom_reconstruction
        self.igso3_schedule = igso3_schedule
        self.final_step = final_step
        self.partial_steps = partial_steps
        self.noise_scale_ca = float(noise_scale_ca)
        self.final_noise_scale_ca = self.noise_scale_ca if final_noise_scale_ca is None else float(final_noise_scale_ca)
        self.ca_noise_schedule = ca_noise_schedule
        self.noise_scale_frame = float(noise_scale_frame)
        self.final_noise_scale_frame = (
            self.noise_scale_frame if final_noise_scale_frame is None else float(final_noise_scale_frame)
        )
        self.frame_noise_schedule = frame_noise_schedule
        if ca_noise_schedule not in ("constant", "linear"):
            fail("value_invalid", RequestRef("ca_noise_schedule", str(ca_noise_schedule)))
        if frame_noise_schedule not in ("constant", "linear"):
            fail("value_invalid", RequestRef("frame_noise_schedule", str(frame_noise_schedule)))
        if (
            ca_noise_schedule == "constant"
            and final_noise_scale_ca is not None
            and self.final_noise_scale_ca != self.noise_scale_ca
        ):
            fail("value_invalid", RequestRef("final_noise_scale_ca", str(self.final_noise_scale_ca)))
        if (
            frame_noise_schedule == "constant"
            and final_noise_scale_frame is not None
            and self.final_noise_scale_frame != self.noise_scale_frame
        ):
            fail("value_invalid", RequestRef("final_noise_scale_frame", str(self.final_noise_scale_frame)))
        self.align_motif = align_motif
        self.self_conditioning = self_conditioning
        self.symmetric_self_conditioning = symmetric_self_conditioning
        self.symmetry_recenter = symmetry_recenter
        self.symmetry_radius_angstrom = float(symmetry_radius_angstrom)
        self.guidance_scale = float(guidance_scale)
        self.guidance_decay = guidance_decay

    def sample(
        self,
        input: RfDiffusionInput,
        *,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionSamplingOutput:
        input = _normalize_rfdiffusion_input(input, dtype=self.denoiser.msa_embeddings.input_projection.weight.dtype)
        with skip_model_validation():
            return self._sample_normalized(
                input,
                num_sampling_steps=num_sampling_steps,
                return_trajectory=return_trajectory,
                generator=generator,
            )

    def _sample_normalized(
        self,
        input: RfDiffusionInput,
        *,
        num_sampling_steps: int | None = None,
        return_trajectory: bool = False,
        generator: torch.Generator | None = None,
    ) -> RfDiffusionSamplingOutput:
        active_steps = (
            self.config.diffuser.num_timesteps if num_sampling_steps is None else integer_index(num_sampling_steps)
        )
        if active_steps <= 0:
            fail("value_invalid", RequestRef("num_sampling_steps", str(active_steps)))
        stop_t = self.final_step
        mask_sequence = input.sequence_visible_mask
        mask_structure = input.motif_mask
        diffusion_mask = mask_structure.squeeze(0)
        diffuser = self._make_diffuser(active_steps)
        num_residues = input.noisy_coordinates.shape[1]
        coordinates27 = input.noisy_coordinates.new_full((num_residues, 27, 3), float("nan"))
        coordinates27[:, :14] = input.noisy_coordinates[0].masked_fill(
            ~input.noisy_coordinate_mask[0, ..., None],
            float("nan"),
        )
        atom_mask = torch.zeros((num_residues, 27), dtype=torch.bool, device=coordinates27.device)
        atom_mask[:, :14] = input.noisy_coordinate_mask[0]
        original_sequence = input.residue_type_features[0].argmax(dim=-1)
        center_mask = diffusion_mask if bool(diffusion_mask.any()) else torch.isfinite(coordinates27[:, 1]).all(dim=-1)
        center = weighted_mean(coordinates27[:, 1].movedim(0, -1), center_mask.unsqueeze(0), backend="eager")
        center = torch.where(center_mask.any(), center, torch.zeros_like(center))
        if self.partial_steps is not None:
            if not bool(input.noisy_coordinate_mask[0, :, :3].all()):
                fail("value_invalid", RequestRef("partial_diffusion", "unobserved N/CA/C coordinates"))
            initial_coordinates = coordinates27
        else:
            initial_coordinates = _initial_coordinates(coordinates27[None, None]).squeeze(0).squeeze(0)

        trajectory_steps = active_steps
        if self.partial_steps is not None:
            if self.partial_steps > trajectory_steps:
                fail("value_invalid", RequestRef("partial_steps", str(self.partial_steps)))
            trajectory_steps = self.partial_steps
        start_t = trajectory_steps
        if not 1 <= stop_t <= start_t:
            fail("value_invalid", RequestRef("final_step", str(stop_t)))
        residue_type_features = original_sequence.clone()
        residue_type_features[~mask_sequence.squeeze(0)] = _MASK_CLASS
        residue_type_features = _one_hot_sequence(
            residue_type_features,
            dtype=input.residue_type_features.dtype,
        )
        diffused, _clean = diffuser.diffuse_pose(
            initial_coordinates,
            atom_mask,
            diffusion_mask=diffusion_mask,
            t_list=np.arange(1, start_t + 1),
            include_motif_sidechains=self.config.preprocess.motif_sidechain_input,
            generator=generator,
        )
        noisy_coordinates = diffused[-1, :, :14]
        # Diffusion constructs every backbone. Only retained motif sidechains are observed.
        noisy_coordinate_mask = torch.zeros_like(input.noisy_coordinate_mask[0])
        noisy_coordinate_mask[:, :3] = True
        if self.config.preprocess.motif_sidechain_input:
            noisy_coordinate_mask[:, 3:] = input.noisy_coordinate_mask[0, :, 3:] & diffusion_mask[:, None]
        has_symmetry = input.symmetry_residue_index.numel() > 0
        if has_symmetry:
            noisy_coordinates, residue_type_features = _apply_rfdiffusion_symmetry(
                noisy_coordinates,
                residue_type_features,
                input.symmetry_residue_index,
                input.symmetry_rotation,
                input.symmetry_radial_axis,
                input.symmetry_radial_mask,
                recenter=self.symmetry_recenter,
                radius_angstrom=self.symmetry_radius_angstrom,
            )
            noisy_coordinate_mask[input.symmetry_residue_index] = noisy_coordinate_mask[input.symmetry_residue_index[0]]
        guidance = input.potentials if _has_rfdiffusion_potentials(input.potentials) else None
        sampler_step = self._make_sampler_step(
            diffuser=diffuser,
            guidance=guidance,
        )

        if return_trajectory:
            timesteps: list[int] = []
            plddt_trajectory: list[Tensor] = []
            denoised_trajectory: list[Tensor] = []
            next_coordinates_trajectory: list[Tensor] = []
        previous_prediction: Tensor | None = None
        residue_index = input.residue_index
        chain_index = input.chain_index
        if has_symmetry:
            residue_index = _symmetry_residue_index(residue_index, input.symmetry_residue_index)
        secondary_structure = input.secondary_structure[0]
        block_adjacency = input.block_adjacency[0]
        hotspot_mask = input.hotspot_mask[0]
        cyclic_mask = input.cyclic_mask[0]
        for timestep in range(start_t, stop_t - 1, -1):
            (
                latent_msa_features,
                full_msa_features,
                denoiser_residue_type_features,
                noisy_coordinates_input,
                template_single_features,
                template_pair_features,
                template_coordinates,
                template_torsion_features,
                template_coordinate_mask,
            ) = self._preprocess(
                residue_type_features,
                noisy_coordinates,
                timestep,
                noisy_coordinate_mask=noisy_coordinate_mask,
                residue_index=residue_index,
                chain_index=chain_index,
                fixed_structure_mask=mask_structure,
                diffuser=diffuser,
                previous_prediction=previous_prediction,
                secondary_structure=secondary_structure,
                block_adjacency=block_adjacency,
                hotspot_mask=hotspot_mask,
            )
            output = self.denoiser(
                latent_msa_features,
                full_msa_features,
                denoiser_residue_type_features,
                noisy_coordinates_input,
                residue_index,
                template_single_features=template_single_features,
                template_pair_features=template_pair_features,
                template_coordinates=template_coordinates,
                template_torsion_features=template_torsion_features,
                coordinate_mask=F.pad(noisy_coordinate_mask[None], (0, 13), value=False),
                template_coordinate_mask=template_coordinate_mask,
                previous_msa=None,
                previous_pair=None,
                previous_state=None,
                fixed_structure_mask=diffusion_mask,
                cyclic_mask=cyclic_mask,
            )
            predicted_backbone = output.backbone_coordinates
            torsion_angles = output.torsion_angles
            plddt = output.plddt_fraction
            sequence_tokens = _atom14_residue_rows(denoiser_residue_type_features.argmax(dim=-1))
            _frames, predicted_all_atom_coordinates = self.all_atom_reconstruction(
                sequence_tokens, predicted_backbone, torsion_angles
            )
            predicted_coordinates = predicted_all_atom_coordinates.squeeze(0)[:, :14]
            if has_symmetry and self.self_conditioning and self.symmetric_self_conditioning:
                symmetric_coordinates, _symmetric_residue_type_features = _apply_rfdiffusion_symmetry(
                    predicted_coordinates,
                    residue_type_features,
                    input.symmetry_residue_index,
                    input.symmetry_rotation,
                    input.symmetry_radial_axis,
                    input.symmetry_radial_mask,
                    recenter=self.symmetry_recenter,
                    radius_angstrom=self.symmetry_radius_angstrom,
                )
                previous_prediction = symmetric_coordinates[:, :3].detach()
                _frames, predicted_all_atom_coordinates = self.all_atom_reconstruction(
                    sequence_tokens,
                    previous_prediction[None],
                    torsion_angles,
                )
                predicted_coordinates = predicted_all_atom_coordinates.squeeze(0)[:, :14]
            else:
                previous_prediction = predicted_backbone.squeeze(0).detach()
            denoised_coordinates = predicted_coordinates
            if timestep > stop_t:
                noisy_coordinates, denoised_coordinates = sampler_step.get_next_pose(
                    noisy_coordinates=noisy_coordinates,
                    predicted_coordinates=predicted_coordinates,
                    t=timestep,
                    diffusion_mask=diffusion_mask,
                    align_motif=self.align_motif,
                    include_motif_sidechains=self.config.preprocess.motif_sidechain_input,
                    generator=generator,
                )
            else:
                noisy_coordinates = predicted_coordinates
            if has_symmetry:
                noisy_coordinates, residue_type_features = _apply_rfdiffusion_symmetry(
                    noisy_coordinates,
                    residue_type_features,
                    input.symmetry_residue_index,
                    input.symmetry_rotation,
                    input.symmetry_radial_axis,
                    input.symmetry_radial_mask,
                    recenter=self.symmetry_recenter,
                    radius_angstrom=self.symmetry_radius_angstrom,
                )
            final_plddt = plddt.squeeze(0)
            final_denoised_coordinates = denoised_coordinates
            final_next_coordinates = noisy_coordinates
            if return_trajectory:
                timesteps.append(timestep)
                plddt_trajectory.append(final_plddt.detach())
                denoised_trajectory.append(final_denoised_coordinates.detach())
                next_coordinates_trajectory.append(final_next_coordinates.detach())
        if return_trajectory:
            trajectory = RfDiffusionTrajectory(
                timesteps=torch.tensor(timesteps, dtype=torch.int64, device=input.noisy_coordinates.device),
                plddt_fraction=torch.stack(plddt_trajectory),
                predicted_clean_coordinates=torch.stack(denoised_trajectory) + center,
                next_step_coordinates=torch.stack(next_coordinates_trajectory) + center,
                batch_size=[],
            )
            return RfDiffusionSamplingOutput(
                coordinates=final_next_coordinates + center,
                plddt_fraction=final_plddt,
                trajectory=trajectory,
                batch_size=[],
            )
        return RfDiffusionSamplingOutput(
            coordinates=final_next_coordinates + center,
            plddt_fraction=final_plddt,
            batch_size=[],
        )

    def _preprocess(
        self,
        residue_type_features: Tensor,
        template_coordinates: Tensor,
        timestep: int,
        *,
        noisy_coordinate_mask: Tensor,
        residue_index: Tensor,
        chain_index: Tensor,
        fixed_structure_mask: Tensor,
        diffuser: RfDiffusionDiffuser,
        previous_prediction: Tensor | None,
        secondary_structure: Tensor,
        block_adjacency: Tensor,
        hotspot_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Build MSA, template, and self-conditioning features for one reverse-diffusion step."""
        num_residues = residue_type_features.shape[0]
        latent_msa_features = residue_type_features.new_zeros((1, 1, num_residues, 2 * len(TOKENS) + 4))
        latent_msa_features[:, :, :, : len(TOKENS)] = residue_type_features[None, None]
        latent_msa_features[:, :, :, len(TOKENS) : 2 * len(TOKENS)] = residue_type_features[None, None]
        latent_msa_features[:, :, 0, 2 * len(TOKENS) + 2] = 1.0
        latent_msa_features[:, :, -1, 2 * len(TOKENS) + 3] = 1.0
        full_msa_features = residue_type_features.new_zeros((1, 1, num_residues, len(TOKENS) + 3))
        full_msa_features[:, :, :, : len(TOKENS)] = residue_type_features[None, None]
        full_msa_features[:, :, 0, len(TOKENS) + 1] = 1.0
        full_msa_features[:, :, -1, len(TOKENS) + 2] = 1.0
        visible_residue_type_features = residue_type_features.clone()
        mask_token_positions = visible_residue_type_features[:, _MASK_CLASS] == 1
        visible_residue_type_features[mask_token_positions, _UNKNOWN_CLASS] = 1
        visible_residue_type_features[mask_token_positions, _MASK_CLASS] = 0
        template_single_features = visible_residue_type_features[None, None]
        time_feature = residue_type_features.new_zeros((num_residues,))
        time_feature[fixed_structure_mask.squeeze(0)] = 1
        time_feature[~fixed_structure_mask.squeeze(0)] = 1 - timestep / diffuser.num_timesteps
        template_single_features = torch.cat((template_single_features, time_feature[None, None, :, None]), dim=-1)

        coordinate_mask = noisy_coordinate_mask.clone()
        if self.config.preprocess.sidechain_input:
            coordinate_mask[:, 3:] &= ~mask_token_positions[:, None]
        else:
            coordinate_mask[:, 3:] &= fixed_structure_mask.squeeze(0)[:, None]
        working_coordinates = template_coordinates.masked_fill(~coordinate_mask[..., None], float("nan"))
        template_coordinates = working_coordinates[None, None]
        template_coordinates = torch.cat(
            (
                template_coordinates,
                template_coordinates.new_full((1, 1, num_residues, 13, 3), float("nan")),
            ),
            dim=3,
        )
        noisy_coordinates_input = template_coordinates.squeeze(0)
        template_coordinate_mask = F.pad(coordinate_mask[None, None], (0, 13), value=False)
        template_pair_features = _template_pair_features(
            template_coordinates,
            coordinate_mask=template_coordinate_mask,
            backend=self.backend,
        )
        template_sequence = _atom14_residue_rows(
            template_single_features[..., : len(TOKENS)].argmax(dim=-1).reshape(1, num_residues)
        )
        template_torsion_features = _template_torsion_features(
            template_coordinates,
            template_sequence,
            F.pad(coordinate_mask[None, None], (0, 13), value=False),
            residue_index,
            chain_index,
            backend=self.backend,
        )
        if self.self_conditioning:
            if previous_prediction is not None and (
                timestep < diffuser.num_timesteps and timestep != self.partial_steps
            ):
                previous_coordinates = previous_prediction[:, :3][None, None]
                zeros = previous_coordinates.new_zeros((1, 1, num_residues, 24, 3))
                template_coordinates = torch.cat((previous_coordinates, zeros), dim=-2)
                template_coordinate_mask = torch.zeros_like(template_coordinates[..., 0], dtype=torch.bool)
                template_coordinate_mask[..., :3] = True
                template_pair_features.copy_(
                    _template_pair_features(
                        template_coordinates,
                        coordinate_mask=template_coordinate_mask,
                        backend=self.backend,
                    )
                )
            else:
                template_pair_features.zero_()
                template_coordinates = torch.zeros_like(template_coordinates)
                template_coordinate_mask = torch.zeros_like(template_coordinates[..., 0], dtype=torch.bool)

        extra_template_features = self.config.preprocess.template_single_feature_size - len(TOKENS)
        if extra_template_features >= 3:
            hotspot_feature = hotspot_mask.to(dtype=residue_type_features.dtype)
            template_single_features = torch.cat(
                (
                    template_single_features,
                    torch.zeros_like(template_single_features[..., :1]),
                    hotspot_feature[None, None, :, None],
                ),
                dim=-1,
            )

        if extra_template_features == 7:
            template_single_features = torch.cat(
                (
                    template_single_features,
                    secondary_structure[None, None].to(dtype=residue_type_features.dtype),
                ),
                dim=-1,
            )
        if self.config.preprocess.template_pair_feature_size == 47:
            template_pair_features = torch.cat(
                (
                    template_pair_features,
                    block_adjacency[None, None].to(dtype=template_pair_features.dtype),
                ),
                dim=-1,
            )
        return (
            latent_msa_features,
            full_msa_features,
            residue_type_features[None],
            noisy_coordinates_input,
            template_single_features,
            template_pair_features,
            template_coordinates,
            template_torsion_features,
            template_coordinate_mask,
        )

    def _make_diffuser(self, num_timesteps: int) -> RfDiffusionDiffuser:
        r"""Construct the coupled translation-and-rotation forward diffuser."""
        config = self.config.diffuser
        return RfDiffusionDiffuser(
            num_timesteps=num_timesteps,
            beta_initial=config.beta_initial,
            beta_final=config.beta_final,
            min_sigma=config.min_rotation_sigma,
            max_sigma=config.max_rotation_sigma,
            min_b=config.min_rotation_beta,
            max_b=config.max_rotation_beta,
            so3_schedule_type=config.rotation_schedule_type,
            coordinate_scale=config.coordinate_scale,
            partial_timesteps=self.partial_steps,
            igso3_schedule=self.igso3_schedule,
            backend=self.backend,
        )

    def _make_sampler_step(
        self,
        *,
        diffuser: RfDiffusionDiffuser,
        guidance: RfDiffusionPotentialInput | None,
    ) -> RfDiffusionSamplerStep:
        r"""Construct the reverse-diffusion pose updater."""
        config = self.config.diffuser
        return RfDiffusionSamplerStep(
            num_timesteps=diffuser.num_timesteps,
            diffuser=diffuser,
            beta_initial=config.beta_initial,
            beta_final=config.beta_final,
            noise_scale_ca=self.noise_scale_ca,
            final_noise_scale_ca=self.final_noise_scale_ca,
            ca_noise_schedule=self.ca_noise_schedule,
            noise_scale_frame=self.noise_scale_frame,
            final_noise_scale_frame=self.final_noise_scale_frame,
            frame_noise_schedule=self.frame_noise_schedule,
            coordinate_scale=config.coordinate_scale,
            partial_timesteps=self.partial_steps,
            guidance=guidance,
            guidance_scale=self.guidance_scale,
            guidance_decay=self.guidance_decay,
            backend=self.backend,
        )


class RfDiffusionSamplerStep:
    r"""Reverse RFdiffusion pose updater stepping ``x_t`` toward ``x_{t-1}``."""

    def __init__(
        self,
        num_timesteps: int,
        diffuser: RfDiffusionDiffuser,
        *,
        beta_initial: float = 0.001,
        beta_final: float = 0.1,
        noise_scale_ca: float = 1.0,
        final_noise_scale_ca: float | None = None,
        ca_noise_schedule: Literal["constant", "linear"] = "constant",
        noise_scale_frame: float = 0.5,
        final_noise_scale_frame: float | None = None,
        frame_noise_schedule: Literal["constant", "linear"] = "constant",
        coordinate_scale: float = 1 / 15,
        partial_timesteps: int | None = None,
        guidance: RfDiffusionPotentialInput | None = None,
        guidance_scale: float = 10.0,
        guidance_decay: str = "constant",
        backend: str = "auto",
    ) -> None:
        self.backend = backend
        self.num_timesteps = integer_index(num_timesteps)
        self.partial_timesteps = None if partial_timesteps is None else integer_index(partial_timesteps)
        if self.partial_timesteps is not None and not 0 < self.partial_timesteps <= self.num_timesteps:
            fail("value_invalid", RequestRef("partial_timesteps", str(partial_timesteps)))
        self.diffuser = diffuser
        self.beta_initial = float(beta_initial)
        self.beta_final = float(beta_final)
        self.coordinate_scale = float(coordinate_scale)
        self.noise_scale_ca = float(noise_scale_ca)
        self.final_noise_scale_ca = self.noise_scale_ca if final_noise_scale_ca is None else float(final_noise_scale_ca)
        self.ca_noise_schedule = ca_noise_schedule
        self.noise_scale_frame = float(noise_scale_frame)
        self.final_noise_scale_frame = (
            self.noise_scale_frame if final_noise_scale_frame is None else float(final_noise_scale_frame)
        )
        self.frame_noise_schedule = frame_noise_schedule
        if (
            ca_noise_schedule == "constant"
            and final_noise_scale_ca is not None
            and self.final_noise_scale_ca != self.noise_scale_ca
        ):
            fail("value_invalid", RequestRef("final_noise_scale_ca", str(self.final_noise_scale_ca)))
        if (
            frame_noise_schedule == "constant"
            and final_noise_scale_frame is not None
            and self.final_noise_scale_frame != self.noise_scale_frame
        ):
            fail("value_invalid", RequestRef("final_noise_scale_frame", str(self.final_noise_scale_frame)))
        self.guidance = guidance
        self.guidance_scale = guidance_scale
        self.guidance_decay = guidance_decay
        self.schedule, _, self.alpha_bar_schedule = _beta_schedule(
            self.num_timesteps,
            self.beta_initial,
            self.beta_final,
        )

    @staticmethod
    def align_prediction_to_noisy_motif(
        predicted_coordinates: Tensor, final_coordinates: Tensor, diffusion_mask: Tensor, *, backend: str = "auto"
    ) -> Tensor:
        output_dtype = predicted_coordinates.dtype
        atom_mask = ~torch.isnan(predicted_coordinates)
        working_dtype = torch.promote_types(
            torch.float32, torch.promote_types(predicted_coordinates.dtype, final_coordinates.dtype)
        )
        working_coordinates = predicted_coordinates.to(dtype=working_dtype)
        fixed_structure_mask = diffusion_mask.to(device=predicted_coordinates.device, dtype=torch.bool)
        predicted_motif_coordinates = working_coordinates[fixed_structure_mask, :3].reshape(-1, 3)
        noisy_motif_coordinates = final_coordinates.to(device=predicted_coordinates.device, dtype=working_dtype)[
            fixed_structure_mask, :3
        ].reshape(-1, 3)
        if predicted_motif_coordinates.numel() == 0:
            return predicted_coordinates
        rotation, predicted_coordinates_mean, noisy_coordinates_mean = kabsch_transform(
            source=predicted_motif_coordinates,
            target=noisy_motif_coordinates,
            weight=predicted_motif_coordinates.new_ones(predicted_motif_coordinates.shape[-2]),
            backend=backend,
        )
        aligned = (
            torch.nan_to_num(working_coordinates).reshape(-1, 3) - predicted_coordinates_mean
        ) @ rotation.mT + noisy_coordinates_mean
        aligned = torch.where(atom_mask, aligned.reshape_as(working_coordinates), torch.nan)
        return aligned.to(dtype=output_dtype)

    def get_next_pose(
        self,
        noisy_coordinates: Tensor,
        predicted_coordinates: Tensor,
        t: int,
        diffusion_mask: Tensor,
        *,
        align_motif: bool = True,
        include_motif_sidechains: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        diffusion_mask = diffusion_mask.to(device=noisy_coordinates.device).bool()
        if align_motif and diffusion_mask.any():
            predicted_coordinates = self.align_prediction_to_noisy_motif(
                predicted_coordinates, noisy_coordinates, diffusion_mask, backend=self.backend
            )
        predicted_coordinates = predicted_coordinates.to(device=noisy_coordinates.device, dtype=noisy_coordinates.dtype)
        noise_scale_ca = _noise_scale(
            t,
            self.num_timesteps,
            self.noise_scale_ca,
            self.final_noise_scale_ca,
            self.ca_noise_schedule,
        )
        _out, ca_deltas = _next_alpha_carbon(
            noisy_coordinates,
            predicted_coordinates,
            t,
            diffusion_mask,
            coordinate_scale=self.coordinate_scale,
            beta_schedule=self.schedule,
            alpha_bar_schedule=self.alpha_bar_schedule,
            noise_scale=noise_scale_ca,
            generator=generator,
        )
        noise_scale_frame = _noise_scale(
            t,
            self.num_timesteps,
            self.noise_scale_frame,
            self.final_noise_scale_frame,
            self.frame_noise_schedule,
        )
        frames_next = _next_frames(
            noisy_coordinates,
            predicted_coordinates,
            t,
            diffuser=self.diffuser,
            diffusion_mask=diffusion_mask,
            noise_scale=noise_scale_frame,
            backend=self.backend,
            generator=generator,
        )
        if self.guidance is not None and self.guidance_scale:
            with torch.inference_mode(False), torch.enable_grad():
                guided_coordinates = noisy_coordinates.detach().clone().requires_grad_(True)
                potential = _rfdiffusion_potential(self.guidance, guided_coordinates, backend=self.backend)
                gradient = torch.autograd.grad(potential, guided_coordinates)[0].sum(dim=1)
            gradient = gradient.masked_fill(diffusion_mask[:, None], 0)
            fraction = t / self.num_timesteps
            decay = {
                "constant": 1.0,
                "linear": fraction,
                "quadratic": fraction**2,
                "cubic": fraction**3,
            }[self.guidance_decay]
            ca_deltas = ca_deltas + self.guidance_scale * decay * gradient
        frames_next = frames_next + ca_deltas[:, None]
        fullatom_next = torch.full_like(noisy_coordinates, float("nan")).unsqueeze(0)
        fullatom_next[:, :, :3] = frames_next[None]
        if include_motif_sidechains:
            fullatom_next[:, diffusion_mask, :14] = noisy_coordinates[None, diffusion_mask]
        return fullatom_next.squeeze(0)[:, :14], predicted_coordinates


def initialize_rfdiffusion_attention_projections(
    query_projection: nn.Linear,
    key_projection: nn.Linear,
    value_projection: nn.Linear,
    bias_projection: nn.Linear,
    gate_projection: nn.Linear,
    output_projection: nn.Linear,
) -> None:
    r"""
    Initialize the projections of gated RFdiffusion attention.

    Args:
        query_projection: Linear query projection initialized with Xavier uniform weights.
        key_projection: Linear key projection initialized with Xavier uniform weights.
        value_projection: Linear value projection initialized with Xavier uniform weights.
        bias_projection: Linear attention-bias projection initialized with truncated LeCun-normal weights.
        gate_projection: Linear gate projection initialized with zero weights and unit bias.
        output_projection: Linear output projection initialized to zero.
    """
    nn.init.xavier_uniform_(query_projection.weight)
    nn.init.xavier_uniform_(key_projection.weight)
    nn.init.xavier_uniform_(value_projection.weight)
    _initialize_lecun_normal(bias_projection)
    nn.init.zeros_(gate_projection.weight)
    nn.init.ones_(gate_projection.bias)
    nn.init.zeros_(output_projection.weight)
    nn.init.zeros_(output_projection.bias)


def rfdiffusion_secondary_structure(calpha: Tensor, *, backend: str = "auto") -> Tensor:
    r"""
    Assign P-SEA helix, strand, and loop secondary-structure labels from alpha-carbon coordinates.

    Args:
        calpha: Single-chain alpha-carbon coordinates with shape ``(N, 3)`` in angstroms.
        backend: Execution backend forwarded to geometric primitives.

    Returns:
        Integer secondary-structure labels ``(N,)`` with ``0`` (helix), ``1`` (strand), and ``2`` (loop).
    """
    num_residues = calpha.shape[0]
    labels = torch.full((num_residues,), 2, dtype=torch.int64, device=calpha.device)
    if num_residues < 5:
        return labels

    d2 = calpha.new_full((num_residues,), float("nan"))
    d3 = calpha.new_full((num_residues,), float("nan"))
    d4 = calpha.new_full((num_residues,), float("nan"))
    radius_angle = calpha.new_full((num_residues,), float("nan"))
    torsion = calpha.new_full((num_residues,), float("nan"))
    for index in range(1, num_residues - 1):
        d2[index] = torch.linalg.vector_norm(calpha[index + 1] - calpha[index - 1])
        left = calpha[index - 1] - calpha[index]
        right = calpha[index + 1] - calpha[index]
        radius_angle[index] = torch.acos(
            torch.dot(left, right) / (torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right))
        )
    for index in range(1, num_residues - 2):
        d3[index] = torch.linalg.vector_norm(calpha[index + 2] - calpha[index - 1])
        torsion[index] = dihedral_angle(
            calpha[index - 1], calpha[index], calpha[index + 1], calpha[index + 2], backend=backend
        )
    for index in range(1, num_residues - 3):
        d4[index] = torch.linalg.vector_norm(calpha[index + 3] - calpha[index - 1])

    degrees = math.pi / 180
    potential_helix = ((d3 >= 4.8) & (d3 <= 5.8) & (d4 >= 5.8) & (d4 <= 7.0)) | (
        (radius_angle >= 77 * degrees)
        & (radius_angle <= 101 * degrees)
        & (torsion >= 30 * degrees)
        & (torsion <= 70 * degrees)
    )
    helix = torch.zeros(num_residues, dtype=torch.bool, device=calpha.device)
    consecutive = 0
    for index in range(num_residues):
        if bool(potential_helix[index]):
            consecutive += 1
        else:
            if consecutive >= 5:
                helix[index - consecutive : index] = True
            consecutive = 0
    for index in torch.where(helix)[0].tolist():
        labels[index] = 0
        if index > 0 and (
            4.8 <= float(d3[index - 1]) <= 5.8 or 77 * degrees <= float(radius_angle[index - 1]) <= 101 * degrees
        ):
            labels[index - 1] = 0
        if index + 1 < num_residues and (
            4.8 <= float(d3[index + 1]) <= 5.8 or 77 * degrees <= float(radius_angle[index + 1]) <= 101 * degrees
        ):
            labels[index + 1] = 0

    potential_strand = ((d2 >= 6.1) & (d2 <= 7.3) & (d3 >= 9.0) & (d3 <= 10.8) & (d4 >= 11.3) & (d4 <= 13.5)) | (
        (radius_angle >= 110 * degrees)
        & (radius_angle <= 138 * degrees)
        & (
            ((torsion >= -180 * degrees) & (torsion <= -125 * degrees))
            | ((torsion >= 145 * degrees) & (torsion <= 180 * degrees))
        )
    )
    strand = torch.zeros(num_residues, dtype=torch.bool, device=calpha.device)
    consecutive = 0
    contacts = 0
    for index in range(num_residues):
        if bool(potential_strand[index]):
            consecutive += 1
            distances = torch.linalg.vector_norm(calpha - calpha[index], dim=-1)
            contacts += int(((distances >= 4.2) & (distances <= 5.2)).sum())
        else:
            if consecutive >= 4 or (consecutive == 3 and contacts >= 5):
                strand[index - consecutive : index] = True
            consecutive = 0
            contacts = 0
    for index in torch.where(strand)[0].tolist():
        labels[index] = 1
        if index > 0 and 9.0 <= float(d3[index - 1]) <= 10.8:
            labels[index - 1] = 1
        if index + 1 < num_residues and 9.0 <= float(d3[index + 1]) <= 10.8:
            labels[index + 1] = 1
    return labels


def rfdiffusion_residue_token_id(residue_name: str) -> int:
    r"""
    Map a three-letter residue name to its canonical token ID.

    Args:
        residue_name: Three-letter residue name. Case is ignored.

    Returns:
        The index in the canonical vocabulary. ``MAS`` maps to ``<mask>`` and unrecognized names map to ``X``.
    """
    return _RESIDUE_TOKEN_ID.get(residue_name.upper(), RFDIFFUSION_UNKNOWN_TOKEN_ID)


def _initialize_relu_transition(transition: FeedForwardTransition) -> None:
    r"""Initialize a ReLU feed-forward transition with Kaiming-normal input weights and zero output weights."""
    nn.init.kaiming_normal_(transition.feed_forward.input_projection.weight, nonlinearity="relu")
    nn.init.zeros_(transition.feed_forward.input_projection.bias)
    nn.init.zeros_(transition.feed_forward.output_projection.weight)
    nn.init.zeros_(transition.feed_forward.output_projection.bias)


def _interp1d(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    r"""Linearly interpolate increasing one-dimensional samples, clamping out-of-range queries to endpoints."""
    index = torch.searchsorted(xp, x, right=True).clamp(1, xp.shape[-1] - 1)
    left = xp[index - 1]
    right = xp[index]
    slope = (fp[index] - fp[index - 1]) / (right - left)
    interpolated = fp[index - 1] + slope * (x - left)
    interpolated = torch.where(x <= xp[0], fp[0], interpolated)
    return torch.where(x >= xp[-1], fp[-1], interpolated)


def _apply_rfdiffusion_symmetry(
    coordinates: Tensor,
    residue_type_features: Tensor,
    residue_index: Tensor,
    rotation: Tensor,
    radial_axis: Tensor,
    radial_mask: Tensor,
    *,
    recenter: bool,
    radius_angstrom: float,
) -> tuple[Tensor, Tensor]:
    r"""Project one base unit onto the numeric point-group rows."""
    rows = residue_index.to(device=coordinates.device)
    rotations = rotation.to(device=coordinates.device, dtype=coordinates.dtype)
    base_coordinates = coordinates[rows[0]]
    projected = torch.einsum("maj,ukj->umak", base_coordinates, rotations)
    if recenter and bool(radial_mask.any()):
        centers = projected[:, :, 1].mean(dim=1)
        offsets = radial_axis.to(device=coordinates.device, dtype=coordinates.dtype) * radius_angstrom
        projected = (
            projected
            - centers[:, None, None]
            + torch.where(
                radial_mask.to(device=coordinates.device)[:, None],
                offsets,
                torch.zeros_like(offsets),
            )[:, None, None]
        )
    output_coordinates = coordinates.clone()
    output_coordinates[rows.reshape(-1)] = projected.reshape(-1, *coordinates.shape[1:])
    output_sequence = residue_type_features.clone()
    output_sequence[rows.reshape(-1)] = residue_type_features[rows[0]].repeat(rows.shape[0], 1)
    return output_coordinates, output_sequence


def _symmetry_residue_index(residue_index: Tensor, symmetry_rows: Tensor) -> Tensor:
    r"""Offset residue indices across symmetric copies so distinct units never share sequence neighbors."""
    result = residue_index.clone()
    rows = symmetry_rows.to(device=result.device)
    offsets = torch.arange(1, rows.shape[0] + 1, device=result.device, dtype=result.dtype) * result.shape[-1]
    result[:, rows.reshape(-1)] += offsets[:, None].expand_as(rows).reshape(-1)
    return result


def _has_rfdiffusion_potentials(potentials: RfDiffusionPotentialInput) -> bool:
    r"""Return whether any geometric-guidance potential terms are populated."""
    return any(
        value.numel()
        for value in (
            potentials.coordination_center,
            potentials.radius_threshold,
            potentials.substrate_parameters,
        )
    )


def _rfdiffusion_potential_points(
    potentials: RfDiffusionPotentialInput,
    coordinates: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Resolve internal atom14 sites and frame-anchored external points for potential evaluation."""
    flat_coordinates = coordinates.reshape(-1, 3)
    atom_index = potentials.point_atom_index.to(device=coordinates.device)
    points = potentials.point_local_coordinates.to(
        device=coordinates.device,
        dtype=coordinates.dtype,
    ).clone()
    internal = atom_index >= 0
    if bool(internal.any()):
        points[internal] = flat_coordinates[atom_index[internal]]
    external = ~internal
    if bool(external.any()):
        frame_index = potentials.frame_atom_index.to(device=coordinates.device)
        frame_coordinates = flat_coordinates[frame_index]
        center = frame_coordinates[1]
        rotation = rotation_from_two_vectors(
            frame_coordinates[2] - center, frame_coordinates[0] - center, eps=0, backend=backend
        )
        points[external] = (
            torch.einsum(
                "pi,ji->pj",
                points[external],
                rotation,
            )
            + center
        )
    return points


def _rfdiffusion_potential(
    potentials: RfDiffusionPotentialInput,
    coordinates: Tensor,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Evaluate the weighted sum of coordination, radial, and substrate guidance potentials."""
    points = _rfdiffusion_potential_points(potentials, coordinates, backend=backend)
    potential = coordinates.new_zeros(())

    coordination_ptr = potentials.coordination_ptr.tolist()
    coordination_points = potentials.coordination_point_index.to(device=coordinates.device)
    for index in range(potentials.coordination_center.numel()):
        left = points[coordination_points[coordination_ptr[2 * index] : coordination_ptr[2 * index + 1]]]
        right = points[coordination_points[coordination_ptr[2 * index + 1] : coordination_ptr[2 * index + 2]]]
        value = smooth_coordination_potential(
            torch.cdist(left, right),
            float(potentials.coordination_center[index]),
            float(potentials.coordination_scale[index]),
        )
        potential = potential + float(potentials.coordination_weight[index]) * value

    radius_ptr = potentials.radius_ptr.tolist()
    radius_points = potentials.radius_point_index.to(device=coordinates.device)
    for index in range(potentials.radius_threshold.numel()):
        selected = points[radius_points[radius_ptr[index] : radius_ptr[index + 1]]]
        value = flat_bottom_radial_potential(
            selected,
            float(potentials.radius_threshold[index]),
        )
        potential = potential - float(potentials.radius_weight[index]) * value

    substrate_ptr = potentials.substrate_ptr.tolist()
    substrate_points = potentials.substrate_point_index.to(device=coordinates.device)
    for index in range(potentials.substrate_parameters.shape[0]):
        residues = points[substrate_points[substrate_ptr[2 * index] : substrate_ptr[2 * index + 1]]]
        substrate = points[substrate_points[substrate_ptr[2 * index + 1] : substrate_ptr[2 * index + 2]]]
        center, scale, attraction, repulsion, cutoff, weight = (
            potentials.substrate_parameters[index].to(coordinates).unbind()
        )
        value = substrate_interaction_potential(
            residues,
            substrate,
            center=float(center),
            scale=float(scale),
            attraction_strength=float(attraction),
            repulsion_slope=float(repulsion),
            repulsion_cutoff=float(cutoff),
            nearest_only_repulsion=bool(potentials.substrate_nearest_only[index]),
        )
        potential = potential + float(weight) * value
    return potential


def _plddt_expectation(logits: Tensor) -> Tensor:
    r"""Convert per-bin pLDDT logits `[B, num_bins, L]` into the expected pLDDT value `[B, L]`."""
    num_bins = logits.shape[1]
    bins = torch.linspace(1.0 / num_bins, 1.0, num_bins, dtype=logits.dtype, device=logits.device)
    return categorical_expectation(logits.movedim(1, -1).softmax(dim=-1), bins)


def _chain_indices(residue_index: torch.Tensor, threshold: int = 35) -> torch.Tensor:
    r"""Assign a chain id per residue by detecting large jumps (> ``threshold``) in the residue index."""
    starts = (residue_index[:, 1:] - residue_index[:, :-1] > threshold).to(torch.int64)
    return torch.cat((torch.zeros_like(residue_index[:, :1]), starts), dim=1).cumsum(dim=1)


def _cyclic_mask(cyclize: torch.Tensor | None, residue_index: torch.Tensor) -> torch.Tensor | None:
    r"""Broadcast a cyclic-residue mask to `[B, L]` on ``residue_index``'s device, or return `None` when unset."""
    if cyclize is None:
        return None
    cyclize = cyclize.to(device=residue_index.device, dtype=torch.bool)
    if cyclize.ndim == 1:
        cyclize = cyclize.unsqueeze(0).expand(residue_index.shape[0], -1)
    return cyclize


def _one_hot_lookup(one_hot: torch.Tensor, embedding: nn.Embedding) -> torch.Tensor:
    r"""Look up embedding rows via a one-hot matmul, including soft residue-type features."""
    return torch.matmul(one_hot, embedding.weight)


def _zero_bias(linear: nn.Linear) -> None:
    r"""Zero the bias of a linear layer in place."""
    nn.init.zeros_(linear.bias)


def _query_state_update(msa: Tensor, state: Tensor) -> Tensor:
    r"""Add the projected node ``state`` into the query (row 0) slot of ``msa``."""
    query_index = torch.zeros(1, dtype=torch.long, device=state.device)
    return msa.index_add(1, query_index, state)


def _backbone_ca_radial_features(coordinates: Tensor) -> Tensor:
    r"""Return 36 continuous Gaussian features of backbone CA-CA distances across ``[0, 20]`` angstroms."""
    return _radial_basis(torch.cdist(coordinates[:, :, 1], coordinates[:, :, 1]))


def _initial_frames(coordinates: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build identity rotations, CA translations, and CA-centered local coordinates from backbone coordinates."""
    batch_size, num_residues = coordinates.shape[:2]
    rotations = (
        torch.eye(3, device=coordinates.device, dtype=coordinates.dtype)
        .reshape(1, 1, 3, 3)
        .expand(batch_size, num_residues, -1, -1)
    )
    translations = coordinates[:, :, 1]
    local_coordinates = coordinates - translations.unsqueeze(-2)
    return rotations, translations, local_coordinates


def _degree_to_representation_size(degree: int) -> int:
    r"""Return the spherical-harmonic representation size ``2 * degree + 1``."""
    return 2 * degree + 1


def _unfuse_features(features: Tensor, degrees: Iterable[int]) -> dict[str, Tensor]:
    r"""Split a fused equivariant feature tensor along its last axis into a degree-keyed dictionary."""
    degree_list = list(degrees)
    return dict(
        zip(
            [str(degree) for degree in degree_list],
            features.split([_degree_to_representation_size(degree) for degree in degree_list], dim=-1),
        )
    )


def _fuse_features(features: Mapping[str, Tensor], degrees: Iterable[int]) -> Tensor:
    r"""Pack degree-keyed feature tensors along their representation axis."""
    return torch.cat([features[str(degree)] for degree in degrees], dim=-1)


def _populated_edge_features(relative_pos: Tensor, edge_features: dict[str, Tensor] | None = None) -> dict[str, Tensor]:
    r"""Append the pairwise edge length as an invariant degree-0 feature."""
    edge_features = edge_features.copy() if edge_features else {}
    radius = relative_pos.norm(dim=-1, keepdim=True)
    if "0" in edge_features:
        edge_features["0"] = torch.cat([edge_features["0"], radius[..., None]], dim=1)
    else:
        edge_features["0"] = radius[..., None]
    return edge_features


def _zero_init(linear: nn.Linear) -> None:
    r"""Zero both the weight and bias of a linear head in place."""
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)


def _channel_first(logits: torch.Tensor) -> torch.Tensor:
    r"""Move the last (channel) axis of ``logits`` to position 1, matching the channel-first head convention."""
    return logits.movedim(-1, 1)


def _initialize_lecun_normal(module: nn.Linear | nn.Embedding) -> None:
    r"""Re-initialize a layer's weight parameter in place using truncated LeCun-normal sampling."""
    module.weight = nn.Parameter(_lecun_normal_tensor(module.weight))


def _lecun_normal_tensor(weight: torch.Tensor) -> torch.Tensor:
    r"""Draw a truncated LeCun-normal initialization tensor matching ``weight``."""
    if weight.is_meta:
        return torch.empty_like(weight)

    def truncated_normal(
        uniform: torch.Tensor,
        mu: float = 0.0,
        sigma: float = 1.0,
        a: int = -2,
        b: int = 2,
    ) -> Tensor:
        r"""Transform uniform samples into normal samples truncated to ``[a, b]`` via the inverse CDF."""
        normal = torch.distributions.normal.Normal(0, 1)
        alpha = (a - mu) / sigma
        beta = (b - mu) / sigma
        alpha_cdf = normal.cdf(torch.tensor(alpha))
        p = alpha_cdf + (normal.cdf(torch.tensor(beta)) - alpha_cdf) * uniform
        v = torch.clamp(2 * p - 1, -1 + 1e-8, 1 - 1e-8)
        return torch.clamp(mu + sigma * math.sqrt(2) * torch.erfinv(v), a, b)

    stddev = math.sqrt(1.0 / weight.shape[-1]) / 0.87962566103423978
    return stddev * truncated_normal(torch.rand(weight.shape, device=weight.device, dtype=weight.dtype))


def _radial_basis(distances: torch.Tensor) -> torch.Tensor:
    r"""Expand pairwise distances over the 36-bin RoseTTAFold radial basis spanning ``[0, 20]`` angstroms."""
    return radial_basis(distances, num_bins=36, lower_bound=0.0, upper_bound=20.0)


def _sequence_separation(residue_index: torch.Tensor, cyclic: torch.Tensor | None = None) -> torch.Tensor:
    r"""Build signed sequence-neighbor edge features, closing terminal links on cyclic chains."""
    seqsep = residue_index[:, None, :] - residue_index[:, :, None]
    sign = torch.sign(seqsep)
    neigh = torch.abs(seqsep)
    neigh[neigh > 1] = 0.0
    neigh = sign * neigh

    cyclic_mask = _cyclic_mask(cyclic, residue_index)
    if cyclic_mask is not None:
        chain_indices = _chain_indices(residue_index)
        same_chain = chain_indices[:, :, None] == chain_indices[:, None, :]
        positions = torch.arange(residue_index.shape[1], device=residue_index.device)
        earlier = positions[None, None, :] < positions[None, :, None]
        later = positions[None, None, :] > positions[None, :, None]
        cyclic_peers = same_chain & cyclic_mask[:, None, :]
        first = cyclic_mask & ~(cyclic_peers & earlier).any(dim=-1)
        last = cyclic_mask & ~(cyclic_peers & later).any(dim=-1)
        forward_closure = last[:, :, None] & first[:, None, :] & same_chain
        reverse_closure = first[:, :, None] & last[:, None, :] & same_chain
        neigh = torch.where(forward_closure, torch.ones_like(neigh), neigh)
        neigh = torch.where(reverse_closure, -torch.ones_like(neigh), neigh)
    return neigh.unsqueeze(-1)


def _fullgraph(
    coordinates: torch.Tensor,
    pair: torch.Tensor,
    residue_index: torch.Tensor,
) -> tuple[RfDiffusionGraph, torch.Tensor]:
    r"""Build a fully connected residue graph over all distinct residue pairs."""
    batch_size, num_residues = coordinates.shape[:2]
    residues = torch.arange(num_residues, device=coordinates.device)
    batch = (
        torch.arange(batch_size, device=coordinates.device)[:, None, None]
        .expand(-1, num_residues, num_residues)
        .reshape(-1)
    )
    source_residue_index = residues[None, :, None].expand(batch_size, -1, num_residues).reshape(-1)
    destination_residue_index = residues[None, None, :].expand(batch_size, num_residues, -1).reshape(-1)
    edge_mask = (residue_index[:, None, :] != residue_index[:, :, None]).reshape(-1)
    graph = RfDiffusionGraph(
        coordinates,
        pair,
        batch,
        source_residue_index,
        destination_residue_index,
        edge_mask,
        batch_size=batch_size,
        num_residues=num_residues,
    )
    return graph, graph.edge_features


def _top_k_graph(
    coordinates: torch.Tensor,
    pair: torch.Tensor,
    residue_index: torch.Tensor,
    num_neighbors: int = 64,
    kmin: int = 32,
    eps: float = 1e-6,
) -> tuple[RfDiffusionGraph, torch.Tensor]:
    r"""Build a k-nearest-neighbor residue graph augmented with local sequence-window edges."""
    batch_size, num_residues = coordinates.shape[:2]
    distances = (
        torch.cdist(coordinates, coordinates) + torch.eye(num_residues, device=coordinates.device).unsqueeze(0) * 999.9
    )
    sep = (residue_index[:, None, :] - residue_index[:, :, None]).abs() + torch.eye(
        num_residues, device=coordinates.device
    ).unsqueeze(0) * 999.9
    distances = distances + sep * eps
    _, topk_targets = torch.topk(distances, min(num_neighbors, num_residues), largest=False)
    residues = torch.arange(num_residues, device=coordinates.device)
    local_offsets = torch.arange(1 - kmin, kmin, device=coordinates.device)
    local_targets = residues[:, None] + local_offsets[None]
    local_valid = (local_targets >= 0) & (local_targets < num_residues)
    local_targets = local_targets.clamp(0, num_residues - 1)
    gathered_separation = torch.gather(
        sep,
        2,
        local_targets[None].expand(batch_size, -1, -1),
    )
    local_valid = local_valid[None] & (gathered_separation < kmin)
    local_valid = local_valid & ~(local_targets[None, :, :, None] == topk_targets[:, :, None, :]).any(dim=-1)
    targets = torch.cat(
        (topk_targets, local_targets[None].expand(batch_size, -1, -1)),
        dim=-1,
    )
    edge_mask = torch.cat((torch.ones_like(topk_targets, dtype=torch.bool), local_valid), dim=-1)
    edges_per_source = targets.shape[-1]
    batch = (
        torch.arange(batch_size, device=coordinates.device)[:, None, None]
        .expand(-1, num_residues, edges_per_source)
        .reshape(-1)
    )
    source_residue_index = residues[None, :, None].expand(batch_size, -1, edges_per_source).reshape(-1)
    destination_residue_index = targets.reshape(-1)
    graph = RfDiffusionGraph(
        coordinates,
        pair,
        batch,
        source_residue_index,
        destination_residue_index,
        edge_mask.reshape(-1),
        batch_size=batch_size,
        num_residues=num_residues,
    )
    return graph, graph.edge_features


def _beta_schedule(
    num_timesteps: int,
    beta_initial: float,
    beta_final: float,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Build the RFdiffusion translation-noise beta, alpha, and cumulative alpha-bar schedules."""
    if num_timesteps < 15:
        fail("value_invalid", RequestRef("num_timesteps", str(num_timesteps)))  # the beta schedule needs at least 15
    beta0 = beta_initial * 200 / num_timesteps
    betaT = beta_final * 200 / num_timesteps
    beta = torch.linspace(beta0, betaT, num_timesteps)
    alpha = 1 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    return beta, alpha, alpha_bar


def _next_frames(
    noisy_coordinates: Tensor,
    predicted_coordinates: Tensor,
    t: int,
    diffuser: RfDiffusionDiffuser,
    diffusion_mask: Tensor,
    *,
    noise_scale: float = 1.0,
    backend: str = "auto",
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Update backbone frames one reverse IGSO(3) step from ``noisy_coordinates`` toward predicted ``x_0``."""
    rotations_0 = rotation_from_two_vectors(
        predicted_coordinates[None, :, 2] - predicted_coordinates[None, :, 1],
        predicted_coordinates[None, :, 0] - predicted_coordinates[None, :, 1],
        backend=backend,
    )
    Ca_t = noisy_coordinates[None, :, 1]
    rotations_t = rotation_from_two_vectors(
        noisy_coordinates[None, :, 2] - Ca_t, noisy_coordinates[None, :, 0] - Ca_t, backend=backend
    )
    device = noisy_coordinates.device
    svd_dtype = torch.promote_types(noisy_coordinates.dtype, torch.float32)
    # ``Rotation.from_matrix(...).as_matrix()`` in pure torch: project the near-orthonormal frames
    # onto the nearest proper rotation in at least float32.
    R_0 = so3_project_to_rotation(rotations_0.squeeze(0).to(dtype=svd_dtype))
    R_t = so3_project_to_rotation(rotations_t.squeeze(0).to(dtype=svd_dtype))
    num_residues = R_t.shape[0]
    diffusion_mask = diffusion_mask.to(device=device).bool()
    mobile = ~diffusion_mask
    transitions = torch.eye(3, dtype=svd_dtype, device=device).expand(num_residues, 3, 3).clone()
    if bool(mobile.any()):
        transitions[mobile] = diffuser.so3_diffuser.reverse_sample_vectorized(
            R_t[mobile],
            R_0[mobile],
            t,
            noise_level=noise_scale,
            return_perturb=True,
            generator=generator,
        ).to(dtype=svd_dtype)
    transitions = transitions[:, None]
    ca_t = Ca_t.squeeze(0).to(dtype=svd_dtype)
    noisy_bb = noisy_coordinates[:, :3].to(dtype=svd_dtype)
    next_coordinates = (
        torch.einsum("lrij,laj->lrai", transitions, noisy_bb - ca_t[:, None]) + ca_t[:, None, None]
    ).squeeze(1)
    return next_coordinates.to(dtype=noisy_coordinates.dtype, device=noisy_coordinates.device)


def _next_alpha_carbon(
    noisy_coordinates: Tensor,
    predicted_coordinates: Tensor,
    t: int,
    diffusion_mask: Tensor,
    coordinate_scale: float,
    beta_schedule: Tensor,
    alpha_bar_schedule: Tensor,
    *,
    noise_scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Sample the reverse alpha-carbon DDPM translation update for one timestep."""
    scaled_predicted_coordinates = predicted_coordinates * coordinate_scale
    scaled_noisy_coordinates = noisy_coordinates * coordinate_scale
    mu, sigma = ddpm_posterior(
        scaled_noisy_coordinates[:, 1],
        scaled_predicted_coordinates[:, 1],
        t,
        beta_schedule,
        alpha_bar_schedule,
    )
    standard_deviation = torch.sqrt(sigma) * noise_scale**0.5
    sampled = mu + draw_normal(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator) * standard_deviation
    delta = sampled - scaled_noisy_coordinates[:, 1]
    delta[diffusion_mask.to(device=delta.device).bool()] = 0
    out = scaled_noisy_coordinates + delta[:, None]
    return out / coordinate_scale, delta / coordinate_scale


def _noise_scale(
    timestep: int,
    num_timesteps: int,
    initial_noise: float,
    final_noise: float,
    schedule_type: Literal["constant", "linear"],
) -> float:
    r"""Evaluate the constant or linearly interpolated reverse-diffusion noise scale at ``timestep``."""
    if schedule_type == "constant":
        return initial_noise
    return ((timestep - 1) / (num_timesteps - 1)) * (initial_noise - final_noise) + final_noise


def _one_hot_sequence(
    sequence: Tensor,
    *,
    num_classes: int = len(TOKENS),
    dtype: torch.dtype,
) -> Tensor:
    r"""Encode canonical residue token IDs as floating-point one-hot features."""
    return F.one_hot(sequence.long(), num_classes=num_classes).to(dtype=dtype)


def _planar_angle(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    r"""Compute the planar angle at vertex ``b`` of point triples ``(a, b, c)`` in radians."""
    v = a - b
    w = c - b
    v = v / torch.norm(v, dim=-1, keepdim=True)
    w = w / torch.norm(w, dim=-1, keepdim=True)
    return torch.acos(torch.sum(v * w, dim=-1))


def _backbone_pair_geometry(
    coordinates: Tensor,
    *,
    coordinate_mask: Tensor | None = None,
    max_distance: float = _PAIR_MAX_DISTANCE,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Convert N/CA/C backbone coordinates into pairwise CB distance and orientation geometry."""
    if coordinate_mask is None:
        coordinate_mask = torch.ones_like(coordinates[..., 0], dtype=torch.bool)
    coordinates = project_model_coordinates(coordinates, coordinate_mask, feature="RFdiffusion backbone geometry")
    available = coordinate_mask.all(-1)
    nitrogen, alpha_carbon, carbon = coordinates[:, :, 0], coordinates[:, :, 1], coordinates[:, :, 2]
    available &= (
        torch.linalg.vector_norm(torch.cross(carbon - alpha_carbon, nitrogen - alpha_carbon, dim=-1), dim=-1) > 0
    )
    beta_carbon = virtual_beta_carbon(nitrogen, alpha_carbon, carbon)
    distance = torch.cdist(beta_carbon, beta_carbon)
    distance = torch.where(torch.isnan(distance), 999.9, distance)
    pair_geometry = torch.zeros_like(distance.unsqueeze(-1).expand(-1, -1, -1, 4))
    pair_geometry[..., 0] = distance + 999.9 * banded_pair_mask(available, 0)
    valid = (pair_geometry[..., 0] < max_distance) & available[:, :, None] & available[:, None, :]
    connector = beta_carbon[:, None] - beta_carbon[:, :, None]
    left_plane = torch.cross(alpha_carbon[:, :, None] - beta_carbon[:, :, None], connector, dim=-1)
    right_plane = torch.cross(connector, alpha_carbon[:, None] - beta_carbon[:, None], dim=-1)
    valid &= (torch.linalg.vector_norm(left_plane, dim=-1) > 0) & (torch.linalg.vector_norm(right_plane, dim=-1) > 0)
    scope = valid[..., None]
    left_n = torch.where(scope, nitrogen[:, :, None], coordinates.new_tensor((0, 1, 1)))
    left_ca = torch.where(scope, alpha_carbon[:, :, None], coordinates.new_tensor((0, 1, 0)))
    left_cb = torch.where(scope, beta_carbon[:, :, None], coordinates.new_tensor((0, 0, 0)))
    right_cb = torch.where(scope, beta_carbon[:, None, :], coordinates.new_tensor((1, 0, 0)))
    right_ca = torch.where(scope, alpha_carbon[:, None, :], coordinates.new_tensor((1, 0, 1)))
    pair_geometry[..., 1] = torch.where(
        valid,
        dihedral_angle(left_ca, left_cb, right_cb, right_ca, backend=backend),
        0,
    )
    pair_geometry[..., 2] = torch.where(
        valid,
        dihedral_angle(left_n, left_ca, left_cb, right_cb, backend=backend),
        0,
    )
    pair_geometry[..., 3] = torch.where(
        valid,
        _planar_angle(left_ca, left_cb, right_cb),
        0,
    )
    pair_geometry[..., 0] = torch.where(valid, pair_geometry[..., 0], 999.9)
    return pair_geometry, valid.to(dtype=coordinates.dtype)


def _distance_one_hot(
    distance: Tensor,
    *,
    min_distance: float = _PAIR_MIN_DISTANCE,
    max_distance: float = _PAIR_MAX_DISTANCE,
    num_bins: int = _NUM_PAIR_DISTANCE_BINS,
) -> Tensor:
    r"""Bin a pairwise distance map into one-hot features with an overflow bin."""
    distance = torch.nan_to_num(distance, nan=999.9)
    bin_width = (max_distance - min_distance) / num_bins
    boundaries = torch.linspace(
        min_distance + bin_width,
        max_distance,
        num_bins,
        dtype=distance.dtype,
        device=distance.device,
    )
    bins = torch.bucketize(distance.contiguous(), boundaries).long()
    return F.one_hot(bins, num_classes=num_bins + 1).to(dtype=distance.dtype)


def _template_pair_features(
    template_coordinates: Tensor,
    *,
    coordinate_mask: Tensor | None = None,
    min_distance: float = _PAIR_MIN_DISTANCE,
    max_distance: float = _PAIR_MAX_DISTANCE,
    num_bins: int = _NUM_PAIR_DISTANCE_BINS,
    backend: str = "auto",
) -> Tensor:
    r"""Build template pairwise distance, orientation, and validity features from template backbones."""
    if coordinate_mask is None:
        coordinate_mask = torch.ones_like(template_coordinates[..., 0], dtype=torch.bool)
    batch_size, num_templates = template_coordinates.shape[:2]
    pair_geometry, mask = _backbone_pair_geometry(
        flatten_batch(template_coordinates[..., :3, :]),
        coordinate_mask=flatten_batch(coordinate_mask[..., :3]),
        max_distance=max_distance,
        backend=backend,
    )
    pair_geometry = pair_geometry.unflatten(0, (batch_size, num_templates))
    mask = mask.unflatten(0, (batch_size, num_templates)).unsqueeze(-1)
    distance = _distance_one_hot(
        pair_geometry[..., 0], min_distance=min_distance, max_distance=max_distance, num_bins=num_bins
    )
    orientation = torch.cat((torch.sin(pair_geometry[..., 1:]), torch.cos(pair_geometry[..., 1:])), dim=-1) * mask
    valid = coordinate_mask[..., :3].all(-1)
    valid = valid[..., :, None] & valid[..., None, :]
    template_pair_features = torch.cat(
        (
            distance,
            orientation,
            valid.unsqueeze(-1).to(dtype=pair_geometry.dtype),
        ),
        dim=-1,
    )
    return torch.nan_to_num(template_pair_features, nan=0.0)


def _initial_coordinates(template_coordinates: Tensor) -> Tensor:
    r"""Fill missing template coordinates using the ideal residue frame placed near the nearest observed CA."""
    B, T, num_residues = template_coordinates.shape[:3]
    init = (
        _INITIAL_COORDINATES.to(device=template_coordinates.device, dtype=template_coordinates.dtype)
        .reshape(1, 1, 1, 27, 3)
        .repeat(B, T, num_residues, 1, 1)
    )
    if torch.isnan(template_coordinates).all():
        return init
    missing = torch.isnan(template_coordinates[:, :, :, :3]).any(dim=-1).any(dim=-1)
    center_ca = weighted_mean(
        template_coordinates[:, :, :, 1].movedim(-2, -1), (~missing).unsqueeze(-2), backend="eager"
    )
    # Empty templates keep the ideal frame; they have no observed centroid.
    center_ca = torch.where((~missing).any(dim=-1, keepdim=True), center_ca, torch.zeros_like(center_ca))
    centered_coordinates = template_coordinates - center_ca.reshape(B, T, 1, 1, 3)
    for b_idx in range(B):
        for t_idx in range(T):
            if missing[b_idx, t_idx].all():
                continue
            existing = torch.where(~missing[b_idx, t_idx])[0]
            nearest = torch.argmin(
                (torch.arange(num_residues, device=template_coordinates.device)[:, None] - existing[None]).abs(), dim=-1
            )
            gather_idx = torch.gather(existing, 0, nearest)
            offset = torch.gather(centered_coordinates[b_idx, t_idx, :, 1], 0, gather_idx[:, None].expand(-1, 3))
            init[b_idx, t_idx] += offset.reshape(num_residues, 1, 3)
    return torch.where(missing.reshape(B, T, num_residues, 1, 1), init, centered_coordinates)


def _torsion_features(
    coordinates: Tensor,
    sequence: Tensor,
    atom_mask: Tensor,
    residue_index: Tensor | None = None,
    chain_index: Tensor | None = None,
    *,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    r"""Compute backbone and sidechain ``(cos, sin)`` torsion features and validity masks."""
    sequence = sequence.long().reshape_as(coordinates[..., 0, 0])
    atom_mask = atom_mask.bool()
    coordinates = project_model_coordinates(coordinates, atom_mask, feature="RFdiffusion torsion coordinates")

    def normalize(value: Tensor) -> Tensor:
        r"""Normalize vectors using a smoothed Euclidean norm."""
        return value / smoothed_vector_norm(value, eps=1e-8, keepdim=True, backend=backend)

    def angle_pair(left: Tensor, right: Tensor) -> Tensor:
        r"""Encode the planar angle between two direction vectors as ``(cos, sin)``."""
        left = normalize(left)
        right = normalize(right)
        cosine = torch.clamp((left * right).sum(dim=-1), -1, 1)
        sine = torch.sqrt(1 - cosine.square() + 1e-8)
        return torch.stack((cosine, sine), dim=-1)

    def dihedral_pair(a: Tensor, b: Tensor, c: Tensor, d: Tensor, valid: Tensor) -> Tensor:
        r"""Encode valid four-atom dihedral angles as ``(cos, sin)`` pairs."""
        # Four coincident atoms are an undefined torsion and give the identity rotation ``(1, 0)``,
        # the same value the trailing ``nan_to_num`` assigns to an absent side chain spelled ``nan``.
        # Do not backpropagate through absent atoms or undefined chemical torsions.
        points = torch.stack((a, b, c, d), dim=-2)
        points = torch.where(
            valid[..., None, None],
            points,
            points.new_tensor(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0))),
        )
        angle = dihedral_angle(*points.unbind(dim=-2), backend=backend)
        return torch.where(
            valid[..., None],
            torch.stack((angle.cos(), angle.sin()), dim=-1),
            angle.new_tensor((1.0, 0.0)),
        )

    translation = coordinates[..., 1, :]
    backbone_mask = atom_mask[..., :3].all(dim=-1)
    backbone_mask &= (
        torch.linalg.vector_norm(
            torch.cross(
                coordinates[..., 2, :] - coordinates[..., 1, :],
                coordinates[..., 0, :] - coordinates[..., 1, :],
                dim=-1,
            ),
            dim=-1,
        )
        > 0
    )
    frame_coordinates = torch.where(
        backbone_mask[..., None, None],
        coordinates[..., :3, :],
        coordinates.new_tensor(((-0.5272, 1.3593, 0.0), (0.0, 0.0, 0.0), (1.5233, 0.0, 0.0))),
    )
    rotation = rotation_from_two_vectors(
        frame_coordinates[..., 2, :] - frame_coordinates[..., 1, :],
        frame_coordinates[..., 0, :] - frame_coordinates[..., 1, :],
        backend=backend,
    )
    ideal_nitrogen = coordinates.new_tensor((-0.5272, 1.3593, 0.0))
    ideal_carbon = coordinates.new_tensor((1.5233, 0.0, 0.0))
    coordinates = torch.cat(
        (
            (torch.einsum("...ij,j->...i", rotation, ideal_nitrogen) + translation).unsqueeze(-2),
            translation.unsqueeze(-2),
            (torch.einsum("...ij,j->...i", rotation, ideal_carbon) + translation).unsqueeze(-2),
            coordinates[..., 3:, :],
        ),
        dim=-2,
    )
    atom_mask = atom_mask.clone()
    atom_mask[..., 0] &= backbone_mask
    atom_mask[..., 2] &= backbone_mask

    mask = torch.zeros_like(backbone_mask.unsqueeze(-1).expand(-1, -1, 10))
    features = torch.zeros_like(mask.unsqueeze(-1).expand(-1, -1, -1, 2), dtype=coordinates.dtype)
    features[:, 0, 1, 0] = 1
    features[:, -1, 0, 0] = 1
    if coordinates.shape[1] > 1:
        connected = backbone_mask[:, :-1] & backbone_mask[:, 1:]
        if residue_index is not None:
            connected &= residue_index[:, 1:] - residue_index[:, :-1] == 1
        if chain_index is not None:
            connected &= chain_index[:, 1:] == chain_index[:, :-1]
        mask[:, :-1, 0] = connected
        mask[:, 1:, 1] = connected
        features[:, :-1, 0] = dihedral_pair(
            coordinates[:, :-1, 1],
            coordinates[:, :-1, 2],
            coordinates[:, 1:, 0],
            coordinates[:, 1:, 1],
            connected,
        )
        features[:, 1:, 1] = dihedral_pair(
            coordinates[:, :-1, 2],
            coordinates[:, 1:, 0],
            coordinates[:, 1:, 1],
            coordinates[:, 1:, 2],
            connected,
        )
    psi_mask = backbone_mask & atom_mask[:, :, 3]
    mask[:, :, 2] = psi_mask
    features[:, :, 2] = torch.where(
        psi_mask[..., None],
        -dihedral_pair(
            coordinates[:, :, 0], coordinates[:, :, 1], coordinates[:, :, 2], coordinates[:, :, 3], psi_mask
        ),
        features.new_tensor((1.0, 0.0)),
    )

    for aa_idx, chi_defs in enumerate(_CHI_ATOM_NAMES):
        aa_positions = sequence == aa_idx
        atom_names = RFDIFFUSION_ATOM14_NAMES[aa_idx]
        for chi_idx, chi_atoms in enumerate(chi_defs):
            if chi_atoms is None:
                continue
            atom_indices = tuple(atom_names.index(atom_name) for atom_name in chi_atoms)
            chi_mask = aa_positions & atom_mask[:, :, atom_indices].all(dim=-1)
            a, b, c, d = (coordinates[:, :, atom_index] for atom_index in atom_indices)
            chi = dihedral_pair(a, b, c, d, chi_mask)
            features[:, :, 3 + chi_idx] = torch.where(aa_positions[..., None], chi, features[:, :, 3 + chi_idx])
            mask[:, :, 3 + chi_idx] |= chi_mask
    for aa_idx, chi_idx, atom_indices in (
        (_atom14_residue_row("CYS"), 1, (1, 4, 5, 18)),
        (_atom14_residue_row("HIS"), 2, (7, 8, 19, 9)),
        (_atom14_residue_row("PRO"), 2, (4, 5, 6, 19)),
        (_atom14_residue_row("SER"), 1, (1, 4, 5, 15)),
        (_atom14_residue_row("THR"), 1, (1, 4, 5, 15)),
        (_atom14_residue_row("TYR"), 2, (8, 10, 11, 22)),
    ):
        aa_positions = sequence == aa_idx
        chi_mask = aa_positions & atom_mask[:, :, atom_indices].all(dim=-1)
        a, b, c, d = (coordinates[:, :, atom_index] for atom_index in atom_indices)
        chi = dihedral_pair(a, b, c, d, chi_mask)
        features[:, :, 3 + chi_idx] = torch.where(aa_positions[..., None], chi, features[:, :, 3 + chi_idx])
        mask[:, :, 3 + chi_idx] |= chi_mask

    _, _, reference_coordinates = _RF_ATOM14_KINEMATICS
    reference_coordinates = reference_coordinates.to(device=coordinates.device, dtype=coordinates.dtype)
    reference_nc = 0.5 * (reference_coordinates[:, 0, :3] + reference_coordinates[:, 2, :3])
    reference_ca = reference_coordinates[:, 1, :3]
    reference_cb = reference_coordinates[:, 4, :3]
    reference_cg = reference_coordinates[:, 5, :3]
    reference_cb_bend = angle_pair(reference_cb - reference_ca, reference_nc - reference_ca)
    reference_nc_projection = reference_coordinates[:, 2, :3] - reference_coordinates[:, 0, :3]
    reference_nc_projection = reference_nc_projection - (
        (reference_nc_projection * reference_nc).sum(dim=-1, keepdim=True)
        / reference_nc.square().sum(dim=-1, keepdim=True)
        * reference_nc
    )
    reference_cb_twist = angle_pair(reference_cb - reference_ca, reference_nc_projection)
    reference_cg_bend = angle_pair(reference_cg, reference_coordinates.new_tensor((-1.0, 0.0, 0.0)))

    nc = 0.5 * (coordinates[:, :, 0] + coordinates[:, :, 2])
    ca = coordinates[:, :, 1]
    cb = coordinates[:, :, 4]
    cb_bend = angle_pair(cb - ca, nc - ca)
    nc_axis = nc - ca
    nc_projection = coordinates[:, :, 2] - coordinates[:, :, 0]
    nc_projection = nc_projection - (
        (nc_projection * nc_axis).sum(dim=-1, keepdim=True)
        / nc_axis.square().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        * nc_axis
    )
    cb_twist = angle_pair(cb - ca, nc_projection)
    cg_bend = angle_pair(coordinates[:, :, 5] - cb, ca - cb)
    for index, (observed, reference) in enumerate(
        (
            (cb_bend, reference_cb_bend),
            (cb_twist, reference_cb_twist),
            (cg_bend, reference_cg_bend),
        ),
        start=7,
    ):
        expected = reference[sequence]
        features[:, :, index] = torch.stack(
            (
                (observed * expected).sum(dim=-1),
                observed[..., 0] * expected[..., 1] - observed[..., 1] * expected[..., 0],
            ),
            dim=-1,
        )

    glycine = _atom14_residue_row("GLY")
    mask[:, :, 7] = (sequence != glycine) & atom_mask[:, :, (0, 1, 2, 4)].all(dim=-1)
    mask[:, :, 8] = mask[:, :, 7]
    mask[:, :, 9] = (
        (sequence != glycine)
        & (sequence != _atom14_residue_row("ALA"))
        & (sequence != _atom14_residue_row("UNK"))
        & (sequence != _MASK_ATOM14_ROW)
        & atom_mask[:, :, (1, 4, 5)].all(dim=-1)
    )
    features = torch.cat(
        (
            features[..., :7, :],
            torch.where(
                mask[..., 7:, None],
                features[..., 7:, :],
                features.new_tensor((1.0, 0.0)),
            ),
        ),
        dim=-2,
    )
    features = torch.stack(
        (
            torch.nan_to_num(features[..., 0], nan=1.0),
            torch.nan_to_num(features[..., 1], nan=0.0),
        ),
        dim=-1,
    )
    return features, mask


def _template_torsion_features(
    template_coordinates: Tensor,
    sequence: Tensor,
    atom_mask: Tensor,
    residue_index: Tensor | None = None,
    chain_index: Tensor | None = None,
    *,
    backend: str = "auto",
) -> Tensor:
    r"""Build flattened template torsion features and validity masks across templates."""
    batch_size, num_templates = template_coordinates.shape[:2]
    flat_sequence = flatten_batch(sequence) if sequence.ndim == 3 else repeat_batch(sequence, num_templates)
    alpha, alpha_mask = _torsion_features(
        flatten_batch(template_coordinates),
        flat_sequence,
        flatten_batch(atom_mask),
        None if residue_index is None else repeat_batch(residue_index, num_templates),
        None if chain_index is None else repeat_batch(chain_index, num_templates),
        backend=backend,
    )
    alpha = alpha.unflatten(0, (batch_size, num_templates))
    alpha_mask = alpha_mask.unflatten(0, (batch_size, num_templates)).unsqueeze(-1).to(dtype=alpha.dtype)
    return torch.cat((alpha, alpha_mask), dim=-1).flatten(-2)


def _rotation_about_axis(angs: Tensor, axis: Tensor) -> Tensor:
    r"""Build homogeneous Rodrigues rotation matrices from raw ``(cos, sin)`` pairs and rotation axes."""
    pair = torch.where(angs.abs().amax(dim=-1, keepdim=True) != 0, angs, angs.new_tensor((1.0, 0.0)))
    pair = pair / pair.detach().abs().amax(dim=-1, keepdim=True)
    pair = pair / torch.linalg.vector_norm(pair, dim=-1, keepdim=True)
    axis_present = axis.abs().amax(dim=-1, keepdim=True) != 0
    unit_axis = torch.where(axis_present, axis, axis.new_tensor((1.0, 0.0, 0.0)))
    unit_axis = unit_axis / unit_axis.detach().abs().amax(dim=-1, keepdim=True)
    unit_axis = unit_axis / torch.linalg.vector_norm(unit_axis, dim=-1, keepdim=True)
    pair = torch.where(axis_present, pair, pair.new_tensor((1.0, 0.0)))
    cos_theta, sin_theta = pair.unbind(dim=-1)
    u0, u1, u2 = unit_axis.unbind(dim=-1)

    batch_size, num_residues = angs.shape[:2]
    rotations = torch.eye(4, device=angs.device, dtype=angs.dtype).repeat(batch_size, num_residues, 1, 1)
    one_minus_cos = 1 - cos_theta
    rotations[:, :, 0, 0] = cos_theta + u0 * u0 * one_minus_cos
    rotations[:, :, 0, 1] = u0 * u1 * one_minus_cos - u2 * sin_theta
    rotations[:, :, 0, 2] = u0 * u2 * one_minus_cos + u1 * sin_theta
    rotations[:, :, 1, 0] = u0 * u1 * one_minus_cos + u2 * sin_theta
    rotations[:, :, 1, 1] = cos_theta + u1 * u1 * one_minus_cos
    rotations[:, :, 1, 2] = u1 * u2 * one_minus_cos - u0 * sin_theta
    rotations[:, :, 2, 0] = u0 * u2 * one_minus_cos - u1 * sin_theta
    rotations[:, :, 2, 1] = u1 * u2 * one_minus_cos + u0 * sin_theta
    rotations[:, :, 2, 2] = cos_theta + u2 * u2 * one_minus_cos
    return rotations


def _atom14_residue_row(residue_name: str) -> int:
    r"""Look up the geometry row for one residue name."""
    return RFDIFFUSION_RESIDUE_TYPE_INDEX.get(residue_name.upper(), _UNKNOWN_ATOM14_ROW)


def _atom14_residue_rows(classes: Tensor) -> Tensor:
    r"""Map canonical classes to the atom14 geometry tables, using the unknown row for unlisted classes."""
    return _ATOM14_ROWS_BY_TOKEN.to(classes.device)[classes]


def _build_rfdiffusion_atom14_kinematics(*, backend: str = "auto") -> tuple[Tensor, Tensor, Tensor]:
    r"""Build CPU lookup tables mapping ideal RFdiffusion atom14 coordinates onto rigid-group frames."""
    num_residue_types = len(RFDIFFUSION_RESIDUE_TYPES)
    frame_indices = torch.zeros((num_residue_types, 14), dtype=torch.long, device="cpu")
    base_frame_coordinates = torch.ones((num_residue_types, 14, 4), dtype=torch.float32, device="cpu")
    base_frame_transforms = torch.eye(4, dtype=torch.float32, device="cpu").repeat(num_residue_types, 7, 1, 1)

    for residue_index, ideal_coordinates in enumerate(_RF_IDEAL_ATOM14_COORDINATES):
        atom_names = RFDIFFUSION_ATOM14_NAMES[residue_index]
        for atom_name, frame_index, position in ideal_coordinates:
            atom_index = atom_names.index(atom_name)
            frame_indices[residue_index, atom_index] = frame_index
            base_frame_coordinates[residue_index, atom_index, :3] = base_frame_coordinates.new_tensor(position)

        nitrogen = base_frame_coordinates[residue_index, atom_names.index("N"), :3]
        alpha_carbon = base_frame_coordinates[residue_index, atom_names.index("CA"), :3]
        carbon = base_frame_coordinates[residue_index, atom_names.index("C"), :3]
        base_frame_transforms[residue_index, 1, :3, :3] = rotation_from_two_vectors(
            nitrogen - alpha_carbon, base_frame_coordinates.new_tensor((1.0, 0.0, 0.0)), eps=0, backend=backend
        )
        base_frame_transforms[residue_index, 1, :3, 3] = nitrogen
        base_frame_transforms[residue_index, 2, :3, :3] = rotation_from_two_vectors(
            carbon - alpha_carbon, alpha_carbon - nitrogen, eps=0, backend=backend
        )
        base_frame_transforms[residue_index, 2, :3, 3] = carbon

        for chi_index, chi_atoms in enumerate(_CHI_ATOM_NAMES[residue_index]):
            if chi_atoms is None:
                continue
            atom_indices = tuple(atom_names.index(atom_name) for atom_name in chi_atoms[:3])
            first, second, third = (base_frame_coordinates[residue_index, index, :3] for index in atom_indices)
            if chi_index == 0:
                rotation = rotation_from_two_vectors(third - second, first - second, eps=0, backend=backend)
            else:
                rotation = rotation_from_two_vectors(
                    third, base_frame_coordinates.new_tensor((-1.0, 0.0, 0.0)), eps=0, backend=backend
                )
            base_frame_transforms[residue_index, 3 + chi_index, :3, :3] = rotation
            base_frame_transforms[residue_index, 3 + chi_index, :3, 3] = third

    # These released protonation/ring-closure torsions do not add atom14 sites,
    # but their frames remain observable in the reconstruction return value.
    for residue_name, chi_index, frame_atoms, special_case in (
        ("CYS", 1, ("CA", "CB", "SG"), False),
        ("PRO", 2, ("CB", "CG", "CD"), False),
        ("SER", 1, ("CA", "CB", "OG"), False),
        ("THR", 1, ("CA", "CB", "OG1"), False),
        ("TYR", 2, ("CE1", "CZ", "OH"), True),
    ):
        residue_index = RFDIFFUSION_RESIDUE_TYPE_INDEX[residue_name]
        atom_names = RFDIFFUSION_ATOM14_NAMES[residue_index]
        residue_coordinates = base_frame_coordinates[residue_index]
        first, second, third = (residue_coordinates[atom_names.index(atom_name), :3] for atom_name in frame_atoms)
        if special_case:
            rotation = rotation_from_two_vectors(third - second, first - second, eps=0, backend=backend)
        else:
            rotation = rotation_from_two_vectors(
                third, residue_coordinates.new_tensor((-1.0, 0.0, 0.0)), eps=0, backend=backend
            )
        base_frame_transforms[residue_index, 3 + chi_index, :3, :3] = rotation
        base_frame_transforms[residue_index, 3 + chi_index, :3, 3] = third

    # HIS group 6 follows the released protonation pseudo-torsion. HE1 is not
    # an atom14 output, but its ideal point defines the frame used by ND1/NE2.
    histidine_index = RFDIFFUSION_RESIDUE_TYPE_INDEX["HIS"]
    histidine_atoms = RFDIFFUSION_ATOM14_NAMES[histidine_index]
    histidine_coordinates = base_frame_coordinates[histidine_index]
    cd2 = histidine_coordinates[histidine_atoms.index("CD2"), :3]
    ce1 = histidine_coordinates[histidine_atoms.index("CE1"), :3]
    he1 = histidine_coordinates.new_tensor((2.8542, 1.5693, 0.0))
    base_frame_transforms[histidine_index, 5, :3, :3] = rotation_from_two_vectors(
        he1 - ce1, cd2 - ce1, eps=0, backend=backend
    )
    base_frame_transforms[histidine_index, 5, :3, 3] = he1
    return frame_indices, base_frame_transforms, base_frame_coordinates


_RF_ATOM14_KINEMATICS = _build_rfdiffusion_atom14_kinematics(backend="eager")


def _normalize_rfdiffusion_input(input: RfDiffusionInput, *, dtype: torch.dtype) -> RfDiffusionInput:
    r"""Lower declared coordinates and features without reinterpreting bindings."""
    with batch_model_validation():
        return _normalize_rfdiffusion_input_impl(input, dtype=dtype)


def _normalize_rfdiffusion_input_impl(input: RfDiffusionInput, *, dtype: torch.dtype) -> RfDiffusionInput:
    result = cast(RfDiffusionInput, cast(TensorClass, input).clone(recurse=False))
    result.noisy_coordinates = project_model_coordinates(
        input.noisy_coordinates,
        input.noisy_coordinate_mask,
        dtype=dtype,
        feature="RFdiffusion noisy coordinates",
    )
    for name in (
        "residue_type_features",
        "secondary_structure",
        "block_adjacency",
        "symmetry_rotation",
        "symmetry_radial_axis",
    ):
        value = getattr(input, name)
        setattr(
            result,
            name,
            project_model_features(
                value,
                torch.ones_like(value, dtype=torch.bool),
                dtype=dtype,
                feature=f"RFdiffusion {name}",
            ),
        )
    potential = cast(RfDiffusionPotentialInput, cast(TensorClass, input.potentials).clone(recurse=False))
    potential.point_local_coordinates = project_model_coordinates(
        potential.point_local_coordinates,
        potential.point_atom_index < 0,
        dtype=dtype,
        feature="RFdiffusion external potential points",
    )
    for name in (
        "coordination_center",
        "coordination_scale",
        "coordination_weight",
        "radius_threshold",
        "radius_weight",
        "substrate_parameters",
    ):
        value = getattr(potential, name)
        setattr(
            potential,
            name,
            project_model_features(
                value,
                torch.ones_like(value, dtype=torch.bool),
                dtype=dtype,
                feature=f"RFdiffusion potential {name}",
            ),
        )
    result.potentials = potential
    return result


class _RfDiffusionStructureUpdateOutput(NamedTuple):
    r"""Updated backbone frames, node state, and torsion pairs from one structure-update block."""

    rotations: Tensor
    translations: Tensor
    state: Tensor
    torsion_angles: Tensor


class _RfDiffusionTrunkBlockOutput(NamedTuple):
    r"""Updated MSA, pair, frame, state, and torsion tensors from one RoseTTAFold iteration block."""

    msa: Tensor
    pair: Tensor
    rotations: Tensor
    translations: Tensor
    state: Tensor
    torsion_angles: Tensor


class RfDiffusionTrunkOutput(NamedTuple):
    r"""Representations and per-block frame and torsion trajectories from the RoseTTAFold trunk."""

    msa: Tensor
    pair: Tensor
    rotation_trajectory: Tensor
    translation_trajectory: Tensor
    torsion_trajectory: Tensor
    state: Tensor


class _RfDiffusionGeometryLogits(NamedTuple):
    r"""Channel-first pairwise distance and orientation bin logits."""

    distance_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor


class _RfDiffusionDenoiserOutput(NamedTuple):
    r"""Representations, coordinates, logits, and trajectories produced by ``RfDiffusionDenoiser``."""

    single: Tensor
    pair: Tensor
    backbone_coordinates: Tensor
    state: Tensor
    torsion_angles: Tensor
    sequence_logits: Tensor
    plddt_fraction: Tensor
    geometry_logits: _RfDiffusionGeometryLogits
    plddt_logits: Tensor
    resolved_log_odds: Tensor
    backbone_trajectory: Tensor
    torsion_trajectory: Tensor


@tensorclass
class RfDiffusionPotentialInput:
    r"""Numeric geometric-potential program over RFdiffusion atom14 points."""

    point_atom_index: Tensor
    point_local_coordinates: Tensor
    frame_atom_index: Tensor
    coordination_point_index: Tensor
    coordination_ptr: Tensor
    coordination_center: Tensor
    coordination_scale: Tensor
    coordination_weight: Tensor
    radius_point_index: Tensor
    radius_ptr: Tensor
    radius_threshold: Tensor
    radius_weight: Tensor
    substrate_point_index: Tensor
    substrate_ptr: Tensor
    substrate_parameters: Tensor
    substrate_nearest_only: Tensor


@tensorclass
class RfDiffusionInput:
    r"""
    Input tensors for RFdiffusion.

    ``B`` is batch size, ``N`` is residue count, ``U`` is symmetry unit count, and ``R`` is residues per
    symmetry unit. The processor prepares ``B=1``.

    Attributes:
        noisy_coordinates: Atom14 input coordinates with shape ``(B, N, 14, 3)`` in source-frame angstroms.
        noisy_coordinate_mask: Available atom14 coordinates with shape ``(B, N, 14)``.
        residue_type_features: One-hot residue features with shape ``(B, N, len(TOKENS))`` in canonical token order.
            Positions with hidden identities use ``<mask>``.
        residue_index: Residue sequence indices with shape ``(B, N)``.
        chain_index: Chain indices with shape ``(B, N)``.
        motif_mask: Fixed structure positions with shape ``(B, N)``.
        sequence_visible_mask: Visible sequence identities with shape ``(B, N)``.
        hotspot_mask: Hotspot positions with shape ``(B, N)``.
        cyclic_mask: Cyclic-chain residue mask with shape ``(B, N)``.
        secondary_structure: Secondary-structure features with shape ``(B, N, 4)``.
        block_adjacency: Block adjacency features with shape ``(B, N, N, 3)``.
        timestep: Diffusion timesteps with shape ``(B,)``.
        symmetry_residue_index: Residue rows by symmetry unit with shape ``(U, R)``.
        symmetry_rotation: Symmetry rotations with shape ``(U, 3, 3)``.
        symmetry_radial_axis: Symmetry radial axes with shape ``(U, 3)``.
        symmetry_radial_mask: Radial axis mask with shape ``(U,)``.
        potentials: Prepared geometric-potential tensors.
    """

    noisy_coordinates: Tensor
    noisy_coordinate_mask: Tensor
    residue_type_features: Tensor
    residue_index: Tensor
    chain_index: Tensor
    motif_mask: Tensor
    sequence_visible_mask: Tensor
    hotspot_mask: Tensor
    cyclic_mask: Tensor
    secondary_structure: Tensor
    block_adjacency: Tensor
    timestep: Tensor
    symmetry_residue_index: Tensor
    symmetry_rotation: Tensor
    symmetry_radial_axis: Tensor
    symmetry_radial_mask: Tensor
    potentials: RfDiffusionPotentialInput


class RfDiffusionOutput(TensorCollection):
    r"""
    Predictions from one RFdiffusion denoising pass.

    The output includes intermediate representations.

    ``B`` is batch size, ``N`` is residue count, and ``T`` is the number of
    structure-update blocks.

    Attributes:
        single: Per-residue representation with shape ``(B, N, C_single)``.
        pair: Pair representation with shape ``(B, N, N, C_pair)``.
        backbone_coordinates: Predicted ``(N, CA, C)`` coordinates with shape
            ``(B, N, 3, 3)`` in angstroms.
        state: Final structure-state representation with shape ``(B, N, C_state)``.
        torsion_angles: Ten raw ``(cos, sin)`` torsion pairs with shape
            ``(B, N, 10, 2)``.
        sequence_logits: Per-residue logits with shape ``(B, N, len(TOKENS))`` in canonical token order.
            Classes outside the 20 standard amino acids and ``X`` have logit ``-inf``.
        plddt_fraction: Expected per-residue pLDDT fraction with shape ``(B, N)``
            on the 0--1 scale.
        distance_logits: Pairwise distance-bin logits with shape
            ``(B, N, N, D_distance)``.
        omega_logits: Pairwise omega-bin logits with shape
            ``(B, N, N, D_omega)``.
        theta_logits: Pairwise theta-bin logits with shape
            ``(B, N, N, D_theta)``.
        phi_logits: Pairwise phi-bin logits with shape ``(B, N, N, D_phi)``.
        plddt_logits: Per-residue pLDDT-bin logits with shape ``(B, N, D_plddt)``.
        resolved_log_odds: Per-residue experimentally-resolved log-odds with
            shape ``(B, N)``.
        backbone_trajectory: Backbone coordinates with shape
            ``(T, B, N, 3, 3)`` in angstroms.
        torsion_trajectory: Torsion pairs with shape ``(T, B, N, 10, 2)``.
    """

    single: Tensor
    pair: Tensor
    backbone_coordinates: Tensor
    state: Tensor
    torsion_angles: Tensor
    sequence_logits: Tensor
    plddt_fraction: Tensor
    distance_logits: Tensor
    omega_logits: Tensor
    theta_logits: Tensor
    phi_logits: Tensor
    plddt_logits: Tensor
    resolved_log_odds: Tensor
    backbone_trajectory: Tensor
    torsion_trajectory: Tensor


class RfDiffusionTrajectory(TensorCollection):
    r"""
    One RFdiffusion reverse-sampling trajectory.

    Attributes:
        timesteps: Descending diffusion timesteps with shape ``(S,)``.
        plddt_fraction: Per-step, per-residue pLDDT fractions with shape ``(S, L)``.
        predicted_clean_coordinates: Predicted-clean ``pX0`` atom coordinates with
            shape ``(S, L, A, 3)`` in angstroms.
        next_step_coordinates: Next-step ``Xt-1`` atom coordinates with shape
            ``(S, L, A, 3)`` in angstroms.
    """

    timesteps: Tensor
    plddt_fraction: Tensor
    predicted_clean_coordinates: Tensor
    next_step_coordinates: Tensor


if TYPE_CHECKING:
    _OptionalRfDiffusionTrajectory: TypeAlias = RfDiffusionTrajectory | None
else:
    _OptionalRfDiffusionTrajectory = NotRequired[RfDiffusionTrajectory]


class RfDiffusionSamplingOutput(TensorCollection):
    r"""
    Predictions from one RFdiffusion sampling call.

    ``N`` is residue count.

    Attributes:
        coordinates: Final atom14 coordinates with shape ``(N, 14, 3)`` in source-frame angstroms.
        plddt_fraction: Per-residue pLDDT fractions with shape ``(N,)`` on the 0--1 scale.
        trajectory: Reverse-sampling trajectory, present when ``return_trajectory=True``.
    """

    coordinates: Tensor
    plddt_fraction: Tensor
    trajectory: _OptionalRfDiffusionTrajectory
