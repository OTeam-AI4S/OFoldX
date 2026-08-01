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

r"""Backend-dispatched pair validity mask builders."""

from __future__ import annotations

from typing import cast

from danling.tensors import NestedTensor
from torch import Tensor

from .oops import OOpsUnsupportedError, oops_kernel
from .resolve import resolve_tensor_backend

_oops_pair_mask_from_token_mask = oops_kernel("pair_mask_from_token_mask")
_oops_pair_mask_from_msa_mask = oops_kernel("pair_mask_from_msa_mask")


def pair_mask_from_token_mask(token_mask: Tensor | NestedTensor, *, backend: str = "auto") -> Tensor | NestedTensor:
    r"""
    Build a pair-validity mask by taking the outer conjunction of a token mask.

    A token pair ``(i, j)`` is valid only when both token ``i`` and token ``j`` are valid, so the
    result is ``token_mask[..., :, None] & token_mask[..., None, :]``.

    Args:
        token_mask: ``[..., N_token]`` token-validity mask or nested ``(N_i,)`` elements.
            Nonzero values are valid.
        backend: Operator provider.

    Returns:
        ``[..., N_token, N_token]`` boolean pair-validity mask.
    """
    if not isinstance(token_mask, NestedTensor):
        if token_mask.dim() < 1:
            raise ValueError("token_mask must have at least one dimension")
        tokens = token_mask.bool()
        return tokens.unsqueeze(-1) & tokens.unsqueeze(-2)
    if token_mask.dim() != 2:
        raise ValueError("nested token_mask elements must have shape (N_i,)")
    provider = resolve_tensor_backend(
        backend,
        tensors=(token_mask,),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_pair_mask_from_token_mask,
    )
    if provider == "oops":
        try:
            return cast(NestedTensor, _oops_pair_mask_from_token_mask(token_mask))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    return _nested_pair_mask(token_mask.bool(), token_mask)


def pair_mask_from_msa_mask(msa_mask: Tensor | NestedTensor, *, backend: str = "auto") -> Tensor | NestedTensor:
    r"""
    Build a token-pair mask from an MSA mask, keeping tokens with any valid MSA row.

    Args:
        msa_mask: ``[..., N_msa, N_token]`` MSA-validity mask or nested ``(M_i, N_i)`` elements.
            Nonzero values are valid.
        backend: Operator provider.

    Returns:
        ``[..., N_token, N_token]`` boolean pair-validity mask for tokens with at least one valid
            MSA row.
    """
    if not isinstance(msa_mask, NestedTensor):
        if msa_mask.dim() < 2:
            raise ValueError("msa_mask must have at least two dimensions")
        return pair_mask_from_token_mask(msa_mask.bool().any(dim=-2), backend=backend)
    if msa_mask.dim() != 3:
        raise ValueError("nested msa_mask elements must have shape (M_i, N_i)")
    provider = resolve_tensor_backend(
        backend,
        tensors=(msa_mask,),
        supported=("oops", "eager"),
        public_default="eager",
        oops=_oops_pair_mask_from_msa_mask,
    )
    if provider == "oops":
        try:
            return cast(NestedTensor, _oops_pair_mask_from_msa_mask(msa_mask))
        except OOpsUnsupportedError:
            if backend != "auto":
                raise
    tokens = msa_mask.bool().any(dim=1 if msa_mask.batch_first else 0)
    return _nested_pair_mask(tokens, msa_mask)


def _nested_pair_mask(tokens: Tensor, reference: NestedTensor) -> NestedTensor:
    # Reducing a ragged MSA depth can leave dense (batch, tokens) values.
    if isinstance(tokens, NestedTensor) and tokens.ragged_dims:
        rows = tokens if tokens.batch_first else tokens.transpose(0, 1)
        pairs = rows.unsqueeze(-1) & rows.unsqueeze(-2)
        return pairs if reference.batch_first else pairs.transpose(0, 1)
    values = tokens.values() if isinstance(tokens, NestedTensor) else tokens
    pairs = values.unsqueeze(-1) & values.unsqueeze(-2)
    return reference.packed_with_square_lengths(pairs.flatten(), reference.element_sizes()[:, -1])
