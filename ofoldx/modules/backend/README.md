# Operator Backends

`ofoldx.functions.backend` provides the backend-dispatched operator functions and `ofoldx.modules.backend` provides their backend-aware `torch.nn.Module` wrappers, connecting OFoldX's shared operators to PyTorch and optional accelerated implementations.
Models and pipelines accept a backend request; each operator resolves it against its own supported implementations.

## Usage

A shared layer can select its backend directly:

```python
import torch
from ofoldx.modules.backend import LayerNorm

layer = LayerNorm(8, backend="auto")
values = torch.randn(2, 8)
output = layer(values)
print(output.shape)
```

On CPU, automatic tensor dispatch uses the operator's PyTorch default.

## Backend Requests

| Request     | Selection                                                                                             |
| ----------- | ----------------------------------------------------------------------------------------------------- |
| `auto`      | The first installed implementation in the operator's preference order, subject to its tensor dispatch |
| `eager`     | The operator's PyTorch implementation                                                                 |
| `sdpa`      | PyTorch scaled dot-product attention where the operator exposes it                                    |
| `oops`      | The corresponding [OOps](https://github.com/OTeam-AI4S/OOps) operator where implemented               |
| `cueq`      | A supported cuEquivariance implementation                                                             |
| `apex`      | A supported Apex implementation                                                                       |
| `deepspeed` | A supported DeepSpeed implementation                                                                  |

`auto` skips unavailable providers, uses `eager` when supported during `torch.func` transforms or forward AD, and falls back on `OOpsUnsupportedError`. Other provider errors propagate.
The public OOps release implements every optimized operator used here except CPU CSR reductions; `auto` combines available OOps operators with PyTorch fallbacks.
For NestedTensor MSAs with both sequence and residue dimensions ragged, the pair-weighted average fallback supports eager execution but not fullgraph compilation.

An explicit `oops` request requires the OOps export for any operator that implements that backend. If the export
is unavailable, the call raises `oops_operator_unavailable`. If an operator has no implementation for a requested
public provider, it uses its public default. A model-wide request therefore allows different operators to resolve
to different implementations according to their support.

Install the optional OOps dependency with `pip install "ofoldx[oops]"`.

## Equivariant Operators

SE(3)-equivariant graph models share the backend-aware basis, harmonic, Clebsch-Gordan, tensor-product, CSR reduction, and weighted tensor-product operators:

```python
import torch
from ofoldx.modules.backend import Se3Basis, WeightedTensorProduct

basis = Se3Basis(max_degree=2, fully_fused=True)(torch.randn(4, 3))
features = torch.randn(4, 3, 9)
weights = torch.randn(4, 5, 3 * basis["fully_fused"].shape[-2])
output = WeightedTensorProduct()(features, basis["fully_fused"], weights)
print(output.shape)
```

`tensor_product` couples two blocks along one `uvw`, `uvu`, `uvv`, `uuw`, `uuu`, or `uvuv` path; `clebsch_gordan` accepts inversion parities. These operators evaluate in a generalized eager path on CPU and `float64` inputs and use the OOps implementation when requested and available.
OOps provides public `spherical_harmonics`, `se3_basis`, `clebsch_gordan`, and tensor-product operators; explicit `backend="oops"` works for all of them on CPU and `float64` as well. CSR reductions (`segment_sum_csr`, `segment_softmax_csr`, and `weighted_tensor_product_csr_sum`) require CUDA and keep the eager fallback on CPU.

## Related Modules

- [Modules](../README.md): shared neural-network mathematics and compilation regions.
- [Pipelines](../../pipelines/README.md): workflow placement and backend selection.
- [Models](../../models/README.md): scientific architectures and converted repositories.
- [OOps](https://github.com/OTeam-AI4S/OOps): the independent optimized operator package.
