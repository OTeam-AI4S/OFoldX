# Modules

`ofoldx.modules` provides reusable `torch.nn.Module` components for biomolecular models.
It includes attention, Evoformer and Pairformer blocks, atom encoders, confidence heads, coordinate denoisers, diffusion modules, equivariant layers, and scaffold potentials.
Pure tensor functions, geometry, losses, guidance helpers, and operator backends live in [`ofoldx.functions`](../functions/README.md).

Generic mathematical primitives may stay in `ofoldx.modules` even when one model currently consumes them (for example MoE and GVP). Model-series-specific structures belong in the corresponding model package.

`ofoldx.errors` is treated as a cross-layer error protocol and may be used by shared modules for argument validation. Operators whose kernels are pure standard PyTorch (for example GVP activations or the standard softmax used in guidance importance weighting) remain backend-neutral.

## Usage

Apply a shared normalization layer with the native PyTorch backend:

```python
import torch
from ofoldx.modules.normalization import LayerNorm

layer = LayerNorm(8, backend="eager")
input = torch.randn(2, 8)
output = layer(input)
print(output.shape)  # torch.Size([2, 8])
```

Use `backend="auto"` to let each operator select an available implementation.

## Available Components

| Components                                                         | Use                                                                      |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| `attention`, `transformer`, `msa`, `pair`                          | Attention, sequence alignment features, and pair-representation updates  |
| `evoformer`, `pairformer`                                          | Representation-refinement architectures                                  |
| `atom`                                                             | Atom encoders, local atom windows, and token/atom transfer               |
| `se3`                                                              | Equivariant SE(3) graph transformer stacks                               |
| `dropout`                                                          | Structured and axial dropout modules                                     |
| `head`                                                             | Learned distogram and confidence predictions                             |
| `denoiser`, `diffusion`                                            | Coordinate denoising, EDM sampling, conditioning, and schedulers         |
| `embedding`                                                        | Positional, contact, radial, Fourier, and normalized feature projections |
| `equivariant`                                                      | Equivariant tensor-product and graph-convolution modules                 |
| `feedforward`, `gvp`, `mpnn`, `moe`, `transition`, `adaptive_norm` | Feed-forward, GVP, MPNN, mixture-of-experts, and transition modules      |
| `normalization`                                                    | Backend-aware normalization                                              |
| `init`, `compilation`                                              | In-place weight initialization and module compilation                    |
| `guidance`                                                         | Training-free guidance potential modules                                 |

## Backend Selection

Use `backend="auto"` for automatic selection, or request a provider such as `"eager"` or `"oops"`.
`model.set_backend("eager")` changes the backend of a loaded model.

## Compilation

Use PyTorch's `Module.compile` on a model or a repeatedly called neural-network component:

```python
model.compile()
```

For coordinate-generation models, the denoiser can be compiled separately:

| Family                                  | Denoiser                                  |
| --------------------------------------- | ----------------------------------------- |
| AlphaFold3, Protenix, ODesign, PXDesign | `model.coordinate_denoiser`               |
| Boltz1, Boltz2, BoltzGen                | `model.coordinate_diffusion.denoiser`     |
| ESMFold2                                | `model.diffusion_structure_head.denoiser` |
| RFdiffusion                             | `model.denoiser`                          |

## Related Modules

- [Functions](../functions/README.md): shared tensor functions, geometry, losses, guidance, and operator dispatch.
- [Models](../models/README.md): complete architectures and scientific workflows.
- [Metrics](../metrics/README.md): independent score formulas and confidence reductions.
