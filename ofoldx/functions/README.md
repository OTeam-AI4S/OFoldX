# Functions

`ofoldx.functions` provides stateless tensor functions, geometry and residue helpers, losses, potentials, training-free guidance, and backend-dispatched operators for biomolecular models.
Stateful `torch.nn.Module` components live in [`ofoldx.modules`](../modules/README.md).

## Usage

Import shared tensor helpers directly:

```python
import torch
from ofoldx.functions import pairwise_distance

coordinates = torch.randn(4, 3)
print(pairwise_distance(coordinates).shape)  # torch.Size([4, 4])
```

Operator functions can select a backend explicitly:

```python
import torch
from ofoldx.functions import weighted_mean

values = torch.randn(2, 4)
weights = torch.rand(2, 4)
print(weighted_mean(values, weights).shape)  # torch.Size([2])
```

## Scope

Tensor operations take explicit inputs and weights. Use a [Processor](../models/README.md) to prepare model inputs and [modules](../modules/README.md) for learned parameters, initialization, compilation and sampling state.
Graph operations use MultiMolecule. OFoldX supplies fixed-width masked neighborhoods and dense or nested tensor gathers.

## Backend Selection

Operator functions resolve `backend="auto"` against their supported implementations, including eager PyTorch and optional [OOps](https://github.com/OTeam-AI4S/OOps) kernels.
The cross-entropy operator accepts integer labels and forwards `label_smoothing` to the selected provider.

## Related Modules

- [Modules](../modules/README.md): shared `torch.nn.Module` components.
- [Models](../models/README.md): complete architectures and scientific workflows.
- [Metrics](../metrics/README.md): independent score formulas and confidence reductions.
