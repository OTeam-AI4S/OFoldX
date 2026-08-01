---
pretty_name: OFoldX Isotropic Gaussian on SO(3)
task_categories:
  - other
tags:
  - ofoldx
  - reference-data
  - rotations
  - numerical-methods
  - safetensors
---

# OFoldX IGSO(3)

This dataset tabulates the isotropic Gaussian distribution on the group of three-dimensional rotations, SO(3).
It lets OFoldX look up a cumulative probability or a score at a given noise level and rotation angle without evaluating a series for every query.

## Dataset Details

The dataset contains one file, `igso3.safetensors`, with five tensors.
Each row of the two-dimensional tables corresponds to one noise scale. Each column corresponds to one rotation angle in radians.
The table has no train, validation, or test split.

### Dataset Specification

| Property        | Value                                              |
| --------------- | -------------------------------------------------- |
| Noise levels    | 500 logarithmically spaced values of σ             |
| Rotation angles | 1,000 equally spaced values of ω in (0, π] radians |
| Storage         | Five `float32` tensors in one Safetensors file     |
| File size       | 4,008,400 bytes                                    |

### Links

- **Dataset**: [oteam/igso3](https://huggingface.co/datasets/oteam/igso3)
- **Code**: [ofoldx.reference.igso3](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/reference/igso3)
- **Mathematical definition**: [IGSO(3) density expansion](https://github.com/OTeam-AI4S/OFoldX/blob/main/ofoldx/functions/diffusion/igso3.py)

## Usage

### Direct Use

What is the probability of a rotation through at most 90° at the largest noise scale?
Read the last row at column 499, where the angle is π/2.

```python
from ofoldx.reference.igso3 import load_igso3_table

table = load_igso3_table()
row, column = -1, 499
print(table["discrete_sigma"][row].item())
print(table["discrete_omega"][column].item())
print(table["cdf"][row, column].item())
```

In the [published snapshot](https://huggingface.co/datasets/oteam/igso3/tree/cae21892b5fd73309fcb0e6b307181cb34738d7f), this entry is approximately 0.19836.
At σ = 2.02, about 19.8% of the probability lies at angles up to 90°.

The first call downloads the file to the Hugging Face cache and returns a dictionary of CPU tensors.
To reproduce a particular release, pass its commit hash as `revision`.

### Offline Use

To read a cached snapshot, call `load_igso3_table(local_files_only=True)`.
To use a file you have already downloaded, set its path before starting Python.

```bash
export OFOLDX_IGSO3_ARTIFACT="$PWD/igso3.safetensors"
```

## Dataset Structure

### Data Fields

| Tensor            | Shape         | Description                                                                     |
| ----------------- | ------------- | ------------------------------------------------------------------------------- |
| `discrete_sigma`  | `(500,)`      | Noise scale σ for each row. The variance used in the density is σ².             |
| `discrete_omega`  | `(1000,)`     | Rotation angle ω in radians for each column.                                    |
| `cdf`             | `(500, 1000)` | Cumulative probability of a rotation angle at most ω for the given σ.           |
| `score_norm`      | `(500, 1000)` | Signed derivative of the log density with respect to ω.                         |
| `exp_score_norms` | `(500,)`      | Root mean square of the angular score at each σ, weighted by the angle density. |

The first column is at π/1,000 and the last column is at π.
The `cdf` and `score_norm` entries at the same indices describe the same rotation angle and noise scale.

## Dataset Creation

OFoldX computes the density of an isotropic rotation by summing a truncated series over SO(3).
The angular probability includes the rotation group's integration factor.
The builder accumulates that probability over the angle grid to obtain the CDF.
It differentiates the log density on SO(3) before applying the angular factor to obtain the score.

The stored noise scales run from approximately 0.02018546 to 2.02.
The [table generator](https://github.com/OTeam-AI4S/OFoldX/tree/main/ofoldx/reference/igso3) evaluates the grid in double precision. The published file stores single-precision values.

## Limitations

The first column represents π/1,000 radians. There is no entry at zero angle or zero noise.
Finite-grid integration can push the last CDF entry slightly above 1. In this snapshot the maximum is approximately 1.00095.
Adjacent probabilities can also round to the same value. A CDF lookup can therefore return the same value at two distinct angles.

## Citation

When reporting results that use this table, cite [OFoldX](https://github.com/OTeam-AI4S/OFoldX) and include the [dataset revision](https://huggingface.co/datasets/oteam/igso3/commits/main) so readers can identify the same grid.

## Contact

Please use [OFoldX issues](https://github.com/OTeam-AI4S/OFoldX/issues) for questions about the table or its numerical values.

## License

The OFoldX code and documentation are licensed under the [GNU Affero General Public License](https://github.com/OTeam-AI4S/OFoldX/blob/main/license.md).
