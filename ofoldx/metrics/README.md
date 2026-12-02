# Metrics

`ofoldx.metrics` computes sequence and structure comparisons, confidence expectations, and diversity scores.
Use the individual functions when comparing predictions or implementing a model's evaluation workflow.

## Usage

Compare a designed sequence with a reference of the same length:

```python
from ofoldx.metrics.sequence import sequence_recovery

recovery = sequence_recovery("ACDF", "ACDE")
print(recovery)  # 0.75
```

For coordinate and confidence measurements, supply the observation mask, bins, and molecular scope required by the function.
Learned prediction heads are available in [Modules](../modules/README.md).

## Choosing a Metric

| Module                                  | Measurements                                                                                   |
| --------------------------------------- | ---------------------------------------------------------------------------------------------- |
| [Confidence][ofoldx.metrics.confidence] | Categorical expectations, cutoff probabilities, pLDDT, and resolved probabilities              |
| [TM Scores][ofoldx.metrics.tm]          | TM length scaling, pTM/ipTM, chain-pair reductions, and directional iPSAE                      |
| [Structure][ofoldx.metrics.structure]   | Aligned RMSD, lDDT/TM, secondary structure, label agreement, and binding-site adherence        |
| [Sequence][ofoldx.metrics.sequence]     | Composition, recovery, NLL, normalized alignment scores, hydrophobicity, and isoelectric point |
| [Diversity][ofoldx.metrics.diversity]   | Vendi entropy and normalized PSD projections of alignment or TM similarities                   |

Vendi scores use valid positive-semidefinite (PSD) kernels.
The diversity helpers provide explicit normalized PSD projections when working with alignment or TM similarities.

## Batched structure metrics

`lddt_from_coordinates` accepts corresponding atom coordinates as `[..., N, 3]` PyTorch tensors on the same device.
A reference of shape `[N, 3]` and a batch of shape `[B, N, 3]` produce `B` scores on CPU or CUDA.
The caller supplies atom correspondence and any restrictions on the scored atom pairs.
The function uses dense pair distances and accepts a pair mask and cutoff tensor on the CPU.

Use `residue_lddt_from_coordinates` for tiled inter-residue lDDT with optional symmetric atom pairs.
The `stereochemistry` function produces atom masks from prepared bond, angle, and clash parameters.
Residue labels may be sparse or unordered.
FoldBench applies these functions to the atom correspondences it derives from saved structures.

The alignment, interface, and ligand modules also expose tensor GDT-TS, TM-score, DockQ, inter-chain clashes, and pocket metrics.
Their callers provide atom and residue correspondence and the required masks.

### Coordinate scoring contracts

RMSD, DockQ, lDDT-LP, GDT-TS, and structure TM-score use corresponding atoms in angstroms.
Coordinates are real floating-point or integer tensors on one device.
They broadcast over their leading dimensions and retain the original atom order.
Masks and indices may be supplied on the CPU.
FoldBench prepares the initial correspondence from structures read by `ofoldx.io`.

The coordinate metrics use float64 if any coordinate input is float64, and float32 otherwise.
Rigid fitting and applying the fitted transform both use that precision under autocast.
Boolean, complex, and quantized coordinates raise `TypeError`.

- **Aligned RMSD** fits the alignment selection and measures the measurement selection.
  An empty selection or a missing coordinate in either selection leaves the score undefined.
  Ligand RMSD fits at least three finite paired pocket anchors and requires a predicted match for each observed ligand atom.
- **DockQ** counts native contacts once per residue pair using a strict cutoff.
  A missing prediction cannot preserve a native contact and does not remove it from the denominator.
  RMSDs use common finite backbone atoms.
  Undefined components yield NaN.
  Eager evaluation packs the selected chains.
  Compiled evaluation uses fixed-size masked axes that accommodate changing chain assignments.
  FoldBench uses the same predicted cross-chain distances for clashes when the clash precision matches the DockQ precision.
- **lDDT-LP** uses the reference pocket and a strict inter-residue contact cutoff.
  Distance errors at 0.5, 1, 2, and 4 angstroms count at equality.
  A missing prediction contributes zero preserved distances and keeps its reference contacts in the denominator.
  A pocket mask has the same scoring effect as cropping to that pocket, with symmetry pairs restricted to it.
  An empty reference contact set yields NaN.
- **GDT-TS and structure TM-score** normalize by the finite reference atoms in the scoring selection.
  Missing predictions contribute zero and an empty reference selection yields NaN.
  `tm_score_with_realign` also supports unequal-length traces and refines the supplied initial correspondence.

The structure contract tests compare these functions with direct Torch calculations and exercise rigid transformations, autocast, masked selections, missing observations, singleton reference broadcasting, and the common dtype and device rules.
FoldBench checks that the same scoring rules apply to prepared structures and candidates.

## Interpreting Confidence Scores

pTM selects the best eligible source frame after averaging target-pair TM expectations.
Target weights define each mean; reference weights select the frame without rescaling its reported mean.
An empty eligible set returns zero, while an explicitly eligible frame without a target domain has an undefined mean.
See [`predicted_tm_score`][ofoldx.metrics.tm.predicted_tm_score] for the axes and weighting rules.

Chain-pair scores answer different questions: `chain_pair_iptm` selects source frames in one chain and targets in another, while `chain_pair_complex_iptm` evaluates both chains with pair-local length calibration and is symmetric.
Its diagonal is zero; `chain_ptm` supplies intra-chain scores.
Partner-mean functions average each eligible distinct partner once, omit nonfinite scores, and return NaN for an empty partner domain.
The [TM reference][ofoldx.metrics.tm] describes each reduction.

iPSAE includes finite, nonnegative PAE values strictly below the cutoff.
`minimum_confidence_error` returns NaN for an empty selection and shares the gradient equally among selected minima, including positive-infinity ties.

## Related Modules

- [Analysis](../analysis/README.md): matching, annotations, grouping, filtering, and ranking.
- [Results](../results/README.md): retain units and molecular axes alongside scores.
- [Modules](../modules/README.md): learned heads that produce confidence logits.

[ofoldx.metrics.confidence]: https://ofoldx.valtech.ai/metrics/confidence/#ofoldx.metrics.confidence
[ofoldx.metrics.diversity]: https://ofoldx.valtech.ai/metrics/diversity/#ofoldx.metrics.diversity
[ofoldx.metrics.sequence]: https://ofoldx.valtech.ai/metrics/sequence/#ofoldx.metrics.sequence
[ofoldx.metrics.structure]: https://ofoldx.valtech.ai/metrics/structure/#ofoldx.metrics.structure
[ofoldx.metrics.tm]: https://ofoldx.valtech.ai/metrics/tm/#ofoldx.metrics.tm
[ofoldx.metrics.tm.predicted_tm_score]: https://ofoldx.valtech.ai/metrics/tm/#ofoldx.metrics.tm.predicted_tm_score
