# Metrics

`ofoldx.metrics` computes biomolecular structure and sequence comparisons, chemical correspondences, confidence reductions, and diversity scores.
Asymmetric comparison functions take `(predicted, reference, ...)` in that order; symmetric pairwise similarities take `(first, second, ...)`.
The caller supplies the correspondence, observation mask, or molecular scope the metric needs, or uses `ofoldx.metrics.correspondence` to derive `Structure`-level atom and chain mappings.
[FoldBench](../benchmarks/README.md) orchestrates benchmark suites over these metrics and summarizes the scores.

```python
from ofoldx.metrics import sequence_recovery

recovery = sequence_recovery("ACDF", "ACDE")  # 0.75
```

## Coordinate, lDDT, interface, and ligand scores

Tensor coordinate scores take real coordinates in Å with shape `[..., N, 3]` on one device.
A single reference broadcasts over a batch of predictions.
Scores use the promoted floating coordinate dtype (`float32` for integer-only inputs).

- `aligned_rmsd` in [`ofoldx.metrics.superposition`][ofoldx.metrics.superposition] fits one selection and measures another. Missing selected coordinates or a fit that leaves the measurement ambiguous yield NaN.
- `ligand_rmsd` in [`ofoldx.metrics.ligand`][ofoldx.metrics.ligand] fits paired receptor pocket atoms and measures the ligand pose (`return_scale=True` also returns the fit extent). Each observed reference ligand atom needs a prediction.
- `dockq` in [`ofoldx.metrics.interface`][ofoldx.metrics.interface] counts native contacts once per residue pair and fits RMSDs on common finite backbone atoms. Undefined components yield NaN. `interchain_clash_count` and `binding_site_adherence` score inter-chain overlaps and reference site coverage.
- `lddt` in [`ofoldx.metrics.lddt`][ofoldx.metrics.lddt] scores all reference atom pairs within the cutoff, excluding the diagonal. `distance_lddt` reduces precomputed distance matrices over a supplied `pair_mask`.
- `residue_lddt` (`return_correspondence=True` also returns resolved swap coordinates), `interchain_lddt`, and `lddt_lp` score inter-residue or cross-chain contacts in the selected scope and support residue side-chain symmetry.
- `lddt_pli` scores reference receptor–ligand contacts (accepting either raw coordinates or a prepared `LigandReferenceContacts` domain) and supports supplied ligand permutations and receptor symmetry.
- `stereochemistry` in [`ofoldx.metrics.stereochemistry`][ofoldx.metrics.stereochemistry] checks bond, angle, and clash restraints and returns violation and atom masks.

For the lDDT functions, missing predicted atoms leave their reference contacts in the denominator.
An empty reference contact set yields NaN.
All-atom and protein–ligand lDDT compare distance errors strictly below 0.5, 1, 2, and 4 Å.
Inter-residue and pocket lDDT also count equality at those error thresholds.

`gdt_ts` and `tm_score` search rigid fits for a supplied correspondence.
`tm_score_realigned` also searches for a new correspondence and supports unequal trace lengths.
These tensor scores normalize by finite reference positions in the selected scope.
A missing prediction contributes zero and an empty reference scope yields NaN.
GDT-TS searches each distance cutoff independently and uses the largest inlier count it finds at each cutoff.

`structure_tm_scores` takes NumPy traces and returns a `StructureTmResult` with `least_squares` and `homology_aligned` scores.
Their denominators are the full trace length and the shorter full trace length, respectively.
With `normalize_observations=True`, they instead divide by the jointly observed count and the shorter observed count without changing the TM distance scale.

## Correspondences

[`ofoldx.metrics.correspondence`][ofoldx.metrics.correspondence] derives chemical and structural correspondences across `Structure` instances: polymer component and atom matching (`polymer_component_pairs`, `mapped_polymer_sites`), intra-residue side-chain and phosphate symmetries (`symmetric_atom_pairs`, `allowed_atom_swaps`), equivalent-chain assignment (`select_chain_mappings`, `qs_score`), and ligand graph isomorphism, stereochemistry, and automorphisms (`ligand_atom_mappings`, `ligand_atom_permutations`).

## Confidence scores

Use [`ofoldx.metrics.confidence`][ofoldx.metrics.confidence] to reduce categorical predictions to expected values, cutoff probabilities, pLDDT, or predicted TM expectations.
With [`predicted_tm_score`][ofoldx.metrics.confidence.predicted_tm_score], target weights normalize each source-frame mean and reference weights select the reported frame without rescaling its mean.

`chain_pair_tm_scores` selects the best source frame for each directed chain pair from calibrated expectations.
`chain_pair_mean_tm_scores` instead averages the calibrated expectations over both atom axes.
`mean_partner_tm_scores` averages finite scores over distinct eligible partner chains and returns NaN for an empty partner set.
`directional_ipsae` and `chain_pair_ipsae` include finite, nonnegative PAE strictly below the cutoff.

## Sequence, secondary structure, and diversity scores

The [sequence functions][ofoldx.metrics.sequence] include recovery, compositions, sequence NLL, and normalized alignment scores.
[Vendi scores][ofoldx.metrics.diversity] use positive semidefinite similarities.
Sequence affinities account for alignment coverage and keep duplicates at unit similarity.
[`ofoldx.metrics.secondary_structure`][ofoldx.metrics.secondary_structure] provides DSSP secondary structure, secondary-structure fractions, and label agreement.

[Analysis](../analysis/README.md) provides candidate screening, liability annotations, SASA, and ranking.
[Results](../results/README.md) retain units and molecular axes with reported scores.

[ofoldx.metrics.confidence]: https://ofoldx.valtech.ai/metrics/confidence/#ofoldx.metrics.confidence
[ofoldx.metrics.confidence.predicted_tm_score]: https://ofoldx.valtech.ai/metrics/confidence/#ofoldx.metrics.confidence.predicted_tm_score
[ofoldx.metrics.correspondence]: https://ofoldx.valtech.ai/metrics/correspondence/#ofoldx.metrics.correspondence
[ofoldx.metrics.diversity]: https://ofoldx.valtech.ai/metrics/diversity/#ofoldx.metrics.diversity
[ofoldx.metrics.interface]: https://ofoldx.valtech.ai/metrics/interface/#ofoldx.metrics.interface
[ofoldx.metrics.lddt]: https://ofoldx.valtech.ai/metrics/lddt/#ofoldx.metrics.lddt
[ofoldx.metrics.ligand]: https://ofoldx.valtech.ai/metrics/ligand/#ofoldx.metrics.ligand
[ofoldx.metrics.secondary_structure]: https://ofoldx.valtech.ai/metrics/secondary_structure/#ofoldx.metrics.secondary_structure
[ofoldx.metrics.sequence]: https://ofoldx.valtech.ai/metrics/sequence/#ofoldx.metrics.sequence
[ofoldx.metrics.stereochemistry]: https://ofoldx.valtech.ai/metrics/stereochemistry/#ofoldx.metrics.stereochemistry
[ofoldx.metrics.superposition]: https://ofoldx.valtech.ai/metrics/superposition/#ofoldx.metrics.superposition
