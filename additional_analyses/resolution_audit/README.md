# Input-resolution audit (Supplementary Section S5)

This standalone audit uses NumPy and pandas. It needs no PyTorch, model weights,
training, or GPU. `feature_core.py` retains the data and scalar-feature
construction from the supplied MIT-licensed E9 code. The raw dataset is not
redistributed; retrieve the original KIT archive from
https://doi.org/10.35097/emz24pksshndq468 and extract the four CSVs listed in
`DATA.md` into a directory. The runner verifies their SHA-256 hashes.

```
python -m pip install -r requirements.txt
python audit_resolution.py --data /path/to/KIT_CSVs --output recomputed
```

The included `results/ambiguity_states.csv` has 2,271 state records and
`results/ambiguity_products.csv` has ten product summaries. Exact encoded
candidate-input equality, with vocabularies fitted on the other nine products,
defines scalar input classes. Raw skill, fixation type and ordered endpoints
(or skill and part reference) define the separate recorded-action groups.
Raw identifiers are used as equality keys only, never as predictive features.

For each query, the audit counts members of the target class and reports
1 / multiplicity. It averages states within product, then products equally.
Under ideal target-class ranking, exact deterministic computation, and fair
tie-breaking, this is an exact-reference Hits@1 upper bound conditional on the
representation. It need not be jointly achievable or transferable. It is not a
physical-feasibility bound or a common bound for every GNN representation.
Finite-precision tie splitting is outside the mathematical argument.

Equal-product scalar bounds are 50.5797248% (initial) and 52.2107372% (updated).
Updated scalar target collisions occur in 61.114294% of states (rounds to 61.11%
in the paper; use the CSV for full precision). The separate recorded-action
partition gives a looser 61.3789784% bound. Do not conflate these partitions.
The standalone output was checked against every value of both existing pilot
ambiguity CSVs at absolute tolerance 1e-12; see `results/verification.json`.
