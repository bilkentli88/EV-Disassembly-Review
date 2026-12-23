# GraphEV recorded-action-group pilot

This is an exploratory recorded-action-group ranking pilot.

The completed run compares the original state-aware E9 MLP under reference-order
training and a conservative recorded-action-group negative-sampling variant.
Both use the same inputs, capacity, optimizer, epochs and three seeds. Product
holdout is supplemented by manufacturer exclusion for every product. Five
single-product manufacturers reuse identical product-fold fits; BMW and
Chevrolet require new fits. This yields 72 fresh models and 180 product/seed
evaluation records including deterministic heuristic records and documented
reuse.

Groups have the same raw operation skill, fixation class and ordered component
endpoints. Part operations are grouped only when they reference the same part
and skill. Group identifiers are labels/lookup keys and never predictive inputs.
No physical interchangeability, feasibility or safety labels are inferred.

## Files

- `GraphEV_Action_Group_Pilot.ipynb`: self-contained Colab/local notebook with all
  source embedded. It can rerun the study without this ZIP.
- `src/baseline_core.py`: original E9 model/features extracted from the supplied
  MIT-licensed notebook; no training is executed on import.
- `src/run_pilot.py`: paired pilot training, full candidate-score export, resume
  checks and descriptive aggregation.
- `results/`: completed protocol, weights, raw candidate scores, state metrics,
  training diagnostics, per-product summaries and verification.
- `verify_pilot.py`: independent score-to-metric reconstruction and two saved
  checkpoint re-evaluations.
- `audit_ambiguity.py` and `diagnostics/`: recomputable input-collision bounds.
- `historical_heuristic_check.py`: reproduces the original E3 overlap-count
  heuristic as a supporting comparison. The runner's internal `SharedComponent`
  label means binary any-overlap, and is not the historical count rule.
- `expert_validation_template.csv`: an unfilled engineering-review worksheet.
  Every physical-interchangeability field is explicitly UNASSESSED.
- `source_provenance.json` and `LICENSE.original`: original source identity and
  license. The public KIT CSVs are retrieved separately and not redistributed.

## Reproduce

Use the notebook for automatic dataset retrieval. For local use, install NumPy,
pandas and CPU PyTorch, retrieve the original four KIT CSVs, then run:

```bash
python src/run_pilot.py --data /path/to/KIT_CSVs --output new_results --seeds 17 29 43 --epochs 30 --threads 2
python verify_pilot.py --results new_results --data /path/to/KIT_CSVs --check-checkpoints
python audit_ambiguity.py --data /path/to/KIT_CSVs --output diagnostics
```

The completed pilot used CPU PyTorch 2.10.0. For the CPU wheel:

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The exact environment and source hashes are in `results/protocol.json`.
The supplied original scientific study used different software/GPU execution;
these new pilot outputs are not substituted into its reported results.

Original dataset: https://doi.org/10.35097/emz24pksshndq468 .

## Interpretation

Group Hits@1 and exact-operation Hits@1 measure different outcomes. A numerical
increase after merging candidates is not an improvement of the algorithm.
The group primary metric excludes states with only one recorded group and
averages seeds within product before giving the ten products equal weight.
The primary group tie tolerance is 1e-6; legacy exact metrics retain 1e-8 and
both sensitivities are saved.

The resource-allocation screen was written to `results/protocol.json` before
the full run. It requires a 2 percentage point informative group-Hits@1 gain,
positive differences on at least 7 of 10 products and at most a 2 point
exact-Hits@1 reduction in both split summaries. It is an exploratory stopping
rule, not a statistical test. No confirmatory
p-values are reported. Further engineering validation is required.

The recorded protocol signature and source hashes identify the executed run. `distribution_provenance.json` separately verifies the distributed protocol and source after non-computational wording normalization. Checkpoints and numeric arrays are unchanged. Fresh runs retain the normal protocol signature check.
