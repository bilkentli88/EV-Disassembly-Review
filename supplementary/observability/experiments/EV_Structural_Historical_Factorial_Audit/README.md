# Structural–historical resolution factorization

Training-free exploratory analysis of the ten KIT EV battery products. Run with Python, numpy, pandas, and the four original hash-matched dataset CSVs (dataset DOI 10.35097/emz24pksshndq468).

```
python run_factorial.py --data /path/to/dataset --output results
python analyze_switching.py --results results
```

The previous audit state CSV is included as a regression reference. The script verifies all four dataset hashes and every previously computed target multiplicity. The prior audit independently reconstructed the published feature builder, the repository-level alignment script separately verifies the common S5 saved counts. All comparisons use equal product weighting; the stage summaries average within each product and stage before averaging products. Bounds use ideal target-class prioritization and uniform tie-breaking, not achieved prediction. Candidate removal counts are raw, unweighted candidate-state occurrences. The oracle switch chooses the better target-conditioned bound retrospectively and is not a deployable selector. The stage switch (graph early, joint middle, history late) is post hoc and its bound is descriptive, not evidence of generalization. No model training or feasibility validation is performed. The findings of nested target classes apply only to the observed reference actions, not every pair of candidate classes.
