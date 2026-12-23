# Action-equivalence crossing falsification

Extends the previous structural–historical factorial audit using its independently reconstructed scalar feature builder and the same four hash-matched KIT CSVs (DOI 10.35097/emz24pksshndq468). The S5 state-level count agreement is verified separately by the repository-level alignment script. No model fitting.

Run from this directory:
```
python run_all_candidates.py --data /path/to/dataset --output results
python synthetic_witness.py > synthetic_witness.json
```
Dependencies: Python, numpy, pandas. `previous_observability_states.csv` is the previous audit regression reference; the script checks all 11 original level multiplicities for all 2271 states. The synthetic example uses the same typed multigraph WL and role-gathering helpers and explicit history features, not the full KIT loader. `factorial_states.csv` contains the all-candidate statistics alongside previous target statistics. A crossing occurs when the joint class size is strictly smaller than both individual class sizes. Joint class equality is verified via partition pairs. Witness operation IDs are for record lookup only. Uniform-target metrics average each candidate equally within each state and then states within each product and products equally; this is a counterfactual resolution diagnostic, not a feasible-action or predictive-accuracy measure. Raw candidate counts are repeated occurrences, not independent observations. `run.log` records the executed results.

Theoretical facts: For target a, C_J(a)=C_G(a) intersect C_H(a), and 1/|C_J| > max(1/|C_G|,1/|C_H|) iff classes cross. For all actions to satisfy nesting, the bipartite graph of nonempty intersections of the two partitions must be a disjoint union of stars (including isolated edges): every incidence edge has a degree-one endpoint. These are elementary partition results, not claims of new theory.
