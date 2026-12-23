"""Compare original S5 and independently reconstructed saved target multiplicities."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
x = pd.read_csv(ROOT/'additional_analyses/resolution_audit/results/ambiguity_states.csv')
y = pd.read_csv(ROOT/'supplementary/observability/experiments/EV_Structural_Observability_Results/results/observability_states.csv')
z = x.merge(y, on=['battery_id','position'], how='outer', validate='one_to_one', indicator=True, suffixes=('_s5','_new'))
assert len(z)==len(x)==len(y)==2271 and z['_merge'].eq('both').all()
for a,b in [('candidate_size_s5','candidate_size_new'),('recorded_action_multiplicity_s5','recorded_action_multiplicity_new'),('initial_scalar_multiplicity','R1_frozen_multiplicity'),('state_scalar_multiplicity','R2_dynamic_multiplicity')]:
    assert z[a].notna().all() and z[a].eq(z[b]).all(), (a,b)
    print(f'{a} vs {b}: 2271/2271 match')
print('PASS: saved counts only; not full feature or partition equivalence.')
