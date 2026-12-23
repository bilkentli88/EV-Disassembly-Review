from pathlib import Path
import pandas as pd,numpy as np
p=Path(__file__).parent/'battery_results'/'history_ablation_states.csv'
a=pd.read_csv(p);assert len(a)==2271
for x,y in [('recency_uniform','uniform_target_history'),('recency_target','history_bound'),('count_recency_uniform','uniform_target_history'),('count_uniform','uniform_target_base'),('role_skill_uniform','uniform_target_base')]:
 np.testing.assert_array_equal(a[x],a[y]);print(x,'==',y,'at all states')
# Together with the refinement assertions inside battery_ablation.py,
# equality of class counts implies equality of the whole partitions.
