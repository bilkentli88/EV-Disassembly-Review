from pathlib import Path
import argparse,json
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--results',default='results');a=p.parse_args();out=Path(a.results)
s=pd.read_csv(out/'factorial_states.csv')
s['crossing_target_classes']=(s.removed_by_graph_only>0)&(s.removed_by_history_only>0)
s['oracle_switch_bound']=s[['graph_bound','history_bound']].max(axis=1)
s['graph_strictly_better']=s.graph_multiplicity<s.history_multiplicity
s['history_strictly_better']=s.history_multiplicity<s.graph_multiplicity
s['equal']=s.graph_multiplicity==s.history_multiplicity
s['stage_switch_bound']=np.select([s.stage=='early',s.stage=='late'],[s.graph_bound,s.history_bound],default=s.joint_bound)
assert np.allclose(s.joint_bound,s.oracle_switch_bound,atol=1e-12,rtol=0)
assert not s.crossing_target_classes.any()
cols=['oracle_switch_bound','stage_switch_bound','joint_bound','graph_strictly_better','history_strictly_better','equal','crossing_target_classes']
s.to_csv(out/'switching_states.csv',index=False,columns=['battery_id','battery','position','stage',*cols])
prod=s.groupby(['battery_id','battery'])[cols].mean()*100
stage=s.groupby(['battery_id','battery','stage'])[cols].mean().groupby('stage').mean()*100
prod.to_csv(out/'switching_products_pct.csv');stage.to_csv(out/'switching_stages_pct.csv');prod.mean().rename('percent').to_csv(out/'switching_summary_pct.csv')
print(prod.mean().to_string());print(stage.to_string());print(s.groupby('stage')[['graph_strictly_better','history_strictly_better','equal']].sum().to_string())
print('strict winner counts:',s[['graph_strictly_better','history_strictly_better','equal']].sum().to_dict())
