"""Build a readable assessment from the completed, verified pilot."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).parent
RESULTS=ROOT/'results'
completion=json.loads((RESULTS/'completion.json').read_text())
verification=json.loads((RESULTS/'verification.json').read_text())
assert completion['status']=='COMPLETE' and verification['status']=='PASS'
protocol=json.loads((RESULTS/'protocol.json').read_text())
aggregate=pd.read_csv(RESULTS/'aggregate.csv').set_index(['split','objective'])
products=pd.read_csv(RESULTS/'product_means.csv')
records=pd.read_csv(RESULTS/'fit_product_results.csv')
contrasts=pd.read_csv(RESULTS/'descriptive_contrasts.csv')
diagnostics=pd.read_csv(ROOT/'diagnostics/ambiguity_products.csv')
historical=pd.read_csv(ROOT/'diagnostics/historical_overlap_count_heuristic.csv')

lines=['# GraphEV pilot assessment','',
       'Exploratory recorded-action-group ranking pilot.','',
       '## Descriptive performance criterion','']
screens=[]
for split in ['product','manufacturer']:
    delta=contrasts[(contrasts.split==split)&contrasts.metric.eq('group_hits1_informative')].iloc[0]
    exact=contrasts[(contrasts.split==split)&contrasts.metric.eq('exact_hits1')].iloc[0]
    passed=(delta.mean_difference>=.02 and delta.product_wins>=7 and exact.mean_difference>=-.02)
    screens.append(dict(split=split,gain_pp=100*float(delta.mean_difference),
                        product_wins=int(delta.product_wins),exact_change_pp=100*float(exact.mean_difference),passed=bool(passed)))
passed=all(r['passed'] for r in screens)
if passed:
    lines += ['The pilot meets the predefined descriptive performance criterion. Further engineering validation is needed.','']
else:
    lines += ['The pilot does not meet the predefined descriptive performance criterion. The tested training change yields no consistent improvement under these conditions.','']
lines += ['This result does not establish that all ambiguity-aware objectives would fail.','',
          '## Main results','',
          'All values are percentages. Three seeds are averaged within each product, and products receive equal weight. Group Hits@1 excludes states with only one recorded action group. Exact-operation Hits@1 keeps the original all-state evaluation.','',
          '| Holdout | Training objective | Exact-operation Hits@1 | Informative group Hits@1 |',
          '|---|---|---:|---:|']
for split in ['product','manufacturer']:
    for objective,label in [('ReferenceOrder','Reference order'),('RecordedActionGroup','Recorded action group')]:
        row=aggregate.loc[(split,objective)]
        lines.append(f'| {split.title()} | {label} | {100*row.exact_hits1:.2f} | {100*row.group_hits1_informative:.2f} |')
lines+=['','| Holdout | Group-Hits@1 change (pp) | Products improved | Exact-Hits@1 change (pp) | Screen |',
        '|---|---:|---:|---:|---|']
for row in screens:
    lines.append(f'| {row["split"].title()} | {row["gain_pp"]:+.2f} | {row["product_wins"]}/10 | {row["exact_change_pp"]:+.2f} | '+('Met' if row['passed'] else 'Not met')+' |')
lines+=['','The screen was recorded before full training: a gain of at least 2 percentage points, improvements on at least 7/10 products and no exact-Hits@1 reduction greater than 2 points, in both split summaries. This is an exploratory descriptive criterion, not a significance test. No confirmatory p-values are claimed.','',
        'Five manufacturers have only one product, so their manufacturer and product folds are identical and reuse the same fits. Only BMW and Chevrolet have newly excluded same-brand products; the two holdout summaries are not independent replications.','',
        '## Does the effect depend on the seed?','',
        '| Holdout | Seed | Group-Hits@1 change (pp) |','|---|---:|---:|']
for split in ['product','manufacturer']:
    for seed in [17,29,43]:
        sub=records[(records.split==split)&(records.seed==seed)&records.objective.isin(['ReferenceOrder','RecordedActionGroup'])]
        wide=sub.pivot(index='battery_id',columns='objective',values='group_hits1_informative')
        difference=wide.RecordedActionGroup-wide.ReferenceOrder
        lines.append(f'| {split.title()} | {seed} | {100*difference.mean():+.2f} |')
affected=products[(products.split=='manufacturer')&products.manufacturer.isin(['BMW','Chevrolet'])]
wide=affected.pivot(index='battery_id',columns='objective',values='group_hits1_informative')
delta=wide.RecordedActionGroup-wide.ReferenceOrder
lines+=['',f'Among the five BMW/Chevrolet products with a genuinely different manufacturer training set, the mean group-Hits@1 change is {100*delta.mean():+.2f} pp, with {(delta>1e-12).sum()}/5 positive product differences. This is descriptive.','',
        '## What the ambiguity audit established','',
        f'- The target shares its recorded action key with another candidate in {100*diagnostics.recorded_action_ambiguous_fraction.mean():.2f}% of states, using equal-product averaging.',
        f'- For the full scalar input representation, {100*diagnostics.state_scalar_ambiguous_fraction.mean():.2f}% of states have an input-identical alternative.',
        f'- The initial scalar exact-reference upper bound is {100*diagnostics.initial_scalar_bound.mean():.2f}%; the updated scalar bound is {100*diagnostics.state_scalar_bound.mean():.2f}%.',
        '- At the first evaluated Fiat state, 70 remaining screw operations have the same supplied inputs. Fair tie-breaking limits exact-step credit to 1/70 even when the correct recorded action group is ranked first.','',
        'For each state, the bound is 1 divided by the number of candidates with exactly the same supplied inputs as the recorded successor. These state bounds are averaged within product and then across products. This is an upper bound under ideal group ranking and fair tie-breaking; it is not a demonstrated attainable accuracy or a feasibility guarantee. The group-based outcome changes the task resolution, so its higher numerical value must not be reported as an algorithmic improvement over exact-step accuracy.','',
        '## Engineering interpretation and scope','',
        'The conservative group key is raw operation skill, fixation class and ordered component endpoints; part operations also require the same referenced part. Group membership is common across models and does not use future order. Successor order is used to select the target group, exactly as it selects the reference target in the original task.','',
        'Equal recorded inputs do not establish physically interchangeable actions. Position, accessibility, tool setup, loading, damage and safety constraints are absent. The supplied expert worksheet is entirely unassessed. No expert labels, physical tests or autonomous rollouts were fabricated or completed. The remaining inventory and reference prefix are still assumed available.','',
        'The training variant replaces only sampled negatives in the recorded target group and retains eight negatives for every informative training query. It does not create new physical labels. Reference-order training and the new variant use the same MLP, state inputs, nominal capacity, learning rate, dropout, epoch budget and base negative draws. A separate RNG supplies replacements.','',
        'This pilot tests one conservative MLP training variant. It does not establish GNN/MLP architectural superiority, compare XGBoost, or establish broader validity. Different devices and library versions mean the new baseline is a matched pilot reference, rather than an exact replay of the manuscript GPU results.','',
        '## Baseline clarification','',
        f'The historical E3 overlap-count heuristic was independently reproduced: {100*historical.exact_hits1.mean():.2f}% exact Hits@1 and {100*historical.group_hits1_informative.mean():.2f}% informative group Hits@1. The runner also records a weaker binary any-overlap diagnostic under the internal label `SharedComponent`; these are distinct rules. Neither was used to tune the learned models.','',
        '## Verification and reproducibility','',
        f'- {completion["fresh_fits"]} fresh models; {completion["evaluation_records"]} product/seed evaluation records including declared reuse and heuristic records.',
        f'- All {verification["unique_score_exports"]} unique candidate-score exports and {verification["unique_state_rows"]:,} saved state rows independently reconstruct their recorded metrics.',
        '- All model-file hashes and saved loss curves pass checks. Two saved checkpoints were re-evaluated against regenerated raw-data features.',
        '- Original CSV hashes match. Group/input equality, negative exclusion and grouped metric checks pass.',
        '- Full weights, candidate scores, source hashes, protocol, software versions and descriptive summaries are included in the result ZIP.',
        '- The standalone notebook contains the pilot source and can retrieve the public dataset and rerun the study.','',
        'Source dataset: https://doi.org/10.35097/emz24pksshndq468 . Original E9 code provenance and its MIT license are included.','']
report='\n'.join(lines)
(ROOT/'GraphEV_Pilot_Assessment.md').write_text(report)
(RESULTS/'continuation_decision.json').write_text(json.dumps(dict(screen_met=passed,splits=screens,interpretation='Exploratory descriptive performance criterion; not a significance test.'),indent=2)+'\n')
print(report)
