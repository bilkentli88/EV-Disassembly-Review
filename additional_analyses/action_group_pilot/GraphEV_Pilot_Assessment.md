# GraphEV pilot assessment

Exploratory recorded-action-group ranking pilot.

## Descriptive performance criterion

The pilot does not meet the predefined descriptive performance criterion. The tested training change yields no consistent improvement under these conditions.

This result does not establish that all ambiguity-aware objectives would fail.

## Main results

All values are percentages. Three seeds are averaged within each product, and products receive equal weight. Group Hits@1 excludes states with only one recorded action group. Exact-operation Hits@1 keeps the original all-state evaluation.

| Holdout | Training objective | Exact-operation Hits@1 | Informative group Hits@1 |
|---|---|---:|---:|
| Product | Reference order | 41.20 | 74.57 |
| Product | Recorded action group | 41.08 | 74.46 |
| Manufacturer | Reference order | 41.28 | 74.51 |
| Manufacturer | Recorded action group | 40.90 | 73.99 |

| Holdout | Group-Hits@1 change (pp) | Products improved | Exact-Hits@1 change (pp) | Screen |
|---|---:|---:|---:|---|
| Product | -0.10 | 2/10 | -0.12 | Not met |
| Manufacturer | -0.51 | 1/10 | -0.38 | Not met |

The screen was recorded before full training: a gain of at least 2 percentage points, improvements on at least 7/10 products and no exact-Hits@1 reduction greater than 2 points, in both split summaries. This is an exploratory descriptive criterion, not a significance test. No confirmatory p-values are claimed.

Five manufacturers have only one product, so their manufacturer and product folds are identical and reuse the same fits. Only BMW and Chevrolet have newly excluded same-brand products; the two holdout summaries are not independent replications.

## Does the effect depend on the seed?

| Holdout | Seed | Group-Hits@1 change (pp) |
|---|---:|---:|
| Product | 17 | -0.60 |
| Product | 29 | -0.07 |
| Product | 43 | +0.36 |
| Manufacturer | 17 | -0.60 |
| Manufacturer | 29 | -0.38 |
| Manufacturer | 43 | -0.56 |

Among the five BMW/Chevrolet products with a genuinely different manufacturer training set, the mean group-Hits@1 change is -0.55 pp, with 1/5 positive product differences. This is descriptive.

## What the ambiguity audit established

- The target shares its recorded action key with another candidate in 50.13% of states, using equal-product averaging.
- For the full scalar input representation, 61.11% of states have an input-identical alternative.
- The initial scalar exact-reference upper bound is 50.58%; the updated scalar bound is 52.21%.
- At the first evaluated Fiat state, 70 remaining screw operations have the same supplied inputs. Fair tie-breaking limits exact-step credit to 1/70 even when the correct recorded action group is ranked first.

For each state, the bound is 1 divided by the number of candidates with exactly the same supplied inputs as the recorded successor. These state bounds are averaged within product and then across products. This is an upper bound under ideal group ranking and fair tie-breaking; it is not a demonstrated attainable accuracy or a feasibility guarantee. The group-based outcome changes the task resolution, so its higher numerical value must not be reported as an algorithmic improvement over exact-step accuracy.

## Engineering interpretation and scope

The conservative group key is raw operation skill, fixation class and ordered component endpoints; part operations also require the same referenced part. Group membership is common across models and does not use future order. Successor order is used to select the target group, exactly as it selects the reference target in the original task.

Equal recorded inputs do not establish physically interchangeable actions. Position, accessibility, tool setup, loading, damage and safety constraints are absent. The supplied expert worksheet is entirely unassessed. No expert labels, physical tests or autonomous rollouts were fabricated or completed. The remaining inventory and reference prefix are still assumed available.

The training variant replaces only sampled negatives in the recorded target group and retains eight negatives for every informative training query. It does not create new physical labels. Reference-order training and the new variant use the same MLP, state inputs, nominal capacity, learning rate, dropout, epoch budget and base negative draws. A separate RNG supplies replacements.

This pilot tests one conservative MLP training variant. It does not establish GNN/MLP architectural superiority, compare XGBoost, or establish broader validity. Different devices and library versions mean the new baseline is a matched pilot reference, rather than an exact replay of the manuscript GPU results.

## Baseline clarification

The historical E3 overlap-count heuristic was independently reproduced: 24.05% exact Hits@1 and 57.12% informative group Hits@1. The runner also records a weaker binary any-overlap diagnostic under the internal label `SharedComponent`; these are distinct rules. Neither was used to tune the learned models.

## Verification and reproducibility

- 72 fresh models; 180 product/seed evaluation records including declared reuse and heuristic records.
- All 90 unique candidate-score exports and 18,378 saved state rows independently reconstruct their recorded metrics.
- All model-file hashes and saved loss curves pass checks. Two saved checkpoints were re-evaluated against regenerated raw-data features.
- Original CSV hashes match. Group/input equality, negative exclusion and grouped metric checks pass.
- Full weights, candidate scores, source hashes, protocol, software versions and descriptive summaries are included in the result ZIP.
- The standalone notebook contains the pilot source and can retrieve the public dataset and rerun the study.

Source dataset: https://doi.org/10.35097/emz24pksshndq468 . Original E9 code provenance and its MIT license are included.
