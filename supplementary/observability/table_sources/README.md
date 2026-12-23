# Table data provenance

These are copies of archived experiment outputs, not newly generated predictions.

- `factorial_products_pct.csv`, `factorial_stages_pct.csv`: EV_Structural_Historical_Factorial_Audit.zip.
- `factorial_states.csv`, `all_candidate_products.csv`, `all_candidate_stages.csv`, `audit_verification.json`, `crossing_witness.json`: EV_Action_Observability_Falsification.zip.
- `history_ablation_states.csv`, `history_partition_verification.log`, `replicate_transitions.csv`, `reverse_witness.csv`: EV_Temporal_Observability_Mechanism.zip.
- `products_pct.csv`, `contrasts.csv`, `stage_pct.csv`, `non_singleton_pct.csv`, `pilot_verification.json`: EV_Distinguishability_Predictability_Pilot.zip.

Percentage-valued CSVs already use percent/pp units. All-candidate and per-state resolution fractions are multiplied by 100 for the tables; aggregate by product before averaging products. Crossing counts are raw sums across candidate-state occurrences. Synthetic frequencies are counts within the configured trajectories. The original archives contain the full implementations and outputs; this folder is a table-data subset, not a complete reproduction package.
