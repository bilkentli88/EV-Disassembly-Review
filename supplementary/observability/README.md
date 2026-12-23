# Structural and temporal action observability: reproducibility materials

Companion materials for anonymous review.

This extension supplements the E9–E11 and supplementary S5–S7 analyses. Do not replace or pool the original experiment records with the exploratory single-seed ranking protocol.

## Materials

[Download ESM_2.zip](ESM_2.zip) and extract it to a separate directory. It contains five experiment archives, a README, a SHA-256 manifest, and source data and scripts for the observability figures and tables. The same inner archives are extracted below for direct browsing; follow their original READMEs. The distribution ZIP contains the same experiment files and source records.

| Archive | Scope |
| --- | --- |
| `EV_Structural_Observability_Results.zip` | Scalar baseline, typed WL refinement and reference-label resolution |
| `EV_Structural_Historical_Factorial_Audit.zip` | Graph/history factorial analysis and sensitivity |
| `EV_Action_Observability_Falsification.zip` | All-candidate partitions, crossing diagnostics and counterexamples |
| `EV_Temporal_Observability_Mechanism.zip` | History ablation and synthetic deletion-only processes |
| `EV_Distinguishability_Predictability_Pilot.zip` | Six matched ranking conditions, saved candidate scores and evaluation records |
| `figure_sources/`, `table_sources/` | Source CSVs and plotting code for the observability analyses |

The archive includes the code and saved results of all five experiments. The external KIT dataset is not redistributed. Retrieve it via https://doi.org/10.35097/emz24pksshndq468.

## Verify saved results without training

From the repository root (Python 3.10+):

```sh
python -m pip install numpy pandas
python supplementary/observability/verify_extended.py
```

The read-only verifier checks the archive's SHA-256 manifest, nested ZIP integrity, Python syntax, target multiplicity bounds, crossing counts, and reconstructs the 13,626 saved pilot state-model metrics from 60 score vectors and the saved query index. It does not require the raw dataset, XGBoost, a GPU or training. See [verification output](verification.log).

To regenerate the two new vector figures after extracting the outer archive, install matplotlib and run `python figure_sources/make_results_figures.py` in the extracted directory. Raw-data feature regeneration and fresh training require the dataset and the dependencies specified by the respective inner READMEs. The pilot's original `verify_and_summarize.py` requires regenerated `features/`; the new read-only verifier uses the saved `query_index/` instead.

## Interpretation

The resolution measures are conditional on the supplied representation and fair tie-breaking, not physical feasibility or optimal planning performance. The exact stable-WL audit and the transferable numerical graph prediction pilot use different descriptors. The matched prediction study uses one training seed and one fixed scrambling realization; its statistical contrasts are exploratory. The repository-level `verify_s5_alignment.py` confirms exact state-by-state equality of candidate counts and initial-scalar, dynamic-scalar and recorded-action target multiplicities; this does not compare full feature vectors or every candidate partition. The archive is a set of related analyses, not independent replications.

## Browse the extracted experiments

- [EV_Action_Observability_Falsification](experiments/EV_Action_Observability_Falsification/README.md)
- [EV_Distinguishability_Predictability_Pilot](experiments/EV_Distinguishability_Predictability_Pilot/README.md)
- [EV_Structural_Historical_Factorial_Audit](experiments/EV_Structural_Historical_Factorial_Audit/README.md)
- [EV_Structural_Observability_Results](experiments/EV_Structural_Observability_Results/README.md)
- [EV_Temporal_Observability_Mechanism](experiments/EV_Temporal_Observability_Mechanism/ev_transition/README.md)

[Figure source files](figure_sources/) and [table source files](table_sources/) are also extracted. Use a separate working copy for fresh runs so that archived results remain unchanged. The extracted copies are not additional experiments. The root verifier checks their equality to the distribution copy.
