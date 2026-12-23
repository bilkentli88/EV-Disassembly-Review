# Reproducibility materials for anonymous review

Author and citation metadata and public repository links are withheld for peer review. Checksums were updated for the review copy. Numerical results and experimental code are unchanged.

Code, experimental configurations, saved results, and verification scripts for the principal and extended analyses.
The study evaluates next-operation ranking across ten EV battery products using leave-one-product-out evaluation. It compares state-aware non-graph learners, feature-update controls, and graph-adjacency controls. Evaluation uses the recorded operation prefix and an unordered inventory of remaining operations; the target is the recorded successor. The reported metrics measure reference-operation ranking rather than physical feasibility or planning success.
## Verify the reported results

Run these commands from the repository root with Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
python scripts/verify_all.py
python scripts/regenerate_figures.py
```
| Command | Purpose |
|---|---|
| `verify_repository.py` | Check file hashes, notebook structure, Python syntax, and documentation links. |
| `verify_saved_statistics.py` | Recompute product-level aggregates, designated exact sign-flip tests, Holm-adjusted p-values, and descriptive bootstrap intervals. |
| `verify_state_records.py` | Reconstruct all 660 fit-record means from saved per-state metrics and check identifiers, protocol signatures, available checksums, and reused-record provenance. |
| `verify_additional_analyses.py` | Check the S5 tables, S6 package hashes, all 72 checkpoint hashes, and score-to-metric reconstruction without loading checkpoints or changing supplied results. |
| `verify_all.py` | Run the four principal verification commands, the extended saved-results checks, direct S5 alignment and extracted-file checks. |
| `regenerate_figures.py` | Regenerate the two result plots in `generated_figures/`. |
This workflow requires no raw dataset, GPU, or model training. It verifies the supplied numerical records; it does not regenerate raw-data features or re-evaluate model checkpoints. See the [validation report](docs/VALIDATION_REPORT.md) for the verification scope.
## Analyses and source files
| Analysis | Notebook | Saved results |
|---|---|---|
| State-aware MLP and XGBoost baselines, initial-state controls, and matched GNN comparison | [State-aware baselines](notebooks/E9_State_Aware_Baselines.ipynb) | [Baseline records](results/principal/e9/) |
| Controlled updates of global, status, and structural feature families | [Feature-family controls](notebooks/E10_State_Feature_Families.ipynb) | [Feature-family records](results/principal/e10/) |
| Real, active-shuffled, and no-edge adjacency with retained physical-degree and semantic inputs | [Adjacency controls](notebooks/E11_Canonical_Degree_Adjacency.ipynb) | [Adjacency records](results/principal/e11/) |
Experiment identifiers in filenames provide stable links between notebooks, protocols, and exported records. The baseline comparison and adjacency control use separately trained GNN references; use the reference scores from the corresponding analysis.
The collections contain 150 baseline records, 300 feature-family records, and 210 adjacency-control records. The feature-family collection includes 120 verified baseline endpoints and 180 newly trained fits; reused endpoints are not independent replications. The adjacency collection contains 30 real-adjacency, 150 shuffled-adjacency, and 30 no-edge fits.

## Additional analyses (Supplementary Sections S5-S6)

| Section | Materials | Scope |
|---|---|---|
| S5 | [Input-resolution audit](additional_analyses/resolution_audit/README.md) | Standalone NumPy/pandas code, 2,271 state records and ten product summaries. Rebuilding features requires the external KIT CSVs. |
| S6 | [Recorded-action-group pilot](additional_analyses/action_group_pilot/README.md) | Self-contained notebook, source, 72 trained checkpoints, 90 unique candidate-score exports and 180 evaluation records including reuse and deterministic heuristics. |
| Download | [Additional_Analyses.zip](supplementary/Additional_Analyses.zip) | The complete supplied additional-analysis archive, containing the extracted analyses. |

The extracted folders make the code and results directly browsable. The download ZIP contains those same analyses, including the nested pilot archive; it is a distribution copy, not another experiment. See the [additional-analysis guide](additional_analyses/README.md) and [integration report](docs/INTEGRATION_REPORT.md).

S5 reports representation-conditioned exact-reference bounds. S6 is an exploratory MLP pilot; recorded-action-group and exact-operation metrics have different targets. Neither analysis replaces E9-E11 or establishes engineering feasibility or planning success. The pilot's internal `SharedComponent` label denotes binary any-overlap rather than the historical overlap-count heuristic.
## Extended analyses: structural and temporal action observability (S8–S10)

The [extended reproducibility guide](supplementary/observability/README.md) links five browsable experiment packages, the [distribution archive](supplementary/observability/ESM_2.zip), source tables and plotting code. The extension investigates exact action resolution, structural/history factorial contrasts, all-candidate crossings, history ablation, synthetic deletion processes and a six-condition exploratory recency ranking pilot.

The pilot uses one seed and a different feature schema and training budget from E9–E11; do not pool their scores. The exact WL audit is not the numerical graph representation used in the pilot. Resolution bounds are ideal target-conditioned quantities, not achieved ranking performance. A direct comparison with the supplied original S5 saved rows confirms exact agreement for all 2,271 states on candidate counts and the three common target multiplicities. This is a saved-record check, not a feature-vector or full partition comparison.

Run `python supplementary/observability/verify_extended.py` to verify the extended archive alone. The root `verify_all.py` also verifies the extracted copies and S5 alignment. The original dataset remains external.

## Dataset and model training

Obtain the EV battery disassembly dataset from Karlsruhe Institute of Technology:

**<https://doi.org/10.35097/emz24pksshndq468>**

The dataset is distributed by its publisher and is not included here. [Dataset instructions](data/README.md) identify the four required CSV files and their SHA-256 hashes.

The notebooks support Google Colab. Run their numbered cells in order and set the dataset and output paths. A GPU is recommended for neural training.
- The baseline notebook enables full training by default.
- The feature-family notebook requires enabling its full-run cell. Its reference-reuse mode requires the baseline export; a fresh-training mode is also documented.
- The adjacency notebook enables full training by default and supports fresh training without supplied reference checkpoints.
For Colab, use the notebook setup cells. For local execution, install `requirements-training.txt` and adapt Colab-specific Drive mounting and paths. Follow the [detailed reproduction instructions](docs/reproducibility.md) for the analysis-specific settings.
[Recorded software environments](configs/recorded_environments.json) list the package versions captured in the reported runs. Training requirements provide dependency ranges rather than an exact environment lock; numerical outputs may vary with software and hardware. Saved protocols in each results directory specify the corresponding experimental settings.
## Evaluation and statistical analysis

Neural-training seeds are 17, 29, and 43. Results are averaged across training seeds and, where applicable, five shuffle realizations within each product, then averaged with equal weight across the ten held-out products.
The designated Hits@1 comparisons use exact two-sided product-level sign-flip tests over all 1,024 sign assignments. Holm correction is applied separately to the four baseline, six feature-family, and two adjacency comparisons. Descriptive bootstrap intervals use 10,000 product resamples with seed 20261003.
Protocol files and the [reproduction instructions](docs/reproducibility.md) specify randomization settings, comparisons, and interpretation limits, including overlapping training folds and the sign-exchangeability assumption.
## Checkpoints and original exports

For the principal E9-E11 experiments, the source tree contains protocols, fit summaries, per-state ranking metrics, diagnostics, and analysis scripts. Their optional original model-weight and full-export bundle is not included in this repository snapshot. The commands above verify their reported aggregate results from the included saved-state records without requiring checkpoints. The separate S6 pilot's 72 checkpoints and candidate-score exports are included under `additional_analyses/action_group_pilot/results/`.

If the optional original-export bundle is available separately, its integrity can be checked with:
```bash
python scripts/verify_original_exports.py /path/to/EV_Final_Experiment_Exports.zip
```

This checks archive identities, integrity, and available saved model/state checksums without loading model weights. Archive hashes are recorded in [the source manifest](provenance/source_archives.json). Original exports contain per-state ranking metrics; per-candidate GPU score vectors were not exported.
## Repository guide
| Location | Contents |
|---|---|
| `notebooks/` | Notebooks for the three principal analyses. |
| `results/principal/` | Protocols, fit records, per-state metrics, diagnostics, and aggregate results. |
| `results/audits/` | Numerical checks and CPU sensitivity records. |
| `configs/` | Protocol summary and recorded software environments. |
| `scripts/` | Integrity checks, statistical verification, and figure generation. |
| `provenance/` | Source hashes and file-integrity records. |
| `figures/published/` | Supplied result figures. |
| `data/` | Dataset retrieval and integrity instructions. |
| `docs/` | Detailed reproduction instructions and validation documentation. |
| `additional_analyses/` | Extracted S5 resolution audit and S6 recorded-action-group pilot. |
| `supplementary/` | Original additional-analysis ZIP and the observability analyses with browsable code and results. |
Additional supporting notebooks, results, and scripts are retained in the `historical/` subdirectories. Their relationship to the principal analyses and supplementary results is documented in the [provenance guide](docs/PROVENANCE.md).
## Citation and license

The repository contains research software and saved experimental records. Code is distributed under the [MIT license](LICENSE); the original license notices are retained. The external dataset remains subject to its publisher's terms. 
