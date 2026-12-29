# Longitudinal Evaluation of Wearable-Based Menstrual Hormone Estimation Across a Two-Year Interval

## Trace a reported result

[Original Ridge code](mcphases_frozen_analysis.py) · [Robustness analyses](mcphases_posthoc_robustness_checked.py) · [Heart-rate-only analysis](mcphases_revision_sensitivity.py) · [Paired comparison code](paired_replay/mcphases_paired_replay.py) · [Saved errors](paired_replay/07_reproduced_metrics_descriptive95.csv) · [Paired differences](paired_replay/08_paired_model_comparisons_descriptive95.csv)

**Quick check.** From a checkout of this repository, run `python scripts/check_revision.py` (Python 3.10+, standard library only). The [checker](scripts/check_revision.py) reads source fingerprints and saved summaries. It does not open study records, train a model, recalculate bootstrap intervals or modify files. Use the original line endings: a checkout that converts LF to CRLF changes the SHA-256 fingerprints.

| Question | Where to look | What to check |
| --- | --- | --- |
| Who entered the analysis? | [Eligibility](paired_replay/01_eligibility_counts.csv) and [cleaning](paired_replay/02_cleaning_aggregates.csv) | The temporal and independent designs have different training cohorts but the same 2024 test participants. |
| What was the original primary result? | [Original comparisons](results/frozen_analysis_20261008_192018/06_confirmatory_baseline_comparisons.csv) and [joint decision](results/frozen_analysis_20261008_192018/06_confirmatory_decision.json) | Retain the original joint criterion. Later comparisons are not new primary tests. |
| What was the error for a fixed value, heart rate alone, or heart rate plus steps? | [Metrics](paired_replay/07_reproduced_metrics_descriptive95.csv) | Filter by `experiment`, `target`, `estimator` and `metric=PB_MAE`. This averages each person's error first. |
| Did adding heart rate and steps reduce error relative to the log-scale intercept? | [Paired comparisons](paired_replay/08_paired_model_comparisons_descriptive95.csv) | `reference=intercept_only_log`, `candidate=ridge_core`. Positive means lower model MAE. Use the paired interval, not the difference of marginal limits. |
| How much did errors vary across participants and predictions vary within participants? | [MAE distribution](paired_replay/09_participant_MAE_distribution_summaries.csv) and [within-person variation](paired_replay/10_prediction_variation_summaries.csv) | Summaries only. These files cannot recover individual daily predictions or establish surge timing. |
| How do we check an archived estimate? | [Reproduction checks](paired_replay/06_reproduction_checks.csv) and [run record](paired_replay/run_manifest.json) | The checker verifies the saved comparisons and the direction of each paired error difference. It does not independently validate the models. |

**Version policy.** Cite the exact Git commit associated with the analysis, not a moving branch. Keep original outputs unchanged. For a revised analysis record the input release, cohort, comparator, script, settings and the old and new result. A text-only change does not require refitting. Figure numbering in historical plotting scripts belongs to the corresponding release; match the result by estimator and metric, not by number alone.

Analysis code and aggregate results accompanying the revised manuscript.

Manuscript authors: **Negin MELEK**, **Mesut MELEK** and **Mehmet Güvercin**, Gümüşhane University, Türkiye.

## Study and interpretation

This retrospective secondary analysis evaluates a fixed prediction pipeline developed on mcPHASES Round 1 (2022) and applied unchanged to Round 2 (2024). It does not assume that a useful wearable–hormone relationship was established in Round 1 and subsequently lost over time.

The original primary targets are urinary LH (mIU/mL) and E3G (ng/mL). The primary wearable core consists of heart-rate median, heart-rate IQR, and retained-step sums from completed days d−7 through d−1. The original frozen Ridge analysis, eligibility, co-primary criterion, and results are unchanged. No externally registered or independently public time-stamped protocol is available. The revised manuscript therefore uses "original frozen primary analysis"; the historical `confirmatory` labels in scripts and archived filenames identify the original analysis sequence and are retained for provenance. Resting heart rate and sleep are excluded from the core; computed temperature, HRV, and respiration are originally planned secondary extensions. No same-day wearable information or hormone-derived predictors enter these wearable models.

The temporal experiment evaluates returning participants across periods. The originally planned participant-independent experiment trains on 22 Round-1-only participants and tests on 20 returning Round 2 participants. In the temporal training data, 41 of 42 released Round 1 participants are eligible, including 19 of the 20 eventual test participants.

The joint LH/E3G co-primary criterion was not met. The original temporal LH model was close to the feature-free log-scale intercept comparator, and within-participant tracking was weak. A reviewer-motivated, post hoc HR-only sensitivity reduced E3G point error, but all four HR-only comparisons with the corresponding log-scale intercept had descriptive 95% intervals including zero. These results do not establish biological signal decay, clinical hormone monitoring, or ovulation forecasting. Cross-period physiology, adherence, sensor processing, and hormone-assay differences cannot be separated here.

## Analysis code

| Script | Role |
| --- | --- |
| `mcphases_frozen_analysis.py` | Original frozen primary Ridge analysis, originally planned participant-independent experiment, and originally planned secondary analyses. Preserved byte-for-byte. |
| `mcphases_posthoc_robustness_checked.py` | Previously completed post hoc Elastic Net, RBF-SVR, and random forest analyses on the unchanged HR+steps core. Preserved byte-for-byte. |
| `mcphases_revision_sensitivity.py` | Reviewer-motivated post hoc HR-only Ridge sensitivity, original Round 1 development-score comparisons, and aggregate hormone distributions. |

The added sensitivity script imports the exact original module. Its HR-only models retain all original HR+steps seven-prior-day eligibility requirements; dropping step-derived predictor columns does not add participants or days. Training-fold imputation, participant-weighted scaling and fitting, grouped folds, lagging, log1p targets, inverse transformation, zero truncation, baseline construction, and participant bootstrap logic reuse the original implementation. All four new pipelines are fitted and frozen before their additional Round 2 scoring. The original Round 2 findings were already known when this post hoc sensitivity was planned; it is not a fresh primary test.

## Completed aggregate results

The `results/` directories contain the completed CSV and JSON outputs, including run manifests, model settings, convergence diagnostics, counts, and file fingerprints:

- `frozen_analysis_20261008_192018/`: original primary and originally planned-secondary results.
- `robustness_analysis_20261009_122457/`: completed alternative-regressor analyses.
- `revision_sensitivity_20261209_165933/`: completed reviewer-motivated HR-only analysis and Round 1 diagnostics.
- `execution_check_20261008_162102/`: aggregate pre-model execution-audit outputs.

These are the original completed output files, not results of a new model run performed for this repository update. The original module is also included in the frozen-results directory because the robustness script validates and imports that exact archived source.

Important result files include:

- Frozen `06_confirmatory_baseline_comparisons.csv`: paired 97.5% co-primary intervals; `06_confirmatory_decision.json` retains `joint_primary_supported=false`.
- Frozen `09_secondary_comparisons.csv`: original paired secondary comparisons, including Ridge versus the intercept-only log-scale specification historically labeled `missingness_only`.
- Robustness `11_compact_comparison.csv`: baseline, original Ridge, and all three alternative regressors for both experiments and targets.
- Sensitivity `05_R1_completed_core_reference.csv` and `06_R1_core_baseline_point_comparisons.csv`: original selected Round 1 grouped OOF scores and fold-training comparator point differences.
- Sensitivity `14_R2_HR_only_comparisons.csv`: paired descriptive HR-only comparisons with median and log-intercept controls.
- Sensitivity `15_R2_core_vs_HR_only_point_changes.csv`: matched-observation point differences against original Ridge; the paired intervals are now available in the separate replay below.
- Sensitivity `16_R2_compact_comparison.csv`: both experiments, both targets, and all four relevant original/new specifications.

Round 1 out-of-fold scores guided hyperparameter selection. They describe model development and do not provide independent validation.

## Supplementary Code S1 — 26 December 2026

The [fixed-setting replay](paired_replay/) refitted 20 previously selected Round 1 models without retuning. All [112 checks against archived errors](paired_replay/06_reproduction_checks.csv) passed. The replay used the same 20 Round 2 participants and 1,677 days per target to calculate [56 paired MAE comparisons](paired_replay/08_paired_model_comparisons_descriptive95.csv). A positive difference favors the candidate.

The descriptive 95% intervals use 10,000 paired participant resamples with models held fixed. They exclude training and model-selection uncertainty and are unadjusted for multiple comparisons. The original 97.5% intervals and unmet joint primary criterion remain unchanged. Files 09 and 10 summarize participant errors and prediction variability. The replay did not recover Round 1 out-of-fold predictions.

Run these checks from the repository root. The figure script requires Matplotlib and writes its outputs to a separate directory.

```bash
python paired_replay/mcphases_paired_replay.py --self-test
mkdir -p plots
python paired_replay/reporting/build_figure3.py --metrics paired_replay/07_reproduced_metrics_descriptive95.csv --output plots/figure3.pdf
```

Only an authorized local copy of mcPHASES v1.0.0 is suitable for the full replay. See the [recorded environment](paired_replay/run_manifest.json). Preserve file bytes when downloading because the replay verifies source and configuration checksums.

```bash
python paired_replay/mcphases_paired_replay.py --data "/path/to/mcphases" --memory 4GB --run-fixed-replay
```

## Aggregate reporting correction (9 December 2026)

Use `reporting_views/` when inspecting calibration of constant Round 2 comparators. In two completed aggregate metric files, numerical cancellation in the raw-moment variance calculation produced finite bootstrap calibration intervals for the globally constant E3G log-intercept comparator, despite undefined point calibration. Both calibration coefficients are unidentified for constant predictions. Four affected rows appear in the original secondary file and are repeated in the later sensitivity file (eight exported rows in total).

The separate reporting views mark the point and interval cells undefined and set valid calibration draws to zero. `reporting_views/reporting_corrections.csv` records every affected row and its original values. **No MAE, RMSE, bias, correlation, baseline comparison, co-primary decision, model, or original archived file is changed.** Elastic Net LH calibration and correlations were already undefined in the completed robustness outputs. Round 1 pooled OOF fold-specific constants can differ across folds and are not masked by this rule.

The following utility reads completed aggregate CSVs only; it does not access raw data, import estimators, fit or score a model, or recompute a bootstrap:

```powershell
python .\scripts\build_reporting_views.py --output ".\reporting_views_reproduced_NEW"
```

The original analysis scripts are preserved byte-for-byte. Reproducing their historical outputs can reproduce this calibration reporting artifact; apply the separate view utility rather than editing the originals.

## Descriptive cycle-proxy coverage

`results/gate2_audit_20261008_102953/` contains three retained aggregate cycle-proxy audit CSVs, not a new analysis. They describe the released cohorts before core eligibility. Phase-label onset-bounded interval proxies total 76 in Round 1 and 38 in Round 2; these are **not verified ovulatory cycles or LH-surge counts**. Round 2 has no usable bleeding-diary states for this audit method. Hormone-associated phase labels were used only for aggregate description, never as predictors, model eligibility, or tuning inputs.

## Data access and privacy

The study uses **mcPHASES, version 1.0.0**, available through PhysioNet: https://doi.org/10.13026/zx6a-2c81.

Raw participant-level data are restricted-access. Obtain authorized access directly through PhysioNet and comply with the applicable data use agreement. No raw participant-level data, participant identifiers, individual trajectories, observation-level predictions, or fitted models are redistributed here. The scripts analyze local copies and save aggregate outputs; they contain no participant-data upload step.

The audit identified conflicts in 46.6% of Round 2 step timestamp keys, compared with none in Round 1. Conservative exclusions and complete seven-day history eligibility do not establish complete daily capture or minimum wear time. The HR-only sensitivity retains the same selected population and does not identify the cause of the period differences.

## Environment

Python 3.10 or later is required by the scripts. The completed analyses recorded **Python 3.12.3**, DuckDB **1.5.6**, NumPy **1.26.4**, pandas **2.2.2**, SciPy **1.13.1**, and scikit-learn **1.9.1**. Each original run manifest is the authoritative record of its runtime. `requirements-recorded.txt` lists these recorded dependency versions. They are reported as executed, not replaced with currently installed or latest versions.

## Synthetic checks

These commands use synthetic data and do not access restricted mcPHASES records:

```powershell
python .\mcphases_frozen_analysis.py --self-test
python .\mcphases_posthoc_robustness_checked.py --self-test
python .\mcphases_revision_sensitivity.py --self-test
```

## Local reproduction

The completed aggregate results can be inspected without training a model. With authorized local raw data, the added sensitivity can use the archived original results directly:

```powershell
python .\mcphases_revision_sensitivity.py --data "D:\New paper\mcphases" --frozen ".\results\frozen_analysis_20261008_192018"
```

This runs the four **new HR-only** models and uses the original Ridge results read-only; it does not refit the original primary core. It first stops without fitting if the exact input fingerprints or eligibility counts differ:

| Target | Temporal Round 1 | Round-1-only training | Round 2 test |
| --- | --- | --- | --- |
| LH | 2,981 days / 41 participants | 1,451 days / 22 participants | 1,677 days / 20 participants |
| E3G | 2,980 days / 41 participants | 1,451 days / 22 participants | 1,677 days / 20 participants |

For independent reproduction of the original analysis, use a new output directory and retain the completed reference directory unchanged:

```powershell
python .\mcphases_frozen_analysis.py --data "D:\New paper\mcphases" --out "D:\New paper\frozen_reproduction_NEW"
```

The previously completed alternative-regressor analysis can likewise be reproduced locally using the archived reference:

```powershell
python .\mcphases_posthoc_robustness_checked.py --data "D:\New paper\mcphases" --ridge-results ".\results\frozen_analysis_20261008_192018"
```

No models were trained on restricted data while preparing this repository update. Reproduction does not authorize changes to the frozen protocol, eligibility, features, grids, or the use of Round 2 outcomes for redevelopment.

## License

The source code is released under the existing MIT License. This repository's source-code license does not grant access to or change the restrictions governing the mcPHASES dataset.
