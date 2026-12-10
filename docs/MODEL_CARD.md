# Model card — promoted artifacts

This card covers the two artifacts promoted behind the project API, written by
`uv run dsm-project --config configs/student.toml promote`:

| Artifact | Directory | Role |
| --- | --- | --- |
| `promoted_logistic_screen` | `artifacts/screening-classifier` | Diabetes screening (classification) |
| `promoted_forest_burden` | `artifacts/burden-regressor` | Physical-health-burden regression |

## Model identity

- **Artifact version:** each bundle's `metadata.json` records `created_at`,
  the training configuration, and a `promotion` block (selection evidence,
  operating point, training cap). Bundles are gitignored and rebuilt by the
  command above; the metadata is the version.
- **Source revision:** the repository commit at which `promote` is run —
  for a release, the tagged commit.
- **Training-data identity:** CDC Diabetes Health Indicators (BRFSS 2015)
  full extract, 253,680 rows, raw-CSV SHA-256
  `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`
  (see `docs/DATASET_CARD.md`). On machines without the extract, `promote`
  falls back to the committed 800-row fixture and says so — a fixture-trained
  bundle is a structural stand-in, never a deployable screen.
- **Configuration identity:** `configs/student.toml` (split seed 438,
  test fraction 0.25).
- **Course package version:** `dsm-final-project 0.1.0`.

## Intended use

- **User:** a public-health analyst sizing community screening or outreach
  programs from inexpensive survey indicators.
- **Population:** non-institutionalized U.S. adults as represented by the
  BRFSS 2015 telephone-survey frame.
- **Outcomes:** `promoted_logistic_screen` flags likely *diagnosed* diabetes
  or prediabetes (`Diabetes_binary`); `promoted_forest_burden` estimates
  self-reported poor-physical-health days in the past 30 (`PhysHlth`).
- **Horizon:** cross-sectional — same-interview association, no forecasting.
- **Prohibited:** individual diagnosis or triage of a specific person;
  clinical decision-making; any causal reading of coefficients or feature
  importances; use on children, non-U.S. populations, or as evidence about
  laboratory-confirmed disease.

## Training and selection

- **Preprocessing:** features used as coded in the extract (see the dataset
  card); the screen standardizes features inside its pipeline, the forest
  consumes raw codes. When `PhysHlth` is the target, `Diabetes_binary` and
  `PhysHlth` are excluded from the feature list.
- **Split boundaries:** stratified 75/25 development/test split,
  `random_state = 438`, identical to every experiment in this repository
  (shared `evaluate_supervised_estimator` path).
- **Compute boundary:** the transparent teaching implementations train under
  a seeded cap of 30,000 training rows (recorded in each bundle's
  `promotion.train_cap`); the test partition is never reduced.
- **Candidates and baselines:** notebook 02 compared six student-implemented
  classifiers against majority-class and one-feature-rule baselines;
  notebook 03 compared six student-implemented regressors against mean and
  median baselines.
- **Selection metric:** balanced accuracy (screen) and RMSE (burden head),
  with ROC-AUC and recall reported alongside.
- **Operating point:** the screen's decision threshold `t* = 0.12` was
  selected on a held-aside partition *inside* the development split
  (never the test set) and is frozen into the promoted estimator
  (`decision_threshold` parameter), so the artifact's label decisions are
  reproducible.
- **Uncertainty:** 5× cross-validated ROC-AUC for the classification leaders
  (forest 0.820 ± 0.008 vs logistic 0.822 ± 0.008); 3-fold CV RMSE for the
  regression finalists (least squares 6.881 ± 0.135, forest 6.553 ± 0.166).
- **Final-test opening:** once per model per notebook, and once more by
  `promote` on the canonical 63,420-row test partition.
- **Why these models:** the classification leaders tied within CV noise, so
  the interpretable log-odds model won on monitoring and explanation cost
  (notebook 02 §9). The forest's regression edge over the linear model
  (≈ 0.35 days RMSE, about two CV standard deviations) is the one place in
  this project where nonlinearity earns its complexity (notebook 03 §9).

## Evaluation

All full-extract numbers; the teaching notebooks hold the figures, code, and
full tables. “Artifact” rows are what the promoted bundle itself records from
the canonical split; notebook rows come from the notebooks' documented
compute-boundary subsamples, which is why they differ slightly.

**Screen (`promoted_logistic_screen`)** — evidence: notebook 02.

| Evidence | Metric | Value |
| --- | --- | --- |
| Artifact (63,420-row test) | balanced accuracy @ t*=0.12 | 0.743 |
| Notebook (8,000-row test) | ROC-AUC | 0.822 |
| Notebook | balanced accuracy @ 0.5 → @ t* | 0.572 → 0.751 |
| Notebook | recall @ t* | 0.823 |
| Notebook | flagged share @ t* | ≈ 39% of the population |
| Baselines | majority class / GenHlth ≥ 4 rule (bal. acc.) | 0.500 / 0.643 |

Subgroup slices (notebook 02 §8): ROC-AUC 0.793 among older vs 0.831 among
younger respondents; 0.768 among lower-income vs 0.824 among higher-income;
**recall collapses to ≈ 0.55 for respondents under 50**, whose prevalence
(≈ 5%) sits furthest below the threshold's implied base rate. The screen adds
the least ranking information where prevalence is already elevated and misses
roughly half the true positives in the youngest group.

**Burden head (`promoted_forest_burden`)** — evidence: notebook 03.

| Evidence | Metric | Value |
| --- | --- | --- |
| Artifact (63,420-row test) | RMSE (days) | 6.57 |
| Notebook (8,000-row test) | RMSE forest / linear / mean baseline | 6.37 / 6.73 / 8.53 |
| Notebook | 3-fold CV RMSE, forest | 6.553 ± 0.166 |
| Notebook | GenHlth-ablation RMSE (linear) | 6.73 → 7.10 |

Banded residuals (notebook 03 §8): the chronic 30-day band is under-predicted
by ≈ 15 days on average — squared-error training compromises toward the large
zero-burden mass. Subgroup error grows roughly in proportion to burden. The
least-squares coefficients are retained in notebook 03 as the interpretable
reading of the association structure.

## Limitations and monitoring

- **Label blind spot:** the target is *diagnosed* diabetes; undiagnosed cases
  sit in the negative class, so measured recall overstates recall against
  true disease. No modeling fix exists inside this dataset.
- **Self-report and vintage:** BRFSS 2015 self-reported survey answers;
  prevalence, behavior, and care access have shifted since.
- **Unsupported inputs:** the API validates feature count, not plausibility;
  out-of-range codes (BMI 405, Age 20 on a 1–13 scale) produce confident
  nonsense. Upstream validation is the caller's obligation.
- **Known failure modes:** under-50 recall ≈ 0.55 (screen); 30-day chronic
  band under-prediction (burden head). Both ship with this card deliberately.
- **Drift and monitoring signals:** flagged share (screen) drifting from the
  promotion-time ≈ 39%; prediction-distribution drift on the burden head;
  subgroup recall if outcome labels become available. The service logs
  request id, model name, and row counts per prediction for exactly this.
- **Rollback:** bundles are immutable directories; redeploy by pointing
  `dsm-project serve --artifact` at the previous bundle
  (see `docs/OPERATIONS.md`).
