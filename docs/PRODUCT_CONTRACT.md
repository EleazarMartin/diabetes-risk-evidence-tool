# Product contract

**Product:** Diabetes Risk Evidence Tool — a public-health evidence product
built on the CDC Diabetes Health Indicators (BRFSS 2015) survey extract.

## Users and decisions

**Intended users.** Public-health analysts and student researchers studying
population-level diabetes risk and physical-health burden from behavioral
survey indicators.

**Supported investigations.**

- Which self-reported behavioral, demographic, and access-to-care indicators
  are associated with diagnosed diabetes or prediabetes, and how well do they
  screen for it at population level?
- How many days of poor physical health in a month do respondents with a
  given indicator profile report, and which indicators carry that burden?
- Do respondents form coherent health-risk profiles, and do those profiles
  align with diabetes prevalence when diagnosis labels are withheld from
  fitting and used only as audit evidence?

**Decisions the product must not automate.** Individual medical diagnosis,
treatment, triage, insurance, or eligibility decisions. Predictions describe
survey-population associations, not clinical judgments about a person.

## Dataset suite

One coherent dataset supplies all three tasks.

| Property | Value |
| --- | --- |
| Source | CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015 cleaned extract; UCI ML Repository dataset 891 (doi:10.24432/C53919) |
| License | CC0 1.0 / CDC public-use data |
| Observational unit | One deidentified adult telephone-survey respondent |
| Sampling process | CDC random-digit-dial telephone survey of U.S. adults; this extract is the commonly used 253,680-row cleaned subset |
| Time boundary | Single 2015 cross-section; no respondent appears longitudinally |
| Rows × columns | 253,680 × 22 (plus a synthetic `respondent_id`) |
| Feature availability | All 21 indicators are collected in the same interview; no feature is observed after the targets |
| Targets | `Diabetes_binary` (classification), `PhysHlth` (regression), none (unsupervised) |
| Representativeness limits | Self-reported; excludes undiagnosed diabetes; telephone-survey selection effects; U.S. adults only; 2015 snapshot may not reflect current prevalence |

Full details in `docs/DATASET_CARD.md`.

## Task-algorithm matrix

| Course family | Project task | Applicable? | Mathematical justification | Evidence |
| --- | --- | --- | --- | --- |
| Linear regression | PhysHlth regression | Yes | Continuous-valued (0–30 count) target; affine model is the interpretable association baseline | Instructor exemplar (`batch_linear_regression`) + analytic/least-squares comparison |
| Logistic regression | Diabetes_binary classification | Yes | Binary target; log-odds linear model yields calibrated probabilities for screening | Student implementation; finite-difference gradient check; sklearn comparison |
| Nearest neighbors | Both supervised tasks | Yes | Mixed ordinal/binary features on comparable scales after standardization; local aggregation needs no functional form | Student implementation; hand-computable neighborhood; sklearn comparison |
| Support vector machines and kernels | Diabetes_binary classification | Yes | Binary target; maximum-margin linear separator on standardized features | Student linear SVM (hinge loss); separable-geometry test; sklearn comparison |
| Decision trees | Both supervised tasks | Yes | Axis-aligned splits suit ordinal survey codes without scaling assumptions | Student implementation; hand-computable split; sklearn shallow-tree comparison |
| Ensembles | Both supervised tasks | Yes | High-variance base trees on noisy survey data benefit from bagging/boosting variance reduction | Student bagging/boosting over student trees; single-tree baseline; sklearn comparison |
| Neural networks | Diabetes_binary classification | Yes | Smooth composition can capture interaction effects (e.g., Age × BMI × GenHlth) beyond linear log-odds | Student MLP with backprop; gradient check; logistic baseline comparison |
| Clustering | Risk-profile discovery | Yes | Standardized numeric indicator space admits prototype-based partitioning; labels withheld, used only for audit | Student k-means; hand-computable assignment; stability under resampling; sklearn comparison |
| Dimensionality reduction | Representation of 20 indicators | Yes | Correlated indicators (e.g., GenHlth, DiffWalk, PhysActivity) admit low-rank linear structure | Student PCA; variance/reconstruction identities; sklearn comparison |

No family is excluded. If semester time forces scope reduction, neural
networks and SVM are the documented reduction candidates; the exclusion
argument would be scope, not mathematical incompatibility, and will be
recorded here if taken.

## Evaluation contract

- **Partitions.** 75% development / 25% sealed test, stratified on
  `Diabetes_binary`, `random_state = 438`, fixed before any model fitting.
  Model selection uses cross-validation inside the development partition
  only. The sealed test partition is opened once, after selection rules are
  frozen.
- **Classification metrics.** Balanced accuracy (primary; the 86/14 class
  imbalance makes raw accuracy misleading), ROC-AUC, recall at the screening
  operating point, confusion matrices. Baselines: majority class and a
  single-feature (GenHlth) rule.
- **Regression metrics.** RMSE and MAE (primary: RMSE), against mean- and
  median-baseline predictors. Zero-inflation of PhysHlth is reported and
  examined in failure analysis.
- **Unsupervised evidence.** Silhouette and inertia curves, assignment
  stability under bootstrap resampling, PCA explained-variance and
  reconstruction error; diabetes prevalence per cluster as held-out audit
  evidence never used for fitting.
- **Uncertainty.** Resampled metric spread (cross-validation folds /
  bootstrap) reported alongside point metrics.
- **Subgroup slices.** Metrics reported by Sex, Age band, and Income band to
  surface disparate error rates.
- **Failure thresholds.** A candidate is not promoted if it fails to beat
  both baselines on the primary metric or shows materially worse subgroup
  error than the baseline rule.

## System interfaces

- **Data boundary.** `configs/student.toml` + CSV adapter
  (`src/dsm_project/data/csv_adapter.py`); full data in git-ignored
  `data/local/`; committed stratified 800-row fixture in `data/fixtures/`;
  `scripts/prepare_diabetes_data.py` rebuilds both from the raw public CSV
  and verifies schema, row count, and checksum.
- **Training command.** The template's configured experiment runner, driven
  by the registered student algorithms.
- **Experiment artifact.** Versioned, serialized fitted model + provenance
  under `artifacts/`.
- **Prediction API.** The template FastAPI service serving the promoted
  model's prediction endpoint.
- **User interface.** The template's minimal client against the API.
- **Deployment.** Docker image built from the repository `Dockerfile`;
  `compose.yaml` for local operation.
- **Logs/metrics/alerts.** Structured request logs and prediction-
  distribution monitoring per the template's monitoring module.
- **Rollback.** Re-deploy the previous tagged artifact; documented in
  `docs/OPERATIONS.md`.

## Responsible-use boundary

- **Privacy.** Data are public, deidentified aggregates of survey responses;
  `respondent_id` is synthetic and positional. No attempt to re-identify
  respondents is permitted.
- **Fairness.** Subgroup error reporting (Sex, Age, Income) is part of the
  evaluation contract; the model card must state observed disparities.
- **Misuse.** The tool must not be presented as a diagnostic instrument.
  Outputs are population-level screening evidence over self-reported 2015
  survey data.
- **Uncertainty and oversight.** All reported metrics carry resampled
  uncertainty; any downstream use requires human review by someone with
  public-health domain competence.
- **What success does not prove.** Strong held-out metrics on BRFSS 2015 do
  not establish clinical validity, causal effect of any indicator,
  generalization to the present-day population, or coverage of undiagnosed
  diabetes.
