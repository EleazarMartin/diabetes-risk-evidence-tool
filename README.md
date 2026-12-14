# Diabetes Risk Evidence Tool

[![Project quality](https://github.com/EleazarMartin/diabetes-risk-evidence-tool/actions/workflows/quality.yml/badge.svg)](https://github.com/EleazarMartin/diabetes-risk-evidence-tool/actions/workflows/quality.yml)
[![Release](https://img.shields.io/github/v/release/EleazarMartin/diabetes-risk-evidence-tool)](https://github.com/EleazarMartin/diabetes-risk-evidence-tool/releases/latest)
[![License](https://img.shields.io/github/license/EleazarMartin/diabetes-risk-evidence-tool)](LICENSE)

**CMOR 438 / INDE 577 — Data Science & Machine Learning, Rice University (Fall 2026)**
Solo final project by Eleazar Martin, built on the course project template.

This repository turns the CDC Diabetes Health Indicators survey (BRFSS 2015)
into a tested, reproducible public-health evidence tool. It asks three
questions of the same 253,680-respondent dataset:

1. **Screening (classification).** How well can inexpensive survey answers
   flag likely diabetes (`Diabetes_binary`), and where does a screen built on
   them fail? — [`notebooks/02`](notebooks/02-diabetes-screening-classification.ipynb)
2. **Burden (regression).** Can we predict self-reported poor-physical-health
   days (`PhysHlth`), and does nonlinear structure actually help? —
   [`notebooks/03`](notebooks/03-physical-health-burden-regression.ipynb)
3. **Profiles (unsupervised).** Do respondents fall into stable, interpretable
   risk profiles that could guide outreach? —
   [`notebooks/04`](notebooks/04-risk-profiles-unsupervised.ipynb)

Every algorithm used in the notebooks is implemented from scratch in the
package (`src/dsm_project/algorithms/student/`), unit-tested, and compared
against scikit-learn references where the course calls for it.

## Headline findings

- **Classification:** six classifiers land within CV noise of each other
  (ROC-AUC 0.789–0.823), so the simplest — logistic regression — is promoted.
  Threshold tuning lifts balanced accuracy from 0.57 to 0.74. The honest
  failure finding: recall for respondents under 50 stays near 0.55, so this
  screen under-serves exactly the group cheap early screening should help.
- **Regression:** the verdict reverses. A random forest (RMSE 6.37) clearly
  beats the linear model (6.73, ~2 CV σ) and the median baseline (8.53);
  nonlinearity genuinely helps here. The model under-predicts the chronic
  30-day band by ~15 days, and removing `GenHlth` degrades RMSE 6.73→7.10.
- **Unsupervised:** a k=2 health-burden split is perfectly stable
  (ARI 1.000 across seeds, 0.978 across bootstraps); a k=4 refinement is
  interpretable (healthy / high-burden / older-hypertensive / no-coverage)
  but only moderately stable (0.64±0.29). Cluster diabetes prevalence spans
  2.9%→32.7% against a 13.7% population rate. DBSCAN is reported as an
  evidence-backed negative result on this coarse ordinal geometry, and PCA's
  flat spectrum (17 of 20 components for 90% variance) explains why.

Two of these results came from the process working as intended: a
seed-trapped k-means local minimum caught live led to `n_init` restarts (with
a monotonicity guarantee and tests) in the package, and CI caught two real
fresh-clone bugs before they reached main.

## Notebook-to-algorithm mapping

| Course algorithm | Implementation | Teaching notebook |
| --- | --- | --- |
| Logistic regression (batch gradient descent) | [`student/logistic.py`](src/dsm_project/algorithms/student/logistic.py) `BatchLogisticRegressor` | [02 — screening](notebooks/02-diabetes-screening-classification.ipynb) |
| K-nearest neighbors (classifier) | [`student/neighbors.py`](src/dsm_project/algorithms/student/neighbors.py) `KNearestClassifier` | [02 — screening](notebooks/02-diabetes-screening-classification.ipynb) |
| Decision tree (Gini) | [`student/trees.py`](src/dsm_project/algorithms/student/trees.py) `DecisionTreeGiniClassifier` | [02 — screening](notebooks/02-diabetes-screening-classification.ipynb) |
| Bagging (classification) | [`student/ensembles.py`](src/dsm_project/algorithms/student/ensembles.py) `BaggedTreesClassifier` | [02 — screening](notebooks/02-diabetes-screening-classification.ipynb) |
| Random forest (classification) | [`student/ensembles.py`](src/dsm_project/algorithms/student/ensembles.py) `RandomForestClassifier` | [02 — screening](notebooks/02-diabetes-screening-classification.ipynb) |
| Multilayer perceptron | [`student/neural.py`](src/dsm_project/algorithms/student/neural.py) `MLPBinaryClassifier` | [02 — screening](notebooks/02-diabetes-screening-classification.ipynb) |
| Least squares (closed form) | [`student/least_squares.py`](src/dsm_project/algorithms/student/least_squares.py) `LeastSquaresRegressor` | [03 — burden](notebooks/03-physical-health-burden-regression.ipynb) |
| Linear regression by gradient descent | [`algorithms/linear.py`](src/dsm_project/algorithms/linear.py) `BatchLinearRegressor` (template exemplar) | [03 — burden](notebooks/03-physical-health-burden-regression.ipynb) |
| K-nearest neighbors (regressor) | [`student/neighbors.py`](src/dsm_project/algorithms/student/neighbors.py) `KNearestRegressor` | [03 — burden](notebooks/03-physical-health-burden-regression.ipynb) |
| Decision tree (variance) | [`student/trees.py`](src/dsm_project/algorithms/student/trees.py) `DecisionTreeVarianceRegressor` | [03 — burden](notebooks/03-physical-health-burden-regression.ipynb) |
| Bagging / random forest (regression) | [`student/ensembles.py`](src/dsm_project/algorithms/student/ensembles.py) `BaggedTreesRegressor`, `RandomForestRegressor` | [03 — burden](notebooks/03-physical-health-burden-regression.ipynb) |
| K-means (with `n_init` restarts) | [`student/clustering.py`](src/dsm_project/algorithms/student/clustering.py) `KMeansClusterer` | [04 — profiles](notebooks/04-risk-profiles-unsupervised.ipynb) |
| DBSCAN | [`student/density.py`](src/dsm_project/algorithms/student/density.py) `DBSCANClusterer` | [04 — profiles](notebooks/04-risk-profiles-unsupervised.ipynb) |
| PCA | [`student/decomposition.py`](src/dsm_project/algorithms/student/decomposition.py) `PrincipalComponentAnalysis` | [04 — profiles](notebooks/04-risk-profiles-unsupervised.ipynb) |

All student implementations are exposed through
`dsm_project.algorithms.registry.STUDENT_ALGORITHMS` and imported into the
notebooks through the public package API — no algorithm code lives in a
notebook.

## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/EleazarMartin/diabetes-risk-evidence-tool
cd diabetes-risk-evidence-tool
uv sync
uv run python scripts/setup_project.py
```

The setup script verifies the environment, materializes
`configs/student.toml` from the committed example, and registers the
`DSM Project` Jupyter kernel for the notebooks.

## Data

**Source:** CDC Diabetes Health Indicators (BRFSS 2015), UCI Machine Learning
Repository dataset 891 (doi:10.24432/C53919). 253,680 rows × 22 columns.
**License:** CC0 (public domain). The data is deidentified; see
[`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) for the full data boundary.

The raw CSV is not committed. To reproduce the full-extract results:

```bash
# download diabetes_binary_health_indicators_BRFSS2015.csv from UCI dataset 891
uv run python scripts/prepare_diabetes_data.py path/to/raw.csv
```

The script checksum-verifies the raw file (SHA-256
`19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`), writes
the analysis copy under `data/local/` (gitignored), and emits a small
stratified fixture under `data/fixtures/` (committed). **Everything in this
repository — tests, notebooks, CI — runs end-to-end on the fixture alone**,
so a fresh clone works without the download; committed notebook outputs were
produced on the full extract.

All splits are 75/25 stratified with seed 438.

## Tests

```bash
uv run pytest tests/ --ignore=tests/test_notebooks.py   # package suite (fast)
uv run pytest tests/                                     # + executes every notebook
```

The package suite covers every student algorithm (correctness against
scikit-learn references, edge cases, the k-means restart monotonicity
guarantee), the data contract, experiments, artifacts, and the service. The
notebook suite re-executes each teaching notebook in fixture mode. CI
(`.github/workflows/`) runs lint, both suites, and a container system test on
every pull request.

## Reference pipeline and service

The template's production slice is kept working around the models:

```bash
uv run dsm-project verify                                      # config -> data -> experiment -> artifact -> API
uv run dsm-project --config configs/student.toml promote       # write the promoted screen + burden head
uv run dsm-project serve --artifact artifacts/screening-classifier   # serve a promoted bundle (FastAPI)
docker compose up                                              # same path, containerized
```

The promoted artifacts — a threshold-tuned logistic screen and the random
forest burden head, both student implementations trained through the shared
experiment path — are documented in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

See [`docs/OPERATIONS.md`](docs/OPERATIONS.md) and
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Repository organization

```text
src/dsm_project/        package: algorithms (student/), data, experiments,
                        evaluation, artifacts, service, monitoring, cli
notebooks/              teaching case studies 02-04 (executed outputs committed)
tests/                  pytest suites: per-algorithm, contract, service, notebooks
scripts/                setup, data preparation, training, smoke test
data/                   committed fixture; local full extract (gitignored)
docs/                   dataset card, model card, operations, provenance, decisions
examples/               course reference notebooks from the template (not submissions)
configs/                student.toml.example -> materialized student.toml
```

Work flows through feature branches and reviewed pull requests; see the
merged PR history for the development narrative.

## Limitations

- BRFSS 2015 is **self-reported, cross-sectional survey data**: associations
  only, no causal claims, and the 2015 vintage may not reflect current
  prevalence.
- The promoted screen is a **triage aid, not a diagnostic**; its subgroup
  failure (recall ≈ 0.55 under age 50) is documented rather than solved.
- Most features are **coarse ordinals**, which limits density-based methods
  (the DBSCAN negative result) and caps attainable regression accuracy.
- Cluster labels are descriptive profiles of survey respondents, not clinical
  phenotypes.

## Provenance and license

Built from the CMOR 438 / INDE 577 course template
([`ASSIGNMENT.md`](ASSIGNMENT.md),
[`docs/COURSE_PACKAGE_PROVENANCE.md`](docs/COURSE_PACKAGE_PROVENANCE.md)).
Code is released under the repository [LICENSE](LICENSE); the dataset is CC0.
