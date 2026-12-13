# Course package provenance

## Reviewed dependency

- **Upstream:** `RandyRDavila/Data-Science-Machine-Learning-Fall-2026`
  (the `rice-dsm` course package and the `projects/final-product-template`
  scaffold this repository was created from).
- **Release tag:** none — the upstream repository has published no tagged
  release as of 2026-12-13, so this project pins the reviewed commit instead.
- **Git commit:** `5ab94ea24f4cf14a5cc0b4f9e9ab20aec1584f84`
  (`rice-dsm` version `0.1.0` at review time).
- **Lockfile revision:** not applicable — `rice-dsm` is not an installed
  dependency (see below). This repository's own `uv.lock` is the complete
  dependency record; every release verifies against it with
  `uv sync --locked`.

**Relationship.** This repository *vendors and adapts* the course scaffold
rather than importing `rice_dsm` at runtime: `pyproject.toml` declares no
dependency on it, and nothing under `src/` imports it. The scaffold was
instantiated once at project creation and has evolved here under this
repository's own tests and CI. Upstream changes therefore do not propagate
automatically; the commit above records exactly which upstream state was
reviewed.

## Shared components used

Inherited from the course template and kept (adapted where noted):

- **Project scaffold:** `pyproject.toml`/`uv` layout, `dsm-project` CLI shape
  (`verify`, `train-example`, `serve`), FastAPI service (`service/`),
  monitoring/logging schema (`monitoring/`), artifact bundle format
  (`artifacts/`), experiment interfaces (`experiments/supervised.py`
  `fit_supervised_candidate` / `evaluate_supervised_estimator`,
  `experiments/unsupervised.py`), configuration and data contracts
  (`config.py`, `contracts.py`, `data/`), and the quality / system-test /
  release CI workflows.
- **Reference exemplars:** `algorithms/linear.py` (`BatchLinearRegressor`,
  the course's gradient-descent teaching exemplar) and
  `algorithms/baselines.py`.
- **Process documents:** `ASSIGNMENT.md`, `docs/PRODUCT_CONTRACT.md`, and
  this document's template.

The course's reference ML implementations (`rice_dsm.ml`) were **not**
copied; the algorithms here are independent implementations written against
the course's interfaces (scikit-learn estimator conventions).

## Local extensions

Project-specific work, and why it lives here rather than upstream:

- **`algorithms/student/`** — the eleven from-scratch algorithm families
  (logistic, neighbors, trees, ensembles, neural, least squares, clustering,
  density, decomposition) plus `algorithms/registry.py`. Course deliverable:
  this *is* the student work the shared platform exists to host per project.
- **`experiments/promotion.py` and the `promote` CLI command** — freezes this
  project's documented production decisions (threshold-tuned logistic screen,
  forest burden head); the decisions are dataset-specific, so they do not
  generalize upstream.
- **`decision_threshold` on `BatchLogisticRegressor`, `train_cap` in
  `evaluate_supervised_estimator`, `n_init` restarts on `KMeansClusterer`,
  and the `promotion` metadata block in bundles** — generic mechanisms that
  *could* be upstreamed; kept here because upstream is not accepting
  contributions during the course and this repository must stand alone for
  grading.
- **Diabetes data boundary** — `scripts/prepare_diabetes_data.py`
  (checksum-gated ingestion), the committed CI fixture with full-extract
  fallback (`data/availability.py`), `configs/student.toml`, and
  `docs/DATASET_CARD.md`: all specific to the BRFSS 2015 extract.
- **Teaching notebooks 02–04 and their executed findings.**

## Reproducibility statement

Clean-environment installation and verification (no upstream package is
resolved, so the proof is this repository's own lock and suite):

```bash
git clone https://github.com/EleazarMartin/diabetes-risk-evidence-tool
cd diabetes-risk-evidence-tool
uv sync --locked                      # exact dependency set from uv.lock
uv run python scripts/setup_project.py
uv run pytest -q                      # full suite, fixture mode on a fresh clone
uv run dsm-project --config configs/student.toml promote   # rebuild promoted bundles
```

The release workflow (`.github/workflows/release.yml`) runs this same
sequence on every `v*` tag before publishing distributable artifacts with
their SHA-256 checksums. To audit the reviewed upstream state:
`git clone https://github.com/RandyRDavila/Data-Science-Machine-Learning-Fall-2026 && git checkout 5ab94ea24f4cf14a5cc0b4f9e9ab20aec1584f84`.
