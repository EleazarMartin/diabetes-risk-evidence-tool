# Operations and incident response

The deployable unit is one immutable model bundle served by
`dsm_project.service`. Everything below assumes the promoted artifacts from
`docs/MODEL_CARD.md`.

## Service objectives

This is a course deployment, so objectives are stated to be *checkable*, not
contractual: the `/health` endpoint answers within seconds of container
start; `/predict` handles batches up to 1,000 rows; model quality is pinned
to the promoted bundle's recorded metric (balanced accuracy 0.743 for the
screen, RMSE 6.57 for the burden head) — the service never silently retrains.
Freshness is explicitly *not* an objective: BRFSS 2015 is a fixed snapshot.

## Promotion and deployment

```bash
# 1. Produce the promoted artifacts through the experiment path
uv run dsm-project --config configs/student.toml promote

# 2. Serve one artifact (screen shown; burden head analogous)
uv run dsm-project serve --artifact artifacts/screening-classifier

# 3. Health check
curl -f http://127.0.0.1:8000/health
```

Containerized: `docker compose up` builds the image, which runs `promote`
at build time and serves `artifacts/screening-classifier`. The image carries
only the committed CI fixture, so its baked screen is a structural stand-in
that proves the path end-to-end (this is what CI's container system test
exercises). A real deployment mounts full-extract bundles over the baked
ones:

```bash
docker run --publish 8000:8000 \
  --volume "$(pwd)/artifacts:/app/artifacts:ro" dsm-project:latest
```

**Promotion evidence:** each bundle's `metadata.json` carries its held-out
metric, training cap, operating point, and a pointer to the notebook whose
documented production decision promoted it. A bundle without a `promotion`
block is not a promoted artifact and must not be deployed.

**Rollback:** bundles are immutable directories. Keep the previous bundle;
rolling back is re-running `serve --artifact` (or remounting) against it.
Schema compatibility boundary: a bundle binds its exact `feature_names`
order; the API rejects rows of any other width with HTTP 422.

## Logs and metrics

Structured logs (see `dsm_project.monitoring`) record per prediction:
`request_id`, `model_name`, and `row_count`. Raw feature rows and predictions
are **not** logged — BRFSS rows are public, but the habit generalizes to data
boundaries where logging records would be a breach. Metrics worth watching in
any real deployment, derivable from the prediction stream:

- flagged share of the screen (promotion-time reference ≈ 39% at t* = 0.12)
- burden-head prediction distribution (reference: heavy mass near 0,
  secondary mass near 30)
- request error rate (422s indicate schema drift in the caller)

## Alerts and diagnosis

| Signal | Threshold | First diagnostic step | Likely hypotheses |
| --- | --- | --- | --- |
| `/health` failing | any | `docker logs` / service stdout | bundle missing or incomplete (load_bundle raises) |
| Flagged share drift | outside 30–50% sustained | compare caller feature summaries to the dataset card schema | caller schema drift; population shift; wrong artifact mounted |
| 422 rate spike | > 1% of requests | log the caller's row widths | caller feature-order or width mismatch |

Owner and escalation path: the project maintainer (solo project) — escalation
is an issue on the repository.

## Incident record — CI fixture-size sampling failure (2026-12-02)

- **Timeline:** PR #13's first CI run failed: the unsupervised notebook
  sampled 5,000 rows for a silhouette computation from the 800-row fixture,
  which is impossible without replacement. Local runs had always used the
  full extract, so the failure appeared only in CI's fixture mode.
- **Competing hypotheses:** (a) flaky CI; (b) notebook bug reachable only in
  fixture mode; (c) fixture itself malformed.
- **Evidence:** the traceback pinned (b): a fixed subsample size, data-size
  independent. The fixture validated cleanly against its schema tests.
- **Mitigation:** cap the silhouette subsample at the data size
  (commit `bac9a0f`), and adopt the practice of executing every notebook
  locally in fixture mode (`data/local` hidden) before pushing.
- **Recovery verification:** CI green on the re-run; the fixture-mode local
  check caught a second fresh-clone bug (missing `configs/student.toml`)
  before it ever reached CI, which the setup script now materializes.
- **Follow-up:** the practice is recorded in `CONTRIBUTING`-level workflow:
  fixture-mode execution is part of pre-push verification for notebooks.
