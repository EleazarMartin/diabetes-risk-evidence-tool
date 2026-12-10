"""Promote the documented production candidates through the experiment path.

The teaching notebooks end with explicit production decisions:

- ``notebooks/02-diabetes-screening-classification.ipynb`` promotes a
  threshold-tuned L2-regularized logistic regression as the diabetes screen
  (operating point ``t* = 0.12`` selected on a held-aside threshold
  partition, never the test set).
- ``notebooks/03-physical-health-burden-regression.ipynb`` promotes the
  random forest (15 trees, depth 8) as the physical-health-burden regression
  head, keeping the least-squares coefficients for interpretation.

This module turns those decisions into reproducible artifacts. Both promoted
estimators are the student-owned implementations, fitted and scored through
the same leakage-resistant boundary (:func:`evaluate_supervised_estimator`)
used everywhere else, then persisted with :func:`save_bundle` so the service
can load them. Nothing here re-opens model selection: hyperparameters and the
operating point are frozen to the values documented in the notebooks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset
from dsm_project.experiments.supervised import evaluate_supervised_estimator

#: Operating point selected in notebook 02 on the threshold partition.
SCREENING_DECISION_THRESHOLD = 0.12

#: Committed CI-safe fixture that stands in when the full extract is absent.
PROJECT_FIXTURE = "data/fixtures/diabetes_brfss2015_fixture.csv"

#: Compute boundary documented in notebooks 02-03 for the transparent
#: teaching implementations; promoted artifacts record the cap they used.
DEFAULT_TRAIN_CAP = 30_000


@dataclass(frozen=True)
class PromotedArtifact:
    """One written bundle plus the held-out metric recorded inside it."""

    name: str
    directory: Path
    metric_name: str
    metric_value: float
    train_rows: int
    test_rows: int


def _screening_candidate() -> Any:
    """The promoted screen: scaled batch-GD logistic at the tuned threshold."""

    return make_pipeline(
        StandardScaler(),
        create_student_algorithm(
            "batch_logistic_regression",
            learning_rate=0.5,
            max_iterations=2_000,
            l2=1e-4,
            decision_threshold=SCREENING_DECISION_THRESHOLD,
        ),
    )


def _burden_candidate() -> Any:
    """The promoted regression head: the student random forest."""

    return create_student_algorithm(
        "random_forest_regressor",
        n_estimators=15,
        max_depth=8,
        min_samples_leaf=25,
    )


def promote_models(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    output_root: str | Path = "artifacts",
    train_cap: int | None = DEFAULT_TRAIN_CAP,
) -> tuple[PromotedArtifact, ...]:
    """Fit, score, and persist both documented promotion candidates."""

    # Imported here because the artifacts package itself imports the
    # experiment contracts; a module-level import would be circular.
    from dsm_project.artifacts import save_bundle

    root = Path(output_root)
    plans = (
        (
            "screening-classifier",
            "classification",
            "promoted_logistic_screen",
            _screening_candidate(),
            {
                "decision_threshold": SCREENING_DECISION_THRESHOLD,
                "selection_evidence": (
                    "notebooks/02-diabetes-screening-classification.ipynb"
                ),
                "selection_note": (
                    "Threshold selected on a held-aside partition inside the "
                    "development split; promoted on interpretability and "
                    "operational cost after tying the model-family leaders "
                    "within cross-validation spread."
                ),
            },
        ),
        (
            "burden-regressor",
            "regression",
            "promoted_forest_burden",
            _burden_candidate(),
            {
                "selection_evidence": (
                    "notebooks/03-physical-health-burden-regression.ipynb"
                ),
                "selection_note": (
                    "Random forest beat the interpretable linear model by "
                    "about two cross-validation standard deviations; "
                    "least-squares coefficients retained in the model card "
                    "for interpretation."
                ),
            },
        ),
    )
    written: list[PromotedArtifact] = []
    for directory_name, task_name, model_name, estimator, promotion in plans:
        result = evaluate_supervised_estimator(
            dataset,
            config,
            task_name=task_name,
            estimator_name=model_name,
            estimator=estimator,
            train_cap=train_cap,
        )
        promotion_record = dict(promotion)
        promotion_record["train_cap"] = train_cap
        directory = save_bundle(
            result,
            dataset,
            config,
            root / directory_name,
            promotion=promotion_record,
        )
        written.append(
            PromotedArtifact(
                name=model_name,
                directory=directory,
                metric_name=result.metric_name,
                metric_value=result.metric_value,
                train_rows=result.train_rows,
                test_rows=result.test_rows,
            )
        )
    return tuple(written)
