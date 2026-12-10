"""Tests for the documented artifact-promotion path.

These tests run entirely on the committed fixture (or the full extract when
present, with small explicit caps) so they stay CI-safe.
"""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.artifacts import load_bundle
from dsm_project.config import load_config
from dsm_project.contracts import TaskKind
from dsm_project.data import load_available_dataset
from dsm_project.experiments import evaluate_supervised_estimator, promote_models
from dsm_project.experiments.promotion import (
    PROJECT_FIXTURE,
    SCREENING_DECISION_THRESHOLD,
)
from dsm_project.service import create_app


def fixture_dataset():
    config = load_config("configs/student.toml")
    dataset, _ = load_available_dataset(config, PROJECT_FIXTURE)
    return dataset, config


# --- decision threshold on the student logistic regressor -----------------


def test_decision_threshold_is_validated() -> None:
    for bad in (0.0, 1.0, -0.2, 1.7):
        with pytest.raises(ValueError, match="decision_threshold"):
            create_student_algorithm(
                "batch_logistic_regression", decision_threshold=bad
            )


def test_lower_threshold_flags_at_least_as_many_positives() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(400, 3))
    targets = (features @ np.array([1.0, -0.5, 0.25]) > 0).astype(float)
    default = create_student_algorithm(
        "batch_logistic_regression", max_iterations=500
    ).fit(features, targets)
    tuned = create_student_algorithm(
        "batch_logistic_regression",
        max_iterations=500,
        decision_threshold=SCREENING_DECISION_THRESHOLD,
    ).fit(features, targets)

    flagged_default = default.predict(features).sum()
    flagged_tuned = tuned.predict(features).sum()
    assert flagged_tuned >= flagged_default
    # The threshold is an estimator parameter, so cloning (pipelines,
    # cross-validation) and the persisted artifact both preserve it.
    assert tuned.get_params()["decision_threshold"] == SCREENING_DECISION_THRESHOLD


# --- training-partition cap through the shared experiment path -------------


def test_train_cap_bounds_training_but_never_the_test_partition() -> None:
    dataset, config = fixture_dataset()
    uncapped = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="classification",
        estimator_name="cap_probe",
        estimator=create_student_algorithm(
            "decision_tree_classifier", max_depth=2, min_samples_leaf=20
        ),
    )
    capped = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="classification",
        estimator_name="cap_probe",
        estimator=create_student_algorithm(
            "decision_tree_classifier", max_depth=2, min_samples_leaf=20
        ),
        train_cap=100,
    )

    assert capped.train_rows == 100
    assert capped.test_rows == uncapped.test_rows


def test_train_cap_rejects_nonpositive_values() -> None:
    dataset, config = fixture_dataset()
    with pytest.raises(ValueError, match="train_cap"):
        evaluate_supervised_estimator(
            dataset,
            config,
            task_name="classification",
            estimator_name="cap_probe",
            estimator=create_student_algorithm(
                "decision_tree_classifier", max_depth=2
            ),
            train_cap=0,
        )


def test_train_cap_supports_regression_tasks() -> None:
    dataset, config = fixture_dataset()
    result = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="regression",
        estimator_name="cap_probe",
        estimator=create_student_algorithm(
            "decision_tree_regressor", max_depth=2, min_samples_leaf=20
        ),
        train_cap=100,
    )
    assert result.train_rows == 100
    assert dataset.tasks["regression"].kind is TaskKind.REGRESSION


# --- end-to-end promotion ---------------------------------------------------


def test_promote_models_writes_both_loadable_bundles(tmp_path: Path) -> None:
    dataset, config = fixture_dataset()
    written = promote_models(
        dataset, config, output_root=tmp_path, train_cap=200
    )

    names = {artifact.name for artifact in written}
    assert names == {"promoted_logistic_screen", "promoted_forest_burden"}
    for artifact in written:
        bundle = load_bundle(artifact.directory)
        promotion = bundle.metadata["promotion"]
        assert promotion["train_cap"] == 200
        assert "selection_evidence" in promotion
        assert np.isfinite(artifact.metric_value)

    screen = load_bundle(tmp_path / "screening-classifier")
    assert (
        screen.metadata["promotion"]["decision_threshold"]
        == SCREENING_DECISION_THRESHOLD
    )
    # The tuned operating point travels inside the persisted estimator, not
    # just the metadata, so the service applies it without special handling.
    student_step = screen.estimator.named_steps["batchlogisticregressor"]
    assert student_step.decision_threshold == SCREENING_DECISION_THRESHOLD


def test_service_serves_the_promoted_screen(tmp_path: Path) -> None:
    dataset, config = fixture_dataset()
    promote_models(dataset, config, output_root=tmp_path, train_cap=200)
    client = TestClient(create_app(tmp_path / "screening-classifier"))

    health = client.get("/health").json()
    assert health["model"] == "promoted_logistic_screen"

    feature_names = client.get("/model").json()["feature_names"]
    row = dataset.observations.loc[0, feature_names].tolist()
    response = client.post("/predict", json={"rows": [row]})
    assert response.status_code == 200
    assert response.json()["predictions"][0] in (0.0, 1.0)
