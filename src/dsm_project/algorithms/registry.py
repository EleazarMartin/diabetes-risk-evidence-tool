"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.clustering import KMeansClusterer
from dsm_project.algorithms.student.decomposition import (
    PrincipalComponentAnalysis,
)
from dsm_project.algorithms.student.density import DBSCANClusterer
from dsm_project.algorithms.student.ensembles import (
    BaggedTreesClassifier,
    BaggedTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.least_squares import LeastSquaresRegressor
from dsm_project.algorithms.student.logistic import BatchLogisticRegressor
from dsm_project.algorithms.student.neighbors import (
    KNearestClassifier,
    KNearestRegressor,
)
from dsm_project.algorithms.student.neural import MLPBinaryClassifier
from dsm_project.algorithms.student.trees import (
    DecisionTreeGiniClassifier,
    DecisionTreeVarianceRegressor,
)

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "bagged_trees_classifier": BaggedTreesClassifier,
    "bagged_trees_regressor": BaggedTreesRegressor,
    "batch_linear_regression": BatchLinearRegressor,
    "batch_logistic_regression": BatchLogisticRegressor,
    "dbscan": DBSCANClusterer,
    "decision_tree_classifier": DecisionTreeGiniClassifier,
    "decision_tree_regressor": DecisionTreeVarianceRegressor,
    "k_means": KMeansClusterer,
    "k_nearest_classifier": KNearestClassifier,
    "mlp_binary_classifier": MLPBinaryClassifier,
    "k_nearest_regressor": KNearestRegressor,
    "least_squares_regression": LeastSquaresRegressor,
    "principal_components": PrincipalComponentAnalysis,
    "random_forest_classifier": RandomForestClassifier,
    "random_forest_regressor": RandomForestRegressor,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
