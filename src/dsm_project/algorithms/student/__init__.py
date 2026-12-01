"""Student-owned algorithm implementations.

Add course algorithms here, then expose them through
``dsm_project.algorithms.registry.STUDENT_ALGORITHMS``.
"""

from dsm_project.algorithms.student.logistic import BatchLogisticRegressor
from dsm_project.algorithms.student.neighbors import (
    KNearestClassifier,
    KNearestRegressor,
)

__all__ = [
    "BatchLogisticRegressor",
    "KNearestClassifier",
    "KNearestRegressor",
]
