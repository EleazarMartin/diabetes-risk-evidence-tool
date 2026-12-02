"""Student-owned algorithm implementations.

Add course algorithms here, then expose them through
``dsm_project.algorithms.registry.STUDENT_ALGORITHMS``.
"""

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

__all__ = [
    "BaggedTreesClassifier",
    "BaggedTreesRegressor",
    "BatchLogisticRegressor",
    "DBSCANClusterer",
    "DecisionTreeGiniClassifier",
    "DecisionTreeVarianceRegressor",
    "KMeansClusterer",
    "KNearestClassifier",
    "KNearestRegressor",
    "LeastSquaresRegressor",
    "MLPBinaryClassifier",
    "PrincipalComponentAnalysis",
    "RandomForestClassifier",
    "RandomForestRegressor",
]
