import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from imodels import AutoInterpretableClassifier
from imodels.util.automl import AutoInterpretableModel

GRID = [{'est': [DecisionTreeClassifier(random_state=0)], 'est__max_leaf_nodes': [2, 3, 8]}]


@pytest.mark.parametrize('n_classes', [2, 3])
def test_every_candidate_gets_a_score(n_classes):
    """The scores were NaN with three classes, or if y was sorted, so the first candidate was always used"""
    X, y = load_iris(return_X_y=True)  # sorted by class
    X, y = X[y < n_classes], y[y < n_classes]
    model = AutoInterpretableClassifier(param_grid=GRID).fit(X, y)
    scores = model.est_.cv_results_['mean_test_score']
    assert np.isfinite(scores).all()
    assert model.est_.best_score_ == scores.max()
    assert np.mean(model.predict(X) == y) > 0.9


def test_default_models_have_a_random_state():
    for grid in (AutoInterpretableModel.PARAM_GRID_DEFAULT_CLASSIFICATION,
                 AutoInterpretableModel.PARAM_GRID_DEFAULT_REGRESSION):
        for candidate in grid:
            assert candidate['est'][0].random_state == 42, candidate
