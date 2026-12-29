"""Settings given to the hierarchical shrinkage models have to be used."""

import numpy as np
import pytest
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imodels import (HSTreeClassifier, HSTreeClassifierCV, HSTreeRegressor,
                     HSTreeRegressorCV)

MODELS = [HSTreeClassifier, HSTreeClassifierCV, HSTreeRegressor, HSTreeRegressorCV]


def _data():
    rng = np.random.RandomState(0)
    X = rng.randn(150, 4)
    return X, (X[:, 0] + rng.randn(150) > 0).astype(int)


@pytest.mark.parametrize("cls", MODELS)
def test_random_state_reaches_the_estimator(cls):
    """random_state was dropped unless max_leaf_nodes was given as well"""
    assert cls(random_state=3).estimator_.random_state == 3
    assert cls(random_state=3, max_leaf_nodes=5).estimator_.random_state == 3


@pytest.mark.parametrize("cls", MODELS)
def test_estimator_keeps_its_own_random_state(cls):
    """max_leaf_nodes used to reset the estimator's random_state to None"""
    tree = DecisionTreeClassifier if "Classifier" in cls.__name__ else DecisionTreeRegressor
    model = cls(tree(random_state=3), max_leaf_nodes=5)
    assert model.estimator_.random_state == 3


@pytest.mark.parametrize("scheme", ["node_based", "leaf_based", "constant"])
@pytest.mark.parametrize("cv_cls, hs_cls, tree_cls, loss", [
    (HSTreeClassifierCV, HSTreeClassifier, DecisionTreeClassifier, log_loss),
    (HSTreeRegressorCV, HSTreeRegressor, DecisionTreeRegressor, mean_squared_error),
])
def test_cv_scores_the_requested_scheme(cv_cls, hs_cls, tree_cls, loss, scheme):
    """reg_param was always chosen for node_based shrinkage, whichever scheme was fitted"""
    X, y = _data()
    reg_params = [0.1, 1, 10]
    tree = tree_cls(max_leaf_nodes=20, random_state=0)
    model = cv_cls(tree, reg_params, shrinkage_scheme_=scheme, cv=3).fit(X, y)

    expected = []
    for reg_param in reg_params:
        scores = []
        for train, test in KFold(3).split(X):
            fold = hs_cls(tree, reg_param, scheme).fit(X[train], y[train])
            predictions = (fold.predict_proba(X[test]) if loss is log_loss
                           else fold.predict(X[test]))
            scores.append(loss(y[test], predictions))
        expected.append(np.mean(scores))
    assert np.allclose(model.scores_, expected)
    assert model.reg_param == reg_params[np.argmin(expected)]
