import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imodels import (HSTreeClassifier, HSTreeClassifierCV, HSTreeRegressor,
                     HSTreeRegressorCV)

MODELS = [HSTreeClassifier, HSTreeClassifierCV, HSTreeRegressor, HSTreeRegressorCV]


@pytest.fixture(scope='module')
def data():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4)
    return X, (X[:, 0] + X[:, 1] ** 2 + rng.randn(200) / 2 > 1).astype(int)


@pytest.mark.parametrize('cls', MODELS)
def test_max_leaf_nodes_reaches_the_tree(cls, data):
    """set_params only stored the number, and the tree kept its 20 leaves"""
    model = cls()
    for max_leaf_nodes in (4, 7):  # the second time, the model is fitted already
        model.set_params(max_leaf_nodes=max_leaf_nodes).fit(*data)
        assert model.estimator_.tree_.n_leaves == max_leaf_nodes
        assert model.get_params()['max_leaf_nodes'] == max_leaf_nodes


@pytest.mark.parametrize('cls', MODELS)
def test_random_state_can_be_set_and_cloned(cls):
    assert cls().set_params(random_state=3).estimator_.random_state == 3
    copy = clone(cls(random_state=3))
    assert copy.random_state == copy.estimator_.random_state == 3


@pytest.mark.parametrize('cls', MODELS)
def test_settings_given_together_with_a_new_estimator(cls):
    tree = DecisionTreeClassifier if 'Classifier' in cls.__name__ else DecisionTreeRegressor
    model = cls().set_params(max_leaf_nodes=4, estimator_=tree(max_depth=5))
    assert model.estimator_.max_leaf_nodes == 4 and model.estimator_.max_depth == 5


@pytest.mark.parametrize('cls', [HSTreeClassifier, HSTreeRegressor])
def test_search_over_max_leaf_nodes(cls, data):
    """every candidate had the same score, since all of them had 20 leaves"""
    search = GridSearchCV(cls(random_state=0), {'max_leaf_nodes': [2, 5, 30]}, cv=3).fit(*data)
    assert len(set(search.cv_results_['mean_test_score'])) == 3
    leaves = search.best_estimator_.estimator_.tree_.n_leaves
    assert leaves == search.best_params_['max_leaf_nodes']
