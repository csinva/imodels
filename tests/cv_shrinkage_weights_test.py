"""The cross-validated shrinkage models use sample_weight in every fit, score and fold."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imodels import (DecisionTreeCCPClassifier, DecisionTreeCCPRegressor, HSDecisionTreeCCPClassifierCV,
                     HSDecisionTreeCCPRegressorCV, HSTreeClassifier, HSTreeClassifierCV, HSTreeRegressor,
                     HSTreeRegressorCV)

CLF, REG = DecisionTreeClassifier, DecisionTreeRegressor
CV_MODELS = [
    (HSTreeClassifierCV, CLF, {}), (HSTreeRegressorCV, REG, {}),
    (HSDecisionTreeCCPClassifierCV, CLF, {"desired_complexity": 6}),
    (HSDecisionTreeCCPRegressorCV, REG, {"desired_complexity": 6}),
]


def _data(tree):
    X, y = (load_breast_cancer if tree is CLF else load_diabetes)(return_X_y=True)
    return X[:300, :6], y[:300], np.random.RandomState(0).exponential(size=300) ** 2


def _tree(tree):
    return tree(max_leaf_nodes=20, random_state=0)


def _output(model, X):
    return model.predict_proba(X) if hasattr(model, "classes_") else model.predict(X)


@pytest.mark.parametrize("cv_model, hs, ccp, tree", [
    (HSDecisionTreeCCPClassifierCV, HSTreeClassifier, DecisionTreeCCPClassifier, CLF),
    (HSDecisionTreeCCPRegressorCV, HSTreeRegressor, DecisionTreeCCPRegressor, REG),
])
def test_final_tree_of_the_pruned_models_is_weighted(cv_model, hs, ccp, tree):
    X, y, w = _data(tree)
    model = cv_model(_tree(tree), desired_complexity=6).fit(X, y, sample_weight=w)
    pruned = ccp(_tree(tree), desired_complexity=6).fit(X, y, sample_weight=w)
    expected = hs(_tree(tree).set_params(ccp_alpha=pruned.alpha), reg_param=model.reg_param)
    expected.fit(X, y, sample_weight=w)
    assert np.array_equal(model.estimator_.tree_.feature, pruned.estimator_.tree_.feature)
    np.testing.assert_allclose(_output(model, X), _output(expected, X))


@pytest.mark.parametrize("cv_model, hs, tree, loss", [
    (HSTreeClassifierCV, HSTreeClassifier, CLF, log_loss),
    (HSTreeRegressorCV, HSTreeRegressor, REG, mean_squared_error),
])
def test_cross_validation_is_weighted(cv_model, hs, tree, loss):
    X, y, w = _data(tree)
    reg_params = [0.1, 10, 100]
    model = cv_model(_tree(tree), reg_param_list=reg_params, cv=3).fit(X, y, sample_weight=w)
    expected = [np.mean([
        loss(y[test], _output(hs(_tree(tree), reg_param=r).fit(X[train], y[train], sample_weight=w[train]), X[test]),
             sample_weight=w[test]) for train, test in KFold(3).split(X)]) for r in reg_params]
    np.testing.assert_allclose(model.scores_, expected)
    assert model.reg_param == reg_params[int(np.argmin(expected))]


@pytest.mark.parametrize("cv_model, tree, kwargs", CV_MODELS)
def test_a_row_without_weight_is_like_a_missing_row(cv_model, tree, kwargs):
    X, y, _ = _data(tree)
    keep = np.random.RandomState(1).rand(len(y)) < 0.6
    keep[200:] = False  # leaves the last fold of the full data without any weight
    weighted = cv_model(_tree(tree), **kwargs).fit(X, y, sample_weight=keep.astype(float))
    removed = cv_model(_tree(tree), **kwargs).fit(X[keep], y[keep])
    np.testing.assert_allclose(weighted.scores_, removed.scores_)
    assert weighted.reg_param == removed.reg_param
    np.testing.assert_allclose(_output(weighted, X), _output(removed, X))


@pytest.mark.parametrize("cv_model, tree, kwargs", CV_MODELS)
def test_equal_weights_change_nothing(cv_model, tree, kwargs):
    X, y, _ = _data(tree)
    weighted = cv_model(_tree(tree), **kwargs).fit(X, y, np.ones(len(y)))
    plain = cv_model(_tree(tree), **kwargs).fit(X, y)
    np.testing.assert_allclose(weighted.scores_, plain.scores_)
    np.testing.assert_allclose(_output(weighted, X), _output(plain, X))


def test_scoring_without_weights_still_works():
    X, y, w = _data(CLF)

    def accuracy(y_true, proba):
        return accuracy_score(y_true, np.asarray(proba).argmax(axis=1)) if np.ndim(proba) == 2 \
            else accuracy_score(y_true, proba)

    HSTreeClassifierCV(_tree(CLF), scoring=accuracy).fit(X, y, sample_weight=w)
    model = HSDecisionTreeCCPClassifierCV(
        _tree(CLF), desired_complexity=6, scoring=lambda est, X, y: est.score(X, y)).fit(X, y, sample_weight=w)
    assert 0.5 < max(model.scores_) <= 1
