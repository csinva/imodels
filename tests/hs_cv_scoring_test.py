"""Configured metrics must determine hierarchical-shrinkage CV scores."""

from copy import deepcopy

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imodels import (
    HSTreeClassifier, HSTreeClassifierCV, HSTreeRegressor, HSTreeRegressorCV,
)


def _negative_mse(y_true, y_pred):
    return -mean_squared_error(y_true, y_pred)


def _binary_brier(y_true, probabilities):
    assert probabilities.shape == (len(y_true), 2)
    return np.mean((y_true - probabilities[:, 1]) ** 2)


def _classification_accuracy(y_true, probabilities):
    assert probabilities.shape == (len(y_true), 2)
    return np.mean(y_true == probabilities.argmax(axis=1))


def _unexpected_metric(*args):
    raise AssertionError('fit-time scoring must override constructor scoring')


@pytest.mark.parametrize('passing_method', ['constructor', 'fit', 'override'])
@pytest.mark.parametrize('task, scorer, choose_best', [
    pytest.param('regression', r2_score, np.argmax, id='r2'),
    pytest.param('regression', _negative_mse, np.argmax, id='negative-mse'),
    pytest.param('regression', mean_absolute_error, np.argmin, id='mae'),
    pytest.param('classification', _binary_brier, np.argmin, id='binary-brier'),
    pytest.param('classification', _classification_accuracy, np.argmax, id='accuracy'),
])
def test_cv_uses_configured_scoring(task, scorer, choose_best, passing_method):
    rng = np.random.RandomState(1)
    X = rng.normal(size=(60, 3))
    y = 2 * X[:, 0] + rng.normal(scale=0.5, size=len(X))
    y[0] += 15
    if task == 'classification':
        y = (y > 0).astype(int)
        base = DecisionTreeClassifier(max_leaf_nodes=4, random_state=0)
        wrapper, cv_wrapper = HSTreeClassifier, HSTreeClassifierCV
    else:
        base = DecisionTreeRegressor(max_leaf_nodes=4, random_state=0)
        wrapper, cv_wrapper = HSTreeRegressor, HSTreeRegressorCV

    params = [0, 1, 10, 100]
    expected_scores = []
    for regularization in params:
        fold_scores = []
        for train, test in KFold(3).split(X):
            tree = deepcopy(base).fit(X[train], y[train])
            shrunk = wrapper(tree, reg_param=regularization)
            predictions = (shrunk.predict_proba(X[test]) if task == 'classification'
                           else shrunk.predict(X[test]))
            fold_scores.append(scorer(y[test], predictions))
        expected_scores.append(np.mean(fold_scores))

    constructor_metric = None
    fit_kwargs = {}
    if passing_method == 'constructor':
        constructor_metric = scorer
    else:
        fit_kwargs['scoring'] = scorer
        if passing_method == 'override':
            constructor_metric = _unexpected_metric
    model = cv_wrapper(
        estimator_=deepcopy(base), reg_param_list=params, cv=3,
        scoring=constructor_metric,
    ).fit(X, y, **fit_kwargs)

    np.testing.assert_allclose(model.scores_, expected_scores)
    assert model.reg_param == params[choose_best(expected_scores)]
    assert model.predict(X).shape == y.shape


@pytest.mark.parametrize('labels', [[1, 3], ['blue', 'green', 'red']])
def test_classifier_scoring_probe_uses_probability_matrix_and_class_labels(labels):
    from sklearn.metrics import log_loss

    rng = np.random.RandomState(3)
    X = rng.normal(size=(90, 3))
    labels = np.asarray(labels)
    y = labels[np.digitize(X[:, 0], np.linspace(-0.4, 0.4, len(labels) - 1))]
    calls = []

    def probability_loss(y_true, probabilities):
        assert probabilities.shape == (len(y_true), len(labels))
        assert set(y_true).issubset(labels)
        calls.append(1)
        return log_loss(y_true, probabilities, labels=labels)

    params = [0, 10]
    base = DecisionTreeClassifier(max_leaf_nodes=4, random_state=0)
    model = HSTreeClassifierCV(
        estimator_=deepcopy(base), reg_param_list=params, cv=3,
        scoring=probability_loss,
    ).fit(X, y)

    assert len(calls) == 3 * 2 + 2
    expected_scores = []
    for regularization in params:
        fold_scores = []
        for train, test in KFold(3).split(X):
            tree = deepcopy(base).fit(X[train], y[train])
            shrunk = HSTreeClassifier(tree, reg_param=regularization)
            fold_scores.append(log_loss(y[test], shrunk.predict_proba(X[test]),
                                        labels=labels))
        expected_scores.append(np.mean(fold_scores))

    np.testing.assert_allclose(model.scores_, expected_scores)
    assert model.reg_param == params[np.argmin(expected_scores)]


@pytest.mark.parametrize('n_classes', [2, 3, 120])
def test_scoring_probe_includes_every_class(n_classes):
    from imodels.tree.hierarchical_shrinkage import _get_cv_criterion

    labels = np.arange(n_classes) + 10

    def probability_accuracy(y_true, probabilities):
        assert probabilities.shape == (len(y_true), n_classes)
        np.testing.assert_array_equal(np.unique(y_true), labels)
        return np.mean(labels[probabilities.argmax(axis=1)] == y_true)

    assert _get_cv_criterion(probability_accuracy, classes=labels) is np.argmax
