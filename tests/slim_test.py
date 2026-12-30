"""Tests for SLIM's integer coefficients."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from imodels import SLIMClassifier, SLIMRegressor


def test_warns_when_rounding_destroys_the_model():
    """Integer coefficients collapse on unscaled data, and should say so

    On breast_cancer the feature scales span five orders of magnitude, so
    rounding the fitted coefficients to integers zeroes most of them and the
    classifier scores below chance. Nothing said why.
    """
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        raw = SLIMClassifier().fit(X_train, y_train)
    messages = [str(w.message) for w in caught]
    assert any('Rounding coefficients to integers' in m for m in messages), messages
    assert any('scale X first' in m or 'StandardScaler' in m for m in messages)

    # scaling is what the warning recommends, and it works
    scaler = StandardScaler().fit(X_train)
    with warnings.catch_warnings(record=True) as caught_scaled:
        warnings.simplefilter('always')
        scaled = SLIMClassifier().fit(scaler.transform(X_train), y_train)
    assert not any('Rounding coefficients to integers' in str(w.message)
                   for w in caught_scaled), 'should not warn once scaled'

    raw_auc = roc_auc_score(y_test, raw.predict_proba(X_test)[:, 1])
    scaled_auc = roc_auc_score(
        y_test, scaled.predict_proba(scaler.transform(X_test))[:, 1])
    assert scaled_auc > 0.9 and scaled_auc > raw_auc


def test_no_warning_when_coefficients_survive():
    """Data already on a sensible scale fits without complaint"""
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4)
    y = 3 * X[:, 0] - 2 * X[:, 1] + 0.1 * rng.randn(200)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = SLIMRegressor().fit(X, y)
    assert not any('Rounding coefficients to integers' in str(w.message)
                   for w in caught)
    assert np.count_nonzero(model.model_.coef_) > 0


def _patch_solver(monkeypatch, solution):
    """Make cvxpy return `solution`, since integer solvers are optional"""
    cp = pytest.importorskip('cvxpy')
    problems = []

    def solve(self, *args, **kwargs):
        self.variables()[0].save_value(np.array(solution))
        problems.append(self)

    monkeypatch.setattr(cp.Problem, 'solve', solve)
    return problems


@pytest.mark.parametrize('cls', [SLIMRegressor, SLIMClassifier])
def test_solver_solution_is_rounded_not_truncated(monkeypatch, cls):
    """Solvers return integers only up to a tolerance"""
    _patch_solver(monkeypatch, [2.999999998, -2.999999998, 1e-9])
    X = np.random.RandomState(0).randn(20, 3)
    model = cls().fit(X, (X[:, 0] > 0).astype(int))
    np.testing.assert_array_equal(np.ravel(model.model_.coef_), [3, -3, 0])


def test_regressor_weights_are_not_squared(monkeypatch):
    """A weight of 3 counts a squared residual three times, not nine"""
    coef = np.array([2., -1.])
    problems = _patch_solver(monkeypatch, coef)
    rng = np.random.RandomState(0)
    X, y, weights = rng.randn(20, 2), rng.randn(20), rng.randint(1, 5, 20)
    SLIMRegressor(alpha=0).fit(X, y, sample_weight=weights)
    expected = np.sum(weights * (X @ coef - y) ** 2)
    assert problems[0].objective.value == pytest.approx(expected)


def test_classifier_intercept_belongs_to_the_rounded_coefficients():
    """Rounding the coefficient of a feature far from zero shifts all scores, unless the intercept follows"""
    rng = np.random.RandomState(0)
    year = rng.randint(1950, 2020, 2000)
    group = rng.randint(0, 2, 2000)
    logits = 0.08 * (year - 1985) + 3.4 * group - 1.7
    y = (rng.rand(2000) < 1 / (1 + np.exp(-logits))).astype(int)
    X = np.column_stack([year * 10, group])
    for sample_weight in [None, np.where(y == 1, 3., 1.)]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = SLIMClassifier(alpha=1e-3).fit(X, y, sample_weight=sample_weight)
        assert model.model_.coef_.tolist() == [[0, 3]]
        # the maximum likelihood intercept makes the mean probability equal the share of positives
        mean_prob = np.average(model.predict_proba(X)[:, 1], weights=sample_weight)
        assert mean_prob == pytest.approx(np.average(y, weights=sample_weight), abs=1e-6)


def test_multiclass_classifier_without_scaling():
    X, y = load_iris(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = SLIMClassifier().fit(X, y)
    assert model.score(X, y) > 0.9  # was 0.69


def test_classifier_is_never_worse_than_using_no_feature():
    X, y = load_breast_cancer(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = SLIMClassifier().fit(X, y)
    assert model.score(X, y) >= max(y.mean(), 1 - y.mean())


def test_classifier_accepts_one_weight_for_all_rows():
    X, y = load_iris(return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        one, ones = SLIMClassifier().fit(X, y, 0.5), SLIMClassifier().fit(X, y, np.full(len(y), 0.5))
    np.testing.assert_allclose(one.predict_proba(X), ones.predict_proba(X))
