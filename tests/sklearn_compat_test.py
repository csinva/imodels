"""Exercise the sklearn objects imodels constructs across sklearn versions."""

from copy import deepcopy

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier

from imodels import AutoInterpretableClassifier, FIGSClassifier
from imodels.importance.ppms import LogisticClassifierPPM
from imodels.tree.viz_utils import extract_sklearn_tree_from_figs
from imodels.util.score import score_linear
from imodels.util.sklearn_compat import (
    _logistic_regression, _logistic_regression_cv, _logistic_strength_grid,
)


def test_automl_grid_varies_regularization():
    # At this strength L1 zeros the coefficient; L2 and elastic net do not.
    y = np.tile([0, 1], 12)
    grid = AutoInterpretableClassifier.PARAM_GRID_LINEAR_CLASSIFICATION[0]
    model = grid["est"][0]
    strength_key, (strength,) = _logistic_strength_grid([0.1])
    coefs = []
    for ratio in grid["est__l1_ratio"]:
        est = clone(model).set_params(**{strength_key: strength}, l1_ratio=ratio)
        coefs.append(est.fit(y[:, None], y).coef_[0, 0])
    assert coefs[0] > coefs[1] > coefs[2] == 0


@pytest.mark.parametrize("penalty", ["l1", "l2"])
def test_rule_scoring_and_partial_predictions_keep_their_penalty(penalty):
    y = np.tile([0, 1], 12)
    X = y[:, None]
    selected, _, _ = score_linear(
        X, y, ["X_0 > 0.5"], penalty=penalty, prediction_task="classification",
        max_rules=None, alpha=10, random_state=42)
    assert bool(selected) == (penalty == "l2")

    ppm = LogisticClassifierPPM(penalty=penalty, solver="liblinear", C=0.1, random_state=42)
    assert (ppm.estimator.fit(X, y).coef_[0, 0] != 0) == (penalty == "l2")


def test_figs_tree_keeps_unused_features_and_numeric_splits():
    y = np.tile([0, 1], 12)
    X = np.zeros((len(y), 4))
    X[:, -1] = y
    model = FIGSClassifier(max_rules=1).fit(X, y)
    tree = deepcopy(extract_sklearn_tree_from_figs(model, 0, 2))
    expected = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert tree.tree_.n_features == X.shape[1]
    np.testing.assert_array_equal(tree.apply(X), expected.apply(X))
    np.testing.assert_array_equal(tree.predict(X), expected.predict(X))
    if hasattr(expected.tree_, "split_kind"):
        np.testing.assert_array_equal(tree.tree_.split_kind, expected.tree_.split_kind)


def _fit_without_future_warnings(est, X, y):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        return est.fit(X, y)


@pytest.mark.parametrize("penalty", ["l1", "l2"])
def test_legacy_c_and_liblinear_match_alpha_without_deprecation_warnings(penalty):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(80, 3))
    y = (X[:, 0] + rng.normal(size=80) > 0).astype(int)
    legacy = _fit_without_future_warnings(
        _logistic_regression(penalty=penalty, C=0.5, solver="liblinear",
                             random_state=0, max_iter=1000), X, y)
    modern = _fit_without_future_warnings(
        _logistic_regression(penalty=penalty, alpha=2.0, solver="liblinear",
                             random_state=0, max_iter=1000), X, y)
    np.testing.assert_allclose(legacy.coef_, modern.coef_)
    assert legacy.predict(X).mean() > 0.2


@pytest.mark.parametrize("penalty", ["l1", "l2", "elasticnet"])
def test_logistic_regression_cv_accepts_every_penalty(penalty):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(90, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=90) > 0).astype(int)
    model = _fit_without_future_warnings(
        _logistic_regression_cv(penalty, max_iter=2000), X, y)
    assert (model.predict(X) == y).mean() > 0.8
