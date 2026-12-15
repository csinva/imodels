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


def test_automl_grid_varies_regularization():
    # At this strength L1 zeros the coefficient; L2 and elastic net do not.
    y = np.tile([0, 1], 12)
    grid = AutoInterpretableClassifier.PARAM_GRID_LINEAR_CLASSIFICATION[0]
    model = grid["est"][0]
    coefs = []
    for ratio in grid["est__l1_ratio"]:
        est = clone(model).set_params(C=0.1, l1_ratio=ratio)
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
