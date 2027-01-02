"""Tests for cost-complexity-pruned trees."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imodels import (DecisionTreeCCPClassifier, DecisionTreeCCPRegressor,
                     HSDecisionTreeCCPClassifierCV, HSDecisionTreeCCPRegressorCV)
from imodels.util.tree import compute_tree_complexity


def _data():
    rng = np.random.RandomState(0)
    X = rng.randn(400, 4)
    y = ((X[:, 0] > 0) ^ (rng.rand(400) < 0.25)).astype(int)
    return X, y


def _classifier():
    # a fresh inner estimator each time: two models must not share one object
    return DecisionTreeCCPClassifier(
        estimator_=DecisionTreeClassifier(random_state=0), desired_complexity=4)


def test_sample_weight_is_used():
    """sample_weight was accepted but never reached the underlying fit

    https://github.com/csinva/imodels/issues/89: DecisionTreeCCP took a
    sample_weight argument and dropped it, so weighted fits silently matched
    unweighted ones.
    """
    X, y = _data()
    weights = np.where(X[:, 1] > 0, 25.0, 1.0)

    unweighted = _classifier().fit(X, y)
    weighted = _classifier().fit(X, y, sample_weight=weights)

    assert not np.allclose(unweighted.predict_proba(X), weighted.predict_proba(X))
    # the fitted tree records the weights it was given
    assert np.isclose(
        weighted.estimator_.tree_.weighted_n_node_samples[0], weights.sum())

    # integer weights must match repeating the rows
    int_weights = np.where(np.arange(len(y)) % 2 == 0, 3.0, 1.0)
    by_weight = _classifier().fit(X, y, sample_weight=int_weights)
    by_duplication = _classifier().fit(
        np.repeat(X, int_weights.astype(int), axis=0),
        np.repeat(y, int_weights.astype(int)))
    assert np.array_equal(by_weight.estimator_.tree_.feature,
                          by_duplication.estimator_.tree_.feature)


def test_sample_weight_is_used_by_the_regressor():
    X, y = _data()
    rng = np.random.RandomState(1)
    y = X[:, 0] + 0.5 * rng.randn(len(X))
    weights = np.where(X[:, 1] > 0, 25.0, 1.0)

    def regressor():
        return DecisionTreeCCPRegressor(
            estimator_=DecisionTreeRegressor(random_state=0), desired_complexity=4)

    assert not np.allclose(regressor().fit(X, y).predict(X),
                           regressor().fit(X, y, sample_weight=weights).predict(X))


@pytest.mark.parametrize("desired_complexity", [3, 6])
@pytest.mark.parametrize("hs_cls, ccp_cls, tree_cls", [
    (HSDecisionTreeCCPClassifierCV, DecisionTreeCCPClassifier, DecisionTreeClassifier),
    (HSDecisionTreeCCPRegressorCV, DecisionTreeCCPRegressor, DecisionTreeRegressor),
])
def test_hs_ccp_cv_prunes_to_desired_complexity(hs_cls, ccp_cls, tree_cls, desired_complexity):
    """The CV models shrink the tree that was pruned to desired_complexity

    The pruned tree was only used to pick reg_param; the final model was refit
    without the pruning alpha, so it was the full-size tree whatever
    desired_complexity was.
    """
    X, y = _data()
    if hs_cls is HSDecisionTreeCCPRegressorCV:
        y = X[:, 0] + 0.5 * np.random.RandomState(1).randn(len(X))

    pruned = ccp_cls(estimator_=tree_cls(random_state=0),
                     desired_complexity=desired_complexity).fit(X, y)
    model = hs_cls(estimator_=tree_cls(random_state=0),
                   desired_complexity=desired_complexity).fit(X, y)

    # the pruning path does not always hit desired_complexity exactly
    pruned_complexity = compute_tree_complexity(pruned.estimator_.tree_)
    assert pruned_complexity < 10
    assert model.complexity_ == pruned_complexity
    # same structure as the pruned tree; only the node values are shrunk
    assert np.array_equal(model.estimator_.tree_.feature, pruned.estimator_.tree_.feature)
    assert np.array_equal(model.estimator_.tree_.threshold, pruned.estimator_.tree_.threshold)


def _regression_data():
    X, _ = _data()
    return X, X[:, 0] + 0.5 * np.random.RandomState(1).randn(len(X))


def test_unseeded_tree_is_pruned_to_desired_complexity():
    """The default tree is unseeded, so every fit of the pruning search grew a
    different tree and the alpha found on one was applied to another: the
    number of leaves changed from fit to fit
    """
    X, y = _regression_data()
    for _ in range(10):
        model = DecisionTreeCCPRegressor(desired_complexity=5).fit(X, y)
        assert model.estimator_.get_n_leaves() == 5

    X, y = _data()
    sizes = {DecisionTreeCCPClassifier(desired_complexity=4).fit(X, y).estimator_.get_n_leaves()
             for _ in range(10)}
    assert len(sizes) == 1


def test_unseeded_hs_ccp_cv_shrinks_the_pruned_tree():
    """The CV model refit an unseeded copy with the pruning alpha, which was
    often a different tree from the one pruned to desired_complexity
    """
    X, y = _regression_data()
    for _ in range(5):
        pruned = DecisionTreeCCPRegressor(desired_complexity=4).fit(X, y)
        model = HSDecisionTreeCCPRegressorCV(desired_complexity=4).fit(X, y)
        assert pruned.estimator_.get_n_leaves() == 4
        assert model.estimator_.get_n_leaves() == 4
