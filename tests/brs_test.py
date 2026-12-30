import unittest
from math import comb

import numpy as np
import pandas as pd
import pytest

from imodels import BayesianRuleSetClassifier


class TestBRSClassifier(unittest.TestCase):
    def test_brs_recovers_a_planted_rule_set(self):
        '''BRS fits DataFrame and numpy input and recovers a planted rule set

        The rule generation fits min(n_columns ** length, 4000) trees for each
        rule length up to maxlen, so five binary features (ten columns with
        their negations) keep the fit to about a second, where the 27-feature
        tic-tac-toe data this test used before took over ten.
        '''
        rng = np.random.RandomState(0)
        X = pd.DataFrame((rng.rand(400, 5) > 0.5).astype(int),
                         columns=[f'x{i}' for i in range(5)])
        Y_clean = ((X.x0 & X.x1) | X.x2).to_numpy().astype(float)  # (x0 and x1) or x2
        Y = Y_clean.copy()
        flip = rng.rand(400) < 0.05
        Y[flip] = 1 - Y[flip]
        train, test = slice(0, 200), slice(200, 400)
        y_test = Y[test]

        model = BayesianRuleSetClassifier(n_rules=100,
                                          supp=5,
                                          maxlen=3,
                                          num_iterations=100,
                                          num_chains=2,
                                          alpha_pos=500, beta_pos=1,
                                          alpha_neg=500, beta_neg=1,
                                          alpha_l=None, beta_l=None,
                                          random_state=13)

        # fit and check accuracy
        model.fit(X[train], Y[train])
        y_pred = model.predict(X[test])
        acc1 = np.mean(y_pred == y_test)
        assert acc1 > 0.85

        # try fitting np version, on noise-free labels so that the search also
        # reaches a rule set with no training errors and takes its 'clean' move
        model.fit(X[train].values, Y_clean[train])
        y_pred = model.predict(X[test].values)
        acc2 = np.mean(y_pred == y_test)
        assert acc2 > 0.85


def test_extract_rules_from_a_tree_that_never_split():
    """A forest tree with no split is a single leaf: it gives no rule instead of crashing."""
    from sklearn.tree import DecisionTreeClassifier
    from imodels.rule_set.brs import _extract_rules
    stump = DecisionTreeClassifier().fit(np.zeros((6, 2)), [0, 1, 0, 1, 0, 1])
    assert stump.tree_.node_count == 1
    assert _extract_rules(stump, ['a', 'b']) == []
    split = DecisionTreeClassifier(max_depth=1).fit(np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), [0, 1, 0, 1])
    assert _extract_rules(split, ['a', 'b']) == [['a_neg'], ['a']]


def test_brs_rejects_a_single_class_target():
    """Regression: a one-class y (e.g. the first 479 rows of the class-sorted tic-tac-toe data)
    crashed deep inside rule mining; it now raises a clear error."""
    X = np.random.RandomState(0).randint(0, 2, (40, 5))
    with pytest.raises(ValueError, match="at least 2 classes"):
        BayesianRuleSetClassifier().fit(X, np.ones(40))


SMALL_BRS = dict(n_rules=50, maxlen=2, num_iterations=200, num_chains=1)


def _planted_data(n_features=5, flip=0.05):
    rng = np.random.RandomState(0)
    X = (rng.rand(200, n_features) > 0.5).astype(int)
    y = (X[:, 0] & X[:, 1]) | X[:, 2]
    flipped = rng.rand(200) < flip
    y[flipped] = 1 - y[flipped]
    return X, y


def test_brs_maxlen_larger_than_the_number_of_items():
    """Regression: the default maxlen of 10 crashed with four features (eight items) or fewer."""
    X, y = _planted_data(n_features=3)
    model = BayesianRuleSetClassifier(n_rules=50, maxlen=7, num_iterations=200, num_chains=1).fit(X, y)
    assert model.score(X, y) > 0.9


@pytest.mark.parametrize("feature", [0, 3])
def test_brs_when_one_rule_fits_perfectly(feature):
    """Regression: the 'clean' move raised ValueError once a rule set had no training errors."""
    X, _ = _planted_data()
    model = BayesianRuleSetClassifier(**SMALL_BRS).fit(X, X[:, feature])
    assert model.rules_ == [[f"X{feature}"]]


def test_brs_clean_move_drops_redundant_rules():
    model = BayesianRuleSetClassifier()
    model.rules_ = [["a"], ["a", "b"], ["c"]]
    model.RMatrix = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0]])
    rules, rules_norm = model._propose([0, 1, 2], [0, 1, 2], 0.1, np.array([1, 1, 1, 0]), np.random.RandomState(0))
    assert sorted(rules) == sorted(rules_norm) == [0, 2]


def test_brs_random_state():
    X, y = _planted_data(flip=0.2)
    fits = [BayesianRuleSetClassifier(random_state=3, **SMALL_BRS).fit(X, y) for _ in range(3)]
    assert fits[0].random_state == 3
    assert fits[0].rules_ == fits[1].rules_ == fits[2].rules_


def test_brs_fpgrowth():
    X, y = _planted_data(flip=0)
    model = BayesianRuleSetClassifier(discretization_method="fpgrowth", **SMALL_BRS).fit(X, y)
    assert sorted(model.rules_) == [["X0", "X1"], ["X2"]]


@pytest.mark.parametrize("labels", [(1, 2), ("no", "yes")])
def test_brs_predicts_the_original_labels(labels):
    X, y = _planted_data()
    y = np.array(labels)[y]
    model = BayesianRuleSetClassifier(**SMALL_BRS).fit(X, y)
    assert set(model.predict(X)) == set(labels)
    assert model.score(X, y) > 0.9


def test_brs_pattern_space_counts_the_possible_rules():
    """The number of rules of length k is the number of subsets of the features and their negations."""
    X, y = _planted_data()
    model = BayesianRuleSetClassifier(**SMALL_BRS).fit(X, y)
    np.testing.assert_array_equal(model.pattern_space, [0, comb(10, 1), comb(10, 2)])


def test_brs_does_not_change_its_parameters():
    X, y = _planted_data()
    model = BayesianRuleSetClassifier(alpha_l=[10, 10], beta_l=[200, 1000], **SMALL_BRS)
    params = model.get_params()
    model.fit(X, y)
    assert model.get_params() == params


@pytest.mark.parametrize("X", [
    np.random.RandomState(0).randn(200, 5),
    np.random.RandomState(0).randint(0, 5, (200, 5)),
    np.random.RandomState(0).choice([-1, 1], (200, 5)),
], ids=["continuous", "counts", "plus or minus one"])
def test_brs_needs_binary_features(X):
    """Other values used to give rules that match the wrong rows, or a misleading error"""
    binary, y = _planted_data()
    with pytest.raises(ValueError, match="needs binary features"):
        BayesianRuleSetClassifier(**SMALL_BRS).fit(X, y)
    model = BayesianRuleSetClassifier(**SMALL_BRS).fit(binary, y)
    with pytest.raises(ValueError, match="needs binary features"):
        model.predict(X)


def test_brs_get_rules():
    X, _ = _planted_data()
    y = X[:, 0] & (1 - X[:, 1])
    rules = BayesianRuleSetClassifier(**SMALL_BRS).fit(X, y).get_rules()
    assert len(rules) == 1
    assert set(rules["rule"][0].split(" and ")) == {"X0 > 0.5", "X1 <= 0.5"}
    assert rules["prediction"][0] == 1
