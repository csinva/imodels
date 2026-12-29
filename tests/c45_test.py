"""Tests for the C4.5 tree, whose tree is stored as XML."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_score

from imodels import C45TreeClassifier
from imodels.tree.c45_tree.c45_tree import HSC45TreeClassifier, HSC45TreeClassifierCV


def test_feature_names_that_reduce_to_the_same_string():
    """Distinct columns must stay distinct internally

    The tree is XML, so names are stripped to valid element names. Two
    different columns could reduce to the same name, and the tree then read
    whichever came first -- splitting on one column but testing another.
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(200, 4),
                     columns=['age (years)', 'age-years', 'other', 'last'])
    X['age (years)'] = rng.randn(200)
    X['age-years'] = rng.randn(200) * 5 + 10
    y = (X['age-years'] > 10).astype(int)

    model = C45TreeClassifier(max_rules=4).fit(X, y)

    assert len(set(model.feature_names)) == X.shape[1], 'names collided'
    # with the columns confused this scored 0.445, below chance
    assert np.mean(model.predict(X) == y) > 0.9


def test_rules_report_the_original_feature_names():
    """Reported rules should name the caller's columns, not internal ones"""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(200, 3),
                     columns=['age (years)', 'blood pressure', 'weight-kg'])
    y = (X['age (years)'] > 0).astype(int)

    rules = C45TreeClassifier(max_rules=3).fit(X, y).get_rules()
    text = ' '.join(rules['rule'])
    assert 'age (years)' in text
    assert 'ageyears' not in text.replace('age (years)', '')


def test_awkward_feature_names_are_accepted():
    """Names starting with a digit, or with spaces, still work"""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(150, 3), columns=['a b', '2bad', 'fine'])
    y = (X['a b'] > 0).astype(int)

    model = C45TreeClassifier(max_rules=3).fit(X, y)
    assert model.predict(X).shape == (150,)
    assert np.mean(model.predict(X) == y) > 0.9


def _noisy_data():
    rng = np.random.RandomState(0)
    X = rng.randn(120, 3)
    y = ((X[:, 0] > 0) & (X[:, 1] > -0.5)).astype(int)
    return X, np.where(rng.rand(120) < 0.15, 1 - y, y)


@pytest.mark.parametrize('labels', [[1, 2], [-1, 1], ['no', 'yes']])
def test_shrinkage_does_not_depend_on_the_labels(labels):
    X, y = _noisy_data()
    labels = np.array(labels)
    expected = HSC45TreeClassifier(C45TreeClassifier(max_rules=5)).fit(X, y)

    model = HSC45TreeClassifier(C45TreeClassifier(max_rules=5)).fit(X, labels[y])

    np.testing.assert_allclose(model.predict_proba(X), expected.predict_proba(X))
    np.testing.assert_array_equal(model.predict(X), labels[expected.predict(X)])


@pytest.mark.parametrize('scheme', ['node_based', 'leaf_based', 'constant'])
def test_shrinkage_schemes_on_a_single_split(scheme):
    X, y = _noisy_data()
    stump = C45TreeClassifier(max_rules=1).fit(X, y)
    _, leaf = np.unique(stump.predict_proba(X)[:, 1], return_inverse=True)
    n_leaf = np.bincount(leaf)[leaf]
    leaf_mean = (np.bincount(leaf, weights=y) / np.bincount(leaf))[leaf]
    penalty = {'node_based': 10 / len(y), 'leaf_based': 10 / n_leaf, 'constant': 10}[scheme]

    model = HSC45TreeClassifier(C45TreeClassifier(max_rules=1), 10, scheme).fit(X, y)

    np.testing.assert_allclose(model.predict_proba(X)[:, 1],
                               y.mean() + (leaf_mean - y.mean()) / (1 + penalty))


def test_shrinkage_can_be_fit_again():
    X, y = _noisy_data()
    tree = C45TreeClassifier(max_rules=5)
    model = HSC45TreeClassifier(tree).fit(X, 1 - y)

    model.fit(X, y)

    fresh = HSC45TreeClassifier(C45TreeClassifier(max_rules=5)).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), fresh.predict_proba(X))
    assert not hasattr(tree, 'dom_'), 'the tree passed in was changed'


def test_shrinkage_cv_scores_the_chosen_scheme():
    X, y = _noisy_data()
    tree = C45TreeClassifier(max_rules=5)

    model = HSC45TreeClassifierCV(tree, reg_param_list=[1, 10], shrinkage_scheme_='constant',
                                  scoring='neg_log_loss').fit(X, y)

    expected = [cross_val_score(HSC45TreeClassifier(tree, reg_param, 'constant'), X, y, cv=3,
                                scoring='neg_log_loss').mean() for reg_param in (1, 10)]
    np.testing.assert_allclose(model.scores_, expected)


def test_shrinkage_rejects_more_than_two_classes():
    X, _ = _noisy_data()
    with pytest.raises(ValueError, match='binary'):
        HSC45TreeClassifier(C45TreeClassifier()).fit(X, np.arange(120) % 3)
