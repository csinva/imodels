"""Boosted rules must not depend on how the classes are named."""

import numpy as np
import pytest

from imodels import BoostedRulesClassifier, SlipperClassifier
from imodels.rule_set.slipper_util import SlipperBaseEstimator


def _data(n_classes=2):
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4)
    score = X[:, 0] + 0.5 * X[:, 1]
    return X, np.digitize(score, [0] if n_classes == 2 else [-0.5, 0.5])


@pytest.mark.parametrize('labels', [[1, 2], [-1, 1], ['no', 'yes'], [False, True]])
@pytest.mark.parametrize('cls', [BoostedRulesClassifier, SlipperClassifier])
def test_binary_labels(cls, labels):
    """The estimators voted with codes 0/1, which were compared with the original labels

    Votes for any other label never matched, so nearly every row got the same class.
    """
    X, y = _data()
    labels = np.array(labels)
    coded = cls(n_estimators=5, random_state=0).fit(X, y)
    named = cls(n_estimators=5, random_state=0).fit(X, labels[y])

    assert np.array_equal(named.classes_, labels)
    assert np.array_equal(named.predict(X), labels[coded.predict(X)])
    assert np.allclose(named.predict_proba(X), coded.predict_proba(X))
    assert named.score(X, labels[y]) == coded.score(X, y) > 0.7


def test_multiclass_labels():
    X, y = _data(n_classes=3)
    labels = np.array(['high', 'low', 'mid'])
    coded = BoostedRulesClassifier(random_state=0).fit(X, y)
    named = BoostedRulesClassifier(random_state=0).fit(X, labels[y])
    assert np.array_equal(named.predict(X), labels[coded.predict(X)])
    assert np.allclose(named.predict_proba(X), coded.predict_proba(X))


def test_slipper_base_estimator_predicts_original_labels():
    X, y = _data()
    labels = np.array(['no', 'yes'])
    model = SlipperBaseEstimator(random_state=0).fit(X, labels[y])
    assert set(model.predict(X)) <= set(labels)
    assert model.score(X, labels[y]) > 0.7
