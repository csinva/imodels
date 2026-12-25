"""Tests for SLIPPER, which boosts single-rule estimators."""

import random

import numpy as np
import pytest

from imodels import SlipperClassifier
from imodels.rule_set.slipper_util import SlipperBaseEstimator

N_SAMPLES = 300


def _data(seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(N_SAMPLES, 4)
    return X, (X[:, 0] > 0).astype(int)


def test_random_state_makes_it_reproducible():
    """random_state must control every random draw

    The rule learner drew from python's `random` module and from an unseeded
    train_test_split, neither of which random_state reaches, so the same
    random_state gave different models.
    """
    X, y = _data()

    first = SlipperClassifier(n_estimators=5, random_state=0).fit(X, y)

    # a different global random state must not change the result
    random.seed(123)
    np.random.seed(123)
    second = SlipperClassifier(n_estimators=5, random_state=0).fit(X, y)
    assert np.array_equal(first.predict(X), second.predict(X))

    # but a different random_state should
    other = SlipperClassifier(n_estimators=5, random_state=3).fit(X, y)
    assert not np.array_equal(first.predict(X), other.predict(X))


def test_refitting_starts_over():
    """Refitting on new data gives the same model as fitting it fresh"""
    X, y = _data()
    X_other = np.random.RandomState(7).randn(N_SAMPLES, 4)
    y_other = (X_other[:, 1] > 0).astype(int)

    refit = SlipperClassifier(n_estimators=5, random_state=0).fit(X, y)
    refit.fit(X_other, y_other)
    fresh = SlipperClassifier(n_estimators=5, random_state=0).fit(X_other, y_other)

    assert np.array_equal(refit.predict(X_other), fresh.predict(X_other))


def test_base_estimator_probabilities_are_a_distribution():
    """Each rule's predict_proba must be a valid distribution

    It returned [0, prediction], so rows did not sum to 1 and the first column
    was always zero. Boosting derives its sample weights from these, so the
    later estimators were fitted against corrupted weights.
    """
    X, y = _data()
    model = SlipperClassifier(n_estimators=3, random_state=0).fit(X, y)

    for estimator in model.estimators_:
        proba = estimator.predict_proba(X)
        assert proba.shape == (N_SAMPLES, 2)
        assert np.allclose(proba.sum(axis=1), 1)
        assert proba.min() >= 0 and proba.max() <= 1


def test_adding_estimators_does_not_destroy_accuracy():
    """More boosting rounds should not make the model worse than one rule

    Accuracy used to collapse from 0.99 with a single rule to below chance with
    three, because of the invalid probabilities above.
    """
    X, y = _data()
    single = SlipperClassifier(n_estimators=1, random_state=0).fit(X, y)
    several = SlipperClassifier(n_estimators=10, random_state=0).fit(X, y)

    baseline = np.mean(single.predict(X) == y)
    assert baseline > 0.9, 'a single rule should already fit this easy task'
    assert np.mean(several.predict(X) == y) > 0.9

    proba = several.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1)


def test_base_estimator_works_without_sample_weight():
    """The rule learner defaults to uniform weights instead of failing"""
    X, y = _data()
    estimator = SlipperBaseEstimator(random_state=0).fit(X, y)
    assert np.mean(estimator.predict(X) == y) > 0.9


def _noisy_data(positive_rate, n_samples=400):
    rng = np.random.RandomState(1)
    X = rng.randn(n_samples, 4)
    score = X[:, 0] + X[:, 1] + 0.5 * rng.randn(n_samples)
    return X, (score > np.quantile(score, 1 - positive_rate)).astype(int)


def _covers(X, rule):
    """Which samples meet all conditions of a rule, written independently"""
    operators = {'>': np.greater, '<': np.less, '==': np.equal}
    masks = [operators[c['operator']](X[:, c['feature']], c['pivot']) for c in rule]
    return np.all(masks, axis=0) if masks else np.ones(len(X), dtype=bool)


@pytest.mark.parametrize('positive_rate', [0.05, 0.2, 0.35, 0.65, 0.8, 0.95])
def test_imbalanced_classes(positive_rate):
    """The default rule could only vote for the second class

    It won as soon as the first class was more common, and fit then failed with
    "BaseClassifier in AdaBoostClassifier ensemble is worse than random".
    """
    X, y = _noisy_data(positive_rate)
    model = SlipperClassifier(random_state=0).fit(X, y)
    assert np.mean(model.predict(X) == y) > max(positive_rate, 1 - positive_rate)

    # swapping the meaning of the classes must not make the task unsolvable either
    model = SlipperClassifier(random_state=0).fit(X, 1 - y)
    assert np.mean(model.predict(X) == 1 - y) > max(positive_rate, 1 - positive_rate)


@pytest.mark.parametrize('weighted', [False, True])
def test_matches_the_algorithm_in_the_paper(weighted):
    """Recompute figure 2 of the paper from the rules alone"""
    X, y = _noisy_data(0.4)
    n = len(y)
    D = np.random.RandomState(2).randint(1, 5, n).astype(float) if weighted else np.ones(n)
    model = SlipperClassifier(n_estimators=8, random_state=0).fit(
        X, y, sample_weight=D if weighted else None)
    assert len(model.estimators_) == 8

    D = D / D.sum()
    total = np.zeros(n)
    for estimator, weight, error in zip(
            model.estimators_, model.estimator_weights_, model.estimator_errors_):
        covers = _covers(X, estimator.rule)
        W_plus, W_minus = D[covers & (y == 1)].sum(), D[covers & (y == 0)].sum()
        confidence = 0.5 * np.log((W_plus + 1 / (2 * n)) / (W_minus + 1 / (2 * n)))
        assert np.isclose(weight, 2 * confidence)
        assert np.isclose(error, 1 - (np.sqrt(W_plus) - np.sqrt(W_minus)) ** 2)
        # only the default rule may vote against the second class
        assert confidence > 0 or not estimator.rule
        total += confidence * covers
        D = D * np.exp(-confidence * covers * (2 * y - 1))
        D /= D.sum()

    np.testing.assert_allclose(model.decision_function(X), 2 * total, atol=1e-12)
    np.testing.assert_array_equal(model.predict(X), total > 0)
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], 1 / (1 + np.exp(-2 * total)))


def test_rules_are_learned_from_the_weights_of_their_own_samples():
    """The weights were not split along with the samples

    A rule was grown on a shuffled part of the data, but weighted with the first
    entries of the unshuffled weights. Here all the weight is on samples that
    follow feature 0, and the others follow feature 3 instead.
    """
    rng = np.random.RandomState(0)
    X = rng.randn(400, 4)
    trusted = np.arange(400) % 4 == 0
    y = np.where(trusted, X[:, 0] > 0, X[:, 3] > 0).astype(int)
    for seed in range(5):
        estimator = SlipperBaseEstimator(random_state=seed).fit(
            X, y, sample_weight=trusted.astype(float))
        assert np.mean(estimator.predict(X)[trusted] == y[trusted]) > 0.85


def test_rules_are_pruned():
    """Pruning compared the grown rule with itself, so it never removed a condition"""
    X, y = _noisy_data(0.4)
    y = np.where(np.random.RandomState(3).rand(len(y)) < 0.2, 1 - y, y)

    grown, pruned = [], []

    class Recorder(SlipperBaseEstimator):
        def _prune_rule(self, *args):
            grown.append(args[-1])
            pruned.append(super()._prune_rule(*args))
            return pruned[-1]

    for seed in range(10):
        Recorder(random_state=seed).fit(X, y)
    # only the last conditions are removed
    assert all(g[:len(p)] == p for g, p in zip(grown, pruned))
    assert sum(map(len, pruned)) < sum(map(len, grown))


def test_base_estimator_refits_on_another_sample_size():
    """The weights of the first fit were kept and used for the second one"""
    X, y = _data()
    estimator = SlipperBaseEstimator(random_state=0).fit(X[:100], y[:100])
    estimator.fit(X, y)
    fresh = SlipperBaseEstimator(random_state=0).fit(X, y)
    assert estimator.rule == fresh.rule


def test_staged_predictions_end_at_the_final_model():
    X, y = _noisy_data(0.4)
    model = SlipperClassifier(n_estimators=6, random_state=0).fit(X, y)
    stages = list(model.staged_predict_proba(X))
    assert len(stages) == 6
    np.testing.assert_allclose(stages[-1], model.predict_proba(X))
    np.testing.assert_array_equal(list(model.staged_predict(X))[-1], model.predict(X))


def test_get_rules_lists_every_vote():
    """The weights in get_rules() add up to the decision function"""
    X, y = _noisy_data(0.2)
    model = SlipperClassifier(random_state=0).fit(X, y)
    rules = model.get_rules()
    always = rules.loc[rules['rule'] == 'else', 'prediction'].sum()
    nothing_holds = ~np.any([_covers(X, e.rule) for e in model.estimators_ if e.rule], axis=0)
    assert nothing_holds.any()
    np.testing.assert_allclose(model.decision_function(X)[nothing_holds], always)
