import os
import unittest

import numpy as np
import pandas as pd
import pytest
from scipy.io.arff import loadarff
from sklearn.model_selection import train_test_split

from imodels.rule_list.bayesian_rule_list.bayesian_rule_list import BayesianRuleListClassifier
from imodels.rule_list.bayesian_rule_list.brl_util import proposal
from imodels.discretization import ExtraBasicDiscretizer

path_to_tests = os.path.dirname(os.path.realpath(__file__))


class TestBRL(unittest.TestCase):

    def test_integration_stability(self):
        '''Test on synthetic dataset
        '''
        X = np.array([[0, 0, 1, 1, 0],
                      [1, 0, 0, 0, 0],
                      [0, 0, 1, 0, 0],
                      [1, 0, 0, 0, 0],
                      [1, 1, 0, 1, 1],
                      [1, 1, 1, 1, 1],
                      [0, 1, 1, 1, 1],
                      [1, 0, 1, 1, 1]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        # two short chains: the defaults (3 chains of 50k iterations) take ~3 s
        M = BayesianRuleListClassifier(minsupport=0.02, maxcardinality=1,
                                       max_iter=5000, n_chains=2)
        feat = ['ft1', 'ft2', 'ft3', 'ft4', 'ft5']
        M.fit(X, y, feature_names=feat)
        assert (np.array([M.predict(np.array([row]), threshold=0.5)
                for row in X]).flatten() == y).all()

    # def test_integration_fitting(self):
    #     '''Test on a real (small) dataset
    #     '''
    #     np.random.seed(13)
    #     feature_names = ["#Pregnant", "Glucose concentration test", "Blood pressure(mmHg)",
    #                      "Triceps skin fold thickness(mm)",
    #                      "2-Hour serum insulin (mu U/ml)", "Body mass index", "Diabetes pedigree function",
    #                      "Age (years)"]

    #     data = loadarff(os.path.join(path_to_tests, "test_data/diabetes.arff"))
    #     data_np = np.array(list(map(lambda x: np.array(list(x)), data[0])))
    #     X, y_text = data_np[:, :-1].astype('float32'), data_np[:, -1].astype('str')
    #     y = (y_text == 'tested_positive').astype(int)  # labels 0-1

    #     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8)  # split
    #     disc = ExtraBasicDiscretizer(feature_names, n_bins=3, strategy='uniform')
    #     X_train_disc = disc.fit_transform(pd.DataFrame(X_train, columns=feature_names))
    #     X_test_disc = disc.transform(pd.DataFrame(X_test, columns=feature_names))

    #     # train classifier (allow more iterations for better accuracy; use BigDataRuleListClassifier for large datasets)
    #     print('training...')
    #     model = BayesianRuleListClassifier(max_iter=300, minsupport=0.4, maxcardinality=1, class1label="diabetes",
    #                                        verbose=False)
    #     model.fit(X_train_disc.values, y_train, feature_names=X_train_disc.columns)
    #     preds = model.predict(X_test_disc.values, threshold=0.1)
    #     print("RuleListClassifier Accuracy:", np.mean(y_test == preds), "Learned interpretable model:\n", model)


def test_predict_agrees_with_predict_proba():
    """predict should return the class predict_proba scores highest

    The default threshold was 0.1, so on data the model cannot separate,
    predict returned every sample as positive while predict_proba said the
    opposite -- worse than predicting the majority class.
    """
    rng = np.random.RandomState(3)
    X = (rng.randn(400, 5) > 0).astype(int)
    y = ((X[:, 0] + 1.5 * rng.randn(400)) > 1.4).astype(int)  # weak signal

    model = BayesianRuleListClassifier(
        max_iter=2000, n_chains=1, random_state=0).fit(X, y)

    probs = model.predict_proba(X)
    expected = np.asarray(model.classes_)[np.argmax(probs, axis=1)]
    assert np.array_equal(model.predict(X), expected)

    # never worse than always guessing the majority class
    accuracy = np.mean(model.predict(X) == y)
    assert accuracy >= max(y.mean(), 1 - y.mean()) - 1e-9

    # the threshold is still adjustable for a different operating point
    assert np.mean(model.predict(X, threshold=0.1)) >= np.mean(model.predict(X))


def test_learnable_task_is_unaffected():
    """Data the model can separate predicts the same as before"""
    rng = np.random.RandomState(3)
    X = (rng.randn(400, 5) > 0).astype(int)
    y = ((X[:, 0] + X[:, 1]) >= 2).astype(int)

    model = BayesianRuleListClassifier(
        max_iter=2000, n_chains=1, random_state=0).fit(X, y)
    assert np.mean(model.predict(X) == y) > 0.9


def _binary_data(n_features, n=200):
    rng = np.random.RandomState(0)
    X = (rng.rand(n, n_features) < 0.5).astype(int)
    y = (rng.rand(n) < np.where(X[:, 0] == 1, 0.85, 0.2)).astype(int)
    return X, y


def test_single_column():
    """With one candidate rule there is nothing to add to a list that has it"""
    X, y = _binary_data(1)
    model = BayesianRuleListClassifier(max_iter=1000, n_chains=2).fit(X, y)
    probs = model.predict_proba(X)[:, 1]
    assert probs[X[:, 0] == 1] == pytest.approx(y[X[:, 0] == 1].mean(), abs=0.02)
    assert probs[X[:, 0] == 0] == pytest.approx(y[X[:, 0] == 0].mean(), abs=0.02)


def test_no_frequent_rule():
    """Without any candidate rule the model predicts the base rate"""
    X, y = _binary_data(3)
    model = BayesianRuleListClassifier(max_iter=100, n_chains=2, minsupport=0.99).fit(X, y)
    assert model.predict_proba(X)[:, 1] == pytest.approx(y.mean(), abs=0.01)
    assert model.get_rules()['rule'].tolist() == ['else']


def test_get_rules_has_probabilities_and_else():
    X, y = _binary_data(3)
    model = BayesianRuleListClassifier(max_iter=1000, n_chains=1).fit(X, y)
    rules = model.get_rules()
    assert rules['rule'].iloc[-1] == 'else'
    assert len(rules) > 1
    # a rule after a more general one may never be reached
    assert set(rules['prediction']) >= set(model.predict_proba(X)[:, 1])


@pytest.mark.parametrize('n_rules', [1, 2, 3, 5])
def test_reverse_moves_cancel(n_rules):
    """The ratio of a move and the ratio of its reverse have to multiply to 1"""
    log_ratios = {}
    for n_on_list in range(n_rules + 1):
        d_t = [*range(1, n_on_list + 1), 0, *range(n_on_list + 1, n_rules + 1)]
        for seed in range(50):
            np.random.seed(seed)
            _, log_ratio, n_new, _ = proposal(d_t, n_on_list, None, None, None)
            log_ratios[n_on_list, n_new] = log_ratio
    for n in range(n_rules):
        assert log_ratios[n, n + 1] + log_ratios[n + 1, n] == pytest.approx(0)
