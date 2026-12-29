"""True and False must give the same model as 1 and 0, e.g. for the output of pd.get_dummies"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import is_classifier

import imodels


@pytest.fixture(scope='module')
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(200, 4) < [.5, .3, .6, .5], columns=list('abcd'))
    y = 2. * X['a'] + X['b'] * X['c'] + .3 * rng.normal(size=len(X))
    return X, y.values


@pytest.mark.parametrize('name', ['BayesianRuleListClassifier', 'FPLassoClassifier', 'FPLassoRegressor',
                                  'RuleFitClassifier', 'RuleFitRegressor', 'SLIMClassifier', 'SLIMRegressor',
                                  'SlipperClassifier'])
def test_boolean_features(name, data):
    X, y = data
    kwargs = {'BayesianRuleListClassifier': dict(max_iter=2000, n_chains=2),
              'SLIMClassifier': {}, 'SLIMRegressor': {},
              'SlipperClassifier': dict(n_estimators=2, random_state=0)}.get(name, dict(n_estimators=5, random_state=0))
    model = getattr(imodels, name)(**kwargs)
    if is_classifier(model):
        y = (y > 1).astype(int)
    expected = model.fit(X.astype(int), y).predict(X.astype(int))
    np.testing.assert_allclose(model.fit(X, y).predict(X), expected)
    np.testing.assert_allclose(model.fit(X.values, y).predict(X.values), expected)
    if is_classifier(model):
        assert np.mean(expected == y) > 0.9


def test_brl_max_iter_can_be_changed(data):
    X, y = data
    model = imodels.BayesianRuleListClassifier(n_chains=2).set_params(max_iter=2000)
    model.fit(X, y > 1)  # used to need more than 25000 iterations, the burn-in of the default max_iter
    assert model.score(X, y > 1) > 0.9
