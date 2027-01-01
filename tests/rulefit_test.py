import numpy as np
import pytest
from scipy.special import expit
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils._testing import ignore_warnings

from imodels.rule_set.rule_fit import RuleFitClassifier, RuleFitRegressor
from imodels.util.sklearn_compat import _logistic_regression
from imodels.util.transforms import FriedScale


## Testing FriedScale():
def test_fried_scale():
    x_scale_test = np.zeros([100, 2])
    x_scale_test[0:5, 0] = -100
    x_scale_test[5:10, 0] = 100
    x_scale_test[10:55, 0] = 1
    x_scale_test[5:55,
    1] = 1  # winsorised version of first column at trim=0.1: note, will not be scaled because it is already an indicator function, as per FP004
    fs = FriedScale()  # trim_quantile=0.1)
    fs.train(x_scale_test)
    '''
    np.testing.assert_array_equal(fs.scale(x_scale_test),
                                  np.hstack([x_scale_test[:, 1].reshape([-1, 1]) * 0.4 / np.std(x_scale_test[:, 1]),
                                             x_scale_test[:, 1].reshape([-1, 1])]))
                                             
'''


# @ignore_warnings(category=ConvergenceWarning)
def test_integration():
    X = np.array([[1, 99, 43, 34],
                  [1, 76, 22, 10],
                  [0, 83, 11, 0],
                  [0, 99, 74, 33],
                  [0, 53, 40, 34]])
    y = np.array([1, 0, 1, 1, 0])

    rfr = RuleFitRegressor(exp_rand_tree_size=False, n_estimators=500, random_state=1, include_linear=False,
                           max_rules=None, alpha=0.1)
    rfr.fit(X, y)
    print(len(rfr._get_rules()))
    expected = np.array([0.83333333, 0.25, 0.83333333, 0.83333333, 0.25])
    assert np.allclose(rfr.predict(X), expected, atol=1.0e-04)

    rfr = RuleFitRegressor(exp_rand_tree_size=False, n_estimators=5, random_state=0, max_rules=None, alpha=0.01)
    rfr.fit(X, y)
    expected = np.array([0.89630491, 0.15375469, 0.89624531, 1.05000033, 0.00369476])
    assert np.allclose(rfr.predict(X), expected)


    rfr = RuleFitRegressor(exp_rand_tree_size=False, n_estimators=5, random_state=0,
                           max_rules=None, alpha=0.01, tree_generator=RandomForestClassifier())
    rfr.fit(X, y)
    # expected = np.array([0.89630491, 0.15375469, 0.89624531, 1.05000033, 0.00369476])
    # assert np.allclose(rfr.predict(X), expected)

def test_sample_fract_is_used():
    """sample_fract should control the subsample used to generate the trees

    Regression test for https://github.com/csinva/imodels/issues/200: the
    parameter was stored but never passed on, so it had no effect.
    """
    X = np.random.RandomState(0).randn(200, 4)
    y = X[:, 0] + 0.1 * np.random.RandomState(1).randn(200)

    def fit_rules(sample_fract):
        # cv=False: the rules come from the trees, so the alpha search needs no CV here
        m = RuleFitRegressor(sample_fract=sample_fract, random_state=0,
                             exp_rand_tree_size=False, n_estimators=10, cv=False)
        m.fit(X, y)
        return [str(rule) for rule in m.rules_]

    # different subsampling fractions should give different rule sets
    assert fit_rules(0.2) != fit_rules(0.9)

    # the default is unchanged (Friedman & Popescu's heuristic), and is not
    # simply whatever an explicit fraction gives
    assert fit_rules('default') == fit_rules('default')
    assert fit_rules('default') != fit_rules(0.9)
def test_set_params_lin_trim_quantile():
    """lin_trim_quantile set after construction should be used when fitting

    Regression test for https://github.com/csinva/imodels/issues/222: the
    winsorizer/scaler used to be built in __init__, so set_params had no effect.
    """
    X = np.random.RandomState(0).randn(50, 3)
    y = (X[:, 0] > 0).astype(int)

    # a small max_rules ends the cross-validated alpha search early
    via_init = RuleFitRegressor(lin_trim_quantile=0.04, random_state=0, max_rules=3)
    via_set_params = RuleFitRegressor(random_state=0, max_rules=3).set_params(
        lin_trim_quantile=0.04)

    via_init.fit(X, y)
    via_set_params.fit(X, y)

    assert via_set_params.friedscale.winsorizer.trim_quantile == 0.04
    assert (via_init.friedscale.winsorizer.trim_quantile ==
            via_set_params.friedscale.winsorizer.trim_quantile)
    assert np.allclose(via_init.predict(X), via_set_params.predict(X))


def test_tree_generator_is_not_modified():
    """A supplied tree_generator should be left alone, fitted or not

    Regression test for https://github.com/csinva/imodels/issues/133: rule
    extraction set warm_start/n_estimators/max_leaf_nodes on the caller's
    estimator, which both modified it and raised
    "n_estimators=1 must be larger or equal to estimators_.shape[0]"
    when the estimator had already been fitted.
    """
    from sklearn.ensemble import GradientBoostingClassifier

    X = np.random.RandomState(0).randn(60, 3)
    y = (X[:, 0] > 0).astype(int)

    # a separately tuned and already-fitted generator
    generator = GradientBoostingClassifier(n_estimators=20, random_state=0)
    generator.fit(X, y)
    params_before = dict(generator.get_params())
    n_estimators_before = len(generator.estimators_)

    model = RuleFitClassifier(tree_generator=generator, random_state=0, cv=False)
    model.fit(X, y)  # used to raise ValueError
    assert len(model.rules_) > 0

    # the caller's estimator is untouched
    assert generator.get_params() == params_before
    assert len(generator.estimators_) == n_estimators_before

    # an unfitted generator still works
    unfitted = GradientBoostingClassifier(n_estimators=20, random_state=0)
    RuleFitClassifier(tree_generator=unfitted, random_state=0, cv=False).fit(X, y)
    assert not hasattr(unfitted, 'estimators_')


def test_rulefit_invalid_params():
    import pytest

    X = np.random.RandomState(0).randn(60, 3)
    y = (X[:, 0] > 0).astype(int)

    # negative max_rules used to crash with a bare IndexError from
    # score_linear; tree_size < 1 with numpy's "scale < 0"
    with pytest.raises(ValueError, match="max_rules must be non-negative"):
        RuleFitClassifier(max_rules=-1, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="tree_size must be at least 1"):
        RuleFitClassifier(tree_size=0, random_state=0).fit(X, y)


def _imbalanced_data(n=2000):
    """Labels drawn from a known logistic model, with roughly a third positives"""
    rng = np.random.RandomState(0)
    X = rng.randn(n, 3)
    y = rng.binomial(1, expit(1.5 * X[:, 0] - X[:, 1] - 1))
    return X, y


@pytest.mark.parametrize('include_linear', [True, False])
def test_predict_proba_matches_logistic_regression(include_linear):
    """predict_proba should be that of the logistic regression fit on the terms

    The model's log-odds f used to go through softmax([1 - f, f]), which is
    sigmoid(2f - 1) rather than sigmoid(f).
    """
    X, y = _imbalanced_data()
    model = RuleFitClassifier(n_estimators=10, max_rules=None, alpha=1.0,
                              include_linear=include_linear, random_state=0)
    model.fit(X, y)

    # refit the final linear model directly on the same linear terms and rules
    rules = model._extract_rules(X, y)
    terms = model.transform(X, rules)
    if include_linear:
        terms = np.hstack([model.friedscale.scale(X), terms])
    logistic = _logistic_regression(penalty='l1', alpha=1.0, solver='liblinear',
                                    random_state=0, max_iter=200).fit(terms, y)

    np.testing.assert_allclose(model.predict_proba(X), logistic.predict_proba(terms),
                               atol=1e-6)
    np.testing.assert_array_equal(model.predict(X), logistic.predict(terms))


def test_predict_proba_is_calibrated_on_average():
    """The mean predicted probability should be close to the rate of positives"""
    X, y = _imbalanced_data()
    model = RuleFitClassifier(n_estimators=10, max_rules=10, cv=False, random_state=0)
    probs = model.fit(X, y).predict_proba(X)[:, 1]
    assert abs(probs.mean() - y.mean()) < 0.02


@pytest.mark.parametrize("random_state", [None, 0])
def test_fit_leaves_global_random_state_alone(random_state):
    rng = np.random.RandomState(0)
    X = rng.randn(200, 6)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    np.random.seed(123)
    expected = np.random.rand(3)
    np.random.seed(123)
    RuleFitClassifier(n_estimators=10, random_state=random_state).fit(X, y)
    np.testing.assert_array_equal(np.random.rand(3), expected)
