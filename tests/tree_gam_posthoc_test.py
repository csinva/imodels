import numpy as np
import pytest

from imodels import TreeGAMClassifier, TreeGAMRegressor


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    signal = 3 * np.sin(X[:, 0]) + 2 * X[:, 1]
    return X, signal + rng.normal(0, 0.3, 300), signal


@pytest.mark.parametrize('posthoc', ['ridge', 'nnls', 'elasticnet'])
@pytest.mark.parametrize('decay_rate', [1.0, 0.9])
def test_posthoc_coefs_account_for_marginal_effects(posthoc, decay_rate, capsys):
    """The posthoc fit must target the residuals of the bias and the marginal effects

    It used to ignore the marginal effects and the decay coefficients, although
    predict_proba uses both, so the marginal effects were counted twice.
    """
    X, y, signal = _data()
    params = dict(
        n_boosting_rounds=20, learning_rate=0.1, n_boosting_rounds_marginal=20,
        fit_linear_marginal='ridge', decay_rate_towards_marginal=decay_rate,
        random_state=0)
    plain = TreeGAMRegressor(**params).fit(X, y)
    fitted = TreeGAMRegressor(fit_posthoc_tree_coefs=posthoc, **params).fit(X, y)

    def mse(model):
        return np.mean((model.predict(X) - signal) ** 2)

    assert mse(fitted) <= 1.05 * mse(plain)
    # nothing is printed unless verbose is set
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('cls', [TreeGAMRegressor, TreeGAMClassifier])
def test_posthoc_coefs_without_boosting_rounds(cls):
    X, y, _ = _data()
    if cls is TreeGAMClassifier:
        y = (y > 0).astype(int)
    params = dict(n_boosting_rounds=0, n_boosting_rounds_marginal=5, random_state=0)
    expected = cls(**params).fit(X, y).predict_proba(X)
    fitted = cls(fit_posthoc_tree_coefs='ridge', **params).fit(X, y)
    assert np.array_equal(fitted.predict_proba(X), expected)
