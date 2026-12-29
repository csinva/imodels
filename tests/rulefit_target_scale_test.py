"""RuleFit must not depend on the units of the target"""
import numpy as np
import pytest

from imodels import RuleFitRegressor


@pytest.mark.parametrize('scale', [1e-6, 1e6])
def test_units_of_the_target_do_not_matter(scale):
    """With small targets, all the rules were dropped after fitting

    The coefficients scale with y, but the threshold for treating them as zero
    grew as y became smaller.
    """
    rng = np.random.RandomState(0)
    X = rng.randn(200, 3)
    y = 5 + (X[:, 0] > 0) * (X[:, 1] > 0) + 0.1 * rng.randn(200)

    expected = RuleFitRegressor(random_state=0, cv=False).fit(X, y)
    model = RuleFitRegressor(random_state=0, cv=False).fit(X, y * scale)
    assert len(model.rules_) == len(expected.rules_) > 0
    np.testing.assert_allclose(model.predict(X) / scale, expected.predict(X), rtol=1e-3)
