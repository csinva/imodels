import warnings

import numpy as np
import pandas as pd
import pytest

from imodels import FastRiskScoreClassifier
from imodels.algebraic.risk_score import solver

pytestmark = pytest.mark.skipif(not solver.HAVE_NUMBA, reason='needs numba')


@pytest.fixture(scope='module')
def data():
    rng = np.random.RandomState(0)
    frame = pd.DataFrame({'X0': rng.randn(300).round(2), 'X1': rng.randn(300).round(2),
                          'X2': rng.choice(['a', 'b', 'c'], 300)})
    y = (frame.X0 + frame.X1 + (frame.X2 == 'b') + 0.5 * rng.randn(300) > 0).astype(int)
    return frame, y


@pytest.mark.parametrize('convert', [lambda frame: frame.to_numpy(), lambda frame: frame.to_numpy().tolist()],
                         ids=['array', 'list'])
def test_numbers_next_to_text_stay_numeric(data, convert):
    """Every column of an object array was treated as categorical"""
    frame, y = data
    model = FastRiskScoreClassifier().fit(convert(frame[:200]), y[:200])
    expected = FastRiskScoreClassifier().fit(frame[:200], y[:200])
    assert model.points_ == expected.points_
    np.testing.assert_allclose(model.predict_proba(convert(frame[200:])), expected.predict_proba(frame[200:]))
    assert model.score(convert(frame[200:]), y[200:]) > 0.7


def test_unseen_level_without_warning(data):
    """pandas is going to raise an error for the way this was done"""
    frame, y = data
    model = FastRiskScoreClassifier().fit(frame[['X2']], y)
    new = pd.DataFrame({'X2': ['d', 'b']})
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        proba = model.predict_proba(new)[:, 1]
    assert proba[0] < proba[1]


def test_numeric_object_array(data):
    X, y = data[0][['X0', 'X1']].to_numpy(), data[1]
    assert FastRiskScoreClassifier().fit(X.astype(object), y).points_ == FastRiskScoreClassifier().fit(X, y).points_
