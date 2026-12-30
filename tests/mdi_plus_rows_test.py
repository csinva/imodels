"""MDI+ has to split the rows as the trees of the forest did."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from imodels.importance import RandomForestPlusRegressor
from imodels.importance.mdi_plus import _blocked_train_test_split

rng = np.random.RandomState(0)
X = rng.randn(120, 4)
Y = rng.randn(120)
WEIGHT = np.where(np.arange(120) < 40, 3., 1.)


@pytest.mark.parametrize('sample_split', ['oob', 'inbag'])
@pytest.mark.parametrize('params, weight', [({}, None), ({'max_samples': 0.3}, None), ({}, WEIGHT)],
                         ids=['default', 'max_samples', 'sample_weight'])
def test_rows_of_each_tree(params, weight, sample_split, monkeypatch):
    """A fully grown tree reproduces the target exactly on the rows it was fit on, and only there"""
    splits = []

    def record(*args, **kwargs):
        result = _blocked_train_test_split(*args, **kwargs)
        splits.append(result[-2:])
        return result

    monkeypatch.setattr('imodels.importance.mdi_plus._blocked_train_test_split', record)
    model = RandomForestPlusRegressor(rf_model=RandomForestRegressor(60, random_state=0, **params),
                                      prediction_model=Ridge(), sample_split=sample_split)
    model.fit(X, Y, sample_weight=weight)
    model.get_mdi_plus_scores(X, Y)

    trees = model.rf_model.estimators_
    assert len(splits) == 2 * len(trees)  # one for the fit and one for the scores
    for (inbag, oob), tree in zip(splits, list(trees) * 2):
        fits = np.isclose(tree.predict(X), Y)
        np.testing.assert_array_equal(np.unique(inbag), np.flatnonzero(fits))
        np.testing.assert_array_equal(oob, np.flatnonzero(~fits))


def test_no_out_of_bag_rows():
    """Rows the trees were fit on were used as out-of-bag, so noise seemed predictable"""
    forest = RandomForestRegressor(5, bootstrap=False, max_features=1, random_state=0)
    with pytest.raises(ValueError, match='out-of-bag'):
        RandomForestPlusRegressor(rf_model=forest, prediction_model=Ridge(), sample_split='oob').fit(X, Y)
    model = RandomForestPlusRegressor(rf_model=forest, prediction_model=Ridge(), sample_split=None)
    model.fit(X, Y)
    with pytest.raises(ValueError, match='out-of-bag'):
        model.get_mdi_plus_scores(X, Y, sample_split='oob')
