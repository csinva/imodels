import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from imodels.importance.mdi_plus import ForestMDIPlus
from imodels.importance.ppms import RidgeClassifierPPM
from imodels.importance.ranking_stability import tauAP_b
from imodels.importance.rf_plus import RandomForestPlusClassifier, RandomForestPlusRegressor, _fast_r2_score


@pytest.fixture
def data():
    X = np.random.RandomState(0).randn(120, 3)
    return X, 3 * X[:, 0] + X[:, 1]


@pytest.mark.parametrize('thresholds', [[0], [-1.5, 1.5]])
def test_ridge_classifier_probabilities(data, thresholds):
    X, y = data
    y = np.digitize(y, thresholds)
    model = RandomForestPlusClassifier(RandomForestClassifier(10, random_state=0),
                                       prediction_model=RidgeClassifierPPM())
    model.fit(X, y)

    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)
    assert np.mean(model.predict(X) == y) > 0.9
    # the default score is the log loss, which needs values between 0 and 1
    assert model.get_mdi_plus_scores(X, y)['importance'].argmax() == 0


def test_full_predictions_of_any_classifier_are_probabilities(data):
    X, y = data
    y = (y > 0).astype(int)
    model = RandomForestPlusClassifier(RandomForestClassifier(30, random_state=0),
                                       prediction_model=LogisticRegression())
    model.fit(X, y)

    # how much worse the log loss gets without each feature
    scores = model.get_mdi_plus_scores(X, y, mode='keep_rest')['importance']

    assert scores[0] > 0.1


@pytest.mark.parametrize('seeds', [None, np.arange(3)])
def test_leave_one_out_scores_do_not_need_tree_seeds(data, seeds):
    X, y = data
    model = RandomForestPlusRegressor(RandomForestRegressor(3, random_state=0))
    model.fit(X, y)

    scores = ForestMDIPlus(model.estimators_, model.transformers_, _fast_r2_score,
                           tree_random_states=seeds).get_scores(X, y)

    np.testing.assert_allclose(scores['importance'], model.get_mdi_plus_scores(X, y)['importance'])


def test_stability_scores(data):
    X, y = data
    model = RandomForestPlusRegressor(RandomForestRegressor(5, random_state=0))
    model.fit(X, y)
    model.get_mdi_plus_scores(X, y)

    stability = model.get_mdi_plus_stability_scores(B=3)

    assert stability[['RBO', 'tauAP']].notna().all(axis=None)


def test_rank_correlation_is_a_number():
    x = np.array([3.0, 1.0, 2.0, 5.0])

    assert np.ndim(tauAP_b(x, x)) == 0
    np.testing.assert_allclose([tauAP_b(x, x), tauAP_b(x, -x)], [1, -1])
