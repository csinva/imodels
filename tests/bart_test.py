import numpy as np
from sklearn.metrics import roc_auc_score

from imodels import BART


def test_probability_columns_follow_the_class_order():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 2)
    y = (X[:, 0] > 0).astype(int)
    model = BART(classification=True, n_trees=10, n_chains=1, n_samples=30,
                 n_burn=30, n_jobs=1).fit(X, y)

    proba = model.predict_proba(X)

    # column 1 is the probability of class 1, as in every other classifier
    assert roc_auc_score(y, proba[:, 1]) > 0.9
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_array_equal(np.round(proba[:, 1]), model.predict(X))


def test_prediction_samples_are_returned():
    rng = np.random.RandomState(0)
    X = rng.randn(40, 2)
    model = BART(n_trees=3, n_chains=1, n_samples=5, n_burn=5, thin=1, n_jobs=1,
                 store_in_sample_predictions=True).fit(X, X[:, 0])

    assert model.prediction_samples.shape == (5, 40)
