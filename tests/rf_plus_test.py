import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge

from imodels.importance.rf_plus import RandomForestPlusClassifier, RandomForestPlusRegressor


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(80, 3), columns=['a', 'b', 'c'])
    return X, (3 * X['a'] + X['b']).to_numpy()


def test_regressor_matches_columns_by_name(data):
    X, y = data
    model = RandomForestPlusRegressor(RandomForestRegressor(5, random_state=0)).fit(X, y)

    np.testing.assert_allclose(model.predict(X[['c', 'a', 'b']]), model.predict(X))
    np.testing.assert_allclose(model.predict(X.to_numpy()), model.predict(X))


def test_classifier_matches_columns_by_name(data):
    X, y = data
    model = RandomForestPlusClassifier(RandomForestClassifier(5, random_state=0)).fit(X, (y > 0).astype(int))

    np.testing.assert_allclose(model.predict_proba(X[['c', 'a', 'b']]), model.predict_proba(X))
    np.testing.assert_array_equal(model.predict(X[['c', 'a', 'b']]), model.predict(X))


def test_sklearn_recognizes_the_task():
    assert is_regressor(RandomForestPlusRegressor())
    assert is_classifier(RandomForestPlusClassifier())


@pytest.mark.parametrize('labels', [[10, 20], ['no', 'yes']])
def test_results_do_not_depend_on_the_labels(data, labels):
    X, y = data
    y, labels = (y > 0).astype(int), np.array(labels)
    forest = RandomForestClassifier(5, random_state=0)
    expected = RandomForestPlusClassifier(clone(forest)).fit(X, y)

    model = RandomForestPlusClassifier(clone(forest)).fit(X, labels[y])

    np.testing.assert_allclose(model.predict_proba(X), expected.predict_proba(X))
    np.testing.assert_array_equal(model.predict(X), labels[expected.predict(X)])
    np.testing.assert_allclose(model.get_mdi_plus_scores(X, labels[y])['importance'],
                               expected.get_mdi_plus_scores(X, y)['importance'])


def test_samples_that_are_never_out_of_bag(data):
    X, y = data
    model = RandomForestPlusRegressor(RandomForestRegressor(3, random_state=0), prediction_model=Ridge())

    assert model.fit(X, y).prediction_score_['r2'][0] > 0.8
