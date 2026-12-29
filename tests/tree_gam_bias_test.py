"""TreeGAM must fit the initial prediction on the weighted training split."""
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from imodels import TreeGAMClassifier, TreeGAMRegressor
from imodels.algebraic.tree_gam_minimal import (TreeGAMMinimalClassifier,
                                               TreeGAMMinimalRegressor)


@pytest.mark.parametrize('regressor', [TreeGAMRegressor, TreeGAMMinimalRegressor])
@pytest.mark.parametrize('weight', [None, 1e38])
def test_validation_targets_do_not_shift_the_first_round(regressor, weight):
    X = np.zeros((12, 1))
    y = np.full(len(X), 0.25, dtype=np.float32)
    # These individual weights fit in float32 but their training sum does not.
    weights = None if weight is None else np.full_like(y, weight)
    _, valid = train_test_split(np.arange(len(X)), test_size=0.25, random_state=0)
    y[valid] = 0.75

    model = regressor(n_boosting_rounds=1, learning_rate=0.25,
                      validation_frac=0.25, random_state=0)
    model.fit(X, y, sample_weight=weights)

    np.testing.assert_allclose(model.predict(X), 0.25)
    assert model.mse_val_ == pytest.approx(0.25)


@pytest.mark.parametrize('classifier', [TreeGAMClassifier, TreeGAMMinimalClassifier])
def test_initial_probability_uses_training_weights(classifier):
    # The stratified split keeps both classes equally frequent.
    X = np.zeros((16, 1))
    y = np.tile([0, 1], 8)
    _, valid = train_test_split(np.arange(len(X)), test_size=0.25,
                                random_state=0, stratify=y)
    weights = np.where(y == 1, 3.0, 1.0)
    weights[valid] = 1.0

    model = classifier(n_boosting_rounds=1, validation_frac=0.25, random_state=0)
    model.fit(X, y, sample_weight=weights)

    np.testing.assert_allclose(model.predict_proba(X)[:, 1], 0.75)


@pytest.mark.parametrize('regressor', [TreeGAMRegressor, TreeGAMMinimalRegressor])
@pytest.mark.parametrize('empty_split', [0, 1])
def test_zero_weight_split_is_rejected(regressor, empty_split):
    X = np.zeros((12, 1))
    weights = np.ones(len(X))
    splits = train_test_split(np.arange(len(X)), test_size=0.25, random_state=0)
    weights[splits[empty_split]] = 0

    model = regressor(n_boosting_rounds=1, validation_frac=0.25, random_state=0)
    with pytest.raises(ValueError, match='weight'):
        model.fit(X, np.ones(len(X)), sample_weight=weights)
