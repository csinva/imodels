"""FIGSClassifier.decision_function follows sklearn's convention, so sklearn's wrappers work"""
import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer, load_iris, make_multilabel_classification
from sklearn.ensemble import StackingClassifier
from sklearn.multiclass import OneVsRestClassifier, OutputCodeClassifier

from imodels import FIGSClassifier


@pytest.mark.parametrize('labels', [np.array([0, 1]), np.array(['no', 'yes'])])
def test_binary_scores_are_positive_for_the_second_class(labels):
    X, y = load_breast_cancer(return_X_y=True)
    model = FIGSClassifier(max_rules=6, random_state=0).fit(X, labels[y])

    scores = model.decision_function(X)
    assert scores.shape == (len(X),)
    np.testing.assert_array_equal(
        model.classes_[(scores > 0).astype(int)], model.predict(X))
    np.testing.assert_allclose(
        1 / (1 + np.exp(-scores)), model.predict_proba(X)[:, 1])


def test_multiclass_scores_have_one_column_per_class():
    X, y = load_iris(return_X_y=True)
    model = FIGSClassifier(max_rules=6, random_state=0).fit(X, y)

    scores = model.decision_function(X)
    assert scores.shape == (len(X), 3)
    np.testing.assert_array_equal(scores.argmax(axis=1), model.predict(X))


def test_multilabel_predictions_are_not_all_positive():
    X, Y = make_multilabel_classification(
        n_samples=600, n_features=10, n_classes=4, random_state=0)
    model = OneVsRestClassifier(FIGSClassifier(random_state=0)).fit(X[:400], Y[:400])

    preds = model.predict(X[400:])
    expected = np.column_stack([est.predict(X[400:]) for est in model.estimators_])
    np.testing.assert_array_equal(preds, expected)
    assert (preds == Y[400:]).mean() > 0.7


@pytest.mark.parametrize('wrapper', [
    lambda model: CalibratedClassifierCV(model, cv=3),
    lambda model: StackingClassifier([('figs', model)], stack_method='decision_function'),
    lambda model: OutputCodeClassifier(model, random_state=0),
])
def test_wrappers_with_three_classes(wrapper):
    X, y = load_iris(return_X_y=True)
    model = wrapper(FIGSClassifier(random_state=0)).fit(X, y)
    assert model.score(X, y) > 0.9
