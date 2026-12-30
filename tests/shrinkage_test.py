import random
from functools import partial

import numpy as np
from sklearn.ensemble import VotingRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imodels import HSTreeClassifier, HSTreeClassifierCV, \
    HSTreeRegressor, HSTreeRegressorCV, C45TreeClassifier
from imodels.tree.c45_tree.c45_tree import HSC45TreeClassifierCV
from imodels.util.tree import compute_tree_complexity
import random
from functools import partial

import numpy as np
from sklearn.ensemble import VotingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imodels import HSTreeClassifier, HSTreeClassifierCV, \
    HSTreeRegressor, HSTreeRegressorCV, C45TreeClassifier
from imodels.tree.c45_tree.c45_tree import HSC45TreeClassifierCV


class TestShrinkage:
    '''Tests simple classification for different models. Note: still doesn't test all the models!
    '''

    def setup_method(self):
        np.random.seed(13)
        random.seed(13)
        self.n = 20
        self.p = 2
        self.X_classification_binary = (
            np.random.randn(self.n, self.p) > 0).astype(int)

        # y = x0 > 0
        self.y_classification_binary = (
            self.X_classification_binary[:, 0] > 0).astype(int)

        # flip labels for last few
        self.y_classification_binary[-2:] = 1 - \
            self.y_classification_binary[-2:]
        self.X_regression = np.random.randn(self.n, self.p)
        self.y_regression = self.X_regression[:,
                                              0] + np.random.randn(self.n) * 0.01

    def test_classification_shrinkage(self):
        '''Test imodels on basic binary classification task
        '''

        for model_type in [
            partial(HSTreeClassifier, estimator_=DecisionTreeClassifier()),
            partial(HSTreeClassifier, estimator_=GradientBoostingClassifier()),
            partial(HSTreeClassifier, estimator_=DecisionTreeClassifier()),
            partial(HSTreeClassifierCV, estimator_=DecisionTreeClassifier()),
            partial(HSTreeClassifierCV, estimator_=RandomForestClassifier()),
            partial(HSC45TreeClassifierCV, estimator_=C45TreeClassifier()),
            HSTreeClassifierCV,  # default estimator is Decision tree with 25 max_leaf_nodes
        ]:
            init_kwargs = {}
            m = model_type(**init_kwargs)

            X = self.X_classification_binary
            m.fit(X, self.y_classification_binary)

            # test predict()
            preds = m.predict(X)  # > 0.5).astype(int)
            assert preds.size == self.n, 'predict() yields right size'

            # test preds_proba()
            preds_proba = m.predict_proba(X)
            assert len(preds_proba.shape) == 2, 'preds_proba has 2 columns'
            assert preds_proba.shape[1] == 2, 'preds_proba has 2 columns'
            assert np.max(
                preds_proba) < 1.1, 'preds_proba has no values over 1'
            assert (np.argmax(preds_proba, axis=1) == preds).all(
            ), ("predict_proba and ""predict correspond")

            # test acc
            acc_train = np.mean(preds == self.y_classification_binary)
            # print(type(m), m, 'final acc', acc_train)
            assert acc_train > 0.8, 'acc greater than 0.8'

            # complexity
            assert m.complexity_ > 0, 'complexity is greater than 0'

    def test_recognized_by_sklearn(self):
        base_models = [('hs', HSTreeRegressor(DecisionTreeRegressor())),
                       ('dt', DecisionTreeRegressor())]
        comb_model = VotingRegressor(estimators=base_models,
                                     n_jobs=2,
                                     verbose=2)
        comb_model.fit(self.X_classification_binary, self.y_regression)

    def test_regression_shrinkage(self):
        '''Test imodels on basic binary classification task
        '''
        for model_type in [partial(HSTreeRegressor, estimator_=DecisionTreeRegressor()),
                           partial(HSTreeRegressorCV,
                                   estimator_=DecisionTreeRegressor()),
                           ]:
            m = model_type()
            m.fit(self.X_regression, self.y_regression)

            preds = m.predict(self.X_regression)
            assert preds.size == self.n, 'predictions are right size'

            mse = np.mean(np.square(preds - self.y_regression))
            assert mse < 1, 'mse less than 1'

            # complexity
            assert m.complexity_ > 0, 'complexity is greater than 0'


if __name__ == '__main__':
    t = TestShrinkage()
    t.setup_method()
    t.test_classification_shrinkage()


def _shrink_node_by_node(tree, scheme, reg_param):
    """The definition of hierarchical shrinkage, one node at a time"""
    values, n = tree.value, tree.weighted_n_node_samples
    if not np.allclose(values[0].sum(), 1) and values.shape[2] > 1:  # counts in scikit-learn < 1.3
        values = values / n[:, None, None]
    shrunk = np.empty(values.shape)

    def recurse(i, path):
        path = path + [i]
        is_leaf = tree.children_left[i] == -1
        if scheme == 'leaf_based':
            strength = 1 + reg_param / n[i] if is_leaf else 1
            shrunk[i] = values[0] + (values[i] - values[0]) / strength
        else:
            shrunk[i] = values[0]
            for parent, child in zip(path[:-1], path[1:]):
                strength = 1 + reg_param / (n[parent] if scheme == 'node_based' else 1)
                shrunk[i] += (values[child] - values[parent]) / strength
        if not is_leaf:
            recurse(tree.children_left[i], path)
            recurse(tree.children_right[i], path)

    recurse(0, [])
    return shrunk


def test_shrinkage_matches_its_definition():
    rng = np.random.RandomState(0)
    X = rng.randn(300, 4)
    signal = X[:, 0] + X[:, 1] * X[:, 2]
    weight = rng.randint(1, 4, 300)
    for scheme in ['node_based', 'leaf_based', 'constant']:
        for tree, y in [(DecisionTreeRegressor(random_state=0), signal + rng.randn(300)),
                        (DecisionTreeClassifier(random_state=0, max_depth=6), np.digitize(signal, [-0.5, 0.5]))]:
            tree.fit(X, y, sample_weight=weight)
            expected = _shrink_node_by_node(tree.tree_, scheme, reg_param=5)
            model_class = HSTreeRegressor if isinstance(tree, DecisionTreeRegressor) else HSTreeClassifier
            model = model_class(tree, reg_param=5, shrinkage_scheme_=scheme)
            np.testing.assert_allclose(model.estimator_.tree_.value, expected)


def test_str_with_ensemble_estimator():
    """Printing a shrunk ensemble should summarize it rather than raise

    Regression test for https://github.com/csinva/imodels/issues/212:
    export_text only renders a single tree, so str() raised
    InvalidParameterError for RandomForest/GradientBoosting estimators.
    """
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor

    X = np.random.RandomState(0).randn(60, 3)
    y = X[:, 0]

    for estimator in [RandomForestRegressor(n_estimators=3, random_state=0),
                      GradientBoostingRegressor(n_estimators=3, random_state=0)]:
        model = HSTreeRegressor(estimator_=estimator).fit(X, y)
        printed = str(model)
        assert type(estimator).__name__ in printed
        assert '3 trees' in printed

    # single trees still print the tree itself
    single = HSTreeRegressor(DecisionTreeRegressor(max_leaf_nodes=3)).fit(X, y)
    printed = str(single)
    assert ' ?' in printed and '\u251c\u2500' in printed  # the tree, as text

    # unfitted models still print their parameters
    assert 'reg_param' in str(HSTreeRegressor(RandomForestRegressor()))
def test_unsupported_estimator_raises():
    """Shrinkage should reject models it cannot actually shrink

    Regression test for https://github.com/csinva/imodels/issues/199: wrapping
    an unsupported model used to fit and predict without error while leaving it
    completely unchanged.
    """
    import pytest
    from sklearn.linear_model import LinearRegression, LogisticRegression

    X = np.random.RandomState(0).randn(50, 3)

    with pytest.raises(ValueError, match='not supported by hierarchical shrinkage'):
        HSTreeClassifier(LogisticRegression()).fit(X, (X[:, 0] > 0).astype(int))

    with pytest.raises(ValueError, match='not supported by hierarchical shrinkage'):
        HSTreeRegressor(LinearRegression()).fit(X, X[:, 0])


def test_supported_estimators_still_shrink():
    """Trees and tree ensembles remain supported and are actually modified"""
    from copy import deepcopy

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor

    X = np.random.RandomState(0).randn(80, 3)
    y = X[:, 0]

    for estimator in [DecisionTreeRegressor(max_leaf_nodes=8),
                      RandomForestRegressor(n_estimators=3, random_state=0)]:
        unshrunk = deepcopy(estimator).fit(X, y)
        shrunk = HSTreeRegressor(deepcopy(estimator), reg_param=50).fit(X, y)
        assert not np.allclose(unshrunk.predict(X), shrunk.predict(X)), \
            f'shrinkage had no effect on {type(estimator).__name__}'


def test_missing_values_are_passed_to_the_estimator():
    """Shrinkage should not reject NaN that the wrapped estimator can handle

    Regression test for https://github.com/csinva/imodels/issues/213: imodels
    validated X itself and raised "Input contains NaN" before the estimator --
    which for sklearn trees and forests supports missing values -- saw the data.
    """
    import pytest
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    rng = np.random.RandomState(0)
    X = rng.randn(80, 3)
    y = (X[:, 0] > 0).astype(int)
    X_nan = X.copy()
    X_nan[::7, 1] = np.nan

    for estimator in [DecisionTreeClassifier(max_leaf_nodes=8),
                      RandomForestClassifier(n_estimators=3, random_state=0)]:
        model = HSTreeClassifier(estimator, reg_param=10).fit(X_nan, y)
        assert model.predict(X_nan).shape == (80,)

    model = HSTreeRegressor(
        DecisionTreeRegressor(max_leaf_nodes=8), reg_param=10).fit(X_nan, X[:, 0])
    assert model.predict(X_nan).shape == (80,)

    # the CV variants score internally, so exercise those too
    assert HSTreeClassifierCV().fit(X_nan, y).predict(X_nan).shape == (80,)

    # estimators that can't handle missing values still say so themselves
    with pytest.raises(ValueError, match='NaN'):
        HSTreeClassifier(
            GradientBoostingClassifier(n_estimators=3)).fit(X_nan, y)


def test_models_do_not_share_a_default_estimator():
    """Two HSTree models must not wrap the same estimator object

    The default estimator used to be built once in the signature, so every
    HSTreeClassifier() shared it and fitting one model refit another's tree.
    """
    assert HSTreeClassifier().estimator_ is not HSTreeClassifier().estimator_
    assert HSTreeRegressor().estimator_ is not HSTreeRegressor().estimator_

    rng = np.random.RandomState(0)
    X = rng.randn(300, 4)
    y = (X[:, 0] + 1.5 * rng.randn(300) > 0).astype(int)

    first = HSTreeClassifier().fit(X, y)
    before = first.predict_proba(X).copy()

    HSTreeClassifier().fit(X, np.roll(y, 7))  # a different model, different labels

    assert np.allclose(before, first.predict_proba(X)), \
        'fitting one model changed another already-fitted model'

    # the defaults themselves still behave
    assert HSTreeRegressor().fit(X, X[:, 0]).predict(X).shape == (300,)
    assert isinstance(HSTreeRegressor().estimator_, DecisionTreeRegressor)
    assert isinstance(HSTreeClassifier().estimator_, DecisionTreeClassifier)


def test_cv_fits_each_tree_once_per_fold():
    """The CV search should not refit the tree for every reg_param

    Shrinkage is post-hoc, so one fit per fold is enough; the tree used to be
    refit for each candidate (see https://github.com/csinva/imodels/issues/175).
    """
    from sklearn.tree import DecisionTreeClassifier as _DTC

    rng = np.random.RandomState(0)
    X = rng.randn(600, 6)
    y = (X[:, 0] + rng.randn(600) > 0).astype(int)

    n_fits = []
    original_fit = _DTC.fit

    def counting_fit(self, *args, **kwargs):
        n_fits.append(1)
        return original_fit(self, *args, **kwargs)

    _DTC.fit = counting_fit
    try:
        model = HSTreeClassifierCV(cv=3).fit(X, y)
    finally:
        _DTC.fit = original_fit

    # one fit per fold, plus the final fit on all the data
    assert len(n_fits) == model.cv + 1, f'{len(n_fits)} tree fits'
    assert len(model.scores_) == len(model.reg_param_list)


def test_cv_scores_are_unchanged():
    """Scoring each reg_param on the same fitted tree gives the same answers"""
    from sklearn.tree import DecisionTreeClassifier as _DTC

    rng = np.random.RandomState(0)
    X = rng.randn(1500, 10)
    y = (X[:, 0] + rng.randn(1500) > 0).astype(int)

    model = HSTreeClassifierCV(
        estimator_=_DTC(max_leaf_nodes=20, random_state=0), cv=3).fit(X, y)

    # values recorded from the previous implementation, which refit the tree
    # for every reg_param; identical once the tree is deterministic
    expected = [1.239293, 0.664447, 0.617181, 0.563517,
                0.523661, 0.512812, 0.531620]
    assert np.allclose(model.scores_, expected, atol=1e-5)
    assert model.reg_param == 100.0


def test_predict_with_an_already_fitted_estimator():
    """Wrapping a fitted estimator is documented, and predict must work on it

    HSTree.predict mapped the estimator's output through classes_, which only
    exists when HSTree did the fitting, so this raised AttributeError. The CV
    classes rely on this path internally when scoring candidate reg_params.
    """
    from copy import deepcopy

    rng = np.random.RandomState(0)
    X = rng.randn(300, 4)
    y = (X[:, 0] + rng.randn(300) > 0).astype(int)

    base = DecisionTreeClassifier(max_leaf_nodes=8, random_state=0).fit(X, y)
    shrunk = HSTreeClassifier(deepcopy(base), reg_param=10)

    preds = shrunk.predict(X)
    assert preds.shape == (300,)
    assert np.array_equal(preds, shrunk.estimator_.predict(X))

    # when HSTree does the fitting, labels are still decoded
    labelled = HSTreeClassifier(DecisionTreeClassifier(max_leaf_nodes=8)).fit(
        X, np.where(y == 1, 'yes', 'no'))
    assert set(np.unique(labelled.predict(X))) == {'yes', 'no'}


def test_cv_criterion_is_deterministic_and_explicit():
    """Choosing the best reg_param must not disturb the caller's randomness"""
    import pytest
    from sklearn.metrics import accuracy_score, log_loss, mean_squared_error

    from imodels.tree.hierarchical_shrinkage import _get_cv_criterion

    # the direction is read correctly for scorers used by the CV classes
    assert _get_cv_criterion(log_loss) is np.argmin
    assert _get_cv_criterion(mean_squared_error) is np.argmin
    assert _get_cv_criterion(accuracy_score) is np.argmax

    # probing the scorer draws no random numbers
    np.random.seed(42)
    expected = np.random.rand(3)
    np.random.seed(42)
    _get_cv_criterion(log_loss)
    assert np.allclose(expected, np.random.rand(3))

    # a seeded estimator means fitting leaves the global stream alone entirely
    X = np.random.RandomState(0).randn(200, 4)
    y = (X[:, 0] > 0).astype(int)
    np.random.seed(42)
    HSTreeClassifierCV(
        estimator_=DecisionTreeClassifier(max_leaf_nodes=20, random_state=0),
        reg_param_list=[0.1, 1, 10]).fit(X, y)
    assert np.allclose(expected, np.random.rand(3))

    # a scorer whose direction can't be read says so instead of failing later
    with pytest.raises(ValueError, match='higher or lower'):
        _get_cv_criterion(lambda y_true, y_pred: 0.5)


def test_complexity_of_an_ensemble_does_not_touch_it():
    """Complexity is read off the trees, so it must not modify the estimator"""
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.RandomState(0)
    X = rng.randn(300, 4)
    y = (X[:, 0] + rng.randn(300) > 0).astype(int)

    forest = RandomForestClassifier(n_estimators=5, random_state=0)
    model = HSTreeClassifier(forest, reg_param=10).fit(X, y)

    per_tree = [compute_tree_complexity(t.tree_)
                for t in model.estimator_.estimators_]
    assert model.complexity_ == sum(per_tree)

    # reading it again gives the same answer (nothing was consumed or changed)
    predictions = model.predict_proba(X).copy()
    assert model.complexity_ == sum(compute_tree_complexity(t.tree_)
                                    for t in model.estimator_.estimators_)
    assert np.allclose(predictions, model.predict_proba(X))
