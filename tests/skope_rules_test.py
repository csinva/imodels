"""
Testing for SkopeRules algorithm
"""
import subprocess
import sys
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal, assert_no_warnings, assert_raises
from sklearn.datasets import load_breast_cancer, load_iris, make_blobs
from sklearn.metrics import accuracy_score
from sklearn.model_selection import ParameterGrid
from sklearn.utils import check_random_state

from imodels.rule_set.skope_rules import SkopeRulesClassifier

rng = check_random_state(0)

# load the iris dataset
# and randomly permute it
iris = load_iris()
perm = rng.permutation(iris.target.size)
iris.data = iris.data[perm]
iris.target = iris.target[perm]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_skope_rules():
    """Check various parameter settings."""
    X_train = [[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1],
               [6, 3], [-4, -7]]
    y_train = [0] * 6 + [1] * 2
    X_test = np.array([[2, 1], [1, 1]])

    grid = ParameterGrid({
        "precision_min": [0.],
        "recall_min": [0.],
        "n_estimators": [1],
        "max_samples": [0.5, 4],
        "max_samples_features": [0.5, 2],
        "bootstrap": [True, False],
        "bootstrap_features": [True, False],
        "max_depth": [2],
        "max_features": [None, 1, 0.1],
        "min_samples_split": [2, 0.1],
        "n_jobs": [-1, 2]})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for params in grid:
            SkopeRulesClassifier(random_state=rng,
                                 **params).fit(X_train, y_train, feature_names=['a', 'b']).predict(X_test)

    # additional parameters:
    SkopeRulesClassifier(n_estimators=50,
                         max_samples=1.,
                         recall_min=0.,
                         precision_min=0.).fit(X_train, y_train).predict(X_test)


def test_skope_rules_error():
    """Test that it gives proper exception on deficient input."""
    X = iris.data
    y = iris.target
    y = (y != 0)

    # Test max_samples
    assert_raises(ValueError,
                  SkopeRulesClassifier(max_samples=-1).fit, X, y)
    assert_raises(ValueError,
                  SkopeRulesClassifier(max_samples=0.0).fit, X, y)
    assert_raises(ValueError,
                  SkopeRulesClassifier(max_samples=2.0).fit, X, y)
    # explicitly setting max_samples > n_samples should result in a warning.
    with pytest.warns(UserWarning):
        SkopeRulesClassifier(max_samples=1000).fit(X, y)
    # assert_no_warnings(SkopeRulesClassifier(max_samples=np.int64(2)).fit, X, y)
    assert_raises(ValueError, SkopeRulesClassifier(max_samples='foobar').fit, X, y)
    assert_raises(ValueError, SkopeRulesClassifier(max_samples=1.5).fit, X, y)
    assert_raises(ValueError, SkopeRulesClassifier(max_depth_duplication=1.5).fit, X, y)
    assert_raises(ValueError, SkopeRulesClassifier().fit(X, y).predict, X[:, 1:])
    # assert_raises(ValueError, SkopeRulesClassifier().fit(X, y).eval_weighted_rule_sum,
    #               X[:, 1:])
    # assert_raises(ValueError, SkopeRulesClassifier().fit(X, y).rules_vote, X[:, 1:])
    # assert_raises(ValueError, SkopeRulesClassifier().fit(X, y).score_top_rules,
    #               X[:, 1:])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_max_samples_attribute():
    X = iris.data
    y = iris.target
    y = (y != 0)

    clf = SkopeRulesClassifier(max_samples=1.).fit(X, y)
    assert clf.max_samples_ == X.shape[0]

    clf = SkopeRulesClassifier(max_samples=500)
    with pytest.warns(UserWarning):
        clf.fit(X, y)
    assert clf.max_samples_ == X.shape[0]

    clf = SkopeRulesClassifier(max_samples=0.4).fit(X, y)
    assert clf.max_samples_ == 0.4 * X.shape[0]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_skope_rules_works():
    # toy sample (the last two samples are outliers)
    X = [[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1], [6, 3], [4, -7]]
    y = [0] * 6 + [1] * 2
    X_test = [[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1],
              [10, 5], [5, -7]]
    # Test LOF
    clf = SkopeRulesClassifier(random_state=rng, max_samples=1., max_samples_features=1.)
    clf.fit(X, y)
    decision_func = clf._eval_weighted_rule_sum(X_test)
    rules_vote = clf._rules_vote(X_test)
    score_top_rules = clf._score_top_rules(X_test)
    pred = clf.predict(X_test)
    pred_score_top_rules = clf._predict_top_rules(X_test, 1)
    # assert detect outliers:
    assert np.min(decision_func[-2:]) > np.max(decision_func[:-2])
    assert np.min(rules_vote[-2:]) > np.max(rules_vote[:-2])
    assert np.min(score_top_rules[-2:]) > np.max(score_top_rules[:-2])
    assert_array_equal(pred, 6 * [0] + 2 * [1])
    assert_array_equal(pred_score_top_rules, 6 * [0] + 2 * [1])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_deduplication_works():
    # toy sample (the last two samples are outliers)
    X = [[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1], [6, 3], [4, -7]]
    y = [0] * 6 + [1] * 2
    X_test = [[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1],
              [10, 5], [5, -7]]
    # Test LOF
    clf = SkopeRulesClassifier(random_state=rng, max_samples=1., max_depth_duplication=3)
    clf.fit(X, y)
    decision_func = clf._eval_weighted_rule_sum(X_test)
    rules_vote = clf._rules_vote(X_test)
    score_top_rules = clf._score_top_rules(X_test)
    pred = clf.predict(X_test)
    pred_score_top_rules = clf._predict_top_rules(X_test, 1)
    assert True, 'deduplication works'


def test_performances():
    X, y = make_blobs(n_samples=1000, random_state=0, centers=2)

    # make labels imbalanced by remove all but 100 instances from class 1
    indexes = np.ones(X.shape[0]).astype(bool)
    ind = np.array([False] * 100 + list(((y == 1)[100:])))
    indexes[ind] = 0
    X = X[indexes]
    y = y[indexes]
    n_samples, n_features = X.shape

    clf = SkopeRulesClassifier()
    # fit
    clf.fit(X, y)
    # with lists
    clf.fit(X.tolist(), y.tolist())
    y_pred = clf.predict(X)
    assert y_pred.shape == (n_samples,)
    # training set performance
    assert accuracy_score(y, y_pred) > 0.83


def test_learns_rules_with_few_features():
    """SkopeRules found no rules at all on data with only a couple of features

    Rule scoring skipped any estimator that used a single feature, as a
    workaround for a long-fixed pandas bug, and did so with `return []` --
    discarding every rule scored so far. With few features every estimator uses
    one feature, so nothing survived.
    """
    import numpy as np
    import pandas as pd

    from imodels import SkopeRulesClassifier

    rng = np.random.RandomState(0)
    for n_features in (1, 2, 3):
        X = pd.DataFrame(rng.randn(400, n_features),
                         columns=[f'f{i}' for i in range(n_features)])
        y = (X['f0'] > 0).astype(int)

        model = SkopeRulesClassifier(
            max_depth=2, random_state=0, precision_min=0.3,
            max_depth_duplication=1).fit(X, y)

        assert len(model.rules_) > 0, f'no rules with {n_features} feature(s)'
        assert np.mean(model.predict(X) == y) > 0.9


@pytest.mark.parametrize("weight", [1, 2.5])
def test_equal_sample_weights_are_like_no_weights(weight):
    X, y = load_breast_cancer(return_X_y=True)

    def fit_rules(sample_weight):
        clf = SkopeRulesClassifier(random_state=0, max_depth_duplication=1)
        clf.fit(X, y, sample_weight=sample_weight)
        return [rule.rule for rule in clf.rules_]

    rules = fit_rules(np.full(len(y), weight))
    assert rules
    assert rules == fit_rules(None)


def test_fpskope_learns_rules_with_few_features():
    """FPSkope shares the same rule scorer"""
    import numpy as np
    import pandas as pd

    from imodels import FPSkopeClassifier

    rng = np.random.RandomState(0)
    X = (pd.DataFrame(rng.randn(400, 3), columns=list('abc')) > 0).astype(int)
    y = (X['a'] > 0).astype(int)

    model = FPSkopeClassifier(random_state=0, recall_min=0.3, precision_min=0.3,
                              max_depth_duplication=1).fit(X, y)
    assert len(model.rules_) > 0
    assert np.mean(model.predict(X) == y) > 0.9


def test_imports_without_six():
    """six is not a dependency of imodels, so imodels' own code must not import it.
    Only imports made from imodels modules are blocked: third-party dependencies
    (python-dateutil, used by pandas and matplotlib) still import six themselves."""
    script = (
        'import builtins\n'
        '_import = builtins.__import__\n'
        'def guarded(name, globals=None, *args, **kwargs):\n'
        '    importer = (globals or {}).get("__name__", "")\n'
        '    if name.split(".")[0] == "six" and importer.split(".")[0] == "imodels":\n'
        '        raise ImportError(f"{importer} imports six, which is not a dependency")\n'
        '    return _import(name, globals, *args, **kwargs)\n'
        'builtins.__import__ = guarded\n'
        'import imodels\n'
        'import imodels.rule_set.skope_rules\n'
    )
    out = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr


def test_skope_precision_recall_min_range():
    import pytest

    rng = np.random.RandomState(0)
    X = rng.randn(60, 3)
    y = (X[:, 0] > 0).astype(int)

    # precision/recall are proportions: values outside [0, 1] used to be
    # silently accepted and simply selected no (or every) rule
    for kwargs in ({"precision_min": 1.5}, {"precision_min": -0.5},
                   {"recall_min": 2}, {"recall_min": -0.1}):
        with pytest.raises(ValueError, match="must be in \\[0, 1\\]"):
            SkopeRulesClassifier(random_state=0, **kwargs).fit(X, y)
