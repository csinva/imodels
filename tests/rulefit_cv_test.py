"""RuleFit must use its cross-validation scores"""
import numpy as np
import pytest
from sklearn.linear_model import Lasso
from sklearn.model_selection import cross_val_score

from imodels.util.score import get_best_alpha_under_max_rules, score_linear


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_cv_selects_the_regularization(task):
    """cv=True computed the cross-validation scores and then ignored them"""
    rng = np.random.RandomState(0)
    X = rng.randn(150, 20)
    y = X[:, 0] + 3 * rng.randn(150)
    if task == 'classification':
        y = (y > 0).astype(int)

    # keeps noise features unless cross-validation prevents it
    kwargs = dict(rules=[], prediction_task=task, max_rules=20, random_state=0)
    least = get_best_alpha_under_max_rules(X, y, cv=False, **kwargs)
    best = get_best_alpha_under_max_rules(X, y, cv=True, **kwargs)
    assert best > least

    if task == 'regression':
        def score(alpha):
            return cross_val_score(Lasso(alpha=alpha, max_iter=2000), X, y, cv=5,
                                   scoring='neg_mean_squared_error').mean()
        assert score(best) > score(least)


def test_max_rules_holds_when_every_alpha_keeps_too_many():
    """The least regularization was returned if already the strongest kept too much"""
    rng = np.random.RandomState(0)
    X = rng.randn(60000, 2)
    y = (X.sum(axis=1) > 0).astype(int)
    alpha = get_best_alpha_under_max_rules(
        X, y, rules=[], prediction_task='classification', max_rules=1, cv=False, random_state=0)
    assert alpha == pytest.approx(1e4)


@pytest.mark.parametrize('seed', [1, 3, 4, 5])
def test_cv_keeps_what_predicts_a_rare_class(seed):
    """Always predicting the common class has the best accuracy, but is of no use"""
    rng = np.random.RandomState(seed)
    X = rng.randn(2000, 4)
    y = (rng.rand(2000) < 1 / (1 + np.exp(3 - X[:, 0]))).astype(int)

    _, coefs, _ = score_linear(X, y, rules=[], prediction_task='classification',
                               max_rules=4, cv=True, random_state=0)
    assert coefs[0] > 0
