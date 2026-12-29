from typing import List, Tuple
from warnings import warn

import pandas as pd
import numpy as np
try:
    from sklearn.utils._mask import indices_to_mask
except:
    from sklearn.utils import indices_to_mask
from sklearn.linear_model import Lasso
from sklearn.linear_model._coordinate_descent import _alpha_grid
from sklearn.model_selection import cross_val_score

from imodels.util.rule import Rule
from imodels.util.sklearn_compat import _logistic_regression


def score_precision_recall(X,
                           y,
                           rules: List[List[str]],
                           samples: List[List[int]],
                           features: List[List[int]],
                           feature_names: List[str],
                           oob: bool = True,
                           sample_weight=None) -> List[Rule]:

    scored_rules = []

    for curr_rules, curr_samples, curr_features in zip(rules, samples, features):

        # Create mask for OOB samples
        mask = ~indices_to_mask(curr_samples, X.shape[0])
        if sum(mask) == 0:
            if oob:
                warn(
                    "OOB evaluation not possible: doing it in-bag. Performance evaluation is "
                    "likely to be wrong (overfitting) and selected rules are likely to not "
                    "perform well! Please use max_samples < 1."
                )
            mask = curr_samples

        # XXX todo: idem without dataframe

        curr_features_to_use = np.unique(curr_features)
        X_oob = pd.DataFrame(
            (X[mask, :])[:, curr_features_to_use],
            columns=np.array(feature_names)[curr_features_to_use]
        )

        # a guard for pandas issue #16363 used to skip estimators that use a
        # single feature, and did so with `return []`, discarding every rule
        # scored so far. That pandas bug is long fixed, and on data with few
        # features every estimator uses one feature, so no rules survived.

        y_oob = y[mask]
        y_oob = np.array((y_oob != 0))
        # the weights have to follow the same samples the rules are scored on
        w_oob = None if sample_weight is None else np.asarray(
            sample_weight, dtype=float)[mask]

        # Add OOB performances to rules:
        scored_rules += [
            Rule(r, args=_eval_rule_perf(r, X_oob, y_oob, w_oob))
            for r in set(curr_rules)
        ]

    return scored_rules


def _eval_rule_perf(rule: str, X, y, sample_weight=None) -> Tuple[float, float]:
    detected_index = list(X.query(rule).index)
    if len(detected_index) <= 1:
        return (0, 0)
    y_detected = y[detected_index]
    # with uniform weights these are exactly the unweighted precision and
    # recall, so passing no weights leaves rule selection unchanged
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(
        sample_weight, dtype=float)
    w_detected = weights[detected_index]
    true_pos = float((w_detected * (y_detected > 0)).sum())
    if true_pos == 0:
        return (0, 0)
    pos = float((weights * (y > 0)).sum())
    detected = float(w_detected.sum())
    if detected == 0 or pos == 0:
        return (0, 0)
    return true_pos / detected, true_pos / pos


def score_linear(X, y, rules: List[str],
                 penalty='l1',
                 prediction_task='regression',
                 max_rules=30,
                 alpha=None,
                 cv=True,
                 random_state=None) -> Tuple[List[Rule], List[float], float]:

    if alpha is not None:
        final_alpha = alpha
        if max_rules is not None:
            warn("Ignoring max_rules parameter since alpha passed explicitly")

    elif max_rules is not None:
        final_alpha = get_best_alpha_under_max_rules(X, y, rules,
                                                     penalty=penalty,
                                                     prediction_task=prediction_task,
                                                     max_rules=max_rules,
                                                     cv=cv,
                                                     random_state=random_state)
    else:
        raise ValueError("Invalid alpha and max_rules passed")

    if prediction_task == 'regression':
        lin_model = Lasso(alpha=final_alpha,
                          random_state=random_state, max_iter=2000)
    else:
        lin_model = _logistic_regression(
            penalty=penalty, alpha=final_alpha, solver='liblinear',
            random_state=random_state, max_iter=200)

    lin_model.fit(X, y)

    coef_ = lin_model.coef_.flatten()
    coefs = list(coef_[:coef_.shape[0] - len(rules)])
    support = np.sum(X[:, -len(rules):], axis=0) / X.shape[0]

    nonzero_rules = []
    coef_zero_threshold = 1e-6 / np.mean(np.abs(y))
    for r, w, s in zip(rules, coef_[-len(rules):], support):
        if abs(w) > coef_zero_threshold:
            nonzero_rules.append(Rule(r, args=[w], support=s))
            coefs.append(w)

    return nonzero_rules, coefs, lin_model.intercept_


def get_best_alpha_under_max_rules(X, y, rules: List[str],
                                   penalty='l1',
                                   prediction_task='regression',
                                   max_rules=30,
                                   cv=True,
                                   random_state=None) -> float:
    coef_zero_threshold = 1e-6 / np.mean(np.abs(y))
    alpha_scores = []

    if prediction_task == 'regression':
        alphas = _alpha_grid(X, y)
    elif prediction_task == 'classification':
        alphas = np.flip(np.logspace(-4, 4, num=100, base=10))

    valid_alphas = []  # those that keep at most max_rules terms
    # alphas are sorted from highest to lowest regularization
    for alpha in alphas:

        if prediction_task == 'regression':
            m = Lasso(alpha=alpha, random_state=random_state, max_iter=2000)
            cv_scoring = 'neg_mean_squared_error'
        else:
            m = _logistic_regression(
                penalty=penalty, alpha=alpha, solver='liblinear', random_state=random_state)
            # not accuracy: with a rare class, a model without any rules maximizes it
            cv_scoring = 'roc_auc'

        m.fit(X, y)
        rule_coefs = m.coef_.flatten()
        rule_count = np.sum(np.abs(rule_coefs) > coef_zero_threshold)

        if rule_count > max_rules:
            break

        valid_alphas.append(alpha)
        if cv:
            fold_scores = cross_val_score(m, X, y, cv=5, scoring=cv_scoring)
            alpha_scores.append(np.mean(fold_scores))

    if not valid_alphas:  # even the strongest regularization keeps too many terms
        return alphas[0]
    if cv and max(alpha_scores) > min(alpha_scores):
        return valid_alphas[np.argmax(alpha_scores)]
    # without scores to compare, use the least regularization that is allowed
    return valid_alphas[-1]
