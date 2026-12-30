from copy import deepcopy
from typing import List

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone, is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import check_cv, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imodels.tree.hierarchical_shrinkage import (HSTreeRegressor, HSTreeClassifier, _as_arrays,
                                                 _weighted_rows, _weighted_score)
from imodels.util.tree import compute_tree_complexity
from imodels.util.introspection import RuleInspectionMixin
from imodels.util.arguments import explicit_get_params, explicit_set_params
from imodels.util.progress import progress_iter


def _cross_val_score(est, X, y, sample_weight=None, cv=None, scoring=None):
    """cross_val_score, with the folds fitted and scored using sample_weight."""
    if sample_weight is None:
        return cross_val_score(est, X, y, cv=cv, scoring=scoring)
    X, y, sample_weight = _weighted_rows(*_as_arrays(X, y), sample_weight)
    scorer = check_scoring(est, scoring)
    return [
        _weighted_score(scorer, clone(est).fit(X[train], y[train], sample_weight=sample_weight[train]),
                        X[test], y[test], sample_weight=sample_weight[test])
        for train, test in check_cv(cv, y, classifier=is_classifier(est)).split(X, y)
    ]


class DecisionTreeCCPClassifier(RuleInspectionMixin, ClassifierMixin, BaseEstimator):
    def __init__(self, estimator_: BaseEstimator = None, desired_complexity: int = 1, complexity_measure='max_rules',
                 *args, **kwargs):
        self.desired_complexity = desired_complexity
        self.estimator_ = estimator_
        self.complexity_measure = complexity_measure

    #: __init__ takes *args/**kwargs, which sklearn's introspection rejects,
    #: so the parameters are spelled out here instead
    _PARAM_NAMES = ("estimator_", "desired_complexity", "complexity_measure")

    def get_params(self, deep=True):
        return explicit_get_params(self, self._PARAM_NAMES, deep=deep)

    def set_params(self, **params):
        return explicit_set_params(self, self._PARAM_NAMES, **params)

    def _copy_fitted_attributes(self):
        """Mirror the wrapped estimator's fitted sklearn attributes onto self."""
        for attr in ("classes_", "n_features_in_", "feature_names_in_"):
            if hasattr(self.estimator_, attr):
                setattr(self, attr, getattr(self.estimator_, attr))
            elif hasattr(self, attr):  # left over from an earlier fit, e.g. on a DataFrame
                delattr(self, attr)

    def _get_alpha(self, X, y, sample_weight=None, *args, **kwargs):
        path = self.estimator_.cost_complexity_pruning_path(
            X, y, sample_weight=sample_weight)
        ccp_alphas = path.ccp_alphas
        low = 0
        high = len(ccp_alphas) - 1
        cur = 0
        while low <= high:
            cur = (high + low) // 2
            est_params = self.estimator_.get_params()
            est_params['ccp_alpha'] = ccp_alphas[cur]
            copied_estimator = deepcopy(self.estimator_).set_params(**est_params)
            copied_estimator.fit(X, y, sample_weight=sample_weight)
            if self._get_complexity(copied_estimator, self.complexity_measure) < self.desired_complexity:
                high = cur - 1
            elif self._get_complexity(copied_estimator, self.complexity_measure) > self.desired_complexity:
                low = cur + 1
            else:
                break
        self.alpha = ccp_alphas[cur]

        # for alpha in ccp_alphas:
        #    est_params = self.estimator_.get_params()
        #    est_params['ccp_alpha'] = alpha
        #    copied_estimator =  deepcopy(self.estimator_).set_params(**est_params)
        #    copied_estimator.fit(X, y)
        #    complexities[alpha] = self._get_complexity(copied_estimator,self.complexity_measure)
        # closest_alpha, closest_leaves = min(complexities.items(), key=lambda x: abs(self.desired_complexity - x[1]))
        # self.alpha = closest_alpha

    def fit(self, X, y, sample_weight=None, *args, **kwargs):
        # fit a copy, so the estimator passed to __init__ is left untouched and
        # two models sharing one estimator cannot interfere with each other
        self.estimator_ = (DecisionTreeClassifier() if self.estimator_ is None
                           else deepcopy(self.estimator_))
        params_for_fitting = self.estimator_.get_params()
        self._get_alpha(X, y, sample_weight, *args, **kwargs)
        params_for_fitting['ccp_alpha'] = self.alpha
        self.estimator_.set_params(**params_for_fitting)
        self.estimator_.fit(X, y, *args, sample_weight=sample_weight, **kwargs)
        self._copy_fitted_attributes()
        return self

    @property
    def feature_importances_(self):
        """Mean decrease in impurity of the pruned tree, as in sklearn."""
        return self.estimator_.feature_importances_
    def _get_complexity(self, BaseEstimator, complexity_measure):
        return compute_tree_complexity(BaseEstimator.tree_, complexity_measure)

    def predict_proba(self, X, *args, **kwargs):
        if hasattr(self.estimator_, 'predict_proba'):
            return self.estimator_.predict_proba(X, *args, **kwargs)
        else:
            return NotImplemented

    def predict(self, X, *args, **kwargs):
        return self.estimator_.predict(X, *args, **kwargs)

    def score(self, X, y, *args, **kwargs):
        if hasattr(self.estimator_, 'score'):
            return self.estimator_.score(X, y, *args, **kwargs)
        else:
            return NotImplemented


class DecisionTreeCCPRegressor(RuleInspectionMixin, RegressorMixin, BaseEstimator):

    def __init__(self, estimator_: BaseEstimator = None, desired_complexity: int = 1, complexity_measure='max_rules',
                 *args, **kwargs):
        self.desired_complexity = desired_complexity
        self.estimator_ = estimator_
        self.alpha = 0.0
        self.complexity_measure = complexity_measure

    #: __init__ takes *args/**kwargs, which sklearn's introspection rejects,
    #: so the parameters are spelled out here instead
    _PARAM_NAMES = ("estimator_", "desired_complexity", "complexity_measure")

    def get_params(self, deep=True):
        return explicit_get_params(self, self._PARAM_NAMES, deep=deep)

    def set_params(self, **params):
        return explicit_set_params(self, self._PARAM_NAMES, **params)

    def _copy_fitted_attributes(self):
        """Mirror the wrapped estimator's fitted sklearn attributes onto self."""
        for attr in ("n_features_in_", "feature_names_in_"):
            if hasattr(self.estimator_, attr):
                setattr(self, attr, getattr(self.estimator_, attr))
            elif hasattr(self, attr):  # left over from an earlier fit, e.g. on a DataFrame
                delattr(self, attr)

    def _get_alpha(self, X, y, sample_weight=None):
        path = self.estimator_.cost_complexity_pruning_path(
            X, y, sample_weight=sample_weight)
        ccp_alphas = path.ccp_alphas
        low = 0
        high = len(ccp_alphas) - 1
        cur = 0
        while low <= high:
            cur = (high + low) // 2
            est_params = self.estimator_.get_params()
            est_params['ccp_alpha'] = ccp_alphas[cur]
            copied_estimator = deepcopy(self.estimator_).set_params(**est_params)
            copied_estimator.fit(X, y, sample_weight=sample_weight)
            if self._get_complexity(copied_estimator, self.complexity_measure) < self.desired_complexity:
                high = cur - 1
            elif self._get_complexity(copied_estimator, self.complexity_measure) > self.desired_complexity:
                low = cur + 1
            else:
                break
        self.alpha = ccp_alphas[cur]

    #  path = self.estimator_.cost_complexity_pruning_path(X,y)
    #  ccp_alphas, impurities = path.ccp_alphas, path.impurities
    #  complexities = {}
    #  for alpha in ccp_alphas:
    #      est_params = self.estimator_.get_params()
    #      est_params['ccp_alpha'] = alpha
    #      copied_estimator =  deepcopy(self.estimator_).set_params(**est_params)
    #      copied_estimator.fit(X, y)
    #      complexities[alpha] = self._get_complexity(copied_estimator,self.complexity_measure)
    #  closest_alpha, closest_leaves = min(complexities.items(), key=lambda x: abs(self.desired_complexity - x[1]))
    #  self.alpha = closest_alpha

    def fit(self, X, y, sample_weight=None):
        # fit a copy (see DecisionTreeCCPClassifier.fit)
        self.estimator_ = (DecisionTreeRegressor() if self.estimator_ is None
                           else deepcopy(self.estimator_))
        params_for_fitting = self.estimator_.get_params()
        self._get_alpha(X, y, sample_weight)
        params_for_fitting['ccp_alpha'] = self.alpha
        self.estimator_.set_params(**params_for_fitting)
        self.estimator_.fit(X, y, sample_weight=sample_weight)
        self._copy_fitted_attributes()
        return self

    @property
    def feature_importances_(self):
        """Mean decrease in impurity of the pruned tree, as in sklearn."""
        return self.estimator_.feature_importances_
    def _get_complexity(self, BaseEstimator, complexity_measure):
        return compute_tree_complexity(BaseEstimator.tree_, self.complexity_measure)

    def predict(self, X, *args, **kwargs):
        return self.estimator_.predict(X, *args, **kwargs)

    def score(self, X, y, *args, **kwargs):
        if hasattr(self.estimator_, 'score'):
            return self.estimator_.score(X, y, *args, **kwargs)
        else:
            return NotImplemented


class HSDecisionTreeCCPRegressorCV(HSTreeRegressor):
    def __init__(self, estimator_: BaseEstimator = None, reg_param_list: List[float] = [0.1, 1, 10, 50, 100, 500],
                 desired_complexity: int = 1, cv: int = 3, scoring=None, verbose: int = 0,
                 *args, **kwargs):
        super().__init__(estimator_=estimator_, reg_param=None)
        self.reg_param_list = np.array(reg_param_list)
        self.cv = cv
        self.scoring = scoring
        self.verbose = verbose
        self.desired_complexity = desired_complexity

    def fit(self, X, y, sample_weight=None, *args, **kwargs):
        m = DecisionTreeCCPRegressor(self.estimator_, desired_complexity=self.desired_complexity)
        m.fit(X, y, sample_weight, *args, **kwargs)
        # m prunes a copy of the estimator, so hand the alpha it found to the
        # estimator that is shrunk below (HSTree.fit copies it before fitting)
        self.estimator_ = deepcopy(self.estimator_).set_params(ccp_alpha=m.alpha)
        self.scores_ = []
        for reg_param in progress_iter(self.reg_param_list, verbose=self.verbose,
                                       desc='cross-validating'):
            est = HSTreeRegressor(deepcopy(m.estimator_), reg_param)
            cv_scores = _cross_val_score(est, X, y, sample_weight, cv=self.cv, scoring=self.scoring)
            self.scores_.append(np.mean(cv_scores))
        self.reg_param = self.reg_param_list[np.argmax(self.scores_)]
        return super().fit(X, y, sample_weight)


class HSDecisionTreeCCPClassifierCV(HSTreeClassifier):
    def __init__(self, estimator_: BaseEstimator = None, reg_param_list: List[float] = [0.1, 1, 10, 50, 100, 500],
                 desired_complexity: int = 1, cv: int = 3, scoring=None, verbose: int = 0,
                 *args, **kwargs):
        super().__init__(estimator_=estimator_, reg_param=None)
        self.reg_param_list = np.array(reg_param_list)
        self.cv = cv
        self.scoring = scoring
        self.verbose = verbose
        self.desired_complexity = desired_complexity

    def fit(self, X, y, sample_weight=None, *args, **kwargs):
        m = DecisionTreeCCPClassifier(self.estimator_, desired_complexity=self.desired_complexity)
        m.fit(X, y, sample_weight, *args, **kwargs)
        # m prunes a copy of the estimator, so hand the alpha it found to the
        # estimator that is shrunk below (HSTree.fit copies it before fitting)
        self.estimator_ = deepcopy(self.estimator_).set_params(ccp_alpha=m.alpha)
        self.scores_ = []
        for reg_param in progress_iter(self.reg_param_list, verbose=self.verbose,
                                       desc='cross-validating'):
            est = HSTreeClassifier(deepcopy(m.estimator_), reg_param)
            cv_scores = _cross_val_score(est, X, y, sample_weight, cv=self.cv, scoring=self.scoring)
            self.scores_.append(np.mean(cv_scores))
        self.reg_param = self.reg_param_list[np.argmax(self.scores_)]
        return super().fit(X, y, sample_weight)
