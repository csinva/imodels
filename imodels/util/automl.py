from sklearn.base import BaseEstimator
from sklearn.base import RegressorMixin, ClassifierMixin
from imodels import (
    RuleFitClassifier,
    TreeGAMClassifier,
    FIGSClassifier,
    HSTreeClassifier,
    RuleFitRegressor,
    TreeGAMRegressor,
    FIGSRegressor,
    HSTreeRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV, check_cv
import numpy as np
from sklearn.pipeline import Pipeline
from imodels.util.arguments import set_feature_names_in
from sklearn.utils.validation import check_is_fitted
from imodels.util.introspection import RuleInspectionMixin
from imodels.util.sklearn_compat import _logistic_regression, _logistic_strength_grid

_LOGISTIC_STRENGTH_KEY, _LOGISTIC_STRENGTHS = _logistic_strength_grid([0.1, 1, 10])


class AutoInterpretableModel(RuleInspectionMixin, BaseEstimator):
    """Automatically fit and select a classifier that is interpretable.
    Note that all preprocessing should be done beforehand.
    This is basically a wrapper around GridSearchCV, with some preselected models.
    """

    def __init__(self, param_grid=None, refit=True, verbose=0):
        if param_grid is None:
            if isinstance(self, ClassifierMixin):
                self.param_grid = self.PARAM_GRID_DEFAULT_CLASSIFICATION
            elif isinstance(self, RegressorMixin):
                self.param_grid = self.PARAM_GRID_DEFAULT_REGRESSION
        else:
            self.param_grid = param_grid
        self.refit = refit
        self.verbose = verbose

    def fit(self, X, y, cv=5):
        self.pipe_ = Pipeline([("est", BaseEstimator())]
                              )  # Placeholder Estimator
        set_feature_names_in(self, X)
        self.n_features_in_ = np.asarray(X).shape[1]
        if isinstance(self, ClassifierMixin):
            self.classes_ = np.unique(y)
            scoring = "roc_auc" if len(self.classes_) <= 2 else "roc_auc_ovr"
        elif isinstance(self, RegressorMixin):
            scoring = "r2"
        # GridSearchCV cannot tell from the placeholder that the folds need stratifying
        cv = check_cv(cv, y, classifier=isinstance(self, ClassifierMixin))
        self.est_ = GridSearchCV(
            self.pipe_, self.param_grid, scoring=scoring, cv=cv, refit=self.refit,
            verbose=self.verbose)
        self.est_.fit(X, y)
        return self

    def predict(self, X):
        check_is_fitted(self, 'est_')
        return self.est_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self, 'est_')
        return self.est_.predict_proba(X)

    def score(self, X, y):
        check_is_fitted(self, 'est_')
        return self.est_.score(X, y)

    PARAM_GRID_LINEAR_CLASSIFICATION = [
        {
            "est": [
                _logistic_regression(
                    penalty="elasticnet", l1_ratio=0.5, solver="saga",
                    max_iter=100, random_state=42)
            ],
            "est__" + _LOGISTIC_STRENGTH_KEY: _LOGISTIC_STRENGTHS,
            "est__l1_ratio": [0, 0.5, 1],
        },
    ]

    PARAM_GRID_DEFAULT_CLASSIFICATION = [
        {
            "est": [DecisionTreeClassifier(random_state=42)],
            "est__max_leaf_nodes": [2, 5, 10],
        },
        {
            "est": [RuleFitClassifier(random_state=42)],
            "est__max_rules": [10, 100],
            "est__n_estimators": [20],
        },
        {
            "est": [TreeGAMClassifier(random_state=42)],
            "est__n_boosting_rounds": [10, 100],
        },
        {
            "est": [HSTreeClassifier(random_state=42)],
            "est__max_leaf_nodes": [5, 10],
        },
        {
            "est": [FIGSClassifier(random_state=42)],
            "est__max_rules": [5, 10],
        },
    ] + PARAM_GRID_LINEAR_CLASSIFICATION

    PARAM_GRID_LINEAR_REGRESSION = [
        {
            "est": [
                ElasticNet(max_iter=100, random_state=42)
            ],
            "est__alpha": [0.1, 1, 10],
            "est__l1_ratio": [0.5, 1],
        },
        {
            "est": [
                Ridge(max_iter=100, random_state=42)
            ],
            "est__alpha": [0, 0.1, 1, 10],
        },
    ]

    PARAM_GRID_DEFAULT_REGRESSION = [
        {
            "est": [DecisionTreeRegressor(random_state=42)],
            "est__max_leaf_nodes": [2, 5, 10],
        },
        {
            "est": [HSTreeRegressor(random_state=42)],
            "est__max_leaf_nodes": [5, 10],
        },

        {
            "est": [RuleFitRegressor(random_state=42)],
            "est__max_rules": [10, 100],
            "est__n_estimators": [20],
        },
        {
            "est": [TreeGAMRegressor(random_state=42)],
            "est__n_boosting_rounds": [10, 100],
        },
        {
            "est": [FIGSRegressor(random_state=42)],
            "est__max_rules": [5, 10],
        },
    ] + PARAM_GRID_LINEAR_REGRESSION


class AutoInterpretableClassifier(ClassifierMixin, AutoInterpretableModel):
    # Keep the search scorer (ROC AUC), rather than ClassifierMixin accuracy.
    score = AutoInterpretableModel.score


class AutoInterpretableRegressor(RegressorMixin, AutoInterpretableModel):
    score = AutoInterpretableModel.score
