"""Compatibility helpers for sklearn APIs that change between versions."""

from inspect import signature

import numpy as np
from sklearn.ensemble._forest import (
    _generate_sample_indices,
    _generate_unsampled_indices,
)
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.tree._tree import Tree


_LOGISTIC_PARAMS = signature(LogisticRegression).parameters
_LOGISTIC_CV_PARAMS = signature(LogisticRegressionCV).parameters

# sklearn 1.10 replaced the inverse strength C by alpha = 1 / C (same fit) and
# deprecated the liblinear solver; newton-cd is its recommended replacement.
LOGISTIC_USES_ALPHA = _LOGISTIC_PARAMS["C"].default == "deprecated"
_LIBLINEAR_REPLACEMENT = "newton-cd"


def _logistic_regression(penalty, **kwargs):
    """Express the penalty and its strength in the installed sklearn API.

    The strength may be given either as alpha or as C (= 1 / alpha); it is
    passed on in whichever form the installed sklearn accepts.
    """
    if LOGISTIC_USES_ALPHA:
        if "C" in kwargs:
            kwargs["alpha"] = 1 / kwargs.pop("C")
        if kwargs.get("solver") == "liblinear":
            kwargs["solver"] = _LIBLINEAR_REPLACEMENT
    elif "alpha" in kwargs:
        kwargs["C"] = 1 / kwargs.pop("alpha")

    # Before 1.8, l1_ratio defaulted to None and only applied to elastic net.
    # From 1.8 it selects the penalty directly; 1.10 removed penalty entirely.
    if _LOGISTIC_PARAMS["l1_ratio"].default is None:
        kwargs["penalty"] = penalty
    elif penalty in ("l1", "l2"):
        kwargs["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
    elif penalty != "elasticnet" or "l1_ratio" not in kwargs:
        raise ValueError("Expected l1, l2 or elasticnet with an l1_ratio")
    return LogisticRegression(**kwargs)


def _logistic_regression_cv(penalty, l1_ratio=0.5, **kwargs):
    """LogisticRegressionCV with an l1, l2 or elasticnet penalty on any sklearn.

    Scores folds by accuracy, the historical default (sklearn 1.11 changes it).
    """
    kwargs.setdefault("scoring", "accuracy")
    if _LOGISTIC_CV_PARAMS.get("use_legacy_attributes") is not None and \
            _LOGISTIC_CV_PARAMS["use_legacy_attributes"].default == "warn":
        # sklearn 1.8 and 1.9: opt in to the attribute layout 1.10 made default
        kwargs.setdefault("use_legacy_attributes", False)
    ratio = {"l1": 1.0, "l2": 0.0, "elasticnet": l1_ratio}[penalty]
    if penalty != "l2" and _LOGISTIC_CV_PARAMS["solver"].default != "auto":
        kwargs.setdefault("solver", "saga")  # before 1.10 the default lbfgs is l2 only
    if _LOGISTIC_PARAMS["l1_ratio"].default is None:
        kwargs["penalty"] = penalty
        if penalty == "elasticnet":
            kwargs["l1_ratios"] = [ratio]
    else:
        kwargs["l1_ratios"] = (ratio,)
    return LogisticRegressionCV(**kwargs)


def _logistic_strength_grid(C_values):
    """Grid-search key and values for a LogisticRegression strength given as C."""
    if LOGISTIC_USES_ALPHA:
        return "alpha", [1 / c for c in C_values]
    return "C", list(C_values)


def _set_numeric_tree(estimator, n_classes, nodes, values, max_depth):
    """Attach a tree with numeric splits using the installed sklearn node layout."""
    kwargs = {}
    if "split_kind" in nodes.dtype.names:  # native categorical splits in sklearn 1.10
        from sklearn.tree._utils import SPLIT_LEAF, SPLIT_NUMERIC

        kwargs["n_categories"] = np.full(estimator.n_features_in_, -1, dtype=np.intp)
        nodes["split_kind"] = np.where(nodes["left_child"] == -1, SPLIT_LEAF, SPLIT_NUMERIC)
        estimator.is_categorical_ = None

    tree = Tree(estimator.n_features_in_, n_classes, estimator.n_outputs_, **kwargs)
    tree.__setstate__({"max_depth": max_depth, "node_count": len(nodes),
                       "nodes": nodes, "values": np.ascontiguousarray(values)})
    estimator.tree_ = tree


def _call_with_optional_sample_weight(func, random_state, n_samples, n_samples_bootstrap):
    """Call one of sklearn's bootstrap-index helpers across sklearn versions.

    sklearn 1.9 added a required `sample_weight` argument to these private helpers.
    """
    if "sample_weight" in signature(func).parameters:
        return func(random_state, n_samples, n_samples_bootstrap, None)
    return func(random_state, n_samples, n_samples_bootstrap)


def generate_sample_indices(random_state, n_samples, n_samples_bootstrap):
    """Indices of the bootstrap sample a tree was fit on."""
    return _call_with_optional_sample_weight(
        _generate_sample_indices, random_state, n_samples, n_samples_bootstrap
    )


def generate_unsampled_indices(random_state, n_samples, n_samples_bootstrap):
    """Indices left out of the bootstrap sample a tree was fit on (its OOB set)."""
    return _call_with_optional_sample_weight(
        _generate_unsampled_indices, random_state, n_samples, n_samples_bootstrap
    )


def forest_sample_indices(forest, n_samples):
    """Indices of the rows each tree of a forest was fit on, repeated as often as they were drawn.

    They depend on `bootstrap`, `max_samples` and, from sklearn 1.9, on the sample weights.
    """
    if hasattr(forest, "estimators_samples_") and forest._n_samples == n_samples:  # since sklearn 1.4
        return forest.estimators_samples_
    if not getattr(forest, "bootstrap", False):
        return [np.arange(n_samples)] * len(forest.estimators_)
    return [generate_sample_indices(tree.random_state, n_samples, n_samples) for tree in forest.estimators_]
