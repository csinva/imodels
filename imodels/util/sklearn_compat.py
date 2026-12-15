"""Compatibility helpers for sklearn APIs that change between versions."""

from inspect import signature

import numpy as np
from sklearn.ensemble._forest import (
    _generate_sample_indices,
    _generate_unsampled_indices,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree._tree import Tree


_LOGISTIC_PARAMS = signature(LogisticRegression).parameters


def _logistic_regression(penalty, **kwargs):
    """Express the penalty and its strength in the installed sklearn API."""
    if "alpha" in kwargs and "alpha" not in _LOGISTIC_PARAMS:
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
