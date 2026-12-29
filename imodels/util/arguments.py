from inspect import signature

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.utils.validation import check_X_y, check_is_fitted
from sklearn.utils.multiclass import check_classification_targets
import scipy.sparse


def check_fit_arguments(model, X, y, feature_names, multi_output=False, is_classmixin=True,
                        allow_nan=False):
    """Process arguments for fit and predict methods.

    For classifiers, sets ``model.classes_`` and encodes y as integers 0..n_classes-1
    (use `decode_labels` to map predictions back onto the original labels).
    Always sets ``model.feature_names_`` and ``model.n_features_in_``, and sets the
    sklearn-standard ``model.feature_names_in_`` when X carries column names.

    allow_nan: pass missing values in X through instead of rejecting them, for models
        that delegate to an estimator able to handle them (e.g. an sklearn decision
        tree). That estimator still raises if it cannot.
    """
    if isinstance(model, ClassifierMixin) and is_classmixin:
        # check the raw labels: the integer codes made below always look like classes,
        # so checking them would accept a continuous target as an n-class problem
        check_classification_targets(y)
        # np.asarray first: np.unique on an array-like that is not an ndarray goes
        # through __array_function__, which sklearn's estimator checks forbid
        model.classes_, y = np.unique(np.asarray(y), return_inverse=True)  # deals with str inputs

    if feature_names is None:
        if isinstance(X, pd.DataFrame):
            model.feature_names_ = X.columns
        elif isinstance(X, list):
            model.feature_names_ = ['X' + str(i) for i in range(len(X[0]))]
        else:
            n_cols = X.shape[1] if hasattr(X, 'shape') else np.asarray(X).shape[1]
            model.feature_names_ = ['X' + str(i) for i in range(n_cols)]
    else:
        model.feature_names_ = feature_names

    set_feature_names_in(model, X)

    if scipy.sparse.issparse(X):
        X = X.toarray()
    X, y = check_X_y(X=X, y=y, multi_output=multi_output,
                     **_finite_check_kwarg(allow_nan))
    if X.dtype == bool:
        # e.g. from pd.get_dummies; the models subtract features and take percentiles
        X = X.astype(float)
    _, model.n_features_in_ = X.shape
    assert len(model.feature_names_) == model.n_features_in_, 'feature_names should be same size as X.shape[1]'
    y = y.astype(float)
    return X, y, model.feature_names_


def check_max_depth(max_depth, allow_none=False):
    """max_depth must be a positive integer (or None, meaning unlimited, if allow_none).

    A negative or fractional depth never equals the recursion depth in
    the rule-list learners, so it silently meant "unlimited" instead of
    raising; zero silently fit a majority-class stump.
    """
    if max_depth is None and allow_none:
        return
    if isinstance(max_depth, bool) or not isinstance(
            max_depth, (int, np.integer)) or max_depth < 1:
        raise ValueError(
            f"max_depth must be a positive integer, got {max_depth!r}")


def check_binary_target(model, y):
    """Raise if y has more than two classes, for models that only handle binary.

    Without this a multiclass target is silently collapsed: the model fits, and
    predict_proba returns two columns rather than one per class
    (see https://github.com/csinva/imodels/issues/93).
    """
    check_classification_targets(y)  # a continuous y is not "many classes"
    n_classes = len(np.unique(np.asarray(y)))
    if n_classes > 2:
        raise ValueError(
            f"{type(model).__name__} only supports binary classification, but y "
            f"has {n_classes} classes. Models in imodels that do support "
            "multiclass include FIGSClassifier, GreedyTreeClassifier, "
            "HSTreeClassifier, TaoTreeClassifier and BoostedRulesClassifier."
        )


def check_two_classes(model, y):
    """Raise if y has fewer than two classes, for models that only handle binary.

    Such models are built around a probability of the second class, so a single-class
    y otherwise gives a predict_proba with two columns while ``classes_`` has one,
    or crashes later with an unrelated error. The message follows sklearn's.
    """
    classes = np.unique(np.asarray(y))
    if len(classes) < 2:
        raise ValueError(
            f"{type(model).__name__} needs samples of at least 2 classes in the data, "
            f"but the data contains only one class: {classes[0]!r}"
            if len(classes) else
            f"{type(model).__name__} needs samples of at least 2 classes in the data, "
            "but y is empty"
        )


def _finite_check_kwarg(allow_nan):
    """Spell the "allow NaN" option the way the installed sklearn expects.

    force_all_finite was renamed to ensure_all_finite in sklearn 1.6.
    """
    if not allow_nan:
        return {}
    name = ("ensure_all_finite"
            if "ensure_all_finite" in signature(check_X_y).parameters
            else "force_all_finite")
    return {name: "allow-nan"}


def check_predict_X(model, X):
    """Check X at predict time against the data the model was fitted on.

    Models that index X by a stored feature number silently accept extra
    columns, returning predictions that look reasonable but ignore part of the
    input. They equally silently accept the right columns in the wrong order,
    which quietly returns predictions for the wrong features. sklearn raises in
    both cases, and so should we.

    Also raises NotFittedError when called before fit. Otherwise predicting on
    an unfitted model fails later with whatever AttributeError the model
    happens to hit first, which callers cannot catch as NotFittedError.

    Pass X before converting it to an array, or the column names are gone by the
    time this sees them.
    """
    check_is_fitted(model)

    # read the shape off X directly: np.shape() would coerce X, and sklearn's
    # estimator checks pass array-likes that must reach check_array untouched
    shape = getattr(X, 'shape', None)
    n_given = shape[1] if shape is not None and len(shape) == 2 else None

    n_features = getattr(model, 'n_features_in_', None)
    if n_features is not None and n_given is not None and n_given != n_features:
        raise ValueError(
            f"X has {n_given} features, but "
            f"{type(model).__name__} is expecting {n_features} features as input."
        )

    fitted_names = getattr(model, 'feature_names_in_', None)
    if fitted_names is not None and hasattr(X, 'columns'):
        given = np.asarray(X.columns, dtype=object)
        if not np.array_equal(given, np.asarray(fitted_names, dtype=object)):
            raise ValueError(
                "The feature names should match those that were passed during "
                f"fit.\nFeature names seen at fit time, in order:\n"
                f"{list(fitted_names)}\nFeature names given, in order:\n"
                f"{list(given)}"
            )
    return X


def explicit_get_params(model, names, deep=True):
    """get_params for a model whose __init__ takes *args/**kwargs.

    sklearn builds get_params by introspecting __init__, and refuses to do so
    when the signature has varargs; such models have to spell their parameters
    out. This keeps them honoring ``deep``, which is what lets a search tune a
    nested estimator via ``<param>__<subparam>``.
    """
    params = {name: getattr(model, name) for name in names}
    if deep:
        for name, value in list(params.items()):
            if hasattr(value, 'get_params'):
                params.update({f'{name}__{k}': v
                               for k, v in value.get_params().items()})
    return params


def explicit_set_params(model, names, **params):
    """The counterpart to `explicit_get_params`, handling nested parameters.

    Split on the known parameter names rather than on the first ``__``: several
    of these parameters are themselves named with a trailing underscore (e.g.
    ``estimator_``), so ``estimator___max_depth`` would otherwise be read as
    ``estimator`` plus ``_max_depth``.
    """
    nested = {}
    for key, value in params.items():
        for name in sorted(names, key=len, reverse=True):
            if key.startswith(name + '__'):
                nested.setdefault(name, {})[key[len(name) + 2:]] = value
                break
        else:
            setattr(model, key, value)
    for name, subparams in nested.items():
        getattr(model, name).set_params(**subparams)
    return model


def set_feature_names_in(model, X):
    """Set the sklearn-standard ``feature_names_in_`` if X carries string column names.

    Deletes a ``feature_names_in_`` left over from an earlier fit when X carries no
    string column names, as sklearn does. sklearn deletes this attribute when a model
    is subsequently fit on a plain array, so wrappers that forward a numpy array to a parent estimator should call this
    again afterwards.
    """
    if hasattr(X, 'columns') and all(isinstance(c, str) for c in X.columns):
        model.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return True
    # as in sklearn, a refit on data without column names forgets the old ones
    if hasattr(model, 'feature_names_in_'):
        del model.feature_names_in_
    return False


def decode_labels(model, preds):
    """Map integer-encoded predictions back onto the original labels seen during fit.

    `check_fit_arguments` encodes y as 0..n_classes-1, so classifiers must decode
    their predictions to honor the sklearn contract that predict returns labels
    drawn from ``classes_`` (which may be strings, or ints that aren't 0/1).
    """
    preds = np.asarray(preds)
    if not hasattr(model, 'classes_'):
        return preds
    classes = np.asarray(model.classes_)
    return classes[preds.astype(int)]
