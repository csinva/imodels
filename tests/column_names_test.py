"""Columns may have names that look like the ones imodels makes up itself (X_0, X_1, ...)"""
import numpy as np
import pandas as pd
import pytest

import imodels
from imodels import viz
from imodels.experimental.figs_ensembles import FIGSExtClassifier

MODELS = [
    lambda: imodels.HSTreeClassifier(max_leaf_nodes=4),
    lambda: imodels.GreedyTreeClassifier(max_leaf_nodes=4),
    lambda: imodels.FIGSClassifier(max_rules=3),
    lambda: imodels.C45TreeClassifier(max_rules=3),
    lambda: imodels.GreedyRuleListClassifier(max_depth=3),
    lambda: imodels.BoostedRulesClassifier(n_estimators=5, random_state=0),
    lambda: imodels.SkopeRulesClassifier(random_state=0),
    lambda: imodels.MarginalShrinkageLinearRegressor(),
]


@pytest.fixture(scope='module')
def data():
    X = np.random.RandomState(0).normal(size=(200, 3))
    y = (X[:, 1] + X[:, 2] + 0.5 * X[:, 0] > 0).astype(int)
    return X, y


def rename(text, names):
    return text.replace('colA', names[0]).replace('colB', names[1]).replace('colC', names[2])


@pytest.mark.parametrize('names', [['X_ray', 'age', 'weight'], ['X_7', 'X_3', 'X_12'], ['X_1', 'X_2', 'X_3'],
                                   ['X_2', 'X_0', 'X_1']])
@pytest.mark.parametrize('model', MODELS)
def test_texts_and_figures_use_the_column_names(data, model, names):
    """These names were replaced with x0, x1, ... by position, so X_7 was shown as x0"""
    X, y = data
    plain = model().fit(pd.DataFrame(X, columns=['colA', 'colB', 'colC']), y)
    named = model().fit(pd.DataFrame(X, columns=names), y)

    def words(text):  # the layout depends on the length of the names
        return sorted(text.replace('─', ' ').split())

    assert words(str(named)) == words(rename(str(plain), names))
    svg = viz.draw(named).svg
    assert any(name in svg for name in names)
    assert not any(f'>{placeholder} ' in svg for placeholder in ('x0', 'x1', 'x2'))


@pytest.mark.parametrize('model', MODELS)
def test_unnamed_columns_are_shown_by_position(data, model):
    X, y = data
    text = str(model().fit(X, y))
    assert 'x1' in text or 'X1' in text
    assert 'X_1' not in text


@pytest.mark.parametrize('names', [['X_2', 'X_0', 'X_1'], ['X_0_mm', 'age_X_0', 'X_10']])
def test_figs_ext_text_keeps_the_right_names(data, names):
    """The placeholders were replaced one after another, so a name could be replaced again"""
    X, y = data
    plain = FIGSExtClassifier(max_rules=4).fit(X, y, feature_names=['colA', 'colB', 'colC'])
    named = FIGSExtClassifier(max_rules=4).fit(X, y, feature_names=names)
    assert str(named) == rename(str(plain), names)
