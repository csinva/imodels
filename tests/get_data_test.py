from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import sklearn.datasets

import imodels


def test_get_data():
    X, y, feature_names = imodels.get_clean_dataset('friedman1', data_source='synthetic')
    assert X.shape[0] == 200
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert isinstance(feature_names, list)


def test_shorthand_names_resolve_regardless_of_verbose():
    """verbose controls logging only, never which dataset is fetched

    The lookup that turns a shorthand name like 'compas' into its real dataset
    name and source sat inside `if verbose:`, so verbose=False looked the
    dataset up under the shorthand and failed with a 404.
    """
    from imodels.util.data_util import DSET_KWARGS, get_clean_dataset

    # 'friedman1' is generated, so only its shape and names are comparable
    loud = get_clean_dataset('friedman1', verbose=True)
    quiet = get_clean_dataset('friedman1', verbose=False)

    assert loud[0].shape == quiet[0].shape
    assert list(loud[2]) == list(quiet[2])
    assert DSET_KWARGS['friedman1']['dataset_name'] == 'friedman1'

    # an alias whose real name differs from the shorthand: resolving it must not
    # depend on verbose, which previously decided whether the lookup ran at all
    assert DSET_KWARGS['compas']['dataset_name'] == 'compas_two_year_clean'
    for verbose in (True, False):
        with pytest.raises(Exception, match='404'):
            # a name that is not an alias and does not exist reaches the fetch
            # either way, rather than being silently resolved differently
            get_clean_dataset('definitely_not_a_dataset', verbose=verbose)


@pytest.mark.parametrize('name,data_id,labels,expected', [
    ('adult', 1182, ['>50K', '<=50K', '>50K', '<=50K'], [1, 0, 1, 0]),
    ('abalone', 183, ['15', '7', '9', '10'], [15., 7., 9., 10.]),
    ('59', 59, ['g', 'b', 'b', 'g'], [1, 0, 0, 1]),
])
def test_openml_outcomes_are_numeric(monkeypatch, name, data_id, labels, expected):
    """openml ids are ints, so comparing them with '1182' left the text labels in y"""
    requested = []

    def fetch_openml(data_id, **kwargs):
        requested.append(data_id)
        return {'data': pd.DataFrame({'a': [1., 2., 3., 4.]}),
                'target': pd.Series(labels, dtype='category'),
                'feature_names': ['a']}

    monkeypatch.setattr(sklearn.datasets, 'fetch_openml', fetch_openml)
    _, y, _ = imodels.get_clean_dataset(name, data_source='openml')
    assert requested == [data_id]
    assert isinstance(requested[0], int)
    assert y.tolist() == expected


@pytest.mark.parametrize('data_source', ['imodels', 'imodels-multitask'])
def test_downloaded_dataset_is_reused(monkeypatch, tmp_path, data_source):
    from imodels.util import data_util

    requested = []

    def get(url):
        requested.append(url)
        return SimpleNamespace(status_code=200, text='a,b,y__target\n1,2,0\n3,4,1\n')

    monkeypatch.setattr(data_util.requests, 'get', get)

    def load(**kwargs):
        X, _, _ = imodels.get_clean_dataset(
            'some_dataset', data_source=data_source, data_path=str(tmp_path), **kwargs)
        assert X.shape == (2, 2)

    load()
    load()
    assert len(requested) == 1
    load(override_cache=True)
    assert len(requested) == 2


def test_test_size_with_sklearn_dataset():
    X_train, X_test, y_train, y_test, feature_names = imodels.get_clean_dataset(
        'diabetes_regr', test_size=0.25)
    assert X_train.shape[0] + X_test.shape[0] == 442
    assert X_test.shape == (111, len(feature_names))
    assert y_test.shape == (111,)
