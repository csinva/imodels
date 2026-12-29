from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import multivariate_normal, truncnorm

from imodels import BART
from imodels.experimental.bartpy.data import Data
from imodels.experimental.bartpy.model import Model
from imodels.experimental.bartpy.node import LeafNode
from imodels.experimental.bartpy.samplers.leafnode import LeafNodeSampler
from imodels.experimental.bartpy.samplers.unconstrainedtree.likelihoodratio import log_grow_ratio
from imodels.experimental.bartpy.sigma import Sigma
from imodels.experimental.bartpy.split import Split


def _leaf(y):
    return LeafNode(Split(Data(np.arange(len(y), dtype=float).reshape(-1, 1), y)))


def _sigma(value):
    sigma = Sigma(1, 1, 1)
    sigma.set_value(value)
    return sigma


def _log_marginal_likelihood(y, sigma, sigma_mu):
    """y = mu + noise, with mu ~ N(0, sigma_mu^2) shared by the leaf"""
    cov = sigma ** 2 * np.eye(len(y)) + sigma_mu ** 2
    return multivariate_normal.logpdf(y, np.zeros(len(y)), cov)


@pytest.mark.parametrize("sigma, sigma_mu, gap", [(0.3, 0.05, 0), (0.3, 0.05, 0.2), (1, 0.5, 0), (1, 0.5, 1)])
def test_grow_ratio_is_the_ratio_of_marginal_likelihoods(sigma, sigma_mu, gap):
    rng = np.random.RandomState(0)
    left, right = rng.normal(0, sigma, 30), rng.normal(gap, sigma, 20)
    both = np.concatenate([left, right])

    split, joined = log_grow_ratio(_leaf(both), _leaf(left), _leaf(right), _sigma(sigma), sigma_mu)

    expected = (_log_marginal_likelihood(left, sigma, sigma_mu) + _log_marginal_likelihood(right, sigma, sigma_mu)
                - _log_marginal_likelihood(both, sigma, sigma_mu))
    assert split - joined == pytest.approx(expected)


def test_leaf_values_are_drawn_from_the_posterior():
    y = np.random.RandomState(0).normal(1, 0.5, 8)
    model = SimpleNamespace(sigma=_sigma(0.5), sigma_m=0.2)
    leaf, sampler = _leaf(y), LeafNodeSampler()

    draws = np.array([sampler.sample(model, leaf) for _ in range(20000)])

    precision = 1 / 0.2 ** 2 + len(y) / 0.5 ** 2
    assert draws.mean() == pytest.approx(y.sum() / 0.5 ** 2 / precision, abs=0.01)
    assert draws.std() == pytest.approx(precision ** -0.5, rel=0.05)


@pytest.mark.parametrize("prediction", [-1.5, 0, 1.5])
def test_hidden_scores_are_drawn_from_a_truncated_normal(prediction):
    y = np.repeat([0., 1.], 20000)
    data = Data(np.zeros((len(y), 1)), y)
    model = SimpleNamespace(classification=True, data=data, predict=lambda X: np.full(len(X), float(prediction)))

    Model.update_z_values(model, y)

    for label, bounds in [(0, (-np.inf, -prediction)), (1, (-prediction, np.inf))]:
        z, expected = data.y.values[y == label], truncnorm(*bounds, loc=prediction)
        assert z.mean() == pytest.approx(expected.mean(), abs=0.03)
        assert z.std() == pytest.approx(expected.std(), abs=0.03)


@pytest.mark.parametrize("share", [0.2, 0.5, 0.8])
def test_mean_probability_matches_the_share_of_the_class(share):
    X = np.random.RandomState(0).randn(400, 2)
    y = (np.arange(400) < share * 400).astype(int)  # unrelated to X
    model = BART(classification=True, n_trees=5, n_chains=1, n_samples=50, n_burn=50, n_jobs=1).fit(X, y)

    # the probability of class 1, from the only chain
    assert model.predict_chain(X, 0).mean() == pytest.approx(share, abs=0.08)


def test_in_sample_predictions_are_classes():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 2)
    y = (X[:, 0] + rng.randn(200) > 0).astype(int)
    model = BART(classification=True, n_trees=5, n_chains=1, n_samples=20, n_burn=20, thin=1, n_jobs=1,
                 store_in_sample_predictions=True)

    in_sample = model.fit_predict(X, y)

    np.testing.assert_array_equal(in_sample, model.predict(X))
