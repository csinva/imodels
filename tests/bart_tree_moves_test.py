"""Checks the moves that change the trees of BART against exact probabilities."""

from collections import Counter

import numpy as np
import pytest

from imodels.experimental.bartpy import BART
from imodels.experimental.bartpy.data import is_not_constant, make_bartpy_data
from imodels.experimental.bartpy.model import Model
from imodels.experimental.bartpy.mutation import PruneMutation
from imodels.experimental.bartpy.node import LeafNode
from imodels.experimental.bartpy.samplers.unconstrainedtree import likelihoodratio
from imodels.experimental.bartpy.samplers.unconstrainedtree.proposer import uniformly_sample_grow_mutation
from imodels.experimental.bartpy.samplers.unconstrainedtree.treemutation import get_tree_sampler
from imodels.experimental.bartpy.sigma import Sigma
from imodels.experimental.bartpy.split import Split
from imodels.experimental.bartpy.tree import Tree, mutate

ALPHA, BETA = 0.95, 1.5


def _model(X):
    data = make_bartpy_data(X, np.arange(len(X)), normalize=False)
    return Model(data, Sigma(1., 1., 1.), trees=[Tree([LeafNode(Split(data))])], alpha=ALPHA, beta=BETA)


def _structure(node):
    if type(node) is LeafNode:
        return '.'
    split = node.left_child.split.most_recent_split_condition()
    return (f'({_structure(node.left_child)} x{split.splitting_variable}<={split.splitting_value:g} '
            f'{_structure(node.right_child)})')


def _prior(X, depth=0):
    """Probability of every possible tree"""
    p_split = ALPHA * (1 + depth) ** -BETA
    trees = {'.': 1 - p_split}
    features = [i for i in range(X.shape[1]) if len(np.unique(X[:, i])) > 1]
    for i in features:
        column = X[:, i]
        for value in np.unique(column)[:-1]:
            # the value of a random row, except for the largest value
            p = p_split / len(features) * np.sum(column == value) / np.sum(column < column.max())
            for left, p_left in _prior(X[column <= value], depth + 1).items():
                for right, p_right in _prior(X[column > value], depth + 1).items():
                    trees[f'({left} x{i}<={value:g} {right})'] = p * p_left * p_right
    return trees


@pytest.mark.parametrize('X', [
    [[0], [0], [1], [1]],
    [[0, 0], [0, 1], [1, 0], [1, 1]],
    [[0], [1], [2], [2]],
], ids=['one binary feature', 'two binary features', 'three values'])
def test_sampler_matches_the_prior(X, monkeypatch):
    """Without data the sampler has to draw every tree as often as the prior says

    Trees whose leaves could not be split any further were never pruned.
    """
    ratio = likelihoodratio.UniformTreeMutationLikelihoodRatio
    monkeypatch.setattr(ratio, 'log_likelihood_ratio', lambda *args: (0., (0., 0.)))
    X = np.array(X, dtype=float)
    model = _model(X)
    tree, sampler = model.trees[0], get_tree_sampler(0.5, 0.5)

    np.random.seed(0)
    counts = Counter()
    for _ in range(12000):
        sampler.step(model, tree)
        root = min(tree.nodes, key=lambda node: node.depth)
        counts[_structure(root)] += 1

    prior = _prior(X)
    assert set(counts) <= set(prior)
    total = sum(prior.values())  # below 1, as leaves that cannot be split have a chance to split too
    distance = sum(abs(counts[tree] / 12000 - p / total) for tree, p in prior.items()) / 2
    assert distance < 0.04


def test_prune_reverses_grow():
    """The ratio of a move and that of its reverse have to be inverse"""
    rng = np.random.RandomState(0)
    np.random.seed(0)
    model = _model(rng.randint(0, 3, (30, 3)))
    tree = model.trees[0]
    ratio = likelihoodratio.UniformTreeMutationLikelihoodRatio([0.3, 0.7])

    def log_ratio(mutation):
        return ratio.log_transition_ratio(tree, mutation)[0] + ratio.log_tree_ratio(model, tree, mutation)[0]

    n_checked = 0
    while tree.splittable_leaf_nodes:
        grow = uniformly_sample_grow_mutation(tree)
        grow_ratio = log_ratio(grow)
        mutate(tree, grow)
        node = grow.updated_node
        prune_ratio = log_ratio(PruneMutation(node, LeafNode(node.split, depth=node.depth)))
        assert prune_ratio == pytest.approx(-grow_ratio)
        n_checked += 1
    assert n_checked > 10


def test_first_row_counts():
    """The first value was skipped, so [1, 2] was called constant"""
    assert is_not_constant(np.array([1, 2]))
    assert is_not_constant(np.array([1, 2, 2]))
    assert not is_not_constant(np.array([2, 2, 2]))
    assert not is_not_constant(np.array([2]))


def test_constant_features():
    model = BART(n_trees=2, n_chains=1, n_burn=5, n_samples=10, thin=1, n_jobs=1)
    predictions = model.fit(np.ones((20, 2)), np.arange(20.)).predict(np.ones((3, 2)))
    np.testing.assert_allclose(predictions, predictions[0])
