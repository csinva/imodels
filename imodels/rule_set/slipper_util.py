
import operator

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.model_selection import train_test_split

from imodels.util.arguments import check_fit_arguments


OPERATORS = {'>': operator.gt, '<': operator.lt, '==': operator.eq}


class SlipperBaseEstimator(ClassifierMixin, BaseEstimator):
    """ An estimator that supports building rules as described in
    A Simple, Fast, and Effective Rule Learner (1999). Intended to be used
    as part of the SlipperClassifier.

    Attributes
    ----------
    rule : list of dict
        The conditions of the rule. The default rule has none, so it holds for
        every sample.
    confidence_ : float
        Vote of the rule for the second class, where it holds (C_R, equation 4
        in the paper). Only the default rule can vote against the second class.
    """

    def __init__(self, random_state=None):
        # exposed so that the boosting ensemble seeds each clone of this
        # estimator, which is how sklearn makes sub-estimators reproducible
        self.random_state = random_state
        self.Z = None
        self.rule = None

    def _make_candidate(self, X, y, D, curr_rule, feat, A_c):
        """ Make candidate rules for grow routine to compare scores"""

        # make candidate rules
        candidates = [curr_rule.copy() for _ in range(3)]
        candidates = [
            x + [{
                'feature': int(feat),
                'operator': op,
                'pivot': float(A_c)}]
            for x, op in zip(candidates, ['>', '<', '=='])
        ]

        # pick best condition
        Zs = [self._grow_rule_obj(X, y, D, r) for r in candidates]
        return candidates[Zs.index(max(Zs))]

    def _rule_holds(self, X, rule):
        """ return a mask of the samples that meet all conditions of the rule """
        holds = np.ones(X.shape[0], dtype=bool)
        for condition in rule:
            holds &= OPERATORS[condition['operator']](
                X[:, condition['feature']], condition['pivot'])
        return holds

    def _rule_predict(self, X, rule):
        """ return 1 where the fitted rule votes for the second class, else 0 """
        return (self._rule_holds(X, rule) & (self.confidence_ > 0)).astype(float)

    def _get_design_matrices(self, X, y, D, rule):
        """ total weight of the positive and negative samples the rule holds for """
        holds = self._rule_holds(X, rule)
        return np.sum(D[holds & (y == 1)]), np.sum(D[holds & (y == 0)])

    def _grow_rule_obj(self, X, y, D, rule):
        """ equation to maximize in growing rule
        equation 6 from Cohen & Singer (1999)
        """
        W_plus, W_minus = self._get_design_matrices(X, y, D, rule)
        return np.sqrt(W_plus) - np.sqrt(W_minus)

    def _confidence(self, plus, minus, n_samples):
        """ smoothed confidence of a rule (C_R), equation 4 from Cohen & Singer (1999) """
        smoothing = 1 / (2 * n_samples)
        return 0.5 * np.log((plus + smoothing) / (minus + smoothing))

    def _grow_rule(self, X, y, D):
        """ Starts with empty conjunction of conditions and
        greedily adds rules to maximize Z_tilde
        """

        stop_condition = False
        features = list(range(X.shape[1]))

        # rule is stored as a list of dictionaries, each dictionary is a condition
        curr_rule = []

        while not stop_condition:
            candidate_rule = curr_rule.copy()
            for feat in features:
                try:
                    pivots = np.percentile(X[:, feat], range(0, 100, 4),
                                       method='linear')
                except:
                    pivots = np.percentile(X[:, feat], range(0, 100, 4), # deprecated
                                           interpolation='midpoint')
                # get a list of possible rules
                feature_candidates = [
                    self._make_candidate(X, y, D, curr_rule, feat, A_c)
                    for A_c in pivots
                ]

                # get max Z_tilde and update candidate accordingly
                tildes = [self._grow_rule_obj(X, y, D, r) for r in feature_candidates]
                if max(tildes) > self._grow_rule_obj(X, y, D, candidate_rule):
                    candidate_rule = feature_candidates[
                        tildes.index(max(tildes))
                    ]

            if self._grow_rule_obj(X, y, D, curr_rule) >= self._grow_rule_obj(X, y, D, candidate_rule):
                stop_condition = True
            else:
                curr_rule = candidate_rule.copy()

        return curr_rule

    def _prune_rule(self, X_grow, y_grow, D_grow, X_prune, y_prune, D_prune, rule):
        """ Drop the last conditions of the rule that do not reduce the loss
        on the prune set
        """
        n_samples = len(y_grow) + len(y_prune)
        best_rule, best_loss = rule, np.inf
        for n_conditions in range(len(rule), 0, -1):
            candidate = rule[:n_conditions]
            confidence = self._confidence(
                *self._get_design_matrices(X_grow, y_grow, D_grow, candidate), n_samples)
            loss = self._prune_rule_obj(X_prune, y_prune, D_prune, candidate, confidence)
            if loss <= best_loss:  # prefer the shorter rule
                best_rule, best_loss = candidate, loss
        return best_rule

    def _prune_rule_obj(self, X, y, D, rule, confidence):
        """
        objective function for prune rule routine
        eq 7 from Cohen & Singer (1999)
        """
        V_plus, V_minus = self._get_design_matrices(X, y, D, rule)
        return (1 - V_plus - V_minus) + V_plus * np.exp(-confidence) \
               + V_minus * np.exp(confidence)

    def _eq_5(self, X, y, D, rule):
        """
        equation 5 from Cohen & Singer (1999)
        used to compare the learned rule with a default rule
        """
        W_plus, W_minus = self._get_design_matrices(X, y, D, rule)
        return 1 - np.square(np.sqrt(W_plus) - np.sqrt(W_minus))

    def _set_rule_or_default(self, X, y, D, learned_rule):
        """
        Compare output of eq 5 between learned rule and default rule
        and keep the rule that minimizes eq 5. The default rule has no
        conditions, and it votes for the class with the larger weight. Without
        it, no rule could vote for the first class.
        """
        self.rule = learned_rule
        # a learned rule may only vote for the second class
        if self._grow_rule_obj(X, y, D, learned_rule) <= 0 \
                or self._eq_5(X, y, D, []) <= self._eq_5(X, y, D, learned_rule):
            self.rule = []
        self.Z = self._eq_5(X, y, D, self.rule)
        self.confidence_ = self._confidence(
            *self._get_design_matrices(X, y, D, self.rule), len(y))

    def _make_feature_dict(self, num_features, features):
        """
        Map features to place holder names
        """
        if features is None:
            new_feats = ['X_' + str(i) for i in range(num_features)]
        else:
            new_feats = features

        self.feature_dict = {
            old_feat: new_feat for old_feat, new_feat in enumerate(new_feats)
        }

    def predict_proba(self, X):
        # a rule either fires or it doesn't, so the two columns are the
        # complementary probabilities; returning [0, prediction] instead left
        # rows that don't sum to 1, which corrupts the boosting weights
        proba = self._rule_predict(X, self.rule).reshape(-1, 1)
        return np.hstack([1 - proba, proba])

    def predict(self, X):
        """
        external predict function that returns predictions
        using estimators rule
        """
        # the rule fires for the second class; fit encoded y, so map back to its labels
        return self.classes_[self._rule_predict(X, self.rule).astype(int)]

    def fit(self, X, y, sample_weight=None, feature_names=None):
        """
        Main loop for training
        """
        X, y, feature_names = check_fit_arguments(self, X, y, feature_names)
        # uniform weights by default, so the estimator also works outside the ensemble
        D = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        D = D / D.sum()

        rng = check_random_state(self.random_state)
        X_grow, X_prune, y_grow, y_prune, D_grow, D_prune = \
            train_test_split(X, y, D, test_size=0.33, random_state=rng)

        self._make_feature_dict(X.shape[1], feature_names)

        rule = self._grow_rule(X_grow, y_grow, D_grow)
        rule = self._prune_rule(X_grow, y_grow, D_grow, X_prune, y_prune, D_prune, rule)
        self._set_rule_or_default(X, y, D, rule)

        return self
