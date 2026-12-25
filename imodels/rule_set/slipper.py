import numpy as np
from sklearn.utils.validation import check_array, check_is_fitted

from imodels.rule_set.boosted_rules import BoostedRulesClassifier
from imodels.rule_set.slipper_util import SlipperBaseEstimator
from imodels.util.arguments import check_binary_target, check_predict_X, check_two_classes


class SlipperClassifier(BoostedRulesClassifier):
    """SLIPPER: boosted rules, as described in A Simple, Fast, and Effective Rule Learner
    (Cohen and Singer, 1999).

    A rule votes for the second class with its confidence, and abstains on the samples it
    does not cover. The default rule covers every sample, and can vote for either class.
    The prediction is the sign of the sum of the votes.

    Parameters
    ----------
    n_estimators : int, default=10
        Number of boosting rounds (rules).
    **kwargs
        Passed on to BoostedRulesClassifier.

    Attributes
    ----------
    estimator_weights_ : array of floats
        What each rule adds to the decision function where it holds. This is twice its
        confidence in the paper, so that the sigmoid of the decision function is the
        probability of the second class.
    estimator_errors_ : array of floats
        The value that each rule minimizes (Z, equation 5 in the paper). The product over the
        rules bounds the training error.
    """

    def __init__(self, n_estimators=10, **kwargs):
        super().__init__(estimator=SlipperBaseEstimator(), n_estimators=n_estimators, **kwargs)

    def fit(self, X, y, feature_names=None, **kwargs):
        # its base estimator learns a single binary rule, so a multiclass target
        # otherwise fails deep inside boosting with a shape mismatch
        check_binary_target(self, y)
        check_two_classes(self, y)
        return super().fit(X, y, feature_names=feature_names, **kwargs)

    def _boost(self, iboost, X, y, sample_weight, random_state):
        """One round of boosting with confidence-rated rules (figure 2 in the paper)

        This replaces the round of AdaBoostClassifier, which treats a sample that the rule
        does not cover as a vote for the first class.
        """
        estimator = self._make_estimator(random_state=random_state)
        estimator.fit(X, y, sample_weight=sample_weight)
        if iboost == 0:
            self.classes_ = estimator.classes_
            self.n_classes_ = len(self.classes_)

        confidence = self.learning_rate * estimator.confidence_
        sign = np.where(y == self.classes_[1], 1, -1)
        holds = estimator._rule_holds(X, estimator.rule)
        sample_weight = sample_weight * np.exp(-confidence * sign * holds)
        return sample_weight, 2 * confidence, estimator.Z

    def staged_decision_function(self, X):
        """Yield the sum of the votes after each round of boosting"""
        check_is_fitted(self)
        check_predict_X(self, X)
        X = check_array(X)
        decision = np.zeros(X.shape[0])
        for estimator, weight in zip(self.estimators_, self.estimator_weights_):
            decision = decision + weight * estimator._rule_holds(X, estimator.rule)
            yield decision

    def decision_function(self, X):
        """Sum of the votes of the rules that hold, positive for the second class"""
        for decision in self.staged_decision_function(X):
            pass
        return decision
