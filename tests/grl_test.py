import unittest

import numpy as np
from imodels import GreedyRuleListClassifier, OneRClassifier
import sklearn
from sklearn.model_selection import train_test_split

class TestGRL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m  = GreedyRuleListClassifier()

    def test_integration_stability(self):
        '''Test on synthetic dataset
        '''
        X = np.array(
            [[0, 0, 1, 1, 0],
             [1, 0, 0, 0, 0],
             [0, 0, 1, 0, 0],
             [1, 0, 0, 0, 0],
             [1, 1, 0, 1, 1],
             [1, 1, 1, 1, 1],
             [0, 1, 1, 1, 1],
             [1, 0, 1, 1, 1]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.m.fit(X, y)
        yhat = self.m.predict(X)
        acc = np.mean(y == yhat) * 100
        assert acc > 99 # acc must be 100

    def test_linear_separability(self):
        """Test if the model can learn a linearly separable dataset"""
        x = np.array([0.8, 0.8, 0.3, 0.3, 0.3, 0.3]).reshape(-1, 1)
        y = np.array([0, 0, 1, 1, 1, 1])
        self.m.fit(x, y, verbose=True)
        yhat = self.m.predict(x)
        acc = np.mean(y == yhat) * 100
        assert len(self.m.rules_) == 2  
        assert acc == 100 # acc must be 100

    def test_y_left_conditional_probability(self):
        """Test conditional probability of y given x in the left node"""
        x = np.array([0.8, 0.8, 0.3, 0.3, 0.3, 0.3]).reshape(-1, 1)
        y = np.array([0, 0, 1, 1, 1, 1])
        self.m.fit(x, y, verbose=True)
        assert self.m.rules_[1]["val"] == 0

    def test_invalid_max_depth_raises(self):
        '''Negative/fractional depth used to silently mean unlimited'''
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        for max_depth in (0, -1, 2.5):
            with self.assertRaisesRegex(ValueError, 'max_depth'):
                GreedyRuleListClassifier(max_depth=max_depth).fit(X, y)

    def test_max_depth_none_is_unlimited(self):
        rng = np.random.RandomState(0)
        X = rng.randn(100, 2)
        y = (X[:, 0] + rng.randn(100) > 0).astype(int)
        for cls in (GreedyRuleListClassifier, OneRClassifier):
            unlimited = cls(max_depth=None).fit(X, y)
            assert len(unlimited.rules_) > len(cls(max_depth=2).fit(X, y).rules_)
            np.testing.assert_array_equal(
                unlimited.predict(X), cls(max_depth=100).fit(X, y).predict(X))

    def test_class_weight_uses_the_labels_of_y(self):
        '''OneR passed encoded labels on with the original class_weight, which raised'''
        rng = np.random.RandomState(0)
        X = rng.randn(200, 3)
        y = (X[:, 1] + rng.randn(200) > 1).astype(int)
        for cls in (GreedyRuleListClassifier, OneRClassifier):
            expected = cls(class_weight={0: 1, 1: 8}).fit(X, y).predict_proba(X)
            assert not np.array_equal(expected, cls().fit(X, y).predict_proba(X))
            for labels in (['no', 'yes'], [1, 2], [-1, 1]):
                m = cls(class_weight={labels[0]: 1, labels[1]: 8})
                m.fit(X, np.array(labels)[y])
                np.testing.assert_array_equal(m.predict_proba(X), expected)
                assert set(m.predict(X)) <= set(labels)

    def test_one_r_class_weight_unknown_label_raises(self):
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array(['no', 'no', 'yes', 'yes'])
        with self.assertRaisesRegex(ValueError, "maybe"):
            OneRClassifier(class_weight={'no': 1, 'maybe': 2}).fit(X, y)


def test_breast_cancer():
    np.random.seed(13)
    X, Y = sklearn.datasets.load_breast_cancer(as_frame=True, return_X_y=True)
    model = GreedyRuleListClassifier(max_depth=10)
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.3)
    model.fit(X_train, y_train, feature_names=X_train.columns)
    y_pred = model.predict(X_test)
    # score = accuracy_score(y_test.values,y_pred)
    # print('Accuracy:', score)
    # model._print_list()

if __name__ == '__main__':
    test_breast_cancer()
