import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    feature_vector = np.asarray(feature_vector)
    target_vector = np.asarray(target_vector)

    order = np.argsort(feature_vector, kind="mergesort")
    f_sorted = feature_vector[order]
    y_sorted = target_vector[order]

    diff_mask = f_sorted[:-1] != f_sorted[1:]
    if not np.any(diff_mask):
        return np.array([]), np.array([]), None, None

    split_idx = np.flatnonzero(diff_mask)
    thresholds = (f_sorted[split_idx] + f_sorted[split_idx + 1]) / 2.0

    n = len(y_sorted)
    cum_ones = np.cumsum(y_sorted == 1)
    total_ones = cum_ones[-1]

    left_counts = split_idx + 1
    right_counts = n - left_counts

    left_ones = cum_ones[split_idx]
    right_ones = total_ones - left_ones

    p1_l = left_ones / left_counts
    p0_l = 1.0 - p1_l
    p1_r = right_ones / right_counts
    p0_r = 1.0 - p1_r

    h_l = 1.0 - p1_l ** 2 - p0_l ** 2
    h_r = 1.0 - p1_r ** 2 - p0_r ** 2

    ginis = -(left_counts / n) * h_l - (right_counts / n) * h_r
    best_idx = np.argmax(ginis)

    return thresholds, ginis, thresholds[best_idx], ginis[best_idx]


class DecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _most_common_class(self, sub_y):
        return Counter(sub_y).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        min_samples_split = 2 if self.min_samples_split is None else self.min_samples_split
        min_samples_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf

        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if (self.max_depth is not None and depth >= self.max_depth) or len(sub_y) < min_samples_split or len(sub_y) < 2 * min_samples_leaf:
            node["type"] = "terminal"
            node["class"] = self._most_common_class(sub_y)
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks.get(key, 0)
                    ratio[key] = current_click / current_count
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            if np.all(feature_vector == feature_vector[0]):
                continue

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue

            if min_samples_leaf > 1:
                f_sorted = np.sort(feature_vector)
                left_counts = np.searchsorted(f_sorted, thresholds, side="left")
                right_counts = len(f_sorted) - left_counts
                valid = (left_counts >= min_samples_leaf) & (right_counts >= min_samples_leaf)
                if not np.any(valid):
                    continue
                valid_thresholds = thresholds[valid]
                valid_ginis = ginis[valid]
                best_idx = np.argmax(valid_ginis)
                threshold = valid_thresholds[best_idx]
                gini = valid_ginis[best_idx]

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = self._most_common_class(sub_y)
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self.feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])
        elif self.feature_types[feature] == "categorical":
            if x[feature] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])
        else:
            raise ValueError

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self._tree = {}
        self._feature_types = self.feature_types
        self._max_depth = self.max_depth
        self._min_samples_split = self.min_samples_split
        self._min_samples_leaf = self.min_samples_leaf
        self._fit_node(X, y, self._tree, depth=0)
        return self

    def predict(self, X):
        X = np.asarray(X)
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
