import numpy as np
from collections import Counter
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error


def find_best_split(feature_vector, target_vector):
    orders = np.argsort(feature_vector)
    sort_features = feature_vector[orders]
    sort_target = target_vector[orders]

    n_objects = len(sort_target)

    
    l_sizes = np.arange(1, n_objects)
    r_sizes = n_objects - l_sizes

    class_1_left = np.cumsum(sort_target)[:-1]
    class_0_left = l_sizes - class_1_left

    total_1 = np.sum(sort_target)
    total_0 = n_objects - total_1

    class_1_right = total_1 - class_1_left
    class_0_right = total_0 - class_0_left

    p1_l = class_1_left / l_sizes
    p0_l = class_0_left / l_sizes
    h_l = 1 - p1_l ** 2 - p0_l ** 2

    p1_r = class_1_right / r_sizes
    p0_r = class_0_right / r_sizes
    h_r = 1 - p0_r ** 2 - p1_r ** 2


    gini_values = - (l_sizes / n_objects) * h_l - (r_sizes / n_objects) * h_r

    tresh_condidates = (sort_features[:-1] + sort_features[1:]) / 2

    valid_splits_mask = sort_features[:-1] != sort_features[1:]

    if not np.any(valid_splits_mask):
        return np.array([]), np.array([]), None, None
    
    tresh = tresh_condidates[valid_splits_mask]
    ginis = gini_values[valid_splits_mask]

    best_idx = np.argmax(ginis)
    tresh_best = tresh[best_idx]
    gini_best = ginis[best_idx]

    return tresh, ginis, tresh_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        if np.any(list(map(lambda x: x != "real" and x != "object", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth if max_depth is not None else float('inf')
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _make_terminal_node(self, sub_y, node):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, cur_depth):
        n_samples = len(sub_X)

        if n_samples <= self._min_samples_split:
            self._make_terminal_node(sub_y, node)
            return
        
        if cur_depth >= self._max_depth:
            self._make_terminal_node(sub_y, node)
            return

        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "object":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            if len(feature_vector) == 3:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            
            # ИСПРАВЛЕНИЕ: Добавлена проверка gini is not None, чтобы избежать сравнения float > NoneType
            if gini is not None and (gini_best is None or gini > gini_best):
                feature_best = feature
                gini_best = gini

                if feature_type == "real":
                    threshold_best = threshold
                    split = feature_vector < threshold
                elif feature_type == "object":
                    threshold_best = list(map(lambda x: x[0],
                                                 filter(lambda x: x[1] < threshold, categories_map.items())))
                    split = np.array(list(map(lambda x: categories_map[x] < threshold, sub_X[:, feature])))
                else:
                    raise ValueError
                if np.sum(split) < self._min_samples_leaf or np.sum(np.logical_not(split)) < self._min_samples_leaf:
                    continue
                
            

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "object":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], cur_depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], cur_depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
           return node["class"]
        feature_index = node["feature_split"]
        feature_type = self._feature_types[feature_index]
        feature_value = x[feature_index]

        go_left = False

        if feature_type == "real":
            threshold = node["threshold"]
            if feature_value < threshold:
                go_left = True
            else:
                go_left = False
        elif feature_type == "object":
            categories_split = node["categories_split"]
            if feature_value in categories_split:
                go_left = True
            else:
                go_left = False
        

        if go_left:
            return self._predict_node(x, node["left_child"])
        else:
            return self._predict_node(x, node["right_child"])
        
        

    def fit(self, X, y):
        self._fit_node(X, y, self._tree, 1)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)

class LinearRegressionTree():
    def __init__(self, feature_types, base_model_type=None, max_depth=None, 
                 min_samples_split=2, min_samples_leaf=1, n_quantiles=10):
        
        DecisionTree.__init__(self, feature_types, max_depth, min_samples_split, min_samples_leaf)
    
        self._n_quantiles = n_quantiles
        self._base_model_class = LinearRegression

    def _make_terminal_node(self, sub_X, sub_y, node):
        node["type"] = "terminal"
        model = self._base_model_class()
        if len(sub_X) > 0:
            model.fit(sub_X, sub_y)
        else:
            model = None
        node["model"] = model

    def _calculate_loss(self, sub_X, sub_y):
        if len(sub_X) == 0:
            return 0
        model = self._base_model_class()
        model.fit(sub_X, sub_y)
        preds = model.predict(sub_X)
        return mean_squared_error(sub_y, preds)
    
    def _fit_node(self, sub_X, sub_y, node, cur_depth):
        n_samples = len(sub_X)

        if n_samples < self._min_samples_split:
            self._make_terminal_node(sub_X, sub_y, node)
            return
        
        if cur_depth < self._max_depth:
            self._make_terminal_node(sub_X, sub_y, node)
            return
        
        if np.all(sub_y == sub_y[0]):
            self._make_terminal_node(sub_X, sub_y, node)
            return 
        
        feature_best, treshold_best, loss_best, split_best = None, None, None, None


        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]


            if feature_type == "real":
                feature_vector = sub_X.iloc[:, feature]
            elif feature_type == "object":
                df = pd.DataFrame({"feature": sub_X.iloc[:, feature], "target": sub_y})
                target_means = df.groupby("feature")["target"].mean().to_dict()

                sorted_cats = sorted(target_means, key=target_means.get)
                cats_map = {cat: i for i, cat in enumerate(sorted_cats)}

                feature_vector = np.array([cats_map[x] for x in sub_X.iloc[:, feature]])
            else:
                raise ValueError(f"Unknow Type: {feature_vector}")
            

            unique_values = np.unique(feature_vector)
            if len(unique_values) < 2:
                continue

            if len(unique_values) < self._n_quantiles:
                thresholds = (unique_values[:-1], unique_values[1:]) / 2
            else:
                quantiles = np.linspace(0, 100, self._n_quantiles + 2)[1:-1]
                thresholds = np.unique(np.percentile(feature_vector, quantiles))

            for threshold in thresholds:
                split = feature_vector < threshold
                n_left = np.sum(split)
                n_right = n_samples - n_left

                if n_left < self._min_samples_leaf or n_right < self._min_samples_leaf:
                    continue

                x_l, y_l = sub_X[split], sub_y[split]
                x_r, y_r = sub_X[~split], sub_y[~split]

                loss_l = self._calculate_loss(x_l, y_l)
                loss_r = self._calculate_loss(x_r, y_r)

                weighted_loss = (n_left / n_samples) * loss_l + (n_right / n_samples) * loss_r


                if loss_best is None or weighted_loss < loss_best:
                    loss_best = weighted_loss
                    feature_best = feature
                    split_best = split

                    if feature_type == "real":
                        threshold_best = threshold
                    else:
                        threshold_best = [cat for cat, val in cats_map.items() if val < threshold]

            if feature_best is None:
                self._make_terminal_node(sub_X, sub_y, node)
                return
            
            node["type"] = "nonterminal"
            node["feature_split"] = feature_best

            if self._feature_types[feature_best] == "real":
                node["threshold_best"] = threshold_best
            elif self._feature_types[feature_best] == "categorical":
                node["categories_split"] = threshold_best

            node["left_shild"], node["right_child"] = {}, {}

            self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], cur_depth + 1)
            self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], cur_depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            model = node["model"]
            return model.predict(x.reshape(1, -1))[0]
        
        feature_index = node["feature_split"]
        feature_type = self._feature_types[feature_index]
        feature_value = x[feature_index]

        go_left = False
        if feature_type == "real":
            if feature_value < node["threshold"]:
                go_left = True
        elif feature_type == "categorical":
            if feature_value in node["categorical_split"]:
                go_left = True

        if go_left:
            return self._predict_node(x, node["left_child"])
        else:
            return self._predict_node(x, node["right_child"])
        

    def fit(self, X, y):
        self._fit_node(X, y, self._tree, 1)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)