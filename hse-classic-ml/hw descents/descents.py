from dataclasses import dataclass
from enum import auto
from enum import Enum
from typing import Dict
from typing import Type

import numpy as np
import pandas as pd


@dataclass
class LearningRate:
    lambda_: float = 1e-3
    s0: float = 1
    p: float = 0.5

    iteration: int = 0

    def __call__(self):
        """
        Calculate learning rate according to lambda (s0/(s0 + t))^p formula
        """
        self.iteration += 1
        return self.lambda_ * (self.s0 / (self.s0 + self.iteration)) ** self.p


class LossFunction(Enum):
    MSE = auto()
    MAE = auto()
    LogCosh = auto()
    Huber = auto()


class BaseDescent:
    """
    A base class and templates for all functions
    """

    def __init__(self, dimension: int, lambda_: float = 1e-3, loss_function: LossFunction = LossFunction.MSE):
        """
        :param dimension: feature space dimension
        :param lambda_: learning rate parameter
        :param loss_function: optimized loss function
        """
        self.w: np.ndarray = np.random.rand(dimension)
        self.lr: LearningRate = LearningRate(lambda_=lambda_)
        self.loss_function: LossFunction = loss_function

    def step(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.update_weights(self.calc_gradient(x, y))

    def update_weights(self, gradient: np.ndarray) -> np.ndarray:
        """
        Template for update_weights function
        Update weights with respect to gradient
        :param gradient: gradient
        :return: weight difference (w_{k + 1} - w_k): np.ndarray
        """
        pass

    def calc_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Template for calc_gradient function
        Calculate gradient of loss function with respect to weights
        :param x: features array
        :param y: targets array
        :return: gradient: np.ndarray
        """
        pass

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Calculate predictions for x
        :param x: features array
        :return: prediction: np.ndarray
        """
        # TODO: implement prediction function
        return x @ self.w

    def calc_loss(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate loss for x and y with our weights
        :param x: features array
        :param y: targets array
        :return: loss: float
        """
        # TODO: implement loss calculation function
        y_hat = self.predict(x)
        error = y - y_hat

        if self.loss_function == LossFunction.MSE:
            return np.mean(error ** 2)
        elif self.loss_function == LossFunction.MAE:
            return np.mean(np.abs(error))
        elif self.loss_function == LossFunction.LogCosh:
            return np.mean(np.log(np.cosh(error)))
        elif self.loss_function == LossFunction.Huber:
            return 0.0
        
        return 0.0

    


class VanillaGradientDescent(BaseDescent):
    """
    Full gradient descent class
    """

    def update_weights(self, gradient: np.ndarray) -> np.ndarray:
        """
        Update weights with respect to gradient
        :return: weight difference (w_{k + 1} - w_k): np.ndarray
        """
        # TODO: implement updating weights function
        lr = self.lr()
        w_diff = -lr * gradient
        self.w -= w_diff
        return w_diff 

    def calc_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # TODO: implement calculating gradient function
        y_hat = self.predict(x)
        error = y - y_hat
        n = x.shape[0]

        if self.loss_function == LossFunction.MSE:
            return (2 / n) * x.T @ error
        elif self.loss_function == LossFunction.MAE:
            return (1 / n) * x.T @ np.sign(error)
        elif self.loss_function == LossFunction.LogCosh:
            return (1 / n) * x.T @ np.tanh(error)
        elif self.loss_function == LossFunction.Huber:
            return self.w * 0
        return self.w * 0
    
    #def fit(sel)
        


class StochasticDescent(VanillaGradientDescent):
    """
    Stochastic gradient descent class
    """

    def __init__(self, dimension: int, lambda_: float = 1e-3, batch_size: int = 50,
                 loss_function: LossFunction = LossFunction.MSE):
        """
        :param batch_size: batch size (int)
        """
        super().__init__(dimension, lambda_, loss_function)
        self.batch_size = batch_size

    def update_weights(self, gradient: np.ndarray) -> np.ndarray:
        lr = self.lr()
        w_diff = -lr * gradient
        self.w -= w_diff
        return w_diff

    def calc_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        N = x.shape[0]
        bs = min(self.batch_size, N)
        indices = np.random.choice(N, bs, replace=False)
        x_batch = x[indices]
        y_batch = y[indices]
        y_pred = self.predict(x_batch)
        error = y_batch - y_pred

        if self.loss_function == LossFunction.MSE:
            return (2 / bs) * x_batch.T @ error 
        elif self.loss_function == LossFunction.MAE:
            return (1 / bs) * x_batch.T @ np.sign(error)
        elif self.loss_function == LossFunction.LogCosh:
            return (1 / bs) * x_batch.T @ np.tanh(error)
        elif self.loss_function == LossFunction.Huber:
            return self.w * 0
        return self.w * 0
        


class MomentumDescent(VanillaGradientDescent):
    """
    Momentum gradient descent class
    """

    def __init__(self, dimension: int, lambda_: float = 1e-3, loss_function: LossFunction = LossFunction.MSE):
        super().__init__(dimension, lambda_, loss_function)
        self.alpha: float = 0.9

        self.h: np.ndarray = np.zeros(dimension)

    def update_weights(self, gradient: np.ndarray) -> np.ndarray:
        """
        Update weights with respect to gradient
        :return: weight difference (w_{k + 1} - w_k): np.ndarray
        """
        # TODO: implement updating weights function
        raise NotImplementedError('MomentumDescent update_weights function not implemented')


class Adam(VanillaGradientDescent):
    """
    Adaptive Moment Estimation gradient descent class
    """

    def __init__(self, dimension: int, lambda_: float = 1e-3, loss_function: LossFunction = LossFunction.MSE):
        super().__init__(dimension, lambda_, loss_function)
        self.eps: float = 1e-8

        self.m: np.ndarray = np.zeros(dimension)
        self.v: np.ndarray = np.zeros(dimension)

        self.beta_1: float = 0.9
        self.beta_2: float = 0.999

        self.iteration: int = 0

    def update_weights(self, gradient: np.ndarray) -> np.ndarray:
        """
        Update weights & params
        :return: weight difference (w_{k + 1} - w_k): np.ndarray
        """
        # TODO: implement updating weights function
        raise NotImplementedError('Adagrad update_weights function not implemented')


class BaseDescentReg(BaseDescent):
    """
    A base class with regularization
    """

    def __init__(self, *args, mu: float = 0, **kwargs):
        """
        :param mu: regularization coefficient (float)
        """
        super().__init__(*args, **kwargs)

        self.mu = mu

    def calc_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Calculate gradient of loss function and L2 regularization with respect to weights
        """
        l2_gradient: np.ndarray = np.zeros_like(x.shape[1])  # TODO: replace with L2 gradient calculation

        return super().calc_gradient(x, y) + l2_gradient * self.mu


class VanillaGradientDescentReg(BaseDescentReg, VanillaGradientDescent):
    """
    Full gradient descent with regularization class
    """


class StochasticDescentReg(BaseDescentReg, StochasticDescent):
    """
    Stochastic gradient descent with regularization class
    """


class MomentumDescentReg(BaseDescentReg, MomentumDescent):
    """
    Momentum gradient descent with regularization class
    """


class AdamReg(BaseDescentReg, Adam):
    """
    Adaptive gradient algorithm with regularization class
    """


def get_descent(descent_config: dict) -> BaseDescent:
    descent_name = descent_config.get('descent_name', 'full')
    regularized = descent_config.get('regularized', False)

    descent_mapping: Dict[str, Type[BaseDescent]] = {
        'full': VanillaGradientDescent if not regularized else VanillaGradientDescentReg,
        'stochastic': StochasticDescent if not regularized else StochasticDescentReg,
        'momentum': MomentumDescent if not regularized else MomentumDescentReg,
        'adam': Adam if not regularized else AdamReg
    }

    if descent_name not in descent_mapping:
        raise ValueError(f'Incorrect descent name, use one of these: {descent_mapping.keys()}')

    descent_class = descent_mapping[descent_name]

    return descent_class(**descent_config.get('kwargs', {}))



"""
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
data = pd.read_csv("lin-reg-data.csv")
X = data[["feature_1"]].values
y = data["target"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=49)


N_train = X_train.shape[0]
bias_train = np.ones((N_train, 1))
X_train = np.concatenate((bias_train, X_train), axis=1)


N_test = X_test.shape[0]
bias_test = np.ones((N_test, 1))
X_test = np.concatenate((bias_test, X_test), axis=1)


dimension = X_train.shape[1]
plt.figure(figsize=(8,6))
plt.scatter(X, y)
plt.title("жвнные регрессии")
plt.xlabel("X")
plt.ylabel("y")
plt.grid

line, = plt.plot([], [], color="red", label="линия регресии", linewidth=2)
plt.legend()
model = VanillaGradientDescent(dimension, 0.0015, LossFunction.MSE)
print(model.calc_loss(X_test, y_test))
for i in range(1005001):
    model.update_weights(model.calc_gradient(X_train, y_train))
    if i % 1000 == 0:
        print(model.calc_loss(X_test, y_test))

        
y_pred = model.predict(X_train)
X_feature = X_train[:, 1].flatten()
sort_indexes = np.argsort(X_feature)
X_sorted_plot = X_feature[sort_indexes]
y_sorted_plot = y_pred[sort_indexes]
line.set_data(X_sorted_plot, y_sorted_plot)
print(model.calc_loss(X_test, y_test))
plt.show()
"""

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
data = pd.read_csv("lin-reg-data.csv")
X = data[["feature_1"]].values
y = data["target"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
N_train = X_train.shape[0]
bias_train = np.ones((N_train, 1))
X_train = np.concatenate((bias_train, X_train), axis=1)

N_test = X_test.shape[0]
bias_test = np.ones((N_test, 1))
X_test = np.concatenate((bias_test, X_test), axis=1)
dimensions = X_test.shape[1]
plt.figure(figsize=(8, 6))
plt.scatter(X, y)
plt.xlabel("X")
plt.ylabel("y")
plt.grid()
line, = plt.plot([], [], color="red", label="линия регрессии", linewidth=2)
plt.legend()
model=StochasticDescent(dimensions, 0.0015, 90, LossFunction.MSE)
print(model.calc_loss(X_test, y_test))
for i in range(500000):
    model.update_weights(model.calc_gradient(X_train, y_train))
    if i % 50 == 0:
        print(model.calc_loss(X_test, y_test))
y_pred = model.predict(X_train)
X_feature = X_train[:, 1].flatten()
sort_indexes = np.argsort(X_feature)
X_sorted_plot = X_feature[sort_indexes]
y_sorted_plot = y_pred[sort_indexes]
line.set_data(X_sorted_plot, y_sorted_plot)
plt.show()