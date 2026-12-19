"""Small 2-feature datasets (one feature per qubit)."""
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer, make_moons
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

def _scale(X):  # features become rotation angles in [0, pi]
    return MinMaxScaler((0, np.pi)).fit_transform(X)

def _subsample(X, y, n_per_class, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n_per_class, replace=False) for c in (0, 1)])
    return X[idx], y[idx]

def load(name, n_per_class=25):
    if name == "iris":  # versicolor vs virginica, petal length & width
        d = load_iris(); m = d.target > 0
        X, y = d.data[m][:, 2:4], d.target[m] - 1
    elif name == "breast_cancer":  # 30 features -> 2 PCA components
        d = load_breast_cancer()
        X = PCA(2, random_state=0).fit_transform(MinMaxScaler().fit_transform(d.data)); y = d.target
    elif name == "moons":
        X, y = make_moons(200, noise=0.15, random_state=0)
    X, y = _subsample(X, y, n_per_class)
    return _scale(X), y

DATASETS = ["iris", "breast_cancer", "moons"]
