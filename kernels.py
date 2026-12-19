"""Quantum kernel K(x,y) = |<phi(x)|phi(y)>|^2 from the feature-map state."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from qiskit.quantum_info import Statevector
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

def states(fm, X):
    return np.array([Statevector(fm.assign_parameters(x)).data for x in X])

def kernel(fm, XA, XB=None):
    A = states(fm, XA); B = A if XB is None else states(fm, XB)
    return np.abs(A.conj() @ B.T) ** 2

def alignment(K, y):
    Y = np.outer(2*y-1, 2*y-1)
    return float((K*Y).sum() / (np.linalg.norm(K) * np.linalg.norm(Y)))

def accuracy(fm, X, y, seeds=range(5)):
    accs = []
    for s in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=s)
        clf = SVC(kernel="precomputed").fit(kernel(fm, Xtr), ytr)
        accs.append(clf.score(kernel(fm, Xte, Xtr), yte))
    return np.mean(accs), np.std(accs)

def rbf_accuracy(X, y, seeds=range(5)):
    accs = []
    for s in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=s)
        accs.append(SVC(kernel="rbf").fit(Xtr, ytr).score(Xte, yte))
    return np.mean(accs), np.std(accs)
