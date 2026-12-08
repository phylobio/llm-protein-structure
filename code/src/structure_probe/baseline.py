"""A baseline that knows how backbones bend in general but nothing about the protein: the next
angles after the most similar three-residue stretches in 300 reference chains.

Features at the cut (last residue j): phi(j), psi(j-1), phi(j-1), psi(j-2), phi(j-2), as sine and
cosine. Prediction: psi(j) and phi(j+1) of the medoid of the 5 nearest neighbours (the one closest
to the others). Chosen on 50 held-out reference chains (945 cuts): median psi error 7.4 deg,
phi 9.7, against 18.5 for copying the previous psi; 30 neighbours averaged gave 10.2 and 15.6.
"""

from functools import cache

import numpy as np

K = 5


def features(phi_psi: np.ndarray, j: int) -> np.ndarray:
    a = np.radians([phi_psi[j, 0], phi_psi[j - 1, 1], phi_psi[j - 1, 0], phi_psi[j - 2, 1], phi_psi[j - 2, 0]])
    return np.concatenate([np.sin(a), np.cos(a)])


@cache
def reference(path: str = "data/reference_angles.npz") -> tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for v in np.load(path).values():
        for j in range(3, len(v) - 1):
            X.append(features(v, j))
            Y.append([v[j, 1], v[j + 1, 0]])
    X, Y = np.array(X), np.radians(np.array(Y))
    ok = ~np.isnan(X).any(1) & ~np.isnan(Y).any(1)
    return X[ok], Y[ok]


def predict(phi_psi: np.ndarray, j: int) -> tuple[float, float]:
    """psi(j) and phi(j+1) in degrees, from the angles up to residue j."""
    X, Y = reference()
    f = features(phi_psi, j)
    if np.isnan(f).any():
        return np.nan, np.nan
    y = Y[np.argsort(((X - f) ** 2).sum(1))[:K]]
    d = np.abs((y[:, None, :] - y[None, :, :] + np.pi) % (2 * np.pi) - np.pi).sum((1, 2))
    m = np.degrees(y[np.argmin(d)])
    return float(m[0]), float(m[1])
