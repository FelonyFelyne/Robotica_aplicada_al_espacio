"""Control de cobertura (Lloyd): despliegue de los robots sobre una zona con densidad de interés (por ejemplo,
probabilidad de mineral). Minimiza el coste de localización  H(X) = sum_q phi(q) min_i ||q - x_i||^2 dA."""
from __future__ import annotations
import numpy as np

__all__ = ["make_grid", "density_gauss", "coverage_cost", "voronoi_labels", "centroids", "lloyd_step", "run_lloyd"]


def make_grid(side: float, n: int):
    """Malla de n x n celdas sobre [0, side]^2. Devuelve (Q, dA) con Q de forma (n*n, 2)."""
    c = (np.arange(n) + 0.5) * side / n
    X, Y = np.meshgrid(c, c)
    return np.column_stack([X.ravel(), Y.ravel()]), (side / n) ** 2


def density_gauss(Q, centers, sigmas, weights, base: float = 0.02):
    phi = np.full(len(Q), base, float)
    for c, s, w in zip(centers, sigmas, weights):
        phi += w * np.exp(-np.sum((Q - np.asarray(c)) ** 2, axis=1) / (2 * s * s))
    return phi


def _d2(Q, X):
    return np.sum((Q[:, None, :] - X[None, :, :]) ** 2, axis=2)


def voronoi_labels(Q, X):
    return np.argmin(_d2(Q, X), axis=1)


def coverage_cost(X, Q, phi, dA) -> float:
    return float(np.sum(phi * np.min(_d2(Q, np.asarray(X, float)), axis=1)) * dA)


def centroids(X, Q, phi):
    lab = voronoi_labels(Q, X); C = np.array(X, float).copy()
    for i in range(len(X)):
        m = lab == i
        w = phi[m].sum()
        if w > 0:
            C[i] = (Q[m] * phi[m, None]).sum(axis=0) / w
    return C, lab


def lloyd_step(X, Q, phi, gain: float = 1.0, smax: float | None = None, fixed=()):
    """Cada robot avanza hacia el centroide ponderado de su celda de Voronoi (fracción `gain`, paso <= smax)."""
    C, lab = centroids(X, Q, phi)
    u = gain * (C - X)
    if smax is not None:
        nrm = np.linalg.norm(u, axis=1, keepdims=True)
        u = u * np.minimum(1.0, smax / np.maximum(nrm, 1e-12))
    for i in fixed:
        u[i] = 0
    return X + u, lab


def run_lloyd(X0, Q, phi, dA, steps: int, gain: float = 1.0, smax: float | None = None):
    X = np.array(X0, float); H = [coverage_cost(X, Q, phi, dA)]; traj = [X.copy()]
    for _ in range(steps):
        X, _ = lloyd_step(X, Q, phi, gain, smax)
        H.append(coverage_cost(X, Q, phi, dA)); traj.append(X.copy())
    return np.array(traj), np.array(H)
