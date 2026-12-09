"""Grafos de comunicación del enjambre: adyacencia, Laplaciano, conectividad algebraica, topologías típicas."""
from __future__ import annotations
import numpy as np

__all__ = ["adjacency_disc", "laplacian", "lambda2", "lambda_max", "is_connected", "ring", "line", "grid", "complete",
           "knn", "metropolis", "components"]


def adjacency_disc(X, Rc: float) -> np.ndarray:
    """Grafo de disco: i y j se comunican si ||x_i - x_j|| <= Rc (alcance de radio)."""
    X = np.asarray(X, float)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    A = ((D <= Rc) & (D > 0)).astype(float)
    return A


def laplacian(A) -> np.ndarray:
    A = np.asarray(A, float)
    return np.diag(A.sum(axis=1)) - A


def lambda2(A) -> float:
    """Conectividad algebraica (segundo menor valor propio del Laplaciano): > 0 si y sólo si el grafo es conexo."""
    ev = np.linalg.eigvalsh(laplacian(A))
    return float(ev[1]) if len(ev) > 1 else 0.0


def lambda_max(A) -> float:
    return float(np.linalg.eigvalsh(laplacian(A))[-1])


def is_connected(A, tol: float = 1e-9) -> bool:
    return lambda2(A) > tol


def components(A):
    """Número de componentes conexas (multiplicidad del valor propio 0)."""
    ev = np.linalg.eigvalsh(laplacian(A))
    return int(np.sum(ev < 1e-9))


def ring(N: int) -> np.ndarray:
    A = np.zeros((N, N))
    for i in range(N):
        A[i, (i + 1) % N] = A[(i + 1) % N, i] = 1
    return A


def line(N: int) -> np.ndarray:
    A = np.zeros((N, N))
    for i in range(N - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    return A


def grid(m: int, n: int) -> np.ndarray:
    N = m * n; A = np.zeros((N, N))
    for r in range(m):
        for c in range(n):
            i = r * n + c
            if c + 1 < n: A[i, i + 1] = A[i + 1, i] = 1
            if r + 1 < m: A[i, i + n] = A[i + n, i] = 1
    return A


def complete(N: int) -> np.ndarray:
    return np.ones((N, N)) - np.eye(N)


def knn(X, k: int) -> np.ndarray:
    """Cada agente escucha a sus k vecinos más cercanos (grafo simetrizado)."""
    X = np.asarray(X, float); N = len(X)
    D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(N) * 1e9
    A = np.zeros((N, N))
    for i in range(N):
        for j in np.argsort(D[i])[:k]:
            A[i, j] = A[j, i] = 1
    return A


def metropolis(A) -> np.ndarray:
    """Pesos de Metropolis-Hastings: matriz estocástica doble, simétrica, sólo con información local (grados)."""
    A = np.asarray(A, float); d = A.sum(axis=1); N = len(A); W = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if A[i, j] > 0:
                W[i, j] = 1.0 / (1 + max(d[i], d[j]))
        W[i, i] = 1 - W[i].sum()
    return W
