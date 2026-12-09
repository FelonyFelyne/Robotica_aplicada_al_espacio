"""Asignación de tareas: óptimo centralizado (Húngaro) frente a subasta distribuida de Bertsekas."""
from __future__ import annotations
import numpy as np

__all__ = ["cost_matrix", "hungarian", "auction", "pad_square", "total_cost"]


def cost_matrix(X, sites):
    """Coste = distancia en línea recta (m) de cada robot a cada sitio."""
    X = np.asarray(X, float); S = np.asarray(sites, float)
    return np.linalg.norm(X[:, None, :] - S[None, :, :], axis=2)


def pad_square(C, fill: float = 0.0):
    """Rellena con tareas (o robots) ficticios de coste `fill` hasta una matriz cuadrada."""
    n, m = C.shape; k = max(n, m)
    P = np.full((k, k), fill, float); P[:n, :m] = C
    return P


def total_cost(C, assign):
    return float(sum(C[i, j] for i, j in enumerate(assign) if j >= 0 and j < C.shape[1] and i < C.shape[0]))


def hungarian(C):
    """Asignación óptima (mínima suma de costes). Devuelve vector robot -> tarea (-1 = sin tarea)."""
    from scipy.optimize import linear_sum_assignment
    P = pad_square(C)
    r, c = linear_sum_assignment(P)
    a = -np.ones(C.shape[0], int)
    for i, j in zip(r, c):
        if i < C.shape[0] and j < C.shape[1]:
            a[i] = j
    return a


def auction(C, eps: float = 0.01, max_iter: int = 200000):
    """Subasta (Bertsekas): cada robot sin tarea puja por la que más le conviene (beneficio = -coste - precio)
    subiendo su precio en (mejor - segunda mejor + eps). Sólo se intercambian pujas y precios.
    Garantía: coste total <= óptimo + n*eps.  Devuelve (asignación, precios, rondas de puja)."""
    P = pad_square(C); n = len(P)
    price = np.zeros(n); owner = -np.ones(n, int); assign = -np.ones(n, int); it = 0
    while np.any(assign < 0) and it < max_iter:
        for i in np.where(assign < 0)[0]:
            v = -P[i] - price
            j = int(np.argmax(v)); best = v[j]
            v2 = v.copy(); v2[j] = -np.inf
            second = np.max(v2) if n > 1 else best
            price[j] += best - second + eps
            if owner[j] >= 0:
                assign[owner[j]] = -1
            owner[j] = i; assign[i] = j; it += 1
    a = np.array([assign[i] if assign[i] < C.shape[1] else -1 for i in range(C.shape[0])])
    return a, price, it
