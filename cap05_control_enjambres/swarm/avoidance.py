"""Evitación de colisiones por campos potenciales con giro (swirl) para romper simetrías, y navegación al objetivo."""
from __future__ import annotations
import numpy as np

__all__ = ["velocity_field", "saturate", "safety_filter", "go_to"]


def saturate(u, smax):
    nrm = np.linalg.norm(u, axis=1, keepdims=True)
    return u * np.minimum(1.0, smax / np.maximum(nrm, 1e-12))


def velocity_field(X, G, k_g: float = 0.15, d_safe: float = 2.5, k_r: float = 0.6, swirl: float = 0.5, d_cap: float = 0.3):
    """Velocidad deseada (m por ciclo) de cada agente: atracción al objetivo G_i + repulsión de los vecinos a menos de d_safe.

    La repulsión crece como 1/d - 1/d_safe (acotada por d_cap = distancia mínima de cálculo) y se le añade una
    componente tangencial (swirl) que evita los bloqueos entre agentes que se cruzan frente a frente."""
    N = len(X); U = k_g * (G - X)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            r = X[i] - X[j]; d = max(np.linalg.norm(r), d_cap)
            if d < d_safe:
                mag = k_r * (1.0 / d - 1.0 / d_safe)
                n = r / d; t = np.array([-n[1], n[0]])
                U[i] += mag * (n + swirl * t)
    return U


def safety_filter(X, U, d_min: float, fixed=None, iters: int = 20):
    """Filtro de seguridad (linealizado): si el paso previsto deja a dos agentes a menos de d_min, se elimina
    la parte de la velocidad relativa que los acerca (a mitades; sólo al que se mueve si el otro está parado)."""
    U = U.copy(); N = len(X)
    fixed = np.zeros(N, bool) if fixed is None else np.asarray(fixed)
    for _ in range(iters):
        changed = False
        for i in range(N):
            for j in range(i + 1, N):
                if fixed[i] and fixed[j]:
                    continue
                r = X[i] - X[j]; d = np.linalg.norm(r)
                if d < 1e-9:
                    continue
                n = r / d; vn = (U[i] - U[j]) @ n; need = d_min - d
                if vn < need - 1e-12 and d < d_min + 2 * np.max(np.linalg.norm(U, axis=1)) + 1e-9:
                    corr = need - vn
                    wi, wj = (0.0 if fixed[i] else 1.0), (0.0 if fixed[j] else 1.0); w = wi + wj
                    U[i] += corr * wi / w * n; U[j] -= corr * wj / w * n; changed = True
        if not changed:
            break
    return U


def go_to(X0, G, steps: int, smax: float = 0.3, active=None, d_hard: float | None = 2.5, d_soft: float = 5.0, **kw):
    """Simula `steps` ciclos hacia los objetivos G. `active`: máscara de agentes que se mueven (el resto son obstáculos).
    d_soft: radio de acción de la repulsión suave; d_hard: separación mínima garantizada por el filtro de seguridad."""
    X = np.array(X0, float); traj = [X.copy()]
    act = np.ones(len(X), bool) if active is None else np.asarray(active)
    for _ in range(steps):
        U = saturate(velocity_field(X, G, d_safe=d_soft, **kw), smax)
        U[~act] = 0
        if d_hard is not None:
            U = safety_filter(X, U, d_hard, fixed=~act)
            U = saturate(U, smax * 1.5)
        X = X + U; traj.append(X.copy())
    return np.array(traj)
