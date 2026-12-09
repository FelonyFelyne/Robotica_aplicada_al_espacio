"""Consenso y control de formación (tiempo discreto: un paso = un ciclo de marcha del RT-3)."""
from __future__ import annotations
import numpy as np
from .graphs import laplacian

__all__ = ["consensus_step", "run_consensus", "disagreement", "contraction_factor", "max_stable_eps",
           "formation_step", "run_formation", "drop_links"]


def max_stable_eps(A) -> float:
    """Ganancia máxima estable del consenso discreto  x <- x - eps L x :  eps < 2 / lambda_max(L)."""
    return 2.0 / float(np.linalg.eigvalsh(laplacian(A))[-1])


def contraction_factor(A, eps: float) -> float:
    """Factor de contracción por paso del desacuerdo: max_k |1 - eps lambda_k| sobre los modos no triviales."""
    ev = np.linalg.eigvalsh(laplacian(A))[1:]
    return float(np.max(np.abs(1 - eps * ev)))


def consensus_step(x, A, eps: float):
    return x - eps * laplacian(A) @ x


def drop_links(A, p: float, rng):
    """Fallo simétrico e independiente de cada enlace con probabilidad p en este ciclo."""
    if p <= 0:
        return A
    M = (rng.random(A.shape) > p).astype(float); M = np.triu(M, 1); M = M + M.T
    return A * M


def disagreement(x) -> float:
    x = np.asarray(x, float)
    return float(np.linalg.norm(x - x.mean(axis=0)))


def run_consensus(x0, A, eps: float, steps: int, p_fail: float = 0.0, rng=None):
    rng = rng or np.random.default_rng(0)
    x = np.array(x0, float); traj = [x.copy()]
    for _ in range(steps):
        x = consensus_step(x, drop_links(A, p_fail, rng), eps)
        traj.append(x.copy())
    return np.array(traj)


def formation_step(x, A, d, eps: float, smax: float | None = None, fixed=()):
    """Formación por desplazamientos:  u_i = -eps sum_j a_ij [(x_i - d_i) - (x_j - d_j)].
    Con d_i los desplazamientos deseados respecto del centro de la formación; los agentes de `fixed` (por ejemplo
    los anclados o los líderes) no se mueven. La velocidad se satura al paso máximo de marcha."""
    e = x - d
    u = -eps * laplacian(A) @ e
    if smax is not None:
        nrm = np.linalg.norm(u, axis=1, keepdims=True)
        u = u * np.minimum(1.0, smax / np.maximum(nrm, 1e-12))
    for i in fixed:
        u[i] = 0.0
    return x + u


def run_formation(x0, A, d, eps, steps, smax=None, fixed=()):
    x = np.array(x0, float); traj = [x.copy()]
    for _ in range(steps):
        x = formation_step(x, A, d, eps, smax, fixed); traj.append(x.copy())
    return np.array(traj)
