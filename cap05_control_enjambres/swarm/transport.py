"""Transporte cooperativo de un objeto grande: cuántos robots hacen falta y qué tiempo se tarda."""
from __future__ import annotations
import numpy as np

__all__ = ["skew", "grasp_matrix", "wrench_rank", "min_norm_forces", "transport_time", "max_accel", "required_force", "robots_needed"]


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def grasp_matrix(points, center):
    """G (6 x 3k): fuerzas puntuales de los robots sobre el objeto -> fuerza y momento respecto de `center`."""
    c = np.asarray(center, float)
    return np.hstack([np.vstack([np.eye(3), skew(np.asarray(p, float) - c)]) for p in points])


def wrench_rank(G, tol=1e-9) -> int:
    return int(np.linalg.matrix_rank(G, tol=tol))


def min_norm_forces(G, w):
    """Reparto de mínima norma de la carga w (fuerza y momento requeridos sobre el objeto)."""
    return np.linalg.pinv(G) @ np.asarray(w, float)


def max_accel(m: float, k: int, f_max: float) -> float:
    """Aceleración lineal máxima del objeto con k robots que empujan con f_max cada uno (alineados)."""
    return k * f_max / m


def transport_time(m: float, k: int, f_max: float, dist: float, v_max: float | None = None) -> float:
    """Tiempo (s) de un traslado rest-to-rest de longitud `dist`: acelera la mitad y frena la otra mitad con la fuerza
    disponible; si se da v_max (velocidad de marcha), el tiempo no puede ser menor que dist / v_max."""
    t = 2.0 * np.sqrt(dist / max_accel(m, k, f_max))
    return max(t, dist / v_max) if v_max else t


def required_force(m: float, v: float, t_cycle: float) -> float:
    """Fuerza (N) para llevar el objeto del reposo a la velocidad de marcha v en un ciclo de marcha."""
    return m * v / t_cycle


def robots_needed(m: float, v: float, t_cycle: float, f_max: float, k_rank: int = 3) -> int:
    """Robots mínimos: los de la fuerza (ceil) y, como mínimo, los que dan rango 6 a la matriz de agarre."""
    return max(k_rank, int(np.ceil(required_force(m, v, t_cycle) / f_max)))
