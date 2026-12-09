"""Anclajes y equilibrio de contacto (estática de los anclajes).

Un anclaje es un punto p de la superficie con su normal exterior n (sale del asteroide).
La garra se modela como una RÓTULA PASIVA (S): transmite fuerza pero no momento, y deja libre
la orientación de la pata; por eso la matriz de agarre sólo tiene columnas de fuerza.

Con las fuerzas f_i que los anclajes ejercen sobre el cuerpo, el equilibrio con una carga externa w es
        G f + w = 0,     G = [ I  I  I ... ;  [r_1]x  [r_2]x  [r_3]x ... ]     (r_i = a_i - p_b)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .transforms import skew

__all__ = ["Anchor", "grasp_matrix", "wrench_rank", "distribute_forces", "internal_basis", "cone_margin", "optimize_grip", "pyramid_margin"]


@dataclass
class Anchor:
    p: np.ndarray
    n: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    def __post_init__(self):
        self.p = np.asarray(self.p, float).copy()
        n = np.asarray(self.n, float)
        self.n = n / np.linalg.norm(n)

    def copy(self) -> "Anchor":
        return Anchor(self.p.copy(), self.n.copy())

    def moved(self, delta) -> "Anchor":
        return Anchor(self.p + np.asarray(delta, float), self.n.copy())


def grasp_matrix(p_b, anchors) -> np.ndarray:
    """G (6 x 3k): fuerzas de los anclajes -> fuerza y momento sobre el cuerpo (respecto de p_b)."""
    cols = []
    for a in anchors:
        if a is None:
            continue
        cols.append(np.vstack([np.eye(3), skew(a.p - np.asarray(p_b, float))]))
    return np.hstack(cols) if cols else np.zeros((6, 0))


def wrench_rank(G, tol: float = 1e-9) -> int:
    return int(np.linalg.matrix_rank(G, tol=tol)) if G.size else 0


def distribute_forces(G, w_ext) -> np.ndarray:
    """Reparto de mínima norma: G f = -w_ext. Devuelve f (3k,)."""
    return -np.linalg.pinv(G) @ np.asarray(w_ext, float)


def internal_basis(G, tol: float = 1e-9) -> np.ndarray:
    """Base del espacio nulo de G: fuerzas internas de agarre (no cambian el equilibrio)."""
    if G.size == 0:
        return np.zeros((0, 0))
    _, s, Vt = np.linalg.svd(G)
    r = int(np.sum(s > tol * max(s.max(), 1.0)))
    return Vt[r:].T


def cone_margin(f, n, mu: float, f_pull: float) -> float:
    """Margen de un anclaje con adherencia: positivo si la fuerza f (sobre el cuerpo) es admisible.

    Modelo simple de garra: tracción normal máxima f_pull y fricción de Coulomb con la carga normal
    efectiva (compresión + f_pull):  |f_t| <= mu (f_n + f_pull),  con  f_n = f . n  (positivo = empuja
    al cuerpo hacia fuera) y  f_n >= -f_pull  (la garra se despega si tira más de f_pull).
    """
    f = np.asarray(f, float); n = np.asarray(n, float)
    fn = float(f @ n)
    ft = float(np.linalg.norm(f - fn * n))
    return min(fn + f_pull, mu * (fn + f_pull) - ft)


def _tangent_basis(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


def optimize_grip(G, rhs, anchors, mu: float = 0.6, f_pull: float = 200.0):
    """Reparto de fuerzas de agarre que maximiza el margen de adherencia mínimo.

    Todas las soluciones de  G f = rhs  son  f = f_p + N λ  (f_p de mínima norma, N = fuerzas internas).
    Se resuelve el programa lineal  max s  sujeto a, para cada anclaje (con la fricción linealizada
    por una pirámide inscrita en el cono, mu' = mu/sqrt(2)):
        f_n + f_pull >= s ,   mu' (f_n + f_pull) -/+ f_t,k >= s  (k = 1, 2)
    Devuelve (f, margen_s, info). El margen se mide en newton."""
    from scipy.optimize import linprog
    anchors = [a for a in anchors if a is not None]
    k = len(anchors)
    fp = np.linalg.pinv(G) @ rhs
    Nb = internal_basis(G)
    nl = Nb.shape[1]
    mup = mu / np.sqrt(2.0)
    A_ub, b_ub = [], []
    for i, a in enumerate(anchors):
        t1, t2 = _tangent_basis(a.n)
        sel = np.zeros((3, 3 * k)); sel[:, 3 * i:3 * i + 3] = np.eye(3)
        fn_p, fn_N = a.n @ sel @ fp, a.n @ sel @ Nb
        row = np.concatenate([-fn_N, [1.0]]); A_ub.append(row); b_ub.append(f_pull + fn_p)
        for t in (t1, t2):
            ft_p, ft_N = t @ sel @ fp, t @ sel @ Nb
            for sgn in (+1, -1):
                row = np.concatenate([-(mup * fn_N) + sgn * ft_N, [1.0]])
                A_ub.append(row); b_ub.append(mup * (fn_p + f_pull) - sgn * ft_p)
    c = np.zeros(nl + 1); c[-1] = -1.0
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=[(None, None)] * (nl + 1), method="highs")
    lam = res.x[:nl] if res.success else np.zeros(nl)
    f = fp + Nb @ lam
    s = float(res.x[-1]) if res.success else float("nan")
    return f, s, dict(exito=bool(res.success), lam=lam, f_min_norma=fp)


def pyramid_margin(f, anchors, mu: float = 0.6, f_pull: float = 200.0) -> float:
    """Margen s (en N) con la misma definición linealizada que usa optimize_grip, para comparar repartos."""
    f = np.asarray(f, float).reshape(-1, 3)
    mup = mu / np.sqrt(2.0)
    m = []
    for fi, a in zip(f, [a for a in anchors if a is not None]):
        t1, t2 = _tangent_basis(a.n)
        fn = float(fi @ a.n)
        m.append(fn + f_pull)
        for t in (t1, t2):
            m.append(mup * (fn + f_pull) - abs(float(fi @ t)))
    return float(min(m))
