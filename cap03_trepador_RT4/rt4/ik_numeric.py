"""Cinemática inversa numérica por mínimos cuadrados amortiguados (Levenberg-Marquardt / DLS).

Iteración:   dq = J^T (J J^T + lam2 I)^-1 e ,   q <- clip(q + dq, q_min, q_max)
con e = pose_error(T_des, T(q)) = [dp; log(R_d R^T)] (marco base) y J el Jacobiano geométrico.

Amortiguamiento:
  'fijo'       lam2 = lam^2                      (robusto cerca de singularidades, convergencia lineal)
  'adaptativo' lam2 = 0.5 ||e||^2 + 1e-8         (Sugihara 2011: lam -> 0 al converger, convergencia casi cuadrática)
  'ninguno'    lam2 = 1e-12                      (pseudoinversa pura; inestable en singularidades)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .transforms import pose_error


@dataclass
class IKResult:
    q: np.ndarray
    converged: bool
    iterations: int
    error: float
    history: list = field(default_factory=list)


def ik_dls(limb, T_des, q0, modo="adaptativo", lam=0.05, tol=1e-8, max_iter=200,
           paso_max=0.5, usar_limites=True) -> IKResult:
    q = np.array(q0, dtype=float)
    hist = []
    for k in range(max_iter + 1):
        e = pose_error(T_des, limb.fk(q))
        err = float(np.linalg.norm(e))
        hist.append(err)
        if err < tol:
            return IKResult(q, True, k, err, hist)
        if k == max_iter:
            break
        J = limb.jacobian(q)
        if modo == "fijo":
            lam2 = lam ** 2
        elif modo == "adaptativo":
            lam2 = 0.5 * err ** 2 + 1e-8
        else:
            lam2 = 1e-12
        dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
        n = np.linalg.norm(dq)
        if n > paso_max:                                   # limitar el paso (región de confianza)
            dq *= paso_max / n
        q = q + dq
        if usar_limites:
            q = np.clip(q, limb.p.q_min, limb.p.q_max)
    return IKResult(q, False, max_iter, err, hist)


def velocidad_articular(J, xdot, lam=0.0):
    """q̇ = J^T (J J^T + lam^2 I)^-1 ẋ   (lam = 0: pseudoinversa de Moore-Penrose)."""
    if lam == 0.0:
        return np.linalg.pinv(J, rcond=1e-12) @ xdot
    return J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(J.shape[0]), xdot)
