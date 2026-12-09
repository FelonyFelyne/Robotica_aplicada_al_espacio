"""Cinemática inversa numérica por mínimos cuadrados amortiguados (DLS) para la pata 3R.

Iteración:   e = p_des - foot(q);   dq = J^T (J J^T + lam^2 I)^-1 e;   q <- clip(q + dq, q_min, q_max)

Amortiguación adaptativa (Nakamura-Hanafusa): lam^2 = lam_max^2 (1 - (w/w0)^2) si w < w0, y 0 en otro caso,
con w = |det J| la manipulabilidad. Lejos de singularidades el método es Newton puro (convergencia cuadrática);
cerca de ellas, o si el objetivo es inalcanzable, converge a la mejor aproximación sin explotar.
"""
from __future__ import annotations
import numpy as np


def ik_dls(leg, p_des, q0, lam_max: float = 0.05, w0: float = 0.02, tol: float = 1e-10,
           max_iter: int = 200, clip: bool = True, max_step: float = 0.5):
    """Devuelve (q, info) con info = dict(iter, error, convergio, historial).

    Un paso se acepta sólo si reduce el error; si no, se aumenta la amortiguación adicional (estilo
    Levenberg-Marquardt) y se repite. Así el método no oscila cuando el objetivo es inalcanzable."""
    p_des = np.asarray(p_des, float)
    q = np.array(q0, float).copy()
    err = float(np.linalg.norm(p_des - leg.foot(q)))
    hist = [err]
    extra = 0.0
    for it in range(max_iter):
        if err < tol:
            return q, dict(iter=it, error=err, convergio=True, historial=hist)
        e = p_des - leg.foot(q)
        J = leg.jacobian(q)
        w = abs(np.linalg.det(J))
        lam2 = lam_max ** 2 * (1 - (w / w0) ** 2) if w < w0 else 0.0
        improved = False
        for _ in range(30):
            dq = J.T @ np.linalg.solve(J @ J.T + (lam2 + extra) * np.eye(3) + 1e-18 * np.eye(3), e)
            nd = np.linalg.norm(dq)
            if nd > max_step:
                dq *= max_step / nd
            qn = q + dq
            if clip:
                qn = np.clip(qn, leg.p.q_min, leg.p.q_max)
            en = float(np.linalg.norm(p_des - leg.foot(qn)))
            if en < err:
                q, err, improved = qn, en, True
                extra = extra / 3.0 if extra > 1e-10 else 0.0
                break
            extra = max(extra * 4.0, 1e-4)
        hist.append(err)
        if not improved:                       # mínimo (o mejor aproximación) alcanzado
            break
    return q, dict(iter=it + 1, error=err, convergio=err < tol, historial=hist)


def ik_dls_multistart(leg, p_des, seeds, **kw):
    """Prueba varias semillas y devuelve las soluciones distintas encontradas (ramas)."""
    sols = []
    for q0 in seeds:
        q, info = ik_dls(leg, p_des, q0, **kw)
        if info["convergio"] and not any(np.linalg.norm(q - s) < 1e-6 for s in sols):
            sols.append(q)
    return sols
