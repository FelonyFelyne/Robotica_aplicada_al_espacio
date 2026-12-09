"""Topología del RT-3: grafo cinemático, fórmula de Grübler y movilidad numérica.

Modos de la garra
-----------------
'S'    : rótula pasiva (3 giros libres, fuerza sí, momento no). Es el modelo de trabajo del capítulo.
'lock' : garra bloqueada (empotramiento): fija también la orientación del pie.

Fórmula de Grübler-Kutzbach (mecanismos espaciales):  M = 6 (N - 1 - J) + sum(f_i)
Lazos independientes (número ciclomático del grafo):    nu = J - N + 1
"""
from __future__ import annotations
import numpy as np
from .transforms import exp_so3, log_so3

__all__ = ["grubler", "mobility_formula", "kinematic_graph", "numeric_mobility"]


def grubler(N: int, J: int, sum_f: int) -> int:
    return 6 * (N - 1 - J) + sum_f


def mobility_formula(k: int, mode: str = "S") -> dict:
    """Movilidad del cuerpo + k patas ancladas (k >= 1). Cuerpos: asteroide, cuerpo y 3 eslabones por pata."""
    N = 2 + 3 * k
    J = 4 * k                                  # 3 de revolución + 1 contacto por pata
    f_contact = 3 if mode == "S" else 0
    sum_f = k * (3 + f_contact)
    return dict(k=k, modo=mode, N=N, J=J, sum_f=sum_f, M=grubler(N, J, sum_f), lazos=J - N + 1)


def kinematic_graph(anchored=(0, 1, 2)):
    """Nodos y aristas del grafo cinemático (para dibujar y contar lazos).
    Arista = (a, b, tipo, activa). Las patas libres no tienen la arista de contacto con el asteroide."""
    nodes = ["Asteroide", "Cuerpo"]
    edges = []
    for i in range(3):
        e1, e2, e3 = f"E1·{i + 1}", f"E2·{i + 1}", f"E3·{i + 1}"
        nodes += [e1, e2, e3]
        edges += [("Cuerpo", e1, "R", True), (e1, e2, "R", True), (e2, e3, "R", True),
                  (e3, "Asteroide", "S", i in anchored)]
    return nodes, edges


def _constraint(robot, T_WB, q, anchors, idx, mode, R_ref):
    r = []
    for i in idx:
        T = robot.foot_frame_world(T_WB, i, q[i])
        r.append(T[:3, 3] - anchors[i].p)
        if mode == "lock":
            r.append(log_so3(T[:3, :3] @ R_ref[i].T))
    return np.concatenate(r)


def _numjac(fun, x0, eps=1e-6):
    f0 = fun(x0)
    J = np.zeros((len(f0), len(x0)))
    for j in range(len(x0)):
        d = np.zeros(len(x0)); d[j] = eps
        J[:, j] = (fun(x0 + d) - fun(x0 - d)) / (2 * eps)
    return J


def numeric_mobility(robot, T_WB, q, anchors, idx, mode: str = "S", tol: float = 1e-7) -> dict:
    """Movilidad por rango del Jacobiano de las restricciones de contacto (verifica a Grübler).

    Variables: giro del cuerpo (v, w) y los 3k ángulos de las patas ancladas.
    M       = (6 + 3k) - rango(J_todas)               movilidad del mecanismo
    u       = 6 - rango(J_cuerpo)                     movimiento NO controlable con q bloqueado
    c       = M - u                                   grados de libertad controlables del cuerpo
    exceso  = 3k - c                                  actuación redundante
    """
    idx = list(idx)
    k = len(idx)
    R_ref = {i: robot.foot_frame_world(T_WB, i, q[i])[:3, :3].copy() for i in idx}

    def unpack(x):
        T = T_WB.copy()
        T[:3, 3] = T_WB[:3, 3] + x[:3]
        T[:3, :3] = exp_so3(x[3:6]) @ T_WB[:3, :3]
        qq = np.array(q, float).copy()
        for a, i in enumerate(idx):
            qq[i] = q[i] + x[6 + 3 * a: 9 + 3 * a]
        return T, qq

    def fun(x):
        T, qq = unpack(x)
        return _constraint(robot, T, qq, anchors, idx, mode, R_ref)

    x0 = np.zeros(6 + 3 * k)
    J = _numjac(fun, x0)
    rank = lambda A: int(np.sum(np.linalg.svd(A, compute_uv=False) > tol))
    M = (6 + 3 * k) - rank(J)
    u = 6 - rank(J[:, :6])
    c = M - u
    return dict(k=k, modo=mode, M=M, no_controlable=u, controlable=c, exceso=3 * k - c)
