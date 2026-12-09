"""Marcha por anclajes: una pata en vuelo a la vez, dos (o tres) ancladas.

Ciclo (con orden de patas `order`):
  para cada pata i del orden:  soltar garra -> vuelo en arco (se separa de la superficie hacia +n)
                               -> cerrar garra en p_i + paso
  luego:                       traslación del cuerpo `paso` con las 3 patas ancladas.
Cada cuadro devuelto es un dict con: fase, pata en vuelo, T_WB, anclajes (None = pata libre),
q (3x3) y 'ok' (cinemática alcanzable dentro de límites y de conos de garra).
"""
from __future__ import annotations
import numpy as np
from .contacts import Anchor


def swing_path(p0, p1, n=12, lift=0.12, up=(0.0, 0.0, 1.0)):
    """Arco suave de p0 a p1 que se aleja de la superficie (hacia +n) hasta `lift` metros."""
    s = np.linspace(0.0, 1.0, n)
    s_smooth = 3 * s ** 2 - 2 * s ** 3                      # interpolación cúbica (v = 0 en extremos)
    pts = p0[None, :] + (p1 - p0)[None, :] * s_smooth[:, None]
    pts += lift * np.sin(np.pi * s)[:, None] * np.asarray(up, float)[None, :]
    return pts


def crawl_cycle(robot, T_WB0, anchors0, step, order=(0, 1, 2), n_swing=10, lift=0.12):
    step = np.asarray(step, dtype=float)
    frames = []
    T_WB = T_WB0.copy()
    anchors = [a.copy() for a in anchors0]
    q_prev, _ = robot.stance_ik(T_WB, anchors)

    def push(fase, swing, T_WB, anchors, q, ok):
        frames.append(dict(fase=fase, swing=swing, T_WB=T_WB.copy(),
                           anchors=[None if a is None else a.copy() for a in anchors],
                           q=q.copy(), ok=ok))

    push("inicio", None, T_WB, anchors, q_prev, True)
    for i in order:
        p0 = anchors[i].p.copy()
        p1 = p0 + step
        n_i = anchors[i].n
        for p in swing_path(p0, p1, n_swing, lift, n_i):
            tmp = [a.copy() if j != i else None for j, a in enumerate(anchors)]
            q, ok = robot.stance_ik(T_WB, tmp, q_ref=q_prev)
            # pata en vuelo: sólo límites articulares (el cono se exige al cerrar la garra)
            sols = robot.leg_ik_world(T_WB, i, p)
            if sols:
                q[i] = min(sols, key=lambda s: np.linalg.norm(s - q_prev[i]))
            else:
                ok = False
            q_prev = q
            push(f"vuelo pata {i}", i, T_WB, tmp, q, ok)
        anchors[i] = Anchor(p1, n_i)
        q, ok = robot.stance_ik(T_WB, anchors, q_ref=q_prev)
        q_prev = q
        push(f"anclaje pata {i}", None, T_WB, anchors, q, ok)

    # traslación del cuerpo con 3 anclajes (cadena cerrada completa)
    for s in np.linspace(0, 1, n_swing + 1)[1:]:
        T_b = T_WB.copy()
        T_b[:3, 3] += s * step
        q, ok = robot.stance_ik(T_b, anchors, q_ref=q_prev)
        q_prev = q
        push("avance del cuerpo", None, T_b, anchors, q, ok)
    return frames


def max_step(robot, T_WB0, anchors0, direction, order=(0, 1, 2), hi=1.0, tol=1e-3, **kw):
    """Paso máximo alcanzable en una dirección (búsqueda binaria sobre crawl_cycle)."""
    d = np.asarray(direction, float); d = d / np.linalg.norm(d)
    lo = 0.0
    if not all(f["ok"] for f in crawl_cycle(robot, T_WB0, anchors0, lo * d + 1e-9 * d, order, **kw)):
        return 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if all(f["ok"] for f in crawl_cycle(robot, T_WB0, anchors0, mid * d, order, **kw)):
            lo = mid
        else:
            hi = mid
    return lo
