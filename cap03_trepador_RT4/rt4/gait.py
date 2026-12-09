"""Marcha trepadora por apoyos: una extremidad en vuelo a la vez, tres (o cuatro) ancladas.

Ciclo (con orden de patas `order`):
  para cada pata i del orden:  desanclar -> trayectoria de vuelo en arco -> anclar en p_i + paso
  luego:                       traslación del cuerpo `paso` con las 4 patas ancladas.
Cada cuadro devuelto es un dict con: fase, pata en vuelo, T_WB, anclajes (None = pata libre),
q (4x6), 'salto' (máx. cambio articular respecto del cuadro anterior [rad]) y 'ok'
(alcanzable dentro de límites Y continuo: salto <= umbral_salto, es decir, sin cambio de rama de la IK).
"""
from __future__ import annotations
import numpy as np
from .transforms import hom


def swing_path(p0, p1, n=12, lift=0.10):
    """Arco suave de p0 a p1 separándose de la pared (hacia -z_W) hasta `lift` metros."""
    s = np.linspace(0.0, 1.0, n)
    s_smooth = 3 * s ** 2 - 2 * s ** 3                      # interpolación cúbica (v=0 en extremos)
    pts = p0[None, :] + (p1 - p0)[None, :] * s_smooth[:, None]
    pts[:, 2] -= lift * np.sin(np.pi * s)
    return pts


def crawl_cycle(robot, T_WB0, anchors0, step, order=(0, 1, 2, 3), n_swing=10, lift=0.10, umbral_salto=0.5):
    step = np.asarray(step, dtype=float)
    frames = []
    T_WB = T_WB0.copy()
    anchors = [a.copy() for a in anchors0]
    q_prev, _ = robot.stance_ik(T_WB, anchors)

    def push(fase, swing, T_WB, anchors, q, ok):
        # continuidad: un salto articular grande entre cuadros indica cambio de rama de la IK (no es una marcha válida)
        salto = 0.0 if not frames else float(np.abs(np.arctan2(np.sin(q - frames[-1]["q"]), np.cos(q - frames[-1]["q"]))).max())
        ok = bool(ok and salto <= umbral_salto)
        frames.append(dict(fase=fase, swing=swing, salto=salto, T_WB=T_WB.copy(),
                           anchors=[None if a is None else a.copy() for a in anchors],
                           q=q.copy(), ok=ok))

    push("inicio", None, T_WB, anchors, q_prev, True)
    for i in order:
        p0 = anchors[i][:3, 3].copy()
        p1 = p0 + step
        for p in swing_path(p0, p1, n_swing, lift):
            tmp = [a.copy() if j != i else None for j, a in enumerate(anchors)]
            T_tool = hom(anchors[i][:3, :3], p)
            q, ok = robot.stance_ik(T_WB, tmp, q_ref=q_prev)
            sols = robot.limb_ik_world(T_WB, i, T_tool)
            if sols:
                q[i] = min(sols, key=lambda s: np.linalg.norm(s - q_prev[i]))
            else:
                ok = False
            q_prev = q
            push(f"vuelo pata {i}", i, T_WB, tmp, q, ok)
        anchors[i] = hom(anchors[i][:3, :3], p1)
        q, ok = robot.stance_ik(T_WB, anchors, q_ref=q_prev)
        q_prev = q
        push(f"apoyo pata {i}", None, T_WB, anchors, q, ok)

    # traslación del cuerpo con 4 apoyos (cadena cerrada completa)
    for s in np.linspace(0, 1, n_swing + 1)[1:]:
        T_b = T_WB.copy()
        T_b[:3, 3] += s * step
        q, ok = robot.stance_ik(T_b, anchors, q_ref=q_prev)
        q_prev = q
        push("avance del cuerpo", None, T_b, anchors, q, ok)
    return frames
