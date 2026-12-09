"""Marcha por agarres alternos (extremo sobre extremo) sobre la red cúbica.

Un PASO mueve el extremo libre desde su puerto actual hasta un puerto destino mientras el otro extremo
permanece anclado (es la base). Al terminar, el extremo libre se acopla y se ALTERNA el agarre:
el recién acoplado pasa a ser la base (`IW7.swap_base`) y el anterior queda libre para el siguiente paso.

Arco de vuelo "de compás" (marco 0, z0 = normal de la superficie donde está anclada la base):
el extremo libre PIVOTA alrededor del eje z0 del extremo anclado, a un radio casi constante, de modo que
|SW| no cambia mucho y el brazo no tiene que plegarse sobre sí mismo (pasar justo por encima de la base
obligaría a |SW| ~ 0,5 m y a una muñeca fuera de límites).  En coordenadas cilíndricas (rho, theta, z):

    theta(s) = theta0 + dtheta * g(s)       rho(s) = rho0 + (rho1 - rho0) * g(s)
    z(s)     = z0 + (z1 - z0) * g(s) + h * sin(pi s)         g(s) = 3 s² - 2 s³,  s en [0, 1]
    R(s)     = exp( g(s) log(R1 R0^T) ) R0

con dtheta = ±(theta1 - theta0) mod 2pi (se prueban los dos sentidos de giro). Para cada arco se calcula el
camino articular mediante programación dinámica sobre el ángulo de brazo (`plan_joint_path`).
"""
from __future__ import annotations
import numpy as np
from .transforms import inv_hom, hom, slerp_R, wrap
from .lattice import Port


def smooth(s):
    return 3 * s ** 2 - 2 * s ** 3


def swing_poses(T_start, T_goal, sweep=+1, lift=0.35, n=14):
    """Poses (4x4, marco 0) del extremo libre a lo largo del arco de compás alrededor del eje z0."""
    p0, p1 = T_start[:3, 3], T_goal[:3, 3]
    th0, th1 = np.arctan2(p0[1], p0[0]), np.arctan2(p1[1], p1[0])
    dth = (th1 - th0) % (2 * np.pi) if sweep > 0 else -((th0 - th1) % (2 * np.pi))
    if abs(dth) > 2 * np.pi - 1e-3 or abs(dth) < 1e-3:
        dth = 0.0
    r0, r1 = np.hypot(*p0[:2]), np.hypot(*p1[:2])
    out = []
    for s in np.linspace(0.0, 1.0, n):
        g = smooth(s)
        th, r = th0 + dth * g, r0 + (r1 - r0) * g
        z = p0[2] + (p1[2] - p0[2]) * g + lift * np.sin(np.pi * s)
        out.append(hom(slerp_R(T_start[:3, :3], T_goal[:3, :3], g), [r * np.cos(th), r * np.sin(th), z]))
    return out


def default_score(arm, mu=2.0):
    """Costo de elección entre soluciones: continuidad en q y margen a los límites articulares."""
    return lambda q, q_ref: np.linalg.norm(q - q_ref) - mu * arm.limit_margin(q)   # sin wrap: las articulaciones no dan vueltas completas


def track(robot, T_W0, poses, q0, psi0=None, score=None, ref=None):
    """Sigue una lista de poses (marco 0) con IK analítica continua. Devuelve lista de (q, psi, ok)."""
    arm = robot.arm
    score = score or default_score(arm)
    q_prev, psi_prev = np.asarray(q0, float), (arm.arm_angle(q0, ref) if psi0 is None else psi0)
    out = []
    for T in poses:
        q, psi = arm.ik_best(T, q_prev, psi_prev, score=score, ref=ref)
        if q is None:
            out.append((q_prev, psi_prev, False))
            continue
        q_prev, psi_prev = q, psi
        out.append((q, psi, True))
    return out


def plan_joint_path(robot, T_W0, poses, q0, ref=None, n_psi=48, max_jump=np.deg2rad(35), margin_pow=2.0,
                    check_collision=True):
    """Planificación global sobre el ángulo de brazo (programación dinámica / Viterbi).

    Para cada pose del arco se enumeran todas las soluciones válidas de la IK (barrido de psi x 8 ramas) y se
    busca la secuencia que (i) nunca salta más de `max_jump` en ninguna articulación entre cuadros consecutivos
    (continuidad física: no se puede pasar de una rama a otra), (ii) no colisiona con la estructura y
    (iii) minimiza  Σ (1 - margen)^margin_pow  (se mantiene lejos de los topes articulares).
    El primer cuadro es la configuración actual `q0`. Devuelve lista de (q, psi, ok).
    """
    arm = robot.arm
    cands = [[(arm.arm_angle(q0, ref), np.asarray(q0, float))]]
    for T in poses[1:]:
        c = []
        for psi, q in arm.ik_sweep(T, n_psi, True, ref):
            if check_collision and robot.arm_clearance(T_W0, q) <= 0:
                continue
            c.append((psi, q))
        cands.append(c)
    if any(len(c) == 0 for c in cands):
        return [(np.asarray(q0, float), arm.arm_angle(q0, ref), False)] * len(poses)
    Q = [np.array([q for _, q in c]) for c in cands]
    node = [(1.0 - np.min(1.0 - np.abs(q) / arm.p.q_lim, axis=1)) ** margin_pow for q in Q]
    cost, back = [node[0]], []
    for t in range(1, len(Q)):
        D = np.abs(Q[t - 1][:, None, :] - Q[t][None, :, :])
        ok = D.max(axis=2) <= max_jump
        e = np.where(ok, cost[-1][:, None] + 0.1 * np.sum(D ** 2, axis=2), np.inf)
        j = np.argmin(e, axis=0)
        cost.append(e[j, np.arange(e.shape[1])] + node[t])
        back.append(j)
    if not np.isfinite(cost[-1].min()):
        return [(np.asarray(q0, float), arm.arm_angle(q0, ref), False)] * len(poses)
    idx = [int(np.argmin(cost[-1]))]
    for t in range(len(Q) - 2, -1, -1):
        idx.append(int(back[t][idx[-1]]))
    idx = idx[::-1]
    return [(Q[t][i], cands[t][i][0], True) for t, i in enumerate(idx)]


def step(robot, T_W0, q, goal: Port, n=14, lifts=(0.35, 0.60), start_port: Port = None, sweeps=(+1, -1),
         k_candidates=(0, 1, 2, 3), good_margin=0.15):
    """Un paso: el extremo libre va a `goal`.

    Se exploran, en este orden, la altura del arco (`lifts`), el giro de acoplamiento k (4 opciones, por la
    simetría cuádruple del puerto) y el sentido del pivoteo; se elige la combinación factible con mayor margen
    articular mínimo (o la primera con margen >= `good_margin`, para limitar el costo de cálculo).
    Devuelve dict con: frames (lista de dicts q, psi, ok, clearance, tool), k, sweep, lift, q_end,
    T_W0_new, q_new, ok, margin.
    """
    lat, arm = robot.lat, robot.arm
    T_tool0 = arm.fk(q)
    best, done = None, False
    for lift in lifts:
        for k in k_candidates:
            T_goal = inv_hom(T_W0) @ lat.port_pose(goal, k)
            for sw in sweeps:
                poses = swing_poses(T_tool0, T_goal, sw, lift, n)
                res = plan_joint_path(robot, T_W0, poses, q)
                oks = [r[2] for r in res]
                clr = [robot.arm_clearance(T_W0, r[0]) if r[2] else -1.0 for r in res]
                feasible = all(oks) and min(clr) > 0
                mg = min(arm.limit_margin(r[0]) for r in res) if all(oks) else -1.0
                cand = dict(k=k, sweep=sw, lift=lift, res=res, poses=poses, clear=clr, ok=feasible, margin=mg)
                if best is None or (cand["ok"], cand["margin"]) > (best["ok"], best["margin"]):
                    best = cand
                if feasible and mg >= good_margin:
                    done = True
                    break
            if done:
                break
        if done:
            break
    q_end = best["res"][-1][0]
    T_W0_new, q_new = robot.swap_base(T_W0, q_end)
    frames = [dict(q=r[0], psi=r[1], ok=r[2], T_W0=T_W0, clearance=c, tool=T_W0 @ P)
              for r, c, P in zip(best["res"], best["clear"], best["poses"])]
    return dict(frames=frames, k=best["k"], sweep=best["sweep"], lift=best["lift"], q_end=q_end,
                T_W0_new=T_W0_new, q_new=q_new, ok=best["ok"], margin=best["margin"])


def walk(robot, T_W0, q, base_port: Port, tool_port: Port, footfalls, n=14, lifts=(0.35, 0.60)):
    """Marcha completa.

    El extremo base está anclado en `base_port` y el libre está acoplado en `tool_port` (el pie trasero).
    `footfalls` es la lista de puertos donde el pie libre se apoya sucesivamente. Tras cada paso se alterna
    el agarre: el pie recién apoyado es la base y el pie que estaba anclado pasa a ser el libre.
    Devuelve (pasos, estado_final).
    """
    steps = []
    for goal in footfalls:
        s = step(robot, T_W0, q, goal, n=n, lifts=lifts, start_port=tool_port)
        s.update({"from": tool_port, "to": goal, "anchor": base_port})
        steps.append(s)
        T_W0, q = s["T_W0_new"], s["q_new"]
        base_port, tool_port = goal, base_port
        if not s["ok"]:
            break
    return steps, dict(T_W0=T_W0, q=q, base_port=base_port, tool_port=tool_port)
