"""Recoger y colocar cubos: orientaciones de agarre, alcanzabilidad y ciclo de ensamblaje.

El cubo se sujeta por el centro de una cara con la placa de agarre libre: el centro del cubo queda a
l/2 de la placa a lo largo de z7. Como el cubo es simétrico, hay 24 formas equivalentes de sujetarlo
(6 caras x 4 giros = grupo de rotaciones del cubo, `cube_rotations()`): la pose final del cubo es la
misma, pero la herramienta llega con otra orientación, y alguna de ellas puede ser alcanzable aunque
otra no.
"""
from __future__ import annotations
import numpy as np
from .transforms import hom, inv_hom, cube_rotations, slerp_R
from .gait import smooth, plan_joint_path
from .lattice import Port


def grasp_poses(cell, pitch):
    """Las 24 poses (mundo) de la herramienta que sujetan un cubo situado en la celda `cell`."""
    c = (np.asarray(cell, float) + 0.5) * pitch
    return [hom(R, c - 0.5 * pitch * R[:, 2]) for R in cube_rotations()]


def grasp_options(robot, T_W0, cell, n_psi=36, exclude_cell=True):
    """Para cada una de las 24 orientaciones: nº de soluciones válidas sin colisión y mejor margen articular."""
    lat, arm = robot.lat, robot.arm
    out = []
    for g, Tw in enumerate(grasp_poses(cell, lat.pitch)):
        T = inv_hom(T_W0) @ Tw
        n_ok, best = 0, 0.0
        for psi, q in arm.ik_sweep(T, n_psi):
            if lat.clearance(robot.link_points(T_W0, q), exclude=(cell,) if exclude_cell else ()) - 0.08 > 0:
                n_ok += 1
                best = max(best, arm.limit_margin(q))
        out.append(dict(g=g, n=n_ok, margin=best, T=Tw))
    return out


def reach_map(robot, T_W0, cells, n_psi=24):
    """Para cada celda candidata: cuántas de las 24 orientaciones de agarre son alcanzables (0 = inalcanzable)."""
    return {c: sum(1 for o in grasp_options(robot, T_W0, c, n_psi) if o["n"] > 0) for c in cells}


def transfer_poses(T_start, T_goal, lift=0.30, n=12, up=(0, 0, 1)):
    """Arco simple (recta + elevación + slerp) entre dos poses en el marco 0, para llevar el cubo."""
    p0, p1, u = T_start[:3, 3], T_goal[:3, 3], np.asarray(up, float)
    return [hom(slerp_R(T_start[:3, :3], T_goal[:3, :3], smooth(s)),
                p0 + (p1 - p0) * smooth(s) + lift * np.sin(np.pi * s) * u) for s in np.linspace(0, 1, n)]


def pick_and_place(robot, T_W0, q, depot_cell, site_cell, n=12, n_psi=36, n_try=8):
    """Ciclo de ensamblaje con el extremo base anclado: ir al depósito, sujetar, transportar y colocar.

    Para cada tramo se prueban, en orden de margen articular, las `n_try` mejores de las 24 orientaciones de
    agarre y se conserva la primera para la que existe un camino articular continuo y sin colisión
    (programación dinámica sobre el ángulo de brazo). Devuelve dict con los tramos, las orientaciones elegidas y ok.
    """
    arm = robot.arm
    T0 = arm.fk(q)
    rank = lambda cell: sorted((o for o in grasp_options(robot, T_W0, cell, n_psi) if o["n"] > 0),
                               key=lambda o: -o["margin"])[:n_try]
    pick = seg1 = None
    for o in rank(depot_cell):
        poses = transfer_poses(T0, inv_hom(T_W0) @ o["T"], 0.25, n)
        seg = plan_joint_path(robot, T_W0, poses, q)
        if all(r[2] for r in seg):
            pick, seg1, poses1 = o, seg, poses
            break
    if pick is None:
        return dict(ok=False, stage="pick")
    Tp = inv_hom(T_W0) @ pick["T"]
    for o in rank(site_cell):
        poses = transfer_poses(Tp, inv_hom(T_W0) @ o["T"], 0.35, n)
        seg = plan_joint_path(robot, T_W0, poses, seg1[-1][0])
        if all(r[2] for r in seg):
            return dict(ok=True, pick=pick, place=o, approach=seg1, carry=seg,
                        q_pick=seg1[-1][0], q_place=seg[-1][0],
                        poses=dict(approach=poses1, carry=poses))
    return dict(ok=False, stage="place", pick=pick, approach=seg1)
