"""Equilibrio y distribución de fuerzas de agarre en los anclajes (casi estático).

Incógnitas: para cada pata anclada i, la llave F_i = [fuerza; momento] que la pared ejerce sobre la
placa (marco mundo, aplicada en el origen de la herramienta). Equilibrio global del sistema:

    sum_i G_i F_i = w_req ,   G_i = [[I, 0], [skew(p_i), I]] ,   w_req = -[ M g ; p_cm x M g ]

Con k >= 2 patas ancladas hay 6k incógnitas y 6 ecuaciones (exceso de actuación, ver sec. 8).
Criterios de reparto:
  'minnorm'  minimiza sum ||F_i||^2                      (mínima fuerza de agarre)
  'torque'   minimiza sum ||tau_i||^2, tau_i = tau0_i - J_i^T F_i   (mínimo esfuerzo de los motores)
Resolución exacta por KKT (sin dependencias externas); los límites de contacto se verifican a posteriori.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .transforms import skew
from .limb_dynamics import LimbDynamics


@dataclass
class ContactLimits:
    f_pull: float = 400.0      # tracción máxima hacia la pared (+z_W) [N]
    f_push: float = 400.0      # compresión máxima (−z_W) [N]
    f_shear: float = 250.0     # fuerza tangencial máxima por eje [N]
    m_max: float = 60.0        # momento máximo por eje [N m]
    tau_max: float = 40.0      # par máximo de cada motor [N m]


def grasp_map(p):
    G = np.eye(6)
    G[3:, :3] = skew(p)
    return G


def system_com_and_mass(robot, dyn, T_WB, q):
    m_tot = robot.body.mass
    c = robot.body.mass * T_WB[:3, 3]
    for i in range(4):
        T_WM = T_WB @ robot.T_B_M[i]
        for L, ci in zip(dyn.links, dyn.com_points(q[i])):
            c = c + L.m * (T_WM @ np.append(ci, 1.0))[:3]
            m_tot += L.m
    return m_tot, c / m_tot


def distribute_forces(robot, T_WB, q, anchored, g_vec=(0.0, -9.81, 0.0), metodo="torque",
                      limits: ContactLimits | None = None, dyn: LimbDynamics | None = None, w_extra=None):
    """Devuelve dict con F (k x 6, mundo), tau (4 x 6), cumple_limites y residuos."""
    limits = limits or ContactLimits()
    g = np.asarray(g_vec, float)
    dyn = dyn or LimbDynamics(robot.limbs[0])
    m_tot, p_cm = system_com_and_mass(robot, dyn, T_WB, q)
    w_req = -np.concatenate([m_tot * g, np.cross(p_cm, m_tot * g)])
    if w_extra is not None:
        w_req = w_req + np.asarray(w_extra, float)

    tau0, Jw, Gs = {}, {}, []
    for i in range(4):
        T_WM = T_WB @ robot.T_B_M[i]
        R = T_WM[:3, :3]
        tau0[i] = dyn.gravity_torque(q[i], R.T @ g)
        if i in anchored:
            J = robot.limbs[i].jacobian(q[i])
            Jw[i] = np.block([[R, np.zeros((3, 3))], [np.zeros((3, 3)), R]]) @ J
            Gs.append(grasp_map((T_WM @ robot.limbs[i].fk(q[i]))[:3, 3]))
    k = len(anchored)
    if k == 0:
        raise ValueError("se necesita al menos un anclaje")
    G = np.hstack(Gs)
    if metodo == "minnorm":
        x = G.T @ np.linalg.lstsq(G @ G.T, w_req, rcond=None)[0]
    else:
        A = np.zeros((6 * k, 6 * k)); b = np.zeros(6 * k)
        for a, i in enumerate(anchored):
            A[6 * a:6 * a + 6, 6 * a:6 * a + 6] = Jw[i].T
            b[6 * a:6 * a + 6] = tau0[i]
        H = A.T @ A + 1e-9 * np.eye(6 * k)
        KKT = np.block([[H, G.T], [G, np.zeros((6, 6))]])
        rhs = np.concatenate([A.T @ b, w_req])
        x = np.linalg.lstsq(KKT, rhs, rcond=None)[0][:6 * k]
    F = x.reshape(k, 6)
    tau = np.array([tau0[i] for i in range(4)])
    for a, i in enumerate(anchored):
        tau[i] = tau0[i] - Jw[i].T @ F[a]
    ok_c = bool(np.all(F[:, 2] <= limits.f_pull) and np.all(F[:, 2] >= -limits.f_push)
                and np.all(np.abs(F[:, :2]) <= limits.f_shear) and np.all(np.abs(F[:, 3:]) <= limits.m_max))
    return dict(F=F, tau=tau, anchored=list(anchored), m_tot=m_tot, p_cm=p_cm, w_req=w_req,
                residuo=float(np.linalg.norm(G @ x - w_req)), contacto_ok=ok_c,
                motores_ok=bool(np.all(np.abs(tau) <= limits.tau_max)), tau_max_usado=float(np.abs(tau).max()))


def body_balance_residual(robot, T_WB, q, res, g_vec=(0.0, -9.81, 0.0), dyn=None):
    """Comprobación independiente con Newton-Euler: equilibrio de fuerzas y momentos del CUERPO.

    Cada pata transmite al cuerpo la reacción -(f_1, n_1) obtenida de su dinámica inversa (incluida la
    llave de contacto si está anclada). Devuelve la norma del residuo de [fuerza; momento] sobre el cuerpo.
    """
    g = np.asarray(g_vec, float)
    dyn = dyn or LimbDynamics(robot.limbs[0])
    pb = T_WB[:3, 3]
    force = robot.body.mass * g                       # peso del cuerpo (aplicado en su CdM = origen)
    moment = np.zeros(3)
    for i in range(4):
        T_WM = T_WB @ robot.T_B_M[i]
        R = T_WM[:3, :3]
        W = np.zeros(6)
        if i in res["anchored"]:
            Fw = res["F"][res["anchored"].index(i)]
            W = np.concatenate([R.T @ Fw[:3], R.T @ Fw[3:]])          # llave en el marco de la pata
        _, f1, n1 = dyn.inverse_dynamics(q[i], None, None, -(R.T @ g), W, return_base=True)
        f_w, n_w = R @ f1, R @ n1
        force += -f_w
        moment += -n_w + np.cross(T_WM[:3, 3] - pb, -f_w)
    return float(np.linalg.norm(np.concatenate([force, moment])))
