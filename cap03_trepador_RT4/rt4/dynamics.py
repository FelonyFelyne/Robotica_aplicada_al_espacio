"""Base libre (microgravedad): conservación de momento y Jacobiano generalizado.

Modelo didáctico: cada extremidad = masas puntuales (ver LimbParams.point_masses);
cuerpo = sólido rígido con tensor de inercia en su centro de masa (origen del marco B).

Con momento total nulo:   [v_b; w_b] = - H_b^{-1} H_bm qdot          (velocidad de reacción de la base)
Jacobiano generalizado:   J*_i = J_m,i - J_b,i H_b^{-1} H_bm          (Umetani-Yoshida)
"""
from __future__ import annotations
import numpy as np
from .transforms import skew, exp_so3, hom


class FreeFloating:
    def __init__(self, robot):
        self.robot = robot

    # --------------------------------------------------------- cinemática de masas puntuales
    def _mass_points(self, T_WB, q):
        """Lista de (m, p_W, Jv_W) con Jv_W 3x24 (en coordenadas articulares de las 4 patas)."""
        R_WB = T_WB[:3, :3]
        out = []
        for i, limb in enumerate(self.robot.limbs):
            T_WM = T_WB @ self.robot.T_B_M[i]
            for (k, r_loc, m) in limb.p.point_masses:
                pt, Jl = limb.point_jacobian(q[i], k, r_loc)
                p_W = (T_WM @ np.append(pt, 1.0))[:3]
                J = np.zeros((3, 24))
                J[:, 6 * i:6 * i + 6] = T_WM[:3, :3] @ Jl
                out.append((m, p_W, J))
        return out

    def momentum_matrices(self, T_WB, q):
        """H_b (6x6) y H_bm (6x24) tales que [P; L_ref] = H_b [v_b; w_b] + H_bm qdot."""
        pb = T_WB[:3, 3]
        R = T_WB[:3, :3]
        I_b = R @ self.robot.body.inertia() @ R.T
        M = self.robot.body.mass
        Mr = np.zeros(3)
        Ib_tot = I_b.copy()
        Hbm = np.zeros((6, 24))
        for (m, p, J) in self._mass_points(T_WB, q):
            r = p - pb
            M += m
            Mr += m * r
            Ib_tot += m * (r @ r * np.eye(3) - np.outer(r, r))
            Hbm[:3] += m * J
            Hbm[3:] += m * skew(r) @ J
        Hb = np.block([[M * np.eye(3), -skew(Mr)], [skew(Mr), Ib_tot]])
        return Hb, Hbm

    def center_of_mass(self, T_WB, q):
        M = self.robot.body.mass
        c = M * T_WB[:3, 3]
        for (m, p, _) in self._mass_points(T_WB, q):
            M += m
            c = c + m * p
        return c / M

    def base_twist(self, T_WB, q, qdot):
        Hb, Hbm = self.momentum_matrices(T_WB, q)
        return -np.linalg.solve(Hb, Hbm @ qdot)          # [v_b; w_b] en el mundo

    def generalized_jacobian(self, T_WB, q, i):
        """J* (6x24): velocidad de la herramienta i (mundo) en función de qdot, base libre."""
        Hb, Hbm = self.momentum_matrices(T_WB, q)
        T_WM = T_WB @ self.robot.T_B_M[i]
        Jl = self.robot.limbs[i].jacobian(q[i])
        Jm = np.zeros((6, 24))
        Jm[:3, 6 * i:6 * i + 6] = T_WM[:3, :3] @ Jl[:3]
        Jm[3:, 6 * i:6 * i + 6] = T_WM[:3, :3] @ Jl[3:]
        p_tool = (T_WM @ self.robot.limbs[i].fk(q[i]))[:3, 3]
        Jb = np.block([[np.eye(3), -skew(p_tool - T_WB[:3, 3])], [np.zeros((3, 3)), np.eye(3)]])
        return Jm - Jb @ np.linalg.solve(Hb, Hbm)

    # --------------------------------------------------------- simulación cinemática de la reacción
    def simulate(self, T_WB0, q_traj, dt):
        """Integra la pose de la base dado q(t) (N x 4 x 6), con momento total inicial nulo."""
        N = len(q_traj)
        T = T_WB0.copy()
        poses, coms = [T.copy()], [self.center_of_mass(T, q_traj[0])]
        for k in range(1, N):
            qdot = ((q_traj[k] - q_traj[k - 1]) / dt).reshape(24)
            q_mid = 0.5 * (q_traj[k] + q_traj[k - 1])
            tw = self.base_twist(T, q_mid, qdot)
            T = T.copy()
            T[:3, 3] += tw[:3] * dt
            T[:3, :3] = exp_so3(tw[3:] * dt) @ T[:3, :3]
            poses.append(T.copy())
            coms.append(self.center_of_mass(T, q_traj[k]))
        return poses, np.array(coms)
