"""Estructura flotante (microgravedad): conservación de momento y Jacobiano generalizado.

En órbita la estructura que se está armando NO está fija: es un sólido libre al que el extremo anclado del
brazo está sujeto. Cuando el brazo se mueve, la estructura reacciona. Es el mismo problema del RT-4
(cuerpo libre + extremidades) con tres diferencias: (i) un solo brazo de 7 articulaciones, (ii) el "cuerpo"
es la red de cubos, con masa e inercia crecientes a medida que se arma, y (iii) el extremo libre puede
llevar una carga (un cubo) que añade una masa puntual en la herramienta.

Con momento total nulo:   [v_b; w_b] = - H_b^{-1} H_bm qdot
Jacobiano generalizado:   J*  = J_m - J_b H_b^{-1} H_bm
"""
from __future__ import annotations
import numpy as np
from .transforms import skew, exp_so3, hom, log_so3
from .lattice import Port


class FloatingStructure:
    def __init__(self, robot, base_port: Port, k_base: int = 0, payload_mass: float = 0.0, mass_scale: float = 1.0):
        """`mass_scale` multiplica la masa e inercia de la estructura (para estudiar cuánto pesa lo ya armado)."""
        self.robot = robot
        lat = robot.lat
        com = lat.center_of_mass()
        self.T_WB0 = hom(np.eye(3), com)                     # marco B del cuerpo: en el CdM, alineado con el mundo
        # pose del marco 0 del brazo expresada en B
        self.T_B_M = np.linalg.inv(self.T_WB0) @ lat.base_pose(base_port, k_base)
        self.mass = (lat.mass() + robot.arm.p.m_anchor_module) * mass_scale
        self.inertia = lat.inertia() * mass_scale
        self.payload = payload_mass

    # --------------------------------------------------------- cinemática de masas puntuales
    def _mass_points(self, T_WB, q):
        arm = self.robot.arm
        T_WM = T_WB @ self.T_B_M
        pts = list(arm.point_masses)
        if self.payload > 0:
            pts.append((7, np.array([0.0, 0.0, 0.5 * self.robot.lat.pitch]), self.payload))
        out = []
        for (k, r_loc, m) in pts:
            pt, Jl = arm.point_jacobian(q, k, r_loc)
            out.append((m, (T_WM @ np.append(pt, 1.0))[:3], T_WM[:3, :3] @ Jl))
        return out

    def momentum_matrices(self, T_WB, q):
        """H_b (6x6) y H_bm (6x7) tales que [P; L_ref] = H_b [v_b; w_b] + H_bm qdot."""
        pb, R = T_WB[:3, 3], T_WB[:3, :3]
        M = self.mass
        Mr = np.zeros(3)
        Ib = R @ self.inertia @ R.T
        Hbm = np.zeros((6, 7))
        for (m, p, J) in self._mass_points(T_WB, q):
            r = p - pb
            M += m
            Mr += m * r
            Ib += m * (r @ r * np.eye(3) - np.outer(r, r))
            Hbm[:3] += m * J
            Hbm[3:] += m * skew(r) @ J
        Hb = np.block([[M * np.eye(3), -skew(Mr)], [skew(Mr), Ib]])
        return Hb, Hbm

    def center_of_mass(self, T_WB, q):
        M, c = self.mass, self.mass * T_WB[:3, 3]
        for (m, p, _) in self._mass_points(T_WB, q):
            M += m
            c = c + m * p
        return c / M

    def base_twist(self, T_WB, q, qdot):
        Hb, Hbm = self.momentum_matrices(T_WB, q)
        return -np.linalg.solve(Hb, Hbm @ qdot)

    def generalized_jacobian(self, T_WB, q):
        """J* (6x7): velocidad de la placa libre (mundo) en función de qdot con la estructura flotante."""
        Hb, Hbm = self.momentum_matrices(T_WB, q)
        T_WM = T_WB @ self.T_B_M
        Jl = self.robot.arm.jacobian(q)
        Jm = np.vstack([T_WM[:3, :3] @ Jl[:3], T_WM[:3, :3] @ Jl[3:]])
        p_tool = (T_WM @ self.robot.arm.fk(q))[:3, 3]
        Jb = np.block([[np.eye(3), -skew(p_tool - T_WB[:3, 3])], [np.zeros((3, 3)), np.eye(3)]])
        return Jm - Jb @ np.linalg.solve(Hb, Hbm)

    # --------------------------------------------------------- simulación de la reacción
    def simulate(self, q_traj, dt):
        """Integra la pose de la estructura dado q(t) (N x 7), con momento total inicial nulo."""
        T = self.T_WB0.copy()
        poses, coms = [T.copy()], [self.center_of_mass(T, q_traj[0])]
        for k in range(1, len(q_traj)):
            qdot = (q_traj[k] - q_traj[k - 1]) / dt
            tw = self.base_twist(T, 0.5 * (q_traj[k] + q_traj[k - 1]), qdot)
            T = T.copy()
            T[:3, 3] += tw[:3] * dt
            T[:3, :3] = exp_so3(tw[3:] * dt) @ T[:3, :3]
            poses.append(T.copy())
            coms.append(self.center_of_mass(T, q_traj[k]))
        return poses, np.array(coms)

    @staticmethod
    def reaction(poses):
        """(desplazamiento del origen [m], giro total [grados]) de la estructura entre el primer y el último cuadro."""
        d = np.linalg.norm(poses[-1][:3, 3] - poses[0][:3, 3])
        a = np.linalg.norm(log_so3(poses[-1][:3, :3] @ poses[0][:3, :3].T))
        return float(d), float(np.rad2deg(a))
