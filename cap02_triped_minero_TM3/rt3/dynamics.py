"""Base libre (microgravedad): conservación de momento, Jacobiano generalizado y giro con dos anclajes.

Modelo didáctico: cada pata = masas puntuales (ver LegParams.point_masses);
cuerpo = sólido rígido con tensor de inercia en su centro de masa (origen del marco B).

Momento total nulo:   [v_b; w_b] = - H_b^{-1} H_bm qdot            (velocidad de reacción de la base)
Jacobiano generalizado: J*_i = J_m,i - J_b,i H_b^{-1} H_bm          (Umetani-Yoshida)

Con DOS anclajes de rótula (a, b) el cuerpo sólo puede girar alrededor de la recta a-b, y como las
reacciones en a y b pasan por esa recta, se conserva el momento angular respecto de ella:
        e . L_a = 0,   e = (b - a)/|b - a|          -> velocidad de giro de la base (swing_axis_rate)
"""
from __future__ import annotations
import numpy as np
from .transforms import skew, exp_so3

NJ = 9   # 3 patas x 3 articulaciones


class FreeFloating:
    def __init__(self, robot):
        self.robot = robot

    # --------------------------------------------------------- cinemática de masas puntuales
    def _mass_points(self, T_WB, q):
        """Lista de (m, p_W, Jv_W) con Jv_W 3x9 (en coordenadas articulares de las 3 patas)."""
        out = []
        for i, leg in enumerate(self.robot.legs):
            T_WM = T_WB @ self.robot.T_B_M[i]
            for (k, r_loc, m) in leg.p.point_masses:
                pt, Jl = leg.point_jacobian(q[i], k, r_loc)
                p_W = (T_WM @ np.append(pt, 1.0))[:3]
                J = np.zeros((3, NJ))
                J[:, 3 * i:3 * i + 3] = T_WM[:3, :3] @ Jl
                out.append((m, p_W, J))
        return out

    def momentum_matrices(self, T_WB, q):
        """H_b (6x6) y H_bm (6x9) tales que [P; L_b] = H_b [v_b; w_b] + H_bm qdot  (L respecto de p_b)."""
        pb = T_WB[:3, 3]
        R = T_WB[:3, :3]
        I_b = R @ self.robot.body.inertia() @ R.T
        M = self.robot.body.mass
        Mr = np.zeros(3)
        Ib_tot = I_b.copy()
        Hbm = np.zeros((6, NJ))
        for (m, p, J) in self._mass_points(T_WB, q):
            r = p - pb
            M += m
            Mr += m * r
            Ib_tot += m * (r @ r * np.eye(3) - np.outer(r, r))
            Hbm[:3] += m * J
            Hbm[3:] += m * skew(r) @ J
        Hb = np.block([[M * np.eye(3), -skew(Mr)], [skew(Mr), Ib_tot]])
        return Hb, Hbm

    def total_mass(self):
        return self.robot.body.mass + sum(m for leg in self.robot.legs for (_, _, m) in leg.p.point_masses)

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
        """J* (3x9): velocidad del pie i (mundo) en función de qdot, con la base libre."""
        Hb, Hbm = self.momentum_matrices(T_WB, q)
        T_WM = T_WB @ self.robot.T_B_M[i]
        Jl = self.robot.legs[i].jacobian(q[i])
        Jm = np.zeros((3, NJ))
        Jm[:, 3 * i:3 * i + 3] = T_WM[:3, :3] @ Jl
        p_foot = self.robot.foot_world(T_WB, i, q[i])
        Jb = np.hstack([np.eye(3), -skew(p_foot - T_WB[:3, 3])])
        return Jm - Jb @ np.linalg.solve(Hb, Hbm)

    # --------------------------------------------------------- simulación cinemática de la reacción
    def simulate(self, T_WB0, q_traj, dt):
        """Integra la pose de la base dado q(t) (N x 3 x 3), con momento total inicial nulo."""
        N = len(q_traj)
        T = T_WB0.copy()
        poses, coms = [T.copy()], [self.center_of_mass(T, q_traj[0])]
        for k in range(1, N):
            qdot = ((q_traj[k] - q_traj[k - 1]) / dt).reshape(NJ)
            q_mid = 0.5 * (q_traj[k] + q_traj[k - 1])
            tw = self.base_twist(T, q_mid, qdot)
            T = T.copy()
            T[:3, 3] += tw[:3] * dt
            T[:3, :3] = exp_so3(tw[3:] * dt) @ T[:3, :3]
            poses.append(T.copy())
            coms.append(self.center_of_mass(T, q_traj[k]))
        return poses, np.array(coms)

    # --------------------------------------------------------- dos anclajes: giro alrededor de la recta a-b
    def _axis_g(self, T_WB, q, qdot, a, b):
        pb = T_WB[:3, 3]
        e = (b - a) / np.linalg.norm(b - a)
        Hb, Hbm = self.momentum_matrices(T_WB, q)
        h = Hbm @ qdot

        def g(omega):
            w = omega * e
            v = -np.cross(w, a - pb)                     # el punto a del cuerpo no se mueve
            PL = Hb @ np.concatenate([v, w]) + h
            return float(e @ (PL[3:] + np.cross(pb - a, PL[:3])))   # e . L_a
        return g

    def axis_inertia(self, T_WB, q, a, b):
        """Inercia del sistema (patas congeladas) respecto de la recta a-b."""
        g = self._axis_g(T_WB, q, np.zeros(NJ), a, b)
        return g(1.0) - g(0.0)

    def swing_axis_rate(self, T_WB, q, qdot, a, b):
        """Velocidad angular (rad/s) del cuerpo alrededor de la recta a-b por el movimiento qdot."""
        g = self._axis_g(T_WB, q, qdot, a, b)
        g0, g1 = g(0.0), g(1.0)
        return -g0 / (g1 - g0)

    def swing_axis_response(self, T_WB, q_traj, dt, a, b):
        """Ángulo acumulado del cuerpo alrededor de a-b durante q(t) (aprox. de ángulo pequeño)."""
        N = len(q_traj)
        th = np.zeros(N)
        for k in range(1, N):
            qdot = ((q_traj[k] - q_traj[k - 1]) / dt).reshape(NJ)
            q_mid = 0.5 * (q_traj[k] + q_traj[k - 1])
            th[k] = th[k - 1] + self.swing_axis_rate(T_WB, q_mid, qdot, a, b) * dt
        return th
