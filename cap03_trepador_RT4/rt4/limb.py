"""Extremidad 6R del RT-4: posicionamiento 3R + muñeca esférica 3R.

Tabla DH estándar (marco 0 en el montaje de la pata; z0 = normal al cuerpo, hacia la pared)

 i |  theta_i | d_i | a_i | alpha_i
 1 |  q1      | d1  | 0   |  +90°      hombro (guiñada)
 2 |  q2      | 0   | L1  |    0       hombro (cabeceo)
 3 |  q3      | 0   | L2  |  +90°      codo
 4 |  q4      | 0   | 0   |  -90°      muñeca 1
 5 |  q5      | 0   | 0   |  +90°      muñeca 2
 6 |  q6      | d6  | 0   |    0       muñeca 3 (giro de la placa)

Ejes 4,5,6 concurrentes en el centro de muñeca  ->  desacople de Pieper:
  q1,q2,q3 fijan la posición del centro de muñeca;  q4,q5,q6 = Euler ZYZ de la orientación restante.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .transforms import dh, wrap, euler_zyz

D2R = np.pi / 180.0


@dataclass
class LimbParams:
    d1: float = 0.06            # desfase hombro respecto del plano del cuerpo [m]
    L1: float = 0.45            # brazo [m]
    L2: float = 0.40            # antebrazo [m]
    d6: float = 0.10            # herramienta (placa de agarre) [m]
    q_min: np.ndarray = field(default_factory=lambda: np.array([-170, -120, -150, -170, -110, -180]) * D2R)
    q_max: np.ndarray = field(default_factory=lambda: np.array([170, 120, 150, 170, 110, 180]) * D2R)
    # masas puntuales didácticas: (índice de marco k, punto local en el marco k, masa [kg])
    point_masses: list = None

    def __post_init__(self):
        if self.point_masses is None:
            self.point_masses = [
                (1, np.array([0.0, 0.0, 0.0]), 1.5),                 # actuadores del hombro
                (2, np.array([-self.L1 / 2, 0.0, 0.0]), 2.0),        # brazo
                (3, np.array([-self.L2 / 2, 0.0, 0.0]), 1.5),        # antebrazo
                (5, np.array([0.0, 0.0, 0.0]), 1.0),                 # muñeca
                (6, np.array([0.0, 0.0, 0.0]), 0.5),                 # placa de agarre
            ]


class Limb:
    """Cadena serie 6R. Todas las magnitudes están en el marco de montaje (marco 0)."""

    n = 6

    def __init__(self, params: LimbParams | None = None):
        self.p = params or LimbParams()

    # ------------------------------------------------------------------ DH / FK
    def dh_table(self, q):
        p = self.p
        return [(q[0], p.d1, 0.0, np.pi / 2),
                (q[1], 0.0, p.L1, 0.0),
                (q[2], 0.0, p.L2, np.pi / 2),
                (q[3], 0.0, 0.0, -np.pi / 2),
                (q[4], 0.0, 0.0, np.pi / 2),
                (q[5], p.d6, 0.0, 0.0)]

    def frames(self, q):
        """Lista [T_0_0, T_0_1, ..., T_0_6]."""
        Ts = [np.eye(4)]
        for row in self.dh_table(q):
            Ts.append(Ts[-1] @ dh(*row))
        return Ts

    def fk(self, q) -> np.ndarray:
        return self.frames(q)[-1]

    # ------------------------------------------------------------------ Jacobianos
    def jacobian(self, q) -> np.ndarray:
        """Jacobiano geométrico 6x6 del punto de herramienta, en el marco 0: [v; w] = J qdot."""
        Ts = self.frames(q)
        oe = Ts[-1][:3, 3]
        J = np.zeros((6, 6))
        for i in range(6):
            z = Ts[i][:3, 2]
            o = Ts[i][:3, 3]
            J[:3, i] = np.cross(z, oe - o)
            J[3:, i] = z
        return J

    def point_jacobian(self, q, k: int, r_local):
        """Posición (marco 0) y Jacobiano lineal 3x6 de un punto fijo al marco k (columnas > k nulas)."""
        Ts = self.frames(q)
        pt = (Ts[k] @ np.append(r_local, 1.0))[:3]
        J = np.zeros((3, 6))
        for i in range(k):
            J[:, i] = np.cross(Ts[i][:3, 2], pt - Ts[i][:3, 3])
        return pt, J

    def manipulability(self, q) -> float:
        """Índice de Yoshikawa w = sqrt(det(J J^T))."""
        J = self.jacobian(q)
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    # ------------------------------------------------------------------ IK analítica
    def ik(self, T_des: np.ndarray, only_valid: bool = True, tol: float = 1e-9):
        """Hasta 8 soluciones: (hombro adelante/atrás) x (codo +/-) x (muñeca +/-)."""
        p = self.p
        R = T_des[:3, :3]
        pc = T_des[:3, 3] - p.d6 * R[:, 2]            # centro de muñeca
        x, y, w = pc[0], pc[1], pc[2] - p.d1
        sols = []
        for s_sh in (+1, -1):                          # hombro "adelante" o "atrás"
            q1 = np.arctan2(s_sh * y, s_sh * x) if np.hypot(x, y) > tol else 0.0
            r = s_sh * np.hypot(x, y)
            D = (r * r + w * w - p.L1 ** 2 - p.L2 ** 2) / (2 * p.L1 * p.L2)
            if abs(D) > 1 + 1e-12:
                continue                               # fuera del alcance
            D = np.clip(D, -1.0, 1.0)
            for s_el in (+1, -1):                      # codo
                q3 = np.arctan2(s_el * np.sqrt(1 - D * D), D)
                q2 = np.arctan2(w, r) - np.arctan2(p.L2 * np.sin(q3), p.L1 + p.L2 * np.cos(q3))
                R03 = self.frames([q1, q2, q3, 0, 0, 0])[3][:3, :3]
                R36 = R03.T @ R
                for s_wr in (+1, -1):                  # muñeca
                    a, b, c = euler_zyz(R36, s_wr)
                    sols.append(wrap(np.array([q1, q2, q3, a, b, c])))
        if only_valid:
            sols = [s for s in sols if np.all(s >= p.q_min - 1e-9) and np.all(s <= p.q_max + 1e-9)]
        return sols

    # ------------------------------------------------------------------ utilidades
    def random_q(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.p.q_min, self.p.q_max)
