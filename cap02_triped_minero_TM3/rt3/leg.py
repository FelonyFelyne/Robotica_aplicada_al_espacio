"""Pata 3R del RT-3: guiñada (q1) + cabeceo de cadera (q2) + cabeceo de rodilla (q3).

Tabla DH estándar (marco 0 en el montaje de la pata; z0 = eje de guiñada = z del cuerpo)

 i |  theta_i | d_i | a_i | alpha_i
 1 |  q1      | d1  | a0  |  +90°     cadera (guiñada)   -> z1 = eje horizontal de cabeceo
 2 |  q2      | 0   | L1  |    0      cadera (cabeceo)   -> fémur
 3 |  q3      | 0   | L2  |    0      rodilla (cabeceo)  -> tibia

El marco 3 está en el pie (centro de la garra) con x3 a lo largo de la tibia (eje de aproximación).
Sólo se controla la POSICIÓN del pie (3 grados de libertad); la orientación de la garra queda
determinada por q1 y q2+q3 y debe caer dentro del cono de aceptación del anclaje.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .transforms import dh, wrap

D2R = np.pi / 180.0


@dataclass
class LegParams:
    a0: float = 0.06            # desfase radial del eje de cabeceo respecto del eje de guiñada [m]
    d1: float = 0.05            # altura del eje de cabeceo sobre el plano de montaje [m]
    L1: float = 0.55            # fémur [m]
    L2: float = 0.65            # tibia + garra hasta el centro de contacto [m]
    q_min: np.ndarray = field(default_factory=lambda: np.array([-150, -110, -155]) * D2R)
    q_max: np.ndarray = field(default_factory=lambda: np.array([150, 110, 155]) * D2R)
    cone: float = 40 * D2R      # semiángulo del cono de aceptación de la garra
    # masas puntuales didácticas: (índice de marco k, punto local en el marco k, masa [kg])
    point_masses: list = None

    def __post_init__(self):
        if self.point_masses is None:
            self.point_masses = [
                (1, np.array([0.0, 0.0, 0.0]), 1.8),                 # actuadores de cadera
                (2, np.array([-self.L1 / 2, 0.0, 0.0]), 2.2),        # fémur + actuador de rodilla
                (3, np.array([-self.L2 / 2, 0.0, 0.0]), 2.0),        # tibia
                (3, np.array([0.0, 0.0, 0.0]), 1.0),                 # garra
            ]


def link_inertials(params: "LegParams"):
    """Propiedades de sólido rígido de cada eslabón k = 1..3, deducidas de las masas puntuales:
    devuelve una lista [(m, c, I)] con la masa, el centro de masa (en el marco k) y el tensor de inercia
    respecto del centro de masa (en ejes del marco k). Es el modelo que usa Newton-Euler y es
    equivalente al de masas puntuales del capítulo (mismo momento lineal y angular)."""
    out = []
    for k in (1, 2, 3):
        pts = [(r, m) for (kk, r, m) in params.point_masses if kk == k]
        m = sum(mm for _, mm in pts)
        c = sum(mm * np.asarray(r, float) for r, mm in pts) / m
        I = sum(mm * (np.dot(r - c, r - c) * np.eye(3) - np.outer(r - c, r - c)) for r, mm in pts)
        out.append((m, c, I))
    return out


class Leg:
    """Cadena serie RRR. Todas las magnitudes están en el marco de montaje (marco 0)."""

    n = 3

    def __init__(self, params: LegParams | None = None):
        self.p = params or LegParams()

    # ------------------------------------------------------------------ DH / FK
    def dh_table(self, q):
        p = self.p
        return [(q[0], p.d1, p.a0, np.pi / 2),
                (q[1], 0.0, p.L1, 0.0),
                (q[2], 0.0, p.L2, 0.0)]

    def frames(self, q):
        """Lista [T_0_0, T_0_1, T_0_2, T_0_3]."""
        Ts = [np.eye(4)]
        for row in self.dh_table(q):
            Ts.append(Ts[-1] @ dh(*row))
        return Ts

    def fk(self, q) -> np.ndarray:
        return self.frames(q)[-1]

    def foot(self, q) -> np.ndarray:
        """Posición del pie en forma cerrada (ecuación (3) del capítulo)."""
        p = self.p
        rho = p.L1 * np.cos(q[1]) + p.L2 * np.cos(q[1] + q[2])
        w = p.L1 * np.sin(q[1]) + p.L2 * np.sin(q[1] + q[2])
        R = p.a0 + rho
        return np.array([R * np.cos(q[0]), R * np.sin(q[0]), p.d1 + w])

    def approach(self, q) -> np.ndarray:
        """Vector unitario de aproximación de la garra (dirección de la tibia, de rodilla a pie)."""
        phi = q[1] + q[2]
        return np.array([np.cos(phi) * np.cos(q[0]), np.cos(phi) * np.sin(q[0]), np.sin(phi)])

    # ------------------------------------------------------------------ Jacobianos
    def jacobian(self, q) -> np.ndarray:
        """Jacobiano lineal 3x3 del pie (marco 0)."""
        Ts = self.frames(q)
        oe = Ts[-1][:3, 3]
        J = np.zeros((3, 3))
        for i in range(3):
            J[:, i] = np.cross(Ts[i][:3, 2], oe - Ts[i][:3, 3])
        return J

    def point_jacobian(self, q, k: int, r_local):
        """Posición (marco 0) y Jacobiano lineal 3x3 de un punto fijo al marco k."""
        Ts = self.frames(q)
        pt = (Ts[k] @ np.append(r_local, 1.0))[:3]
        J = np.zeros((3, 3))
        for i in range(k):
            J[:, i] = np.cross(Ts[i][:3, 2], pt - Ts[i][:3, 3])
        return pt, J

    def det_jacobian(self, q) -> float:
        """Forma cerrada: det J = - L1 L2 sin(q3) (a0 + rho). Se anula en el codo y en el eje de guiñada."""
        p = self.p
        r_tot = p.a0 + p.L1 * np.cos(q[1]) + p.L2 * np.cos(q[1] + q[2])
        return float(-p.L1 * p.L2 * np.sin(q[2]) * r_tot)

    def manipulability(self, q) -> float:
        """Índice de Yoshikawa w = sqrt(det(J J^T)) = |det J| (J cuadrada)."""
        return abs(float(np.linalg.det(self.jacobian(q))))

    # ------------------------------------------------------------------ IK analítica
    def ik(self, p_des, only_valid: bool = True, tol: float = 1e-9):
        """Hasta 4 soluciones: (guiñada adelante/atrás) x (rodilla +/-). p_des en el marco de montaje."""
        p = self.p
        x, y, z = np.asarray(p_des, float)
        w = z - p.d1
        sols = []
        for s_sh in (+1, -1):                           # guiñada "adelante" o "atrás"
            q1 = np.arctan2(s_sh * y, s_sh * x) if np.hypot(x, y) > tol else 0.0
            r = s_sh * np.hypot(x, y)
            rho = r - p.a0
            D = (rho * rho + w * w - p.L1 ** 2 - p.L2 ** 2) / (2 * p.L1 * p.L2)
            if abs(D) > 1 + 1e-12:
                continue                                # fuera de alcance
            D = np.clip(D, -1.0, 1.0)
            for s_el in (+1, -1):                       # rodilla
                q3 = np.arctan2(s_el * np.sqrt(1 - D * D), D)
                q2 = np.arctan2(w, rho) - np.arctan2(p.L2 * np.sin(q3), p.L1 + p.L2 * np.cos(q3))
                sols.append(wrap(np.array([q1, q2, q3])))
        if only_valid:
            sols = [s for s in sols if self.within_limits(s)]
        return sols

    def within_limits(self, q, eps: float = 1e-9) -> bool:
        return bool(np.all(q >= self.p.q_min - eps) and np.all(q <= self.p.q_max + eps))

    def in_cone(self, q, n_in_mount) -> bool:
        """¿La garra puede cerrar sobre un anclaje de normal exterior n (en el marco de montaje)?
        La garra entra contra la normal: el ángulo entre la aproximación y -n debe ser <= cone."""
        c = float(np.dot(self.approach(q), -np.asarray(n_in_mount, float)))
        return c >= np.cos(self.p.cone) - 1e-12

    # ------------------------------------------------------------------ utilidades
    def random_q(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.p.q_min, self.p.q_max)
