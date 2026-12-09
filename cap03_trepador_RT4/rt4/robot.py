"""Robot RT-4: cuerpo cuadrado + 4 extremidades 6R montadas en las esquinas.

Marcos
------
W : mundo. La pared es el plano z_W = 0; el eje +z_W apunta HACIA la pared.
B : cuerpo. z_B apunta hacia la pared cuando el robot está alineado (T_WB = traslación pura).
M_i : montaje de la pata i, en la esquina i, con x_i radial (diagonal saliente) y z_i = z_B.
Herramienta: su eje z (aproximación) apunta hacia la pared al acoplarse a un anclaje.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .transforms import hom, inv_hom, rot_z
from .limb import Limb, LimbParams


@dataclass
class BodyParams:
    side: float = 0.60          # lado del cuerpo [m]
    thickness: float = 0.20     # espesor [m]
    mass: float = 20.0          # masa [kg]

    def inertia(self) -> np.ndarray:
        m, a, c = self.mass, self.side, self.thickness
        Ixx = Iyy = m / 12 * (a * a + c * c)
        Izz = m / 12 * (a * a + a * a)
        return np.diag([Ixx, Iyy, Izz])


class RobotRT4:
    N_LIMBS = 4

    def __init__(self, body: BodyParams | None = None, limb_params: LimbParams | None = None):
        self.body = body or BodyParams()
        self.limbs = [Limb(limb_params or LimbParams()) for _ in range(self.N_LIMBS)]
        s = self.body.side / 2
        corners = [(s, s), (-s, s), (-s, -s), (s, -s)]
        psis = np.deg2rad([45, 135, 225, 315])
        self.T_B_M = [hom(rot_z(psi), [cx, cy, 0.0]) for (cx, cy), psi in zip(corners, psis)]

    # ------------------------------------------------------------ cinemática directa
    def limb_frames_world(self, T_WB, i, q_i):
        T0 = T_WB @ self.T_B_M[i]
        return [T0 @ T for T in self.limbs[i].frames(q_i)]

    def tool_pose_world(self, T_WB, i, q_i):
        return self.limb_frames_world(T_WB, i, q_i)[-1]

    # ------------------------------------------------------------ cinemática inversa de postura
    def limb_ik_world(self, T_WB, i, T_W_tool, only_valid=True):
        """Soluciones de la pata i para que su herramienta alcance T_W_tool con el cuerpo en T_WB."""
        T_M_tool = inv_hom(T_WB @ self.T_B_M[i]) @ T_W_tool
        return self.limbs[i].ik(T_M_tool, only_valid=only_valid)

    def stance_ik(self, T_WB, anchors, q_ref=None):
        """Restricción de contacto (cadena cerrada): cuerpo en T_WB + anclajes -> q (4x6).

        Devuelve (q, ok). Entre las soluciones elige la más cercana a q_ref (o la de menor norma).
        Las patas sin solución válida (anchor=None se ignora) dejan ok=False.
        """
        q = np.zeros((4, 6))
        ok = True
        for i in range(4):
            if anchors[i] is None:
                if q_ref is not None:
                    q[i] = q_ref[i]
                continue
            sols = self.limb_ik_world(T_WB, i, anchors[i])
            if not sols:
                ok = False
                continue
            ref = np.zeros(6) if q_ref is None else q_ref[i]
            q[i] = min(sols, key=lambda s: np.linalg.norm(s - ref))
        return q, ok

    def closed_chain_residual(self, T_WB, q, anchors):
        """Norma del error de posición de las patas ancladas (comprobación de cierre)."""
        err = 0.0
        for i in range(4):
            if anchors[i] is not None:
                err += np.linalg.norm(self.tool_pose_world(T_WB, i, q[i])[:3, 3] - anchors[i][:3, 3])
        return err

    # ------------------------------------------------------------ puntos de apoyo
    def support_polygon_area(self, anchors):
        """Área del polígono (en el plano de la pared) de los anclajes activos (fórmula del topógrafo)."""
        pts = np.array([a[:2, 3] for a in anchors if a is not None])
        if len(pts) < 3:
            return 0.0
        c = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        pts = pts[np.argsort(ang)]
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    def nominal_anchors(self, half=0.6, center=(0.0, 0.0)):
        """Cuatro anclajes en cuadrado de lado 2*half sobre la pared; herramienta con z hacia la pared."""
        s = [(+1, +1), (-1, +1), (-1, -1), (+1, -1)]
        return [hom(None, [center[0] + sx * half, center[1] + sy * half, 0.0]) for sx, sy in s]

    def nominal_body_pose(self, h=0.45, center=(0.0, 0.0)):
        return hom(None, [center[0], center[1], -h])
