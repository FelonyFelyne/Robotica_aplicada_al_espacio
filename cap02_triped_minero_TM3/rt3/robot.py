"""Robot RT-3: cuerpo triangular equilátero + 3 patas 3R montadas en los vértices.

Marcos
------
W : mundo. La superficie del asteroide (parche plano local) es el plano z_W = 0 y +z_W apunta
    HACIA AFUERA de la superficie (normal exterior). Con las patas hacia abajo, es el "arriba" del esquema.
B : cuerpo, en el centroide del triángulo. z_B es el eje de guiñada de las tres patas (apunta hacia afuera
    de la superficie cuando el robot está alineado con W). x_B apunta al vértice de la pata 0.
M_i : montaje de la pata i, en el vértice i, con x_i radial (saliente) y z_i = z_B.
Herramienta de trabajo: unidad de perforación ventral, fija al cuerpo, con eje a lo largo de -z_B.
Las patas se numeran 1-3 en el texto y 0-2 en el código.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .transforms import hom, inv_hom, rot_z, fit_rigid
from .leg import Leg, LegParams
from .contacts import Anchor

PSI = np.deg2rad([0.0, 120.0, 240.0])        # giros de montaje de las patas respecto de z_B


@dataclass
class BodyParams:
    side: float = 0.80          # lado del triángulo equilátero [m]
    thickness: float = 0.25     # espesor del prisma [m]
    mass: float = 40.0          # masa del cuerpo con el módulo de perforación [kg]
    tool_tip: tuple = (0.0, 0.0, -0.30)   # punta de la herramienta ventral, en el marco B [m]

    @property
    def circumradius(self) -> float:
        return self.side / np.sqrt(3.0)

    def inertia(self) -> np.ndarray:
        """Prisma triangular homogéneo respecto de su centroide."""
        m, a, c = self.mass, self.side, self.thickness
        Ixx = Iyy = m * (a * a / 24 + c * c / 12)
        Izz = m * a * a / 12
        return np.diag([Ixx, Iyy, Izz])


class RobotRT3:
    N_LEGS = 3

    def __init__(self, body: BodyParams | None = None, leg_params: LegParams | None = None):
        self.body = body or BodyParams()
        self.legs = [Leg(leg_params or LegParams()) for _ in range(self.N_LEGS)]
        Rb = self.body.circumradius
        self.T_B_M = [hom(rot_z(psi), [Rb * np.cos(psi), Rb * np.sin(psi), 0.0]) for psi in PSI]
        self.q_nom = self._nominal_leg_q()

    # ------------------------------------------------------------ postura nominal
    def nominal_body_pose(self, h=0.55, center=(0.0, 0.0)):
        return hom(None, [center[0], center[1], h])

    def nominal_anchors(self, radius=1.0, center=(0.0, 0.0)):
        return [Anchor([center[0] + radius * np.cos(psi), center[1] + radius * np.sin(psi), 0.0])
                for psi in PSI]

    def _nominal_leg_q(self):
        T = self.nominal_body_pose()
        A = self.nominal_anchors()
        out = np.zeros((3, 3))
        for i in range(3):
            sols = self.leg_ik_world(T, i, A[i].p, A[i].n)
            out[i] = min(sols, key=lambda s: abs(s[0]) + abs(s[2] + 1.8)) if sols else 0.0
        return out

    # ------------------------------------------------------------ cinemática directa
    def mount_world(self, T_WB, i):
        return T_WB @ self.T_B_M[i]

    def limb_frames_world(self, T_WB, i, q_i):
        T0 = self.mount_world(T_WB, i)
        return [T0 @ T for T in self.legs[i].frames(q_i)]

    def foot_world(self, T_WB, i, q_i):
        return (self.mount_world(T_WB, i) @ np.append(self.legs[i].foot(q_i), 1.0))[:3]

    def foot_frame_world(self, T_WB, i, q_i):
        return self.mount_world(T_WB, i) @ self.legs[i].fk(q_i)

    def feet_in_body(self, q, idx=(0, 1, 2)):
        """Posiciones de los pies en el marco del cuerpo (puntos s_i de la cadena cerrada)."""
        return np.array([(self.T_B_M[i] @ np.append(self.legs[i].foot(q[i]), 1.0))[:3] for i in idx])

    # ------------------------------------------------------------ cinemática inversa
    def leg_ik_world(self, T_WB, i, p_W, n_W=None, only_valid=True):
        """Soluciones de la pata i para que su pie llegue a p_W (con el cuerpo en T_WB).
        Si se da la normal n_W del anclaje, se descartan las posturas con la garra fuera del cono."""
        T_WM = self.mount_world(T_WB, i)
        p_M = (inv_hom(T_WM) @ np.append(p_W, 1.0))[:3]
        sols = self.legs[i].ik(p_M, only_valid=only_valid)
        if n_W is not None:
            n_M = T_WM[:3, :3].T @ np.asarray(n_W, float)
            sols = [s for s in sols if self.legs[i].in_cone(s, n_M)]
        return sols

    def stance_ik(self, T_WB, anchors, q_ref=None, use_cone=True):
        """Restricción de contacto (cadena cerrada): cuerpo en T_WB + anclajes -> q (3x3).

        Devuelve (q, ok). Entre las soluciones válidas elige la más cercana a q_ref (por defecto la
        postura nominal 'rodilla hacia afuera'). Las patas con anclaje None se dejan en q_ref."""
        ref = self.q_nom if q_ref is None else q_ref
        q = np.array(ref, float).copy()
        ok = True
        for i in range(3):
            if anchors[i] is None:
                continue
            sols = self.leg_ik_world(T_WB, i, anchors[i].p, anchors[i].n if use_cone else None)
            if not sols:
                ok = False
                continue
            q[i] = min(sols, key=lambda s: np.linalg.norm(s - ref[i]))
        return q, ok

    def closed_chain_residual(self, T_WB, q, anchors):
        """Suma de errores de posición de los pies anclados (comprobación de cierre)."""
        return float(sum(np.linalg.norm(self.foot_world(T_WB, i, q[i]) - anchors[i].p)
                         for i in range(3) if anchors[i] is not None))

    # ------------------------------------------------------------ cadena cerrada: cinemática directa
    def body_pose_from_anchors(self, q, anchors, idx=(0, 1, 2)):
        """Cinemática directa del robot anclado: dados q y los anclajes, pose del cuerpo.

        Con tres pies anclados la pose es el ajuste rígido (Kabsch) de los puntos s_i(q) del cuerpo
        sobre los anclajes a_i. Devuelve (T_WB, info) con el residuo rms y la incompatibilidad de
        distancias (que mide cuánto 'aprietan' las patas entre sí)."""
        S = self.feet_in_body(q, idx)
        A = np.array([anchors[i].p for i in idx])
        R, p, res = fit_rigid(S, A)
        ds = [np.linalg.norm(S[a] - S[b]) - np.linalg.norm(A[a] - A[b])
              for a in range(len(idx)) for b in range(a + 1, len(idx))]
        return hom(R, p), dict(residuo=res, incompat=float(np.max(np.abs(ds))))

    # ------------------------------------------------------------ geometría de apoyo
    def support_polygon_area(self, anchors):
        """Área del triángulo de anclajes activos proyectado sobre el plano tangente (x, y)."""
        pts = [a.p[:2] for a in anchors if a is not None]
        if len(pts) < 3:
            return 0.0
        (x1, y1), (x2, y2), (x3, y3) = pts[:3]
        return 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

    def support_margin(self, anchors, com):
        """Distancia (con signo) del CdM proyectado al borde más cercano del triángulo de apoyo.
        Positiva = dentro. Sólo con 3 anclajes; útil con gravedad débil (g actuando según -z_W)."""
        pts = [a.p[:2] for a in anchors if a is not None]
        if len(pts) < 3:
            return float("nan")
        P = np.array(pts[:3]); c = np.asarray(com, float)[:2]
        s = np.sign((P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[1, 1] - P[0, 1]) * (P[2, 0] - P[0, 0]))
        m = []
        for a in range(3):
            e = P[(a + 1) % 3] - P[a]
            nrm = np.array([-e[1], e[0]]) * s / np.linalg.norm(e)
            m.append(float(nrm @ (c - P[a])))
        return min(m)

    # ------------------------------------------------------------ herramienta de perforación
    def tool_point_world(self, T_WB):
        return (T_WB @ np.append(self.body.tool_tip, 1.0))[:3]

    def body_pose_for_tool(self, target, axis=(0.0, 0.0, -1.0), yaw=0.0):
        """Pose del cuerpo para que la punta de la herramienta toque 'target' con el eje de perforación
        'axis' (unitario, hacia el interior). El giro 'yaw' fija x_B alrededor del eje."""
        d = np.asarray(axis, float); d = d / np.linalg.norm(d)
        z = -d
        xr = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        x = xr - (xr @ z) * z
        if np.linalg.norm(x) < 1e-9:
            x = np.array([1.0, 0.0, 0.0]) - z[0] * z
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(z, x), z])
        p = np.asarray(target, float) - R @ np.asarray(self.body.tool_tip, float)
        return hom(R, p)
