"""Brazo simétrico 7R del IW-7: hombro esférico 3R + codo 1R + muñeca esférica 3R (tipo SRS).

Tabla DH estándar (marco 0 = placa del extremo anclado A, con z0 hacia el interior del brazo;
marco 7 = placa del extremo libre B, con z7 hacia fuera del brazo)

 i |  theta_i | d_i | a_i | alpha_i
 1 |  q1      | dg  | 0   |  -90°     hombro: balanceo (roll) alrededor del eje del módulo de agarre
 2 |  q2      | 0   | 0   |  +90°     hombro: cabeceo
 3 |  q3      | L1  | 0   |  +90°     hombro: guiñada; luego el brazo avanza L1 hasta el codo
 4 |  q4      | 0   | 0   |  -90°     codo
 5 |  q5      | L2  | 0   |  -90°     muñeca 1; luego el antebrazo avanza L2 hasta el centro de muñeca
 6 |  q6      | 0   | 0   |  +90°     muñeca 2
 7 |  q7      | dg  | 0   |   0       muñeca 3 (balanceo de la placa de agarre B)

Los ejes 1-2-3 concurren en el centro de hombro S = dg*z0 y los ejes 5-6-7 en el centro de muñeca W.
Con q = 0 el brazo está recto a lo largo de z0 (longitud total 2*dg + L1 + L2).

Como en el RT-4, las rotaciones de los dos "esféricos" son ángulos de Euler ZYZ:
  R_03 = Rz(q1) Ry(q2) Rz(q3) Rx(+90°)          R_47 = Rz(q5) Ry(q6) Rz(q7)
El codo fija |SW|, y queda un grado de libertad de redundancia: el ÁNGULO DE BRAZO psi, que gira
el codo alrededor de la recta S-W sin mover la placa de agarre libre.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .transforms import dh, wrap, euler_zyz, hom, inv_hom, rot_x

D2R = np.pi / 180.0
ALPHA = np.array([-np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0.0])


@dataclass
class ArmParams:
    dg: float = 0.20            # módulo de agarre: placa -> centro de hombro (y centro de muñeca -> placa) [m]
    L1: float = 0.80            # brazo: hombro -> codo [m]
    L2: float = 0.80            # antebrazo: codo -> centro de muñeca [m]
    q_lim: np.ndarray = field(default_factory=lambda: np.array([170, 135, 170, 150, 170, 135, 170]) * D2R)
    # masas puntuales didácticas (kg): hombro, brazo, codo, antebrazo, muñeca, módulo de agarre libre
    masses: tuple = (6.0, 3.0, 3.5, 3.0, 6.0, 2.0)
    m_anchor_module: float = 2.0   # módulo de agarre del extremo anclado (se suma al "cuerpo base")

    @property
    def q_min(self):
        return -self.q_lim

    @property
    def q_max(self):
        return self.q_lim

    @property
    def total_length(self):
        return 2 * self.dg + self.L1 + self.L2


class Arm:
    """Cadena serie 7R simétrica. Todo está expresado en el marco 0 (placa del extremo base)."""

    n = 7
    FLIP = hom(rot_x(np.pi))        # giro de 180° alrededor de x: pasa de "marco de puerto" a "marco de base"

    def __init__(self, params: ArmParams | None = None):
        self.p = params or ArmParams()
        self._build_point_masses()

    # ------------------------------------------------------------------ DH / FK
    def dh_table(self, q):
        p = self.p
        d = [p.dg, 0.0, p.L1, 0.0, p.L2, 0.0, p.dg]
        return [(q[i], d[i], 0.0, ALPHA[i]) for i in range(7)]

    def frames(self, q):
        """Lista [T_0_0, T_0_1, ..., T_0_7]."""
        Ts = [np.eye(4)]
        for row in self.dh_table(q):
            Ts.append(Ts[-1] @ dh(*row))
        return Ts

    def fk(self, q) -> np.ndarray:
        return self.frames(q)[-1]

    def key_points(self, q):
        """Centro de hombro S, codo E, centro de muñeca W y placa B (marco 0)."""
        Ts = self.frames(q)
        return Ts[1][:3, 3], Ts[3][:3, 3], Ts[5][:3, 3], Ts[7][:3, 3]

    # ------------------------------------------------------------------ Jacobianos
    def jacobian(self, q) -> np.ndarray:
        """Jacobiano geométrico 6x7 de la placa libre, marco 0: [v; w] = J qdot."""
        Ts = self.frames(q)
        oe = Ts[-1][:3, 3]
        J = np.zeros((6, 7))
        for i in range(7):
            z, o = Ts[i][:3, 2], Ts[i][:3, 3]
            J[:3, i] = np.cross(z, oe - o)
            J[3:, i] = z
        return J

    def point_jacobian(self, q, k: int, r_local):
        """Posición (marco 0) y Jacobiano lineal 3x7 de un punto fijo al marco k."""
        Ts = self.frames(q)
        pt = (Ts[k] @ np.append(r_local, 1.0))[:3]
        J = np.zeros((3, 7))
        for i in range(k):
            J[:, i] = np.cross(Ts[i][:3, 2], pt - Ts[i][:3, 3])
        return pt, J

    def manipulability(self, q) -> float:
        """Índice de Yoshikawa w = sqrt(det(J J^T)) (J es 6x7)."""
        J = self.jacobian(q)
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    def nullspace_projector(self, q) -> np.ndarray:
        J = self.jacobian(q)
        return np.eye(7) - np.linalg.pinv(J) @ J

    def resolve_rates(self, q, xdot, qdot0=None, lam: float = 0.02):
        """q̇ = J^T (J J^T + lam² I)^-1 ẋ + (I - J⁺J) q̇0  (mínimos cuadrados amortiguados + espacio nulo)."""
        J = self.jacobian(q)
        qd = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), np.asarray(xdot, float))
        if qdot0 is not None:
            qd = qd + (np.eye(7) - np.linalg.pinv(J) @ J) @ np.asarray(qdot0, float)
        return qd

    def limit_margin(self, q) -> float:
        """Margen normalizado al límite articular más cercano: 1 = centrado, 0 = en el tope."""
        return float(np.min(1.0 - np.abs(np.asarray(q)) / self.p.q_lim))

    def limit_gradient(self, q) -> np.ndarray:
        """Gradiente de H(q) = -1/(2n) Σ ((q - q_c)/Δq)²  (Liégeois): empuja hacia el centro del rango."""
        dq = self.p.q_max - self.p.q_min
        qc = 0.5 * (self.p.q_max + self.p.q_min)
        return -(np.asarray(q) - qc) / (dq ** 2) / 7.0

    # ------------------------------------------------------------------ ángulo de brazo
    EZ = np.array([0.0, 0.0, 1.0])

    @staticmethod
    def _orbit_basis(u, ref=None):
        """Base (e1, e2) del plano perpendicular a u donde se mide psi. `ref` es la dirección de referencia
        (psi = 0 es el codo en el plano S-W-ref, del lado de ref). Por defecto es z0 ("codo arriba").
        La parametrización es singular cuando u es paralelo a ref: por eso `ref` se puede elegir."""
        ref = Arm.EZ if ref is None else np.asarray(ref, float)
        if abs(abs(ref @ u) - 1.0) < 1e-6:                     # u || ref: elegir otra referencia
            ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = ref - (ref @ u) * u
        e1 /= np.linalg.norm(e1)
        return e1, np.cross(u, e1)

    def arm_angle(self, q, ref=None) -> float:
        """Ángulo de brazo psi de una configuración: posición del codo sobre su círculo de movimiento propio."""
        S, E, W, _ = self.key_points(q)
        u = (W - S) / np.linalg.norm(W - S)
        e1, e2 = self._orbit_basis(u, ref)
        v = E - S
        v = v - (v @ u) * u
        return float(np.arctan2(v @ e2, v @ e1))

    def elbow_orbit(self, T_des, n: int = 90, ref=None):
        """Puntos del círculo que describe el codo (marco 0) para una pose de placa dada, o None si no alcanzable."""
        S, W = self._SW(T_des)
        g = self._elbow_geometry(S, W, ref)
        if g is None:
            return None
        u, C, rho, e1, e2, _ = g
        ps = np.linspace(0, 2 * np.pi, n)
        return np.array([C + rho * (np.cos(a) * e1 + np.sin(a) * e2) for a in ps])

    # ------------------------------------------------------------------ IK analítica con ángulo de brazo
    def _SW(self, T_des):
        S = np.array([0.0, 0.0, self.p.dg])
        W = T_des[:3, 3] - self.p.dg * T_des[:3, 2]
        return S, W

    def _elbow_geometry(self, S, W, ref=None):
        p = self.p
        v = W - S
        d = np.linalg.norm(v)
        if d > p.L1 + p.L2 + 1e-9 or d < abs(p.L1 - p.L2) - 1e-9 or d < 1e-9:
            return None
        u = v / d
        a = (p.L1 ** 2 - p.L2 ** 2 + d * d) / (2 * d)
        rho = np.sqrt(max(p.L1 ** 2 - a * a, 0.0))
        e1, e2 = self._orbit_basis(u, ref)
        c4 = np.clip((d * d - p.L1 ** 2 - p.L2 ** 2) / (2 * p.L1 * p.L2), -1.0, 1.0)
        return u, S + a * u, rho, e1, e2, float(np.arccos(c4))

    def ik(self, T_des: np.ndarray, psi: float, only_valid: bool = True, ref=None):
        """Hasta 8 soluciones para un ángulo de brazo dado: (codo +/-) x (hombro 2) x (muñeca 2).

        1) La distancia |SW| fija |q4| (teorema del coseno).
        2) psi coloca el codo E en su círculo; con E se conocen z2 = (E-S)/L1 y z4 = (W-E)/L2.
        3) z3 = ±(z2 x z4)/|z2 x z4| (signo = signo de q4), x3 = z2 x z3, y3 = z2  ->  R03.
        4) Rz(q1)Ry(q2)Rz(q3) = R03 Rx(-90°)  y  Rz(q5)Ry(q6)Rz(q7) = R04^T R_des: dos ZYZ.
        """
        p = self.p
        R = T_des[:3, :3]
        S, W = self._SW(T_des)
        g = self._elbow_geometry(S, W, ref)
        if g is None:
            return []
        u, C, rho, e1, e2, th4 = g
        E = C + rho * (np.cos(psi) * e1 + np.sin(psi) * e2)
        z2 = (E - S) / p.L1
        z4 = (W - E) / p.L2
        n = np.cross(z2, z4)
        nn = np.linalg.norm(n)
        if nn < 1e-9:                                    # brazo recto o plegado: eje de codo indeterminado
            n = np.cross(z2, e1 if abs(z2 @ e1) < 0.9 else e2)
            nn = np.linalg.norm(n)
        sols = []
        for s_el in (+1, -1):
            z3 = s_el * n / nn
            x3 = np.cross(z2, z3)
            R03 = np.column_stack([x3, z2, z3])
            q4 = s_el * th4
            R04 = R03 @ dh(q4, 0, 0, ALPHA[3])[:3, :3]
            Rs = R03 @ rot_x(-np.pi / 2)                 # = Rz(q1) Ry(q2) Rz(q3)
            Rw = R04.T @ R                               # = Rz(q5) Ry(q6) Rz(q7)
            for s_sh in (+1, -1):
                q1, q2, q3 = euler_zyz(Rs, s_sh)
                for s_wr in (+1, -1):
                    q5, q6, q7 = euler_zyz(Rw, s_wr)
                    sols.append(wrap(np.array([q1, q2, q3, q4, q5, q6, q7])))
        if only_valid:
            sols = [s for s in sols if np.all(np.abs(s) <= p.q_lim + 1e-9)]
        return sols

    def ik_sweep(self, T_des, n_psi: int = 72, only_valid: bool = True, ref=None):
        """Barrido de psi en [-pi, pi): lista de (psi, q) con todas las soluciones válidas."""
        out = []
        for psi in np.linspace(-np.pi, np.pi, n_psi, endpoint=False):
            for q in self.ik(T_des, psi, only_valid, ref):
                out.append((psi, q))
        return out

    def ik_best(self, T_des, q_ref=None, psi_ref=None, window=np.deg2rad(40), n_psi=17, n_global=72,
                score=None, ref=None):
        """Mejor solución cercana a q_ref (continuidad). Busca psi en una ventana alrededor de psi_ref y,
        si no hay solución válida, en todo el círculo. Devuelve (q, psi) o (None, None)."""
        if q_ref is None:
            q_ref = np.zeros(7)
        if psi_ref is None:
            psi_ref = self.arm_angle(q_ref, ref)
        for psis in (psi_ref + np.linspace(-window, window, n_psi),
                     np.linspace(-np.pi, np.pi, n_global, endpoint=False)):
            best, bq, bp = np.inf, None, None
            for psi in psis:
                for q in self.ik(T_des, psi, True, ref):
                    c = np.linalg.norm(q - q_ref) if score is None else score(q, q_ref)
                    if c < best:
                        best, bq, bp = c, q, psi
            if bq is not None:
                return bq, float(wrap(bp))
        return None, None

    # ------------------------------------------------------------------ inversión de la cadena
    def reverse(self, q) -> np.ndarray:
        """Configuración equivalente vista desde el otro extremo (cadena invertida).

        Si el extremo B pasa a ser la base, T_0'7' = F^-1 T_07^-1 F con F = Rx(pi);
        por la simetría de la tabla DH basta invertir el orden de las articulaciones y cambiar signos.
        """
        q = np.asarray(q, float)
        return (q[::-1] * self._REV_SIGNS).copy()

    _REV_SIGNS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])   # se verifica en tests/test_iw7.py

    # ------------------------------------------------------------------ masas puntuales (didácticas)
    def _build_point_masses(self):
        """(índice de marco k, punto local en el marco k, masa). Se calculan a q = 0 y son constantes."""
        p = self.p
        Ts = self.frames(np.zeros(7))
        o = [T[:3, 3] for T in Ts]
        pts = [(2, o[2], p.masses[0]),                              # hombro
               (3, 0.5 * (o[2] + o[3]), p.masses[1]),               # brazo (punto medio S-E)
               (4, o[4], p.masses[2]),                              # codo
               (5, 0.5 * (o[4] + o[5]), p.masses[3]),               # antebrazo (punto medio E-W)
               (6, o[6], p.masses[4]),                              # muñeca
               (7, 0.5 * (o[6] + o[7]), p.masses[5])]               # módulo de agarre libre
        self.point_masses = [(k, (inv_hom(Ts[k]) @ np.append(x, 1.0))[:3], m) for k, x, m in pts]
        self.moving_mass = float(sum(m for _, _, m in self.point_masses))

    # ------------------------------------------------------------------ utilidades
    def random_q(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.p.q_min, self.p.q_max)
