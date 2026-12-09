"""Dinámica de una extremidad: Newton-Euler recursivo con inercias reales (marco 0 de la pata).

Todas las magnitudes vectoriales se expresan en el marco de montaje (marco 0). Se usa la propiedad
de la convención DH estándar: el origen o_{i-1} está sobre el eje de la articulación i (z_{i-1}).

Recursión hacia delante (i = 1..6), r = o_i - o_{i-1}, rc = c_i - o_i:
    w_i   = w_{i-1} + z_{i-1} qd_i
    al_i  = al_{i-1} + z_{i-1} qdd_i + w_{i-1} x (z_{i-1} qd_i)
    a(o_i)= a(o_{i-1}) + al_i x r + w_i x (w_i x r)
    a(c_i)= a(o_i)     + al_i x rc + w_i x (w_i x rc)
Recursión hacia atrás (f_{7}, n_{7} = -wrench que el entorno ejerce sobre la herramienta):
    f_i = m_i a(c_i) + f_{i+1}
    n_i = Iw al_i + w_i x Iw w_i + (c_i - o_{i-1}) x m_i a(c_i) + n_{i+1} + r x f_{i+1}
    tau_i = z_{i-1} . n_i
La gravedad se introduce como aceleración de la base a0 = -g (g = vector de aceleración gravitatoria).
(f_1, n_1) es la fuerza/momento (respecto de o_0) que el cuerpo ejerce sobre la pata.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class LinkInertia:
    m: float
    com: np.ndarray          # centro de masa en el marco del eslabón [m]
    I: np.ndarray            # tensor de inercia respecto del CdM, en el marco del eslabón [kg m^2]


def rod_inertia(m, L, r):
    return np.diag([0.5 * m * r * r, m * (L * L / 12 + r * r / 4), m * (L * L / 12 + r * r / 4)])


def ball_inertia(m, r):
    return 0.4 * m * r * r * np.eye(3)


def box_inertia(m, a, b, c):
    return np.diag([m / 12 * (b * b + c * c), m / 12 * (a * a + c * c), m / 12 * (a * a + b * b)])


def default_links(p):
    """Seis eslabones con 6,5 kg en total (coherente con LimbParams.point_masses)."""
    z = np.zeros(3)
    return [LinkInertia(1.5, z, ball_inertia(1.5, 0.07)),                                  # hombro
            LinkInertia(2.0, np.array([-p.L1 / 2, 0, 0]), rod_inertia(2.0, p.L1, 0.04)),   # brazo
            LinkInertia(1.5, np.array([-p.L2 / 2, 0, 0]), rod_inertia(1.5, p.L2, 0.035)),  # antebrazo
            LinkInertia(0.5, z, ball_inertia(0.5, 0.05)),                                  # muñeca 1
            LinkInertia(0.5, z, ball_inertia(0.5, 0.05)),                                  # muñeca 2
            LinkInertia(0.5, np.array([0, 0, -p.d6 / 2]), box_inertia(0.5, 0.12, 0.12, 0.03))]  # placa


class LimbDynamics:
    def __init__(self, limb, links=None):
        self.limb = limb
        self.links = links or default_links(limb.p)
        self.mass = sum(l.m for l in self.links)

    # ------------------------------------------------------------------ cinemática de aceleraciones
    def _kin(self, q, qd, qdd, a0):
        Ts = self.limb.frames(q)
        o = [T[:3, 3] for T in Ts]
        w, al, ao, vo, wl = [np.zeros(3)], [np.zeros(3)], [np.asarray(a0, float)], [np.zeros(3)], []
        c, ac, vc, Iw = [], [], [], []
        for i in range(1, 7):
            z = Ts[i - 1][:3, 2]
            wi = w[-1] + z * qd[i - 1]
            ali = al[-1] + z * qdd[i - 1] + np.cross(w[-1], z * qd[i - 1])
            r = o[i] - o[i - 1]
            aoi = ao[-1] + np.cross(ali, r) + np.cross(wi, np.cross(wi, r))
            voi = vo[-1] + np.cross(wi, r)
            L = self.links[i - 1]
            ci = Ts[i][:3, :3] @ L.com + o[i]
            rc = ci - o[i]
            w.append(wi); al.append(ali); ao.append(aoi); vo.append(voi)
            c.append(ci)
            ac.append(aoi + np.cross(ali, rc) + np.cross(wi, np.cross(wi, rc)))
            vc.append(voi + np.cross(wi, rc))
            Iw.append(Ts[i][:3, :3] @ L.I @ Ts[i][:3, :3].T)
        return Ts, o, w, al, c, ac, vc, Iw

    # ------------------------------------------------------------------ dinámica inversa
    def inverse_dynamics(self, q, qd=None, qdd=None, a0=None, wrench_tool=None, return_base=False):
        """tau (6,). wrench_tool = [F; M] que el ENTORNO ejerce sobre la herramienta (en o_6, marco 0)."""
        q = np.asarray(q, float)
        qd = np.zeros(6) if qd is None else np.asarray(qd, float)
        qdd = np.zeros(6) if qdd is None else np.asarray(qdd, float)
        a0 = np.zeros(3) if a0 is None else np.asarray(a0, float)
        W = np.zeros(6) if wrench_tool is None else np.asarray(wrench_tool, float)
        Ts, o, w, al, c, ac, vc, Iw = self._kin(q, qd, qdd, a0)
        f, n = -W[:3], -W[3:]
        tau = np.zeros(6)
        for i in range(6, 0, -1):
            L = self.links[i - 1]
            fi = L.m * ac[i - 1] + f
            ni = (Iw[i - 1] @ al[i] + np.cross(w[i], Iw[i - 1] @ w[i]) + np.cross(c[i - 1] - o[i - 1], L.m * ac[i - 1])
                  + n + np.cross(o[i] - o[i - 1], f))
            tau[i - 1] = Ts[i - 1][:3, 2] @ ni
            f, n = fi, ni
        return (tau, f, n) if return_base else tau

    def gravity_torque(self, q, g_vec):
        """Par estático que sostiene la pata (g_vec: aceleración gravitatoria en el marco 0)."""
        return self.inverse_dynamics(q, a0=-np.asarray(g_vec, float))

    def mass_matrix(self, q):
        M = np.zeros((6, 6))
        for j in range(6):
            e = np.zeros(6); e[j] = 1.0
            M[:, j] = self.inverse_dynamics(q, None, e)
        return M

    def bias(self, q, qd, g_vec=None):
        a0 = np.zeros(3) if g_vec is None else -np.asarray(g_vec, float)
        return self.inverse_dynamics(q, qd, None, a0)

    def forward_dynamics(self, q, qd, tau, g_vec=None, wrench_tool=None):
        a0 = np.zeros(3) if g_vec is None else -np.asarray(g_vec, float)
        h = self.inverse_dynamics(q, qd, None, a0, wrench_tool)
        return np.linalg.solve(self.mass_matrix(q), np.asarray(tau) - h)

    # ------------------------------------------------------------------ energía y centro de masa
    def energy(self, q, qd, g_vec):
        _, o, w, al, c, ac, vc, Iw = self._kin(q, qd, np.zeros(6), np.zeros(3))
        T = sum(0.5 * L.m * vc[i] @ vc[i] + 0.5 * w[i + 1] @ Iw[i] @ w[i + 1] for i, L in enumerate(self.links))
        V = sum(-L.m * np.asarray(g_vec) @ c[i] for i, L in enumerate(self.links))
        return float(T), float(V)

    def com_points(self, q):
        """Posiciones de los CdM de los 6 eslabones (marco 0)."""
        return self._kin(q, np.zeros(6), np.zeros(6), np.zeros(3))[4]
