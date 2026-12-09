"""Dinámica de Newton-Euler del RT-3: patas (recursión hacia adelante y hacia atrás) y cuerpo.

Convenciones (todo expresado en el marco del mundo W)
-----------------------------------------------------
* Eslabón i = 1..3 con marco DH i; la articulación i gira alrededor de z_{i-1} que pasa por o_{i-1}.
* f_tip = fuerza que el ENTORNO (el anclaje) ejerce sobre el pie. La garra es una rótula: no transmite momento.
* La pata ejerce sobre el cuerpo la fuerza  f_tip - sum(F_i)  (estática: f_tip, que es la columna de la matriz de agarre).
* tau_i = z_{i-1} . n_i es el par que debe aplicar el motor i. En estática tau = - J^T f_tip.

Recursión (Craig), con ω₀, ω̇₀, a₀ la velocidad angular, aceleración angular y aceleración lineal del montaje:
    ω_i = ω_{i-1} + z_{i-1} q̇_i
    ω̇_i = ω̇_{i-1} + z_{i-1} q̈_i + ω_{i-1} × z_{i-1} q̇_i
    a_{o_i} = a_{o_{i-1}} + ω̇_i × r + ω_i × (ω_i × r),  r = o_i - o_{i-1}
    F_i = m_i (a_{c_i} - g),   N_i = I_i ω̇_i + ω_i × (I_i ω_i)
    f_i = F_i + f_{i+1},   n_i = N_i + (c_i - o_{i-1}) × F_i + n_{i+1} + (o_i - o_{i-1}) × f_{i+1},   f_4 = -f_tip, n_4 = 0
"""
from __future__ import annotations
import numpy as np
from .leg import link_inertials
from .transforms import skew

__all__ = ["LegNE", "AnchoredDynamics"]


class LegNE:
    def __init__(self, leg):
        self.leg = leg
        self.links = link_inertials(leg.p)           # [(m, c_local, I_local)] k = 1..3

    def inverse(self, frames, qd, qdd, base=(None, None, None), f_tip=None, g=None):
        """Dinámica inversa de una pata dados sus marcos en el mundo (lista de 4 matrices 4x4).

        base = (ω₀, ω̇₀, a₀) del montaje. Devuelve dict(tau, f_body, n_body) con la fuerza y el momento
        (respecto del origen del montaje) que la pata ejerce sobre el cuerpo."""
        z3 = np.zeros(3)
        w0, al0, a0 = [z3 if v is None else np.asarray(v, float) for v in base]
        f_tip = z3 if f_tip is None else np.asarray(f_tip, float)
        g = z3 if g is None else np.asarray(g, float)
        o = [T[:3, 3] for T in frames]               # o_0 .. o_3
        zax = [T[:3, 2] for T in frames[:3]]         # z_0 .. z_2
        w, al, ao = [w0], [al0], [a0]
        F, N, c = [], [], []
        for i in range(3):
            wi = w[-1] + zax[i] * qd[i]
            ali = al[-1] + zax[i] * qdd[i] + np.cross(w[-1], zax[i]) * qd[i]
            r = o[i + 1] - o[i]
            aoi = ao[-1] + np.cross(ali, r) + np.cross(wi, np.cross(wi, r))
            m, cl, Il = self.links[i]
            R = frames[i + 1][:3, :3]
            ci = o[i + 1] + R @ cl
            d = ci - o[i + 1]
            aci = aoi + np.cross(ali, d) + np.cross(wi, np.cross(wi, d))
            Iw = R @ Il @ R.T
            F.append(m * (aci - g))
            N.append(Iw @ ali + np.cross(wi, Iw @ wi))
            c.append(ci)
            w.append(wi); al.append(ali); ao.append(aoi)
        f_next, n_next = -f_tip, z3.copy()
        tau = np.zeros(3); f_in = [None] * 3; n_in = [None] * 3
        for i in (2, 1, 0):
            fi = F[i] + f_next
            ni = N[i] + np.cross(c[i] - o[i], F[i]) + n_next + np.cross(o[i + 1] - o[i], f_next)
            tau[i] = zax[i] @ ni
            f_in[i], n_in[i] = fi, ni
            f_next, n_next = fi, ni
        return dict(tau=tau, f_body=-f_in[0], n_body=-n_in[0])

    def kinetic_energy(self, q, qd):
        """Energía cinética de la pata con la base fija (en el marco de montaje)."""
        Ts = self.leg.frames(q)
        w = np.zeros(3); ws = []
        for i in range(3):
            w = w + Ts[i][:3, 2] * qd[i]; ws.append(w.copy())
        T = 0.0
        for k, (m, c, I) in enumerate(self.links, 1):
            _, J = self.leg.point_jacobian(q, k, c)
            Iw = Ts[k][:3, :3] @ I @ Ts[k][:3, :3].T
            v = J @ qd
            T += 0.5 * m * v @ v + 0.5 * ws[k - 1] @ Iw @ ws[k - 1]
        return float(T)

    def mass_matrix(self, frames_fn, q):
        """M(q) por columnas con la recursión: tau(q̈ = e_j, q̇ = 0, g = 0, base fija)."""
        M = np.zeros((3, 3))
        fr = frames_fn(q)
        for j in range(3):
            e = np.zeros(3); e[j] = 1.0
            M[:, j] = self.inverse(fr, np.zeros(3), e)["tau"]
        return M


class AnchoredDynamics:
    """Cuerpo + 3 patas con garras: ecuaciones de Newton-Euler y reparto de fuerzas de agarre."""

    def __init__(self, robot):
        self.robot = robot
        self.ne = [LegNE(l) for l in robot.legs]

    # --------------------------------------------------------------- una pata en el mundo
    def leg_inverse(self, T_WB, i, q_i, qd_i, qdd_i, body=None, f_tip=None, g=None):
        """body = dict(w, al, a) del origen del cuerpo (mundo). Devuelve el dict de LegNE.inverse."""
        body = body or {}
        w_b = np.zeros(3) if body.get("w") is None else np.asarray(body["w"], float)
        al_b = np.zeros(3) if body.get("al") is None else np.asarray(body["al"], float)
        a_b = np.zeros(3) if body.get("a") is None else np.asarray(body["a"], float)
        fr = self.robot.limb_frames_world(T_WB, i, q_i)
        r = fr[0][:3, 3] - T_WB[:3, 3]
        a0 = a_b + np.cross(al_b, r) + np.cross(w_b, np.cross(w_b, r))
        out = self.ne[i].inverse(fr, qd_i, qdd_i, (w_b, al_b, a0), f_tip, g)
        out["origin"] = fr[0][:3, 3]
        out["foot"] = fr[3][:3, 3]
        return out

    # --------------------------------------------------------------- ecuación del cuerpo
    def balance(self, T_WB, q, qd, qdd, anchored, body=None, w_ext=None, g=None):
        """Plantea  G f = rhs  para las patas ancladas.

        w_ext = (fuerza, momento respecto del origen del cuerpo) que el entorno ejerce sobre el cuerpo
        (por ejemplo la reacción de la perforadora). f = fuerzas (3k) que los anclajes ejercen sobre el pie.
        Devuelve (G, rhs). Cuerpo: M_b (a_b - g) = sum F_pata + sum f + F_ext ;
                                  I α + ω × I ω = sum M_pata + sum (foot - p_b) × f + M_ext."""
        body = body or {}
        z3 = np.zeros(3)
        g = z3 if g is None else np.asarray(g, float)
        a_b = z3 if body.get("a") is None else np.asarray(body["a"], float)
        al_b = z3 if body.get("al") is None else np.asarray(body["al"], float)
        w_b = z3 if body.get("w") is None else np.asarray(body["w"], float)
        Fe, Me = (z3, z3) if w_ext is None else (np.asarray(w_ext[0], float), np.asarray(w_ext[1], float))
        pb = T_WB[:3, 3]
        I_b = T_WB[:3, :3] @ self.robot.body.inertia() @ T_WB[:3, :3].T
        F_free, M_free = z3.copy(), z3.copy()
        cols = []
        for i in range(3):
            out = self.leg_inverse(T_WB, i, q[i], qd[i], qdd[i], body, None, g)
            F_free = F_free + out["f_body"]
            M_free = M_free + out["n_body"] + np.cross(out["origin"] - pb, out["f_body"])
            if i in anchored:
                cols.append(np.vstack([np.eye(3), skew(out["foot"] - pb)]))
        G = np.hstack(cols)
        rhs = np.concatenate([self.robot.body.mass * (a_b - g) - F_free - Fe,
                              I_b @ al_b + np.cross(w_b, I_b @ w_b) - M_free - Me])
        return G, rhs

    def joint_torques(self, T_WB, q, qd, qdd, anchored, f, body=None, g=None):
        """Pares de las tres patas dadas las fuerzas de agarre f (3k, en el orden de `anchored`)."""
        f = np.asarray(f, float).reshape(-1, 3)
        tau = np.zeros((3, 3)); k = 0
        for i in range(3):
            ft = None
            if i in anchored:
                ft = f[k]; k += 1
            tau[i] = self.leg_inverse(T_WB, i, q[i], qd[i], qdd[i], body, ft, g)["tau"]
        return tau
