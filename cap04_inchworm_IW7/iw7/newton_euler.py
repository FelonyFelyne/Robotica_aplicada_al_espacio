"""Dinámica de eslabones rígidos del IW-7 por Newton-Euler recursivo, con carga útil y fuerzas en las interfaces.

Convenciones (todas las magnitudes en el marco 0, el de la placa anclada; el eslabón i cuelga de la articulación i):

  Marco i-1 contiene el eje de la articulación i (z_{i-1}, que pasa por o_{i-1}); el eslabón i contiene o_{i-1} y o_i.
  f_i, n_i : fuerza y momento (respecto de o_{i-1}) que el eslabón i-1 ejerce sobre el eslabón i.

Recursión hacia adelante (i = 1..7), con a(o_0) = a_0 - g (la gravedad se mete como aceleración ficticia):

  w_i  = w_{i-1} + z_{i-1} qd_i
  al_i = al_{i-1} + z_{i-1} qdd_i + w_{i-1} x z_{i-1} qd_i
  a(o_i) = a(o_{i-1}) + al_i x r + w_i x (w_i x r),               r = o_i - o_{i-1}
  a(c_i) = a(o_{i-1}) + al_i x rc + w_i x (w_i x rc),             rc = c_i - o_{i-1}

Recursión hacia atrás (i = 7..1), con f_8 = -f_ext, n_8 = -n_ext (acción del entorno sobre la placa libre):

  f_i = m_i a(c_i) + f_{i+1}
  n_i = n_{i+1} + I_i al_i + w_i x (I_i w_i) - (o_{i-1} - c_i) x f_i + (o_i - c_i) x f_{i+1}
  tau_i = z_{i-1} . n_i

La acción del brazo sobre la estructura en el módulo anclado es (-f_1, -n_1) aplicada en o_0.
"""
from __future__ import annotations
import numpy as np
from .transforms import inv_hom

G_TIERRA = np.array([0.0, 0.0, -9.81])
G_ORBITA = np.zeros(3)


class LinkDynamics:
    """Parámetros inerciales didácticos de los 7 eslabones, derivados de las masas puntuales de `Arm`.

    Cada eslabón k = 2..7 tiene una masa (hombro, brazo, codo, antebrazo, muñeca, módulo libre). El brazo y el
    antebrazo se modelan como varillas (inercia m L^2/12 transversal); el resto, como cuerpos compactos
    isótropos. El eslabón 1 (cardán de balanceo del hombro) se toma sin masa. `payload` añade un cubo sujeto
    por el centro de la placa libre (a l/2 a lo largo de z7).
    """

    def __init__(self, arm, payload: float = 0.0, cube_edge: float = 0.5, r_body: float = 0.10, r_rod: float = 0.05):
        self.arm, self.payload, self.edge = arm, payload, cube_edge
        p = arm.p
        Ts0 = arm.frames(np.zeros(7))
        L = [0.0] * 8
        self.m = np.zeros(8)
        self.c = np.zeros((8, 3))               # centro de masa en el marco k
        self.I = np.zeros((8, 3, 3))            # inercia respecto del centro de masa, en el marco k
        for k, r_loc, m in arm.point_masses:
            self.m[k], self.c[k] = m, r_loc
            Rk = Ts0[k][:3, :3]
            if k in (3, 5):                      # varillas a lo largo de z0 (en q = 0)
                Lk = p.L1 if k == 3 else p.L2
                I0 = m * np.diag([Lk ** 2 / 12 + r_rod ** 2 / 4] * 2 + [r_rod ** 2 / 2])
                self.I[k] = Rk.T @ I0 @ Rk
            else:
                self.I[k] = 0.4 * m * r_body ** 2 * np.eye(3)
        if payload > 0:
            self._add_payload()

    def _add_payload(self):
        k, mp = 7, self.payload
        cp = np.array([0.0, 0.0, 0.5 * self.edge])
        Ip = mp * self.edge ** 2 / 6 * np.eye(3)
        m0, c0, I0 = self.m[k], self.c[k], self.I[k]
        m = m0 + mp
        c = (m0 * c0 + mp * cp) / m
        sq = lambda d, mm: mm * (d @ d * np.eye(3) - np.outer(d, d))      # Steiner
        self.I[k] = I0 + sq(c0 - c, m0) + Ip + sq(cp - c, mp)
        self.m[k], self.c[k] = m, c

    @property
    def total_mass(self):
        return float(self.m.sum())


def _kin(arm, dyn, q, qd, qdd, g, a0):
    Ts = arm.frames(q)
    z = [T[:3, 2] for T in Ts]
    o = [T[:3, 3] for T in Ts]
    w, al, ao = [np.zeros(3)], [np.zeros(3)], [np.asarray(a0, float) - np.asarray(g, float)]
    ac = [None] * 8
    for i in range(1, 8):
        zi = z[i - 1]
        w.append(w[-1] + zi * qd[i - 1])
        al.append(al[-1] + zi * qdd[i - 1] + np.cross(w[i - 1], zi * qd[i - 1]))
        rc = Ts[i][:3, :3] @ dyn.c[i] + o[i] - o[i - 1]
        ac[i] = ao[i - 1] + np.cross(al[i], rc) + np.cross(w[i], np.cross(w[i], rc))
        r = o[i] - o[i - 1]
        ao.append(ao[i - 1] + np.cross(al[i], r) + np.cross(w[i], np.cross(w[i], r)))
    return Ts, z, o, w, al, ao, ac


def inverse_dynamics(arm, dyn: LinkDynamics, q, qd, qdd, g=G_ORBITA, f_ext=None, n_ext=None, a0=None, full=False):
    """Pares articulares tau (7,) para el movimiento (q, qd, qdd). `full=True` añade la carga en la base y la cinemática.

    f_ext, n_ext : fuerza y momento (marco 0, en o_7) que el entorno ejerce sobre la placa libre (p. ej. al empujar).
    a0           : aceleración de la placa anclada (por defecto 0: estructura inmóvil).
    """
    q, qd, qdd = (np.asarray(x, float) for x in (q, qd, qdd))
    a0 = np.zeros(3) if a0 is None else a0
    Ts, z, o, w, al, ao, ac = _kin(arm, dyn, q, qd, qdd, g, a0)
    f_next = -np.zeros(3) if f_ext is None else -np.asarray(f_ext, float)
    n_next = np.zeros(3) if n_ext is None else -np.asarray(n_ext, float)
    tau = np.zeros(7)
    f1 = n1 = None
    for i in range(7, 0, -1):
        R = Ts[i][:3, :3]
        Iw = R @ dyn.I[i] @ R.T
        c = o[i] + R @ dyn.c[i]
        f = dyn.m[i] * ac[i] + f_next
        n = n_next + Iw @ al[i] + np.cross(w[i], Iw @ w[i]) - np.cross(o[i - 1] - c, f) + np.cross(o[i] - c, f_next)
        tau[i - 1] = z[i - 1] @ n
        f_next, n_next = f, n
        f1, n1 = f, n
    if not full:
        return tau
    return tau, dict(F_base=-f1, M_base=-n1, w7=w[7], al7=al[7], a_o7=ao[7], T07=Ts[7])


def mass_matrix(arm, dyn: LinkDynamics, q):
    """M(q) (7x7): columna i = tau para qdd = e_i, sin velocidad ni gravedad."""
    q = np.asarray(q, float)
    z7 = np.zeros(7)
    return np.column_stack([inverse_dynamics(arm, dyn, q, z7, np.eye(7)[i]) for i in range(7)])


def mass_matrix_jacobian(arm, dyn: LinkDynamics, q):
    """M(q) = sum_k  m_k Jv_k^T Jv_k + Jw_k^T I_k Jw_k  (cálculo independiente, para validar la recursión)."""
    q = np.asarray(q, float)
    Ts = arm.frames(q)
    M = np.zeros((7, 7))
    for k in range(2, 8):
        R = Ts[k][:3, :3]
        pt, Jv = arm.point_jacobian(q, k, dyn.c[k])
        Jw = np.zeros((3, 7))
        for i in range(k):
            Jw[:, i] = Ts[i][:3, 2]
        M += dyn.m[k] * Jv.T @ Jv + Jw.T @ (R @ dyn.I[k] @ R.T) @ Jw
    return M


def bias_forces(arm, dyn, q, qd, g=G_ORBITA):
    """h(q, qd) = C(q,qd) qd + g(q):  tau con qdd = 0."""
    return inverse_dynamics(arm, dyn, q, qd, np.zeros(7), g)


def forward_dynamics(arm, dyn, q, qd, tau, g=G_ORBITA):
    return np.linalg.solve(mass_matrix(arm, dyn, q), np.asarray(tau, float) - bias_forces(arm, dyn, q, qd, g))


def kinetic_energy(arm, dyn, q, qd):
    return 0.5 * float(np.asarray(qd) @ mass_matrix(arm, dyn, q) @ np.asarray(qd))


# ---------------------------------------------------------------------------------------- trayectorias
class JointTraj:
    """q(s) spline cúbica C2 por los puntos de paso (reposo en los extremos) con ley de tiempo quíntica s(t/T).

    Acepta una lista de configuraciones; las articulaciones no se envuelven (siguen continuas). Devuelve q, qd, qdd.
    """

    def __init__(self, Q, T: float):
        self.Q, self.T = np.asarray(Q, float), float(T)
        n = len(self.Q)
        h = 1.0 / (n - 1)
        # spline cúbica con derivadas de extremo nulas: resolver para las segundas derivadas M_i
        A = np.zeros((n, n)); b = np.zeros((n, 7))
        A[0, 0], A[0, 1] = 2 * h, h
        b[0] = 6 * ((self.Q[1] - self.Q[0]) / h - 0.0)
        A[-1, -2], A[-1, -1] = h, 2 * h
        b[-1] = 6 * (0.0 - (self.Q[-1] - self.Q[-2]) / h)
        for i in range(1, n - 1):
            A[i, i - 1:i + 2] = (h, 4 * h, h)
            b[i] = 6 * ((self.Q[i + 1] - 2 * self.Q[i] + self.Q[i - 1]) / h)
        self.M2, self.h = np.linalg.solve(A, b), h

    def _spline(self, s):
        n, h, Q, M = len(self.Q), self.h, self.Q, self.M2
        i = min(int(s / h), n - 2)
        a, bb = (i + 1) * h - s, s - i * h
        q = M[i] * a ** 3 / (6 * h) + M[i + 1] * bb ** 3 / (6 * h) + (Q[i] / h - M[i] * h / 6) * a + (Q[i + 1] / h - M[i + 1] * h / 6) * bb
        dq = -M[i] * a ** 2 / (2 * h) + M[i + 1] * bb ** 2 / (2 * h) - (Q[i] / h - M[i] * h / 6) + (Q[i + 1] / h - M[i + 1] * h / 6)
        ddq = M[i] * a / h + M[i + 1] * bb / h
        return q, dq, ddq

    def __call__(self, t):
        u = np.clip(t / self.T, 0.0, 1.0)
        s, ds, dds = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5, (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4) / self.T, \
            (60 * u - 180 * u ** 2 + 120 * u ** 3) / self.T ** 2
        q, dq, ddq = self._spline(s)
        return q, dq * ds, ddq * ds ** 2 + dq * dds


def evaluate_motion(arm, dyn, traj: JointTraj, n: int = 120, g=G_ORBITA):
    """Muestrea la trayectoria y devuelve t, q, tau, F_base, M_base, (cinemática de la placa libre)."""
    ts = np.linspace(0.0, traj.T, n)
    out = dict(t=ts, q=[], qd=[], tau=[], F=[], M=[], w7=[], al7=[], a_o7=[], R7=[])
    for t in ts:
        q, qd, qdd = traj(t)
        tau, d = inverse_dynamics(arm, dyn, q, qd, qdd, g, full=True)
        out["q"].append(q); out["qd"].append(qd); out["tau"].append(tau)
        out["F"].append(d["F_base"]); out["M"].append(d["M_base"])
        out["w7"].append(d["w7"]); out["al7"].append(d["al7"]); out["a_o7"].append(d["a_o7"]); out["R7"].append(d["T07"][:3, :3])
    return {k: (np.array(v) if k != "t" else v) for k, v in out.items()}
