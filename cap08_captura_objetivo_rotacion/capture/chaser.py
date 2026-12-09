"""Satélite cazador: sincronización de traslación (CW + empuje) y de actitud (control geométrico en SO(3))
con el punto de agarre de un objetivo en rotación, y simulación de la aproximación final."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .rotation import hat, vee, exp_so3, orthonormalize, angle_between_rotations, rot_z
from .orbit import cw_accel
from .target import Target, propagate_attitude, handle_state_inertial, to_lvlh

__all__ = ["ChaserParams", "Timeline", "build_reference", "simulate_final_approach", "capture_metrics", "smooth5"]


def smooth5(tau):
    """Paso suave 0 -> 1 con velocidad y aceleración nulas en los extremos (quíntica)."""
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


@dataclass
class ChaserParams:
    mass: float = 1000.0
    I: np.ndarray = field(default_factory=lambda: np.diag([600.0, 700.0, 500.0]))
    F_max: float = 40.0          # empuje máximo (módulo) [N]
    T_max: float = 3.0           # par máximo (módulo) [N m]
    L_g: float = 2.5             # alcance del brazo: del CdM del cazador a la punta de la garra [m]
    wn_pos: float = 0.05         # frecuencia natural del lazo de traslación [rad/s]
    wn_att: float = 0.08         # frecuencia natural del lazo de actitud [rad/s]


@dataclass
class Timeline:
    hold: float = 15.0           # distancia del punto de espera (-y) [m]
    r1: float = 6.0              # radio al terminar el acercamiento en V-bar [m]
    T1: float = 180.0            # acercamiento en V-bar [s]
    T2: float = 240.0            # fusión con la trayectoria del agarre (sincronización) [s]
    T3: float = 60.0             # asentamiento a distancia de seguridad [s]
    T4: float = 90.0             # cierre final [s]
    s0: float = 1.5              # distancia de seguridad entre la punta de la garra y el agarre [m]

    @property
    def total(self):
        return self.T1 + self.T2 + self.T3 + self.T4


def _slerp_dir(u0, u1, sigma):
    c = np.clip(u0 @ u1, -1, 1); th = np.arccos(c)
    if th < 1e-9:
        return u0
    if np.pi - th < 1e-6:                       # opuestos: se gira por un perpendicular cualquiera
        perp = np.cross(u0, [0, 0, 1.0]); perp /= np.linalg.norm(perp); u1 = perp; th = np.pi / 2
    return (np.sin((1 - sigma) * th) * u0 + np.sin(sigma * th) * u1) / np.sin(th)


def build_reference(tm, tl: Timeline, cp: ChaserParams, n: float, target: Target, R_bias=None):
    """Trayectoria de referencia del CdM del cazador en LVLH (posición, velocidad, aceleración) y metadatos.

    Fases: (1) acercamiento en V-bar de `hold` a `r1`; (2) fusión (σ: 0->1) con el punto de espera del agarre, que se
    mueve con la rotación del objetivo; (3) asentamiento a s0; (4) cierre de s0 a 0.  La referencia sale de la posición
    del agarre ESTIMADA (R_bias = error de actitud del estimador, para el estudio de sensibilidad)."""
    t = tm.t; N = len(t); dt = t[1] - t[0]
    T1, T2, T3, T4 = tl.T1, tl.T2, tl.T3, tl.T4
    s = np.where(t < T1 + T2 + T3, tl.s0, tl.s0 * (1 - smooth5((t - (T1 + T2 + T3)) / T4)))
    sigma = smooth5((t - T1) / T2)
    u0 = np.array([0.0, -1.0, 0.0])
    r_pre = np.where(t < T1, tl.hold + (tl.r1 - tl.hold) * smooth5(t / T1), tl.r1)
    p_hs = np.zeros((N, 3))
    for k in range(N):
        R = tm.R[k] if R_bias is None else tm.R[k] @ R_bias
        rho = target.r_h + (cp.L_g + s[k]) * target.a_h
        p_I = R @ rho
        c, sn = np.cos(n * t[k]), np.sin(n * t[k])
        p_hs[k] = np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1.0]]) @ p_I
    p = np.zeros((N, 3))
    for k in range(N):
        if sigma[k] <= 0:
            p[k] = r_pre[k] * u0
        else:
            rh = np.linalg.norm(p_hs[k]); u = _slerp_dir(u0, p_hs[k] / rh, sigma[k])
            p[k] = ((1 - sigma[k]) * r_pre[k] + sigma[k] * rh) * u
    v = np.gradient(p, dt, axis=0); a = np.gradient(v, dt, axis=0)
    return dict(t=t, p=p, v=v, a=a, s=s, sigma=sigma, p_hs=p_hs)


def _sat(x, lim):
    nx = np.linalg.norm(x)
    return x if nx <= lim else x * lim / nx


def attitude_control(R, w, Rd, wd_d, wdd_d, cp: ChaserParams):
    """Control geométrico de seguimiento de actitud en SO(3) (Lee, Leok, McClamroch): devuelve el par."""
    I = cp.I
    eR = 0.5 * vee(Rd.T @ R - R.T @ Rd)
    wd_c = R.T @ Rd @ wd_d                       # velocidad deseada en ejes del cazador
    ew = w - wd_c
    kR, kw = cp.wn_att ** 2, 2 * cp.wn_att
    tau = I @ (-kR * eR - kw * ew) + np.cross(w, I @ w) - I @ (hat(w) @ (R.T @ Rd @ wd_d) - R.T @ Rd @ wdd_d)
    return _sat(tau, cp.T_max), eR, ew


R_BD = rot_z(np.pi)          # D = marco deseado del cazador: x_D = -a_h (la garra mira al objetivo), con a_h = +x_B


def simulate_final_approach(target: Target, w0, cp: ChaserParams = None, tl: Timeline = None, n: float = 0.0011313666536110223,
                            dt: float = 0.25, R_IB0=None, att0_err_deg: float = 60.0, R_bias=None, extra_time: float = 0.0,
                            p0=None):
    """Simula la aproximación final y devuelve un diccionario con las historias.  Un paso = dt segundos."""
    cp = cp or ChaserParams(); tl = tl or Timeline()
    N = int(round((tl.total + extra_time) / dt))
    tm = propagate_attitude(target.I, np.eye(3) if R_IB0 is None else R_IB0, w0, dt, N)
    ref = build_reference(tm, tl, cp, n, target, R_bias)
    t = tm.t
    p = np.array([0.0, -tl.hold, 0.0]) if p0 is None else np.array(p0, float); v = np.zeros(3)
    R_IL0 = np.eye(3)
    R = R_IL0 @ exp_so3(np.deg2rad(att0_err_deg) * np.array([1.0, 2.0, 3.0]) / np.sqrt(14)); w = R.T @ np.array([0, 0, n])
    Kp, Kd = cp.wn_pos ** 2, 2 * cp.wn_pos
    log = {k: [] for k in ("p", "v", "u", "tip_err", "tip_vrel", "att_err", "w_err", "tau", "p_ref", "dist_cm")}
    for k in range(N + 1):
        # --- referencia de actitud: la del objetivo (con el posible sesgo del estimador)
        Rb = tm.R[k] if R_bias is None else tm.R[k] @ R_bias
        Rd = Rb @ R_BD
        Rbs = np.eye(3) if R_bias is None else R_bias               # el estimador cree que el cuerpo es R_IB·R_bias
        wd_d = R_BD.T @ Rbs.T @ tm.w[k]; wdd_d = R_BD.T @ Rbs.T @ tm.wd[k]
        # --- registro del estado y de los errores de captura (verdad física)
        c, sn = np.cos(n * t[k]), np.sin(n * t[k]); R_IL = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
        pI = R_IL @ p; vI = R_IL @ (v + np.cross([0, 0, n], p))
        tip = pI + R @ np.array([cp.L_g, 0, 0]); tip_v = vI + R @ np.cross(w, np.array([cp.L_g, 0, 0]))
        hp, hv, _ = handle_state_inertial(tm.R[k], tm.w[k], tm.wd[k], target.r_h)
        log["tip_err"].append(np.linalg.norm(tip - hp)); log["tip_vrel"].append(np.linalg.norm(tip_v - hv))
        log["att_err"].append(angle_between_rotations(tm.R[k] @ R_BD, R)); log["w_err"].append(np.linalg.norm(R.T @ (tm.R[k] @ R_BD) @ wd_d - w))
        log["p"].append(p.copy()); log["v"].append(v.copy()); log["p_ref"].append(ref["p"][k].copy()); log["dist_cm"].append(np.linalg.norm(p))
        if k == N:
            break
        # --- control
        u = cp.mass * (ref["a"][k] + Kd * (ref["v"][k] - v) + Kp * (ref["p"][k] - p) - cw_accel(p, v, n))
        u = _sat(u, cp.F_max)
        tau, _, _ = attitude_control(R, w, Rd, wd_d, wdd_d, cp)
        log["u"].append(u.copy()); log["tau"].append(tau.copy())
        # --- dinámica (RK4 con control constante)
        def fT(pp, vv):
            return vv, cw_accel(pp, vv, n) + u / cp.mass
        k1p, k1v = fT(p, v); k2p, k2v = fT(p + 0.5 * dt * k1p, v + 0.5 * dt * k1v)
        k3p, k3v = fT(p + 0.5 * dt * k2p, v + 0.5 * dt * k2v); k4p, k4v = fT(p + dt * k3p, v + dt * k3v)
        p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p); v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)

        def fR(Rm, wm):
            return Rm @ hat(wm), np.linalg.solve(cp.I, -np.cross(wm, cp.I @ wm) + tau)
        a1, b1 = fR(R, w); a2, b2 = fR(R + 0.5 * dt * a1, w + 0.5 * dt * b1)
        a3, b3 = fR(R + 0.5 * dt * a2, w + 0.5 * dt * b2); a4, b4 = fR(R + dt * a3, w + dt * b3)
        R = orthonormalize(R + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)); w = w + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
    out = {k: np.array(vv) for k, vv in log.items()}
    out.update(t=t, ref=ref, tm=tm, dt=dt, tl=tl, cp=cp, w0=np.array(w0, float), n=n)
    out["dv"] = float(np.sum(np.linalg.norm(out["u"], axis=1)) * dt / cp.mass)          # presupuesto de Delta-v [m/s]
    out["sat_frac"] = float(np.mean(np.linalg.norm(out["u"], axis=1) >= cp.F_max - 1e-9))
    return out


def capture_metrics(sim, tol_p=0.05, tol_v=0.03, tol_att_deg=3.0, tol_w_deg=0.5):
    """Evalúa las condiciones de captura en el instante final de la aproximación."""
    e_p, e_v = sim["tip_err"][-1], sim["tip_vrel"][-1]
    e_a, e_w = np.rad2deg(sim["att_err"][-1]), np.rad2deg(sim["w_err"][-1])
    return dict(pos=float(e_p), vel=float(e_v), att=float(e_a), rate=float(e_w),
                ok=bool(e_p <= tol_p and e_v <= tol_v and e_a <= tol_att_deg and e_w <= tol_w_deg))
