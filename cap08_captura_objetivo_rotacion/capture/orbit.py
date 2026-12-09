"""Movimiento relativo orbital: ecuaciones de Clohessy-Wiltshire (Hill), matriz de transición, transferencias de
dos impulsos y propagación Kepleriana no lineal para validar la linealización.

Marco LVLH centrado en el objetivo (órbita circular): x radial (hacia afuera), y a lo largo de la trayectoria,
z normal al plano orbital.  Velocidad angular del marco: w_L = n z.
"""
from __future__ import annotations
import numpy as np

MU = 3.986004418e14       # [m^3/s^2]
RE = 6378137.0            # [m]

__all__ = ["MU", "RE", "mean_motion", "cw_accel", "cw_stm", "cw_propagate", "two_impulse", "kepler_rk4",
           "lvlh_rotation", "inertial_to_lvlh", "lvlh_to_inertial", "circular_state"]


def mean_motion(a: float) -> float:
    return float(np.sqrt(MU / a ** 3))


def cw_accel(p, v, n: float):
    """Aceleración relativa sin empuje:  x'' = 3n²x + 2n y',  y'' = -2n x',  z'' = -n² z."""
    return np.array([3 * n * n * p[0] + 2 * n * v[1], -2 * n * v[0], -n * n * p[2]])


def cw_stm(n: float, t: float):
    """Bloques (Φrr, Φrv, Φvr, Φvv) de la matriz de transición de CW."""
    s, c = np.sin(n * t), np.cos(n * t)
    Prr = np.array([[4 - 3 * c, 0, 0], [6 * (s - n * t), 1, 0], [0, 0, c]])
    Prv = np.array([[s / n, 2 * (1 - c) / n, 0], [-2 * (1 - c) / n, (4 * s - 3 * n * t) / n, 0], [0, 0, s / n]])
    Pvr = np.array([[3 * n * s, 0, 0], [-6 * n * (1 - c), 0, 0], [0, 0, -n * s]])
    Pvv = np.array([[c, 2 * s, 0], [-2 * s, 4 * c - 3, 0], [0, 0, c]])
    return Prr, Prv, Pvr, Pvv


def cw_propagate(p0, v0, n: float, t: float):
    Prr, Prv, Pvr, Pvv = cw_stm(n, t)
    return Prr @ p0 + Prv @ v0, Pvr @ p0 + Pvv @ v0


def two_impulse(p0, v0, pf, T: float, n: float):
    """Transferencia de dos impulsos de p0 a pf en un tiempo T. Devuelve (dv1, dv2, v_llegada_antes_de_frenar)."""
    Prr, Prv, Pvr, Pvv = cw_stm(n, T)
    v0_plus = np.linalg.solve(Prv, np.asarray(pf, float) - Prr @ np.asarray(p0, float))
    dv1 = v0_plus - np.asarray(v0, float)
    vT = Pvr @ np.asarray(p0, float) + Pvv @ v0_plus
    return dv1, -vT, vT


def _acc(r):
    return -MU * r / np.linalg.norm(r) ** 3


def kepler_rk4(r, v, T: float, dt: float = 5.0):
    """Propagación de dos cuerpos (RK4). Devuelve (r, v) tras T segundos."""
    r = np.array(r, float); v = np.array(v, float); t = 0.0
    while t < T - 1e-9:
        h = min(dt, T - t)
        k1r, k1v = v, _acc(r)
        k2r, k2v = v + 0.5 * h * k1v, _acc(r + 0.5 * h * k1r)
        k3r, k3v = v + 0.5 * h * k2v, _acc(r + 0.5 * h * k2r)
        k4r, k4v = v + h * k3v, _acc(r + h * k3r)
        r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r); v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v); t += h
    return r, v


def lvlh_rotation(r_t, v_t):
    """Matriz R_LI (inercial -> LVLH) y velocidad angular del marco (en LVLH) para el objetivo (r_t, v_t)."""
    x = r_t / np.linalg.norm(r_t); h = np.cross(r_t, v_t); z = h / np.linalg.norm(h); y = np.cross(z, x)
    R = np.vstack([x, y, z]); w = np.array([0, 0, np.linalg.norm(h) / np.dot(r_t, r_t)])
    return R, w


def inertial_to_lvlh(r_t, v_t, r_c, v_c):
    R, w = lvlh_rotation(r_t, v_t)
    p = R @ (r_c - r_t); v = R @ (v_c - v_t) - np.cross(w, p)
    return p, v


def lvlh_to_inertial(r_t, v_t, p, v):
    R, w = lvlh_rotation(r_t, v_t)
    return r_t + R.T @ p, v_t + R.T @ (v + np.cross(w, p))


def circular_state(a: float, phase: float = 0.0):
    n = mean_motion(a)
    r = a * np.array([np.cos(phase), np.sin(phase), 0.0]); v = a * n * np.array([-np.sin(phase), np.cos(phase), 0.0])
    return r, v
