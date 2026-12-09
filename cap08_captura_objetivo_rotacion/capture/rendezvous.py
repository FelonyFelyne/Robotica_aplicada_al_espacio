"""Acercamiento de largo alcance: saltos entre puntos de V-bar con dos impulsos (CW) y presupuesto de Delta-v."""
from __future__ import annotations
import numpy as np
from .orbit import two_impulse, cw_propagate, mean_motion, circular_state, lvlh_to_inertial, kepler_rk4, inertial_to_lvlh, RE

__all__ = ["vbar_hop", "hop_plan", "hop_nonlinear_miss", "dv_vs_time"]


def vbar_hop(y0: float, yf: float, T: float, n: float):
    """Salto en V-bar de y0 a yf (parte y llega en reposo relativo) en T segundos. Devuelve (|dv1|, |dv2|, dv1, dv2)."""
    dv1, dv2, _ = two_impulse(np.array([0, y0, 0.0]), np.zeros(3), np.array([0, yf, 0.0]), T, n)
    return float(np.linalg.norm(dv1)), float(np.linalg.norm(dv2)), dv1, dv2


def hop_plan(points, times, n: float):
    """Plan de varios saltos consecutivos en V-bar. points = [y0, y1, ...] y times = duración de cada salto."""
    out = []
    for (a, b), T in zip(zip(points[:-1], points[1:]), times):
        d1, d2, _, _ = vbar_hop(a, b, T, n)
        out.append(dict(de=a, a=b, T=T, dv1=d1, dv2=d2, dv=d1 + d2))
    return out


def hop_nonlinear_miss(y0: float, yf: float, T: float, altitude: float = 400e3):
    """Aplica el salto calculado con CW sobre el modelo kepleriano no lineal y devuelve el error final de posición [m]."""
    a = RE + altitude; n = mean_motion(a); rt, vt = circular_state(a)
    _, _, dv1, _ = vbar_hop(y0, yf, T, n)
    p0 = np.array([0, y0, 0.0]); rc, vc = lvlh_to_inertial(rt, vt, p0, dv1)
    rt1, vt1 = kepler_rk4(rt, vt, T, 5.0); rc1, vc1 = kepler_rk4(rc, vc, T, 5.0)
    p, _ = inertial_to_lvlh(rt1, vt1, rc1, vc1)
    return float(np.linalg.norm(p - np.array([0, yf, 0.0])))


def dv_vs_time(y0, yf, n, Ts):
    return np.array([sum(vbar_hop(y0, yf, T, n)[:2]) for T in Ts])
