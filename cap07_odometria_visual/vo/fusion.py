"""Fusión de incrementos en forma de información e integración de la pose SE(2) con propagación de covarianza."""
from __future__ import annotations
import numpy as np
from .transforms import wrap

CHI2_3_999 = 16.27       # χ²(3 gl) al 99.9 %
CHI2_2_99 = 9.21         # χ²(2 gl) al 99 %


def fuse_increments(d_w, Sig_w, meas, gate=True, gate_thr=CHI2_3_999, use_wheel=True):
    """Combina el incremento de ruedas (d_w, Σ_w) con mediciones visuales [(Δ_i, Λ_i)] (información en (Δx, Δy, Δψ)).

    Λ_f = Λ_w + Σ Λ_i ;  Δ_f = Λ_f⁻¹ (Λ_w Δ_w + Σ Λ_i Δ_i). Con `gate`, una medición cuya innovación respecto a la odometría
    supera el umbral χ² (con covarianza S = Σ_w + Λ_i⁻¹) se descarta. Devuelve (Δ, Σ, n_rechazadas)."""
    Lw = np.linalg.inv(Sig_w)
    Lf = Lw.copy() if use_wheel else np.zeros((3, 3))
    b = Lw @ d_w if use_wheel else np.zeros(3)
    rej = 0
    ref = np.array(d_w, float)
    for D, L in meas:
        if gate:
            nu = D - ref
            nu[2] = wrap(nu[2])
            S = Sig_w + np.linalg.inv(L + 1e-9 * np.eye(3))
            if nu @ np.linalg.solve(S, nu) > gate_thr:
                rej += 1
                continue
        Dc = np.array(D, float)
        Dc[2] = ref[2] + wrap(Dc[2] - ref[2])
        Lf = Lf + L
        b = b + L @ Dc
    if not np.any(Lf):
        return np.array(d_w, float), Sig_w, rej
    Sig = np.linalg.inv(Lf + 1e-12 * np.eye(3))
    return Sig @ b, Sig, rej


def integrate(p, P, d, Sig):
    """p' = p ⊕ d con propagación P' = F P Fᵀ + G Σ Gᵀ (poses y covarianzas en SE(2))."""
    c, s = np.cos(p[2]), np.sin(p[2])
    F = np.array([[1, 0, -s * d[0] - c * d[1]], [0, 1, c * d[0] - s * d[1]], [0, 0, 1.0]])
    G = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    q = np.array([p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], wrap(p[2] + d[2])])
    return q, F @ P @ F.T + G @ Sig @ G.T


def nees(est, truth, P):
    e = np.array(est, float) - np.array(truth, float)
    e[2] = wrap(e[2])
    return float(e @ np.linalg.solve(P + 1e-12 * np.eye(3), e))
