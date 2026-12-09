"""Objetivo no cooperativo: sólido rígido en rotación libre (ecuaciones de Euler) y cinemática del punto de agarre."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .rotation import hat, orthonormalize

__all__ = ["Target", "euler_rhs", "propagate_attitude", "invariants", "handle_state_inertial", "to_lvlh",
           "axisymmetric_omega", "TumbleHistory"]


@dataclass
class Target:
    mass: float = 1500.0
    I: np.ndarray = field(default_factory=lambda: np.diag([1400.0, 1650.0, 800.0]))   # ejes principales
    r_h: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))        # punto de agarre (cuerpo)
    a_h: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))        # eje de aproximación (sale del objetivo)
    dims: tuple = (2.0, 1.5, 3.0)

    def box_points(self):
        """Centros de las seis caras del paralelepípedo (candidatos de agarre) en el marco del cuerpo."""
        a, b, c = [d / 2 for d in self.dims]
        return {"+x": np.array([a, 0, 0]), "-x": np.array([-a, 0, 0]), "+y": np.array([0, b, 0]),
                "-y": np.array([0, -b, 0]), "+z": np.array([0, 0, c]), "-z": np.array([0, 0, -c])}


def euler_rhs(w, I):
    """Rotación libre: I w' = - w x (I w)."""
    return np.linalg.solve(I, -np.cross(w, I @ w))


def invariants(I, w):
    """Energía cinética de rotación y módulo del momento angular (ambos constantes sin pares)."""
    return float(0.5 * w @ I @ w), float(np.linalg.norm(I @ w))


@dataclass
class TumbleHistory:
    t: np.ndarray; R: np.ndarray; w: np.ndarray; wd: np.ndarray


def propagate_attitude(I, R0, w0, dt: float, N: int) -> TumbleHistory:
    """Integra (R, w) con RK4 durante N pasos de dt. R = R_IB (cuerpo -> inercial), w en ejes del cuerpo."""
    R = np.array(R0, float); w = np.array(w0, float)
    Rs, ws, wds = [R.copy()], [w.copy()], [euler_rhs(w, I)]
    for _ in range(N):
        def f(Rm, wm):
            return Rm @ hat(wm), euler_rhs(wm, I)
        k1R, k1w = f(R, w)
        k2R, k2w = f(R + 0.5 * dt * k1R, w + 0.5 * dt * k1w)
        k3R, k3w = f(R + 0.5 * dt * k2R, w + 0.5 * dt * k2w)
        k4R, k4w = f(R + dt * k3R, w + dt * k3w)
        R = orthonormalize(R + dt / 6 * (k1R + 2 * k2R + 2 * k3R + k4R)); w = w + dt / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
        Rs.append(R.copy()); ws.append(w.copy()); wds.append(euler_rhs(w, I))
    return TumbleHistory(np.arange(N + 1) * dt, np.array(Rs), np.array(ws), np.array(wds))


def axisymmetric_omega(I_t: float, I_3: float, w0, t):
    """Solución analítica con I1 = I2 = I_t: w3 constante y (w1, w2) gira a Omega = (I3 - It)/It * w3."""
    w0 = np.asarray(w0, float); Om = (I_3 - I_t) / I_t * w0[2]; wp = np.hypot(w0[0], w0[1]); ph = np.arctan2(w0[1], w0[0])
    t = np.asarray(t, float)
    return np.column_stack([wp * np.cos(Om * t + ph), wp * np.sin(Om * t + ph), np.full_like(t, w0[2])])


def handle_state_inertial(R, w, wd, rho):
    """Posición, velocidad y aceleración (inerciales, respecto del CdM del objetivo) de un punto fijo al cuerpo (rho)."""
    rho = np.asarray(rho, float)
    return R @ rho, R @ np.cross(w, rho), R @ (np.cross(wd, rho) + np.cross(w, np.cross(w, rho)))


def to_lvlh(p_I, v_I, a_I, t: float, n: float):
    """Pasa (p, v, a) del marco inercial al LVLH que gira con velocidad n alrededor de z (órbita circular, R_LI = Rz(-n t))."""
    c, s = np.cos(n * t), np.sin(n * t)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]); wL = np.array([0, 0, n])
    p = R @ p_I; v = R @ v_I - np.cross(wL, p); a = R @ a_I - 2 * np.cross(wL, v) - np.cross(wL, np.cross(wL, p))
    return p, v, a
