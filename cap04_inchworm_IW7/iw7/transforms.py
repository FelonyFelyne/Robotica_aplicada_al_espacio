"""Transformaciones homogéneas y utilidades de rotación.

Convención: matrices 4x4 T = [[R, p], [0, 1]]; T_a_b expresa el marco b en el marco a.
Denavit-Hartenberg *estándar*:  A_i = Rz(theta) Tz(d) Tx(a) Rx(alpha).
"""
from __future__ import annotations
import numpy as np

__all__ = ["rot_x", "rot_y", "rot_z", "hom", "inv_hom", "dh", "skew", "wrap",
           "exp_so3", "log_so3", "euler_zyz", "pose_error", "rot_axis", "cube_rotations", "slerp_R"]


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def hom(R=None, p=None) -> np.ndarray:
    """Construye T a partir de R (3x3) y p (3,)."""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def inv_hom(T: np.ndarray) -> np.ndarray:
    """Inversa cerrada de una transformación rígida: [R^T, -R^T p]."""
    R, p = T[:3, :3], T[:3, 3]
    return hom(R.T, -R.T @ p)


def dh(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Matriz DH estándar A = Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def skew(v) -> np.ndarray:
    """Matriz antisimétrica tal que skew(a) @ b = a x b."""
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def wrap(a):
    """Lleva ángulos a (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def exp_so3(w) -> np.ndarray:
    """Fórmula de Rodrigues: vector de rotación -> matriz R."""
    w = np.asarray(w, dtype=float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_so3(R: np.ndarray) -> np.ndarray:
    """Logaritmo de SO(3): R -> vector de rotación (eje * ángulo)."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if abs(th - np.pi) < 1e-6:                      # caso límite theta ~ pi
        B = (R + np.eye(3)) / 2
        k = np.sqrt(np.maximum(np.diag(B), 0))
        i = np.argmax(k)
        k = B[:, i] / k[i]
        return th * k / np.linalg.norm(k)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def euler_zyz(R: np.ndarray, sign: int = +1):
    """R = Rz(a) Ry(b) Rz(c)  ->  (a, b, c).  sign=+1: b en [0, pi]; sign=-1: b en [-pi, 0]."""
    s = np.hypot(R[0, 2], R[1, 2])
    if s < 1e-9:                                    # singularidad: b = 0 (o pi)
        if R[2, 2] > 0:
            return 0.0, 0.0, float(np.arctan2(R[1, 0], R[0, 0]))
        return 0.0, float(np.pi), float(-np.arctan2(-R[1, 0], -R[0, 0]))
    b = np.arctan2(sign * s, R[2, 2])
    a = np.arctan2(sign * R[1, 2], sign * R[0, 2])
    c = np.arctan2(sign * R[2, 1], -sign * R[2, 0])
    return float(a), float(b), float(c)


def pose_error(T_des: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Error de pose 6x1 [dp; dphi] expresado en el marco base (dphi = log(R_des R^T))."""
    dp = T_des[:3, 3] - T[:3, 3]
    dphi = log_so3(T_des[:3, :3] @ T[:3, :3].T)
    return np.concatenate([dp, dphi])


def rot_axis(axis, angle: float) -> np.ndarray:
    """Rotación de `angle` rad alrededor de un eje (no necesariamente unitario)."""
    axis = np.asarray(axis, dtype=float)
    return exp_so3(axis / np.linalg.norm(axis) * angle)


def cube_rotations() -> list:
    """Las 24 rotaciones propias que dejan invariante un cubo (grupo octaédrico O).

    Son las matrices de permutación con signos y det = +1: 6 caras que pueden apuntar
    hacia +z (eje de aproximación) x 4 giros de 90 grados alrededor de ese eje.
    """
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.zeros((3, 3))
            for col, (row, sg) in enumerate(zip(perm, signs)):
                R[row, col] = sg
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


def slerp_R(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    """Interpolación geodésica entre dos rotaciones: R(s) = exp(s log(R1 R0^T)) R0."""
    return exp_so3(s * log_so3(R1 @ R0.T)) @ R0
