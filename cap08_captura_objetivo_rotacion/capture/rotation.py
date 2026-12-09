"""Rotaciones: hat/vee, exponencial y logaritmo de SO(3), reortonormalización y ángulo entre rotaciones."""
from __future__ import annotations
import numpy as np

__all__ = ["hat", "vee", "exp_so3", "log_so3", "orthonormalize", "rot_z", "angle_between_rotations", "rotvec_to_R"]


def hat(w):
    w = np.asarray(w, float)
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def exp_so3(w):
    w = np.asarray(w, float); th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + hat(w)
    K = hat(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


rotvec_to_R = exp_so3


def log_so3(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-9:
        return vee((R - R.T) / 2)
    if np.pi - th < 1e-6:
        A = (R + np.eye(3)) / 2; i = int(np.argmax(np.diag(A))); v = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        return th * v / np.linalg.norm(v)
    return th / (2 * np.sin(th)) * vee(R - R.T)


def orthonormalize(R):
    U, _, Vt = np.linalg.svd(R)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def angle_between_rotations(R1, R2) -> float:
    """Ángulo (rad) de la rotación relativa R1^T R2."""
    return float(np.linalg.norm(log_so3(R1.T @ R2)))
