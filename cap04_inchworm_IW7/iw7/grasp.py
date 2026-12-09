"""Fuerzas de agarre: precarga mínima de pinza (cubo) y de anclaje (nodo) para resistir las cargas dinámicas.

Modelo de interfaz (el mismo para la pinza que sujeta un cubo y para el módulo anclado a un nodo):
cuatro almohadillas con fricción de Coulomb (coeficiente mu) en las esquinas (±s, ±s) de la placa, y un mecanismo
(pinza, cerrojo o vacío) que las aprieta con una PRECARGA total P. El marco de la interfaz tiene z hacia el
cuerpo sujeto (compresión positiva) y origen en el centro de la placa.

Se transmite el torsor (F, M): fuerza F y momento M respecto del centro de la placa, que la placa ejerce sobre
el cuerpo sujeto. Reparto en las 4 almohadillas k = (x_k, y_k):

  normal    N_k = P/4 + F_z/4 + ( y_k M_x - x_k M_y ) / (4 s^2)        (>= 0: sin despegue)
  tangente  t_k = F_t/4 + ( M_z / (4 rho^2) ) (e_z x r_k),   rho^2 = 2 s^2
  fricción  |t_k| <= mu N_k

La precarga mínima es  P_req = 4 max( 0, max_k ( |t_k|/mu - N_k^0 ) ),  N_k^0 = N_k con P = 0, y se aplica un
factor de seguridad SF. Se reporta también el margen frente a la precarga disponible P_disp.
"""
from __future__ import annotations
import numpy as np
from .transforms import hom

FLIP_R = np.diag([1.0, -1.0, -1.0])      # Rx(pi): del marco de la placa anclada (z0 hacia el brazo) al de interfaz (z hacia la estructura)


def pad_positions(s: float):
    return np.array([[s, s], [-s, s], [-s, -s], [s, -s]])


def pad_loads(F, M, P: float, s: float):
    """Normal y tangente en cada almohadilla para precarga P. Devuelve (N (4,), t (4,2))."""
    F, M = np.asarray(F, float), np.asarray(M, float)
    xy = pad_positions(s)
    N = P / 4 + F[2] / 4 + (xy[:, 1] * M[0] - xy[:, 0] * M[1]) / (4 * s ** 2)
    rho2 = 2 * s ** 2
    t = F[:2] / 4 + (M[2] / (4 * rho2)) * np.column_stack([-xy[:, 1], xy[:, 0]])
    return N, t


def required_preload(F, M, s: float = 0.15, mu: float = 0.35) -> float:
    """Precarga total mínima P_req (N) para que ninguna almohadilla se despegue ni deslice."""
    N0, t = pad_loads(F, M, 0.0, s)
    return float(4.0 * max(0.0, np.max(np.linalg.norm(t, axis=1) / mu - N0)))


def cube_wrench_on_gripper(m_cube, edge, a_o7, w7, al7, R7, g=np.zeros(3)):
    """Torsor que la placa libre debe ejercer sobre el cubo (marco 7, respecto del centro de la placa).

    El cubo es un sólido que se mueve con la placa: su centro está a l/2 a lo largo de z7. Fuerza = m (a_c - g);
    momento respecto de la placa = I al + w x I w + r_c x F, con I = m l^2/6 (cubo macizo).
    """
    z7 = R7[:, 2]
    rc = 0.5 * edge * z7
    a_c = a_o7 + np.cross(al7, rc) + np.cross(w7, np.cross(w7, rc))
    F = m_cube * (a_c - g)
    I = m_cube * edge ** 2 / 6.0
    M = I * al7 + np.cross(w7, I * w7) + np.cross(rc, F)
    return R7.T @ F, R7.T @ M


def dock_wrench(F_base, M_base):
    """Torsor del brazo sobre la estructura en el nodo anclado, en el marco de interfaz (z hacia la estructura)."""
    return FLIP_R @ np.asarray(F_base, float), FLIP_R @ np.asarray(M_base, float)


def preload_history(run, m_cube=0.0, edge=0.5, s_grip=0.15, s_dock=0.20, mu=0.35, g=np.zeros(3)):
    """Precargas requeridas a lo largo de un movimiento muestreado con `evaluate_motion`."""
    P_dock = []
    P_cube = []
    for F, M, a, w, al, R in zip(run["F"], run["M"], run["a_o7"], run["w7"], run["al7"], run["R7"]):
        Fd, Md = dock_wrench(F, M)
        P_dock.append(required_preload(Fd, Md, s_dock, mu))
        if m_cube > 0:
            Fc, Mc = cube_wrench_on_gripper(m_cube, edge, a, w, al, R, g)
            P_cube.append(required_preload(Fc, Mc, s_grip, mu))
    return np.array(P_cube), np.array(P_dock)
