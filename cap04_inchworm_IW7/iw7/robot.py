"""Robot IW-7: brazo simétrico 7R + red cúbica. Extremo base (anclado) y extremo libre.

Estado mínimo del robot:  (T_W0, q)
  T_W0 : pose del marco 0 (placa del extremo ANCLADO, z0 hacia el interior del brazo) en el mundo.
  q    : 7 ángulos articulares medidos desde ese extremo.
Para "alternar el agarre" (el extremo libre pasa a ser el base) se usa `swap_base`.
"""
from __future__ import annotations
import numpy as np
from .transforms import inv_hom, wrap
from .arm import Arm, ArmParams
from .lattice import CubeLattice, Port, FLIP

R_LINK = 0.08          # radio equivalente de eslabones y módulos de agarre para colisiones [m]


class IW7:
    def __init__(self, arm: Arm | None = None, lattice: CubeLattice | None = None):
        self.arm = arm or Arm()
        self.lat = lattice or CubeLattice.box(3, 3, 2)

    # ------------------------------------------------------------ marcos en el mundo
    def frames_world(self, T_W0, q):
        return [T_W0 @ T for T in self.arm.frames(q)]

    def tool_world(self, T_W0, q):
        return T_W0 @ self.arm.fk(q)

    def swap_base(self, T_W0, q):
        """Alternar el agarre: el extremo libre (ya acoplado) pasa a ser la base.

        T_W0' = T_W7 F   y   q' = (q7, ..., q1)   con F = Rx(pi).  La forma física del brazo no cambia.
        """
        return self.tool_world(T_W0, q) @ FLIP, self.arm.reverse(q)

    # ------------------------------------------------------------ colisiones del brazo con la estructura
    def link_points(self, T_W0, q, n=8):
        """Puntos de muestreo del brazo (mundo), sin las zonas de las placas que tocan la superficie."""
        Ts = self.frames_world(T_W0, q)
        S, E, W, P7 = Ts[1][:3, 3], Ts[3][:3, 3], Ts[5][:3, 3], Ts[7][:3, 3]
        t = np.linspace(0.0, 1.0, n)[:, None]
        pts = [S + t * (E - S), E + t * (W - E), W + np.array([[0.0], [0.5]]) * (P7 - W)]
        return np.vstack(pts)

    def arm_clearance(self, T_W0, q, extra_cells=()):
        """Holgura mínima (m) entre el brazo y la estructura: >0 libre, <0 colisión."""
        lat = self.lat
        if extra_cells:
            lat = lat.copy()
            for c in extra_cells:
                lat.add_cell(c)
        return lat.clearance(self.link_points(T_W0, q)) - R_LINK

    # ------------------------------------------------------------ agarre doble (cadena cerrada)
    def docked_solutions(self, T_W0, tool_port: Port, n_psi: int = 48, check_collision: bool = True):
        """Todas las posturas válidas con ambos extremos acoplados: lista de dicts (k, psi, q, margen, w, holgura)."""
        out = []
        for k in range(4):
            T_tool = inv_hom(T_W0) @ self.lat.port_pose(tool_port, k)
            for psi, q in self.arm.ik_sweep(T_tool, n_psi):
                clr = self.arm_clearance(T_W0, q) if check_collision else np.inf
                if clr <= 0:
                    continue
                out.append(dict(k=k, psi=float(psi), q=q, margin=self.arm.limit_margin(q),
                                w=self.arm.manipulability(q), clearance=clr))
        return out

    def best_docked(self, T_W0, tool_port: Port, n_psi: int = 48, key="margin"):
        sols = self.docked_solutions(T_W0, tool_port, n_psi)
        return max(sols, key=lambda s: s[key]) if sols else None

    def feasible_psi_intervals(self, T_W0, tool_port: Port, k: int = 0, n_psi: int = 360, branch=None):
        """Para un puerto y un giro k: ángulos psi con solución dentro de límites (y sin colisión), por rama."""
        T_tool = inv_hom(T_W0) @ self.lat.port_pose(tool_port, k)
        psis = np.linspace(-np.pi, np.pi, n_psi, endpoint=False)
        ok = np.zeros((8, n_psi), bool)
        for i, psi in enumerate(psis):
            for b, q in enumerate(self.arm.ik(T_tool, psi, only_valid=False)):
                inside = bool(np.all(np.abs(q) <= self.arm.p.q_lim + 1e-9))
                ok[b, i] = inside and self.arm_clearance(T_W0, q) > 0
        return psis, ok
