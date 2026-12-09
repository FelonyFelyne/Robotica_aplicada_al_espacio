"""Ciclo de ensamblaje completo (recoger -> colocar -> acoplar -> alternar agarre).   python scripts/ejemplo_ciclo_ensamblaje.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iw7 import CubeLattice, Port, IW7
from iw7.gait import step
from iw7.assembly import pick_and_place

lat = CubeLattice.box(8, 3, 2)
robot = IW7(lattice=lat)
top = lambda i, j, k=2: Port((i, j, k), (0, 0, 1))
base, tool = top(4, 1), top(2, 1)
T_W0 = lat.base_pose(base)
q = robot.best_docked(T_W0, tool)["q"]

depot, site = (1, 1, 2), (5, 1, 2)                              # cubo en el depósito y celda de destino
r = pick_and_place(robot, T_W0, q, depot, site)
print("recoger y colocar ok =", r["ok"], "| agarre de recogida g =", r["pick"]["g"], "| agarre de colocación g =", r["place"]["g"])

lat.add_cell(site)                                              # el cubo suelta y pasa a formar parte de la estructura
goal = top(6, 1, 3)                                             # nodo superior del cubo recién colocado
s = step(robot, T_W0, r["q_place"], goal)
print("acoplar al nodo nuevo ok =", s["ok"], "| margen mínimo =", round(s["margin"], 2))
T_W0b, qb = robot.swap_base(T_W0, s["q_end"])                   # alternar agarre: el extremo B es ahora la base
print("nueva base en el nodo", goal.node, "-> q' [°] =", np.rad2deg(qb).round(0))
