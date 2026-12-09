"""Ejemplo mínimo: acoplar el IW-7 a dos nodos, dar un paso y alternar el agarre.   python scripts/ejemplo_basico.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iw7 import CubeLattice, Port, IW7
from iw7.gait import step

lat = CubeLattice.box(10, 3, 2)                       # estructura de 10x3x2 cubos de 0,5 m
robot = IW7(lattice=lat)
top = lambda i: Port((i, 1, 2), (0, 0, 1))            # nodos de la cara superior (normal +z)

base, tool = top(5), top(3)                           # pies separados 2 celdas (1,0 m)
T_W0 = lat.base_pose(base)                            # marco 0 del brazo anclado en `base`
dock = robot.best_docked(T_W0, tool)                  # postura con ambos extremos acoplados
print("q [°] =", np.rad2deg(dock["q"]).round(1), f"| margen = {dock['margin']:.2f}  w = {dock['w']:.3f}")

s = step(robot, T_W0, dock["q"], top(7), start_port=tool)     # el pie trasero salta al nodo 7
print(f"paso ok = {s['ok']}  giro de acoplamiento k = {s['k']}  arco h = {s['lift']} m  margen mínimo = {s['margin']:.2f}")

T_W0b, qb = robot.swap_base(T_W0, s["q_end"])         # alternar el agarre: ahora la base es el pie recién apoyado
print("q' [°] (cadena invertida) =", np.rad2deg(qb).round(1))
