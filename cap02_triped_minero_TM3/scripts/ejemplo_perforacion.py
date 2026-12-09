"""Tarea de minería: colocar la perforadora ventral sobre un punto y repartir la reacción en los anclajes."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt3 import RobotRT3
from rt3.contacts import grasp_matrix, distribute_forces, cone_margin

np.set_printoptions(precision=3, suppress=True)
R = RobotRT3(); A = R.nominal_anchors()
target = np.array([0.10, 0.05, 0.0])                      # punto de perforación sobre la superficie
for tilt in (0, 15, 30):                                  # inclinación del eje respecto de la normal
    axis = (np.sin(np.deg2rad(tilt)), 0.0, -np.cos(np.deg2rad(tilt)))
    T = R.body_pose_for_tool(target, axis)
    q, ok = R.stance_ik(T, A)
    print(f"inclinación {tilt:2d}°: alcanzable={ok}, cuerpo en {T[:3, 3].round(3)}")

T = R.body_pose_for_tool(target)
G = grasp_matrix(T[:3, 3], A)
tool = R.tool_point_world(T)
F = np.array([0.0, 0.0, 120.0])                           # reacción de la roca sobre la herramienta (empuje de 120 N)
w = np.concatenate([F, np.cross(tool - T[:3, 3], F) + [0, 0, 15.0]])   # + par de corte de 15 N·m
f = distribute_forces(G, w).reshape(3, 3)
for i, fi in enumerate(f):
    print(f"anclaje {i + 1}: f = {fi}  margen de adherencia = {cone_margin(fi, A[i].n, mu=0.6, f_pull=200.0):.0f} N")
