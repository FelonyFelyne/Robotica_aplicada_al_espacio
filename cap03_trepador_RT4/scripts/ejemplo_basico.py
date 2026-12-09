"""Ejemplo mínimo: FK, IK analítica, cierre de cadena y Jacobiano de una extremidad del RT-4."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt4 import RobotRT4, Limb, hom
from rt4.transforms import pose_error

np.set_printoptions(precision=4, suppress=True)
limb = Limb()

# 1) Cinemática directa
q = np.deg2rad([20, 10, 70, 40, 60, -30])
T = limb.fk(q)
print("Pose de la herramienta (marco de montaje):\n", T)

# 2) Cinemática inversa: hasta 8 soluciones, todas reproducen T
for k, s in enumerate(limb.ik(T, only_valid=False), 1):
    print(f"sol {k}: q[°] = {np.rad2deg(s).round(1)}   error = {np.linalg.norm(pose_error(T, limb.fk(s))):.1e}")

# 3) Jacobiano y manipulabilidad
J = limb.jacobian(q)
print("\nJacobiano 6x6 (v; w):\n", J)
print("manipulabilidad w =", round(limb.manipulability(q), 4), "| cond(J) =", round(np.linalg.cond(J), 1))

# 4) Robot completo: postura con 4 anclajes (cadena cerrada)
robot = RobotRT4()
T_WB, anchors = robot.nominal_body_pose(), robot.nominal_anchors()
q_all, ok = robot.stance_ik(T_WB, anchors)
print("\nPostura nominal alcanzable:", ok, "| residuo de cierre =", robot.closed_chain_residual(T_WB, q_all, anchors))
print("q de la pata 1 [°]:", np.rad2deg(q_all[0]).round(1))
