"""IK numérica DLS frente a la analítica, Newton-Euler y reparto óptimo de fuerzas de agarre del RT-3."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt3 import RobotRT3, wrap
from rt3.ik_numeric import ik_dls
from rt3.newton_euler import AnchoredDynamics
from rt3.contacts import optimize_grip, cone_margin

np.set_printoptions(precision=3, suppress=True)
R = RobotRT3(); L = R.legs[0]; T = R.nominal_body_pose(); A = R.nominal_anchors()
q_nom, _ = R.stance_ik(T, A)

# 1) DLS frente a analítica: mismo objetivo, semilla a ~20° de la solución
q_true = np.deg2rad([15, 10, -80]); p = L.foot(q_true)
q_dls, info = ik_dls(L, p, q_true + np.deg2rad([20, -15, 20]))
print("DLS:", np.rad2deg(q_dls).round(2), "iter", info["iter"], "error", f"{info['error']:.1e}")
print("analíticas:", [np.rad2deg(s).round(2) for s in L.ik(p)])
print("objetivo inalcanzable -> mejor aproximación, error =",
      round(ik_dls(L, p * 3, q_true, max_iter=400)[1]["error"], 3), "m")

# 2) Estática con la perforadora: reparto de fuerzas de agarre y pares articulares
D = AnchoredDynamics(R); z = np.zeros((3, 3)); tool = R.tool_point_world(T)
F = np.array([80.0, 60.0, 120.0]); wext = (F, np.cross(tool - T[:3, 3], F) + [0, 0, 15.0])
G, rhs = D.balance(T, q_nom, z, z, [0, 1, 2], w_ext=wext)
f, s, info = optimize_grip(G, rhs, A, mu=0.6, f_pull=200.0)
for nombre, ff in (("mínima norma", info["f_min_norma"]), ("óptimo (LP)", f)):
    marg = [cone_margin(fi, A[i].n, 0.6, 200.0) for i, fi in enumerate(ff.reshape(3, 3))]
    print(f"{nombre:13s} márgenes por garra [N]: {np.round(marg, 1)}")
print("pares de las 3 patas [N·m]:\n", D.joint_torques(T, q_nom, z, z, [0, 1, 2], f))
