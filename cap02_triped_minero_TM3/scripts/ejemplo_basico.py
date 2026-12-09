"""Ejemplo mínimo: FK, IK analítica (4 soluciones), cono de garra, cadena cerrada y movilidad del RT-3."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt3 import RobotRT3, Leg
from rt3.topology import mobility_formula, numeric_mobility

np.set_printoptions(precision=4, suppress=True)
leg = Leg()

# 1) Cinemática directa de una pata
q = np.deg2rad([20, 12, -92])
print("pie [m]:", leg.foot(q).round(4), "| aproximación:", leg.approach(q).round(3))

# 2) Cinemática inversa: hasta 4 soluciones, todas reproducen la posición
for k, s in enumerate(leg.ik(leg.foot(q), only_valid=False), 1):
    ang = np.rad2deg(np.arccos(leg.approach(s) @ [0, 0, -1]))
    print(f"sol {k}: q[°] = {np.rad2deg(s).round(1)}  límites={leg.within_limits(s)}  ángulo a la vertical={ang:.0f}°")

# 3) Jacobiano y manipulabilidad (forma cerrada det J = -L1 L2 sin q3 (a0 + rho))
print("manipulabilidad w =", round(leg.manipulability(q), 4), "| det J cerrado =", round(leg.det_jacobian(q), 4))

# 4) Robot completo: cadena cerrada con tres anclajes y movilidad
R = RobotRT3(); T, A = R.nominal_body_pose(), R.nominal_anchors()
q_all, ok = R.stance_ik(T, A)
print("\nPostura nominal alcanzable:", ok, "| residuo de cierre =", R.closed_chain_residual(T, q_all, A))
print("q de la pata 1 [°]:", np.rad2deg(q_all[0]).round(1))
for modo in ("S", "lock"):
    for k in (1, 2, 3):
        print(modo, k, "Grübler:", mobility_formula(k, modo)["M"], "| numérico:", numeric_mobility(R, T, q_all, A, range(k), modo))
