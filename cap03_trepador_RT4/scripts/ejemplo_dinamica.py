"""Ejemplo: IK numérica (DLS), dinámica Newton-Euler de una pata y reparto de fuerzas de agarre."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt4 import RobotRT4, Limb, LimbDynamics, ik_dls, distribute_forces, body_balance_residual, ContactLimits

np.set_printoptions(precision=3, suppress=True, linewidth=140)
limb, dyn = Limb(), LimbDynamics(Limb())

# 1) IK numérica a partir de una semilla cercana, comparada con la analítica
q_true = np.deg2rad([20, 10, 70, 40, 60, -30])
T_des = limb.fk(q_true)
r = ik_dls(limb, T_des, q_true + 0.25, modo="adaptativo")
print(f"DLS: convergió={r.converged} en {r.iterations} iteraciones, error final={r.error:.1e}")
print("q DLS [°] =", np.rad2deg(r.q).round(2), "| q analítica más cercana [°] =",
      np.rad2deg(min(limb.ik(T_des), key=lambda s: np.linalg.norm(s - r.q))).round(2))

# 2) Dinámica: pares estáticos y matriz de masa
g_lab = np.array([0.0, -9.81, 0.0])                      # gravedad en el marco de la pata (ejemplo)
print("\nPar para sostener la pata con gravedad [N m]:", dyn.gravity_torque(q_true, g_lab))
M = dyn.mass_matrix(q_true)
print("Matriz de masa (diagonal) [kg m^2]:", np.diag(M), "| definida positiva:", bool(np.linalg.eigvalsh(M).min() > 0))
qdd = dyn.forward_dynamics(q_true, np.zeros(6), tau=np.array([2.0, 0, 0, 0, 0, 0]))
print("Aceleración con 2 N m en la articulación 1 (sin gravedad) [rad/s^2]:", qdd)

# 3) Reparto de fuerzas de agarre con 3 y 4 anclajes (gravedad de laboratorio sobre pared vertical)
robot = RobotRT4()
T_WB, anchors = robot.nominal_body_pose(), robot.nominal_anchors()
q, _ = robot.stance_ik(T_WB, anchors)
lim = ContactLimits()
for anc in ([0, 1, 2, 3], [1, 2, 3]):
    for metodo in ("minnorm", "torque"):
        res = distribute_forces(robot, T_WB, q, anc, metodo=metodo, limits=lim)
        print(f"\nanclajes={anc} criterio={metodo}: |F| por anclaje [N]={np.linalg.norm(res['F'][:, :3], axis=1).round(1)}, "
              f"par máx={res['tau_max_usado']:.1f} N m (límite {lim.tau_max}), contacto ok={res['contacto_ok']}, motores ok={res['motores_ok']}, "
              f"balance del cuerpo={body_balance_residual(robot, T_WB, q, res):.1e}")
