"""Pruebas numéricas del paquete rt4.  Ejecutar:  python -m pytest -q   (o)   python tests/test_rt4.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt4 import RobotRT4, Limb, hom, wrap, exp_so3, log_so3, euler_zyz, rot_z, rot_y, pose_error
from rt4.gait import crawl_cycle
from rt4.dynamics import FreeFloating
from rt4 import ik_dls, LimbDynamics, distribute_forces, body_balance_residual


def test_exp_log_so3():
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = rng.normal(size=3); w *= rng.uniform(0.01, 3.0) / np.linalg.norm(w)
        assert np.allclose(log_so3(exp_so3(w)), w, atol=1e-9)


def test_euler_zyz_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, c = rng.uniform(-np.pi, np.pi, 2); b = rng.uniform(0.05, np.pi - 0.05)
        R = rot_z(a) @ rot_y(b) @ rot_z(c)
        for sg in (+1, -1):
            A, B, C = euler_zyz(R, sg)
            assert np.allclose(rot_z(A) @ rot_y(B) @ rot_z(C), R, atol=1e-9)


def test_ik_reproduce_pose_y_recupera_q():
    rng = np.random.default_rng(2); L = Limb()
    for _ in range(500):
        q = L.random_q(rng); T = L.fk(q); sols = L.ik(T)
        assert sols, "sin solución"
        assert all(np.linalg.norm(pose_error(T, L.fk(s))) < 1e-8 for s in sols)
        assert min(np.linalg.norm(wrap(s - q)) for s in sols) < 1e-6      # la q original aparece


def test_jacobiano_vs_diferencias_finitas():
    rng = np.random.default_rng(3); L = Limb(); e = 1e-6
    q = L.random_q(rng); J = L.jacobian(q)
    Jn = np.zeros((3, 6))
    for i in range(6):
        d = np.zeros(6); d[i] = e
        Jn[:, i] = (L.fk(q + d)[:3, 3] - L.fk(q - d)[:3, 3]) / (2 * e)
    assert np.allclose(J[:3], Jn, atol=1e-7)


def test_cadena_cerrada_postura_nominal():
    R = RobotRT4(); T = R.nominal_body_pose(); A = R.nominal_anchors()
    q, ok = R.stance_ik(T, A)
    assert ok and R.closed_chain_residual(T, q, A) < 1e-9
    assert abs(R.support_polygon_area(A) - 1.44) < 1e-9          # (2*0.6)^2


def test_marcha_alcanzable_y_continua():
    R = RobotRT4(); T, A = R.nominal_body_pose(), R.nominal_anchors()
    fr = crawl_cycle(R, T, A, step=(0, 0.15, 0))
    assert all(f["ok"] for f in fr) and max(f["salto"] for f in fr) < 0.1
    fr2 = crawl_cycle(R, T, A, step=(0, 0.20, 0))              # alcanzable solo con cambio de rama de la IK -> no válido
    assert not all(f["ok"] for f in fr2) and max(f["salto"] for f in fr2) > 3.0


def test_conservacion_centro_de_masa_base_libre():
    R = RobotRT4(); ff = FreeFloating(R)
    q0, _ = R.stance_ik(R.nominal_body_pose(), R.nominal_anchors())
    N, dt = 400, 0.02; t = np.arange(N) * dt
    qt = np.repeat(q0[None], N, axis=0)
    qt[:, 0, 0] += 0.6 * np.sin(2 * np.pi * t / 5); qt[:, 0, 2] += 0.4 * np.sin(2 * np.pi * t / 2.5)
    _, coms = ff.simulate(hom(None, [0, 0, 0]), qt, dt)
    assert np.abs(coms - coms[0]).max() < 5e-4                    # < 0,5 mm (error de integración)


def test_ik_dls_converge_cerca_y_coincide_con_fk():
    rng = np.random.default_rng(10); L = Limb(); ok = 0; N = 200
    for _ in range(N):
        qt = L.random_q(rng); Td = L.fk(qt)
        q0 = np.clip(qt + rng.normal(0, 0.3, 6), L.p.q_min, L.p.q_max)
        r = ik_dls(L, Td, q0, modo="adaptativo")
        if r.converged:
            ok += 1
            assert np.linalg.norm(pose_error(Td, L.fk(r.q))) < 1e-7
    assert ok / N > 0.95


def test_dinamica_gravedad_igual_a_gradiente_de_energia_potencial():
    rng = np.random.default_rng(11); L = Limb(); D = LimbDynamics(L); g = np.array([0, -9.81, 0.0])
    q = L.random_q(rng); tau = D.gravity_torque(q, g); e = 1e-6
    dV = np.array([(D.energy(q + e * np.eye(6)[i], np.zeros(6), g)[1] - D.energy(q - e * np.eye(6)[i], np.zeros(6), g)[1]) / (2 * e) for i in range(6)])
    assert np.allclose(tau, dV, atol=1e-6)


def test_dinamica_balance_de_potencia_y_matriz_de_masa():
    L = Limb(); D = LimbDynamics(L); g = np.array([0, -9.81, 0.0])
    q0 = np.deg2rad([10, -20, 90, 20, 50, 10]); A = np.array([.5, .4, .6, .7, .3, .9]); w = np.array([1.1, .8, 1.3, .9, 1.7, .6])
    traj = lambda t: (q0 + A * np.sin(w * t), A * w * np.cos(w * t), -A * w * w * np.sin(w * t))
    for t in np.linspace(0.1, 3, 8):
        q, qd, qdd = traj(t); tau = D.inverse_dynamics(q, qd, qdd, -g); h = 1e-5
        dE = (sum(D.energy(*traj(t + h)[:2], g)) - sum(D.energy(*traj(t - h)[:2], g))) / (2 * h)
        assert abs(tau @ qd - dE) < 1e-6
    M = D.mass_matrix(q0)
    assert np.allclose(M, M.T, atol=1e-10) and np.linalg.eigvalsh(M).min() > 0


def test_reparto_de_agarre_equilibrio_y_balance_del_cuerpo():
    R = RobotRT4(); T = R.nominal_body_pose(); A = R.nominal_anchors(); q, _ = R.stance_ik(T, A)
    for anc in ([0, 1, 2, 3], [1, 2, 3]):
        for met in ("minnorm", "torque"):
            res = distribute_forces(R, T, q, anc, metodo=met)
            assert res["residuo"] < 1e-8                                   # equilibrio global
            assert body_balance_residual(R, T, q, res) < 1e-6             # comprobación independiente (Newton-Euler)
    a = distribute_forces(R, T, q, [1, 2, 3], metodo="torque"); b = distribute_forces(R, T, q, [1, 2, 3], metodo="minnorm")
    assert a["tau_max_usado"] < b["tau_max_usado"]                         # el reparto por par exige menos a los motores
    z = distribute_forces(R, T, q, [0, 1, 2, 3], g_vec=(0, 0, 0), metodo="torque")
    assert np.abs(z["F"]).max() < 1e-6                                     # microgravedad: sin carga de agarre


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK  ", name)
