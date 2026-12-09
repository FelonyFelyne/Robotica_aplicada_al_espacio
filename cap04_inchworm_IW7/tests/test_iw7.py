"""Pruebas numéricas del paquete iw7.  Ejecutar:  python -m pytest -q   (o)   python tests/test_iw7.py"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iw7 import Arm, CubeLattice, Port, IW7, inv_hom, hom, wrap, pose_error, exp_so3, log_so3, euler_zyz, rot_z, rot_y
from iw7.transforms import cube_rotations
from iw7.lattice import FLIP
from iw7.gait import step, walk
from iw7.assembly import grasp_poses, pick_and_place
from iw7.dynamics import FloatingStructure

TOP = lambda i, j, k: Port((i, j, k), (0, 0, 1))
ARM = Arm()


def test_exp_log_so3():
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = rng.normal(size=3); w *= rng.uniform(0.01, 3.0) / np.linalg.norm(w)
        assert np.allclose(log_so3(exp_so3(w)), w, atol=1e-9)


def test_cube_rotation_group():
    G = cube_rotations()
    assert len(G) == 24
    assert all(np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1) for R in G)
    keys = {tuple(np.round(R, 6).ravel()) for R in G}
    assert len(keys) == 24
    for A in G[:6]:                                   # cerrado bajo producto
        for B in G:
            assert tuple(np.round(A @ B, 6).ravel()) in keys


def test_brazo_recto():
    assert np.allclose(ARM.fk(np.zeros(7))[:3, 3], [0, 0, ARM.p.total_length])


def test_ik_ocho_soluciones_reproducen_la_pose_y_recuperan_q():
    rng = np.random.default_rng(2)
    n_sol = 0
    for _ in range(300):
        q = ARM.random_q(rng); T = ARM.fk(q); psi = ARM.arm_angle(q)
        sols = ARM.ik(T, psi, only_valid=False)
        assert len(sols) == 8
        n_sol += len(sols)
        assert max(np.linalg.norm(pose_error(T, ARM.fk(s))) for s in sols) < 1e-8
        assert min(np.linalg.norm(s - q) for s in sols) < 1e-6


def test_movimiento_propio_psi_no_mueve_la_placa():
    rng = np.random.default_rng(3)
    q = ARM.random_q(rng); T = ARM.fk(q)
    for psi in np.linspace(-np.pi, np.pi, 25):
        for s in ARM.ik(T, psi, only_valid=False):
            assert np.linalg.norm(pose_error(T, ARM.fk(s))) < 1e-8


def test_jacobiano_diferencias_finitas():
    rng = np.random.default_rng(4)
    for _ in range(20):
        q = ARM.random_q(rng); J = ARM.jacobian(q); T = ARM.fk(q)
        for i in range(7):
            e = np.zeros(7); e[i] = 1e-6
            T2 = ARM.fk(q + e)
            v = (T2[:3, 3] - T[:3, 3]) / 1e-6
            w = log_so3(T2[:3, :3] @ T[:3, :3].T) / 1e-6
            assert np.allclose(J[:, i], np.r_[v, w], atol=1e-4)


def test_espacio_nulo_mueve_psi_sin_mover_la_placa():
    rng = np.random.default_rng(5)
    q = ARM.random_q(rng) * 0.5; T = ARM.fk(q); psi0 = ARM.arm_angle(q)
    for _ in range(200):                                          # integración en el espacio nulo
        qd = ARM.resolve_rates(q, np.zeros(6), qdot0=ARM.limit_gradient(q) * 40)
        q = q + 0.01 * qd
    assert np.linalg.norm(pose_error(T, ARM.fk(q))) < 5e-3
    assert abs(wrap(ARM.arm_angle(q) - psi0)) > 1e-3             # el codo sí se movió


def test_inversion_de_cadena():
    rng = np.random.default_rng(6)
    for _ in range(100):
        q = ARM.random_q(rng)
        T_inv = inv_hom(FLIP) @ inv_hom(ARM.fk(q)) @ FLIP
        assert np.linalg.norm(pose_error(T_inv, ARM.fk(ARM.reverse(q)))) < 1e-9


def test_puertos_de_un_cubo():
    lat = CubeLattice([(0, 0, 0)])
    assert len(lat.ports()) == 24                                 # 8 nodos x 3 caras
    for p in lat.ports():
        T = lat.port_pose(p, 1)
        assert np.allclose(T[:3, 2], -np.array(p.normal)) and np.isclose(np.linalg.det(T[:3, :3]), 1)


def test_alternar_agarre_conserva_la_forma():
    lat = CubeLattice.box(8, 3, 2); R = IW7(lattice=lat)
    Tb = lat.base_pose(TOP(4, 1, 2), 0)
    d = R.best_docked(Tb, TOP(2, 1, 2))
    assert d is not None
    Tw = R.frames_world(Tb, d["q"])
    Tb2, q2 = R.swap_base(Tb, d["q"])
    Tw2 = R.frames_world(Tb2, q2)
    assert np.allclose(Tw2[-1], Tb @ FLIP, atol=1e-9)             # la nueva herramienta es la vieja base
    assert np.allclose(Tw2[1][:3, 3], Tw[5][:3, 3], atol=1e-9)    # S' = W
    assert np.allclose(Tw2[3][:3, 3], Tw[3][:3, 3], atol=1e-9)    # el codo no se mueve


def test_paso_plano_llega_al_nodo():
    lat = CubeLattice.box(10, 3, 2); R = IW7(lattice=lat)
    base, tool = TOP(5, 1, 2), TOP(3, 1, 2)
    Tb = lat.base_pose(base, 0); d = R.best_docked(Tb, tool)
    s = step(R, Tb, d["q"], TOP(7, 1, 2), start_port=tool)
    assert s["ok"] and s["margin"] > 0.1
    T_end = Tb @ ARM.fk(s["q_end"])
    assert np.linalg.norm(pose_error(lat.port_pose(TOP(7, 1, 2), s["k"]), T_end)) < 1e-8
    qs = np.array([f["q"] for f in s["frames"]])
    assert np.abs(np.diff(qs, axis=0)).max() < np.deg2rad(36)      # continuidad articular
    assert np.all(np.abs(qs) <= ARM.p.q_lim + 1e-9)


def test_esquina_concava():
    cells = [(i, j, 0) for i in range(8) for j in range(3)] + [(0, j, k) for j in range(3) for k in range(1, 5)]
    lat = CubeLattice(cells); R = IW7(lattice=lat)
    F = lambda i: Port((i, 1, 1), (0, 0, 1)); W = lambda k: Port((1, 1, k), (1, 0, 0))
    Tb = lat.base_pose(F(4), 0); d = R.best_docked(Tb, F(2))
    steps, _ = walk(R, Tb, d["q"], F(4), F(2), [W(3), W(5)])
    assert all(s["ok"] for s in steps)


def test_agarres_del_cubo_son_24_distintos():
    P = grasp_poses((3, 1, 2), 0.5)
    assert len(P) == 24
    assert len({tuple(np.round(T[:3, 3], 6)) + tuple(np.round(T[:3, :3], 6).ravel()) for T in P}) == 24
    c = np.array([3.5, 1.5, 2.5]) * 0.5
    assert all(np.allclose(T[:3, 3] + 0.25 * T[:3, 2], c) for T in P)   # el centro del cubo está a l/2 de la placa


def test_recoger_y_colocar():
    lat = CubeLattice.box(8, 3, 2); R = IW7(lattice=lat)
    Tb = lat.base_pose(TOP(4, 1, 2), 0); d = R.best_docked(Tb, TOP(2, 1, 2))
    r = pick_and_place(R, Tb, d["q"], (1, 1, 2), (5, 1, 2))
    assert r["ok"]
    assert np.all(np.abs(np.array([x[0] for x in r["carry"]])) <= ARM.p.q_lim + 1e-9)


def test_estructura_flotante_conserva_momento_y_decae_con_la_masa():
    lat = CubeLattice.box(8, 3, 2); R = IW7(lattice=lat)
    base, tool = TOP(4, 1, 2), TOP(2, 1, 2)
    Tb = lat.base_pose(base, 0); d = R.best_docked(Tb, tool)
    s = step(R, Tb, d["q"], TOP(6, 1, 2), start_port=tool)
    qs = np.array([f["q"] for f in s["frames"]])
    out = []
    for sc in (1, 8):
        fs = FloatingStructure(R, base, 0, mass_scale=sc)
        poses, com = fs.simulate(qs, 4.0)
        out.append(fs.reaction(poses))
        assert np.linalg.norm(com[-1] - com[0]) < 0.05 * out[-1][0] + 1e-3      # el CdM global no deriva
    assert out[1][0] < 0.2 * out[0][0] and out[1][1] < 0.2 * out[0][1]
    J = fs.generalized_jacobian(fs.T_WB0, qs[3]); assert J.shape == (6, 7)



# ------------------------------------------------------------------------------------------------ IK numérica DLS
def test_dls_converge_y_reproduce_la_pose():
    from iw7.ik_numeric import ik_dls
    rng = np.random.default_rng(3)
    ok = 0
    for _ in range(30):
        q = ARM.random_q(rng)
        T = ARM.fk(q)
        r = ik_dls(ARM, T, np.clip(q + 0.2 * rng.normal(size=7), ARM.p.q_min, ARM.p.q_max), lam=0.01)
        if r["ok"]:
            ok += 1
            assert np.linalg.norm(pose_error(T, ARM.fk(r["q"]))) < 1e-5
            assert np.all(np.abs(r["q"]) <= ARM.p.q_lim + 1e-9)
    assert ok >= 25


def test_dls_cae_en_la_familia_analitica():
    from iw7.ik_numeric import ik_dls, branch_of
    rng = np.random.default_rng(4)
    n = 0
    for _ in range(20):
        q = ARM.random_q(rng)
        T = ARM.fk(q)
        r = ik_dls(ARM, T, np.clip(q + 0.15 * rng.normal(size=7), ARM.p.q_min, ARM.p.q_max), lam=0.0)
        if r["ok"]:
            b, d, _ = branch_of(ARM, T, r["q"])
            assert b is not None and d < 1e-4
            n += 1
    assert n >= 15


# ------------------------------------------------------------------------------------------------ Newton-Euler
def _dyn(payload=0.0):
    from iw7.newton_euler import LinkDynamics
    return LinkDynamics(ARM, payload=payload)


def test_ne_matriz_de_masa_simetrica_definida_y_igual_a_la_de_jacobianos():
    from iw7.newton_euler import mass_matrix, mass_matrix_jacobian
    rng = np.random.default_rng(5)
    dyn = _dyn(2.0)
    for _ in range(5):
        q = ARM.random_q(rng)
        M1, M2 = mass_matrix(ARM, dyn, q), mass_matrix_jacobian(ARM, dyn, q)
        assert np.allclose(M1, M2, atol=1e-9) and np.allclose(M1, M1.T, atol=1e-9)
        assert np.all(np.linalg.eigvalsh(0.5 * (M1 + M1.T)) > -1e-12)


def test_ne_gravedad_es_el_gradiente_de_la_energia_potencial():
    from iw7.newton_euler import inverse_dynamics, G_TIERRA
    dyn = _dyn(2.0)
    rng = np.random.default_rng(6)
    q = ARM.random_q(rng)

    def U(q):
        Ts = ARM.frames(q)
        return sum(dyn.m[k] * (-G_TIERRA) @ (Ts[k] @ np.append(dyn.c[k], 1.0))[:3] for k in range(1, 8))
    g_num = np.array([(U(q + 1e-6 * e) - U(q - 1e-6 * e)) / 2e-6 for e in np.eye(7)])
    tau = inverse_dynamics(ARM, dyn, q, np.zeros(7), np.zeros(7), G_TIERRA)
    assert np.allclose(tau, g_num, atol=1e-5)


def test_ne_dinamica_directa_inversa_ida_y_vuelta():
    from iw7.newton_euler import inverse_dynamics, forward_dynamics
    dyn = _dyn(2.0)
    rng = np.random.default_rng(7)
    q, qd, qdd = ARM.random_q(rng), 0.3 * rng.normal(size=7), rng.normal(size=7)
    tau = inverse_dynamics(ARM, dyn, q, qd, qdd)
    assert np.allclose(forward_dynamics(ARM, dyn, q, qd, tau), qdd, atol=1e-8)


def test_ne_balance_de_potencia():
    from iw7.newton_euler import inverse_dynamics, kinetic_energy
    dyn = _dyn(2.0)
    rng = np.random.default_rng(8)
    q, qd, qdd = ARM.random_q(rng), 0.3 * rng.normal(size=7), rng.normal(size=7)
    h = 1e-6
    q1, q2 = q + h * qd + 0.5 * h * h * qdd, q - h * qd + 0.5 * h * h * qdd
    qd1, qd2 = qd + h * qdd, qd - h * qdd
    dT = (kinetic_energy(ARM, dyn, q1, qd1) - kinetic_energy(ARM, dyn, q2, qd2)) / (2 * h)
    tau = inverse_dynamics(ARM, dyn, q, qd, qdd)
    assert np.isclose(dT, tau @ qd, rtol=1e-5, atol=1e-7)


def test_ne_reaccion_en_la_base_es_menos_la_derivada_de_la_cantidad_de_movimiento():
    from iw7.newton_euler import inverse_dynamics, JointTraj
    dyn = _dyn(2.0)
    Q = [np.zeros(7) + np.array([0, .3, 0, .8, 0, .4, 0]) * s for s in (0.0, 0.5, 1.0)]
    tr = JointTraj(Q, 10.0)
    t, h = 4.0, 1e-4

    def P(t):
        q = tr(t)[0]
        Ts = ARM.frames(q)
        return sum(dyn.m[k] * (Ts[k] @ np.append(dyn.c[k], 1.0))[:3] for k in range(1, 8))
    acc = (P(t + h) - 2 * P(t) + P(t - h)) / h ** 2
    q, qd, qdd = tr(t)
    _, d = inverse_dynamics(ARM, dyn, q, qd, qdd, full=True)
    assert np.allclose(d["F_base"], -acc, atol=2e-4)


# ------------------------------------------------------------------------------------------------ fuerzas de agarre
def test_agarre_precarga_minima():
    from iw7.grasp import required_preload, pad_loads
    s, mu = 0.15, 0.35
    assert required_preload([0, 0, 0], [0, 0, 0], s, mu) == 0.0
    assert required_preload([0, 0, 5.0], [0, 0, 0], s, mu) == 0.0           # compresión pura: sin precarga
    F = np.array([3.0, 0.0, 0.0])                                            # cizalla: P = F/mu
    P = required_preload(F, np.zeros(3), s, mu)
    assert np.isclose(P, 3.0 / mu)
    N, t = pad_loads(F, np.zeros(3), P, s)
    assert np.allclose(np.linalg.norm(t, axis=1), mu * N)                    # justo en el cono de fricción
    assert np.isclose(required_preload(2 * F, np.zeros(3), s, mu), 2 * P)    # lineal en la carga
    P2 = required_preload([0, 0, 0], [1.0, 0, 0], s, mu)                     # un momento de vuelco exige precarga
    assert P2 > 0


def test_agarre_cubo_en_reposo_no_exige_nada_en_orbita():
    from iw7.grasp import cube_wrench_on_gripper
    F, M = cube_wrench_on_gripper(2.0, 0.5, np.zeros(3), np.zeros(3), np.zeros(3), np.eye(3))
    assert np.allclose(F, 0) and np.allclose(M, 0)

if __name__ == "__main__":
    t0 = time.time()
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        t = time.time(); fn(); print(f"  ok  {name:62s} {time.time() - t:5.1f} s")
    print(f"{len(tests)} pruebas superadas en {time.time() - t0:.1f} s")
