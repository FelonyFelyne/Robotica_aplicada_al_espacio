"""Pruebas numéricas del paquete rt3.  Ejecutar:  python -m pytest -q   (o)   python tests/test_rt3.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rt3 import RobotRT3, Leg, Anchor, hom, wrap, exp_so3, log_so3, euler_zyz, rot_z, rot_y, fit_rigid
from rt3.gait import crawl_cycle, max_step
from rt3.dynamics import FreeFloating
from rt3.topology import mobility_formula, numeric_mobility
from rt3.contacts import grasp_matrix, wrench_rank, distribute_forces, internal_basis, optimize_grip, pyramid_margin
from rt3.newton_euler import LegNE, AnchoredDynamics
from rt3.ik_numeric import ik_dls


def _nominal():
    R = RobotRT3(); T = R.nominal_body_pose(); A = R.nominal_anchors()
    q, ok = R.stance_ik(T, A)
    return R, T, A, q, ok


def test_exp_log_so3():
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = rng.normal(size=3); w *= rng.uniform(0.01, 3.0) / np.linalg.norm(w)
        assert np.allclose(log_so3(exp_so3(w)), w, atol=1e-9)


def test_fit_rigid():
    rng = np.random.default_rng(1)
    for _ in range(200):
        S = rng.normal(size=(3, 3)); Rt = exp_so3(rng.normal(size=3)); pt = rng.normal(size=3)
        R, p, res = fit_rigid(S, S @ Rt.T + pt)
        assert np.allclose(R, Rt, atol=1e-9) and np.allclose(p, pt, atol=1e-9) and res < 1e-9


def test_fk_forma_cerrada_vs_dh():
    rng = np.random.default_rng(2); L = Leg()
    for _ in range(200):
        q = L.random_q(rng)
        assert np.allclose(L.foot(q), L.fk(q)[:3, 3], atol=1e-12)
        assert np.allclose(L.approach(q), L.fk(q)[:3, 0], atol=1e-12)


def test_ik_reproduce_posicion_y_recupera_q():
    rng = np.random.default_rng(3); L = Leg()
    n_sol = []
    for _ in range(2000):
        q = L.random_q(rng); p = L.foot(q); sols = L.ik(p)
        assert sols, "sin solución"
        assert all(np.linalg.norm(L.foot(s) - p) < 1e-9 for s in sols)
        assert min(np.linalg.norm(wrap(s - q)) for s in sols) < 1e-6
        n_sol.append(len(sols))
    assert max(n_sol) <= 4


def test_jacobiano_vs_diferencias_finitas_y_determinante():
    rng = np.random.default_rng(4); L = Leg(); e = 1e-6
    for _ in range(50):
        q = L.random_q(rng); J = L.jacobian(q); Jn = np.zeros((3, 3))
        for i in range(3):
            d = np.zeros(3); d[i] = e
            Jn[:, i] = (L.foot(q + d) - L.foot(q - d)) / (2 * e)
        assert np.allclose(J, Jn, atol=1e-7)
        assert abs(np.linalg.det(J) - L.det_jacobian(q)) < 1e-10


def test_cadena_cerrada_postura_nominal():
    R, T, A, q, ok = _nominal()
    assert ok and R.closed_chain_residual(T, q, A) < 1e-9
    assert abs(R.support_polygon_area(A) - 3 * np.sqrt(3) / 4) < 1e-9      # radio 1 m


def test_cinematica_directa_cadena_cerrada():
    R, T, A, q, _ = _nominal()
    Tb, info = R.body_pose_from_anchors(q, A)
    assert np.abs(Tb - T).max() < 1e-12 and info["incompat"] < 1e-12
    Tp = hom(exp_so3([0.05, -0.04, 0.1]), [0.12, -0.07, 0.5])               # otra pose del cuerpo
    q2, ok = R.stance_ik(Tp, A)
    assert ok
    Tb2, _ = R.body_pose_from_anchors(q2, A)
    assert np.abs(Tb2 - Tp).max() < 1e-9


def test_grubler_y_movilidad_numerica():
    R, T, A, q, _ = _nominal()
    esperado = {("S", 1): (6, 3, 3, 0), ("S", 2): (6, 1, 5, 1), ("S", 3): (6, 0, 6, 3),
                ("lock", 1): (3, 0, 3, 0), ("lock", 2): (0, 0, 0, 6), ("lock", 3): (0, 0, 0, 9)}
    for (modo, k), (M, u, c, ex) in esperado.items():
        r = numeric_mobility(R, T, q, A, range(k), modo)
        assert (r["M"], r["no_controlable"], r["controlable"], r["exceso"]) == (M, u, c, ex), (modo, k, r)
    assert [mobility_formula(k, "S")["M"] for k in (1, 2, 3)] == [6, 6, 6]
    assert [mobility_formula(k, "lock")["M"] for k in (1, 2, 3)] == [3, 0, -3]
    assert [mobility_formula(k)["lazos"] for k in (1, 2, 3)] == [0, 1, 2]


def test_matriz_de_agarre():
    R, T, A, q, _ = _nominal()
    pb = T[:3, 3]
    assert wrench_rank(grasp_matrix(pb, A)) == 6 and internal_basis(grasp_matrix(pb, A)).shape[1] == 3
    assert wrench_rank(grasp_matrix(pb, A[:2])) == 5                        # no resiste el giro sobre la recta a-b
    col = [Anchor([x, 0.0, 0.0]) for x in (-0.5, 0.0, 0.6)]
    assert wrench_rank(grasp_matrix(pb, col)) == 5                          # tres anclajes colineales
    w = np.array([0, 0, 120.0, 1, -2, 15.0])
    G = grasp_matrix(pb, A); f = distribute_forces(G, w)
    assert np.allclose(G @ f + w, 0, atol=1e-9)


def test_marcha_alcanzable():
    R, T, A, *_ = _nominal()
    assert all(f["ok"] for f in crawl_cycle(R, T, A, step=(0.30, 0, 0)))
    assert not all(f["ok"] for f in crawl_cycle(R, T, A, step=(0.60, 0, 0)))
    assert 0.40 < max_step(R, T, A, (1, 0, 0)) < 0.55


def test_zona_de_perforacion():
    R, T, A, *_ = _nominal()
    for tilt in (0, 15, 30):
        ax = (np.sin(np.deg2rad(tilt)), 0, -np.cos(np.deg2rad(tilt)))
        Tb = R.body_pose_for_tool([0, 0, 0], ax)
        assert np.linalg.norm(R.tool_point_world(Tb)) < 1e-12
        assert R.stance_ik(Tb, A)[1]


def test_conservacion_centro_de_masa_base_libre():
    R, T, A, q0, _ = _nominal(); ff = FreeFloating(R)
    N, dt = 1000, 0.01; t = np.arange(N) * dt
    qt = np.repeat(q0[None], N, axis=0)
    qt[:, 0, 0] += 0.5 * np.sin(2 * np.pi * t / 5); qt[:, 0, 2] += 0.35 * np.sin(2 * np.pi * t / 2.5)
    _, coms = ff.simulate(hom(None, [0, 0, 0.55]), qt, dt)
    assert np.abs(coms - coms[0]).max() < 5e-4


def test_giro_con_dos_anclajes_coincide_con_calculo_directo():
    R, T, A, q0, _ = _nominal(); ff = FreeFloating(R)
    a, b = A[1].p, A[2].p; e = (b - a) / np.linalg.norm(b - a)
    qd = np.zeros((3, 3)); qd[0] = [0.3, -0.2, 0.25]; qd = qd.reshape(9)
    om = ff.swing_axis_rate(T, q0, qd, a, b)
    # cálculo directo con masas puntuales: e . sum m (p-a) x v = 0
    pts = ff._mass_points(T, q0); pb = T[:3, 3]
    I_b = T[:3, :3] @ R.body.inertia() @ T[:3, :3].T
    Iax = e @ I_b @ e + R.body.mass * np.sum(np.cross(pb - a, e) ** 2)
    h = 0.0
    for m, p, J in pts:
        Iax += m * np.sum(np.cross(p - a, e) ** 2)
        h += m * e @ np.cross(p - a, J @ qd)
    assert abs(om - (-h / Iax)) < 1e-9 and abs(ff.axis_inertia(T, q0, a, b) - Iax) < 1e-9
    assert abs(ff.swing_axis_rate(T, q0, 2 * qd, a, b) - 2 * om) < 1e-12     # lineal en qdot


# ------------------------------------------------------------------ IK numérica DLS
def test_dls_converge_y_coincide_con_la_analitica():
    R, *_ = _nominal(); L = R.legs[0]; rng = np.random.default_rng(10); n_ok = 0
    for _ in range(300):
        q = L.random_q(rng); p = L.foot(q)
        q0 = np.clip(q + rng.normal(size=3) * np.deg2rad(15), L.p.q_min, L.p.q_max)
        qs, info = ik_dls(L, p, q0)
        if info["convergio"]:
            n_ok += 1
            assert np.linalg.norm(L.foot(qs) - p) < 1e-9
            assert min(np.linalg.norm(wrap(qs - s)) for s in L.ik(p)) < 1e-6       # es una de las 4 soluciones
    assert n_ok > 270


def test_dls_objetivo_inalcanzable_degrada_con_elegancia():
    R, *_ = _nominal(); L = R.legs[0]
    p = np.array([L.p.a0 + L.p.L1 + L.p.L2 + 0.2, 0.0, L.p.d1])
    assert L.ik(p) == []                                                    # la analítica no tiene solución
    qs, info = ik_dls(L, p, R.q_nom[0], max_iter=400)
    assert 0.2 - 1e-9 <= info["error"] < 0.205                              # mejor aproximación: pierna estirada


# ------------------------------------------------------------------ Newton-Euler
def _fr(R, i=0):
    return lambda q: R.legs[i].frames(q)


def test_ne_estatica_tau_igual_menos_jt_f():
    R, *_ = _nominal(); L = R.legs[0]; ne = LegNE(L); rng = np.random.default_rng(5)
    for _ in range(20):
        q = L.random_q(rng); f = rng.normal(size=3) * 30
        tau = ne.inverse(L.frames(q), np.zeros(3), np.zeros(3), f_tip=f)["tau"]
        assert np.allclose(tau, -L.jacobian(q).T @ f, atol=1e-9)


def test_ne_gravedad_igual_al_gradiente_de_energia_potencial():
    R, *_ = _nominal(); L = R.legs[0]; ne = LegNE(L); rng = np.random.default_rng(6); g = np.array([0.3, -0.2, -9.8])
    for _ in range(20):
        q = L.random_q(rng)
        tau = ne.inverse(L.frames(q), np.zeros(3), np.zeros(3), g=g)["tau"]
        Gq = -sum(m * L.point_jacobian(q, k, r)[1].T @ g for (k, r, m) in L.p.point_masses)
        assert np.allclose(tau, Gq, atol=1e-9)


def _kinetic(L, q, qd):
    return LegNE(L).kinetic_energy(q, qd)


def test_ne_balance_de_potencia_y_matriz_de_masa():
    R, *_ = _nominal(); L = R.legs[0]; ne = LegNE(L)
    q0 = R.q_nom[0]; A = np.array([0.3, 0.4, 0.5]); Om = np.array([1.1, 0.8, 1.7]); t = 0.7
    qf = lambda t: q0 + A * np.sin(Om * t)
    qdf = lambda t: A * Om * np.cos(Om * t)
    qddf = lambda t: -A * Om ** 2 * np.sin(Om * t)
    tau = ne.inverse(L.frames(qf(t)), qdf(t), qddf(t))["tau"]
    h = 1e-6
    dT = (_kinetic(L, qf(t + h), qdf(t + h)) - _kinetic(L, qf(t - h), qdf(t - h))) / (2 * h)
    assert abs(tau @ qdf(t) - dT) < 1e-6 * max(1.0, abs(dT))               # P = dT/dt (sin gravedad ni fuerzas)
    Mq = ne.mass_matrix(L.frames, qf(t))
    assert np.allclose(Mq, Mq.T, atol=1e-10) and np.all(np.linalg.eigvalsh(Mq) > 0)
    assert abs(0.5 * qdf(t) @ Mq @ qdf(t) - _kinetic(L, qf(t), qdf(t))) < 1e-9


def test_ne_coincide_con_el_metodo_de_momentos_en_el_giro_con_dos_anclajes():
    R, T, A, q0, _ = _nominal(); ff = FreeFloating(R); D = AnchoredDynamics(R)
    a, b = A[1].p, A[2].p; e = (b - a) / np.linalg.norm(b - a)
    qdd = np.zeros((3, 3)); qdd[0] = [0.3, -0.2, 0.25]
    out = D.leg_inverse(T, 0, q0[0], np.zeros(3), qdd[0])
    M_a = out["n_body"] + np.cross(out["origin"] - a, out["f_body"])
    alpha_ne = float(e @ M_a) / ff.axis_inertia(T, q0, a, b)
    alpha_mom = ff.swing_axis_rate(T, q0, qdd.reshape(9), a, b)           # con qd = 0: omega(dt)/dt
    assert abs(alpha_ne - alpha_mom) < 1e-9 * max(1.0, abs(alpha_mom)) and abs(alpha_mom) > 1e-6


# ------------------------------------------------------------------ fuerzas de agarre
def test_agarre_estatico_igual_al_reparto_de_la_matriz_de_agarre():
    R, T, A, q, _ = _nominal(); D = AnchoredDynamics(R); z = np.zeros((3, 3))
    F = np.array([40.0, 30, 120]); tool = R.tool_point_world(T)
    wext = (F, np.cross(tool - T[:3, 3], F) + [0, 0, 15.0])
    G, rhs = D.balance(T, q, z, z, [0, 1, 2], w_ext=wext)
    f_ref = distribute_forces(grasp_matrix(T[:3, 3], A), np.concatenate(wext))
    assert np.allclose(np.linalg.pinv(G) @ rhs, f_ref, atol=1e-9)
    tau = D.joint_torques(T, q, z, z, [0, 1, 2], f_ref)
    for i in range(3):
        Rm = (T @ R.T_B_M[i])[:3, :3]
        assert np.allclose(tau[i], -R.legs[i].jacobian(q[i]).T @ (Rm.T @ f_ref.reshape(3, 3)[i]), atol=1e-9)


def test_agarre_optimo_mejora_el_margen_y_cumple_equilibrio():
    R, T, A, q, _ = _nominal(); D = AnchoredDynamics(R); z = np.zeros((3, 3))
    F = np.array([80.0, 60, 120]); tool = R.tool_point_world(T)
    wext = (F, np.cross(tool - T[:3, 3], F) + [0, 0, 15.0])
    G, rhs = D.balance(T, q, z, z, [0, 1, 2], w_ext=wext)
    f, s, info = optimize_grip(G, rhs, A)
    assert info["exito"] and np.abs(G @ f - rhs).max() < 1e-9
    assert s >= pyramid_margin(info["f_min_norma"], A) - 1e-7
    assert abs(s - pyramid_margin(f, A)) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK  ", name)
