"""Pruebas numéricas del paquete capture.  Ejecutar:  python -m pytest -q   (o)   python tests/test_capture.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from capture.rotation import hat, vee, exp_so3, log_so3, orthonormalize
from capture.orbit import *
from capture.target import Target, propagate_attitude, invariants, handle_state_inertial, to_lvlh, axisymmetric_omega, euler_rhs
from capture.chaser import ChaserParams, Timeline, simulate_final_approach, capture_metrics
from capture.rendezvous import vbar_hop, hop_nonlinear_miss
from capture.contact import contact_impulse, max_tumble_rate, required_thrust

A = RE + 400e3; N = mean_motion(A); TORB = 2 * np.pi / N
W0 = np.array([0.02, 0.03, 0.045])


def test_rotaciones():
    rng = np.random.default_rng(0)
    for _ in range(100):
        w = rng.normal(size=3); w *= rng.uniform(0.01, 3.0) / np.linalg.norm(w)
        R = exp_so3(w); assert np.allclose(R @ R.T, np.eye(3)) and np.allclose(log_so3(R), w, atol=1e-9)
        assert np.allclose(vee(hat(w)), w) and np.allclose(hat(w) @ w, 0)


def test_cw_matriz_de_transicion_coincide_con_la_integracion_numerica():
    p, v = np.array([30.0, -80.0, 10.0]), np.array([0.05, -0.02, 0.03]); dt = 0.5; T = 1500.0
    q, u = p.copy(), v.copy()
    for _ in range(int(T / dt)):
        f = lambda a, b: (b, cw_accel(a, b, N))
        k1 = f(q, u); k2 = f(q + 0.5 * dt * k1[0], u + 0.5 * dt * k1[1]); k3 = f(q + 0.5 * dt * k2[0], u + 0.5 * dt * k2[1]); k4 = f(q + dt * k3[0], u + dt * k3[1])
        q = q + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); u = u + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    ps, vs = cw_propagate(p, v, N, T)
    assert np.allclose(ps, q, atol=1e-6) and np.allclose(vs, u, atol=1e-8)


def test_cw_condicion_de_no_deriva_y_periodicidad():
    p0 = np.array([100.0, 0, 0]); v0 = np.array([0, -2 * N * 100.0, 0])
    p1, v1 = cw_propagate(p0, v0, N, TORB)
    assert np.allclose(p1, p0, atol=1e-9) and np.allclose(v1, v0, atol=1e-9)      # elipse relativa cerrada 2:1


def test_transferencia_de_dos_impulsos_llega_al_objetivo_y_se_detiene():
    p0, pf = np.array([0, -1000.0, 0]), np.array([0, -100.0, 0])
    dv1, dv2, vT = two_impulse(p0, np.zeros(3), pf, TORB / 2, N)
    p, v = cw_propagate(p0, dv1, N, TORB / 2)
    assert np.allclose(p, pf, atol=1e-8) and np.allclose(v + dv2, 0, atol=1e-10)


def test_cw_frente_al_modelo_kepleriano_no_lineal():
    rt, vt = circular_state(A); p0 = np.array([0, -1000.0, 0]); v0 = np.zeros(3)
    rc0, vc0 = lvlh_to_inertial(rt, vt, p0, v0)
    rt1, vt1 = kepler_rk4(rt, vt, TORB, 5.0); rc1, vc1 = kepler_rk4(rc0, vc0, TORB, 5.0)
    pn, _ = inertial_to_lvlh(rt1, vt1, rc1, vc1); pc, _ = cw_propagate(p0, v0, N, TORB)
    assert np.linalg.norm(pn - pc) / 1000 < 0.005
    assert hop_nonlinear_miss(-100.0, -15.0, TORB / 4) < 0.05


def test_invariantes_de_la_rotacion_libre():
    I = Target().I
    for w0 in (W0, np.array([0.05, 0.003, 0.002]), np.array([0.002, 0.05, 0.002])):
        h = propagate_attitude(I, np.eye(3), w0, 0.25, 4000); T0, H0 = invariants(I, w0)
        assert max(abs(invariants(I, w)[0] / T0 - 1) for w in h.w) < 1e-9 and max(abs(invariants(I, w)[1] / H0 - 1) for w in h.w) < 1e-9
        Hi = np.array([R @ (I @ w) for R, w in zip(h.R, h.w)]); assert np.abs(Hi - Hi[0]).max() / H0 < 1e-8      # momento angular inercial constante


def test_solucion_analitica_axisimetrica():
    I = np.diag([1625.0, 1625.0, 1000.0]); w0 = np.array([0.03, 0.01, 0.05]); h = propagate_attitude(I, np.eye(3), w0, 0.25, 2000)
    assert np.abs(h.w - axisymmetric_omega(1625.0, 1000.0, w0, h.t)).max() < 1e-9


def test_eje_intermedio_inestable_y_ejes_extremos_estables():
    I = Target().I; wn = 0.058
    h_int = propagate_attitude(I, np.eye(3), np.array([wn, 0.003, 0.002]), 0.25, 6000)
    h_max = propagate_attitude(I, np.eye(3), np.array([0.002, wn, 0.002]), 0.25, 6000)
    h_min = propagate_attitude(I, np.eye(3), np.array([0.002, 0.002, wn]), 0.25, 6000)
    assert np.any(h_int.w[:, 0] < 0) and np.abs(h_int.w[:, 1]).max() > 0.5 * wn                 # el giro vuelca
    assert np.abs(h_max.w[:, [0, 2]]).max() < 0.01 and np.abs(h_min.w[:, [0, 1]]).max() < 0.01


def test_cinematica_del_punto_de_agarre_frente_a_diferencias_finitas():
    I = Target().I; dt = 0.25; h = propagate_attitude(I, np.eye(3), W0, dt, 800); rho = np.array([3.5, 0, 0])
    S = [to_lvlh(*handle_state_inertial(h.R[k], h.w[k], h.wd[k], rho), h.t[k], N) for k in range(len(h.t))]
    p = np.array([s[0] for s in S]); v = np.array([s[1] for s in S]); a = np.array([s[2] for s in S])
    vf = np.gradient(p, dt, axis=0); af = np.gradient(vf, dt, axis=0)
    assert np.abs(vf - v)[5:-5].max() < 1e-4 and np.abs(af - a)[5:-5].max() < 1e-5


def test_aproximacion_final_sincroniza_y_cumple_los_criterios_de_captura():
    s = simulate_final_approach(Target(), W0); m = capture_metrics(s)
    assert m["ok"] and m["pos"] < 0.05 and m["vel"] < 0.03 and m["att"] < 3.0
    assert np.linalg.norm(s["p"], axis=1).min() > 3.4                                        # nunca entra en la zona de exclusión
    assert np.linalg.norm(s["u"], axis=1).max() <= 40.0 + 1e-9 and np.linalg.norm(s["tau"], axis=1).max() <= 3.0 + 1e-9


def test_sincronizar_reduce_el_impulso_de_contacto():
    s = simulate_final_approach(Target(), W0)
    v_sin = np.linalg.norm(handle_state_inertial(s["tm"].R[-1], s["tm"].w[-1], s["tm"].wd[-1], Target().r_h)[1])
    assert contact_impulse(1000, 1500, v_sin) > 20 * contact_impulse(1000, 1500, s["tip_vrel"][-1])


def test_limite_de_giro_sincronizable_coincide_con_la_cota_analitica():
    T = Target(); cp = ChaserParams(F_max=40.0); rho = np.linalg.norm(T.r_h + (cp.L_g + Timeline().s0) * T.a_h)
    w_lim = max_tumble_rate(cp.F_max, cp.mass, rho)
    wn = np.linalg.norm(W0)
    ok = capture_metrics(simulate_final_approach(T, W0 * 0.8 * w_lim / wn, cp=cp))["ok"]
    bad = capture_metrics(simulate_final_approach(T, W0 * 1.5 * w_lim / wn, cp=cp))["ok"]
    assert ok and not bad
    assert abs(required_thrust(1000, 0.0577, 5.0) - 1000 * 0.0577 ** 2 * 5.0) < 1e-9


def test_sesgo_de_actitud_del_estimador():
    T = Target()
    r1 = capture_metrics(simulate_final_approach(T, W0, R_bias=exp_so3(np.deg2rad(1.0) * np.array([0, 0, 1.0]))))
    r5 = capture_metrics(simulate_final_approach(T, W0, R_bias=exp_so3(np.deg2rad(5.0) * np.array([0, 0, 1.0]))))
    assert r1["ok"] and abs(r1["att"] - 1.0) < 0.02 and (not r5["ok"]) and abs(r5["att"] - 5.0) < 0.02


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK  ", name)
