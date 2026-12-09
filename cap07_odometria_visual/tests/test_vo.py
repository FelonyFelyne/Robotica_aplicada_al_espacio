"""Pruebas del capítulo 7. Ejecutar:  python -m pytest -q   (desde cap07_odometria_visual)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vo.transforms import (rpy_to_R, exp_so3, log_so3, hom, inv_hom, adjoint, se2_compose, se2_inv, se2_rel, wrap, skew)
from vo.terrain import Terrain, make_spec
from vo.sensors import Stereo, DepthSensor, WheelGyro, body_pose, T_BS
from vo.frontend import (kabsch, rigid_ransac, match_unguided, match_guided, info_points, to_planar_info, icp_step,
                         planar_increment)
from vo.fusion import fuse_increments, integrate, nees
from vo.posegraph import optimize, loop_gate, solve_policy
from vo.sim import SimCfg, run, make_path, make_lanes


def rng(s=0):
    return np.random.default_rng(s)


# ------------------------------------------------------------------ transformaciones
def test_rotaciones_exp_log():
    w = np.array([0.3, -0.5, 0.2])
    assert np.allclose(log_so3(exp_so3(w)), w, atol=1e-9)
    R = rpy_to_R(0.1, -0.2, 0.7)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1)


def test_adjunta_transporta_perturbaciones():
    T = hom(rpy_to_R(0.2, 0.3, -0.4), [0.3, -0.2, 0.9])
    d = np.array([0.01, -0.02, 0.005, 0.003, -0.002, 0.004])             # [δt; δθ]
    D = hom(exp_so3(d[3:]), d[:3])
    T2 = D @ T                                                              # perturbación por la izquierda
    Ad = adjoint(T)
    # T·exp(δ') ≈ exp(δ)·T con δ = Ad·δ' (primer orden)
    Dp = hom(exp_so3(np.linalg.solve(Ad, d)[3:]), np.linalg.solve(Ad, d)[:3])
    assert np.allclose(T @ Dp, T2, atol=1e-4)


def test_se2():
    a, b = np.array([1.0, 2.0, 0.5]), np.array([-0.3, 0.4, -0.2])
    c = se2_compose(a, b)
    assert np.allclose(se2_rel(a, c), b, atol=1e-12)
    assert np.allclose(se2_compose(a, se2_inv(a)), 0, atol=1e-12)


# ------------------------------------------------------------------ terreno y sensores
def test_terreno_reproducible_y_clases():
    t1, t2 = Terrain(make_spec("dunas"), 3), Terrain(make_spec("dunas"), 3)
    assert np.allclose(t1.H, t2.H) and np.allclose(t1.desc, t2.desc)
    # la densidad de puntos y el relieve distinguen las clases
    ro, re = Terrain(make_spec("rocoso"), 0), Terrain(make_spec("regolito"), 0)
    assert len(ro.xy) > 3 * len(re.xy)
    assert ro.H.std() > re.H.std()


def test_terreno_repetitivo_tiene_descriptores_repetidos():
    d = Terrain(make_spec("dunas", rep=1.0), 0)
    i = np.where(d.is_rep)[0][:200]
    S = d.desc[i] @ d.desc[i].T
    np.fill_diagonal(S, -1)
    assert (S.max(1) > 0.9).mean() > 0.5          # casi todos los puntos tienen una copia casi idéntica
    u = Terrain(make_spec("rocoso"), 0)
    S2 = u.desc[:200] @ u.desc[:200].T
    np.fill_diagonal(S2, -1)
    assert S2.max() < 0.95


def test_sigma_estereo_crece_con_el_cuadrado_de_la_distancia():
    st = Stereo()
    s = st.sigmas(np.array([[2.0, 0, 0], [4.0, 0, 0]]))[:, 0]
    assert np.isclose(s[1] / s[0], 4.0, rtol=1e-6)


def test_estereo_observa_y_ruido_acorde():
    terr = Terrain(make_spec("rocoso"), 0)
    Tb, _, _ = body_pose(terr, 0, 0, 0.0)
    T_WS = Tb @ T_BS
    st, r = Stereo(), rng(1)
    o = st.observe(terr, T_WS, r)
    assert o["n"] > 30
    truth = (terr.pts[o["idx"]] - T_WS[:3, 3]) @ T_WS[:3, :3]
    z = np.linalg.norm(o["P"] - truth, axis=1) / (o["sig"] * np.sqrt(3))
    assert 0.4 < np.median(z) < 2.0               # el error medio es del orden de σ declarada


def test_sensor_de_profundidad_normales_apuntan_al_sensor():
    terr = Terrain(make_spec("rocoso"), 0)
    Tb, _, _ = body_pose(terr, 0, 0, 0.0)
    sc = DepthSensor().scan(terr, Tb @ T_BS, rng(2))
    assert sc["n"] > 300
    assert np.allclose(np.linalg.norm(sc["N"], axis=1), 1, atol=1e-6)
    assert ((sc["N"] * sc["P"]).sum(1) < 0).mean() > 0.95


def test_odometria_de_ruedas_sesgo_y_covarianza():
    spec = make_spec("dunas")
    w = WheelGyro(spec, rng(4))
    d, S = w.measure(np.array([0.45, 0.0, 0.0]))
    assert S.shape == (3, 3) and np.all(np.linalg.eigvalsh(S) > 0)


# ------------------------------------------------------------------ frente de visión
def test_kabsch_recupera_transformacion():
    r = rng(0)
    Q = r.normal(size=(30, 3)) * 3
    R = rpy_to_R(0.05, -0.1, 0.3); t = np.array([0.5, -0.2, 0.1])
    P = Q @ R.T + t
    R2, t2 = kabsch(P, Q)
    assert np.allclose(R2, R, atol=1e-9) and np.allclose(t2, t, atol=1e-9)


def test_ransac_rechaza_atipicos():
    r = rng(1)
    Q = r.uniform(-5, 5, (60, 3))
    R = rpy_to_R(0.0, 0.05, 0.2); t = np.array([0.4, 0.1, 0.0])
    P = Q @ R.T + t + 0.01 * r.normal(size=Q.shape)
    P[:20] = r.uniform(-5, 5, (20, 3))                 # 33 % de falsas asociaciones
    T, inl = rigid_ransac(P, Q, np.full(60, 0.02), np.full(60, 0.02), r)
    assert T is not None and np.allclose(T[:3, 3], t, atol=0.05)
    assert len(set(inl) & set(range(20))) <= 2


def test_asociacion_guiada_evita_el_aliasing():
    r = rng(2)
    n = 40
    P = r.uniform(-4, 4, (n, 3)); P[:, 2] = 0
    D = np.tile(np.eye(16)[0], (n, 1)) + 0.02 * r.normal(size=(n, 16))     # todos casi idénticos (terreno repetitivo)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    t = np.array([0.4, 0.0, 0.0])
    Pc = P - t
    sg = np.full(n, 0.03)
    Tp = hom(np.eye(3), t)
    pr = match_guided(P, D, sg, Pc, D, sg, Tp)
    assert (pr[:, 0] == pr[:, 1]).mean() > 0.9 and len(pr) > 0.7 * n
    Dc = np.tile(np.eye(16)[0], (n, 1)) + 0.02 * r.normal(size=D.shape); Dc /= np.linalg.norm(Dc, axis=1, keepdims=True)    # vista nueva: ruido independiente
    pu = match_unguided(D, Dc, ratio=None)
    prec = (pu[:, 0] == pu[:, 1]).mean() if len(pu) else 0.0
    assert prec < 0.3                                # sin guía, descriptores casi idénticos se asocian al azar


def test_informacion_geometrica():
    P = np.array([[5.0, 0, 0], [5, 1, 0], [5, -1, 0.0], [6, 0, 1.0]])
    L = info_points(P, np.full(4, 0.05))
    assert np.allclose(L, L.T) and np.all(np.linalg.eigvalsh(L) > -1e-9)
    Lp = to_planar_info(L + 1e-6 * np.eye(6), T_BS, np.array([0.4, 0.0, 0.0]))
    assert Lp.shape == (3, 3) and np.all(np.linalg.eigvalsh((Lp + Lp.T) / 2) > 0)


def test_icp_recupera_movimiento_en_terreno_rugoso():
    terr = Terrain(make_spec("rocoso"), 1)
    ds, r = DepthSensor(), rng(3)
    Tb0, _, _ = body_pose(terr, 0, 0, 0.0)
    Tb1, _, _ = body_pose(terr, 0.4, 0.05, 0.03)
    S0, S1 = ds.scan(terr, Tb0 @ T_BS, r), ds.scan(terr, Tb1 @ T_BS, r)
    T_true = inv_hom(Tb0 @ T_BS) @ (Tb1 @ T_BS)                   # S1 → S0
    T0 = T_true @ hom(exp_so3([0.0, 0.01, -0.02]), [0.08, -0.05, 0.03])                  # arranque con error de ~10 cm
    out = icp_step(S0, S1, T0, rng=r)
    assert out["ok"] and np.linalg.norm(out["T"][:3, 3] - T_true[:3, 3]) < 0.04


def test_icp_es_degenerado_en_terreno_plano():
    r = rng(5)
    ro = Terrain(make_spec("rocoso", n_rocks=1200), 1)
    pl = Terrain(make_spec("regolito", undul_amp=0.0, ripple_amp=0.0), 1)
    ds = DepthSensor()
    ev = []
    for terr in (ro, pl):
        a, b = body_pose(terr, 0, 0, 0.0)[0], body_pose(terr, 0.4, 0, 0.0)[0]
        S0, S1 = ds.scan(terr, a @ T_BS, r), ds.scan(terr, b @ T_BS, r)
        out = icp_step(S0, S1, hom(np.eye(3), [0.4, 0, 0]), rng=r)
        ev.append(out["eig"][0])
    assert ev[1] < 0.5 * ev[0]                        # el menor autovalor colapsa en terreno plano


# ------------------------------------------------------------------ fusión
def test_fusion_reduce_covarianza_y_la_compuerta_rechaza_atipicos():
    Sw = np.diag([0.03 ** 2, 0.03 ** 2, 0.01 ** 2])
    dw = np.array([0.45, 0.0, 0.0])
    L = np.diag([1 / 0.01 ** 2, 1 / 0.01 ** 2, 1 / 0.003 ** 2])
    d, S, rej = fuse_increments(dw, Sw, [(dw + np.array([0.005, 0, 0]), L)])
    assert rej == 0 and np.all(np.diag(S) < np.diag(Sw))
    d2, S2, rej2 = fuse_increments(dw, Sw, [(dw + np.array([0.3, 0.2, 0.1]), L)], gate=True)
    assert rej2 == 1 and np.allclose(d2, dw)
    d3, S3, rej3 = fuse_increments(dw, Sw, [(dw + np.array([0.3, 0.2, 0.1]), L)], gate=False)
    assert rej3 == 0 and np.linalg.norm(d3 - dw) > 0.1


def test_integracion_se2_y_covarianza_crece():
    p, P = np.array([0, 0, np.pi / 2]), np.zeros((3, 3))
    for _ in range(10):
        p, P = integrate(p, P, np.array([0.5, 0, 0]), np.diag([1e-4, 1e-4, 1e-5]))
    assert np.allclose(p[:2], [0, 5.0], atol=1e-9)
    assert np.trace(P) > 0 and np.all(np.linalg.eigvalsh(P) > 0)


def test_nees_de_un_error_unitario():
    P = np.diag([0.04, 0.04, 0.01])
    assert np.isclose(nees(np.array([0.2, 0, 0]), np.zeros(3), P), 1.0)


# ------------------------------------------------------------------ grafo de poses
def _cadena():
    truth = [np.zeros(3)]
    for k in range(20):
        truth.append(se2_compose(truth[-1], np.array([1.0, 0.0, 0.15])))
    truth = np.array(truth)
    edges = []
    for k in range(20):
        d = se2_rel(truth[k], truth[k + 1]) + np.array([0.02, 0.01, 0.01])         # error sistemático de odometría
        edges.append(dict(i=k, j=k + 1, d=d, Sig=np.diag([0.02, 0.02, 0.01]) ** 2 * 10, loop=False))
    X = [truth[0]]
    for e in edges:
        X.append(se2_compose(X[-1], e["d"]))
    return truth, edges, np.array(X)


def test_grafo_corrige_la_deriva_con_un_cierre():
    truth, edges, X0 = _cadena()
    lp = dict(i=0, j=20, d=se2_rel(truth[0], truth[20]), Sig=np.diag([0.01, 0.01, 0.005]) ** 2, loop=True)
    X, _ = optimize(X0, edges + [lp])
    e0 = np.linalg.norm(X0[:, :2] - truth[:, :2], axis=1).mean()
    e1 = np.linalg.norm(X[:, :2] - truth[:, :2], axis=1).mean()
    assert e1 < 0.3 * e0


def test_dcs_reduce_el_peso_de_un_cierre_falso():
    truth, edges, X0 = _cadena()
    bueno = dict(i=0, j=20, d=se2_rel(truth[0], truth[20]), Sig=np.diag([0.02, 0.02, 0.01]) ** 2, loop=True)
    falso = dict(i=3, j=15, d=se2_rel(truth[3], truth[15]) + np.array([3.0, -2.0, 0.5]), Sig=np.diag([0.02, 0.02, 0.01]) ** 2, loop=True)
    Xn, _ = optimize(X0, edges + [bueno, falso], robust=False)
    Xr, info = optimize(X0, edges + [bueno, falso], robust=True, phi=100.0, iters=40)
    en = np.linalg.norm(Xn[:, :2] - truth[:, :2], axis=1).mean()
    er = np.linalg.norm(Xr[:, :2] - truth[:, :2], axis=1).mean()
    assert er < en
    assert info["weights"][-1] < 0.1               # peso del cierre falso


def test_compuerta_chi2_acepta_cierre_verdadero_y_rechaza_falso():
    truth, edges, X0 = _cadena()
    rel = edges
    ok = dict(i=0, j=20, d=se2_rel(truth[0], truth[20]) + np.array([0.01, 0, 0]), Sig=np.diag([0.02, 0.02, 0.01]) ** 2)
    mal = dict(ok, d=ok["d"] + np.array([2.5, 2.0, 0.0]))
    assert loop_gate(rel, ok)[1] and not loop_gate(rel, mal)[1]


# ------------------------------------------------------------------ simulación completa
def test_trayectorias():
    p = make_path(0.45, 1.7)
    assert 300 < len(p) < 420
    assert np.abs(np.diff(p[:, 2])).max() < 0.5
    q = make_lanes()
    assert len(q) > 200


def test_simulacion_reproducible():
    a = run(SimCfg(terrain="rocoso", mode="vo", seed=2, laps=0.15))
    b = run(SimCfg(terrain="rocoso", mode="vo", seed=2, laps=0.15))
    assert np.allclose(a["est"], b["est"])


def test_vo_supera_a_la_odometria_en_dunas_con_asociacion_guiada():
    o = run(SimCfg(terrain="dunas", mode="odom", seed=0, laps=0.4))["metrics"]["ate"]
    v = run(SimCfg(terrain="dunas", mode="vo", seed=0, laps=0.4, guided=True))["metrics"]["ate"]
    assert v < 0.6 * o


def test_vo_falla_con_poca_textura_pero_la_fusion_con_icp_no_empeora():
    m = run(SimCfg(terrain="regolito", mode="vo", seed=0, laps=0.3))["metrics"]
    assert m["vo_fail"] > 0.8
    f = run(SimCfg(terrain="regolito", mode="fusion", seed=0, laps=0.3))["metrics"]["ate"]
    o = run(SimCfg(terrain="regolito", mode="odom", seed=0, laps=0.3))["metrics"]["ate"]
    assert f < 1.3 * o
